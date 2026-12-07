"""Reference transition of v4 worlds (INTERFACE_CONTRACTS_v4 section 3 with lead rulings N1-N3, N10).

A v4 world is a v3 world (over a v2 base) plus the experiment interface (``cfg.m4``, staged in ``gen.schema4``).
The tick is the v3 tick (``ref.step3.step_v3``) with this layer plugged in (v4 3.3):
  2 agent actions: MEASURE(q), INSCRIBE, READ, VERIFY are handled here (charged first like every action; a failed
    effect keeps the charge, L12), then the v3 utterance;
  2b pooled PUSH moves ``cell_record`` with its matter (``ref.step2.translate``; also the v2 sequential PUSH);
  3 after the signals, the speech FIFO: every alive agent appends this tick's frame (B_s symbols, silence included)
    to ``agent_speech`` and drops the oldest; dead agents' buffers are zeroed (only when ``records`` is on: with
    records off every v4 field stays constant, section 0);
  6 environment: 5.7 integrity also clears ``cell_record`` on cells left without matter.

Readings fixed here (docs/status/CD.json "contract_issues_v4"):
  * MEASURE succeeds on any in-bounds front cell, ROCK included, for every q (rock holds no matter, bonds or
    excitation, so those read 0); values are read at the agent's turn (after earlier agents' actions this tick).
  * MEASURE noise (N1 [OPT], ``measure_noise = n > 0``): value + u - n, u = rng.uniform_int(noise_key, tick,
    STREAM_ENV, 2**30 + i, 2n + 1) (an index range the respawn draws never use). ``noise_key`` (C6-ISO-15) is the run's
    uint32 MEASURE-noise key, supplied by the orchestrator to the simulator (``step_v4(..., noise_key=k)``); it is not
    in cfg, params, state or events, and the world seed never enters the draw (keying it by ``params["seed"]`` leaked
    the seed, hence the hidden laws, through noisy readings of known quantities, review R-E11v6-3). With
    ``measure_noise > 0`` a successful MEASURE without a key raises ValueError (ticks without one, e.g. the
    generator's no-agent admission run, need no key); with ``measure_noise == 0`` any key is ignored.
    ``derive_noise_key(secret, label)`` derives the key from an orchestrator-held run secret.
  * INSCRIBE writes ``agent_speech`` as it was at the start of the tick (this tick's utterance enters the FIFO in
    step 3, after the action); a blank buffer is a valid inscription (it erases the record; ok = 1, 0 symbols).
  * READ of a blank record fails (ok = 0) and leaves ``agent_read`` all zero.
  * VERIFY is charged ``verify_step_cost`` and fails; formal_bridge = True is refused (N10).
  * Events ``verify_status`` / ``verify_steps`` are always present (all zero) so the event layout is fixed.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .. import rng
from ..gen import schema3, schema4
from ..schema import DIRS, TERRAIN_ROCK
from .step import I64, _i32, charge
from .step3 import step_v3

NOISE_INDEX = 1 << 30
NOISE_KEY_DOMAIN = b"crucible6/measure-noise-key/v1"
NOISE_SECRET_MIN_BYTES = 16


def derive_noise_key(secret: bytes, label: str) -> int:
    """C6-ISO-15: the uint32 MEASURE-noise key of one run (or one world slot of a run), computed ORCHESTRATOR-side
    from the run secret (>= 16 random bytes, e.g. ``secrets.token_bytes(32)``, held outside the repository like the
    evaluator salts) and a run-local public label (run id, world slot; never the world seed or anything hidden).
    sha256 is one-way, so a learner who recovers the key from its readings learns nothing about the secret, and the
    key carries no information about any world."""
    secret = bytes(secret)
    if len(secret) < NOISE_SECRET_MIN_BYTES:
        raise ValueError(f"the MEASURE-noise secret must be at least {NOISE_SECRET_MIN_BYTES} bytes")
    msg = NOISE_KEY_DOMAIN + len(secret).to_bytes(4, "little") + secret + str(label).encode()
    return int.from_bytes(hashlib.sha256(msg).digest()[:4], "little")


def check_noise_key(cfg, noise_key) -> int | None:
    """The key the step uses: None when the world draws no MEASURE noise (a given key is validated, then ignored) or
    when no key was given; otherwise the key as an int in [0, 2**32)."""
    if noise_key is not None:
        a = np.asarray(noise_key)
        if a.ndim != 0 or a.dtype == np.bool_ or not np.issubdtype(a.dtype, np.integer):
            raise ValueError(f"noise_key must be one integer, got {noise_key!r}")
        noise_key = int(a)
        if not 0 <= noise_key < 1 << 32:
            raise ValueError(f"noise_key must be in [0, 2**32), got {noise_key}")
    return None if int(cfg.m4.measure_noise) == 0 else noise_key


class V4Layer:
    """The v4 extension of ``step_v3`` (see the module docstring)."""

    def __init__(self, cfg, params, noise_key=None):
        schema4.check_config(cfg)
        self.cfg, self.params, self.m4 = cfg, params, cfg.m4
        self.noise_key = check_noise_key(cfg, noise_key)             # None with measure_noise 0 (or no key)
        self.n_actions = schema4.n_actions(cfg)
        self.state_fields = schema4.state_fields(cfg)
        self.Q = schema4.n_quantities(cfg)
        self.L = schema4.record_len(cfg)
        self.Bs = schema4.speech_bandwidth(cfg)
        self.F = schema4.speech_frames(cfg)
        self.parallel = schema3.bandwidth(cfg) > 0
        prof = [int(p) for p in np.asarray(params["agent_profile"])]
        self.profiles = [cfg.m3.profiles[p] for p in prof]

    def decode(self, cfg, a):
        return schema4.decode(cfg, a)

    def init(self, w, s, t: int) -> None:
        A = self.cfg.n_agents
        w.v4_t = t
        w.v4_speech = s["agent_speech"].astype(I64)          # the FIFO as it was at the start of the tick
        w.v4_reading = np.zeros((A, 2), I64)
        w.v4_read = np.zeros((A, self.L), I64)
        w.v4_measure_q = np.full(A, -1, I64)
        w.v4_inscribed = np.zeros(A, I64)
        w.v4_read_ok = np.zeros(A, I64)
        if w.record is None:
            raise AssertionError("v4 world state without cell_record")

    # ------------------------------------------------------------------------------------------ actions (3.4, 3.5)
    def wrap(self, base):
        cfg, m4 = self.cfg, self.m4

        def act(w, params, i, a, signal_next, rx_agent_count):
            kind, arg = schema4.decode(cfg, a)
            if kind not in schema4.V4_ACTION_TYPES:
                return base(w, params, i, a, signal_next, rx_agent_count)
            d = int(w.dir[i])
            fy, fx = int(w.pos[i, 0]) + DIRS[d][0], int(w.pos[i, 1]) + DIRS[d][1]
            w.act_front[i] = (fy, fx)                       # attribution hooks (v2 6.3 / v4 3.8)
            w.act_dir[i] = d
            if not charge(w, i, schema4.action_cost(cfg, a)):
                return 0                                    # unaffordable: fails uncharged
            if kind == "MEASURE":
                return self._measure(w, params, i, arg, fy, fx)
            if kind == "INSCRIBE":
                return self._inscribe(w, i, fy, fx)
            if kind == "READ":
                return self._read(w, i, fy, fx)
            return 0                                        # VERIFY: no formal bridge in M4 (N10)
        return act

    def _measure(self, w, params, i, q, fy, fx) -> int:
        if not (self.m4.instruments and schema4.profile_instruments(self.profiles[i]) and w.in_bounds(fy, fx)):
            return 0
        K = self.cfg.chemistry.n_species
        if q == 0:
            v = int(w.heat[fy, fx])
        elif q <= K:
            v = int(w.matter[fy, fx, q - 1])
        elif q == K + 1:
            v = int(w.excite[fy, fx])
        elif q == K + 2:
            v = w.deg(fy, fx)
        else:
            v = int(w.matter[fy, fx] @ w.mass)
        n = int(self.m4.measure_noise)
        if n > 0:                                           # keyed by the run's noise key, never params["seed"]
            if self.noise_key is None:
                raise ValueError("measure_noise > 0 needs the run's MEASURE-noise key (noise_key=...): the noise is "
                                 "keyed by an orchestrator-held run secret, never by the world seed (C6-ISO-15)")
            u = int(rng.uniform_int(np, np.uint32(self.noise_key), np.int64(w.v4_t), rng.STREAM_ENV, NOISE_INDEX + i,
                                    2 * n + 1))
            v += u - n
        w.v4_reading[i] = (q + 1, v)
        w.v4_measure_q[i] = q
        return 1

    def _inscribe(self, w, i, fy, fx) -> int:
        if not self.m4.records or not w.in_bounds(fy, fx) or w.terrain[fy, fx] == TERRAIN_ROCK or not w.holds(fy, fx):
            return 0
        buf = w.v4_speech[i]
        n = int((buf > 0).sum())
        extra = self.m4.inscribe_cost * n
        if int(w.energy[i]) < extra:
            return 0                                        # base cost kept, nothing written
        w.energy[i] -= extra
        w.heat[w.pos[i, 0], w.pos[i, 1]] += extra
        w.record[fy, fx] = buf
        w.v4_inscribed[i] = n
        return 1

    def _read(self, w, i, fy, fx) -> int:
        if not (self.m4.records and self.profiles[i].marks and w.in_bounds(fy, fx)):
            return 0
        rec = w.record[fy, fx]
        if not rec.any():
            return 0
        w.v4_read[i] = rec
        w.v4_read_ok[i] = 1
        return 1

    # ------------------------------------------------------------------------------------------ speech FIFO (3.5)
    def speech_fifo(self, w, acts) -> None:
        if not self.m4.records:
            w.v4_speech_next = w.v4_speech.copy()
            return
        Bs, F = self.Bs, self.F
        nxt = np.zeros_like(w.v4_speech)
        for i in range(self.cfg.n_agents):
            if w.alive[i] != 1:
                continue                                    # dead: zeroed
            frame = w.v3_utter_next[i] if self.parallel else np.array([acts["signal_next"][i]], I64)
            used = w.v4_speech[i, :F * Bs]
            nxt[i, :F * Bs] = np.concatenate([used[Bs:], np.asarray(frame, I64)])
        w.v4_speech_next = nxt

    # ------------------------------------------------------------------------------------------ outputs (3.1, 3.9)
    def finish(self, w, out) -> None:
        out["agent_reading"] = _i32("agent_reading", w.v4_reading)
        out["agent_speech"] = _i32("agent_speech", w.v4_speech_next)
        out["agent_read"] = _i32("agent_read", w.v4_read)
        out["cell_record"] = _i32("cell_record", w.record)

    def events(self, w, ev) -> None:
        A = self.cfg.n_agents
        ev.update({
            "measure_q": w.v4_measure_q.astype(np.int32),
            "inscribed": w.v4_inscribed.astype(np.int32),
            "read_ok": w.v4_read_ok.astype(np.int32),
            "verify_status": np.zeros(A, np.int32),
            "verify_steps": np.zeros(A, np.int32),
        })


def step_v4(cfg, params: dict, state: dict, actions, utter=None, *, environment: bool = True,
            noise_key=None) -> tuple[dict, dict]:
    """One tick of a v4 world. Pure: returns (state, events); inputs untouched. ``environment=False``: as
    ``step_v3`` (diagnostic only). ``noise_key``: the run's MEASURE-noise key (needed by a successful MEASURE when
    measure_noise > 0; see the module docstring)."""
    return step_v3(cfg, params, state, actions, utter, environment=environment,
                   _ext=V4Layer(cfg, params, noise_key))
