"""EVALUATOR-SIDE event stream of a run (contract v5 section 4.3.1; lead request for WS-DX / WS-FAM, 2026-12-08).

Producer: `provenance_observer(cfg, ...)` (this module) is injected by the harness into the environment through
its generic, evaluator-agnostic hook `VecEnv(..., step_observer=...)`; per tick it computes the physical provenance of
the step (info["ev"]; field names EV_* below) and the harness writes it here (benchmarks.runner: FusedRunner /
ObjectRunner `evaluator_stream=`, FrozenEvaluator `stream_factory=`). All evaluator-specific computation (WS-DX's
react attribution, the mechanism detectors) lives on this side: the learner-side packages (env, learn, learners)
import nothing of it (lead ruling of 2026-12-09; tests/test_evalx_l2_isolation.py, test_discovery_isolation.py), and
no array written here is ever passed to act / observe / update (tests/test_v5_evaluator_stream.py).

Directory (mode 0700, files 0600; append-only: a directory that holds anything is never reopened for writing):

    header.json        schema, run_id, experiment_id, source (training | evaluation), development, transition_index
                       semantics, cfg, field lists, pool provenance (seeds requested / used, content sha256), and for
                       an evaluation stream the evaluated checkpoint (sha256, lifetime transitions)
    pool.npz           per pool world: unpadded params (params/<w>/<k>, fingerprinting) and the jaxb-padded params
                       (padded/<k> [P, ...]) and initial states (states/<k> [P, ...]) the VecEnv resets from (replay)
    run.json           the run's identity (experiment, learner name / version, seed, source commit, world
                       distribution id), written by the harness at run start
    chunk-NNNNNN.npz   rec/<k> [T, B, A(, ...)] (EV_REC_KEYS, EV_REC_EXTRA_KEYS, disc_agents), world/<k> [T, B(, ...)]
                       (EV_WORLD_KEYS, EV_WORLD_EXTRA_KEYS, disc_trigger / disc_observed / disc_stage), slot_world,
                       tick and transition_index [T, B]
    index.jsonl        one fsync'd line per chunk {kind: chunk, chunk, file, sha256, T, transition_start, transitions,
                       update_index, checkpoint_before} and per training checkpoint {kind: checkpoint,
                       checkpoint_sha256, agent_environment_transitions, lifetime_transitions, targets}

transition_index[t, b] (training streams): the learner's exact LIFETIME active-transition count before tick t (prior
environmental experience + this run); the transitions of tick t are numbered transition_index[t] ... + n_valid(t) - 1
in slot-major order. Evaluation streams number their own (evaluation) transitions from 0; they are never experience.
A discovery first seen in a chunk lies between the chunk's `checkpoint_before` and the next checkpoint row: the
supported interval (directive section 14), never an invented exact step.

Readers:
    s = read_stream(d)            # Stream: header, run identity, index rows; chunks verified by sha256 when loaded
    a = s.concat()                # time-concatenated arrays of every chunk
    eps = world_episodes(s)       # one entry per (slot, world episode): pool world, steps, transitions, checkpoints
    rp = replay_episode(s, ep)    # exact re-simulation from the pool's initial state and the recorded actions; every
                                  # recorded field is re-derived and compared (rp["mismatches"] must be all zero)
    tr = trajectory_record(s)     # WS-DX discovery.trajectory.TrajectoryRecord (one column per world episode, exact
                                  # lifetime transition indices) for the untargeted D0 detector
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

# Field names. EV_REC_KEYS / EV_WORLD_KEYS are the names, functions and dtypes of the WS-DX rollout engine
# (discovery.rollout REC_KEYS without obs_proj, WORLD_KEYS); the *_EXTRA keys add the remaining physical provenance of
# a tick (deaths, per-agent carried-matter change, external energy / matter flows of the world).
EV_REC_KEYS = ("actions", "valid", "ok", "credited", "r_star", "react_tried", "denergy", "energy", "pos", "dir",
               "carry_units")                                    # [T, B, A] (pos [T, B, A, 2]); pre-tick state
EV_REC_EXTRA_KEYS = ("died", "dcarry")                          # [T, B, A], [T, B, A, K] (carry change this tick)
EV_WORLD_KEYS = ("rx_cell", "rx_agent")                          # [T, B, R] (jaxb-padded R)
EV_WORLD_EXTRA_KEYS = ("energy_in", "energy_out", "atoms_in")    # [T, B], [T, B], [T, B, n_elements]
EV_SLOT_KEYS = ("slot_world", "tick")                            # [T, B]: pool world held by the slot, world tick
EV_DISC_WORLD_KEYS = ("disc_trigger", "disc_observed", "disc_stage")   # [T, B] (mechanism detector, optional)
EV_DISC_REC_KEYS = ("disc_agents",)                              # [T, B, A] (per-agent attribution, optional)
EV_DISC_KEYS = EV_DISC_WORLD_KEYS + EV_DISC_REC_KEYS
EV_KEYS = EV_REC_KEYS + EV_REC_EXTRA_KEYS + EV_WORLD_KEYS + EV_WORLD_EXTRA_KEYS + EV_SLOT_KEYS + EV_DISC_KEYS
EVENT_STREAM_SCHEMA = SCHEMA = "crucible6/evaluator-stream/v1"
SOURCES = ("training", "evaluation")
REC = EV_REC_KEYS + EV_REC_EXTRA_KEYS + EV_DISC_REC_KEYS
WORLD = EV_WORLD_KEYS + EV_WORLD_EXTRA_KEYS + EV_DISC_WORLD_KEYS
REQUIRED = EV_REC_KEYS + EV_REC_EXTRA_KEYS + EV_WORLD_KEYS + EV_WORLD_EXTRA_KEYS + EV_SLOT_KEYS


class EvaluatorStreamError(ValueError):
    pass


# ================================================================================================ the observer
def provenance_fields(jnp, cfg, p, s, s1, events, actions, slot_world, tick) -> dict:
    """EVALUATOR-SIDE provenance of one batched tick (B worlds): the WS-DX rollout-engine fields (same functions and
    dtypes as discovery.rollout, pre-tick state), deaths, the per-agent change of carried matter, the world's external
    energy / matter flows (jaxb events energy_in, energy_out, atoms_in), the slot's pool world and the world tick."""
    from .. import schema
    from ..env.signals import intake_energy
    from ..evalx.l1a2 import react_attribution
    act = jnp.asarray(actions, jnp.int32)
    att = react_attribution(jnp, cfg, p, s, act)
    valid = s["agent_alive"] > 0
    return {"actions": act, "valid": valid, "ok": events["ok"].astype(jnp.int8),
            "credited": intake_energy(jnp, cfg, s, s1).astype(jnp.int32), "r_star": att["r_star"].astype(jnp.int16),
            "react_tried": valid & (act == schema.a_react(cfg)),
            "denergy": s1["agent_last_denergy"].astype(jnp.int32), "energy": s["agent_energy"].astype(jnp.int32),
            "pos": s["agent_pos"].astype(jnp.int16), "dir": s["agent_dir"].astype(jnp.int8),
            "carry_units": jnp.sum(s["agent_carry"], axis=-1).astype(jnp.int16),
            "died": events["died"] > 0,
            "dcarry": (s1["agent_carry"].astype(jnp.int32) - s["agent_carry"].astype(jnp.int32)).astype(jnp.int16),
            "rx_cell": events["rx_cell_count"].astype(jnp.int32),
            "rx_agent": events["rx_agent_count"].astype(jnp.int32),
            "energy_in": events["energy_in"].astype(jnp.int64), "energy_out": events["energy_out"].astype(jnp.int64),
            "atoms_in": events["atoms_in"].astype(jnp.int64),
            "slot_world": jnp.asarray(slot_world).astype(jnp.int32), "tick": jnp.asarray(tick).astype(jnp.int32)}


class ProvenanceObserver:
    """The step observer the harness injects into the environment (`VecEnv(..., step_observer=...)`, env.vecenv's
    generic hook): per tick, provenance_fields and, optionally, a mechanism detector:

    * `detector` (WS-FAM gen.disc.detect.jax_detector signature, with episode memory): det(params_b, prev_b, next_b,
      events_b, cum_b) -> (trigger [B], observed [B], cum_b' [B, A], stage [B][, agents [B, A]]); the memory restarts
      at every world reset;
    * `attributed_detector` + `aux` (WS-DX discovery.disc_metric.attributed_detector, aux = disc_metric.record_aux(
      records of the POOL worlds, pool order)): det(params_b, prev_b, next_b, events_b, aux_b) -> (agents [B, A],
      trigger [B], observed [B]); aux rows are gathered by each slot's pool world; agents are masked by valid.
    v1 worlds only (the scope of the WS-DX rollout engine and of evalx.l1a2.react_attribution)."""

    def __init__(self, cfg, detector=None, attributed_detector=None, aux=None):
        if getattr(cfg, "m2", None) is not None or getattr(cfg, "m3", None) is not None:
            raise NotImplementedError("provenance covers v1 worlds (the scope of the WS-DX rollout engine and of "
                                      "react attribution)")
        if detector is not None and attributed_detector is not None:
            raise ValueError("one detector: `detector` (memory form) or `attributed_detector` (+ aux)")
        if (attributed_detector is None) != (aux is None):
            raise ValueError("attributed_detector needs aux (one row per pool world) and aux needs it")
        self.cfg, self.detector, self.attributed = cfg, detector, attributed_detector
        self.aux = None if aux is None else {k: np.asarray(v) for k, v in aux.items()}

    def init(self, n_worlds: int, n_agents: int, n_pool: int) -> dict:
        import jax.numpy as jnp
        if self.aux is not None:
            bad = [k for k, v in self.aux.items() if v.shape[:1] != (int(n_pool),)]
            if bad:
                raise ValueError(f"attributed detector aux {bad}: one row per pool world ({n_pool}) in pool order")
        return {"cum": jnp.zeros((int(n_worlds), int(n_agents)), jnp.int64)} if self.detector is not None else {}

    def __call__(self, st: dict, ctx: dict):
        import jax.numpy as jnp
        p, s, s1, events = ctx["params"], ctx["state"], ctx["next_state"], ctx["events"]
        ev = provenance_fields(jnp, self.cfg, p, s, s1, events, ctx["actions"], ctx["slot_world"], ctx["tick"])
        valid = ev["valid"]
        if self.detector is not None:
            out = self.detector(p, s, s1, events, st["cum"])
            trig, seen, cum, stage = out[:4]
            ev.update(disc_trigger=jnp.asarray(trig, bool), disc_observed=jnp.asarray(seen, bool),
                      disc_stage=jnp.asarray(stage, bool))
            if len(out) > 4:                                   # optional per-agent attribution
                ev["disc_agents"] = jnp.asarray(out[4], bool) & valid
            st = {"cum": jnp.where(ctx["world_done"][:, None], jnp.zeros_like(cum), cum)}   # memory per episode
        elif self.attributed is not None:
            aux_b = {k: jnp.take(jnp.asarray(v), ctx["slot_world"], axis=0) for k, v in self.aux.items()}
            agents, trig, seen = self.attributed(p, s, s1, events, aux_b)
            ev.update(disc_agents=jnp.asarray(agents, bool) & valid, disc_trigger=jnp.asarray(trig, bool),
                      disc_observed=jnp.asarray(seen, bool))
        return ev, st


def provenance_observer(cfg, detector=None, attributed_detector=None, aux=None) -> ProvenanceObserver:
    """`VecEnv(cfg, ..., step_observer=provenance_observer(cfg[, detector=... | attributed_detector=..., aux=...]))`."""
    return ProvenanceObserver(cfg, detector=detector, attributed_detector=attributed_detector, aux=aux)


def pool_content_sha256(pool) -> str:
    """sha256 over the seeds actually used and every param / initial-state array of a WorldPool (pool order)."""
    h = hashlib.sha256()
    h.update(json.dumps([int(x) for x in pool.seeds_used]).encode())
    for p, s in zip(pool.params, pool.states):
        for d in (p, s):
            for k in sorted(d):
                h.update(k.encode())
                h.update(np.ascontiguousarray(d[k]).tobytes())
    return h.hexdigest()


def _private_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def _savez_private(path: Path, arrays: dict) -> str:
    import io
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    raw = buf.getvalue()
    _private_write(path, raw)
    return hashlib.sha256(raw).hexdigest()


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)


class EvaluatorStream:
    """Writer of one stream (see the module docstring). `pool`: the env.pool.WorldPool the VecEnv draws from (needed
    for fingerprinting and replay; None writes no pool.npz). `checkpoint` (evaluation streams): {"sha256",
    "lifetime_transitions", ...} of the evaluated checkpoint."""

    def __init__(self, directory, run_id: str, cfg, pool=None, *, experiment_id: str | None = None,
                 development: bool = True, source: str = "training", checkpoint: dict | None = None):
        if source not in SOURCES:
            raise EvaluatorStreamError(f"source is one of {SOURCES}")
        self.dir = Path(directory)
        if self.dir.exists() and any(self.dir.iterdir()):
            raise EvaluatorStreamError(f"{self.dir} is not empty (append-only: a stream is never reopened)")
        self.dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.dir, 0o700)
        self.run_id, self.source, self.experiment_id = str(run_id), source, experiment_id
        header = {"schema": SCHEMA, "run_id": self.run_id, "experiment_id": experiment_id, "source": source,
                  "development": bool(development),
                  "transition_index": "lifetime" if source == "training" else "evaluation_local",
                  "exact_transitions": source == "training",
                  "cfg": json.loads(cfg.to_json()) if hasattr(cfg, "to_json") else None,
                  "rec_keys": list(REC), "world_keys": list(WORLD), "slot_keys": list(EV_SLOT_KEYS),
                  "checkpoint": checkpoint, "pool": None}
        if pool is not None:
            header["pool"] = {"n_worlds": len(pool), "seeds_requested": [int(x) for x in pool.seeds],
                              "seeds_used": [int(x) for x in pool.seeds_used],
                              "content_sha256": pool_content_sha256(pool)}
            arrays = {f"params/{w}/{k}": np.asarray(v) for w, p in enumerate(pool.params) for k, v in p.items()}
            arrays.update({f"padded/{k}": np.asarray(v) for k, v in pool.padded_params().items()})
            arrays.update({f"states/{k}": np.asarray(v) for k, v in pool.stacked_states().items()})
            header["pool"]["file_sha256"] = _savez_private(self.dir / "pool.npz", arrays)
        _private_write(self.dir / "header.json", json.dumps(header, indent=1, sort_keys=True).encode())
        self.n = 0
        self.last_checkpoint: str | None = None
        self.identity: dict | None = None

    # ---------------------------------------------------------------------------------------------- writing
    def _append(self, row: dict) -> None:
        fd = os.open(self.dir / "index.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, (json.dumps(row, sort_keys=True, default=_json_default) + "\n").encode())
            os.fsync(fd)
        finally:
            os.close(fd)

    def start_run(self, identity: dict) -> None:
        """The harness's run identity (once, before any chunk)."""
        if self.identity is not None or (self.dir / "run.json").exists():
            raise EvaluatorStreamError("run identity already written")
        if identity.get("run_id") != self.run_id:
            raise EvaluatorStreamError(f"stream run_id {self.run_id!r} != run {identity.get('run_id')!r}")
        if self.experiment_id is not None and identity.get("experiment_id") != self.experiment_id:
            raise EvaluatorStreamError("stream experiment_id differs from the run's")
        self.identity = dict(identity)
        _private_write(self.dir / "run.json", json.dumps(self.identity, indent=1, sort_keys=True,
                                                         default=_json_default).encode())

    def write(self, ev: dict, transition_start: int, update_index: int | None = None) -> dict:
        """One stretch of T consecutive steps: ev = VecEnv info["ev"] stacked over steps ([T, B, ...] numpy)."""
        unknown = set(ev) - set(REC + WORLD + EV_SLOT_KEYS)
        missing = [k for k in REQUIRED if k not in ev]
        if unknown or missing:
            raise EvaluatorStreamError(f"stream fields: unknown {sorted(unknown)}, missing {missing}")
        valid = np.asarray(ev["valid"], bool)
        T, B = valid.shape[:2]
        per = valid.reshape(T, -1).sum(1).astype(np.int64)
        start = int(transition_start) + np.concatenate([[0], np.cumsum(per)[:-1]]).astype(np.int64)
        arrays = {f"rec/{k}": np.asarray(ev[k]) for k in REC if k in ev}
        arrays.update({f"world/{k}": np.asarray(ev[k]) for k in WORLD if k in ev})
        arrays.update({k: np.asarray(ev[k]) for k in EV_SLOT_KEYS})
        arrays["transition_index"] = np.repeat(start[:, None], B, axis=1)
        for k, v in arrays.items():
            if v.shape[:2] != (T, B):
                raise EvaluatorStreamError(f"{k}: leading shape {v.shape[:2]} != {(T, B)}")
        name = f"chunk-{self.n:06d}.npz"
        sha = _savez_private(self.dir / name, arrays)
        row = {"kind": "chunk", "chunk": self.n, "file": name, "sha256": sha, "T": int(T),
               "transition_start": int(transition_start), "transitions": int(per.sum()),
               "update_index": update_index, "checkpoint_before": self.last_checkpoint}
        self._append(row)
        self.n += 1
        return row

    def mark_checkpoint(self, checkpoint_sha256: str, agent_environment_transitions: int,
                        lifetime_transitions: int, targets=None) -> dict:
        """A training checkpoint taken after every chunk written so far (the harness calls this)."""
        row = {"kind": "checkpoint", "checkpoint_sha256": str(checkpoint_sha256),
               "agent_environment_transitions": int(agent_environment_transitions),
               "lifetime_transitions": int(lifetime_transitions), "targets": list(targets or []),
               "after_chunks": self.n}
        self._append(row)
        self.last_checkpoint = str(checkpoint_sha256)
        return row


def evaluation_stream_factory(root, cfg, pool, run_id: str, experiment_id: str | None = None,
                              development: bool = True):
    """For FrozenEvaluator(stream_factory=...): one evaluation stream per (checkpoint, rollout) under `root`."""
    root = Path(root)

    def make(checkpoint_sha256: str, rollout: int, checkpoint_meta: dict):
        return EvaluatorStream(root / f"eval-{checkpoint_sha256[:16]}-{int(rollout)}",
                               f"{run_id}/eval/{checkpoint_sha256[:16]}/{int(rollout)}", cfg, pool,
                               experiment_id=experiment_id, development=development, source="evaluation",
                               checkpoint=dict(checkpoint_meta, sha256=checkpoint_sha256))
    return make


# ================================================================================================ reading
class Stream:
    def __init__(self, directory, verify: bool = True):
        self.dir = Path(directory)
        self.header = json.loads((self.dir / "header.json").read_text())
        if self.header.get("schema") != SCHEMA:
            raise EvaluatorStreamError(f"{self.dir}: not a {SCHEMA} stream")
        run = self.dir / "run.json"
        self.run = json.loads(run.read_text()) if run.exists() else None
        idx = self.dir / "index.jsonl"
        self.rows = [json.loads(x) for x in idx.read_text().splitlines()] if idx.exists() else []
        self.chunk_rows = [r for r in self.rows if r["kind"] == "chunk"]
        self.checkpoints = [r for r in self.rows if r["kind"] == "checkpoint"]
        if [r["chunk"] for r in self.chunk_rows] != list(range(len(self.chunk_rows))):
            raise EvaluatorStreamError("index out of order")
        prev = None
        for r in self.chunk_rows:
            if prev is not None and r["transition_start"] != prev["transition_start"] + prev["transitions"]:
                raise EvaluatorStreamError(f"chunk {r['chunk']}: transition_start not contiguous")
            prev = r
        # supported checkpoint interval of every chunk: (last checkpoint before it, first checkpoint after it)
        after, nxt = {}, None
        for r in reversed(self.rows):
            if r["kind"] == "checkpoint":
                nxt = r["checkpoint_sha256"]
            else:
                after[r["chunk"]] = nxt
        self.interval = {r["chunk"]: (r.get("checkpoint_before"), after[r["chunk"]]) for r in self.chunk_rows}
        if verify:
            for r in self.chunk_rows:
                self._raw(r)
        self._pool = None

    def __len__(self):
        return len(self.chunk_rows)

    def _raw(self, row) -> bytes:
        raw = (self.dir / row["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise EvaluatorStreamError(f"{row['file']}: sha256 mismatch")
        return raw

    def chunk(self, i: int) -> dict:
        import io
        z = np.load(io.BytesIO(self._raw(self.chunk_rows[i])))
        return {k: z[k] for k in z.files}

    def concat(self) -> dict:
        """Every chunk's arrays concatenated over time ([T_total, ...]) plus chunk_of_step [T_total]."""
        parts = [self.chunk(i) for i in range(len(self))]
        if not parts:
            return {}
        out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        out["chunk_of_step"] = np.concatenate([np.full(p["tick"].shape[0], i, np.int64) for i, p in enumerate(parts)])
        return out

    def pool(self) -> dict:
        if self._pool is None:
            if self.header.get("pool") is None:
                raise EvaluatorStreamError("this stream has no pool.npz")
            raw = (self.dir / "pool.npz").read_bytes()
            if hashlib.sha256(raw).hexdigest() != self.header["pool"]["file_sha256"]:
                raise EvaluatorStreamError("pool.npz: sha256 mismatch")
            import io
            z = np.load(io.BytesIO(raw))
            self._pool = {k: z[k] for k in z.files}
        return self._pool

    def cfg(self):
        from ..config import WorldConfig
        return WorldConfig.from_json(json.dumps(self.header["cfg"]))


def read_stream(directory, verify: bool = True) -> Stream:
    return Stream(directory, verify=verify)


def world_episodes(stream: Stream, arrays: dict | None = None) -> list[dict]:
    """One entry per (slot, world episode) of the stream, in order of their first step: slot, pool_world,
    step_start / step_end (global steps of the concatenated stream, end exclusive), ticks, complete_start (the
    episode starts at the world's tick 0 within the stream), complete_end (a following episode start in the same slot
    is in the stream), active_transitions, first_transition_index, and the supported checkpoint interval
    (checkpoint_before of its first chunk, checkpoint_after of its last chunk; training streams)."""
    a = arrays if arrays is not None else stream.concat()
    if not a:
        return []
    tick, sw, valid = a["tick"], a["slot_world"], a["rec/valid"].astype(bool)
    Ttot, B = tick.shape
    out = []
    for b in range(B):
        starts = [0] + [int(t) for t in np.flatnonzero(tick[1:, b] == 0) + 1]
        ends = starts[1:] + [Ttot]
        for i, (s, e) in enumerate(zip(starts, ends)):
            if not np.all(np.diff(tick[s:e, b]) == 1) or not np.all(sw[s:e, b] == sw[s, b]):
                raise EvaluatorStreamError(f"slot {b} steps {s}-{e}: ticks / pool world not one episode")
            c0, c1 = int(a["chunk_of_step"][s]), int(a["chunk_of_step"][e - 1])
            out.append({"slot": b, "pool_world": int(sw[s, b]), "step_start": int(s), "step_end": int(e),
                        "ticks": int(e - s), "first_tick": int(tick[s, b]), "complete_start": bool(tick[s, b] == 0),
                        "complete_end": i < len(starts) - 1,
                        "active_transitions": int(valid[s:e, b].sum()),
                        "first_transition_index": int(a["transition_index"][s, b]),
                        "checkpoint_before": stream.interval[c0][0], "checkpoint_after": stream.interval[c1][1]})
    out.sort(key=lambda r: (r["step_start"], r["slot"]))
    return out


_REPLAY: dict = {}                     # cfg json -> jitted replay tick


def replay_episode(stream: Stream, ep: dict, arrays: dict | None = None) -> dict:
    """Exact re-simulation of one world episode of the stream (complete_start required): the pool world's initial
    state, its padded params and the recorded actions through jaxb.batch_step (the VecEnv's own step; world dynamics
    are deterministic), with every recorded field re-derived by provenance_fields and compared. Returns
    {"pool_world", "params" (unpadded, evaluator-side), "padded", "states" (pre-tick states, then the final one),
    "events" (jaxb events per tick), "mismatches" {field: count}}; detectors (gen.disc.detect.detect) run on
    (states[t], states[t + 1], events[t])."""
    import jax
    import jax.numpy as jnp

    from .. import jaxb
    if not ep["complete_start"]:
        raise EvaluatorStreamError("the episode starts before the stream (no initial state to replay from)")
    a = arrays if arrays is not None else stream.concat()
    cfg = stream.cfg()
    pool = stream.pool()
    w, b = ep["pool_world"], ep["slot"]
    p = {k[len("padded/"):]: jnp.asarray(v[w:w + 1]) for k, v in pool.items() if k.startswith("padded/")}
    s = {k[len("states/"):]: jnp.asarray(v[w:w + 1]) for k, v in pool.items() if k.startswith("states/")}
    unpadded = {k.split("/", 2)[2]: v for k, v in pool.items() if k.startswith(f"params/{w}/")}
    key = cfg.to_json()
    if key not in _REPLAY:
        def tick(p, s, act, t, wi):
            s1, events = jaxb.batch_step(cfg, p, s, act)
            ev = provenance_fields(jnp, cfg, p, s, s1, events, act, jnp.reshape(wi, (1,)), jnp.reshape(t, (1,)))
            return s1, events, ev
        _REPLAY[key] = jax.jit(tick)
    tick = _REPLAY[key]

    states, events, mism = [jax.device_get(s)], [], {}
    keys = [k for k in REC + WORLD + EV_SLOT_KEYS if (f"rec/{k}" in a or f"world/{k}" in a or k in a)
            and not k.startswith("disc_")]
    for t in range(ep["step_start"], ep["step_end"]):
        act = jnp.asarray(a["rec/actions"][t, b][None], jnp.int32)
        s, e, ev = tick(p, s, act, jnp.asarray(a["tick"][t, b]), jnp.asarray(w))
        ev = jax.device_get(ev)
        for k in keys:
            rec = a[f"rec/{k}"] if f"rec/{k}" in a else (a[f"world/{k}"] if f"world/{k}" in a else a[k])
            if not np.array_equal(np.asarray(ev[k])[0], rec[t, b]):
                mism[k] = mism.get(k, 0) + 1
        states.append(jax.device_get(s))
        events.append(jax.device_get(e))
    return {"pool_world": w, "slot": b, "params": unpadded, "padded": jax.device_get(p), "states": states,
            "events": events, "mismatches": {k: mism.get(k, 0) for k in keys}}


def trajectory_record(stream: Stream, episodes: list | None = None, arrays: dict | None = None,
                      learner_id: str | None = None):
    """A WS-DX discovery.trajectory.TrajectoryRecord of a TRAINING stream for the untargeted candidate detector
    (discovery.candidate_detector): one column per world episode (default: every episode of the stream), padded at
    the end with inactive ticks; rec = the stream's per-agent fields with rec["transition_index"] [T, B] = the exact
    lifetime index of each tick (header exact_transitions); world = the per-reaction counts; params = the unpadded
    params of each column's pool world. obs_proj (WS-DX's observation-equivalence projection, a fresh-world leak-test
    input) is not part of a training stream: header missing_fields. The checkpoint interval of every column is in
    header["columns"]; header["checkpoint"] is the interval of the whole record."""
    from ..discovery.trajectory import TRAJ_SCHEMA, TrajectoryRecord
    a = arrays if arrays is not None else stream.concat()
    eps = episodes if episodes is not None else world_episodes(stream, a)
    if not eps:
        raise EvaluatorStreamError("no episodes")
    pool = stream.pool()
    T, B = max(e["ticks"] for e in eps), len(eps)
    rec, world = {}, {}
    for k in [k for k in a if k.startswith("rec/")] + [k for k in a if k.startswith("world/")]:
        x = a[k]
        out = np.zeros((T, B) + x.shape[2:], x.dtype)
        for j, e in enumerate(eps):
            out[: e["ticks"], j] = x[e["step_start"]: e["step_end"], e["slot"]]
        (rec if k.startswith("rec/") else world)[k.split("/", 1)[1]] = out
    ti = np.zeros((T, B), np.int64)
    for j, e in enumerate(eps):
        seg = a["transition_index"][e["step_start"]: e["step_end"], e["slot"]]
        ti[: e["ticks"], j] = seg
        ti[e["ticks"]:, j] = seg[-1] if len(seg) else 0
    rec["transition_index"] = ti
    params = [{k.split("/", 2)[2]: v for k, v in pool.items() if k.startswith(f"params/{e['pool_world']}/")}
              for e in eps]
    h = stream.header
    before = [e["checkpoint_before"] for e in eps]
    after = [e["checkpoint_after"] for e in eps]
    header = {"schema": TRAJ_SCHEMA, "run_id": h["run_id"], "learner_id": learner_id or (stream.run or {}).get(
        "learner_name"), "checkpoint": {"interval": [before[0], after[-1]]}, "source": h["source"],
              "exact_transitions": bool(h.get("exact_transitions")), "cfg": h["cfg"],
              "aliases": [f"slot{e['slot']}/w{e['pool_world']}/step{e['step_start']}" for e in eps],
              "world_set": {"provenance": {"stream": str(stream.dir), "pool": h.get("pool")},
                            "content_sha256": (h.get("pool") or {}).get("content_sha256")},
              "development": bool(h.get("development", True)), "T": int(T), "missing_fields": ["obs_proj"],
              "columns": [{"slot": e["slot"], "pool_world": e["pool_world"], "step_start": e["step_start"],
                           "ticks": e["ticks"], "checkpoint_before": e["checkpoint_before"],
                           "checkpoint_after": e["checkpoint_after"]} for e in eps]}
    return TrajectoryRecord(header, rec, world, params, stream.cfg())
