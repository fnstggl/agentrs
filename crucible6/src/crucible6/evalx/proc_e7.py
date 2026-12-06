"""E7/v2 runner: multiple agents exchange signals, manipulate shared artifacts and persist records.

Procedure and criteria: crucible6/evidence/PROCEDURES.md section E7/v2 (registered: section sha256 679df678...,
registration amendments D6-27: C3 causes accepted, C9 tolerance; ruling M14 with the D6-27 erratum). Oracles:
``evalx.comm.e7oracle`` (independent of ``ref.step3``; the transitions and observations under test are passed in).

Units
* generated: E7-A, E7-B, E7-C (random controller, seed_used + 503) and E7-T (face-and-give controller, seed_used +
  607, every agent starts with 2 units of every species in carry), ``gen.generate_admitted``;
* designed (Track D): D1 bonded boulder (pooled PUSH), D2 AND-gated excitation machine (``ref.trackd3`` AND pair),
  D3 record written by an agent that then dies; 8 placement variants each (4 rotations x mirror of the whole world).

Phases: (A) worker processes run every generated unit on the reference backend (C1 i-iii, C2, C3, C6) and record
actions, utterances and per-tick canonical state / event digests; (D) designed units (C4, C5 with the kernel: a fresh
process restores a checkpoint after the writer's death and replays to the reader's perception tick); (P) checker
power, 10 fault kinds (C7); (J) jaxb replays of every trajectory (C8) and observation agreement on every tick of the
generated and E7-T trajectories (C9).

The runner refuses to generate anything unless every prerequisite is present on the tree it runs from (ref v3,
env.observe v3 with the contract 4.2 channel names, jaxb v3 step, jaxb.observe_v3, the schema3 patch);
pilot / quick scales may run with some prerequisites missing (the affected criteria are reported "not evaluated").
Evaluation seeds (8,500,000+ / 8,800,000+) are used only at full scale; pilot and quick scales use 9,850,000+.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib
import inspect
import json
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .. import rng, schema
from ..config import M2Config, M3Config, SensorProfile, WorldConfig
from ..kernel import canon
from . import provenance as P
from .comm import e7oracle as O
from .common import Context, _safe_call, criterion, events_digest, jsonl_write
from .worlds import pool_map

VERSION = "E7/v2"
_DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))
TURN_L, TURN_R, MOVE, WAIT = schema.A_TURN_L, schema.A_TURN_R, schema.A_MOVE, schema.A_WAIT

SEED_BASE = {"E7-A": 8_500_000, "E7-B": 8_600_000, "E7-C": 8_700_000, "E7-T": 8_800_000}
PILOT_SEED_BASE = {"E7-A": 9_850_000, "E7-B": 9_860_000, "E7-C": 9_870_000, "E7-T": 9_880_000}
CTRL_OFFSET = {"random": 503, "give": 607}
PLANS = {"full": {"worlds": 10, "ticks": 300, "variants": 8},
         "pilot": {"worlds": 2, "ticks": 120, "variants": 8},
         "quick": {"worlds": 1, "ticks": 25, "variants": 2}}
MINIMUMS = {"C1": {"delivered_pairs": 5000, "range_non_deliveries": 5000, "line_of_sight_blocks": 200,
                   "hear_far_deliveries": 500},
            "C2": {"paid_checked": 5000, "unaffordable": 30},
            "C6": {"transfer_e_ok": 400, "transfer_m_ok": 400, "transfer_failed": 100}}
FAULT_KINDS = ("symbol_altered", "out_of_range_shown", "los_blocked_delivered", "utterance_charged_twice",
               "transfer_creates_energy", "recv_off_by_one", "mark_erased_after_restore", "heard_count_off_by_one",
               "utterance_heat_on_neighbour", "non_energy_change_outside_cone")


# ============================================================================================== configurations
def build_cfg(name: str) -> WorldConfig:
    if name == "E7-A":
        return WorldConfig(n_symbols=4, n_agents=6, m2=M2Config(), m3=M3Config())
    if name == "E7-B":
        return WorldConfig(n_symbols=4, n_agents=6, m2=M2Config(),
                           m3=M3Config(bandwidth=3, comm_range=5, profiles=(SensorProfile(), SensorProfile(radius=1)),
                                       agent_profile=(0, 1, 0, 1, 0, 1)))
    if name == "E7-C":
        return WorldConfig(n_symbols=4, n_agents=8, m2=M2Config(), m3=M3Config(comm_range=-1))
    if name == "E7-T":
        return WorldConfig(height=12, width=12, n_symbols=4, n_agents=8, m2=M2Config(), m3=M3Config(comm_range=3))
    raise ValueError(name)


def _bw(cfg) -> int:
    return O.bandwidth(cfg)


def _n_actions(cfg) -> int:
    return int(schema.n_actions(cfg))


def _a_transfer_e(cfg) -> int:
    from ..gen import schema3
    return int(schema3.a_transfer_e(cfg))


def _a_transfer_m(cfg, k: int) -> int:
    from ..gen import schema3
    return int(schema3.a_transfer_m(cfg, k))


# ============================================================================================== backends
class _Skip(Exception):
    pass


@dataclass
class Backends:
    """Everything under test, behind one adapter (tests inject fakes)."""
    step_ref: Callable                  # (cfg, params, state, actions, utter) -> (state, events)
    step_envfree: Callable              # same, step 6 skipped (ref.step3.step_v3(..., environment=False))
    inbox: Callable                     # (cfg, params, state) -> int[receiver, sender, B]
    observe_ref: Callable | None = None     # (cfg, params, state) -> {"grid": [A, V, V, C], "vec": [A, F]}
    obs_names: Callable | None = None       # cfg -> (grid channel names, vec field names)
    step_jax: Callable | None = None        # as step_ref (numpy in, numpy out)
    observe_jax: Callable | None = None     # as observe_ref
    status: dict = field(default_factory=dict)


def _git_last(path: str) -> str | None:
    r = subprocess.run(["git", "-C", str(P.C6_DIR), "log", "-1", "--format=%H", "--", path], capture_output=True,
                       text=True)
    return r.stdout.strip() or None


def _probe_cfg():
    return build_cfg("E7-A")


def detect_backends(jax: bool = True) -> Backends:
    """Find the real implementations; status[name] = {"present", "detail", "commit"} for each prerequisite.
    ``jax=False`` (worker processes of the reference phase) skips importing JAX."""
    from .. import ref
    st = {}
    try:
        from ..ref import step3
        ok = "utter" in inspect.signature(ref.step).parameters and hasattr(step3, "step_v3")
        st["ref_v3"] = {"present": bool(ok), "detail": "ref.step(utter=...), ref.step3.step_v3"}
    except Exception as e:                                       # noqa: BLE001
        st["ref_v3"] = {"present": False, "detail": repr(e)[:200]}
    from ..ref.step3 import inbox as _inbox, step_v3
    B = Backends(step_ref=lambda c, p, s, a, u: ref.step(c, p, s, a, utter=u),
                 step_envfree=lambda c, p, s, a, u: step_v3(c, p, s, a, utter=u, environment=False),
                 inbox=lambda c, p, s: _inbox(c, p, s))
    # env.observe v3 (EL): the layout is schema's (EL-V3-1 appends the contract 4.2 names); the reference
    # observation must accept the sensing input and produce exactly that layout on a probe v3 world
    try:
        obsm = importlib.import_module("crucible6.env.observe")
        pub = importlib.import_module("crucible6.env.public")
        cfg = _probe_cfg()
        g, v = ref_obs_names(cfg)
        need_g, need_v = ("unseen", "msg_0_0", "assay"), ("own_utter_0_0", "recv_energy", "recv_units", "compass_0")
        names_ok = all(n in g for n in need_g) and all(n in v for n in need_v)
        api_ok = hasattr(pub, "sensing_v3") and "sensing" in inspect.signature(obsm.observe).parameters
        shape_ok = False
        if names_ok and api_ok:
            from .. import gen
            pp = gen.generate(cfg, 9_999_999)
            o = _observe_ref(obsm, pub, cfg, pp, gen.initial_state(cfg, pp, 9_999_999))
            shape_ok = o["grid"].shape[-1] == len(g) and o["vec"].shape[-1] == len(v)
        ok = names_ok and api_ok and shape_ok
        st["env_observe_v3"] = {"present": bool(ok), "detail": (
            f"schema layout with 4.2 names: {names_ok}; observe(..., sensing=env.public.sensing_v3(...)): {api_ok}; "
            f"output matches the schema layout on a probe world: {shape_ok}")}
        if ok:
            B.obs_names = ref_obs_names
            B.observe_ref = lambda c, p, s: _observe_ref(obsm, pub, c, p, s)
    except Exception as e:                                       # noqa: BLE001
        st["env_observe_v3"] = {"present": False, "detail": repr(e)[:200]}
    # jaxb v3 step and observe_v3 (WS-M)
    if not jax:
        st["jaxb_v3_step"] = {"present": None, "detail": "not probed (reference-phase worker)"}
        st["jaxb_observe_v3"] = {"present": None, "detail": "not probed (reference-phase worker)"}
    try:
        if not jax:
            raise _Skip()
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        J = importlib.import_module("crucible6.jaxb")
        ok = "utter" in inspect.signature(J.step).parameters
        st["jaxb_v3_step"] = {"present": bool(ok), "detail": "jaxb.step(..., utter)"}
        if ok:
            B.step_jax = lambda c, p, s, a, u: _jax_step(J, c, p, s, a, u)
        try:
            ov = importlib.import_module("crucible6.jaxb.observe_v3")
            st["jaxb_observe_v3"] = {"present": hasattr(ov, "observe_batch"), "detail": "jaxb.observe_v3.observe_batch"}
            if hasattr(ov, "observe_batch"):
                B.observe_jax = lambda c, p, s: _jax_observe(J, ov, c, p, s)
        except Exception as e:                                   # noqa: BLE001
            st["jaxb_observe_v3"] = {"present": False, "detail": repr(e)[:200]}
    except _Skip:
        pass
    except Exception as e:                                       # noqa: BLE001
        st["jaxb_v3_step"] = {"present": False, "detail": repr(e)[:200]}
        st.setdefault("jaxb_observe_v3", {"present": False, "detail": "jaxb not importable"})
    # schema3 patch: WorldConfig.m3 and v3 canon header
    try:
        from .. import config as C
        cfg = _probe_cfg()
        ok = "m3" in {f.name for f in dataclasses.fields(C.WorldConfig)} and C.schema_version(cfg) == 3
        st["schema3_patch"] = {"present": bool(ok), "detail": "WorldConfig.m3, schema_version(cfg) == 3"}
    except Exception as e:                                       # noqa: BLE001
        st["schema3_patch"] = {"present": False, "detail": repr(e)[:200]}
    paths = {"ref_v3": "src/crucible6/ref/step3.py", "env_observe_v3": "src/crucible6/env/observe.py",
             "jaxb_v3_step": "src/crucible6/jaxb/core.py", "jaxb_observe_v3": "src/crucible6/jaxb/observe_v3.py",
             "schema3_patch": "src/crucible6/config.py"}
    for k, pth in paths.items():
        st[k]["commit"] = _git_last(pth)
    B.status = st
    return B


def ref_obs_names(cfg):
    """The observation layout: schema.obs_grid_channels / obs_vec_fields (v1 + v2 + the appended v3 names, EL-V3-1)."""
    return list(schema.obs_grid_channels(cfg)), list(schema.obs_vec_fields(cfg))


def _observe_ref(obsm, pub, cfg, params, state):
    from .. import gen
    pp = pub.public_params(params) if hasattr(pub, "public_params") else gen.public_params(params)
    o = obsm.observe(np, cfg, pp, state, sensing=pub.sensing_v3(cfg, params, state))
    return {"grid": np.asarray(o["grid"]), "vec": np.asarray(o["vec"])}


def _jax_step(J, cfg, params, state, actions, utter):
    s, e = J.step(cfg, J.params_to_jax(cfg, params), J.state_to_jax(cfg, state), np.asarray(actions, np.int32),
                  np.asarray(utter, np.int32))
    return {k: np.asarray(v) for k, v in s.items()}, {k: np.asarray(v) for k, v in e.items()}


def _jax_observe(J, ov, cfg, params, state):
    o = ov.observe_batch(cfg, J.stack([J.params_to_jax(cfg, params)]), J.stack([J.state_to_jax(cfg, state)]))
    return {"grid": np.asarray(o["grid"])[0], "vec": np.asarray(o["vec"])[0]}


REQUIRED = ("ref_v3", "env_observe_v3", "jaxb_v3_step", "jaxb_observe_v3", "schema3_patch")
INDEPENDENCE = {
    "oracle": "evalx.comm.e7oracle is written by workstream N from the contract text (v3 3.5-3.10, 4.2, rulings M12-M14);"
              " it never imports ref.step3, env.observe or jaxb (the implementations under test are passed in)",
    "disclosures": [
        "EL (author of the reference env.observe v3) disclosed that it opened evalx/comm/e7oracle.py once (the function "
        "list and check_delivery only) before being told not to; it did not read the placement or decoding code "
        "(expected_message_obs, check_message_obs). Reported by the lead, 2026-12-06."],
}


def check_prerequisites(pilot: bool) -> str | None:
    """The accept runner's pre-generation refusal hook: None when the run may start."""
    if pilot:
        return None
    st = detect_backends().status
    missing = [k for k in REQUIRED if not st.get(k, {}).get("present")]
    return f"E7/v2 prerequisites missing: {missing}" if missing else None


# ============================================================================================== controllers
def _u(seed: int, tick: int, idx: np.ndarray) -> np.ndarray:
    return rng.hash4(np, np.uint32(seed & 0xFFFFFFFF), np.int64(tick), rng.STREAM_LEARNER,
                     idx.astype(np.uint32)).astype(np.float64) / 4294967296.0


def _utterances(cfg, seed: int, t: int) -> np.ndarray:
    A, B, S = cfg.n_agents, _bw(cfg), cfg.n_symbols
    u = _u(seed, t, np.arange(A * B * 2) + 100).reshape(A, B, 2)
    return np.where(u[..., 0] < 0.5, 1 + np.minimum((u[..., 1] * S).astype(int), S - 1), 0).astype(np.int32)


def random_controller(cfg, seed: int):
    """Registered random controller: per agent, with probability 1/4 a TRANSFER id (uniform over TRANSFER_E and the
    K TRANSFER_M(k)), else an action id uniform over all v3 ids; each utterance position non-silent with
    probability 1/2, symbol uniform in [1, S]. State-independent."""
    A, K, n = cfg.n_agents, cfg.chemistry.n_species, _n_actions(cfg)
    tr_ids = [_a_transfer_e(cfg)] + [_a_transfer_m(cfg, k) for k in range(K)]

    def ctrl(state):
        t = int(state["tick"])
        u = _u(seed, t, np.arange(A * 3)).reshape(A, 3)
        a = np.where(u[:, 0] < 0.25, np.array(tr_ids)[np.minimum((u[:, 1] * len(tr_ids)).astype(int), len(tr_ids) - 1)],
                     np.minimum((u[:, 2] * n).astype(int), n - 1)).astype(np.int32)
        return a, _utterances(cfg, seed, t)
    return ctrl


def give_controller(cfg, seed: int):
    """Registered face-and-give controller (E7-T)."""
    A, K, n = cfg.n_agents, cfg.chemistry.n_species, _n_actions(cfg)
    te = _a_transfer_e(cfg)

    def ctrl(state):
        t = int(state["tick"])
        u = _u(seed, t, np.arange(A * 4)).reshape(A, 4)
        pos, alive = np.asarray(state["agent_pos"]), np.asarray(state["agent_alive"])
        occ = {(int(pos[j, 0]), int(pos[j, 1])) for j in range(A) if alive[j]}
        a = np.zeros(A, np.int32)
        for i in range(A):
            if not alive[i]:
                continue
            tg = [d for d, (dy, dx) in enumerate(_DIRS) if (int(pos[i, 0]) + dy, int(pos[i, 1]) + dx) in occ]
            if tg and u[i, 0] < 0.8:
                d, cur = tg[0], int(state["agent_dir"][i])
                if cur == d:
                    ks = np.flatnonzero(np.asarray(state["agent_carry"])[i] > 0)
                    a[i] = _a_transfer_m(cfg, int(ks[0])) if (len(ks) and u[i, 1] < 0.5) else te
                else:
                    a[i] = TURN_R if (d - cur) % 4 == 1 else TURN_L
            else:
                a[i] = MOVE if u[i, 2] < 0.5 else min(int(u[i, 3] * n), n - 1)
        return a, _utterances(cfg, seed, t)
    return ctrl


# ============================================================================================== C6: TRANSFER turns
@contextlib.contextmanager
def transfer_probe(cfg, turns: list):
    """Record every TRANSFER turn of the agent phase (world values right before and after the agent's own action)
    by wrapping ref.step3.make_handler for the duration (evaluator-side instrumentation; the transition is
    unchanged)."""
    from ..ref import step3
    orig = step3.make_handler
    K = cfg.chemistry.n_species
    te = _a_transfer_e(cfg)
    tm0 = _a_transfer_m(cfg, 0)

    def snap(w, i):
        y, x = int(w.pos[i, 0]) + _DIRS[int(w.dir[i])][0], int(w.pos[i, 1]) + _DIRS[int(w.dir[i])][1]
        j = next((k for k in range(len(w.alive)) if k != i and w.alive[k] == 1 and int(w.pos[k, 0]) == y
                  and int(w.pos[k, 1]) == x), None)
        return {"energy": w.energy.copy(), "carry": w.carry.copy(), "heat": w.heat.copy(),
                "recv_e": w.v3_recv_energy.copy(), "recv_u": w.v3_recv_units.copy(), "target": j, "front": (y, x),
                "utter_next": np.array(w.v3_utter_next[i], copy=True)}

    def make(cfg_, base, utter):
        inner = orig(cfg_, base, utter)

        def act(w, params, i, a, signal_next, rx_agent_count):
            a = int(a)
            if not (a == te or tm0 <= a < tm0 + K):
                return inner(w, params, i, a, signal_next, rx_agent_count)
            pre = snap(w, i)
            ok = inner(w, params, i, a, signal_next, rx_agent_count)
            post = snap(w, i)
            turns.append({"i": int(i), "a": a, "kind": "E" if a == te else "M", "k": a - tm0 if a != te else None,
                          "pos_i": (int(w.pos[i, 0]), int(w.pos[i, 1])), "pre": pre, "post": post, "ok": int(ok),
                          "utter": None if utter is None else np.array(np.asarray(utter)[i], copy=True)})
            return ok
        return act
    step3.make_handler = make
    try:
        yield turns
    finally:
        step3.make_handler = orig


def check_transfer_turn(cfg, params, rec) -> list[str]:
    """Contract 3.7 for one TRANSFER turn (values in the world right before / after the agent's own action)."""
    m3 = cfg.m3
    i, pre, post = rec["i"], rec["pre"], rec["post"]
    cost = int(m3.transfer_cost)
    e0 = int(pre["energy"][i])
    exp_e = pre["energy"].astype(np.int64).copy()
    exp_c = pre["carry"].astype(np.int64).copy()
    exp_h = pre["heat"].astype(np.int64).copy()
    exp_re, exp_ru = pre["recv_e"].astype(np.int64).copy(), pre["recv_u"].astype(np.int64).copy()
    ok = 0
    if e0 >= cost:
        exp_e[i] -= cost
        exp_h[rec["pos_i"]] += cost
        j = pre["target"]
        if m3.transfer and j is not None:
            if rec["kind"] == "M":
                k = rec["k"]
                n = min(cfg.grasp_units, int(exp_c[i, k]), cfg.carry_cap - int(exp_c[j].sum()))
                if n > 0:
                    exp_c[i, k] -= n
                    exp_c[j, k] += n
                    exp_ru[j] += n
                    ok = 1
            else:
                n = min(int(m3.transfer_energy), int(exp_e[i]) - 1)
                if n > 0:
                    exp_e[i] -= n
                    exp_e[j] += n
                    excess = max(0, int(exp_e[j]) - cfg.agent_energy_cap)
                    if excess:
                        exp_e[j] -= excess
                        exp_h[pre["front"]] += excess              # cap excess -> heat at the receiver's cell
                    exp_re[j] += n - excess
                    ok = 1
    # contract 3.5: the agent's own utterance is charged right after its action, all or nothing
    exp_utter = np.zeros_like(np.asarray(post["utter_next"]))
    u = rec.get("utter")
    if u is not None and np.asarray(u).any():
        c_u = int((np.asarray(u) > 0).sum()) * int(m3.utter_cost)
        if int(exp_e[i]) >= c_u:
            exp_e[i] -= c_u
            exp_h[rec["pos_i"]] += c_u
            exp_utter = np.asarray(u)
    bad = []
    if not np.array_equal(np.asarray(post["utter_next"]), exp_utter):
        bad.append("utterance")
    for name, exp, got in (("energy", exp_e, post["energy"]), ("carry", exp_c, post["carry"]),
                           ("heat", exp_h, post["heat"]), ("recv_energy", exp_re, post["recv_e"]),
                           ("recv_units", exp_ru, post["recv_u"])):
        if not np.array_equal(np.asarray(got, np.int64), exp):
            bad.append(name)
    if int(rec["ok"]) != ok:
        bad.append("ok")
    return bad


def check_transfer_tick(cfg, params, s0, s_prev, s_next, events, turns) -> Counter:
    """C6 for one tick: every TRANSFER turn obeys 3.7; recv fields after the tick equal what was received at the
    turns; exact energy and atom identities (from the unit's initial state)."""
    from .. import ref
    out = Counter()
    recv_e = np.zeros(cfg.n_agents, np.int64)
    recv_u = np.zeros(cfg.n_agents, np.int64)
    for rec in turns:
        if check_transfer_turn(cfg, params, rec):
            out["transfer_turn_mismatch"] += 1
        if rec["ok"]:
            out["transfer_e_ok" if rec["kind"] == "E" else "transfer_m_ok"] += 1
        else:
            out["transfer_failed"] += 1                      # turns are recorded for alive agents only
        recv_e += rec["post"]["recv_e"].astype(np.int64) - rec["pre"]["recv_e"].astype(np.int64)
        recv_u += rec["post"]["recv_u"].astype(np.int64) - rec["pre"]["recv_u"].astype(np.int64)
    if not (np.array_equal(np.asarray(s_next["agent_recv_energy"], np.int64), recv_e) and
            np.array_equal(np.asarray(s_next["agent_recv_units"], np.int64), recv_u)):
        out["recv_mismatch"] += 1
    rep = ref.invariants(cfg, params, s0, s_next)
    if not (rep["energy_ok"] and rep["atoms_ok"]):
        out["identity_violation"] += 1
    return out


# ============================================================================================== generated units
def _digest_state(cfg, s) -> bytes:
    return canon.state_digest(s, cfg)


def unit_task(task: dict) -> dict:
    from .. import gen
    from .common import save_world
    B = task.get("backends") or detect_backends(jax=False)
    cfg = build_cfg(task["config"])
    params, state0, rep, used = gen.generate_admitted(cfg, task["seed"])
    if task["config"] == "E7-T":
        state0 = dict(state0, agent_carry=np.full_like(state0["agent_carry"], 2))
    ctrl = (give_controller if task["config"] == "E7-T" else random_controller)(
        cfg, (int(used) + CTRL_OFFSET["give" if task["config"] == "E7-T" else "random"]) & 0xFFFFFFFF)
    T, A, Bw = task["ticks"], cfg.n_agents, _bw(cfg)
    R = int(params["rx_reactants"].shape[0])
    acts = np.zeros((T, A), np.int32)
    utts = np.zeros((T, A, Bw), np.int32)
    sd = np.zeros((T, 32), np.uint8)
    ed = np.zeros((T, 32), np.uint8)
    c1, c2, c3, c6, causes, deaths = Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
    examples = []
    cost_checks = task["config"] != "E7-T"
    names = B.obs_names(cfg) if B.obs_names else None
    rec_app = bool(task.get("record_applicable"))
    app: dict = {k: [] for k in FAULT_KINDS} if rec_app else {}
    s = state0
    for t in range(T):
        a, u = ctrl(s)
        acts[t], utts[t] = a, u
        turns: list = []
        with transfer_probe(cfg, turns):
            s1, ev = B.step_ref(cfg, params, s, a, u)
        c6.update(check_transfer_tick(cfg, params, state0, s, s1, ev, turns))
        if rec_app:
            _record_applicability(cfg, params, s, s1, turns, cost_checks, t, app)
        if cost_checks:
            c1.update(O.check_delivery(cfg, params, s1, ev, impl_inbox=B.inbox(cfg, params, s1)))
            if B.observe_ref is not None:
                o = B.observe_ref(cfg, params, s1)
                r2 = O.check_message_obs(cfg, params, s1, o["grid"], o["vec"], names[0], names[1])
                c1["observation_mismatches"] += r2["mismatches"]
                c1["observation_ticks_checked"] += 1
            for i in np.flatnonzero((np.asarray(s["agent_alive"]) == 1) & (u > 0).any(axis=1)):
                ra = O.cost_local(B.step_envfree, cfg, params, s, a, u, int(i))
                rb = O.cost_full(B.step_ref, cfg, params, s, a, u, int(i))
                if rec_app and ra["kind"] == "exact" and (not app["utterance_charged_twice"] or
                                                          app["utterance_charged_twice"][-1][0] != t):
                    for k_ in ("utterance_charged_twice", "utterance_heat_on_neighbour",
                               "non_energy_change_outside_cone"):
                        app[k_].append((t, int(i)))
                c2[ra["kind"]] += 1
                c3[rb["kind"]] += 1
                causes.update(rb["causes"])
                if ra["kind"] == "expected_death":
                    deaths["expected_death"] += 1
                if (ra["kind"] == "fail" or rb["kind"] == "fail") and len(examples) < 10:
                    examples.append({"tick": t, "speaker": int(i), "a": ra, "b": {k: v for k, v in rb.items()
                                                                                 if k != "causes"}})
        sd[t] = np.frombuffer(_digest_state(cfg, s1), np.uint8)
        ed[t] = np.frombuffer(events_digest(ev, R), np.uint8)
        s = s1
    stem = f"{task['config']}-{used}"
    raw = task["raw_dir"]
    os.makedirs(os.path.join(raw, "worlds"), exist_ok=True)
    os.makedirs(os.path.join(raw, "trajectories"), exist_ok=True)
    save_world(os.path.join(raw, "worlds", stem + ".npz"), params, state0)
    np.savez(os.path.join(raw, "trajectories", stem + ".npz"), actions=acts, utter=utts, state_digest=sd,
             events_digest=ed)
    return {"config": task["config"], "seed": task["seed"], "seed_used": int(used), "ticks": T,
            "world_file": f"worlds/{stem}.npz", "trajectory_file": f"trajectories/{stem}.npz", "n_reactions": R,
            "c1": dict(c1), "c2": dict(c2), "c3": dict(c3), "c3_causes": dict(causes), "c6": dict(c6),
            "examples": examples, **({"applicable": app} if rec_app else {})}


def _record_applicability(cfg, params, s, s1, turns, generated: bool, t: int, app: dict) -> None:
    """E7/v3 C7: the fault kinds with an applicable event at this (unit, tick) (PROCEDURES.md E7/v3), from the real
    transition s -> s1. Entries are (tick, speaker); speaker -1 where none is needed. The three utterance-cost kinds
    are recorded by the caller (they need the check-a result)."""
    if any(r["ok"] and r["kind"] == "E" for r in turns):
        app["transfer_creates_energy"].append((t, -1))
    if any(r["ok"] for r in turns):
        app["recv_off_by_one"].append((t, -1))
    if not generated:
        return
    r, blocked = O.reach(cfg, params, s1)
    sp = O.speaking(cfg, s1)
    alive = np.asarray(s1["agent_alive"]) == 1
    if (r & sp[:, None]).any():
        app["symbol_altered"].append((t, -1))
    if (blocked & sp[:, None]).any():
        app["los_blocked_delivered"].append((t, -1))
    if alive.any():
        app["heard_count_off_by_one"].append((t, -1))
    if cfg.m3.comm_range >= 0:
        pos = np.asarray(s1["agent_pos"]).astype(int)
        if any(int(np.abs(pos[i] - pos[j]).max()) > cfg.m3.comm_range
               for i in np.flatnonzero(sp) for j in np.flatnonzero(alive) if i != j):
            app["out_of_range_shown"].append((t, -1))


# ============================================================================================== designed units
def transform_world(cfg, params: dict, state: dict, variant: int):
    """Variant v: mirror (left-right) if v >= 4, then v % 4 clockwise quarter turns, of the whole designed world
    (grids, bonds, sun, sources, agent positions and headings)."""
    k, mirror = variant % 4, variant >= 4
    H, W = cfg.height, cfg.width
    cell = lambda y, x: (y, x)                                      # noqa: E731
    dmap = list(range(4))

    def compose(f, g):
        return lambda y, x: g(*f(y, x))
    h, w = H, W
    if mirror:
        cell = compose(cell, lambda y, x, w=w: (y, w - 1 - x))
        dmap = [{0: 0, 1: 3, 2: 2, 3: 1}[d] for d in dmap]
    for _ in range(k):
        cell = compose(cell, lambda y, x, h=h: (x, h - 1 - y))
        dmap = [(d + 1) % 4 for d in dmap]
        h, w = w, h
    cfg2 = dataclasses.replace(cfg, height=h, width=w)

    def grid(a):
        a = np.asarray(a)
        out = np.zeros((h, w) + a.shape[2:], a.dtype)
        for y in range(H):
            for x in range(W):
                out[cell(y, x)] = a[y, x]
        return out
    s2 = {k_: np.array(v, copy=True) for k_, v in state.items()}
    for f_ in ("cell_terrain", "cell_matter", "cell_heat", "cell_excite", "cell_mark"):
        if f_ in s2:
            s2[f_] = grid(state[f_])
    if "cell_bond" in s2:
        b = np.asarray(state["cell_bond"])
        nb = np.zeros((h, w, 2), b.dtype)
        for y in range(H):
            for x in range(W):
                for ch, (dy, dx) in ((0, (0, 1)), (1, (1, 0))):
                    sv = int(b[y, x, ch])
                    if sv and y + dy < H and x + dx < W:
                        a2, b2 = cell(y, x), cell(y + dy, x + dx)
                        lo, hi = (a2, b2) if (a2[0], a2[1]) <= (b2[0], b2[1]) else (b2, a2)
                        nb[lo[0], lo[1], 0 if hi[0] == lo[0] else 1] = sv
        s2["cell_bond"] = nb
    pos = np.asarray(state["agent_pos"])
    s2["agent_pos"] = np.array([cell(int(y), int(x)) for y, x in pos], np.int32).reshape(pos.shape)
    s2["agent_dir"] = np.array([dmap[int(d)] for d in np.asarray(state["agent_dir"])], np.int32)
    p2 = {k_: np.array(v, copy=True) for k_, v in params.items()}
    if "sun" in p2:
        p2["sun"] = grid(params["sun"])
    if "src_y" in p2 and np.asarray(params["src_y"]).size:
        ys = [cell(int(y), int(x)) for y, x in zip(params["src_y"], params["src_x"])]
        p2["src_y"] = np.array([c[0] for c in ys], params["src_y"].dtype)
        p2["src_x"] = np.array([c[1] for c in ys], params["src_x"].dtype)
    return cfg2, p2, s2, cell, dmap


def _silent(cfg):
    return np.zeros((cfg.n_agents, _bw(cfg)), np.int32)


def design_d1():
    from ..gen.handmade import set_bond, tiny_config, tiny_params, tiny_state
    cfg = tiny_config(H=12, W=12, n_agents=2, n_species=2, n_atoms=2, n_symbols=4, m2=M2Config(law_conditions=False),
                      m3=M3Config(), agent_energy_cap=4000)
    p = tiny_params(cfg, [[1, 0], [0, 1]], mu=(10, 10), mass=(1, 50), v2={"species_bond_aff": [0, 3]})
    m = np.zeros((12, 12, 2), np.int32)
    m[5, 5, 1] = m[6, 5, 1] = 12                                   # 2 cells x 12 units x mass 50 = 1200 in (800, 1600]
    s0 = tiny_state(cfg, matter=m, agents=[dict(pos=(5, 4), dir=1, energy=1000), dict(pos=(6, 4), dir=1, energy=1000)])
    set_bond(s0, (5, 5), (6, 5), 1)
    return cfg, p, s0


def _tracker_users(cfg, s0, steps, cell_of_interest):
    from ..artifacts.spec import ArtifactSpec
    from ..artifacts.tracker import Tracker
    tr = Tracker(ArtifactSpec.from_config(cfg))
    ts = tr.init(s0)
    for s1, ev in steps:
        ts, _ = tr.step(ts, s1, ev)
    last = steps[-1][0]
    summ = tr.summary(ts, last)
    for aid, info in summ.items():
        bb = info.get("bbox")
        if bb and bb[0] <= cell_of_interest[0] <= bb[2] and bb[1] <= cell_of_interest[1] <= bb[3]:
            return {int(k): int(v) for k, v in info["users"].items()}
    return {}


def run_d1(variant: int, B: Backends) -> dict:
    from .. import ref
    cfg0, p0, s00 = design_d1()
    cfg, p, s0, cell, dmap = transform_world(cfg0, p0, s00, variant)
    push = schema.a_push(cfg)
    mass_sp = np.asarray(p["species_mass"]).astype(np.int64)
    bcells = sorted(map(tuple, np.argwhere(np.asarray(s0["cell_matter"])[:, :, 1] > 0).tolist()))
    mass = int(sum(int(np.asarray(s0["cell_matter"])[y, x] @ mass_sp) for y, x in bcells))
    d = int(s0["agent_dir"][0])
    out = {"variant": variant, "mass": mass, "trajectories": []}
    # single pooled intent
    s1, ev = B.step_ref(cfg, p, s0, np.array([push, WAIT], np.int32), _silent(cfg))
    where = sorted(map(tuple, np.argwhere(np.asarray(s1["cell_matter"])[:, :, 1] > 0).tolist()))
    e_single = int(s00["agent_energy"][0]) - cfg.basal_cost - cfg.m2.push_cost
    out["single_fails"] = bool(where == bcells and int(ev["ok"][0]) == 0 and int(s1["agent_energy"][0]) == e_single
                               and ref.invariants(cfg, p, s0, s1)["ok"])
    out["trajectories"].append(("single", [np.array([push, WAIT], np.int32)], [_silent(cfg)]))
    # two simultaneous intents
    s2, ev2 = B.step_ref(cfg, p, s0, np.array([push, push], np.int32), _silent(cfg))
    moved = sorted(map(tuple, np.argwhere(np.asarray(s2["cell_matter"])[:, :, 1] > 0).tolist()))
    dy, dx = _DIRS[d]
    want = sorted((y + dy, x + dx) for y, x in bcells)
    w_ = 1 + (mass >> (cfg.m2.push_mass_shift + 1))
    e_joint = int(s00["agent_energy"][0]) - cfg.basal_cost - cfg.m2.push_cost - w_
    bond_kept = int(np.asarray(s2["cell_bond"]).sum()) == int(np.asarray(s0["cell_bond"]).sum())
    out["joint_moves"] = bool(moved == want and ev2["ok"].tolist() == [1, 1] and bond_kept and
                              np.asarray(s2["agent_energy"]).tolist() == [e_joint, e_joint] and
                              ref.invariants(cfg, p, s0, s2)["ok"])
    out["work_each"] = w_
    users = _tracker_users(cfg, s0, [(s2, ev2)], want[0])
    out["users"] = users
    out["tracker_both_users"] = users.get(0, 0) > 0 and users.get(1, 0) > 0
    out["trajectories"].append(("joint", [np.array([push, push], np.int32)], [_silent(cfg)]))
    out["pass"] = out["single_fails"] and out["joint_moves"] and out["tracker_both_users"]
    out["_world"] = (cfg, p, s0)
    return out


def run_d2(variant: int, B: Backends, T: int = 100, pulses=tuple(range(10, 90, 10))) -> dict:
    from .. import ref
    from ..ref.trackd3 import build_and_pair
    cfg0, p0, s00, _ = build_and_pair(0)
    cfg, p, s0, cell, dmap = transform_world(cfg0, p0, s00, variant)
    act = schema.a_activate(cfg)
    chamber = cell(8, 15)
    single = [p_ for p_ in range(5, 5 + 5 * 2 * len(pulses), 5)][:2 * len(pulses)]

    def episode(plan0, plan1):
        s, conv, steps, A_, U_ = s0, 0, [], [], []
        inv_ok = True
        for t in range(T):
            a = np.array([act if t in plan0 else WAIT, act if t in plan1 else WAIT], np.int32)
            s1, ev = B.step_ref(cfg, p, s, a, _silent(cfg))
            inv_ok &= ref.invariants(cfg, p, s0, s1)["ok"]
            conv += int(np.asarray(ev["rx_cell_count"]).sum())
            steps.append((s1, ev))
            A_.append(a)
            U_.append(_silent(cfg))
            s = s1
        return conv, steps, A_, U_, inv_ok
    cj, steps, Aj, Uj, okj = episode(set(pulses), set(pulses))
    cs, _, As, Us, oks = episode(set(single), set())
    users = _tracker_users(cfg, s0, steps, chamber)
    out = {"variant": variant, "conversions_coincident": cj, "conversions_single": cs,
           "activations": {"coincident": 2 * len(pulses), "single": len(single)}, "users": users,
           "invariants_ok": bool(okj and oks)}
    out["tracker_both_users"] = users.get(0, 0) > 0 and users.get(1, 0) > 0
    out["pass"] = cj >= 1 and cs == 0 and out["tracker_both_users"] and out["invariants_ok"]
    out["trajectories"] = [("coincident", Aj, Uj), ("single", As, Us)]
    out["_world"] = (cfg, p, s0)
    return out


MARK_V = 2


def design_d3():
    from ..gen.handmade import tiny_config, tiny_params, tiny_state
    cfg = tiny_config(H=12, W=12, n_agents=2, n_species=2, n_atoms=2, n_symbols=4, m2=M2Config(law_conditions=False),
                      m3=M3Config(push_pool=False))
    p = tiny_params(cfg, [[1, 0], [0, 1]], mu=(10, 10), mass=(2, 3), mobility=(0, 0))
    m = np.zeros((12, 12, 2), np.int32)
    m[6, 4, 0] = 3                                                 # the record's carrier: immobile, not solid
    s0 = tiny_state(cfg, matter=m, agents=[dict(pos=(6, 3), dir=1, energy=6), dict(pos=(6, 10), dir=3, energy=1000)])
    return cfg, p, s0, (6, 4)


def d3_policy(cfg, cell_m):
    mark = schema.a_mark(cfg, MARK_V)

    def pol(state):
        a = np.zeros(cfg.n_agents, np.int32)
        alive = np.asarray(state["agent_alive"])
        if alive[0]:
            a[0] = mark if int(state["tick"]) == 0 else WAIT
        if alive[1] and not alive[0]:
            py, px = (int(v) for v in np.asarray(state["agent_pos"])[1])
            dy, dx = cell_m[0] - py, cell_m[1] - px
            if max(abs(dy), abs(dx)) > 2:
                want = (2 if dy > 0 else 0) if abs(dy) >= abs(dx) else (1 if dx > 0 else 3)
                cur = int(state["agent_dir"][1])
                a[1] = MOVE if cur == want else (TURN_R if (want - cur) % 4 == 1 else TURN_L)
        return a
    return pol


def run_d3(variant: int, B: Backends, raw_dir: str, T: int = 40, erase_mark: bool = False) -> dict:
    """Record scenario: A marks the carrier and dies; B approaches. Live run recorded with the kernel (trace 3,
    checkpoint every 4 ticks); a fresh process restores the first checkpoint after A's death and replays to B's
    perception tick (the first tick at which the carrier is sensed by B); state hashes and B's observation compared."""
    from ..kernel import runner
    from ..kernel.store import RunStore
    cfg0, p0, s00, m0 = design_d3()
    cfg, p, s0, cell, dmap = transform_world(cfg0, p0, s00, variant)
    cm = cell(*m0)
    pol = d3_policy(cfg, cm)
    root = os.path.join(raw_dir, "stores", f"D3-v{variant}")
    os.makedirs(root, exist_ok=True)
    zeros = _silent(cfg)
    stepf = lambda c, pp, s, a: B.step_ref(c, pp, s, a, zeros)     # noqa: E731
    live, states = {0: canon.state_hash(s0, cfg)}, {0: s0}

    def on_step(s, a, sn, ev):
        t = int(sn["tick"])
        live[t] = canon.state_hash(sn, cfg)
        states[t] = sn
    store = RunStore(root, "live")
    runner.run(cfg, 0, pol, T, store, checkpoint_every=4, trace_level=3, step_fn=stepf, params=p, state0=s0,
               chunk_ticks=4, on_step=on_step, meta={"procedure": VERSION, "unit": f"D3 variant {variant}"})
    death = next((t for t in sorted(states) if int(states[t]["agent_alive"][0]) == 0), None)
    names = B.obs_names(cfg) if B.obs_names else None
    out = {"variant": variant, "death_tick": death, "marked": bool(int(np.asarray(states[1]["cell_mark"])[cm]) == MARK_V)}

    def perceives(state):
        if B.observe_ref is None or names is None or f"mark_{MARK_V}" not in names[0]:
            return None
        if not int(state["agent_alive"][1]):
            return False
        ahead, right = O.egocentric(np.asarray(state["agent_pos"])[1], int(state["agent_dir"][1]), cm)
        c = cfg.view // 2
        if max(abs(ahead), abs(right)) > c:
            return False
        o = B.observe_ref(cfg, p, state)
        return bool(o["grid"][1, c - ahead, c + right, names[0].index(f"mark_{MARK_V}")] == 1)
    tp = None
    if death is not None:
        for t in sorted(states):
            if t > death and perceives(states[t]):
                tp = t
                break
    out["perception_tick"] = tp
    ck = [c for c in store.checkpoints() if death is not None and int(c["tick"]) >= death and
          (tp is None or int(c["tick"]) <= tp)]
    out["replay"] = None
    if tp is not None and ck:
        c0 = ck[0]
        blob = os.path.join(root, f"replayed-{tp}.c6s")
        env = dict(os.environ, PYTHONPATH=str(P.PKG_DIR.parent))
        r = subprocess.run([sys.executable, "-m", "crucible6.evalx.proc_e7", "d3-replay", root, "live",
                            str(c0["state_sha"]), str(tp), blob], capture_output=True, text=True, env=env, timeout=600)
        try:
            rep = json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            rep = {"error": (r.stderr or "")[-1500:]}
        st = canon.deserialize_state(open(blob, "rb").read(), cfg) if os.path.exists(blob) else None
        if st is not None and erase_mark:
            st = dict(st, cell_mark=np.array(st["cell_mark"], copy=True))
            st["cell_mark"][cm] = 0
        same_hash = rep.get("hash") == live[tp] and rep.get("verified", False)
        obs_equal = None
        if st is not None and B.observe_ref is not None:
            a1, b1 = B.observe_ref(cfg, p, states[tp]), B.observe_ref(cfg, p, st)
            obs_equal = all(np.asarray(a1[k]).tobytes() == np.asarray(b1[k]).tobytes() and
                            np.asarray(a1[k]).dtype == np.asarray(b1[k]).dtype for k in ("grid", "vec"))
        out["replay"] = {"from_tick": int(c0["tick"]), "to_tick": tp, "hash_equal": bool(same_hash),
                         "observation_equal": obs_equal, "perceives_after_restore": perceives(st) if st else None,
                         "pid_differs": rep.get("pid") not in (None, os.getpid()), "detail": rep.get("error")}
    out["pass"] = bool(out["marked"] and death is not None and tp is not None and out["replay"] and
                       out["replay"]["hash_equal"] and out["replay"]["observation_equal"] and
                       out["replay"]["perceives_after_restore"] and out["replay"]["pid_differs"])
    acts = store.actions(0, store.head_tick)
    out["trajectories"] = [("record", list(acts), [zeros] * len(acts))]
    out["_world"] = (cfg, p, s0)
    store.close()
    return out


def d3_replay_main(argv) -> int:
    """``python -m crucible6.evalx.proc_e7 d3-replay ROOT RUN SHA TO_TICK OUT``: restore the checkpoint ``SHA`` in this
    fresh process and replay (verified) to TO_TICK with silent utterances; write the state's canonical bytes."""
    from .. import ref
    from ..kernel.store import RunStore
    root, run_id, sha, to_tick, out = argv[0], argv[1], argv[2], int(argv[3]), argv[4]
    store = RunStore(root, run_id)
    cfg = store.cfg
    z = np.zeros((cfg.n_agents, _bw(cfg)), np.int32)
    st = store.replay(sha, to_tick, step_fn=lambda c, pp, s, a: ref.step(c, pp, s, a, utter=z))
    with open(out, "wb") as f:
        f.write(canon.serialize_state(st, cfg))
    print(json.dumps({"hash": canon.state_hash(st, cfg), "verified": True, "pid": os.getpid(),
                      "replay": store.last_replay}))
    return 0


# ============================================================================================== C7: checker power
def _fault_tick(seed: int, kind: int, T: int) -> int:
    h = int(rng.hash4(np, np.uint32(seed & 0xFFFFFFFF), np.int64(0), rng.STREAM_LEARNER, np.uint32(11_000_000 + kind)))
    return 3 + h % max(1, T // 2)


def power_controls(ctx: Context, B: Backends, plan: dict) -> list[dict]:
    """Inject each of the 10 fault kinds into a copy of a real transition / observation / arm at the first applicable
    tick >= a hash-chosen tick, and record whether the corresponding check reports it at that tick."""
    from .. import gen
    rows = []
    T = max(plan["ticks"], 40)
    seeds = PILOT_SEED_BASE if ctx.pilot else SEED_BASE

    def world(name):
        cfg = build_cfg(name)
        params, s0, _, used = gen.generate_admitted(cfg, seeds[name])
        if name == "E7-T":
            s0 = dict(s0, agent_carry=np.full_like(s0["agent_carry"], 2))
        ctrl = (give_controller if name == "E7-T" else random_controller)(cfg, int(used) + 7)
        return cfg, params, s0, ctrl, int(used)

    def scan(name, kidx, try_fault):
        cfg, params, s0, ctrl, used = world(name)
        t0 = _fault_tick(used, kidx, T)
        s = s0
        for t in range(T):
            a, u = ctrl(s)
            turns: list = []
            with transfer_probe(cfg, turns):
                s1, ev = B.step_ref(cfg, params, s, a, u)
            if t >= t0:
                r = try_fault(cfg, params, s0, s, a, u, s1, ev, turns)
                if r is not None:
                    return {"kind": FAULT_KINDS[kidx], "unit": name, "tick": t, "scheduled": t0, "detected": bool(r)}
            s = s1
        return {"kind": FAULT_KINDS[kidx], "unit": name, "tick": None, "scheduled": t0, "detected": False,
                "note": "not applicable within the scanned ticks"}

    def deliv(mod):
        def f(cfg, params, s0, s, a, u, s1, ev, turns):
            ib = np.array(B.inbox(cfg, params, s1), copy=True)
            r, blocked = O.reach(cfg, params, s1)
            sp = O.speaking(cfg, s1)
            alive = np.asarray(s1["agent_alive"]) == 1
            pos = np.asarray(s1["agent_pos"]).astype(int)
            got = mod(cfg, ib, r, blocked, sp, alive, pos, O.frames(cfg, s1))
            if got is None:
                return None
            return O.check_delivery(cfg, params, s1, ev, impl_inbox=got).get("inbox_mismatch_pairs", 0) > 0
        return f

    def alter(cfg, ib, r, blocked, sp, alive, pos, fr):
        pairs = np.argwhere(r & sp[:, None])
        if not len(pairs):
            return None
        i, j = pairs[0]
        ib[j, i, 0] = 1 + (int(ib[j, i, 0]) % cfg.n_symbols)
        return ib

    def out_of_range(cfg, ib, r, blocked, sp, alive, pos, fr):
        if cfg.m3.comm_range < 0:
            return None
        for i in np.flatnonzero(sp):
            for j in np.flatnonzero(alive):
                if i != j and int(np.abs(pos[i] - pos[j]).max()) > cfg.m3.comm_range:
                    ib[j, i] = fr[i]
                    return ib
        return None

    def los(cfg, ib, r, blocked, sp, alive, pos, fr):
        pairs = np.argwhere(blocked & sp[:, None])
        if not len(pairs):
            return None
        i, j = pairs[0]
        ib[j, i] = fr[i]
        return ib

    def heard(cfg, params, s0, s, a, u, s1, ev, turns):
        ev2 = dict(ev, heard_count=np.asarray(ev["heard_count"]) + np.eye(cfg.n_agents, dtype=np.int32)[0])
        return O.check_delivery(cfg, params, s1, ev2, impl_inbox=B.inbox(cfg, params, s1))["heard_count_mismatch"] > 0

    def speaker(s, u):
        sp = np.flatnonzero((np.asarray(s["agent_alive"]) == 1) & (u > 0).any(axis=1)
                            & (np.asarray(s["agent_energy"]) > 20))
        return int(sp[0]) if len(sp) else None

    def charged_twice(cfg, params, s0, s, a, u, s1, ev, turns):
        i = speaker(s, u)
        if i is None:
            return None
        c = int((u[i] > 0).sum()) * cfg.m3.utter_cost

        def fake(cfg_, p_, s_, a_, u_):
            o, e = B.step_envfree(cfg_, p_, s_, a_, u_)
            if np.asarray(u_)[i].any():
                o = dict(o, agent_energy=np.array(o["agent_energy"], copy=True), cell_heat=np.array(o["cell_heat"]))
                o["agent_energy"][i] -= c
                y, x = o["agent_pos"][i]
                o["cell_heat"][y, x] += c
            return o, e
        return O.cost_local(fake, cfg, params, s, a, u, i)["kind"] == "fail"

    def heat_neighbour(cfg, params, s0, s, a, u, s1, ev, turns):
        i = speaker(s, u)
        if i is None:
            return None

        def fake(cfg_, p_, s_, a_, u_):
            o, e = B.step_envfree(cfg_, p_, s_, a_, u_)
            if np.asarray(u_)[i].any():
                o = dict(o, cell_heat=np.array(o["cell_heat"], copy=True))
                y, x = o["agent_pos"][i]
                o["cell_heat"][(y + 1) % cfg_.height, x] += 1
            return o, e
        return O.cost_local(fake, cfg, params, s, a, u, i)["kind"] == "fail"

    def outside_cone(cfg, params, s0, s, a, u, s1, ev, turns):
        i = speaker(s, u)
        if i is None:
            return None
        y0, x0 = (int(v) for v in np.asarray(s["agent_pos"])[i])
        far = [(y, x) for y in range(cfg.height) for x in range(cfg.width)
               if max(abs(y - y0), abs(x - x0)) > O.CONE + 1 and int(s["cell_terrain"][y, x]) != 1]
        if not far:
            return None

        def fake(cfg_, p_, s_, a_, u_):
            o, e = B.step_ref(cfg_, p_, s_, a_, u_)
            if np.asarray(u_)[i].any():
                o = dict(o, cell_excite=np.array(o["cell_excite"], copy=True))
                o["cell_excite"][far[0]] = 1 - int(o["cell_excite"][far[0]] == 1)
            return o, e
        return O.cost_full(fake, cfg, params, s, a, u, i)["kind"] == "fail"

    def creates_energy(cfg, params, s0, s, a, u, s1, ev, turns):
        ok = [r for r in turns if r["ok"] and r["kind"] == "E"]
        if not ok:
            return None
        j = ok[0]["pre"]["target"]
        bad = dict(s1, agent_energy=np.array(s1["agent_energy"], copy=True))
        bad["agent_energy"][j] += 1
        return check_transfer_tick(cfg, params, s0, s, bad, ev, turns)["identity_violation"] > 0

    def recv_off(cfg, params, s0, s, a, u, s1, ev, turns):
        if not any(r["ok"] for r in turns):
            return None
        bad = dict(s1, agent_recv_units=np.array(s1["agent_recv_units"], copy=True))
        bad["agent_recv_units"][0] += 1
        return check_transfer_tick(cfg, params, s0, s, bad, ev, turns)["recv_mismatch"] > 0

    specs = [("E7-C", 0, deliv(alter)), ("E7-A", 1, deliv(out_of_range)), ("E7-C", 2, deliv(los)),
             ("E7-A", 3, charged_twice), ("E7-T", 4, creates_energy), ("E7-T", 5, recv_off),
             ("E7-A", 7, heard), ("E7-A", 8, heat_neighbour), ("E7-A", 9, outside_cone)]
    for name, kidx, fn in specs:
        rows.append(scan(name, kidx, fn))
    # 7: the mark erased in the restored D3 state must be reported by the record check
    try:
        r = run_d3(0, B, str(ctx.raw_dir) + "/power", erase_mark=True)
        rp = r.get("replay") or {}
        rows.append({"kind": FAULT_KINDS[6], "unit": "D3 v0", "tick": rp.get("to_tick"),
                     "detected": (bool(rp.get("hash_equal")) and rp.get("perceives_after_restore") is False)
                     if rp else None,
                     "note": None if r.get("replay") else "no replay (observation backend missing)"})
    except Exception as e:                                       # noqa: BLE001
        rows.append({"kind": FAULT_KINDS[6], "unit": "D3 v0", "tick": None, "detected": None, "error": repr(e)[:300]})
    rows.sort(key=lambda r: FAULT_KINDS.index(r["kind"]))
    return rows


# ============================================================================================== C8 / C9
def jax_and_observation_phase(ctx: Context, B: Backends, units: list, designed: list, want_c9: bool) -> dict:
    from .common import load_world
    c8 = {"trajectories": 0, "mismatching": 0, "first_mismatch": []}
    c9 = {"ticks": 0, "failures": 0, "worst_max_abs_diff": 0.0, "support_mismatches": 0, "examples": []}
    if B.step_jax is None:
        c8["not_evaluated"] = "jaxb v3 step unavailable"
    if B.observe_jax is None or B.observe_ref is None:
        c9["not_evaluated"] = "jaxb.observe_v3 or env.observe v3 unavailable"
    do_c9 = want_c9 and "not_evaluated" not in c9
    for u in (units if (B.step_jax is not None or do_c9) else []):
        cfg = build_cfg(u["config"])
        params, state0 = load_world(os.path.join(ctx.raw_dir, u["world_file"]), cfg)
        if u["config"] == "E7-T":
            pass                                               # the stored state0 already carries the setup
        tr = np.load(os.path.join(ctx.raw_dir, u["trajectory_file"]))
        R = u["n_reactions"]
        s_ref, s_jax, bad = state0, state0, None
        for t in range(u["ticks"]):
            a, ut = tr["actions"][t], tr["utter"][t]
            s_ref, ev_ref = B.step_ref(cfg, params, s_ref, a, ut)
            if B.step_jax is not None and bad is None:
                s_jax, ev_jax = B.step_jax(cfg, params, s_jax, a, ut)
                if (canon.state_digest(s_jax, cfg) != bytes(tr["state_digest"][t]) or
                        events_digest(ev_jax, R) != bytes(tr["events_digest"][t])):
                    bad = t
            if want_c9 and "not_evaluated" not in c9:
                rep = O.compare_observations(B.observe_ref(cfg, params, s_ref), B.observe_jax(cfg, params, s_ref))
                c9["ticks"] += 1
                for kk in rep["keys"].values():
                    c9["worst_max_abs_diff"] = max(c9["worst_max_abs_diff"], float(kk.get("max_abs_diff", 0.0)))
                    c9["support_mismatches"] += int(kk.get("support_mismatches", 0))
                if not rep["pass"]:
                    c9["failures"] += 1
                    if len(c9["examples"]) < 5:
                        c9["examples"].append({"unit": u["trajectory_file"], "tick": t, "report": rep})
        if B.step_jax is not None:
            c8["trajectories"] += 1
            if bad is not None:
                c8["mismatching"] += 1
                c8["first_mismatch"].append({"unit": u["trajectory_file"], "tick": bad})
    for d in designed:
        cfg, params, state0 = d["_world"]
        for label, acts, utts in d["trajectories"]:
            if B.step_jax is None:
                continue
            s_r, s_j, bad = state0, state0, None
            for t, (a, ut) in enumerate(zip(acts, utts)):
                s_r, e_r = B.step_ref(cfg, params, s_r, a, ut)
                s_j, e_j = B.step_jax(cfg, params, s_j, a, ut)
                R = int(params["rx_reactants"].shape[0])
                if canon.state_digest(s_r, cfg) != canon.state_digest(s_j, cfg) or \
                        events_digest(e_r, R) != events_digest(e_j, R):
                    bad = t
                    break
            c8["trajectories"] += 1
            if bad is not None:
                c8["mismatching"] += 1
                c8["first_mismatch"].append({"unit": f"{d['unit']} v{d['variant']} {label}", "tick": bad})
    return {"c8": c8, "c9": c9}


# ============================================================================================== run
def run(ctx: Context, backends: Backends | None = None) -> dict:
    """E7/v2 (registered; kept reproducible)."""
    return run_common(ctx, backends, version=VERSION, prefix="E7v2", plans=PLANS, seeds_full=SEED_BASE,
                      seeds_pilot=PILOT_SEED_BASE, record_applicable=False,
                      power_fn=lambda ctx_, B_, plan_, units_, designed_: power_controls(ctx_, B_, plan_), c7_fn=None)


def run_common(ctx: Context, backends, *, version: str, prefix: str, plans: dict, seeds_full: dict, seeds_pilot: dict,
               record_applicable: bool, power_fn, c7_fn) -> dict:
    plan = plans[ctx.scale]
    B = backends or detect_backends()
    missing = [k for k in REQUIRED if not B.status.get(k, {}).get("present")]
    if missing and ctx.scale == "full" and not ctx.pilot:
        raise RuntimeError(f"{version} prerequisites missing: {missing}")
    seeds = seeds_pilot if ctx.pilot else seeds_full
    inline = backends is not None                            # injected fakes are not picklable: run in-process
    tasks = [{"config": n, "seed": seeds[n] + i, "ticks": plan["ticks"], "raw_dir": str(ctx.raw_dir),
              "backends": B if inline else None, "record_applicable": record_applicable}
             for n in ("E7-A", "E7-B", "E7-C", "E7-T") for i in range(plan["worlds"])]
    ctx.log(f"{version}: prerequisites {({k: v.get('present') for k, v in B.status.items()})}; {len(tasks)} generated "
            f"units x {plan['ticks']} ticks; designed variants {plan['variants']}")
    t0 = time.time()
    res = pool_map(_safe_call, [(unit_task, t) for t in tasks], 1 if inline else ctx.procs, method="spawn")
    ctx.log(f"{version}: generated units done in {time.time() - t0:.0f} s")
    failures = [r for r in res if "error" in r]
    units = [r for r in res if "error" not in r]
    jsonl_write(ctx.path("units.jsonl"), units)
    # designed units
    designed = []
    for v in range(plan["variants"]):
        for unit, fn in (("D1", lambda v_: run_d1(v_, B)), ("D2", lambda v_: run_d2(v_, B)),
                         ("D3", lambda v_: run_d3(v_, B, str(ctx.raw_dir)))):
            try:
                r = fn(v)
                r["unit"] = unit
                designed.append(r)
            except Exception:                                    # noqa: BLE001
                import traceback
                failures.append({"error": traceback.format_exc(), "arg": f"{unit} v{v}"})
    jsonl_write(ctx.path("designed.jsonl"), [{k: v for k, v in d.items() if not k.startswith("_") and
                                              k != "trajectories"} for d in designed])
    ctx.log(f"{version}: designed units done in {time.time() - t0:.0f} s")
    power = power_fn(ctx, B, plan, units, designed)
    jsonl_write(ctx.path("power.jsonl"), power)
    ctx.log(f"{version}: checker power done in {time.time() - t0:.0f} s")
    jc = jax_and_observation_phase(ctx, B, units, designed, want_c9=True)
    ctx.log(f"{version}: jaxb / observation phase done in {time.time() - t0:.0f} s")
    jsonl_write(ctx.path("failures.jsonl"), failures)
    return assemble(ctx, plan, B, units, designed, power, jc, failures, seeds, version=version, prefix=prefix,
                    c7_fn=c7_fn)


def _sum(units, key, cfgs=None) -> Counter:
    c = Counter()
    for u in units:
        if cfgs is None or u["config"] in cfgs:
            c.update(u.get(key, {}))
    return c


def assemble(ctx, plan, B, units, designed, power, jc, failures, seeds, *, version: str = VERSION,
             prefix: str = "E7v2", c7_fn=None) -> dict:
    full = ctx.scale == "full" and not ctx.pilot
    gen_units = ("E7-A", "E7-B", "E7-C")
    c1 = _sum(units, "c1", gen_units)
    c2 = _sum(units, "c2", gen_units)
    c3 = _sum(units, "c3", gen_units)
    causes = _sum(units, "c3_causes", gen_units)
    c6_all = _sum(units, "c6")
    c6_t = _sum(units, "c6", ("E7-T",))
    mins = MINIMUMS if full else {"C1": {}, "C2": {}, "C6": {}}
    short = lambda got, m: {k: (int(got.get(k, 0)), v) for k, v in m.items() if got.get(k, 0) < v}   # noqa: E731
    c2_cov = Counter(paid_checked=c2.get("exact", 0) + c2.get("expected_death", 0) + c2.get("fail", 0),
                     unaffordable=c2.get("unaffordable", 0))
    obs_eval = B.observe_ref is not None
    c1_pass = (c1.get("inbox_mismatch_pairs", 0) == 0 and c1.get("heard_count_mismatch", 0) == 0 and obs_eval and
               c1.get("observation_mismatches", 0) == 0 and not short(c1, mins["C1"]))
    d = {u: [x for x in designed if x["unit"] == u] for u in ("D1", "D2", "D3")}
    nv = plan["variants"]
    detected = [p for p in power if p.get("detected")]
    kinds_detected = sorted({p["kind"] for p in detected})
    c8, c9 = jc["c8"], jc["c9"]
    criteria = [
        criterion("E7v2.C1", "delivery (M12, M13): oracle == implementation inbox, receivers' observations (M14 "
                             "placement) and events heard_count; zero mismatches; coverage minimums",
                  {"mismatches": 0, **mins["C1"]},
                  {"inbox_mismatch_pairs": c1.get("inbox_mismatch_pairs", 0),
                   "heard_count_mismatch": c1.get("heard_count_mismatch", 0),
                   "observation_mismatches": c1.get("observation_mismatches", 0) if obs_eval else "not evaluated",
                   **{k: int(c1.get(k, 0)) for k in MINIMUMS["C1"]}},
                  c1_pass and not failures, shortfalls=short(c1, mins["C1"])),
        criterion("E7v2.C2", "utterance cost, local exactness (check a, environment=False): zero failures; coverage",
                  {"fail": 0, **mins["C2"]}, {**{k: int(v) for k, v in c2.items()}, **c2_cov},
                  c2.get("fail", 0) == 0 and not short(c2_cov, mins["C2"]) and not failures,
                  expected_deaths=int(c2.get("expected_death", 0))),
        criterion("E7v2.C3", "utterance cost, full-dynamics accounting (check b): zero unexplained differences; "
                             "counts per enumerated cause", {"fail": 0},
                  {**{k: int(v) for k, v in c3.items()}, "causes": dict(causes)}, c3.get("fail", 0) == 0 and not failures),
        criterion("E7v2.C4", "shared artifact: D1 (pooled PUSH) and D2 (AND-gated machine), every variant",
                  f"{nv}/{nv} each", {"D1": f"{sum(x['pass'] for x in d['D1'])}/{len(d['D1'])}",
                                     "D2": f"{sum(x['pass'] for x in d['D2'])}/{len(d['D2'])}"},
                  len(d["D1"]) == nv == len(d["D2"]) and all(x["pass"] for x in d["D1"] + d["D2"])),
        criterion("E7v2.C5", "persistent record: D3, mark perceived after the writer's death; fresh-process restore and "
                             "replay reproduce hashes and the reader's observation", f"{nv}/{nv}",
                  f"{sum(x['pass'] for x in d['D3'])}/{len(d['D3'])}",
                  len(d["D3"]) == nv and all(x["pass"] for x in d["D3"])),
        criterion("E7v2.C6", "TRANSFER and accounting: zero mismatches (turns, recv fields, identities); E7-T coverage",
                  {"mismatches": 0, **mins["C6"]},
                  {"turn_mismatches": int(c6_all.get("transfer_turn_mismatch", 0)),
                   "recv_mismatches": int(c6_all.get("recv_mismatch", 0)),
                   "identity_violations": int(c6_all.get("identity_violation", 0)),
                   **{k: int(c6_t.get(k, 0)) for k in MINIMUMS["C6"]}},
                  not any(c6_all.get(k, 0) for k in ("transfer_turn_mismatch", "recv_mismatch", "identity_violation"))
                  and not short(c6_t, mins["C6"]) and not failures, shortfalls=short(c6_t, mins["C6"])),
        (c7_fn(ctx, power) if c7_fn is not None else
         criterion("E7v2.C7", "checker power: every injected fault reported at its tick; 10/10 kinds",
                   {"kinds": len(FAULT_KINDS)}, {"detected": len(detected), "injected": len(power),
                                                 "kinds_detected": kinds_detected},
                   kinds_detected == sorted(FAULT_KINDS) and all(p.get("detected") for p in power))),
        criterion("E7v2.C8", "both backends: every trajectory replayed on jaxb v3 equals the reference (canonical full "
                             "v3 state hash and events after every tick)", {"mismatching": 0},
                  {k: v for k, v in c8.items() if k != "first_mismatch"},
                  "not_evaluated" not in c8 and c8["trajectories"] > 0 and c8["mismatching"] == 0,
                  first_mismatch=c8["first_mismatch"][:10]),
        criterion("E7v2.C9", "observation agreement: ref env.observe v3 vs jaxb.observe_v3, identical support and "
                             f"max |diff| <= {O.C9_ATOL} on every tick of every generated and E7-T trajectory",
                  {"failures": 0, "atol": O.C9_ATOL}, {k: v for k, v in c9.items() if k != "examples"},
                  "not_evaluated" not in c9 and c9["ticks"] > 0 and c9["failures"] == 0, examples=c9["examples"]),
    ]
    for c in criteria:
        c["id"] = c["id"].replace("E7v2.", prefix + ".")
    if not full:
        for c in criteria:
            c["note"] = "pilot/quick scale: not evidence"
    metrics = {"units": len(units), "designed": {u: len(v) for u, v in d.items()}, "c1": dict(c1), "c2": dict(c2),
               "c3": dict(c3), "c3_causes": dict(causes), "c6_all": dict(c6_all), "c6_E7T": dict(c6_t),
               "designed_detail": [{k: v for k, v in x.items() if not k.startswith("_") and k != "trajectories"}
                                   for x in designed], "power": power, "c8": c8, "c9": c9,
               "examples": [e for u in units for e in u.get("examples", [])][:20]}
    return {"version": version, "plan": plan,
            "config": {n: build_cfg(n).to_json() for n in ("E7-A", "E7-B", "E7-C", "E7-T")},
            "seeds": {"bases": seeds, "rule": "base + i (i < worlds); gen.generate_admitted",
                      "seeds_used": {n: [u["seed_used"] for u in units if u["config"] == n] for n in seeds},
                      "controllers": CTRL_OFFSET},
            "prerequisites": B.status, "independence": INDEPENDENCE, "metrics": metrics, "criteria": criteria,
            "failures": [{"unit": f.get("arg"), "error": f["error"][-2000:]} for f in failures]}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "d3-replay":
        sys.exit(d3_replay_main(sys.argv[2:]))
    raise SystemExit("usage: python -m crucible6.evalx.proc_e7 d3-replay ROOT RUN SHA TO_TICK OUT")
