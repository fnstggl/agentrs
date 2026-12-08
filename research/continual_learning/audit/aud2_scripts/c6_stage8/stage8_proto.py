"""Stage-8 prototype (scratch; NOT the clr package): seeded Crucible 6 worlds on CPU via the numpy reference backend,
a learner-facing view that carries only env.observe output, and an INDEPENDENT outcome verifier that re-generates
the world from (cfg, seed_used) and replays the learner's action log.

Run (from this directory, private C6 copy on PYTHONPATH):
  taskset -c 48-55,96-103 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
    PYTHONPATH=/tmp/claude-0/clr-repos/c6-e44b251e/crucible6/src /workspace/venvs/clr/bin/python stage8_proto.py
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import sys
import time

import numpy as np

from crucible6 import gen, law, ref, schema
from crucible6.config import WorldConfig
from crucible6.env import observe
from crucible6.env.public import cell_solid, public_params, sensing_v3
from crucible6.env.signals import intake_energy
from crucible6.kernel import canon


# ------------------------------------------------------------------------------------------- configs ("families")
def family_cfg(name: str) -> WorldConfig:
    if name == "v1-default":
        return WorldConfig()
    if name.startswith("F"):
        from crucible6.gen.families import family_config
        return family_config(name)
    if name.endswith("-L2"):
        from crucible6.gen.l2 import family_config_l2
        return family_config_l2(name)
    from crucible6.gen.families4 import family_config
    return family_config(name)


# ------------------------------------------------------------------------------------------- simulator side
def learner_obs(cfg, params, state):
    """The ONLY thing a learner gets per tick: env.observe(public params, state, simulator-side sensing)."""
    if getattr(cfg, "m3", None) is not None:
        return observe(np, cfg, public_params(params), state, sensing=sensing_v3(cfg, params, state))
    return observe(np, cfg, public_params(params), state, solid=cell_solid(np, cfg, params, state))


def mechanism_record(cfg, params) -> dict:
    """EVALUATOR-ONLY (contract v4 4.1): per-reaction canonical forms of the condition at every level, the network
    fingerprint, plus the v1 chemistry topology hash. Never hand this to a learner."""
    from crucible6.gen.fingerprint import topology_hash, simple_fingerprint
    K = cfg.chemistry.n_species
    rec = {"topology": topology_hash(params), "simple_fp": repr(simple_fingerprint(params))}
    if "rx_cond" in params:
        bc = np.asarray(params["rx_cond"])
        rec["cond"] = {lv: list(law.fingerprint(bc, K, lv, params)) for lv in law.LEVELS}
        rec["network"] = law.network_fingerprint(bc, K, params)
    return rec


class SimWorld:
    """Simulator-side handle on one admitted world. Holds hidden params; exposes obs/reward only."""

    def __init__(self, cfg, seed: int, admit: bool = True):
        self.cfg = cfg
        t0 = time.perf_counter()
        if admit:
            self.params, self.state0, rep, self.seed_used = gen.generate_admitted(cfg, seed)
            self.tries = rep["tries"]
        else:
            self.params = gen.generate(cfg, seed)
            self.state0 = gen.initial_state(cfg, self.params, seed)
            self.seed_used, self.tries = seed, 1
        self.gen_s = time.perf_counter() - t0
        self.Bw = schema.utter_bandwidth(cfg) if getattr(cfg, "m3", None) is not None else 0
        self.reset()

    def reset(self):
        self.state = copy.deepcopy(self.state0)
        self.log_actions, self.log_utter = [], []
        self.credited = np.zeros(self.cfg.n_agents, np.int64)
        return learner_obs(self.cfg, self.params, self.state)

    def step(self, actions, utter=None):
        a = np.asarray(actions, np.int32)
        u = None
        if self.Bw:
            u = np.zeros((self.cfg.n_agents, self.Bw), np.int32) if utter is None else np.asarray(utter, np.int32)
        prev = self.state
        self.state, ev = ref.step(self.cfg, self.params, prev, a, u)
        self.log_actions.append(a.copy())
        self.log_utter.append(None if u is None else u.copy())
        self.credited += intake_energy(np, self.cfg, prev, self.state).astype(np.int64)
        r = self.state["agent_last_denergy"].astype(np.float32) / 16.0 * (prev["agent_alive"] > 0)   # viability
        done = bool(not self.state["agent_alive"].any())
        return learner_obs(self.cfg, self.params, self.state), r, done

    def claimed_outcome(self) -> dict:
        return outcome_of(self.cfg, self.state, self.credited)


def outcome_of(cfg, state, credited) -> dict:
    return {"tick": int(state["tick"]), "alive": state["agent_alive"].astype(int).tolist(),
            "energy": state["agent_energy"].astype(int).tolist(), "credited_chem": [int(x) for x in credited],
            "state_hash": canon.state_hash(state, cfg)}


# ------------------------------------------------------------------------------------------- independent verifier
def verify_episode(cfg_json: str, seed_used: int, actions, utter, claimed: dict, check_every: int = 1) -> dict:
    """Independent outcome verification: rebuild the world from (cfg JSON, seed_used) alone - the generator is
    deterministic - replay the action log with the reference step, check contract invariants every tick (energy and
    atom conservation, non-negativity, occupancy, v2/v3/v4 structure), the E2 transition checker on v1 worlds, and
    compare the recomputed outcome (incl. canonical state hash) with the claimed one."""
    cfg = WorldConfig.from_json(cfg_json)
    params = gen.generate(cfg, seed_used)
    s0 = gen.initial_state(cfg, params, seed_used)
    checker = None
    if cfg.m2 is None and getattr(cfg, "m3", None) is None:
        from crucible6.evalx.invariants import TransitionChecker
        checker = TransitionChecker(cfg, params, s0)
    s, credited, fails, e2_fails = s0, np.zeros(cfg.n_agents, np.int64), [], []
    for t, a in enumerate(actions):
        u = utter[t] if utter is not None else None
        s1, ev = ref.step(cfg, params, s, a, u)
        credited += intake_energy(np, cfg, s, s1).astype(np.int64)
        if checker is not None:
            bad = checker.check(s, a, s1, ev)
            if bad:
                e2_fails.append((t, bad))
        if t % check_every == 0 or t == len(actions) - 1:
            inv = ref.invariants(cfg, params, s0, s1)
            if not inv["ok"]:
                fails.append((t, [k for k, v in inv.items() if k.endswith("_ok") and not v]))
        s = s1
    got = outcome_of(cfg, s, credited)
    return {"match": got == claimed, "invariant_failures": fails, "e2_failures": e2_fails, "recomputed": got,
            "params_hash": canon.params_hash(params, cfg)}


# ------------------------------------------------------------------------------------------- demo
def random_episode(world: SimWorld, rng, max_ticks: int):
    cfg = world.cfg
    n_act = schema.n_actions(cfg)
    obs = world.reset()
    shapes = {k: v.shape for k, v in obs.items()}
    t0 = time.perf_counter()
    ret = np.zeros(cfg.n_agents)
    for t in range(max_ticks):
        a = rng.integers(0, n_act, size=cfg.n_agents)
        u = rng.integers(0, cfg.n_symbols + 1, size=(cfg.n_agents, world.Bw)) if world.Bw else None
        obs, r, done = world.step(a, u)
        ret += r
        if done:
            break
    return t + 1, time.perf_counter() - t0, ret, shapes


def main(names, seeds=(0, 1, 2)):
    rows = []
    for name in names:
        cfg = family_cfg(name)
        for seed in seeds:
            w = SimWorld(cfg, seed)
            n, dt, ret, shapes = random_episode(w, np.random.default_rng(1000 + seed), cfg.horizon)
            claimed = w.claimed_outcome()
            t0 = time.perf_counter()
            v = verify_episode(cfg.to_json(), w.seed_used, w.log_actions,
                               w.log_utter if w.Bw else None, claimed)
            tv = time.perf_counter() - t0
            # tamper test: a forged claim must fail
            forged = dict(claimed, energy=[e + 1 for e in claimed["energy"]])
            vf = verify_episode(cfg.to_json(), w.seed_used, w.log_actions, w.log_utter if w.Bw else None, forged)
            mech = mechanism_record(cfg, w.params)
            row = {"family": name, "seed": seed, "seed_used": w.seed_used, "tries": w.tries,
                   "gen_admit_s": round(w.gen_s, 2), "ticks": n, "ms_per_tick": round(dt / n * 1e3, 3),
                   "return": ret.round(2).tolist(), "obs_shapes": {k: list(v) for k, v in shapes.items()},
                   "n_actions": schema.n_actions(cfg), "verify_match": v["match"], "verify_s": round(tv, 2),
                   "inv_fail": len(v["invariant_failures"]), "e2_fail": len(v["e2_failures"]),
                   "forged_rejected": not vf["match"], "state_hash": claimed["state_hash"][:16],
                   "topology": mech["topology"], "network": mech.get("network"),
                   "skeletons": mech.get("cond", {}).get("skeleton")}
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


if __name__ == "__main__":
    main(sys.argv[1:] or ["v1-default", "F1_scout_forager", "M4-thermal"])
