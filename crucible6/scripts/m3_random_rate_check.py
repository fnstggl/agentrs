#!/usr/bin/env python
"""Random-policy reward-event rate on a recorded validation pool, two ways, with many repeats (diagnostic for the G2 vs
G4 random baselines): (a) the gate script's path (numpy RNG per world/repeat, reference transition ref.step, episode
until every agent is dead or the horizon); (b) the pilot evaluation's path (m3_pilot.make_eval: jax RNG
PRNGKey(1000 + repeat), jaxb transition, the world's first episode). Both draw uniform actions over n_actions and
uniform utterance symbols over 0..S each tick for every agent.

    m3_random_rate_check.py --level L1i-r --repeats 16 --workers 16 --out FILE
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="L1i-r")
    ap.add_argument("--repeats", type=int, default=16)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import m3_l1ir_gates as G
    import m3_pilot as MP
    import m3_families as MF
    _, va = MP.pools("F2_assay_novice", a.level, train=False)
    W = len(va)
    jobs = [(va.seeds[w], va.params[w], va.states[w], "random", e) for w in range(W) for e in range(a.repeats)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(G._ep, jobs, chunksize=4)
    gates = np.asarray(res, np.float64).reshape(W, a.repeats).T          # [R, W]
    import jax
    import jax.numpy as jnp
    from crucible6 import schema
    cfg = MF.pilot_cfg("F2_assay_novice", a.level)
    PL = MP.learner(cfg, "nochannel", 0, 10)
    evalf, fe = MP.make_eval(cfg, va, PL, cfg.horizon // MP.RECORD_EVERY)
    S, Bo = int(cfg.n_symbols), schema.obs_bandwidth(cfg)
    fuel = jnp.asarray([MF.fuel_species(cfg, p, s) for p, s in zip(va.params, va.states)], jnp.int32)
    nul = (jnp.zeros((cfg.horizon, W, cfg.n_agents, Bo), jnp.int32), jnp.arange(W), jnp.zeros(((S + 1) ** Bo,)), fuel)
    ls = PL.init()
    ev = []
    for e in range(a.repeats):
        o, _ = evalf("random", ls["groups"], jax.random.PRNGKey(1000 + e), "C0", *nul)
        ev.append(np.asarray(jax.device_get(o["chem"])).sum(axis=(0, 2)))
    ev = np.asarray(ev, np.float64)                                       # [R, W]
    out = {"level": a.level, "n_worlds": W, "repeats": a.repeats}
    for name, M in (("gates_numpy_ref", gates), ("pilot_eval_jax", ev)):
        nz = (M != 0)
        per_world = nz.mean(0)
        out[name] = {"nonzero_fraction": float(nz.mean()), "n_nonzero": int(nz.sum()), "n": int(M.size),
                     "mean": float(M.mean()), "worlds_with_any_event": int((per_world > 0).sum()),
                     "first2_repeats_nonzero": int(nz[:2].sum())}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
