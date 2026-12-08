"""Shuffled-mechanism development pool (WS-CD): built from a development training pool's stored candidates
(gen.l2.shuffled_pool), checked, and served by the reference VecEnv with order="shuffle" and a 1-tick horizon (one
episode per step), recording which program each episode of each base world got. Counts only.

    PYTHONPATH=src python scripts/l2_cd_shuffled_dev.py --run-dir DIR [--family M4-thermal-L2] [--steps 640]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    import jax
    from crucible6 import law, schema
    from crucible6.env import VecEnv
    from crucible6.gen.l2 import family_config_l2, shuffled_pool
    from crucible6.gen.l2.pools import load
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--family", default="M4-thermal-L2")
    ap.add_argument("--steps", type=int, default=640)
    ap.add_argument("--slots", type=int, default=4)
    a = ap.parse_args()
    cfg = family_config_l2(a.family)
    K = cfg.chemistry.n_species
    base, rec = load(Path(a.run_dir), f"{a.family}-train", cfg)
    pool = shuffled_pool(base, rec["targets"], rec["programs"])
    M = len(pool) // len(base)
    out = {"base_worlds": len(base), "entries": len(pool), "programs_per_world": M}
    ok_state = ok_params = ok_skel = ok_distinct = 0
    for i in range(len(base)):
        r = rec["targets"][i]
        ent = [j for j, s in enumerate(pool.summaries) if s["base_index"] == i]
        progs = [np.asarray(pool.params[j]["rx_cond"])[r] for j in ent]
        ok_state += all(all(np.array_equal(pool.states[j][k], base.states[i][k]) for k in base.states[i]) for j in ent)
        ok_params += all(all(np.array_equal(pool.params[j][k], base.params[i][k]) for k in base.params[i]
                             if k != "rx_cond") for j in ent)
        ok_skel += len({law.canonical(p, K, "skeleton") for p in progs}) == 1
        ok_distinct += len({p.tobytes() for p in progs}) == M
    out.update(state0_identical=ok_state, other_params_identical=ok_params, skeleton_matched=ok_skel,
               programs_distinct=ok_distinct)
    E = VecEnv(cfg, "ref", n_worlds=a.slots, mode="intake", pool=pool, order="shuffle", horizon=1)
    E.reset(jax.random.PRNGKey(0))
    A, Bw = cfg.n_agents, schema.utter_bandwidth(cfg)
    seen = defaultdict(list)
    for _ in range(a.steps):
        for b in range(a.slots):
            sm = pool.summaries[int(E._impl.slot_world[b])]
            seen[sm["base_index"]].append(sm["variant"])
        E.step(np.zeros((a.slots, A), np.int32), np.zeros((a.slots, A, Bw), np.int32))
    episodes = [len(v) for v in seen.values()]
    distinct = [len(set(v)) for v in seen.values()]
    # consecutive episodes of the same base world with a different program
    changes = [sum(x != y for x, y in zip(v, v[1:])) / max(1, len(v) - 1) for v in seen.values()]
    out.update(served_episodes=int(sum(episodes)), base_worlds_served=len(seen),
               episodes_per_base_world={"min": min(episodes), "max": max(episodes)},
               distinct_programs_per_base_world={"min": min(distinct), "max": max(distinct)},
               variant_frequency={str(j): sum(v.count(j) for v in seen.values()) for j in range(M)},
               fraction_of_consecutive_episodes_with_another_program=float(np.mean(changes)))
    (Path(a.run_dir) / f"{a.family}-shuffled-dev.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
