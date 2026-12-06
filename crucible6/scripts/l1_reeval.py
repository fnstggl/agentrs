#!/usr/bin/env python
"""Re-evaluate saved PILOT checkpoints with the current VecEnv statistics (adds ep_chem_net, the net chemical energy
of review R-L1-1) on the shared L1 pilot VALIDATION set. Refuses runs that were evaluated on a sealed set.

    python crucible6/scripts/l1_reeval.py RUN_DIR [RUN_DIR ...] [--eval-episodes 2]

Writes RUN_DIR/eval_v2/{trained,frozen,random}_seed<s>.npz and wait_only.npz with the same policy keys as l1_run.py,
and RUN_DIR/summary_v2.json. Training artefacts are not modified.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import l1_common as C

import jax  # noqa: E402
import numpy as np  # noqa: E402

from crucible6.env import VecEnv  # noqa: E402
from crucible6.env.pool import WorldPool  # noqa: E402
from crucible6.learn import Frozen, PPOHParams, PPORND, PPORNN, RandomPolicy, RNDHParams  # noqa: E402
from crucible6.learn.train import make_evaluator  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from l1_run import WaitOnly, evaluate_policy, summarize, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--eval-episodes", type=int, default=C.EVAL_EPISODES)
    ap.add_argument("--pool-cache", default="/workspace/crucible6-runs/pools")
    a = ap.parse_args()
    cfg = C.CFG
    val = C.eval_seeds(pilot=True)
    pool = WorldPool.build(cfg, val, workers=4, cache_dir=a.pool_cache)
    E = VecEnv(cfg, "jax", n_worlds=len(pool), mode=C.MODE, pool=pool, horizon=C.HORIZON, order="sequential")
    fe = E.functional()
    rnd_eval = make_evaluator(fe, RandomPolicy(cfg, 0), C.HORIZON)
    key_of = {"trained": 1, "frozen": 2, "random": 3}
    cache = {}                                  # controls are identical across runs with the same seed and config
    for run in map(Path, a.runs):
        man = json.loads((run / "manifest.json").read_text())
        if not man.get("pilot"):
            raise SystemExit(f"{run}: not a pilot run; refusing (registered runs are evaluated by the evaluator role)")
        hp = PPOHParams(**man["ppo"])
        learner = man.get("learner", "ppo_rnn")
        mk = (lambda s: PPORND(cfg, s, hp=hp, rnd=RNDHParams(**man["rnd"]))) if learner == "ppo_rnd" else \
            (lambda s: PPORNN(cfg, s, hp=hp))
        seeds = man["learner_seeds"]
        tr_eval = make_evaluator(fe, mk(seeds[0]), C.HORIZON)
        fz_eval = make_evaluator(fe, Frozen(cfg, seeds[0], hp=hp), C.HORIZON)
        out = run / "eval_v2"
        out.mkdir(exist_ok=True)
        (out / "WORLD_SET_COMMITMENT").write_text(C.seed_commitment(val) + "\n")
        summary = {}
        for s in seeds:
            L = mk(s)
            ls = L.load((run / f"seed{s}" / "learner.msgpack").read_bytes())
            R = RandomPolicy(cfg, s)
            for name, params, ev in (("trained", ls["params"], tr_eval), ("frozen", Frozen(cfg, s, hp=hp).init()["params"], fz_eval),
                                     ("random", R.policy_params(R.init()), rnd_eval)):
                ck = (name, s, json.dumps(man["ppo"], sort_keys=True)) if name != "trained" else None
                if ck in cache:
                    res = cache[ck]
                else:
                    res = evaluate_policy(ev, params, a.eval_episodes, key_base=key_of[name] * 1000 + s)
                    if ck is not None:
                        cache[ck] = res
                np.savez_compressed(out / f"{name}_seed{s}.npz", **res)
                summary[f"{name}_seed{s}"] = summarize(res)
        if "wait" not in cache:
            cache["wait"] = evaluate_policy(make_evaluator(fe, WaitOnly(cfg, 0), C.HORIZON), {}, 1, key_base=0)
        res = cache["wait"]
        np.savez_compressed(out / "wait_only.npz", **res)
        summary["wait_only"] = summarize(res)
        write_json(run / "summary_v2.json", summary)
        print(run.name, json.dumps({k: {m: round(v[m], 2) for m in ("ep_chem_net", "ep_len", "ep_energy_in")}
                                    for k, v in summary.items()}), flush=True)


if __name__ == "__main__":
    main()
