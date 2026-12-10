"""Runner for the K-D comparable-bias control (cmod.py) on T2-TAPE (D's generator + harness, unmodified).

  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:. \
  taskset -c 55 /workspace/venvs/clr/bin/python -m dni.teams.K.D.run_cmod --seeds 0 --budget 1200
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from dni.teams.D.tier2 import t2tape as T2
from dni.teams.D.tier2.harness import GROUPS_HELDOUT, GROUPS_TRAINED, run
from dni.teams.K.D.cmod import CMod

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def alignment(learner, ep, n=1000):
    """private diagnostic (after the run): each bank module vs each true primitive on random tapes."""
    from dni.teams.D.learner.egl import onehot
    rng = np.random.default_rng(999)
    X = rng.integers(0, ep.cfg["V"], (n, ep.cfg["L"]))
    out = learner.bank(onehot(X, ep.cfg["V"]).repeat(1, learner.K, 1)).argmax(2).numpy()   # (n, K, L)
    M = np.array([[(out[:, j] == T2.apply_rule(T, X)).mean() for T in ep.private["tables"]] for j in range(learner.K)])
    return {"best_match": [round(float(v), 3) for v in M.max(1)], "best_match_prim": [int(v) for v in M.argmax(1)],
            "matched_distinct_099": len({int(M[j].argmax()) for j in range(len(M)) if M[j].max() >= 0.99}),
            "matched_distinct_090": len({int(M[j].argmax()) for j in range(len(M)) if M[j].max() >= 0.90})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--budget", type=float, default=1200)
    ap.add_argument("--ent", type=float, default=0.003)
    ap.add_argument("--hard_init", type=float, default=0.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = os.path.join(HERE, "runs", f"cmod_calib{a.tag}.json")
    res = {"args": vars(a), "per_seed": {}}
    for s in a.seeds:
        ep = T2.make(T2.PRESETS["calib"], s)
        L = CMod(ep.cfg["V"], ep.cfg["L"], budget_s=a.budget, ent=a.ent, hard_init=a.hard_init, seed=s)
        L.n_stream = len(ep.stream)
        t0 = time.process_time()
        r = run(ep, L, eval_every=4)
        gm = r["group_means"]
        print(f"seed {s} cmod soft(psi-fit): " + " ".join(f"{g}={gm[g]:.3f}" for g in GROUPS_TRAINED + GROUPS_HELDOUT),
              flush=True)
        L.mode = "hard"
        hard = {}
        for c in ep.heldout():
            L2 = copy.deepcopy(L)
            L2.adapt(c.ctx, c.adapt["x"], c.adapt["y"])
            hard.setdefault(c.group, []).append(T2.nacc(L2.predict(c.ctx, c.test["x"]), c.test["y"], ep.cfg["V"]))
        hard = {g: float(np.mean(v)) for g, v in hard.items()}
        al = alignment(L, ep)
        print(f"seed {s} cmod hard-search:   " + " ".join(f"{g}={hard[g]:.3f}" for g in GROUPS_HELDOUT) +
              f" | align {al} | cpu {time.process_time() - t0:.0f}s", flush=True)
        res["per_seed"][s] = {"group_means": gm, "heldout_hard": hard, "align": al, "stats": r["stats"],
                              "cpu_s": time.process_time() - t0, "log": L.log, "card": r["card"]}
        with open(out, "w") as f:
            json.dump(res, f, indent=1, default=float)


if __name__ == "__main__":
    main()
