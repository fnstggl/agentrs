"""Runner for the K-D neural controls on T2-TAPE (D's generator + harness, unmodified).

  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:. \
  taskset -c 55 /workspace/venvs/clr/bin/python -m dni.teams.K.D.run_icm --mode matched --seeds 0 --budget 900 --ttt 30

Writes dni/teams/K/D/runs/icm_<mode><tag>.json. Held-out = never-trained programs, support = their k = 8 adaptation
tapes; "+TTT" rows fine-tune a copy on leave-one-out episodes of the same 8 tapes.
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
from dni.teams.K.D.icm import ICMLearner

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))


def heldout_with(ep, learner, ttt):
    out = {}
    for c in ep.heldout():
        L2 = copy.deepcopy(learner)
        L2.ttt_steps = ttt
        L2.adapt(c.ctx, c.adapt["x"], c.adapt["y"])
        out.setdefault(c.group, []).append(T2.nacc(L2.predict(c.ctx, c.test["x"]), c.test["y"], ep.cfg["V"]))
    return {g: float(np.mean(v)) for g, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="matched")
    ap.add_argument("--preset", default="calib")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--budget", type=float, default=900)
    ap.add_argument("--ttt", type=int, default=30)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--Q", type=int, default=2)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--aug", type=float, default=0.0, help="prob. of conjugation+mirror task augmentation (matched)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    res = {"args": vars(a), "per_seed": {}}
    out = os.path.join(HERE, "runs", f"icm_{a.mode}_{a.preset}{a.tag}.json")
    for s in a.seeds:
        ep = T2.make(T2.PRESETS[a.preset], s)
        val_caps = [(c.ctx, c.val["x"], c.val["y"]) for c in ep.trained()]
        kw = dict(d=a.d, layers=a.layers, batch=a.batch, lr=a.lr, Q=a.Q, wd=a.wd, aug=a.aug, budget_s=a.budget, val_caps=val_caps,
                  seed=s)
        if a.mode in ("privileged", "progtapes"):     # labelled diagnostics: true tables
            kw.update(oracle_tables=ep.private["tables"], heldout_progs=[c.program for c in ep.heldout()],
                      train_progs=[p for _, p in ep.private["sequence"]])
        learner = ICMLearner(ep.cfg["V"], ep.cfg["L"], mode=a.mode, **kw)
        t0 = time.process_time()
        r = run(ep, learner, eval_every=len(ep.stream))
        cpu = time.process_time() - t0
        gm = r["group_means"]
        print(f"seed {s} ICM-{a.mode} in-context: " + " ".join(f"{g}={gm[g]:.3f}" for g in GROUPS_TRAINED + GROUPS_HELDOUT)
              + f" | steps {learner.steps} params {r['stats']['total_params']} cpu {cpu:.0f}s", flush=True)
        t1 = time.process_time()
        tt = heldout_with(ep, learner, a.ttt) if a.ttt > 0 else None
        if tt:
            print(f"seed {s} ICM-{a.mode} +TTT{a.ttt}: " + " ".join(f"{g}={tt[g]:.3f}" for g in GROUPS_HELDOUT) +
                  f" | cpu {time.process_time() - t1:.0f}s", flush=True)
        res["per_seed"][s] = {"group_means": gm, "heldout_ttt": tt, "stats": r["stats"], "cpu_s": cpu,
                              "cpu_ttt_s": time.process_time() - t1, "train_log": learner.log,
                              "card": r["card"]}
        with open(out, "w") as f:
            json.dump(res, f, indent=1, default=float)
    groups = {}
    for g in GROUPS_TRAINED + GROUPS_HELDOUT:
        v = [res["per_seed"][s]["group_means"][g] for s in a.seeds]
        groups[g] = {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
    if a.ttt > 0:
        for g in GROUPS_HELDOUT:
            v = [res["per_seed"][s]["heldout_ttt"][g] for s in a.seeds]
            groups[g + "+ttt"] = {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
    res["groups"] = groups
    with open(out, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("groups:", json.dumps({g: round(v["mean"], 3) for g, v in groups.items()}), flush=True)


if __name__ == "__main__":
    main()
