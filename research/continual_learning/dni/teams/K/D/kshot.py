"""K-D probe 1 (one CPU, one thread): on T2-TAPE calib dev seeds
  (a) REPRODUCE D's EGL headline by rerunning D's unmodified code through D's harness;
  (b) TableEGL (table_egl.py: no network, no gradient) through the same harness;
  (c) held-out score vs number of adaptation tapes k in {1, 2, 4, 8} for EGL and TableEGL (adapt on the first k of the
      8 adaptation tapes, test on the 200 test tapes);
  (d) identifiability ceiling: exhaustive search over ALL programs of depth <= 4 over the TRUE primitive tables
      (privileged, diagnostic only) chosen by agreement on k tapes.

  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:. \
  taskset -c 55 /workspace/venvs/clr/bin/python -m dni.teams.K.D.kshot --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import time

import numpy as np
import torch

from dni.teams.D.learner.egl import EGL
from dni.teams.D.run_t2 import alignment
from dni.teams.D.tier2 import t2tape as T2
from dni.teams.D.tier2.harness import GROUPS_HELDOUT, GROUPS_TRAINED, run
from dni.teams.K.D.table_egl import TableEGL

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
KS = (1, 2, 4, 8)


def kshot_scores(ep, learner, ks=KS):
    out = {k: {} for k in ks}
    for c in ep.heldout():
        for k in ks:
            L2 = copy.deepcopy(learner)
            L2.adapt(c.ctx, c.adapt["x"][:k], c.adapt["y"][:k])
            out[k].setdefault(c.group, []).append(T2.nacc(L2.predict(c.ctx, c.test["x"]), c.test["y"], ep.cfg["V"]))
    return {k: {g: float(np.mean(v)) for g, v in d.items()} for k, d in out.items()}


def true_table_ceiling(ep, ks=KS, dmax=4):
    tabs = ep.private["tables"]
    K = len(tabs)
    out = {k: {} for k in ks}
    ties = {k: [] for k in ks}
    for c in ep.heldout():
        for k in ks:
            X, Y = c.adapt["x"][:k], c.adapt["y"][:k]
            cache = {(): X}
            best, nbest = (-1, None), 0
            for d in range(1, dmax + 1):
                for prog in itertools.product(range(K), repeat=d):
                    Z = T2.apply_rule(tabs[prog[-1]], cache[prog[:-1]])
                    if d < dmax:
                        cache[prog] = Z
                    a = int((Z == Y).sum())
                    if a > best[0]:
                        best, nbest = (a, prog), 1
                    elif a == best[0]:
                        nbest += 1
            pred = T2.apply_program(tabs, best[1], c.test["x"])
            out[k].setdefault(c.group, []).append(T2.nacc(pred, c.test["y"], ep.cfg["V"]))
            ties[k].append(nbest)
    res = {k: {g: float(np.mean(v)) for g, v in d.items()} for k, d in out.items()}
    for k in ks:
        res[k]["mean_programs_tied_at_best"] = float(np.mean(ties[k]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "kshot_calib.json"))
    a = ap.parse_args()
    res = {}
    for s in a.seeds:
        ep = T2.make(T2.PRESETS["calib"], s)
        r = {}
        for arm, mk in (("table_egl", lambda: TableEGL(6, 12, seed=s)), ("egl", lambda: EGL(6, 12, seed=s))):
            t0 = time.process_time()
            learner = mk()
            h = run(ep, learner, eval_every=1)
            cpu_stream = time.process_time() - t0
            al = alignment(learner, ep)
            ks = kshot_scores(ep, learner)
            r[arm] = {"group_means": h["group_means"], "cpu_s": cpu_stream, "align": al, "kshot": ks,
                      "stats": {k: v for k, v in h["stats"].items() if not isinstance(v, (list, dict))},
                      "forgetting": h["card"]["retention"].get("avg_forgetting")}
            gm = h["group_means"]
            print(f"seed {s} {arm:10s} " + " ".join(f"{g}={gm[g]:.3f}" for g in GROUPS_TRAINED + GROUPS_HELDOUT) +
                  f" | aligned {al['matched_distinct']}/{al['n_true_used']} mods {al['n_modules']} | cpu {cpu_stream:.0f}s",
                  flush=True)
            for k in KS:
                print(f"     k={k}: " + " ".join(f"{g}={v:.3f}" for g, v in ks[k].items()), flush=True)
        t0 = time.process_time()
        r["true_table_ceiling"] = true_table_ceiling(ep)
        print(f"seed {s} true-table ceiling (privileged) cpu {time.process_time() - t0:.0f}s", flush=True)
        for k in KS:
            print(f"     k={k}: " + " ".join(f"{g}={v:.3f}" for g, v in r['true_table_ceiling'][k].items()), flush=True)
        res[s] = r
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1, default=float)


if __name__ == "__main__":
    main()
