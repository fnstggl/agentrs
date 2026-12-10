"""K-D curriculum stress test: EGL (D's code), TableEGL and D's ORACLE-LAYOUT NMN on the `newfirst` variant
(t2_newfirst.py: unknown primitives only in the FIRST position of trained programs; everything else as calib).

  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:. \
  taskset -c 55 /workspace/venvs/clr/bin/python -m dni.teams.K.D.run_newfirst --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from dni.teams.D.learner.egl import EGL
from dni.teams.D.run_t2 import alignment
from dni.teams.D.tier2.controls import OracleNMN
from dni.teams.D.tier2.harness import GROUPS_HELDOUT, GROUPS_TRAINED, run
from dni.teams.K.D import t2_newfirst
from dni.teams.K.D.table_egl import TableEGL

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--arms", default="table_egl,egl,oracle_nmn")
    a = ap.parse_args()
    out = os.path.join(HERE, "runs", "newfirst.json")
    res = {}
    for s in a.seeds:
        ep = t2_newfirst.make({}, s)
        for arm in a.arms.split(","):
            if arm == "egl":
                L, ev = EGL(6, 12, seed=s), 1
            elif arm == "table_egl":
                L, ev = TableEGL(6, 12, seed=s), 1
            else:
                L, ev = OracleNMN(6, 12, ep.oracle_program, seed=s), len(ep.stream)
            t0 = time.process_time()
            r = run(ep, L, eval_every=ev)
            al = alignment(L, ep) if arm != "oracle_nmn" else None
            gm = r["group_means"]
            ev_ = [list(map(str, e)) for e in getattr(L, "events", []) if e[0] in ("grow", "fail", "drop-pending")]
            res.setdefault(arm, {})[s] = {"group_means": gm, "align": al, "cpu_s": time.process_time() - t0,
                                          "events": ev_[:80], "pending": getattr(L, "stats", dict)().get("pending")}
            print(f"seed {s} {arm:10s} " + " ".join(f"{g}={gm[g]:.3f}" for g in GROUPS_TRAINED + GROUPS_HELDOUT) +
                  (f" | aligned {al['matched_distinct']}/{al['n_true_used']} mods {al['n_modules']}" if al else "") +
                  f" | cpu {time.process_time() - t0:.0f}s", flush=True)
            with open(out, "w") as f:
                json.dump(res, f, indent=1, default=float)
    for arm, d in res.items():
        print(arm, {g: round(float(np.mean([d[s]["group_means"][g] for s in d])), 3)
                    for g in GROUPS_TRAINED + GROUPS_HELDOUT})


if __name__ == "__main__":
    main()
