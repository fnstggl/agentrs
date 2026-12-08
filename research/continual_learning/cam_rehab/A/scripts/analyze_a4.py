"""Analysis of CAM-REHAB-A4 (parameter-group ablations) + mapping of groups to the live ~86 M parameters."""
from __future__ import annotations

import glob
import json
import os

import numpy as np

import expkit  # noqa: F401
from expkit import RESULTS, atomic_json

from camrehab.metrics import mean_ci

EXP = "CAM-REHAB-A4"
D = os.path.join(RESULTS, EXP)
METRICS = {"norm_return": lambda e: e["heldout"]["norm_return"],
           "ver_auroc": lambda e: e["pred"].get("ver_auroc"),
           "within_spearman": lambda e: e["pred"].get("within_spearman"),
           "world_mse": lambda e: e["pred"].get("world_mse"),
           "q_ece_vs_oracle": lambda e: e["pred"].get("q_ece_vs_oracle")}


def main():
    R = {}
    for sd in sorted(glob.glob(os.path.join(D, "*", "seed*"))):
        if os.path.exists(os.path.join(sd, "DONE.json")):
            r = json.load(open(os.path.join(sd, "result.json")))
            R[(r["cell"], r["seed"])] = r
    seeds = sorted({s for _, s in R})
    cells = sorted({c for c, _ in R}, key=lambda c: (c != "full", c))
    summ = {"exp": EXP, "seeds": seeds, "cells": {}, "reset": {}}
    full = {s: R[("full", s)] for s in seeds if ("full", s) in R}
    for c in cells:
        rs = {s: R[(c, s)] for s in seeds if (c, s) in R}
        row = {}
        for m, get in METRICS.items():
            row[m] = mean_ci([get(r["trained"]) for r in rs.values()])
            row[m + "_vs_full"] = mean_ci([get(rs[s]["trained"]) - get(full[s]["trained"]) for s in rs
                                           if s in full and get(rs[s]["trained"]) is not None
                                           and get(full[s]["trained"]) is not None])
            row[m + "_gain_over_init"] = mean_ci([get(r["trained"]) - get(r["init"]) for r in rs.values()
                                                  if get(r["trained"]) is not None and get(r["init"]) is not None])
        row["trainable_params"] = list(rs.values())[0]["params"]
        summ["cells"][c] = row
    groups = sorted({g for r in full.values() for g in r.get("reset", {})})
    for g in groups:
        row = {}
        for m, get in METRICS.items():
            row[m + "_vs_full"] = mean_ci([get(full[s]["reset"][g]) - get(full[s]["trained"]) for s in full
                                           if get(full[s]["reset"][g]) is not None and get(full[s]["trained"]) is not None])
        row["reset_params"] = list(full.values())[0]["reset"][g]["reset_params"]
        summ["reset"][g] = row
    pm = os.path.join(RESULTS, "param_map.json")
    if os.path.exists(pm):
        summ["param_map"] = json.load(open(pm))
    atomic_json(os.path.join(D, "summary.json"), summ)
    print(f"{'cell':22s} {'nret':>8s} {'d_nret':>18s} {'verAUC':>8s} {'d_verAUC':>18s} {'rho':>7s} {'d_rho':>18s}")

    def fmt(x):
        return "   n/a" if x["mean"] is None else f"{x['mean']:+.3f} [{x['lo']:+.2f},{x['hi']:+.2f}]" if x["lo"] is not None else f"{x['mean']:+.3f}"
    for c, row in summ["cells"].items():
        print(f"{c:22s} {row['norm_return']['mean']:8.3f} {fmt(row['norm_return_vs_full']):>18s} "
              f"{(row['ver_auroc']['mean'] or 0):8.3f} {fmt(row['ver_auroc_vs_full']):>18s} "
              f"{(row['within_spearman']['mean'] or 0):7.3f} {fmt(row['within_spearman_vs_full']):>18s}")
    for g, row in summ["reset"].items():
        print(f"reset:{g:16s} {'':8s} {fmt(row['norm_return_vs_full']):>18s} {'':8s} {fmt(row['ver_auroc_vs_full']):>18s} "
              f"{'':7s} {fmt(row['within_spearman_vs_full']):>18s}")


if __name__ == "__main__":
    main()
