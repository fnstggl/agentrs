"""REHAB-VERIFY independent statistics for CAM-REHAB-A2 and A4 (own code; reads raw result.json only).

For every contrast: per-seed paired differences, 95 % t-interval, exact two-sided sign-flip permutation p-value
(2^n assignments), separately for builder seeds, fresh seeds, and pooled. Metric names follow the builder's raw
fields (heldout.norm_return / success / return; pred.ver_auroc / within_spearman).
usage: python indep_stats_a.py <out.json>
"""
from __future__ import annotations

import glob
import itertools
import json
import math
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SRC = {"builder": os.path.join(ROOT, "results/cam_rehab/A"), "fresh": os.path.join(HERE, "out/A")}


def ci(x):
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    n = len(a)
    o = {"n": n, "values": [round(float(v), 4) for v in a]}
    if n == 0:
        return o
    o["mean"] = float(a.mean())
    if n >= 2:
        h = stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / math.sqrt(n)
        o.update(lo=float(a.mean() - h), hi=float(a.mean() + h))
        obs = abs(a.mean())
        flips = [abs(np.mean(a * np.array(s))) for s in itertools.product((1, -1), repeat=n)]
        o["perm_p"] = float(np.mean([f >= obs - 1e-12 for f in flips]))
    return o


def load(exp, key):
    R = {}
    for src, root in SRC.items():
        for sd in glob.glob(os.path.join(root, exp, "*", "seed*")):
            if os.path.exists(os.path.join(sd, "DONE.json")):
                r = json.load(open(os.path.join(sd, "result.json")))
                R[(src, r[key], r["seed"])] = r
    return R


def a2(out):
    R = load("CAM-REHAB-A2", "cond")
    fin = lambda r, f="norm_return", k="heldout": r["checkpoints"][-1][k][f]
    auc = lambda r: float(np.mean([c["heldout"]["norm_return"] for c in r["checkpoints"]]))
    contrasts = [("parametric", "frozen"), ("parametric", "retrieval"), ("combined", "parametric"),
                 ("retrieval", "frozen"), ("parametric", "param_init"), ("context", "frozen"), ("cam_live", "context"),
                 ("combined", "retrieval"), ("cam_live", "frozen")]
    res = {}
    for sel in ("builder", "fresh", "pooled"):
        srcs = ("builder", "fresh") if sel == "pooled" else (sel,)
        seeds = sorted({(s, sd) for (s, c, sd) in R if s in srcs})
        row = {}
        for a, b in contrasts:
            pr = [(R[(s, a, sd)], R[(s, b, sd)]) for s, sd in seeds if (s, a, sd) in R and (s, b, sd) in R]
            gap = [x["checkpoints"][-1]["heldout"]["ref_oracle_return"] - x["checkpoints"][-1]["heldout"]["ref_random_return"]
                   for x, _ in pr]
            dret = [fin(x, "return") - fin(y, "return") for x, y in pr]
            row[f"{a}-{b}"] = {"norm_return": ci([fin(x) - fin(y) for x, y in pr]),
                               "success": ci([fin(x, "success") - fin(y, "success") for x, y in pr]),
                               "return": ci(dret),
                               # ratio of means: pooled return difference / pooled oracle-random gap (no per-seed
                               # division by small gaps)
                               "ratio_of_means_norm": float(np.mean(dret) / np.mean(gap)) if pr else None,
                               "auc_norm_return": ci([auc(x) - auc(y) for x, y in pr])}
        cl = [R[(s, "cam_live", sd)] for s, sd in seeds if (s, "cam_live", sd) in R]
        row["cam_live_learned-ordinary"] = {"norm_return": ci([fin(r, k="heldout_learned") - fin(r) for r in cl]),
                                            "return": ci([fin(r, "return", "heldout_learned") - fin(r, "return") for r in cl]),
                                            "ratio_of_means_norm": float(np.mean([fin(r, "return", "heldout_learned") - fin(r, "return") for r in cl]) /
                                                                         np.mean([r["checkpoints"][-1]["heldout"]["ref_oracle_return"] - r["checkpoints"][-1]["heldout"]["ref_random_return"] for r in cl])) if cl else None,
                                            "success": ci([fin(r, "success", "heldout_learned") - fin(r, "success")
                                                           for r in cl])}
        row["levels_norm_return"] = {c: ci([fin(R[(s, c, sd)]) for s, sd in seeds if (s, c, sd) in R])
                                     for c in ("frozen", "context", "retrieval", "parametric", "combined", "cam_live",
                                               "param_init")}
        row["ref_success"] = {k: ci([R[(s, "frozen", sd)]["checkpoints"][0]["heldout"][k] for s, sd in seeds
                                     if (s, "frozen", sd) in R]) for k in ("ref_random_success", "ref_oracle_success")}
        row["oracle_random_return_gap"] = ci([R[(s, "frozen", sd)]["checkpoints"][-1]["heldout"]["ref_oracle_return"] -
                                              R[(s, "frozen", sd)]["checkpoints"][-1]["heldout"]["ref_random_return"]
                                              for s, sd in seeds if (s, "frozen", sd) in R])
        row["seeds"] = [f"{s}:{sd}" for s, sd in seeds]
        res[sel] = row
    out["A2"] = res


def a4(out):
    R = load("CAM-REHAB-A4", "cell")
    M = {"norm_return": lambda e: e["heldout"]["norm_return"], "ver_auroc": lambda e: e["pred"].get("ver_auroc"),
         "within_spearman": lambda e: e["pred"].get("within_spearman"), "world_mse": lambda e: e["pred"].get("world_mse")}
    res = {}
    for sel in ("builder", "fresh", "pooled"):
        srcs = ("builder", "fresh") if sel == "pooled" else (sel,)
        fresh_cells = {c for (s, c, sd) in R if s == "fresh"}
        cells = sorted({c for (s, c, sd) in R if s in srcs and c != "full" and (sel == "builder" or c in fresh_cells)})
        row = {}
        fulls = {(s, sd): R[(s, "full", sd)] for (s, c, sd) in R if s in srcs and c == "full"}
        for c in cells:
            row[c] = {}
            for m, g in M.items():
                d = []
                for (s, sd), f in fulls.items():
                    if (s, c, sd) in R:
                        x, y = g(R[(s, c, sd)]["trained"]), g(f["trained"])
                        if x is not None and y is not None:
                            d.append(x - y)
                row[c][m] = ci(d)
        for grp in sorted({g for f in fulls.values() for g in f.get("reset", {})}):
            row[f"reset:{grp}"] = {m: ci([g(f["reset"][grp]) - g(f["trained"]) for f in fulls.values()
                                          if g(f["reset"][grp]) is not None and g(f["trained"]) is not None])
                                   for m, g in M.items()}
        row["full_gain_over_init_norm_return"] = ci([M["norm_return"](f["trained"]) - M["norm_return"](f["init"])
                                                     for f in fulls.values()])
        row["full_norm_return"] = ci([M["norm_return"](f["trained"]) for f in fulls.values()])
        row["seeds"] = sorted(f"{s}:{sd}" for s, sd in fulls)
        res[sel] = row
    out["A4"] = res


if __name__ == "__main__":
    o = {}
    a2(o)
    a4(o)
    with open(sys.argv[1] + ".tmp", "w") as f:
        json.dump(o, f, indent=1)
    os.replace(sys.argv[1] + ".tmp", sys.argv[1])
    for sel in ("builder", "fresh", "pooled"):
        print("A2", sel, {k: (round(v["norm_return"].get("mean", float("nan")), 3), round(v["norm_return"].get("lo", float("nan")), 3),
                              round(v["norm_return"].get("hi", float("nan")), 3), v["norm_return"]["n"])
                          for k, v in o["A2"][sel].items() if isinstance(v, dict) and "norm_return" in v})
