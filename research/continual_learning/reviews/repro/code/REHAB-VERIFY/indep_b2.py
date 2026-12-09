"""REHAB-VERIFY independent re-analysis of CAM-REHAB-B2 sparse (evidence-aware gating). Own code; raw files only.

Per seed: skip fraction recomputed from updates.jsonl (learning pathways per_decision + frequent, applied == False),
final held-out KL (metrics.json final.kl), learning gain of the ungated learner (initial.kl - final.kl), stable rank.
Contrasts (paired by seed): gate_info - cam, gate_gradnorm - gate_info, gate_gradnorm - cam; t-intervals, exact
sign-flip p; equivalence: the gate_info - cam interval expressed as a fraction of the ungated learning gain.
Also: is the gradnorm gate really budget-matched (its skip fraction vs gate_info's)?
usage: python indep_b2.py <out.json>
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
SRC = {"builder": os.path.join(ROOT, "results/cam_rehab/B/CAM-REHAB-B2/sparse"),
       "fresh": os.path.join(HERE, "out/B/CAM-REHAB-B2/sparse")}


def ci(x):
    a = np.asarray(x, float)
    n = len(a)
    o = {"n": n, "values": [float(v) for v in a]}
    if n:
        o["mean"] = float(a.mean())
    if n >= 2:
        h = stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / math.sqrt(n)
        o.update(lo=float(a.mean() - h), hi=float(a.mean() + h))
        obs = abs(a.mean())
        o["perm_p"] = float(np.mean([abs(np.mean(a * np.array(s))) >= obs - 1e-15
                                     for s in itertools.product((1, -1), repeat=n)]))
    return o


def load():
    R = {}
    for src, root in SRC.items():
        for d in glob.glob(os.path.join(root, "*", "seed*")):
            if not os.path.exists(os.path.join(d, "DONE.json")):
                continue
            m = json.load(open(os.path.join(d, "metrics.json")))
            up = os.path.join(d, "updates.jsonl")
            fh = open(up) if os.path.exists(up) else __import__("gzip").open(up + ".gz", "rt")
            ups = [json.loads(x) for x in fh if x.strip()]
            learn = [u for u in ups if u.get("pathway") in ("per_decision", "frequent")]
            skip = sum(not u.get("applied", True) for u in learn) / max(1, len(learn))
            R[(src, m["strategy"], m["seed"])] = {
                "final_kl": m["final"]["kl"], "init_kl": m["initial"]["kl"], "skip_own": skip,
                "skip_builder": m["skip_fraction"], "sr0": m["stable_rank_core"][0], "sr1": m["stable_rank_core"][1],
                "n_learn": len(learn),
                "boot_share_of_updates": sum(u.get("class") == "bootstrapped" for u in learn) / max(1, len(learn)),
                "skipped_classes": {c: sum(1 for u in learn if not u.get("applied", True) and u.get("class") == c)
                                    for c in ("verified", "bootstrapped", "near_zero")}}
    return R


def main():
    R = load()
    out = {}
    for sel in ("builder", "fresh", "pooled"):
        seeds = sorted({(s, sd) for (s, st, sd) in R if sel == "pooled" or s == sel})
        g = lambda st, k: [R[(s, st, sd)][k] for s, sd in seeds if (s, st, sd) in R]
        pair = lambda a, b, k: [R[(s, a, sd)][k] - R[(s, b, sd)][k] for s, sd in seeds
                                if (s, a, sd) in R and (s, b, sd) in R]
        row = {"seeds": [f"{s}:{sd}" for s, sd in seeds],
               "skip_gate_info_own": ci(g("gate_info", "skip_own")),
               "skip_gate_info_matches_builder": all(abs(R[k]["skip_own"] - R[k]["skip_builder"]) < 1e-12 for k in R),
               "skip_gate_gradnorm_own": ci(g("gate_gradnorm", "skip_own")),
               "gain_cam": ci([R[(s, "cam", sd)]["init_kl"] - R[(s, "cam", sd)]["final_kl"] for s, sd in seeds
                               if (s, "cam", sd) in R]),
               "gate_info-cam": ci(pair("gate_info", "cam", "final_kl")),
               "gate_gradnorm-gate_info": ci(pair("gate_gradnorm", "gate_info", "final_kl")),
               "gate_gradnorm-cam": ci(pair("gate_gradnorm", "cam", "final_kl")),
               "stable_rank_end_gate_info-cam": ci(pair("gate_info", "cam", "sr1")),
               "skipped_classes_gate_info": [R[(s, "gate_info", sd)]["skipped_classes"] for s, sd in seeds
                                             if (s, "gate_info", sd) in R]}
        gi, gain = row["gate_info-cam"], row["gain_cam"]
        if gi.get("lo") is not None and gain.get("mean"):
            row["gate_info-cam_ci_as_fraction_of_gain"] = [gi["lo"] / gain["mean"], gi["hi"] / gain["mean"]]
        out[sel] = row
    with open(sys.argv[1] + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(sys.argv[1] + ".tmp", sys.argv[1])
    for sel, row in out.items():
        print(sel, {k: (round(v["mean"], 5), round(v.get("lo", float("nan")), 5), round(v.get("hi", float("nan")), 5),
                        v.get("perm_p"), v["n"]) if isinstance(v, dict) and "mean" in v else v
                    for k, v in row.items() if k not in ("seeds", "skipped_classes_gate_info")})


if __name__ == "__main__":
    main()
