"""REPRO-2 item 6: compare X3 run_main reruns (FML, MLP+replay) with the builder's v2 JSON, and summarise all seeds."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import fmt, ci95
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
B = os.path.join(R, "proposals", "X3", "proto", "results")
C = os.path.join(R, "reviews", "repro", "code", "REPRO-2", "x3", "runs")
FQ = "FQI-per-task(3000 labelled)"


def scoreA(rows, k):
    return sum(r[k] - r["random"] for r in rows) / sum(r["oracle"] - r["random"] for r in rows)


def scoreB(rows, k):
    return float(np.median([(r[k] - r["random"]) / (r["oracle"] - r["random"]) for r in rows]))


summ = {}
for s in (0, 1, 2, 3, 4):
    p = os.path.join(C, f"main_s{s}_v2.json")
    if not os.path.exists(p):
        continue
    me = json.load(open(p))
    if s <= 2:
        th = json.load(open(os.path.join(B, f"main_s{s}_v2.json")))
        for n in ("FML", "MLP+replay"):
            same_seg = me["per_seg"][n] == th["per_seg"][n]
            same_ck = all(me["ckpt"][c]["m"][n] == th["ckpt"][c]["m"][n] for c in me["ckpt"])
            same_plan = all(all(a[n] == b[n] for a, b in zip(me["plan"][c], th["plan"][c])) for c in me["plan"])
            print(f"seed {s} {n}: per-seg identical {same_seg}; checkpoint evals identical {same_ck}; planning returns identical {same_plan}")
        same_or = all(all(a[k] == b[k] for a, b in zip(me["plan"][c], th["plan"][c]) for k in ("oracle", "random", FQ)) for c in me["plan"])
        print(f"seed {s} oracle/random/FQI returns identical: {same_or}")
    ck = me["ckpt"]["100"]["m"]["FML"]
    d = dict(modules=me["per_seg"]["FML"]["modules"][-1], modules_curve=[me["per_seg"]["FML"]["modules"][c - 1] for c in (10, 25, 50, 75, 100)],
             past_median=float(np.median(ck["past"])), past_worst=float(np.max(ck["past"])),
             share_past_lt005=float(np.mean(np.array(ck["past"]) < 0.05)), unseen_median=float(np.median(ck["unseen"])),
             idacc_past=float(np.mean(ck["past_idacc"])), idacc_unseen=float(np.mean(ck["unseen_idacc"])),
             purity=ck.get("purity"), mlp_past_median=float(np.median(me["ckpt"]["100"]["m"]["MLP+replay"]["past"])))
    for c in ("25", "100"):
        rows = me["plan"][c]
        for k in ("FML", "MLP+replay", FQ):
            d[f"A{c}_{k}"] = scoreA(rows, k); d[f"B{c}_{k}"] = scoreB(rows, k)
        d[f"pertask{c}_FML"] = [round((r["FML"] - r["random"]) / (r["oracle"] - r["random"]), 3) for r in rows]
    summ[s] = d
keys = [k for k in summ[0] if k not in ("modules_curve",) and not k.startswith("pertask")]
for grp, seeds in (("builder seeds 0-2", [0, 1, 2]), ("fresh seeds 3-4", [3, 4]), ("all 5", [0, 1, 2, 3, 4])):
    seeds = [s for s in seeds if s in summ]
    print(f"\n== {grp} (n={len(seeds)})")
    for k in keys:
        vals = [summ[s][k] for s in seeds]
        print(f"  {k}: {[round(v, 3) if v is not None else None for v in vals]}  mean[95%CI] {fmt(vals)}")
    for s in seeds:
        print(f"  seed {s} modules curve {summ[s]['modules_curve']}; per-task normalised FML @100 {summ[s]['pertask100_FML']}")
json.dump(summ, open(os.path.join(C, "..", "x3_summary.json"), "w"), indent=1)
