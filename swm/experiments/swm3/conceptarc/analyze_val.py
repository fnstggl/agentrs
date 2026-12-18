"""Amendment 3 confirmatory analysis on VAL (counts only): H1 familiar-concept accuracy, H2 cost, H3 unfamiliar-concept
accuracy. Per task: repeats averaged; level B = the state from the task's own half, level C = the other half's."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_ca import per_task, boot

PFX = sys.argv[1] if len(sys.argv) > 1 else "val"
F = per_task([f"{PFX}_fresh_r0", f"{PFX}_fresh_r1"])
GA = per_task([f"{PFX}_v3GA32_r0", f"{PFX}_v3GA32_r1"])
GB = per_task([f"{PFX}_v3GB32_r0", f"{PFX}_v3GB32_r1"])
tids = sorted(F)
B = {t: (GA if F[t]["half"] == "GA" else GB)[t] for t in tids}
C = {t: (GB if F[t]["half"] == "GA" else GA)[t] for t in tids}
groups = {t: F[t]["group"] for t in tids}
out = {"n_tasks": len(tids), "fresh": {}, "B": {}, "C": {}, "tests": {}}
for m in ("any3", "top1", "calls", "usd", "tout", "pcv", "zero_call"):
    out["fresh"][m] = round(sum(F[t][m] for t in tids) / len(tids), 4)
    out["B"][m] = round(sum(B[t][m] for t in tids) / len(tids), 4)
    out["C"][m] = round(sum(C[t][m] for t in tids) / len(tids), 4)
    out["tests"][f"B-fresh {m}"] = [round(x, 4) for x in boot({t: B[t][m] - F[t][m] for t in tids}, groups)]
    out["tests"][f"C-fresh {m}"] = [round(x, 4) for x in boot({t: C[t][m] - F[t][m] for t in tids}, groups)]
h1 = out["tests"]["B-fresh any3"]; h2 = out["tests"]["B-fresh usd"]; h3 = out["tests"]["C-fresh any3"]
hn = ("H1", "H2", "H3") if PFX == "val" else ("H4", "H5", "H6")
out["verdict"] = {f"{hn[0]}_level_B_accuracy": "supported" if h1[1] > 0 else "not supported",
                  f"{hn[2]}_cost_lower": "supported" if h2[2] < 0 else "not supported",
                  f"{hn[1]}_negative_transfer_level_C": "declared" if h3[2] < 0 else "not declared"}
curve = {}
for lab, runs in ((("n08", ["val_v3GA08"]), ("n16", ["val_v3GA16"]), ("n32", ["val_v3GA32_r0", "val_v3GA32_r1"]))
                  if PFX == "val" else ()):
    A = per_task(runs)
    for lv, hh in (("B", "GA"), ("C", "GB")):
        ts = [t for t in tids if F[t]["half"] == hh]
        curve[f"{lab}_{lv}"] = {m: [round(x, 4) for x in boot({t: A[t][m] - F[t][m] for t in ts}, groups)]
                                for m in ("any3", "calls", "usd")}
if curve:
    out["experience_curve_GA"] = curve
out["worse_B"] = [t for t in tids if B[t]["any3"] < F[t]["any3"] - 1e-9]
out["better_B"] = [t for t in tids if B[t]["any3"] > F[t]["any3"] + 1e-9]
print(json.dumps(out, indent=1))
name = "val_confirmatory.json" if PFX == "val" else "final_confirmatory.json"
Path(__file__).resolve().parents[3].joinpath(f"results/swm3/conceptarc/{name}").write_text(json.dumps(out, indent=1))
