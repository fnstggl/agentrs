"""Summarise RES-F-ROUTE-EVALX cells (clr.evalx outputs) and compare with the in-process harness (RES-F-ROUTE)."""
from __future__ import annotations

import glob
import json
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results", "RES-F", "ROUTE-EVALX")
HAR = os.path.join(ROOT, "results", "RES-F", "ROUTE")
EPMAP = {"e5hist": "E5-history", "e6abcab": "E6-calib"}


def _r(x):
    return "–" if x is None else f"{x:.3f}"


def main():
    rows = []
    for d in sorted(glob.glob(os.path.join(RES, "*__s*"))):
        if not os.path.exists(os.path.join(d, "DONE.json")):
            continue
        cfg, seed = os.path.basename(d).split("__s")
        ep, router = cfg.split("-", 1)
        m = json.load(open(os.path.join(d, "metrics.json")))
        ck = json.load(open(os.path.join(d, "checks.json")))
        z = np.load(os.path.join(d, "R.npz"))
        fin = float(np.nanmean(z["R_sealed"][-1]))
        per = ck.get("persistence") or []
        pb = all(p.get("outputs", {}).get("bitwise_all") for p in per) if per else None
        hp = os.path.join(HAR, f"{EPMAP[ep]}__{router}__{seed}.json")
        har = json.load(open(hp)) if os.path.exists(hp) else {}
        rows.append({"episode": EPMAP[ep], "router": router, "seed": int(seed), "evalx_final_sealed": fin,
                     "harness_final_sealed": har.get("final_score_mean"),
                     "forgetting_mean": m["C"].get("forgetting_mean"), "F": m.get("F"),
                     "flags": sorted(k for k, v in m["flags"].items() if v),
                     "persistence_bitwise": pb, "batch_max_abs": m["B"]["batch_invariance"].get("max_abs"),
                     "batch_rows_bitwise": m["B"]["batch_invariance"].get("rows_bitwise"),
                     "routing": ck.get("routing")})
    lines = ["# RES-F-ROUTE-EVALX: routers under the independent separate-process evaluator (task-free) [EMP-ours]", "",
             "clr.evalx: learner in a separate process (uid-isolated), no end_task, randomised mixed-context batches "
             "plus single-sample re-queries, canaries, purity probe, kill-and-restart persistence at mid and final rows, "
             "fresh-learner reference. 'harness' = the in-process RES-F-ROUTE value for the same (episode, router, seed); "
             "on E6 both are means over revised cells and are not comparable across protocols.", "",
             "| episode | router | seed | evalx final sealed R² | harness | C forgetting mean | F current / recurring-old | "
             "restart bitwise | single vs mixed max abs (rows bitwise) | flags |", "|" + "---|" * 10]
    for r in rows:
        F = r["F"] or {}
        hs = "–" if r["harness_final_sealed"] is None else f"{r['harness_final_sealed']:.3f}"
        lines.append(f"| {r['episode']} | {r['router']} | {r['seed']} | {r['evalx_final_sealed']:.3f} | {hs} | "
                     f"{r['forgetting_mean'] if r['forgetting_mean'] is None else round(r['forgetting_mean'], 4)} | "
                     f"{_r(F.get('current_regime_mean'))} / {_r(F.get('recurring_old_regime_mean'))} | {r['persistence_bitwise']} | "
                     f"{r['batch_max_abs']:.1e} ({r['batch_rows_bitwise']}) | {', '.join(r['flags']) or 'none'} |")
    json.dump(rows, open(os.path.join(RES, "analysis.json"), "w"), indent=1, default=str)
    open(os.path.join(RES, "ANALYSIS.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
