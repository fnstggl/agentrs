"""Summarise SYN-WILD check cells and score the pre-registered predictions of PREDICTIONS.md §A.

    /workspace/venvs/clr/bin/python reviews/R3/SYN-WILD/checks/summarize.py [out|out_posthoc]
Writes checks/<dir>/SUMMARY.json and prints a table (seed values, mean, 95% t half-width with n = 3 or 6).
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}


def ci(v):
    v = [x for x in v if x is not None]
    if not v:
        return None, None
    m = sum(v) / len(v)
    if len(v) < 2:
        return m, None
    s = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
    return m, T95.get(len(v), 2.0) * s / math.sqrt(len(v))


def main(sub):
    rows = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(HERE, sub, "*.json"))):
        if p.endswith("SUMMARY.json"):
            continue
        d = json.load(open(p))
        s, ex = d["summary"], d["extras"]
        r = {"seed": d["seed"], "final_mean": s.get("final_mean"), "forgetting_max": s.get("forgetting_max"),
             "forgetting_mean": s.get("forgetting_mean"), "novel": s.get("novel_mean"),
             "bytes": d["resources"].get("persistent_bytes"), "local_blocks": d["resources"].get("n_local_blocks"),
             "regions": d["resources"].get("n_regions"), "wall_s": d["wall_s"]}
        if d["family"] == "E-B7":
            r.update({"p1_forg_max": d["phase1_forgetting_max"], "bitwise_frac": d["phase1_bitwise_identical_frac"],
                      "p1_max_abs_change": d["phase1_max_abs_change"], "p1_final": ex.get("phase1_final_mean"),
                      "p1_diag": ex.get("phase1_diag_mean"), "p2": ex.get("phase2_final_mean"),
                      "shell": ex.get("shell_final"), "f0_ceiling_p2": ex.get("f0_ceiling_phase2"),
                      "blocks_end_p1": (d.get("resources_end_phase1") or {}).get("n_local_blocks")})
        if d["family"] == "E-B3":
            r.update({"gap_prot_fresh": d.get("protected_minus_fresh_mean"),
                      "boundary": s.get("split_boundary_mean"), "unseen": s.get("split_unseen_region_mean"),
                      "protected": s.get("split_protected_mean")})
            if "log_evidence" in d:
                r["log_evidence_final"] = d["log_evidence"][-1][1]
        if "log" in d:
            L = d["log"]
            r.update({"violation_batches": L["violation_batches"], "pinned_batches": L["pinned_batches"],
                      "conflict_points": L["conflict_points"], "seal_batch": L["seal_batch"],
                      "growth_batches": [g["batch"] for g in L["growth_events"]]})
        if "coverage_mean" in d:
            r.update({"coverage_mean": d["coverage_mean"], "coverage_min": d["coverage_min"],
                      "cert_ratio_max": d["cert_ratio_max"]})
        rows[(d["family"], d["preset"], d["variant"])].append(r)
    out = {}
    for key in sorted(rows):
        rs = sorted(rows[key], key=lambda r: r["seed"])
        agg = {}
        for f in rs[0]:
            vals = [r.get(f) for r in rs]
            if all(isinstance(v, (int, float)) or v is None for v in vals) and f != "seed":
                m, h = ci([v for v in vals if v is not None])
                agg[f] = {"seeds": vals, "mean": m, "ci95": h}
            else:
                agg[f] = {"seeds": vals}
        out["|".join(key)] = agg
        print("==", key, "n =", len(rs))
        for f, a in agg.items():
            if f in ("seed",):
                continue
            sv = ", ".join("—" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v)) for v in a["seeds"])
            ms = "" if a.get("mean") is None else f"  mean {a['mean']:.4g}" + ("" if a.get("ci95") is None
                                                                               else f" ± {a['ci95']:.3g}")
            print(f"   {f:20s} [{sv}]{ms}")
    # evidence comparison (A3.1): tensor vs concat, per seed
    ev = {}
    for key, agg in out.items():
        if key.startswith("E-B3|calib|W0-") and "log_evidence_final" in agg:
            ev[key.split("|")[2]] = agg["log_evidence_final"]["seeds"]
    if ev:
        print("== A3.1 log evidence (tensor - concat) per seed:",
              [round(a - b, 1) for a, b in zip(ev.get("W0-tensor", []), ev.get("W0-concat", []))])
        out["A3.1_evidence_diff"] = [a - b for a, b in zip(ev.get("W0-tensor", []), ev.get("W0-concat", []))]
    with open(os.path.join(HERE, sub, "SUMMARY.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out")
