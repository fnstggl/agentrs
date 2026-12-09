"""REHAB-VERIFY independent re-analysis of CAM-REHAB-B4 (lineage retention gate). Own code; reads raw rows only.

1. Confusion counts per condition and gate (CAM per-run gate, lineage fixed, lineage noise-aware) against the
   evaluator's ground truth `degraded_truth`: misses (promoted & degraded) and false blocks (blocked & not degraded),
   with Wilson 95 % intervals on rates, builder seeds, fresh seeds, pooled.
2. Own re-implementation of the FIXED-tolerance lineage gate from its specification (bests from promoted attempts
   only; registered capabilities head 0.02 / routing 0.1 / policy 0.1 / encoder 0.05; block if drop > tol), run on the
   recorded capability values: (a) agreement with the builder's lineage_fixed column, (b) the same gate WITHOUT the
   policy-agreement capability (where do false blocks come from?).
3. Own replay of CAM's per-run gate on AUDIT-1's published live table (audit/CAM_LIVE_AUDIT.md §9), with and without
   the refusal outcomes the builder injects as "validation_refused".
usage: python indep_b4.py <out.json>
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SRC = {"builder": os.path.join(ROOT, "results/cam_rehab/B/CAM-REHAB-B4/synthetic"),
       "fresh": os.path.join(HERE, "out/B/CAM-REHAB-B4/synthetic")}
TOL = {"head": 0.02, "routing": 0.1, "policy": 0.1, "encoder": 0.05}


def wilson(k, n, z=1.959964):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(k / n, 3), round(c - h, 3), round(c + h, 3)]


def own_fixed_gate(rows, use=("head", "routing", "policy", "encoder")):
    best, out = {}, []
    for r in rows:
        caps = r["caps"]
        reasons = []
        for k, v in caps.items():
            comp = k.split("/")[0]
            if comp not in use or k not in best:
                continue
            if best[k] - v > TOL[comp]:
                reasons.append(k)
        prom = not reasons
        out.append((prom, reasons))
        if prom:
            for k, v in caps.items():
                if k not in best or v > best[k]:
                    best[k] = v
    return out


def confusion(rows_by_seed):
    c = {}
    for g in ("cam_promoted", "lineage_fixed", "lineage_noise_aware", "own_fixed", "own_fixed_no_policy"):
        miss = fb = deg = nd = 0
        for rows in rows_by_seed:
            for r in rows:
                if r.get(g) is None:
                    continue
                if r["degraded_truth"]:
                    deg += 1
                    miss += bool(r[g])
                else:
                    nd += 1
                    fb += (not r[g])
        c[g] = {"degraded": deg, "promoted_degraded": miss, "not_degraded": nd, "false_blocks": fb,
                "miss_rate": wilson(miss, deg), "false_block_rate": wilson(fb, nd)}
    return c


def synthetic():
    out, agree = {}, {"n": 0, "same": 0}
    data = {}
    for src, root in SRC.items():
        for f in sorted(glob.glob(os.path.join(root, "*", "seed*", "metrics.json"))):
            m = json.load(open(f))
            rows = [r for r in m["rows"] if r.get("cam_promoted") is not None]     # attempts CAM could judge
            allrows = m["rows"]
            own = own_fixed_gate(allrows)
            own_np = own_fixed_gate(allrows, use=("head", "routing", "encoder"))
            for r, (p, _), (q, _) in zip(allrows, own, own_np):
                r["own_fixed"], r["own_fixed_no_policy"] = p, q
                agree["n"] += 1
                agree["same"] += int(p == r["lineage_fixed"])
            data.setdefault((src, m["condition"]), []).append(rows)
    for sel in ("builder", "fresh", "pooled"):
        for cond in ("cam", "frozen", "destructive", "aggressive"):
            rs = [x for (s, c), v in data.items() if c == cond and (sel == "pooled" or s == sel) for x in v]
            if rs:
                out[f"{sel}/{cond}"] = {"n_seeds": len(rs), **confusion(rs)}
    out["own_fixed_vs_builder_lineage_fixed_agreement"] = agree
    return out


AUDIT = [  # audit/CAM_LIVE_AUDIT.md §9 table: (run, ckpt, live promoted, AGR cm-live, cm-planning, mech, record-item, webfact)
    ("20261201T013144Z", "#1", True, 1.0, 1.0, 1.0, 1.0, 1.0),
    ("20261201T062427Z", "#1", True, 1.0, 1.0, 1.0, 1.0, 1.0),
    ("20261201T062427Z", "#2", False, 1.0, 1.0, 1.0, 1.0, 1.0),
    ("20261201T062427Z", "#4", False, 0.458, 0.583, 1.0, 1.0, 1.0),
    ("20261201T231705Z", "#1", True, 1.0, 1.0, 1.0, 1.0, 1.0),
    ("20261202T204943Z", "#1", True, 1.0, 1.0, 1.0, 1.0, 1.0),
    ("run20", "#1", True, 0.958, 0.125, 1.0, 1.0, 0.875),
    ("run22", "#1", True, 0.833, 1.0, 0.25, 0.125, 0.0),
    ("run22", "#2", False, 0.542, 0.917, 0.0, 0.75, 1.0),
]


def replay():
    """CAM's gate (checkpoint.py:919-999@c8db8c48a, max_retention_drop 0.1 from agent.py:328): baseline = last
    promoted checkpoint of the same run; first attempt of a run has none. Retention only (the table does not give the
    validation numbers); live refusals the retention rule cannot explain must come from validation."""
    rows, base, run = [], None, None
    lineage_best = None
    for (r, ck, live, *agr) in AUDIT:
        if r != run:
            run, base = r, None
        drops = [round(b - a, 3) for a, b in zip(agr, base)] if base else []
        ret_refuse = any(d > 0.1 for d in drops)
        lin_drop = [round(b - a, 3) for a, b in zip(agr, lineage_best)] if lineage_best else []
        rows.append({"run": r, "ckpt": ck, "live_promoted": live, "has_baseline": base is not None,
                     "retention_rule_refuses": ret_refuse, "replica_retention_only": not ret_refuse,
                     "matches_live_retention_only": (not ret_refuse) == live,
                     "lineage_fixed_drop_max": max(lin_drop) if lin_drop else None})
        if live:                                   # the live trajectory: promoted checkpoints become baselines
            base = list(agr)
            lineage_best = list(agr) if lineage_best is None else [max(a, b) for a, b in zip(agr, lineage_best)]
    return {"rows": rows, "n_match_retention_only": sum(x["matches_live_retention_only"] for x in rows),
            "n_first_of_run": sum(not x["has_baseline"] for x in rows),
            "live_refusals_unexplained_by_retention": [f"{x['run']} {x['ckpt']}" for x in rows
                                                       if not x["live_promoted"] and not x["retention_rule_refuses"]]}


if __name__ == "__main__":
    o = {"synthetic": synthetic(), "replay": replay()}
    with open(sys.argv[1] + ".tmp", "w") as f:
        json.dump(o, f, indent=1)
    os.replace(sys.argv[1] + ".tmp", sys.argv[1])
    for k, v in o["synthetic"].items():
        if isinstance(v, dict) and "cam_promoted" in v:
            print(k, {g: (x["promoted_degraded"], x["degraded"], x["false_blocks"], x["not_degraded"]) for g, x in v.items()
                      if isinstance(x, dict)})
    print("agreement", o["synthetic"]["own_fixed_vs_builder_lineage_fixed_agreement"])
    print("replay", o["replay"]["n_match_retention_only"], o["replay"]["n_first_of_run"],
          o["replay"]["live_refusals_unexplained_by_retention"])
