"""Tuning selection (EVAL-P5; rule registered in every R5 manifest before any run).

Per family FAM and per (variant, arm) of R5-TUNE-FAM: score(config) = mean over the tuning seeds of the selection
metric read from the cell's metrics.json (C.final_mean; F.current_regime_mean on EB6); a failed cell (no DONE.json
after the runner's retries) or a missing / non-finite metric scores -inf; the selected configuration is the argmax
(ties: lowest config index). Written ONCE, atomically, to results/R5/tuning/FAM/SELECTION.json when every tuning
cell of FAM is terminal (done or finally failed); an existing SELECTION.json is never rewritten (screening cells
record its sha256). An arm whose 8 configurations all failed gets no entry (its screening cells stay blocked and are
reported as excluded).

    PYTHONPATH=src python experiments/R5-PLAN/r5select.py EB6 [EB8 ...]       # prints status, writes when complete
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))

from clr.evalx import registry as reg  # noqa: E402
from clr.evalx.runner import MAX_ATTEMPTS, cells_of  # noqa: E402

METRIC = {"EB6": ("F", "current_regime_mean")}
DEFAULT_METRIC = ("C", "final_mean")
# Deviation (registry, 2026-12-09): the `fresh` reference arm is re-initialised at every boundary BEFORE each
# evaluation row, so its row-based metrics are ~ chance for every configuration; it is selected on its mean
# just-learned score instead (famx diag_mean: last within-segment curve point, measured before the reset).
ARM_METRIC = {"fresh": ("famx", "diag_mean")}


def cell_status(d: str) -> str:
    if os.path.exists(os.path.join(d, "DONE.json")):
        return "done"
    ap = os.path.join(d, "ATTEMPTS.json")
    if os.path.exists(os.path.join(d, "FAILED.json")) and os.path.exists(ap) and \
            json.load(open(ap)).get("attempts", 0) >= MAX_ATTEMPTS:
        return "failed"
    return "pending"


def _metric(d: str, sec: str, key: str) -> float:
    if sec == "famx":
        sys.path.append(HERE)
        import famx
        v = famx.cell_metrics(d).get(key)
        return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else -math.inf
    p = os.path.join(d, "metrics.json")
    try:
        v = json.load(open(p)).get(sec, {}).get(key)
    except (OSError, ValueError):
        return -math.inf
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else -math.inf


def select(fam: str, write: bool = True) -> dict:
    mpath = os.path.join(ROOT, "experiments", f"R5-TUNE-{fam}", "manifest.json")
    m = reg.load_manifest(mpath)
    root = os.path.join(ROOT, "results", m["exp_id"])
    out_dir = os.path.join(ROOT, "results", "R5", "tuning", fam)
    out = os.path.join(out_dir, "SELECTION.json")
    if os.path.exists(out):
        return {"status": "exists", "path": out}
    sec, key = METRIC.get(fam, DEFAULT_METRIC)
    groups: dict = {}
    inputs: dict = {}
    pending = []
    for c in cells_of(m):
        d = os.path.join(root, c["label"])
        st = cell_status(d)
        inputs[c["label"]] = st
        if st == "pending":
            pending.append(c["label"])
            continue
        t = c["tuning"]
        g = groups.setdefault(f"{t['variant']}/{t['arm']}", {})
        e = g.setdefault(t["config_id"], {"kwargs": t["grid_kwargs"], "values": [],
                                          "index": int(t["config_id"][3:])})
        s2, k2 = ARM_METRIC.get(t["arm"], (sec, key))
        e["metric"] = f"{s2}.{k2}"
        e["values"].append(_metric(d, s2, k2) if st == "done" else -math.inf)
    if pending:
        return {"status": "incomplete", "pending": len(pending)}
    selected, table = {}, {}
    for arm, cfgs in sorted(groups.items()):
        rows = []
        for cid, e in cfgs.items():
            vals = e["values"]
            sc = -math.inf if any(v == -math.inf for v in vals) else sum(vals) / len(vals)
            rows.append((sc, -e["index"], cid, e))
        table[arm] = {cid: {"score": (None if not math.isfinite(sc) else sc), "kwargs": e["kwargs"],
                            "metric": e.get("metric")}
                      for sc, _, cid, e in sorted(rows, key=lambda r: -r[1])}
        best = max(rows, key=lambda r: (r[0], r[1]))
        if math.isfinite(best[0]):
            selected[arm] = {"config_id": best[2], "kwargs": best[3]["kwargs"], "score": best[0],
                             "metric": best[3].get("metric")}
    doc = {"family": fam, "tuning_manifest": f"experiments/R5-TUNE-{fam}/manifest.json",
           "tuning_manifest_sha256": reg.canonical_sha(m), "metric": f"{sec}.{key}",
           "rule": "argmax over the 8 configurations of the mean over tuning seeds (failed = -inf; ties: lowest index); "
                   "arm `fresh`: famx.diag_mean (registry deviation)",
           "tuning_seeds": m["seeds"]["dev"], "selected": selected, "all_scores": table,
           "excluded_arms": sorted(set(groups) - set(selected)), "inputs": inputs, "time": time.time()}
    if write:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, ".lock"), "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            if not os.path.exists(out):
                tmp = out + f".tmp{os.getpid()}"
                with open(tmp, "w") as f:
                    json.dump(doc, f, indent=1, sort_keys=True)
                os.replace(tmp, out)
    return {"status": "written", "path": out, "n_selected": len(selected), "excluded": doc["excluded_arms"]}


if __name__ == "__main__":
    for fam in sys.argv[1:]:
        print(fam, json.dumps(select(fam)))
