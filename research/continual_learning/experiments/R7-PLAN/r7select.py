"""Tuning selection for the R7 arms (R7-EB4; copy of experiments/R6-PLAN/r6select.py; rule registered in the R7-TUNE-*
manifests before any run). Identical to the R5 rule (experiments/R5-PLAN/r5select.py): per (variant, arm) of R7-TUNE-<KEY>,
score(config) = mean over the tuning seeds of C.final_mean from the cell's metrics.json (failed cell / missing /
non-finite = -inf); selected = argmax (ties: lowest config index). Written ONCE, atomically, to
results/R7-EB4/tuning/<KEY>/SELECTION.json when every tuning cell is terminal; never rewritten.

    PYTHONPATH=src python experiments/R7-PLAN/r7select.py EB4X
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

METRIC = ("C", "final_mean")


def cell_status(d: str) -> str:
    if os.path.exists(os.path.join(d, "DONE.json")):
        return "done"
    ap = os.path.join(d, "ATTEMPTS.json")
    if os.path.exists(os.path.join(d, "FAILED.json")) and os.path.exists(ap) and \
            json.load(open(ap)).get("attempts", 0) >= MAX_ATTEMPTS:
        return "failed"
    return "pending"


def selection_path(key: str) -> str:
    return os.path.join(ROOT, "results", "R7-EB4", "tuning", key, "SELECTION.json")


def _metric(d: str) -> float:
    try:
        v = json.load(open(os.path.join(d, "metrics.json"))).get(METRIC[0], {}).get(METRIC[1])
    except (OSError, ValueError):
        return -math.inf
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else -math.inf


def select(key: str, write: bool = True) -> dict:
    m = reg.load_manifest(os.path.join(ROOT, "experiments", f"R7-TUNE-{key}", "manifest.json"))
    root = os.path.join(ROOT, "results", m["exp_id"])
    out = selection_path(key)
    if os.path.exists(out):
        return {"status": "exists", "path": out}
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
        e = g.setdefault(t["config_id"], {"kwargs": t["grid_kwargs"], "values": [], "index": int(t["config_id"][3:])})
        e["values"].append(_metric(d) if st == "done" else -math.inf)
    if pending:
        return {"status": "incomplete", "pending": len(pending)}
    selected, table = {}, {}
    for arm, cfgs in sorted(groups.items()):
        rows = []
        for cid, e in cfgs.items():
            vals = e["values"]
            sc = -math.inf if any(v == -math.inf for v in vals) else sum(vals) / len(vals)
            rows.append((sc, -e["index"], cid, e))
        table[arm] = {cid: {"score": (None if not math.isfinite(sc) else sc), "kwargs": e["kwargs"]}
                      for sc, _, cid, e in sorted(rows, key=lambda r: -r[1])}
        best = max(rows, key=lambda r: (r[0], r[1]))
        if math.isfinite(best[0]):
            selected[arm] = {"config_id": best[2], "kwargs": best[3]["kwargs"], "score": best[0],
                             "metric": ".".join(METRIC)}
    doc = {"family": key, "tuning_manifest": f"experiments/R7-TUNE-{key}/manifest.json",
           "tuning_manifest_sha256": reg.canonical_sha(m), "metric": ".".join(METRIC),
           "rule": "argmax over the 8 configurations of the mean over tuning seeds (failed = -inf; ties: lowest index)",
           "tuning_seeds": m["seeds"]["dev"], "selected": selected, "all_scores": table,
           "excluded_arms": sorted(set(groups) - set(selected)), "inputs": inputs, "time": time.time()}
    if write:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(os.path.join(os.path.dirname(out), ".lock"), "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            if not os.path.exists(out):
                tmp = out + f".tmp{os.getpid()}"
                with open(tmp, "w") as f:
                    json.dump(doc, f, indent=1, sort_keys=True)
                os.replace(tmp, out)
    return {"status": "written", "path": out, "n_selected": len(selected), "excluded": doc["excluded_arms"]}


if __name__ == "__main__":
    for k in sys.argv[1:]:
        print(k, json.dumps(select(k)))
