"""Step 0: what is recorded. Prints one line per stream; writes results/swm3/synth/inventory.json (counts only)."""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from swm2.synth import data as D  # noqa: E402

results = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[3] / "results/swm3/slb"
runs = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/Users/beckettzahedi/Projects/agentrs-swm3-slbfix/_runs")
out = []
for s in D.discover(results, runs):
    st = D.load_stream(s)
    m = lambda xs: round(sum(xs) / len(xs), 1) if xs else None  # noqa: E731
    cat = lambda cs: dict(collections.Counter(c["cat"] for c in cs))  # noqa: E731
    row = {"stream": s["name"], "scenario": s["scenario"], "serving_rows": st["n_serving_rows"],
           "serving_cases": len(st["serving"]), "serving_with_decision": sum(1 for c in st["serving"] if c["calls"]),
           "serving_cat": cat(st["serving"]), "serving_score": m([c["score"] for c in st["serving"]]),
           "test_rows": st["n_test_rows"], "test_cases": len(st["test"]),
           "test_with_decision": sum(1 for c in st["test"] if c["calls"]), "test_cat": cat(st["test"]),
           "test_hidden": m([c["score"] for c in st["test"] if c["cat"] == "hidden"]),
           "test_fs": m([c["score"] for c in st["test"] if c["cat"] != "hidden"]),
           "multi_part_test": sum(1 for c in st["test"] if c["parts"]),
           "scores": dict(collections.Counter(c["score"] for c in st["serving"] + st["test"]))}
    out.append(row)
    print(json.dumps(row))
dst = HERE.parents[3] / "results/swm3/synth"
dst.mkdir(parents=True, exist_ok=True)
(dst / "inventory.json").write_text(json.dumps(out, indent=1))
