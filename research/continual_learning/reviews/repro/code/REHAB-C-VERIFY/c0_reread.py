"""Claim 7: re-read REHAB-C's raw C0 cells (switch / spawn counts, confirmed versions, flags) -> c0_reread.json."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from vc_common import OUT_ROOT, REHABC_RESULTS, atomic_json
rows = []
for t in ("markov", "recurring", "delayed", "silent_rare", "labworld"):
    for s in range(3):
        d = os.path.join(REHABC_RESULTS, "CAM-REHAB-C0", t, f"seed{s}")
        if not os.path.exists(os.path.join(d, "DONE.json")):
            rows.append({"task": t, "seed": s, "done": False}); continue
        r = json.load(open(os.path.join(d, "result.json")))
        rows.append({"task": t, "seed": s, "switch": r["counts"].get("switch"), "spawn": r["counts"].get("spawn"),
                     "confirmed": [v["n_confirmed"] for v in r["per_var"]], "sparse": r["sparse_indegree"],
                     "recurring": r["recurring_versions"], "pass": r["pass"],
                     "truth_regime_switches": r["truth"]["regime_switches"], "n": r["n_transitions"]})
        print(rows[-1])
atomic_json(os.path.join(OUT_ROOT, "c0_reread.json"), {"rows": rows})
