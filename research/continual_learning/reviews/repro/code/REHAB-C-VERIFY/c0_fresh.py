"""Claim 7 (fresh seeds): REHAB-C's C0 instrument (rehab_c.mechgate.measure, builder code, read-only) on stationary
tasks (markov, delayed) and on recurring, fresh seeds 40-44 (measure() uses family_offset = seed and sealed stream
9_100_000 + seed, so these are families 40-44, never used by REHAB-C's C0 = seeds 0-2). Counts MechLearner's
version switches / spawns per 120-episode uniform-policy stream; the truth is 0 regime switches on markov / delayed
and 3 on recurring. usage: python c0_fresh.py -> results/cam_rehab/VERIFY-C/c0_fresh.json"""
from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vc_common import OUT_ROOT, atomic_json  # noqa: E402

from rehab_c.mechgate import measure  # noqa: E402

if __name__ == "__main__":
    out = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rows": []}
    path = os.path.join(OUT_ROOT, "c0_fresh.json")
    for task in ("markov", "delayed", "recurring"):
        for seed in (40, 41, 42, 43, 44):
            t0 = time.time()
            r = measure(task, seed)
            row = {"task": task, "seed": seed, "switch": r["counts"].get("switch"), "spawn": r["counts"].get("spawn"),
                   "confirmed": [v["n_confirmed"] for v in r["per_var"]], "sparse": r["sparse_indegree"],
                   "recurring": r["recurring_versions"], "pass": r["pass"],
                   "truth_regime_switches": r["truth"]["regime_switches"], "n": r["n_transitions"],
                   "seconds": time.time() - t0}
            out["rows"].append(row)
            print(row, flush=True)
            atomic_json(path, out)
