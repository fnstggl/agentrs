"""WS-REV2 closure check (REV_PHASE3_FINAL_CLOSURE): the F1 family directional counts of WS-STAT round 6 (bimodal
seeds on the Family A v2 banks) recounted from its committed per-family verdicts
(evidence/raw/STAT-P3-R6-20261209/records_p6.json): a family counts when any of its three contrasts is FASTER, SLOWER
or either within the margin.

usage: python r6_counts.py <evidence dir>"""
import json
import sys
from pathlib import Path

r = json.loads((Path(sys.argv[1]) / "records_p6.json").read_text())
codes, cols = r["verdict_codes"], r["columns"]
DIR = {"FASTER", "SLOWER", "FASTER_WITHIN", "SLOWER_WITHIN"}
iv = [cols.index(c) for c in ("v_ppo", "v_wm_dreamer", "v_ppo_icm")]
for name, rows in r["cells"].items():
    if isinstance(rows, dict):
        rows = list(zip(*[rows[c] for c in cols]))
    k = sum(any(codes[row[i]] in DIR for i in iv) for row in rows)
    print(f"{name:28s} families {len(rows):5d}  directional {k:5d}  {100 * k / len(rows):.2f}%")
