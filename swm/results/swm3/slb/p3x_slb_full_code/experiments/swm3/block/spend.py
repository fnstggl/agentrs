"""experiments/swm3/block/spend.py [prefix]: DeepSeek spend per run id with the given prefix in the track ledger."""
import collections
import json
import os
import sys

prefix = sys.argv[1] if len(sys.argv) > 1 else "p3x_slb_block_"
ledger = os.environ.get("SWM_COST_LEDGER", "/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl")
by = collections.Counter()
for line in open(ledger):
    if prefix not in line:
        continue
    try:
        r = json.loads(line)
    except ValueError:
        continue
    if str(r.get("run_id", "")).startswith(prefix):
        by[r["run_id"]] += float(r.get("cost_usd", 0.0))
for k, v in sorted(by.items()):
    print(f"{k:50} {v:.4f}")
print(f"{'TOTAL':50} {sum(by.values()):.4f}")
