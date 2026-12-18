"""$0 test of hypothesis X on every demo-verified model program in the logs (memoryless runs, all splits):
does test-time execution novelty predict that a verified program is wrong on that test input?"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer"))
import os; os.environ["CONCEPTARC_UNSEAL"] = "final-run"
import common  # noqa
import data as D
from swm2.cl.extrap import novelty

RUNS = Path("/home/user/carc/ca")
items = []
for run in ("dev_fresh_r1", "val_fresh_r0", "val_fresh_r1", "fin_fresh_r0", "fin_fresh_r1", "off_fresh", "exp_fresh_r0", "dev_fresh_low"):
    for l in (RUNS / run / "full.jsonl").read_text().splitlines():
        d = json.loads(l); r = d["rec"]
        if r.get("path") == "llm" and r.get("verified") and r.get("program"):
            items.append((run, d["tid"], r["program"], r["preds"]))
print("verified programs", len(items))

def one(it):
    run, tid, prog, preds = it
    t = D.load(tid)
    nov = novelty(prog, "", [x for x, _ in t["train"]], [x for x, _ in t["test"]])
    if nov is None:
        return None
    # correctness of THIS program's output = the top prediction (the shortest verified program is first)
    right = [bool(p) and p[0] == y for p, (_, y) in zip(preds, t["test"])]
    return [(run, tid, i, n[0], n[1], right[i]) for i, n in enumerate(nov)]

with ThreadPoolExecutor(max_workers=8) as ex:
    rows = [r for out in ex.map(one, items) if out for r in out]
import collections
def rate(sel):
    s = [r for r in rows if sel(r)]
    return len(s), round(sum(r[5] for r in s) / max(1, len(s)), 3)
print("inputs", len(rows))
print("no novel lines & arcs  :", rate(lambda r: r[3] == 0 and r[4] == 0))
print("novel arcs only        :", rate(lambda r: r[3] == 0 and r[4] > 0))
print("novel lines            :", rate(lambda r: r[3] > 0))
print("any novelty            :", rate(lambda r: r[3] > 0 or r[4] > 0))
# task level: all test inputs without novelty
bytask = collections.defaultdict(list)
for r in rows:
    bytask[(r[0], r[1])].append(r)
clean = [v for v in bytask.values() if all(x[3] == 0 and x[4] == 0 for x in v)]
dirty = [v for v in bytask.values() if not all(x[3] == 0 and x[4] == 0 for x in v)]
print("task-runs clean", len(clean), "all-right", round(sum(all(x[5] for x in v) for v in clean) / len(clean), 3),
      "| with novelty", len(dirty), "all-right", round(sum(all(x[5] for x in v) for v in dirty) / len(dirty), 3))
wrong = [r for r in rows if not r[5]]
print("share of WRONG verified inputs flagged by novelty:", round(sum(r[3] > 0 or r[4] > 0 for r in wrong) / max(1, len(wrong)), 3), "of", len(wrong))
json.dump({"rows": len(rows), "summary": {"clean": rate(lambda r: r[3] == 0 and r[4] == 0), "any_novelty": rate(lambda r: r[3] > 0 or r[4] > 0),
          "novel_lines": rate(lambda r: r[3] > 0), "wrong_flagged": [sum(r[3] > 0 or r[4] > 0 for r in wrong), len(wrong)],
          "task_clean": [len(clean), sum(all(x[5] for x in v) for v in clean)], "task_dirty": [len(dirty), sum(all(x[5] for x in v) for v in dirty)]}},
          open(Path(__file__).resolve().parents[3] / "results/swm3/conceptarc/extrapolation.json", "w"), indent=1)
