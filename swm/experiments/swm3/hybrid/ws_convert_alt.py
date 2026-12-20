"""Convert the alternative support sets (ConceptARC-100-8 versions 2..8) of EXPERIENCE and TARGET_STREAM tasks to
JSON for the ws learner (never eval tasks). Run with an interpreter that has pandas/pyarrow, e.g.
    /tmp/claude-0/s/454347990715/scratchpad/plotenv/bin/python ws_convert_alt.py
Writes /home/user/carc/ca100/ws_alt_supports.json (container only; task content is never committed)."""
import json

import pandas as pd

D = "/home/user/carc/ca100/"
d = pd.read_parquet(D + "ConceptARC-100-8.parquet")
s = json.load(open(D + "ws_split.json"))
allowed = set(s["EXPERIENCE"])
for lst in s["TARGET_STREAM"].values():
    allowed |= set(lst)
out: dict = {}


def g(a):
    return [[int(x) for x in row] for row in a]


for _, r in d.iterrows():
    if r["task_id"] not in allowed or int(r["version"]) == 1:      # version 1 == tasks.json train
        continue
    out.setdefault(r["task_id"], {})[int(r["version"])] = [[g(p["input"]), g(p["output"])] for p in r["train"]]
out = {k: [v[i] for i in sorted(v)] for k, v in out.items()}
json.dump(out, open(D + "ws_alt_supports.json", "w"))
print(len(out), "tasks,", sum(len(v) for v in out.values()), "support sets")
