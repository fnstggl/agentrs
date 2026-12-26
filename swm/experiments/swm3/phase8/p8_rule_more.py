"""Cycle 8 follow-up on finished rows: the learned rule against EVERY fixed rule, by budget, without unverifiable tasks.

    python p8_rule_more.py
"""
import json
import math

import p8common as C
from p8common import P8, RES
from p8_rule import ARMS, boot
from swm2.ws.data import TaskStore

S = TaskStore()
rows = [json.loads(l) for l in (P8 / "rule_search.jsonl").open()]
alt = {t: bool(S.task(t, with_alt=True).alt_demos) for t in {r["tid"] for r in rows}}
print("tasks with alternative supports:", {s: [sum(alt[r["tid"]] for r in rows if r["set"] == s) // 2, sum(r["set"] == s for r in rows) // 2] for s in ("TARGET", "EVAL_B", "EVAL_C")})
rows = [r for r in rows if alt[r["tid"]]]
cl = {(r["order"], r["tid"]): C.family(S.meta(r["tid"])) for r in rows}
X = {n: {(r["order"], r["tid"]): r["arms"][n] for r in rows} for n in ARMS}
out = {"runs": len(rows), "solved within": {n: {b: sum(v[0] and v[1] <= b for v in X[n].values()) for b in (50, 100, 250, 500, 1000, 2500, 5000)} for n in ARMS}}
for n in ARMS:
    print(f"  {n:34s}", out["solved within"][n])
for x in ("learned 1071", "learned 512", "learned 128"):
    for y in ("hand-set", "best counts only", "best fixed"):
        d = out[f"{x} - {y}"] = boot({k: math.log2(X[x][k][1] / X[y][k][1]) for k in cl}, cl)
        line = f"{x} - {y}: log2 evals {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] faster {d['faster']} slower {d['slower']}"
        for b in (250, 1000):
            v = out[f"{x} - {y} | {b}"] = C.paired({k: int(X[x][k][0] and X[x][k][1] <= b) for k in cl}, {k: int(X[y][k][0] and X[y][k][1] <= b) for k in cl}, cl)
            line += f" | solved within {b}: {C.fmt(v)}"
        print(line)
for b in (250, 1000):
    v = out[f"best fixed (edges) - best counts only | {b}"] = C.paired({k: int(X["best fixed"][k][0] and X["best fixed"][k][1] <= b) for k in cl}, {k: int(X["best counts only"][k][0] and X["best counts only"][k][1] <= b) for k in cl}, cl)
    print(f"best fixed (edges) - best counts only, within {b}: {C.fmt(v)}")
(RES / "rule_search_more.json").write_text(json.dumps(out, indent=1))
