"""New reach or cheaper search? Solved source tasks of the best learner (5k evaluations) against everything searched without
learning at larger budgets, and against L1 at 20k. Finished rows only.

    python p8_reach.py              # counts from finished runs
    python p8_reach.py deep         # untrained search, same language and queues, 100k evaluations, on tasks only the learner solved
"""
import json
import sys

import p8common as C
from p8common import P8, RES, WS, Stream, run_jobs
from swm2.ws.data import TaskStore

S = TaskStore()
tids = {o: Stream(o, S).tids for o in ("L1_main", "L1_shuf")}


def stream(o, arm, B):
    return {tids[o][r["pos"] - 1] for r in map(json.loads, (P8 / "stream" / f"rich_{o}_{arm}_B{B}.jsonl").open()) if r["verified"]}


def deep_one(j):
    from p8_stream import ARMS, rich_base
    from swm2.sl.learner import Policy, StructureLearner
    from swm2.sl.solver import SolverConfig
    from swm2.sl.substrate import rich_language, substrate_language
    sc, act, _ = ARMS["none"]
    L = StructureLearner(SolverConfig(**sc), Policy(act, "keep"), lang=rich_language)
    L.solver.two_queues = (rich_base, substrate_language)
    A = L.solve(S.task(j["tid"], with_alt=True), 100000, verify=True)
    return {"verified": A.verified, "evals": A.evals}


def cached(name):
    out = {}
    for r in map(json.loads, (P8 / name).open()):
        out[r["tid"]] = any(g for _, _, g in r["found"])
    return {t for t, v in out.items() if v}, len(out)


A = {o: stream(o, "counts tuned", 5000) for o in tids}
both, union = A["L1_main"] & A["L1_shuf"], A["L1_main"] | A["L1_shuf"]
b20, n20 = cached("base_EXPERIENCE_base_B20000.jsonl")
s10, n10 = cached("base_EXPERIENCE_sub_B10000.jsonl")
u10 = stream("L1_main", "none", 10000) | stream("L1_shuf", "none", 10000)
l1 = set()
for o in tids:
    l1 |= {tids[o][r["pos"] - 1] for r in map(json.loads, (WS / o / "stream.jsonl").open()) if r.get("pos") and r["in_corpus"]}
unl = b20 | s10 | u10
print("coverage of the untrained searches (tasks):", n20, n10)
out = {"untrained: base 20k": len(b20), "untrained: added operations 10k": len(s10), "untrained: either or both queues 10k": len(unl), "L1 at 20k, either order": len(l1)}
for o in tids:
    out[o] = {"solved": len(A[o]), "never by any untrained search": len(A[o] - unl), "never by untrained search nor L1 at 20k": len(A[o] - unl - l1), "untrained solves, learner does not": len(unl - A[o])}
out["either order"], out["both orders"] = {"solved": len(union), "never by any untrained search": len(union - unl), "never by untrained nor L1": len(union - unl - l1)}, {"solved": len(both), "never by any untrained search": len(both - unl), "never by untrained nor L1": len(both - unl - l1)}
fam = {}
for t in union - unl - l1:
    fam[S.meta(t)["concept"]] = fam.get(S.meta(t)["concept"], 0) + 1
out["by concept, never by untrained nor L1 (either order)"] = dict(sorted(fam.items(), key=lambda x: -x[1]))
if len(sys.argv) > 1:
    todo = sorted(union - unl)
    rows = {r["tid"]: r for r in run_jobs(P8 / "reach_deep.jsonl", [{"tid": t} for t in todo], deep_one, 2)}
    out["untrained at up to 100k, on tasks the learner solved at 5k and untrained search at 10k did not"] = {
        "tasks": len(todo), "solved within": {b: sum(r["verified"] and r["evals"] <= b for r in rows.values()) for b in (20000, 50000, 100000)},
        "still unsolved, solved by the learner in": {o: sum(not rows[t]["verified"] for t in A[o] if t in rows) for o in tids}}
print(json.dumps(out, indent=1))
(RES / "reach.json").write_text(json.dumps(out, indent=1))
