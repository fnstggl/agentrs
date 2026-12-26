"""Independent recount of the best source-stream learner (tuned counts, richer language, 5k evaluations per task).

    python p8_recount.py replay     # runs the learner again from an empty start and keeps every selected program (container only)
    python p8_recount.py replay --lang place                                         # the same with counting and copying (cycle 10)
    python p8_recount.py check      # rescores those programs from the raw task files, without the learner's own scoring code

`check` reads the raw json itself, runs each program on demonstrations, alternative supports and test inputs, and compares
the grids as nested lists. It shares only the program interpreter with the learner.
"""
import argparse
import json
import multiprocessing as mp

import p8common  # noqa: F401  (sets the import path)
from p8common import P8, RES, Stream
from swm2.ws.data import CA100

ORD, PRE = ("L1_main", "L1_shuf"), {"rich": "", "place": "place_"}


def replay(job):
    order, which = job
    from p8_stream import ARMS, rich_base
    from swm2.sl.learner import Policy, StructureLearner
    from swm2.sl.place import place_language
    from swm2.sl.solver import SolverConfig
    from swm2.sl.substrate import rich_language, substrate_language
    from swm2.ws.data import TaskStore
    from swm2.ws.program import to_str
    S, out = TaskStore(), P8 / "recount" / f"{PRE[which]}{order}.jsonl"
    sc, act, cnt = ARMS["counts tuned"]
    L = StructureLearner(SolverConfig(**sc), Policy(act, "keep"), count_read=cnt, lang=rich_language)
    L.solver.count_a, L.solver.two_queues = 0.25, (rich_base, substrate_language)
    L.solver.task_queue = place_language if which == "place" else None
    out.parent.mkdir(exist_ok=True)
    with out.open("w") as f:
        for i, tid in enumerate(Stream(order, S).tids, 1):
            t = S.task(tid, with_alt=True)
            A = L.solve(t, 5000, verify=True)
            L.observe(t, A)
            f.write(json.dumps({"pos": i, "tid": tid, "claimed": A.verified, "evals": A.evals, "program": repr(A.expr) if A.verified else None, "text": to_str(A.expr) if A.verified else None}) + "\n")
            f.flush()
    return order


def check(which):
    import ast

    import numpy as np
    from swm2.sl.place import PLACE, add_layouts
    from swm2.sl.substrate import rich_language
    from swm2.ws.program import names
    raw = json.loads((CA100 / "tasks.json").read_text())
    alt = json.loads((CA100 / "ws_alt_supports.json").read_text())
    lang, out = rich_language(), {}
    if which == "place":
        lang.prims.update(PLACE)

    def runs(e, pairs):
        for i, o in pairs:
            g = lang.run(e, np.asarray(i, dtype=np.int8))
            if g is None or np.asarray(g).tolist() != [list(map(int, r)) for r in o]:
                return False
        return True
    for o in ORD:
        rows = [json.loads(l) for l in (P8 / "recount" / f"{PRE[which]}{o}.jsonl").open()]
        old = {x["pos"]: x for x in map(json.loads, (P8 / "stream" / f"{which}_{o}_counts tuned_B5000.jsonl").open())}
        n = {"tasks": len(rows), "claimed": 0, "fits demonstrations": 0, "fits alternative supports": 0, "right on hidden outputs": 0,
             "over budget": sum(r["evals"] > 5000 for r in rows), "same outcome and cost as the original run": sum(bool(old[r["pos"]]["verified"]) == bool(r["claimed"]) and old[r["pos"]]["evals"] == r["evals"] for r in rows)}
        for r in rows:
            if r["claimed"]:
                e, t = ast.literal_eval(r["program"]), raw[r["tid"]]
                add_layouts(lang, names(e))
                n["claimed"] += 1
                n["fits demonstrations"] += runs(e, t["train"])
                n["fits alternative supports"] += bool(alt.get(r["tid"])) and all(runs(e, s) for s in alt[r["tid"]])
                n["right on hidden outputs"] += runs(e, t["test"])
        out[o] = n
        print(o, n)
    (RES / ("recount.json" if which == "rich" else "recount_place.json")).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["replay", "check"])
    ap.add_argument("--lang", default="rich", choices=list(PRE))
    a = ap.parse_args()
    if a.cmd == "replay":
        with mp.get_context("fork").Pool(2) as p:
            print(p.map(replay, [(o, a.lang) for o in ORD]))
    else:
        check(a.lang)
