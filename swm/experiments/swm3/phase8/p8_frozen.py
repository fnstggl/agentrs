"""Cycle 7b: frozen states on held-out tasks, and whether practice helps more as experience grows (see P8_LEDGER.md).

    python p8_frozen.py states --workers 3          # rebuild the learner at E = 128, 512, 1071 from its own stream
    python p8_frozen.py transfer --workers 3        # EVAL_B, EVAL_C, TARGET_STREAM; no practice
    python p8_frozen.py practice --workers 3        # E x K with practice on the same or on another concept
    python p8_frozen.py report

Queries give demonstrations only; the answer is the first program that fits them. Test outputs are read only to score.
Concept labels choose practice sets and score; the learner sees opaque tasks.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import time
from collections import defaultdict

import numpy as np

import p8common as C
from p8common import P8, RES, Stream, paired, run_jobs
from p8_stream import ARMS, EDGES, rich_base, score

from swm2.sl.learner import Policy, StructureLearner
from swm2.sl.solver import SolverConfig
from swm2.sl.substrate import rich_language, substrate_language
from swm2.ws.data import TaskStore
from swm2.ws.features import task_features

B, KS, ES = 5000, (0, 4, 8, 16), (0, 128, 512, 1071)
ROT = {"FilledNotFilled": "HorizontalVertical", "HorizontalVertical": "SameDifferent", "SameDifferent": "TopBottom3D", "TopBottom3D": "FilledNotFilled"}
_G: dict = {}


def learner(arm):
    L = StructureLearner(SolverConfig(**ARMS[arm][0]), Policy(ARMS[arm][1], "keep"), count_read=True, lang=rich_language, edge_read=EDGES.get(arm))
    L.solver.two_queues = (rich_base, substrate_language)
    return L


def spath(order, arm, E):
    return P8 / "frozen" / f"{order}_{arm.replace(' ', '_')}_E{E}.pkl"


def rebuild(j):
    """Replay the stream: tasks that taught nothing only add their features, solved ones are solved again (same evals)."""
    order, arm = j["order"], j["arm"]
    rows = {r["pos"]: r for r in map(json.loads, (P8 / "stream" / f"rich_{order}_{arm}_B{B}.jsonl").open())}
    S, st, L, n = _G["S"], Stream(order, _G["S"]), learner(arm), 0
    for pos, tid in enumerate(st.tids, 1):
        t = S.task(tid, with_alt=True)
        if rows[pos]["verified"]:
            A = L.solve(t, B, verify=True)
            assert A.verified and A.evals == rows[pos]["evals"], f"replay differs at {pos}"
            L.observe(t, A)
            n += 1
        else:
            L.F.append(task_features(t.demo_in, t.demo_out))
        if pos in ES:
            spath(order, arm, pos).parent.mkdir(exist_ok=True)
            with spath(order, arm, pos).open("wb") as g:
                pickle.dump({"F": L.F, "progs": L.progs, "edge_mem": L.edge_mem, "pool": L._pool}, g, protocol=4)
    return {"solved": n}


def state(order, arm, E):
    L = learner(arm)
    if E:
        with spath(order, arm, E).open("rb") as g:                                     # written by this script
            s = pickle.load(g)
        L.F, L.progs, L.edge_mem, L._pool = s["F"], s["progs"], s["edge_mem"], s["pool"]
    return L


def ask(L, tid, budget):
    A = L.solve(_G["S"].task(tid), budget)
    return {"tid": tid, "solved": A.expr is not None, "correct": score(A, _G["S"].test_outputs(tid)), "evals": A.evals}


def queries(kind):
    S = _G["S"]
    return {"EVAL_B": S.split["EVAL_B"], "EVAL_C": S.split["EVAL_C"], "TARGET": [t for v in S.split["TARGET_STREAM"].values() for t in v]}[kind]


def transfer(j):
    L, t0 = state(j["order"], j["arm"], j["E"]), time.process_time()
    q = queries(j["set"])[j["part"]::4]
    return {"rows": [ask(L, t, j["B"]) for t in q], "cpu": round(time.process_time() - t0, 1)}


def practice(j):
    S, L, t0 = _G["S"], state(j["order"], j["arm"], j["E"]), time.process_time()
    c = j["concept"]
    stream = S.split["TARGET_STREAM"][c if j["practice"] == "same concept" else ROT[c]]
    own = S.split["TARGET_STREAM"][c]
    seen = {C.family(S.meta(t)) for t in own[:max(KS)]}                                 # split building only: no family is in practice and test
    qs = [t for t in [x for x in S.split["EVAL_C"] if S.meta(x)["concept"] == c] + own[max(KS):] if C.family(S.meta(t)) not in seen]
    out, prev, solved, evals = [], 0, 0, 0
    for K in KS:
        for tid in stream[prev:K]:
            t = S.task(tid, with_alt=True)
            A = L.solve(t, B, verify=True)
            L.observe(t, A)
            solved += A.verified
            evals += A.evals
        prev = K
        if K or j["practice"] == "same concept":
            out.append({"K": K, "practice solved": solved, "practice evals": evals, "rows": [ask(L, t, B) for t in qs]})
    return {"curve": out, "cpu": round(time.process_time() - t0, 1)}


def cmd_states(a):
    print(run_jobs(P8 / "frozen_states.jsonl", [{"order": o, "arm": m} for m in a.arms.split(",") for o in ("L1_main", "L1_shuf")], rebuild, a.workers))


def cmd_transfer(a):
    cells = [("none", "counts", 0)] + [(o, m, E) for m in a.arms.split(",") for E in ES[1:] for o in ("L1_main", "L1_shuf")]
    jobs = [{"order": o, "arm": m, "E": E, "set": s, "B": B, "part": p} for o, m, E in cells for s in ("EVAL_B", "EVAL_C", "TARGET") for p in range(4)]
    jobs += [{"order": o, "arm": m, "E": E, "set": s, "B": 20000, "part": p} for o, m, E in cells if E in (0, 1071) for s in ("EVAL_B", "EVAL_C") for p in range(4)]
    run_jobs(P8 / "frozen_transfer.jsonl", jobs, transfer, a.workers)


def cmd_practice(a):
    cells = [("none", 0)] + [(o, E) for E in ES[1:] for o in ("L1_main", "L1_shuf")]
    jobs = [{"order": o, "arm": a.arm, "E": E, "concept": c, "practice": p} for o, E in cells for c in ROT for p in ("same concept", "another concept")]
    run_jobs(P8 / "frozen_practice.jsonl", jobs, practice, a.workers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--arms", default="counts,edges")
    ap.add_argument("--arm", default="edges")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    _G["S"] = TaskStore()
    {"states": cmd_states, "transfer": cmd_transfer, "practice": cmd_practice}[a.cmd](a)
