"""Cycle 11: a learner that builds its own operations (swm2.sl.ops).

    python p8_ops.py cases --workers 4                       # what each task says about its objects (shared by all arms)
    python p8_ops.py design                                  # positions 1-512 of the main order only
    python p8_ops.py test                                    # registered runs: both orders, unseen concepts, contrast cells

Raw cases, rules and per-task rows stay outside the repository.
"""
import argparse
import json
import multiprocessing as mp
import pickle
import time

import numpy as np

import p8common as C
from p8common import P8, RES, Stream
from swm2.sl.ops import OpsLearner, make_case
from swm2.ws.data import TaskStore

ORD, OUT = ("L1_main", "L1_shuf"), P8 / "ops"
ARMS = {"no memory": dict(count_a=None), "counts": {}, "counts + stored": dict(store=True), "counts + built": dict(build=True),
        "own operations": dict(store=True, build=True), "own operations, random labels": dict(store=True, build=True, permute=1)}
_G: dict = {}


def _case(tid):
    t = _G["S"].task(tid, with_alt=True)
    return tid, make_case(t)


def cases(workers=4) -> dict:
    """tid -> Case for the 1,071 experience tasks and the 340 tasks of the four unseen concepts."""
    f = OUT / "cases.pkl"
    if f.exists():
        with f.open("rb") as h:                                                  # written by this script
            return pickle.load(h)
    S = _G["S"] = TaskStore()
    tids = sorted(Stream("L1_main", S).tids) + target_ids()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as p:
        d = dict(p.imap_unordered(_case, tids, chunksize=8))
    with f.open("wb") as h:
        pickle.dump(d, h, protocol=4)
    print("cases", len(d), round(time.time() - t0), "s")
    return d


def target_ids() -> list:
    """The four unseen concepts, in their stored order."""
    return [t for v in _G["S"].split["TARGET_STREAM"].values() for t in v]


def stream(job) -> dict:
    """One arm over an ordered list of tasks: answer, then learn. mode: all | own (learn only from tasks of `concept`) | others (all but those).
    Tasks that are not learned from still enter the feature scaling, so compared learners start from the same scale."""
    f = OUT / (job["id"] + ".pkl") if "id" in job else None
    if f and f.exists():
        with f.open("rb") as h:
            return pickle.load(h)
    kw, tids, B, mode, con = job["kw"], job["tids"], job["B"], job.get("mode", "all"), job.get("concept")
    L, D, rows, meta = OpsLearner(**kw), _G["cases"], [], _G["meta"]
    for i, t in enumerate(tids, 1):
        c, mine = D[t], mode == "all" or (meta[t]["concept"] == con)
        learn = mode == "all" or mine == (mode == "own")
        if not learn and (not mine or i <= 512):
            L.F.append(c.feats)
            continue
        a = time.process_time()
        A = L.solve(c, B)
        b0, did = L.build_evals, {}
        if learn:
            did = L.observe(c, A)
        else:
            L.F.append(c.feats)
        rows.append(row(i, t, c, A, L) | {"build evals": L.build_evals - b0, "did": did, "cpu": round(time.process_time() - a, 3)})
    out = {"id": job.get("id"), "name": job["name"], "rows": rows, "log": L.log,
           "ops": {n: {"rule": repr(o.expr), "how": o.how, "born": o.born, "version": o.version, "uses": o.uses} for n, o in L.ops.items()}}
    if job.get("target"):
        out["target"] = [row(i, t, D[t], L.solve(D[t], B), L) for i, t in enumerate(job["target"], 1)]
    if f:
        with f.open("wb") as h:
            pickle.dump(out, h)
    return out


def row(i, t, c, A, L):
    """right: the prediction equals the hidden test outputs. Computed here, for scoring only; the learner never receives it."""
    own = [s for s in O_symbols(A.expr) if s in L.ops]
    truth = _G["truth"](t)
    return {"pos": i, "tid": t, "goals": len(c.goals), "labelled": any(l is not None and g.kind != "tally" for g, l in zip(c.goals, c.alt)),
            "any full": any(l is not None for l in c.alt), "solved": A.solved, "evals": A.evals, "checks": A.checks, "kind": A.goal.kind if A.goal else None, "own": own,
            "own built": [s for s in own if from_built(L, s)], "rule": repr(A.expr) if A.solved else None,
            "right": bool(A.solved and len(A.preds) == len(truth) and all(p is not None and p.shape == y.shape and (p == y).all() for p, y in zip(A.preds, truth)))}


def from_built(L, s) -> bool:
    """Does this rule, or one it is made of, come from a failed task?"""
    return L.ops[s].how == "built" or any(from_built(L, q) for q in O_symbols(L.ops[s].expr) if q in L.ops and q != s)


def O_symbols(e):
    from swm2.sl.rules import symbols
    return symbols(e) if e else []


def show(r, lo=1, hi=10 ** 9):
    q = [x for x in r["rows"] if lo <= x["pos"] <= hi]
    ev = [x["evals"] for x in q if x["solved"]]
    return {"tasks": len(q), "with goals": sum(x["goals"] > 0 for x in q), "solved": len(ev), **{f"<= {b}": sum(e <= b for e in ev) for b in (30, 100, 300, 1000, 5000)},
            "with own rule": sum(bool(x["own"]) for x in q), "rules": len(r["ops"]), "revised": sum("revised" in l for l in r["log"]), "build evals/task": round(sum(x["build evals"] for x in q) / max(1, len(q))),
            "checks": sum(x["checks"] for x in q), "cpu": round(sum(x["cpu"] for x in q))}


def setup(a):
    S = _G["S"] = TaskStore()
    _G["cases"] = cases(a.workers)
    _G["meta"] = {t: S.meta(t) for t in _G["cases"]}
    _G["truth"] = S.test_outputs


def test_jobs() -> list:
    """The registered runs. Contrast cells: own concept only, other concepts only (T(0) and T(all) of cycles 9 and 10)."""
    J, tg = [], target_ids()
    for o in ORD:
        tids = Stream(o).tids
        for n, kw in ARMS.items():
            if n != "no memory" or o == ORD[0]:
                J.append({"id": f"test_{o}_{n}_B5000", "name": n, "kw": kw, "tids": tids, "B": 5000, "target": tg})
            if n == "own operations" or n == "counts" or (n == "no memory" and o == ORD[0]):
                J.append({"id": f"test_{o}_{n}_B100000", "name": n, "kw": kw, "tids": tids, "B": 100000, "target": tg if n == "no memory" else None})
        cs = sorted({_G["meta"][t]["concept"] for t in tids})
        for n in ("counts", "own operations"):
            J += [{"id": f"test_{o}_{n}_{m}_{c}", "name": n, "kw": ARMS[n], "tids": tids, "B": 5000, "mode": m, "concept": c} for m in ("own", "others") for c in cs]
    return sorted(J, key=lambda j: (-j["B"], "mode" in j))


def test(a):
    setup(a)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers, maxtasksperchild=4) as p:
        for r in p.imap_unordered(stream, test_jobs()):
            print(round(time.time() - t0), r["id"], sum(x["solved"] for x in r["rows"]), "of", len(r["rows"]), flush=True)


def design(a):
    setup(a)
    tids = Stream("L1_main").tids[:512]
    jobs = [{"name": n, "kw": kw, "tids": tids, "B": a.B} for n, kw in ARMS.items()]
    with mp.get_context("fork").Pool(a.workers) as p:
        R = {r["name"]: r for r in p.imap_unordered(stream, jobs)}
    for n in ARMS:
        print(n, show(R[n]))
    with (OUT / f"design_{a.tag}.pkl").open("wb") as h:
        pickle.dump(R, h)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("cases", "design", "test"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()
    {"cases": lambda a: cases(a.workers), "design": design, "test": test}[a.cmd](a)
