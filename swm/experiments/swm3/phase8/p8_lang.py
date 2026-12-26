"""Language test (cycle 10): was the compounding result a ceiling of the language?

    python p8_stream.py run --lang place --arms "counts tuned" --B 5000 --workers 2     # the learner's own stream first
    python p8_lang.py none --workers 4
    python p8_lang.py interact --workers 4
    python p8_lang.py report
    python p8_lang.py cautious --workers 4                                              # cycle 10b: prior weight 2
    python p8_lang.py dilute                                                            # other concepts without Count and Copy solutions

The best learner of phase 8 gets counting and copying operations (swm2.sl.place) and cycle 9 is repeated: the same solved
programs of the task's own concept are given to learners with 0, 32 or all solved programs of other concepts. Concept and
family are generator metadata: they choose the cells and the clusters and are never visible to the learner.
"""
import argparse
import json

import numpy as np

import p8common as C
import p8_retain as R
from p8common import P8, RES, Stream, run_jobs
from p8_frozen import cboot
from p8_stream import ARMS, rich_base
from swm2.sl.learner import Policy, StructureLearner
from swm2.sl.place import place_language
from swm2.sl.solver import SolverConfig
from swm2.sl.substrate import rich_language, substrate_language
from swm2.ws.data import TaskStore

B, P, NEW = 5000, range(513, 1072), ("Count", "Copy")
CELLS = [(n, w) for n in (0, 32, "all") for w in (True, False)]


def learner(F, progs, a=0.25):
    sc, act, cnt = ARMS["counts tuned"]
    L = StructureLearner(SolverConfig(**sc), Policy(act, "keep"), count_read=cnt, lang=rich_language)
    L.solver.count_a, L.solver.two_queues, L.solver.task_queue = a, (rich_base, substrate_language), place_language
    L.F, L.progs = F, progs
    return L


def one_none(j):
    t = R._G["S"].task(j["tid"], with_alt=True)
    if place_language(t) is None and not j["check"]:
        return {"same": True}                                       # no new queue: the earlier untrained run applies unchanged
    A = learner([], []).solve(t, B, verify=True)
    return {"same": False, "verified": A.verified, "correct": R.right(A, j["tid"]), "evals": A.evals, "cpu": round(A.cpu, 3)}


def none_rows(workers=4):
    tids = R._G["L1_main"]["tids"] if "L1_main" in R._G else Stream("L1_main", R._G["S"]).tids
    rows = run_jobs(P8 / "place_none.jsonl", [{"tid": t, "check": c} for c in (False, True) for t in (tids if not c else tids[::60])], one_none, workers, 4)
    old = {tids[r["pos"] - 1]: r for r in map(json.loads, (P8 / "stream" / "rich_L1_main_none_B5000.jsonl").open())}
    chk = [r for r in rows if r["check"] and place_language(R._G["S"].task(r["tid"])) is None]
    same = sum((bool(r["verified"]), r["evals"]) == (bool(old[r["tid"]]["verified"]), old[r["tid"]]["evals"]) for r in chk)
    print("untrained check, tasks without a new queue identical to the earlier run:", same, "of", len(chk))
    assert same == len(chk)
    return {r["tid"]: {k: (old[r["tid"]] if r["same"] else r)[k] for k in ("verified", "correct", "evals")} | {"queue": not r["same"]}
            for r in rows if not r["check"]}


def one(j):
    g, p = R._G[j["order"]], j["pos"]
    old = [i for i, q in enumerate(g["pos"]) if q < p]
    same = [i for i in old if g["concept"][g["pos"][i] - 1] == g["concept"][p - 1]]
    rest = [i for i in old if i not in set(same)]
    if j["n"] != "all":
        rest = np.random.default_rng([9, p]).choice(rest, min(j["n"], len(rest)), replace=False).tolist()
    keep = set(rest) | (set(same) if j["with"] else set())
    tid = g["tids"][p - 1]
    A = learner(g["F"][:p - 1], [x for i, x in enumerate(g["progs"]) if i in keep], j.get("a", 0.25)).solve(R._G["S"].task(tid, with_alt=True), B, verify=True)
    return {"verified": A.verified, "correct": R.right(A, tid), "evals": A.evals, "same": len(same), "other": len(rest)}


def interact_rows(workers=4):
    jobs = [{"order": o, "pos": p, "n": n, "with": w} for n, w in ((0, True), (32, True), (32, False), ("all", False)) for o in R.ORD for p in P]
    jobs += [{"order": o, "pos": p, "n": "all", "with": True} for o in R.ORD for p in range(513, 1072, 40)]        # must reproduce the stream
    return run_jobs(P8 / "place_interact.jsonl", jobs, one, workers, 4)


def cautious_rows(workers=4, a=2.0):
    """Cycle 10b: the same cells and stored programs, prior weight 2 (n = 0 without programs is the untrained run in both)."""
    return run_jobs(P8 / "place_interact_a2.jsonl", [{"order": o, "pos": p, "n": n, "with": w, "a": a} for n, w in CELLS if (n, w) != (0, False)
                                                     for o in R.ORD for p in P], one, workers, 4)


def one_dilute(j):
    g, p = R._G[j["order"]], j["pos"]
    keep = [x for q, x in zip(g["pos"], g["progs"]) if q < p and g["concept"][q - 1] not in NEW]
    A = learner(g["F"][:p - 1], keep).solve(R._G["S"].task(g["tids"][p - 1], with_alt=True), B, verify=True)
    return {"verified": A.verified, "evals": A.evals}


def report_dilute(a):
    """Do solutions of the new kinds make the other concepts harder? Every task of the other concepts again, those solutions hidden."""
    jobs = [{"order": o, "pos": p} for o in R.ORD for p in range(1, 1072) if R._G[o]["concept"][p - 1] not in NEW]
    rows, out = run_jobs(P8 / "place_dilute.jsonl", jobs, one_dilute, a.workers, 4), {}
    for o in R.ORD:
        g = R._G[o]
        prev = {r["pos"]: r for r in map(json.loads, (P8 / "stream" / f"rich_{o}_counts tuned_B{B}.jsonl").open())}
        h = {r["pos"]: int(bool(r["verified"])) for r in rows if r["order"] == o}
        cl = {p: g["family"][p - 1] for p in h}
        full, old = {p: int(bool(g["rows"][p - 1]["verified"])) for p in h}, {p: int(bool(prev[p]["verified"])) for p in h}
        for k, x, y in (("hidden - everything", h, full), ("hidden - earlier language", h, old)):
            q = out[f"{o}|{k}"] = C.paired(x, y, cl)
            print(o, k, C.fmt(q))
    (RES / "language_test_dilution.json").write_text(json.dumps(out, indent=1))


def load():
    import pickle
    S = R._G["S"] = TaskStore()
    for o in R.ORD:
        f = P8 / "stream" / f"place_{o}_counts tuned_B{B}.jsonl"
        rows = [json.loads(l) for l in f.open()]
        with f.with_suffix(".E1071.pkl").open("rb") as h:                                                        # written by p8_stream.py
            d = pickle.load(h)
        pos = [r["pos"] for r in rows if r["verified"]]
        assert len(rows) == 1071 and len(pos) == len(d["progs"]) and all((d["F"][p - 1] == g[0]).all() for p, g in zip(pos, d["progs"]))
        tids = Stream(o, S).tids
        R._G[o] = {"tids": tids, "rows": rows, "pos": np.array(pos), "progs": d["progs"], "F": d["F"],
                   "concept": [S.meta(t)["concept"] for t in tids], "family": [C.family(S.meta(t)) for t in tids]}


def old_cells():
    """The same six cells in the earlier language (cycle 9)."""
    X = {(r["n"], r["with"], r["order"], r["pos"]): r for r in map(json.loads, (P8 / "interact.jsonl").open())}
    for r in map(json.loads, (P8 / "retain.jsonl").open()):
        if r["what"] == "concept":
            X[("all", False, r["order"], r["pos"])] = r
    for o in R.ORD:
        for n, w, a in (("all", True, "counts tuned"), (0, False, "none")):
            for r in map(json.loads, (P8 / "stream" / f"rich_{o}_{a}_B{B}.jsonl").open()):
                X[(n, w, o, r["pos"])] = r
    return X


def contrasts(X, units, cl, f):
    """T(n) = value with minus value without own-concept programs; T(n) - T(0). f maps a row to a number."""
    v = {c: {k: f(X[(*c, *k)]) for k in units} for c in CELLS}
    T = {n: {k: v[(n, True)][k] - v[(n, False)][k] for k in units} for n in (0, 32, "all")}
    c = {k: cl[k] for k in units}
    r = {"mean": {f"other={n} {'with' if w else 'without'}": round(float(np.mean(list(v[(n, w)].values()))), 4) for n, w in CELLS}}
    r |= {f"T({n})": cboot(T[n], c) for n in T} | {f"T({n}) - T(0)": cboot({k: T[n][k] - T[0][k] for k in units}, c) for n in (32, "all")}
    return r, {k: T["all"][k] - T[0][k] for k in units}


def report_cautious(a):
    none, X, Z, out = none_rows(a.workers), {}, {}, {}
    for r in cautious_rows(a.workers):
        X[(r["n"], r["with"], r["order"], r["pos"])] = r
    for r in interact_rows(a.workers):
        Z[(r["n"], r["with"], r["order"], r["pos"])] = r
    con = {(o, p): R._G[o]["concept"][p - 1] for o in R.ORD for p in P}
    cl = {(o, p): R._G[o]["family"][p - 1] for o in R.ORD for p in P}
    for o, p in cl:
        X[(0, False, o, p)] = none[R._G[o]["tids"][p - 1]]
    for grp, u in (("all tasks", list(cl)), ("Count and Copy", [k for k in cl if con[k] in NEW]), ("other concepts", [k for k in cl if con[k] not in NEW])):
        for m, f in (("solved within 5000", lambda r: 100.0 * bool(r["verified"])), ("doublings of search saved", saved)):
            r, _ = contrasts(X, u, cl, f)
            r["all, with, weight 2 - novice with own concept, weight 0.25"] = cboot({k: f(X[("all", True, *k)]) - f(Z[(0, True, *k)]) for k in u}, {k: cl[k] for k in u})
            r["all, with - untrained, weight 2"] = cboot({k: f(X[("all", True, *k)]) - f(X[(0, False, *k)]) for k in u}, {k: cl[k] for k in u})
            r = out[f"{grp}|{m}"] = {k: ([round(z / 100, 3) for z in v] if isinstance(v, list) else v) for k, v in r.items()}
            print(f"\n{grp} ({len(u)} runs), {m}, prior weight 2:", *(f"\n    {k} {v}" for k, v in r.items()))
    (RES / "language_test_cautious.json").write_text(json.dumps(out, indent=1))


def saved(r):
    return float(np.log2(B) - np.log2(max(1, min(B, r["evals"])) if r["verified"] else B))


def report(a):
    none, rows, out = none_rows(a.workers), interact_rows(a.workers), {}
    X, bad, n = {}, 0, 0
    for o in R.ORD:
        g = R._G[o]
        for p in P:
            X[("all", True, o, p)], X[(0, False, o, p)] = g["rows"][p - 1], none[g["tids"][p - 1]]
    for r in rows:
        if r["n"] == "all" and r["with"]:
            s = X[("all", True, r["order"], r["pos"])]
            n, bad = n + 1, bad + ((bool(s["verified"]), s["evals"]) != (bool(r["verified"]), r["evals"]))
        else:
            X[(r["n"], r["with"], r["order"], r["pos"])] = r
    print("rebuilt learner reproduces the stream:", n - bad, "of", n)
    assert not bad
    old, con = old_cells(), {(o, p): R._G[o]["concept"][p - 1] for o in R.ORD for p in P}
    cl = {(o, p): R._G[o]["family"][p - 1] for o in R.ORD for p in P}
    for o in R.ORD:
        g = R._G[o]
        prev = [json.loads(l) for l in (P8 / "stream" / f"rich_{o}_counts tuned_B{B}.jsonl").open()]
        for grp, sel in (("all tasks", lambda c: True), ("Count", lambda c: c == "Count"), ("Copy", lambda c: c == "Copy"), ("other concepts", lambda c: c not in NEW)):
            q = [p for p in range(1, 1072) if sel(g["concept"][p - 1])]
            s = out[f"stream|{o}|{grp}"] = {"of": len(q), "untrained": sum(bool(none[g["tids"][p - 1]]["verified"]) for p in q), "learner": sum(bool(g["rows"][p - 1]["verified"]) for p in q),
                                            "learner, right": sum(bool(g["rows"][p - 1]["correct"]) for p in q), "learner, earlier language": sum(bool(prev[p - 1]["verified"]) for p in q)}
            print(o, grp, s)
    groups = {"all tasks": list(cl), "Count and Copy": [k for k in cl if con[k] in NEW], "other concepts": [k for k in cl if con[k] not in NEW]}
    fs = {f"solved within {b}": (lambda r, b=b: 100.0 * bool(r["verified"] and r["evals"] <= b)) for b in (300, 1000, 5000)}
    fs["doublings of search saved"] = saved
    for grp, u in groups.items():
        for m, f in fs.items():
            r, d = contrasts(X, u, cl, f)
            r0, d0 = contrasts(old, u, cl, f)
            r["earlier language: T(all) - T(0)"] = r0["T(all) - T(0)"]
            r["new - earlier language"] = cboot({k: d[k] - d0[k] for k in u}, {k: cl[k] for k in u})
            r = out[f"{grp}|{m}"] = {k: ([round(z / 100, 3) for z in v] if isinstance(v, list) else v) for k, v in r.items()}        # cboot multiplies by 100
            print(f"\n{grp} ({len(u)} runs), {m}:")
            for k, v in r.items():
                print("   ", k, v)
    by = {}
    for c in sorted(set(con.values())):
        u = [k for k in cl if con[k] == c]
        by[c] = {"runs": len(u)} | {f"other={n} {'with' if w else 'without'}": sum(bool(X[(n, w, *k)]["verified"]) for k in u) for n, w in CELLS}
        print(c, by[c])
    out["solved by concept"] = by
    (RES / "language_test.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("none", "interact", "report", "cautious", "dilute"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "none":
        R._G["S"] = TaskStore()
        r = none_rows(a.workers)
        print("untrained:", sum(bool(x["verified"]) for x in r.values()), "of", len(r), "| tasks with the new queue", sum(x["queue"] for x in r.values()))
    else:
        load()
        {"interact": lambda: interact_rows(a.workers), "report": lambda: report(a), "cautious": lambda: report_cautious(a), "dilute": lambda: report_dilute(a)}[a.cmd]()
