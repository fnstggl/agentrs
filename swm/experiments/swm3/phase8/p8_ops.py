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
from collections import defaultdict

import numpy as np

import p8common as C
from p8common import P8, RES, Stream
from swm2.sl.ops import OpsLearner, make_case
from swm2.ws.data import TaskStore

ORD, OUT = ("L1_main", "L1_shuf"), P8 / "ops"
ARMS = {"no memory": dict(count_a=None), "counts": {}, "counts + stored": dict(store=True), "counts + built": dict(build=True),
        "own operations": dict(store=True, build=True), "own operations, random labels": dict(store=True, build=True, permute=1)}
EXTRA = {"own operations + retry": dict(store=True, build=True, retry=6)}                       # cycle 11b, exploration on tasks already seen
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


def explore(a):
    """Cycle 11b on the benchmark: old failures are tried again."""
    setup(a)
    J = [{"id": f"test_{o}_{n}_B5000", "name": n, "kw": kw, "tids": Stream(o).tids, "B": 5000} for n, kw in EXTRA.items() for o in ORD]
    N = stream({"id": f"test_{ORD[0]}_no memory_B100000"} | {"kw": {}, "tids": [], "B": 0})                      # read from disk
    deep = {x["tid"] for x in N["rows"] + N["target"] if x["solved"]}
    with mp.get_context("fork").Pool(2) as p:
        for r in p.map(stream, J):
            q = [x for x in r["rows"] if x["pos"] > 512]
            print(r["id"], show(r, 513), "built rules", sum(o["how"] == "built" for o in r["ops"].values()), "tasks using one", sum(bool(x["own built"]) for x in q),
                  "beyond untrained 100k with a built rule", sum(x["solved"] and bool(x["own built"]) and x["tid"] not in deep for x in q), "right", sum(x["right"] for x in q))


def test(a):
    setup(a)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers, maxtasksperchild=4) as p:
        for r in p.imap_unordered(stream, test_jobs()):
            print(round(time.time() - t0), r["id"], sum(x["solved"] for x in r["rows"]), "of", len(r["rows"]), flush=True)


def report(a):
    setup(a)
    from p8_frozen import cboot
    meta, R = _G["meta"], {}
    for f in OUT.glob("test_*.pkl"):
        with f.open("rb") as h:
            R[f.stem[5:]] = pickle.load(h)
    main = Stream("L1_main").tids
    design_set, fam = set(main[:512]), lambda t: C.family(meta[t])
    N = {B: {x["tid"]: x for x in R[f"L1_main_no memory_B{B}"]["rows"] + R[f"L1_main_no memory_B{B}"]["target"]} for B in (5000, 100000)}
    get = lambda n, o, B, w="rows": R[f"{o}_{n}_B{B}"][w]
    late = lambda n, o, B: [N[B][t] | {"pos": i} for i, t in enumerate(Stream(o).tids, 1) if i > 512] if n == "no memory" else [x for x in get(n, o, B) if x["pos"] > 512]
    tgt = lambda n, o: get(n, ORD[0] if n == "no memory" else o, 5000, "target")
    out = {"solved": {}, "B1": {}, "B2 B3": {}, "B4": {}}
    names = [n for n in ARMS]
    for B in (5000, 100000):
        for n in names:
            if f"{ORD[0]}_{n}_B{B}" not in R:
                continue
            q = {o: late(n, o, B) for o in ORD}
            out["solved"][f"{n} @{B}"] = z = {
                "later half solved": [sum(x["solved"] for x in q[o]) for o in ORD], "right": [sum(x["right"] for x in q[o]) for o in ORD],
                "within 100": [sum(x["solved"] and x["evals"] <= 100 for x in q[o]) for o in ORD], "within 1000": [sum(x["solved"] and x["evals"] <= 1000 for x in q[o]) for o in ORD]}
            if B == 5000:
                z["unseen concepts solved"] = [sum(x["solved"] for x in tgt(n, o)) for o in ORD]
                z["unseen concepts within 100"] = [sum(x["solved"] and x["evals"] <= 100 for x in tgt(n, o)) for o in ORD]
            print(n, B, z)
    # B1: new reach
    for n in names[1:]:
        S = defaultdict(list)
        for o in ORD:
            for x in late(n, o, 5000) + tgt(n, o):
                if x["solved"] and not N[100000][x["tid"]]["solved"]:
                    S["design" if x["tid"] in design_set else "new"].append((x["tid"], bool(x["own built"]), x["right"]))
        d = {k: {"distinct tasks beyond untrained 100k": len({t for t, _, _ in v}), "with a rule built from a failure": len({t for t, b, _ in v if b}),
                 "of these right on hidden outputs": len({t for t, b, r in v if b and r})} for k, v in S.items()}
        out["B1"][n] = d
        print("B1", n, d)
    out["B1"]["no memory: solved at 100k only"] = sum(N[100000][t]["solved"] and not N[5000][t]["solved"] for t in N[5000] if t not in design_set)
    out["B1"]["complete effect, unsolved at 100k"] = sum(x["any full"] and not x["solved"] for t, x in N[100000].items() if t not in design_set)
    print({k: v for k, v in out["B1"].items() if isinstance(v, int)})
    # B2, B3: paired differences
    pairs = [("own operations", m, 5000) for m in ("counts + stored", "counts", "no memory", "own operations, random labels")] + [("own operations", "counts", 100000)]
    for a1, b1, B in pairs:
        for lab, orders in (("both orders", ORD), ("main", ORD[:1])):
            for th in (100, B):
                X, Y = ({(o, x["tid"]): x["solved"] and x["evals"] <= th for o in orders for x in late(n, o, B)} for n in (a1, b1))
                d = {k: int(X[k]) - int(Y[k]) for k in X}
                out["B2 B3"][f"{a1} - {b1} | {lab} | {th} of {B}"] = z = {"pp": cboot(d, {k: fam(k[1]) for k in d}), "gained/lost": [sum(v > 0 for v in d.values()), sum(v < 0 for v in d.values())]}
                print(a1, "-", b1, lab, th, "of", B, z)
        if B == 5000:
            for th in (100, B):
                X, Y = ({(o, x["tid"]): x["solved"] and x["evals"] <= th for o in ORD for x in tgt(n, o)} for n in (a1, b1))
                d = {k: int(X[k]) - int(Y[k]) for k in X}
                out["B2 B3"][f"{a1} - {b1} | unseen concepts | {th} of {B}"] = z = {"pp": cboot(d, {k: fam(k[1]) for k in d}), "gained/lost": [sum(v > 0 for v in d.values()), sum(v < 0 for v in d.values())]}
                print(a1, "-", b1, "unseen", th, z)
    # B4: compounding contrast
    sv = lambda x: float(np.log2(5000 / max(1, x["evals"]))) if x["solved"] else 0.0
    for n in ("counts", "own operations"):
        V = {}
        for o in ORD:
            for m in ("own", "others"):
                for k, r in R.items():
                    if k.startswith(f"{o}_{n}_{m}_"):
                        c = k.rsplit("_", 1)[1]
                        V |= {(m, o, x["tid"]): x for x in r["rows"] if x["pos"] > 512 and meta[x["tid"]]["concept"] == c}
            V |= {("all", o, x["tid"]): x for x in late(n, o, 5000)} | {("none", o, x["tid"]): x for x in late("no memory", o, 5000)}
        K = [k[1:] for k in V if k[0] == "all"]
        for lab, ks in (("both orders", K), ("main", [k for k in K if k[0] == ORD[0]])):
            z = {"solved": {m: sum(V[(m, *k)]["solved"] for k in ks) for m in ("none", "own", "others", "all")}, "tasks": len(ks)}
            for what, f in (("solved, points", lambda x: int(x["solved"])), ("doublings x 100", sv)):
                d = {k: f(V[("all", *k)]) - f(V[("others", *k)]) - f(V[("own", *k)]) + f(V[("none", *k)]) for k in ks}
                z[what] = cboot(d, {k: fam(k[1]) for k in d})
            out["B4"][f"{n} | {lab}"] = z
            print("B4", n, lab, z)
    (RES / "ops_test.json").write_text(json.dumps(out, indent=1))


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
    ap.add_argument("cmd", choices=("cases", "design", "test", "report", "explore"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()
    {"cases": lambda a: cases(a.workers), "design": design, "test": test, "report": report, "explore": explore}[a.cmd](a)
