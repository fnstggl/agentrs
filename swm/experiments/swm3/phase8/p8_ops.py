"""Cycle 11: a learner that builds its own operations (swm2.sl.ops).

    python p8_ops.py cases --workers 4                       # what each task says about its objects (shared by all arms)
    python p8_ops.py design                                  # positions 1-512 of the main order only
    python p8_ops.py report | stress | combine | trace | explore     # criteria; stronger baselines; with the earlier learner; examples; 11b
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


def _load(k):
    with (OUT / f"test_{k}.pkl").open("rb") as h:
        return pickle.load(h)


def _stress(j):
    """One task beyond 100,000 untrained evaluations, attacked without memory: a ten times longer search, or a rule built from its three demonstrations."""
    from swm2.sl import rules as R
    from swm2.sl.ops import fits, grow
    c = _G["cases"][j["tid"]]
    if j["what"] == "search":
        z = OpsLearner(count_a=None).solve(c, j["B"])
        return {"ok": z.solved, "evals": z.evals}
    W, seen, fit = {n: v for n, v in R.costs(R.INNATE, {}).items() if n not in ("and", "or", "not")}, set(), 0
    for g, l in zip(c.goals, c.alt):
        k = (g.seg, str(g.pos), str(g.neg))
        if g.kind == "tally" or l is None or k in seen:
            continue
        seen.add(k)
        if len(seen) > 8:
            break
        pool = []
        R.search([R.View(x, g.seg) for x in c.demo_in], W, {}, j["B"], lambda e, v, ev: pool.append((e, v, len(R.symbols(e)))))
        e = grow(g.pos, g.neg, pool)
        fit += e is not None
        if e is not None and all(fits(g, R.value(e, R.View(x, g.seg), {}), q) for (x, _), q in zip(c.pairs, l)):
            return {"ok": True, "fits demos": fit}
    return {"ok": False, "fits demos": fit}


def stress(a):
    """After the fact: do the tasks counted for B1 survive stronger baselines?"""
    setup(a)
    N, T, main = _load(f"{ORD[0]}_no memory_B100000"), {}, set(Stream("L1_main").tids[:512])
    deep = {x["tid"] for x in N["rows"] + N["target"] if x["solved"]}
    for o in ORD:
        for x in _load(f"{o}_own operations_B5000")["rows"]:
            if x["pos"] > 512 and x["solved"] and x["own built"] and x["tid"] not in deep | main:
                T.setdefault(x["tid"], []).append((x["evals"], x["right"]))
    rows = C.run_jobs(P8 / "own_stress.jsonl", [{"tid": t, "what": "search", "B": 1000000} for t in T] + [{"tid": t, "what": "builder", "B": b} for t in T for b in (600, 8000)], _stress, 2)
    cnt, out = [{x["tid"]: x["solved"] for x in _load(f"{o}_counts_B100000")["rows"]} for o in ORD], []
    for t, own in T.items():
        q = {(r["what"], r["B"]): r for r in rows if r["tid"] == t}
        out.append({"concept": _G["meta"][t]["concept"], "own operations, evaluations and right": own, "untrained at 1,000,000": q["search", 1000000]["ok"] and q["search", 1000000]["evals"],
                    "builder on the demonstrations, 600 / 8,000 rules": [q["builder", 600]["ok"], q["builder", 8000]["ok"]], "counts at 100,000": [c[t] for c in cnt]})
        print(out[-1])
    alive = sum(not (z["untrained at 1,000,000"] or any(z["builder on the demonstrations, 600 / 8,000 rules"]) or any(z["counts at 100,000"])) for z in out)
    print("survive all", alive, "of", len(out))
    (RES / "ops_stress.json").write_text(json.dumps({"tasks": out, "survive all": alive}, indent=1))


def combine(a):
    """After the fact: the best earlier learner (cycle 10) and rule search share one budget of 5,000, half each."""
    setup(a)
    from p8_frozen import cboot
    from p8_retain import _G as RG
    import p8_lang
    RG["S"], out = _G["S"], {}
    fam, nomem = (lambda t: C.family(_G["meta"][t])), p8_lang.none_rows()
    for o in ORD:
        T, Z = Stream(o).tids, nomem
        P = {T[r["pos"] - 1]: r for r in map(json.loads, (P8 / "stream" / f"place_{o}_counts tuned_B5000.jsonl").open())}
        D = {n: {x["tid"]: x for x in _load(f"{ORD[0] if n == 'no memory' else o}_{n}_B5000")["rows"]} for n in ("own operations", "counts", "no memory")}
        ok = lambda R, k, t, b: bool(R[t][k]) and R[t]["evals"] <= b
        for lab, ts in (("all", T), ("later half", T[512:])):
            v = {"earlier learner alone": [ok(P, "verified", t, 5000) for t in ts], "earlier search without memory": [ok(Z, "verified", t, 5000) for t in ts],
                 "both searches without memory": [ok(Z, "verified", t, 2500) or ok(D["no memory"], "solved", t, 2500) for t in ts]}
            v |= {f"earlier learner + rule search, {n}": [ok(P, "verified", t, 2500) or ok(D[n], "solved", t, 2500) for t in ts] for n in D}
            pp = lambda x, y: cboot({t: int(p) - int(q) for t, p, q in zip(ts, v[x], v[y])}, {t: fam(t) for t in ts})
            own = "earlier learner + rule search, own operations"
            out[f"{o} | {lab}"] = z = {"tasks": len(ts)} | {k: sum(x) for k, x in v.items()} | {"combined - earlier learner": pp(own, "earlier learner alone"), "combined - without memory": pp(own, "both searches without memory"),
                                       "own operations - counts inside the combination": pp(own, "earlier learner + rule search, counts")}
            print(o, lab, z)
    (RES / "ops_combined.json").write_text(json.dumps(out, indent=1))


def trace(a):
    """The most reused rule built from a failure, every revised rule's later use, and paired learning curves. Names are generator metadata, added here."""
    setup(a)
    M, U, out = _G["meta"], {c.uid: t for t, c in _G["cases"].items()}, {"built": {}, "revised": [], "curves": {}, "compute per task": {}}
    act = lambda t: C.family(M[t]).split("/")[-1]
    for o in ORD:
        r = _load(f"{o}_own operations_B5000")
        use = {n: [x for x in r["rows"] if n in x["own"]] for n in r["ops"]}
        n = max((n for n, q in r["ops"].items() if q["how"] == "built"), key=lambda n: len(use[n]))
        b, u = U[r["ops"][n]["born"]], use[n]
        out["built"][o] = {"rule": r["ops"][n]["rule"], "parts": {k: r["ops"][k]["rule"] for k in r["ops"] if f"'{k}'" in r["ops"][n]["rule"]}, "from a failed task about": [M[b]["concept"], act(b)],
                           "at position": next(l["at"] for l in r["log"] if l.get("new") == n), "used directly in": len(u), "right on hidden outputs": sum(x["right"] for x in u),
                           "concepts": sorted({M[x["tid"]]["concept"] for x in u}), "actions": sorted({act(x["tid"]) for x in u}), "median evaluations": float(np.median([x["evals"] for x in u]))}
        for l in r["log"]:
            if "revised" in l:
                q = [x for x in use[l["revised"]] if x["pos"] > l["at"]]
                out["revised"].append({"order": o, "at": l["at"], "from": l["from"][:160], "to": l["to"][:160], "used later in": len(q), "right": sum(x["right"] for x in q)})
        for n in ("no memory", "counts", "counts + stored", "own operations"):
            q = _load(f"{ORD[0] if n == 'no memory' else o}_{n}_B5000")["rows"]
            d = {x["tid"]: x for x in q}
            q = [d[t] for t in Stream(o).tids]
            out["curves"][f"{o} | {n}"] = {f"solved within {b}, up to task 128, 256, 512, 768, 1071": [sum(x["solved"] and x["evals"] <= b for x in q[:k]) for k in (128, 256, 512, 768, 1071)] for b in (100, 5000)}
            out["compute per task"][f"{o} | {n}"] = {"solving": round(sum(x["evals"] for x in q) / len(q)), "building": round(sum(x["build evals"] for x in q) / len(q))}
    print(json.dumps(out, indent=1))
    (RES / "ops_trace.json").write_text(json.dumps(out, indent=1))


def explore(a):
    """Cycle 11b on the benchmark, tasks already seen: old failures are tried again."""
    setup(a)
    from p8_frozen import cboot
    J = [{"id": f"test_{o}_{n}_B5000", "name": n, "kw": kw, "tids": Stream(o).tids, "B": 5000} for n, kw in EXTRA.items() for o in ORD]
    with mp.get_context("fork").Pool(2) as p:
        p.map(stream, J)
    main, N, out, S = set(Stream("L1_main").tids[:512]), _load(f"{ORD[0]}_no memory_B100000"), {}, {}
    deep = {x["tid"] for x in N["rows"] + N["target"] if x["solved"]}
    for n in ("own operations", *EXTRA):
        new, right, S[n] = set(), set(), {}
        for o in ORD:
            q = [x for x in _load(f"{o}_{n}_B5000")["rows"] if x["pos"] > 512]
            S[n] |= {(o, x["tid"]): int(x["solved"]) for x in q}
            z = [x for x in q if x["solved"] and x["own built"] and x["tid"] not in deep | main]
            new |= {x["tid"] for x in z}
            right |= {x["tid"] for x in z if x["right"]}
            out[f"{o} | {n}"] = {"later half solved": sum(x["solved"] for x in q), "right": sum(x["right"] for x in q), "building evaluations per task": round(sum(x["build evals"] for x in q) / len(q))}
        out[n] = {"new tasks beyond untrained 100k with a built rule": len(new), "right": len(right)}
    d = {k: S["own operations + retry"][k] - v for k, v in S["own operations"].items()}
    out["retry - no retry"] = {"pp": cboot(d, {k: C.family(_G["meta"][k[1]]) for k in d}), "gained/lost": [sum(v > 0 for v in d.values()), sum(v < 0 for v in d.values())]}
    print(json.dumps(out, indent=1))
    (RES / "ops_retry_benchmark.json").write_text(json.dumps(out, indent=1))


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
    ap.add_argument("cmd", choices=("cases", "design", "test", "report", "explore", "stress", "combine", "trace"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()
    {"cases": lambda a: cases(a.workers), "design": design, "test": test, "report": report, "explore": explore, "stress": stress, "combine": combine, "trace": trace}[a.cmd](a)
