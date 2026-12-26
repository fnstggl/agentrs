"""Tuned counts, richer language: retention (WS5) and what its gain owes to closely related experience.

    python p8_retain.py run --workers 2
    python p8_retain.py report

retention: every task the learner solved on its stream is solved again from the frozen later state. "within needed" uses the
evaluations it took the first time. Selected output: no alternative supports, the first fitting program is the answer.
hidden: positions 513-1,071 are solved again from the programs the learner had at that moment, minus those from the same
concept, the same family, or (control) as many random programs of other concepts. Concept and family are generator metadata:
they build this analysis and are never visible to the learner.
"""
import argparse
import json
import pickle

import numpy as np

import p8common as C
from p8common import P8, RES, Stream, fmt, paired, run_jobs
from p8_stream import ARMS, rich_base
from swm2.sl.learner import Policy, StructureLearner
from swm2.sl.solver import SolverConfig
from swm2.sl.substrate import rich_language, substrate_language
from swm2.ws.data import TaskStore

ORD, EE, B = ("L1_main", "L1_shuf"), (512, 1071), 5000
_G: dict = {}


def load():
    S = _G["S"] = TaskStore()
    for o in ORD:
        with (P8 / "stream" / f"rich_{o}_counts tuned_B5000.E1071.pkl").open("rb") as f:       # written by p8_stream.py
            d = pickle.load(f)
        rows = [json.loads(l) for l in (P8 / "stream" / f"rich_{o}_counts tuned_B5000.jsonl").open()]
        pos = [r["pos"] for r in rows if r["verified"]]
        assert len(pos) == len(d["progs"]) and all((d["F"][p - 1] == g[0]).all() for p, g in zip(pos, d["progs"]))
        tids = Stream(o, S).tids
        _G[o] = {"tids": tids, "rows": rows, "pos": np.array(pos), "progs": d["progs"], "F": d["F"],
                 "concept": [S.meta(t)["concept"] for t in tids], "family": [C.family(S.meta(t)) for t in tids]}


def learner(o, E, keep=None):
    sc, act, cnt = ARMS["counts tuned"]
    L, g = StructureLearner(SolverConfig(**sc), Policy(act, "keep"), count_read=cnt, lang=rich_language), _G[o]
    L.solver.count_a, L.solver.two_queues = 0.25, (rich_base, substrate_language)
    L.F = g["F"][:E]
    L.progs = [x for i, (p, x) in enumerate(zip(g["pos"], g["progs"])) if p <= E and (keep is None or i in keep)]
    return L


def right(A, tid):
    t = _G["S"].test_outputs(tid)
    return A.preds is not None and all(p is not None and p.shape == o.shape and bool((p == o).all()) for p, o in zip(A.preds, t))


def one(j):
    g, p = _G[j["order"]], j["pos"]
    tid = g["tids"][p - 1]
    t = _G["S"].task(tid, with_alt=True)
    if j["what"] == "retention":
        L = learner(j["order"], j["E"])
        A, Z = L.solve(t, B, verify=True), L.solve(t, B, verify=False)
        return {"verified": A.verified, "evals": A.evals, "first": g["rows"][p - 1]["evals"], "selected right": right(Z, tid), "selected evals": Z.evals}
    old = [i for i, q in enumerate(g["pos"]) if q < p]
    if j["what"] == "same":                                                                      # check: must reproduce the stream
        keep = set(old)
    else:
        key = "family" if j["what"] == "family" else "concept"
        same = {i for i in old if g[key][g["pos"][i] - 1] == g[key][p - 1]}
        if j["what"] == "random":
            rest = [i for i in old if i not in same]
            same = set(np.random.default_rng([5, p]).choice(rest, min(len(same), len(rest)), replace=False).tolist())
        keep = set(old) - same
    A = learner(j["order"], p - 1, keep).solve(t, B, verify=True)
    return {"verified": A.verified, "correct": right(A, tid), "evals": A.evals, "hidden": len(old) - len(keep), "left": len(keep)}


def jobs():
    r = [{"what": "retention", "order": o, "E": E, "pos": int(p)} for o in ORD for E in EE for p in _G[o]["pos"] if p <= E]
    return r + [{"what": "same", "order": o, "pos": p} for o in ORD for p in range(513, 1072, 40)] + \
        [{"what": w, "order": o, "pos": p} for w in ("concept", "family", "random") for o in ORD for p in range(513, 1072)]


def report(a):
    rows, out = run_jobs(P8 / "retain.jsonl", jobs(), one, a.workers, 4), {}
    for o in ORD:
        g = _G[o]
        ck = [r for r in rows if r["what"] == "same" and r["order"] == o]
        print(o, "check against the stream:", sum((bool(r["verified"]), r["evals"]) == (bool(g["rows"][r["pos"] - 1]["verified"]), g["rows"][r["pos"] - 1]["evals"]) for r in ck), "of", len(ck))
        for E in EE:
            rr = [r for r in rows if r["what"] == "retention" and r["order"] == o and r["E"] == E]
            was = [r for r in rr if g["rows"][r["pos"] - 1]["correct"]]
            s = out[f"{o}|retention|E{E}"] = {"solved on the stream": len(rr), "again within the evaluations first needed": sum(r["verified"] and r["evals"] <= r["first"] for r in rr),
                                              "again within 5k": sum(r["verified"] for r in rr), "selected output right before": len(was), "selected output right now": sum(r["selected right"] for r in was),
                                              "median evals first": float(np.median([r["first"] for r in rr])), "median evals now": float(np.median([r["evals"] for r in rr])),
                                              "from the first quarter": [sum(r["verified"] for r in rr if r["pos"] <= 268), sum(r["pos"] <= 268 for r in rr)]}
            print("  ", o, E, s)
        cl = {p: g["family"][p - 1] for p in range(513, 1072)}
        for f in ("verified", "correct"):
            D = {"all": {p: int(bool(g["rows"][p - 1][f])) for p in cl}}
            base = {r["pos"]: r for r in map(json.loads, (P8 / "stream" / f"rich_{o}_none_B5000.jsonl").open())}
            D["no memory"] = {p: int(bool(base[p][f])) for p in cl}
            for w in ("concept", "family", "random"):
                D[w] = {r["pos"]: int(bool(r[f])) for r in rows if r["what"] == w and r["order"] == o}
            print("  ", o, f, {k: sum(v.values()) for k, v in D.items()}, "of 559")
            for x, y in (("concept", "all"), ("family", "all"), ("random", "all"), ("concept", "random"), ("concept", "no memory")):
                q = out[f"{o}|{f}|hidden {x} - {y}"] = paired(D[x], D[y], cl)
                print(f"      hidden {x} - {y}: {fmt(q)}")
        print("   programs hidden / left on average:", {w: [round(float(np.mean([r[k] for r in rows if r["what"] == w and r["order"] == o])), 1) for k in ("hidden", "left")] for w in ("concept", "family", "random")})
    (RES / "retention.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--workers", type=int, default=2)
    load()
    report(ap.parse_args())
