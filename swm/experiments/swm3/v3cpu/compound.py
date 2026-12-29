"""Does more experience carry a second level? (results/swm3/v3cpu/DESIGN_DEEP.md, registration)
  compound.py draw SALT NUMBER                     the outer operations, one for every operation of the histories -> POPULATION_<SALT>.json
  compound.py run SALT HISTORIES_SALT HISTORIES_DIR OUT HISTORY ...
  compound.py read OUT"""
import functools
import glob
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import founder as FO                                                                         # noqa: E402
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import deep as DE, pins, population as PO, revise as RV, sharpen as SH       # noqa: E402

N, AT, FRESH, AGAIN = SH.ROWS, (32, 128, 1024), 2, 3
OWN = {"after 4": "after 4", "after 16": "after 16", "replay": "replay"}


@functools.lru_cache(None)
def outer(salt):
    told = json.load(open(os.path.join(FO.OUT, f"POPULATION_{salt}.json")))
    F, again, _ = PO.draw(salt, len(told["operations"]))
    assert again == told["operations"]
    return list(F.values())


def cell(p, a):
    return round(float(-np.log(np.maximum(p[np.arange(len(a)), a], 1e-4)).mean()), 4)


def right(spots, places):
    """How many of the two quantities stand on the true inputs: (a, b) inside and c outside, or all three at once"""
    s = lambda v: frozenset(frozenset(q[1:]) if isinstance(q, tuple) else q for q in v)
    good = [frozenset((frozenset(p[:2]), p[2])) for p in places] + [frozenset(p) for p in places]
    return sum(s(v) in good for v in spots)


def one(salt, old, folder, h, c, library=False, five=False):
    """History ``h``, its operation number ``c`` inside a new one"""
    G, F, n = outer(salt), list(FO.operations(old, h).values()), len(json.load(open(os.path.join(FO.OUT, f"POPULATION_{old}.json")))["operations"]) // 2
    f, g, key = F[c], G[2 * h + c], ("v3 compound", salt, h, c)
    out, t0 = dict(history=h, number=c, loss={}, right={}, kept={}, seconds={}), time.process_time()
    X, y, k, P, Z, I = DE.problem((*key, "deep", 0), f, g, E.TRAIN_FAM)
    new = [DE.problem((*key, "fresh", i), f, g, E.HELD_FAM) for i in range(FRESH)]

    def tell(name, here, fresh):
        """``here``: quantities in the problem itself; ``fresh(problem, rows)``: in a fresh one"""
        L = {"here": cell(SH.readout(np.c_[here, X][:N], y[:N], k, np.c_[here, X][N:]), y[N:])}
        for m in AT:
            v = []
            for q in new:
                V = np.c_[fresh(q, m), q[0]]
                v.append(cell(SH.readout(V[:m], q[1][:m], q[2], V[N:]), q[1][N:]))
            L[str(m)] = round(float(np.mean(v)), 4)
        out["loss"][name] = L
    none = lambda q, m: np.zeros((len(q[0]), 0), np.float32)
    tell("raw", none((X,), 0), none), tell("true quantities", Z, lambda q, m: q[4]), tell("true inner ones", I, lambda q, m: q[5])
    out["loss"]["raw, strong"] = {"here": cell(FO.strong(X[:N], y[:N], k, X[N:]), y[N:]), **{str(m): round(float(np.mean([cell(FO.strong(q[0][:m], q[1][:m], q[2], q[0][N:]), q[1][N:]) for q in new])), 4) for m in AT}}

    def arm(name, known, triples=False):
        t = time.process_time()
        where, _ = DE.spots(X, y, k, known, triples)
        e, w, p = DE.born(X, y, k, where[:4], known, seed=1000 * h + c, again=AGAIN)
        told = []

        def fresh(q, m):
            V, s = DE.used(w, known, q[0], q[1], q[2], m, inputs=len(p[0]))
            told.append(right(s, q[3]))
            return V
        tell(name, np.stack([w(torch.as_tensor(DE.laid(s, known, X))).numpy() for s in p], 1), fresh)
        out["kept"][name], out["seconds"][name] = round(e, 4), round(time.process_time() - t, 1)
        out["right"][name] = dict(found=max(right(s, P) for s in where[:4]), chosen=right(p, P), fresh=[round(float(np.mean(told[FRESH * i:FRESH * (i + 1)])), 2) for i in range(len(AT))])
    arm("scratch, pairs", None), arm("scratch, triples", None, True)
    for name, state in OWN.items():
        arm(name, FO.words(folder, h, state))
    arm("foreign", FO.words(folder, (h + 1) % n, "after 16")), arm("true", {str(i): q for i, q in enumerate(F)})
    if library:
        arm("library", {**{n: FO.LI.UNKNOWN[n] for n in ("length", "angle", "wave", "nearer")}, **FO.ST.FRESH, **FO.PLAIN})
    if five:                                                                                 # as many labels as four simple problems and this one, all spent on deep ones
        t = time.process_time()
        more = [(X, y, k)] + [DE.problem((*key, "deep", i), f, g, E.TRAIN_FAM)[:3] for i in range(1, FO.FEW + 1)]
        w, log = DE.several(more, seed=1000 * h + c)
        V, s = DE.used(w, None, X[:], y, k, N, inputs=3, rows=512)
        tell("scratch, five deep problems", V, lambda q, m: DE.used(w, None, q[0], q[1], q[2], m, inputs=3)[0])
        out["right"]["scratch, five deep problems"], out["kept"]["scratch, five deep problems"], out["seconds"]["scratch, five deep problems"] = dict(chosen=right(s, P)), log, round(time.process_time() - t, 1)
    out["all seconds"] = round(time.process_time() - t0)
    return out


def read(folder):
    R = sorted((json.load(open(f)) for f in glob.glob(os.path.join(folder, "c.*.json"))), key=lambda r: (r["history"], r["number"]))
    H = sorted({r["history"] for r in R})
    for r in R:                                                                              # the whole learner: memory and a scratch word of three inputs side by side, chosen by the rows kept back (R000076/F124)
        for own in ("after 16", "foreign", "replay", "after 4"):
            q = min((own, "scratch, triples"), key=lambda v: r["kept"][v])
            r["loss"][f"{own} or scratch"], r["chose memory"] = r["loss"][q], {**r.get("chose memory", {}), own: q == own}
    mean = lambda q, m: np.array([np.mean([r["loss"][q][m] for r in R if r["history"] == h and q in r["loss"]]) for h in H])
    names, ends = [q for q in R[0]["loss"]], ("here", *map(str, AT))
    F = [r for r in R if "scratch, five deep problems" in r["loss"]]
    out = {"histories": len(H), "compositions": len(R), "loss": {q: {m: round(float(np.mean([r["loss"][q][m] for r in R if q in r["loss"]])), 4) for m in ends} for q in names},
           "right": {q: {z: np.round(np.mean([r["right"][q][z] for r in R if q in r["right"]], 0), 2).tolist() for z in R[0]["right"][q]} for q in R[0]["right"]},
           "memory chosen over scratch": {q: round(float(np.mean([r["chose memory"][q] for r in R])), 2) for q in R[0]["chose memory"]},
           "seconds": {q: round(float(np.mean([r["seconds"][q] for r in R if q in r["seconds"]]))) for q in R[0]["seconds"]}}
    over = lambda a, b: {m: RV.interval(mean(b, m) - mean(a, m)) for m in ends}
    some = lambda a, b: {m: RV.interval([r["loss"][b][m] - r["loss"][a][m] for r in R if b in r["loss"]]) for m in ends}             # rivals that ran in one composition of a history
    five = "scratch, five deep problems"
    out["contrasts"] = C = {f"{a} over {b}": over(a, b) for a, b in (("after 16", "scratch, triples"), ("after 16", "scratch, pairs"), ("after 16", "after 4"), ("after 16", "replay"), ("replay", "after 4"), ("after 16", "foreign"), ("after 4", "scratch, triples"),
                                                                    ("after 16", "raw, strong"), ("foreign", "scratch, pairs"), ("true", "after 16"), ("true", "scratch, triples"), ("scratch, triples", "raw"), ("after 16", "raw"), ("true quantities", "true"), ("after 16 or scratch", "scratch, triples"), ("after 16 or scratch", "foreign or scratch"), ("after 16 or scratch", "replay or scratch"),
                                                                    ("foreign or scratch", "scratch, triples"), ("foreign", "scratch, triples"))}
    if F:
        C["after 16 over scratch, five deep problems"], C["after 4 over scratch, five deep problems (equal labels)"], C["true over scratch, five deep problems"] = some("after 16", five), some("after 4", five), some("true", five)
    if any("library" in r["loss"] for r in R):
        C["after 16 over library"], C["library over scratch, triples"] = some("after 16", "library"), {m: [-v for v in (q[0], q[2], q[1])] for m, q in some("scratch, triples", "library").items()}
    low = lambda q, *at: all(C[q][m][1] > 0 for m in at)
    out["verdicts"] = {"1 earlier words carry a second level: after 16 over scratch, triples, over scratch, pairs and over foreign, 128 and 1024 rows, at 1024 at least .03 over triples":
                       all(low(f"after 16 over {b}", "128", "1024") for b in ("scratch, triples", "scratch, pairs", "foreign")) and C["after 16 over scratch, triples"]["1024"][0] >= .03,
                       "2 experience: after 16 over after 4 and over replay, 1024 rows": low("after 16 over after 4", "1024") and low("after 16 over replay", "1024"),
                       "3 memory beside scratch pays and a wrong memory does no harm, 1024 rows": low("after 16 or scratch over scratch, triples", "1024") and C["foreign or scratch over scratch, triples"]["1024"][1] > -.01,
                       "4 its own content: after 16 over library, 1024 rows": "after 16 over library" in C and low("after 16 over library", "1024"),
                       "5 the better curriculum: after 16 over five deep problems from scratch, 1024 rows": bool(F) and low("after 16 over scratch, five deep problems", "1024"),
                       "6 over the strongest conventional learner on raw inputs, 128 and 1024 rows": low("after 16 over raw, strong", "128", "1024")}
    return out


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    if a[0] == "draw":
        F, told, thrown = PO.draw(a[1], int(a[2]))
        json.dump(dict(salt=a[1], thrown_away=thrown, operations=told), open(os.path.join(FO.OUT, f"POPULATION_{a[1]}.json"), "w"), indent=1)
    elif a[0] in ("run", "screen"):                                                          # screen: one composition a history, without the dear rival
        os.makedirs(a[4], exist_ok=True)
        for h in map(int, a[5:]):
            for c in (0, 1) if a[0] == "run" else (h % 2,):
                f = os.path.join(a[4], f"c.{h}.{c}.json")
                if not os.path.exists(f):
                    json.dump(one(a[1], a[2], a[3], h, c, a[0] == "run" and c == h % 2, a[0] == "run" and c == h % 2 and h % 4 < 2), open(f, "w"))
                    print("finished", h, c, flush=True)
    else:
        print(json.dumps({"read_with": receipt, **read(a[1])}, indent=1))
