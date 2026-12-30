"""One graph instead of a mixture (review R000098, F147; practice on volume I): the hypothesis of a memory that loses least on unlabelled rows if its belief is right (``likeliest``: the one of highest evidence) is locked at 16 labels, only its reading (borders, names, blur) is renewed at 16, 32 and 64, its recalled part is cut out and put back
  one_graph.py bank SALT FILE            computations found in the 41 formulas of volume I and in 41 alien ones, 1,024 labels each
  one_graph.py run SALT BANK OUT         all formulas; the computations of every formula that orders rows like the asked one are out of memory
  one_graph.py read OUT
Arms (same search, same reader, same work): own, alien, untaught (this is the restart from nothing with equal work), person. Beside them ``fresh``: small nets with one number, fitted to the paid labels alone for as many seconds as the recall took.
Cut: the recalled computation is exchanged for the best untaught net on the same columns (any order), the rest stays; or for the best single one of its columns. Restored: put back, must be the same to the bit"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from swm2.v3cpu import book as BK, formulas as FM, pins, revise as RV, sharp as SP, single as SI      # noqa: E402

LOCK, AT = 16, (16, 32, 64)
ONE = [n for n in FM.F if n.startswith("I.")]


def bank(salt, out):
    know = {"own": {}, "alien": {}}
    for i, n in enumerate(ONE):
        X, y, k, _, _ = FM.problem(n, (salt, "bank"), cuts="varied")
        BK.store(know["own"], n, X, y, k)
        m = FM.F[n][0]
        X, y, k, _, _ = FM.problem(f"alien {i}", (salt, "bank"), law=(m, FM.alien(m, (salt, "bank", i))), cuts="varied")
        BK.store(know["alien"], f"alien {i}", X, y, k)
        print(i + 1, n, flush=True)
    torch.save(know, out)


def run(salt, file, out):
    torch.set_num_threads(1)
    know, rec = torch.load(file, weights_only=False), {}
    know |= {"untaught": {f"untaught {i}": BK.blank(know["own"][n][1], i) for i, n in enumerate(ONE)}, "person": BK.person()}
    first = {"column": (lambda Z: Z[..., 0], 1)}
    put = lambda q, v: rec.setdefault(q, []).append(v)
    for i, n in enumerate(ONE):
        X, y, k, _, _ = FM.problem(n, (salt, "asked"), cuts="varied")
        U = BK.unit(X)
        A = U[512:1536]
        lo = lambda p: [float(-np.log(np.maximum(q[np.arange(1024), y[512:1536]], 1e-4)).mean()) for q in p]
        twin = {b for b in ONE if FM.alike(n, b) > .99}
        for q, items in know.items():
            z = time.process_time()
            R, H = SI.recall({b: v for b, v in items.items() if b not in twin}, U[:LOCK], y[:LOCK], k, i)
            name, a = SI.lock(R, H, U[256:512])
            sec = time.process_time() - z
            put(f"one {q}", lo(SI.reading(R, name, a, U[:64], y, A, AT)))
            put(f"one {q}, likeliest", lo(SI.reading(R, *H[0][1:3], U[:64], y, A, AT)))
            put(f"mixture {q}", [lo([R.answer(H, A)])[0]])
            put(f"seconds {q}", [sec])
            if q != "own":
                continue
            here = SI.reading(R, name, a, U[:64], y, A, AT)
            T, u, b = SI.cut(R, name, a)
            put("one own, cut: untaught on the same columns", lo(SI.reading(T, u, b, U[:64], y, A, AT)))
            C = SP.Sharp(first, U[:LOCK], y[:LOCK], k, blur=R.blur)
            c = max(((j, U.shape[1], 0) for j in set(a[:-2]) - {U.shape[1]}), key=lambda c: float(C.heard.evidence(C.number(C.items["column"][0], [c], C.X))[0]))
            put("one own, cut: one of its columns", lo(SI.reading(C, "column", c, U[:64], y, A, AT)))
            back = SI.reading(SP.Sharp({name: items[name]}, U[:LOCK], y[:LOCK], k, seed=i), name, a, U[:64], y, A, AT)
            put("restored is the same", [float(np.array_equal(here, back))])
            z, w, members = time.process_time(), [], 8
            while not w or time.process_time() - z < sec:                                     # the restart that fits instead of searching: as many seconds
                w.append([BK.bottleneck(U[:m], y[:m], k, A, members=members, seed=len(w)) for m in AT])
            put("fresh nets with one number, as many seconds", lo(np.mean(w, 0)))
        put("conventional, five parts", lo([BK.ordinary(U, y, k, m, A).mean(0) for m in AT]))
        np.savez(out, names=ONE[:i + 1], **{q: np.array(v) for q, v in rec.items()})
        print(i + 1, n, flush=True)


def read(out):
    z = dict(np.load(out))
    say = lambda d: [round(float(v), 3) for v in RV.interval(d)]
    L = {q: v for q, v in z.items() if v.ndim == 2 and v.shape[1] == len(AT)}
    pairs = [("one own", b) for b in L if b != "one own"]
    return {"formulas": len(z["names"]), "labels": AT, "loss": {q: np.round(v.mean(0), 3).tolist() for q, v in L.items()}, "mixture at 16": {q[8:]: round(float(v.mean()), 3) for q, v in z.items() if q.startswith("mixture")},
            "restored is the same": float(z["restored is the same"].min()), "seconds": {q[8:]: round(float(v.mean()), 1) for q, v in z.items() if q.startswith("seconds")},
            "over": {f"{a} over {b}": [say(L[b][:, j] - L[a][:, j]) for j in range(len(AT))] for a, b in pairs}}


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    if a[0] == "bank":
        torch.set_num_threads(1)
        bank(a[1], a[2])
    elif a[0] == "run":
        run(*a[1:4])
    else:
        print(json.dumps({"read_with": receipt, **read(a[1])}, indent=1))
