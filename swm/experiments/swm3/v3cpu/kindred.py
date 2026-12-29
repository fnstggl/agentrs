"""Words from a kind: every problem has an operation of its own (results/swm3/v3cpu/DESIGN_KINDRED.md)
  kindred.py live SALT KINDS OUT KIND ...     lives: words after 4, 8, 16 problems -> OUT/life.<kind>.npz, .json
  kindred.py test SALT KINDS OUT KIND ...     new problems of the kind -> OUT/test.<kind>.json (needs all lives)
  kindred.py read OUT"""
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
from swm2.v3cpu import fast as FA, kindred as KN, kinds as KI, lives as LI, pins, revise as RV, roles as RO, sharpen as SH, swap, unitbelief as UB  # noqa: E402

LIFE, LOOKS, TESTS, AT, A = 16, (4, 8, 16), 4, (64, 256, 1024), np.meshgrid(RO.GRID, RO.GRID, indexing="ij")


@functools.lru_cache(None)
def drawn(salt, count):
    return [KI.either(op) for op, _ in KI.draw(salt, int(count))[0]]


def operation(op, *key):
    """One operation of a kind as a function of two arrays"""
    g, f = LI.S.rng("v3 kindred operation", *key), None
    while f is None:
        f = op(g)
    return lambda a, b: f(np.stack(np.broadcast_arrays(a, b), -1))


def problem(salt, i, op, part, j, fams):
    """-> inputs, labels, classes; the operation; its places"""
    n = f"kindred {salt} {i} {part} {j}"
    LI.UNKNOWN[n] = f = operation(op, salt, i, part, j)
    (X, y, k), made = FO.raw_problem(("v3 kindred", salt, i, part, j), n, fams)
    del LI.UNKNOWN[n]
    return X, y, k, f, made


def live(salt, count, out, i):
    L, op, t0, state, cost = KN.Kin(seed=i), drawn(salt, count)[i], time.process_time(), {}, {}
    true = []
    for j in range(LIFE):
        X, y, k, f, made = problem(salt, i, op, "live", j, E.TRAIN_FAM)
        L.live(UB.seen(X, SH.ROWS)[:SH.ROWS], y[:SH.ROWS], k)
        true.append(len({frozenset(p) for p in made} & {frozenset(map(int, p)) for p in L.where[-1]}))
        if j + 1 in LOOKS:
            state[str(j + 1)], cost[str(j + 1)] = np.stack([w(*A) for w in L.words]).astype(np.float32), round(time.process_time() - t0, 1)
    np.savez_compressed(os.path.join(out, f"life.{i}.npz"), **state)
    json.dump(dict(kind=i, seconds=cost, log=L.log, places_right=true), open(os.path.join(out, f"life.{i}.json"), "w"))


def words(out, i, n):
    return [functools.partial(swap.read, t) for t in np.load(os.path.join(out, f"life.{i}.npz"))[str(n)]]


def test(salt, count, out, i):
    n, op = int(count), drawn(salt, count)[i]
    r = LI.S.rng("v3 kindred others", salt, i)
    others = [int(j) for j in r.permutation([j for j in range(n) if j != i])]
    mixed = [words(out, others[q % len(others)], LIFE)[int(r.integers(LIFE))] for q in range(LIFE)]                                             # as many words, each from another kind's life as far as there are
    W = {"smooth": (), "own 4": words(out, i, 4), "own 16": words(out, i, 16), "foreign 16": words(out, others[0], LIFE), "mixed 16": mixed, "told 32": [operation(op, salt, i, "told", j) for j in range(32)]}
    B, R = {a: KN.Bed(w) for a, w in W.items()}, []
    for j in range(TESTS):
        X, y, k, f, made = problem(salt, i, op, "test", j, E.HELD_FAM)
        a, loss, right, sec = y[SH.ROWS:], {}, {}, {}
        cell = lambda p: round(float(-np.log(np.maximum(p[np.arange(len(a)), a], 1e-4)).mean()), 4)
        for m in AT:
            Z = UB.seen(X, m)
            put = lambda q, v: loss.setdefault(q, {}).__setitem__(str(m), v)

            def tell(name, V):
                V = np.c_[V, Z].astype(np.float32)
                put(name, cell(SH.readout(V[:m], y[:m], k, V[SH.ROWS:])))
            col = lambda w, p: np.stack([w(Z[:, q], Z[:, s]) for q, s in p], 1)
            tell("raw", np.zeros((len(Z), 0))), put("raw, strong", cell(FO.strong(Z[:m], y[:m], k, Z[SH.ROWS:])))
            tell("true", col(f, made))
            old = dict(enumerate(W["own 16"]))
            q, _ = FA.explain(old, Z, y, k, rows=min(m, 256))                                # recall: the old words as they are
            tell("recall", np.stack([old[w](Z[:, p[0]], Z[:, p[1]]) for w, p in q], 1))
            for b, bed in B.items():
                t = time.process_time()
                w, p, s, _ = KN.birth(Z[:m], y[:m], k, bed, W[b] if b != "told 32" else (), seed=1000 * i + j)
                tell(b, col(w, p))
                sec.setdefault(b, {})[str(m)] = round(time.process_time() - t, 1)
                right.setdefault(b, {})[str(m)] = len({frozenset(q) for q in made} & {frozenset(map(int, q)) for q in p})
        R.append(dict(d=int(X.shape[1]), k=k, loss=loss, right=right, seconds=sec))
    json.dump(dict(kind=i, foreign=others[0], tests=R), open(os.path.join(out, f"test.{i}.json"), "w"))


def read(out):
    T = sorted((json.load(open(f)) for f in glob.glob(os.path.join(out, "test.*.json"))), key=lambda r: r["kind"])
    H = {r["kind"]: r for r in (json.load(open(f)) for f in glob.glob(os.path.join(out, "life.*.json")))}
    names, ends = list(T[0]["tests"][0]["loss"]), list(map(str, AT))
    V = {q: np.array([[np.mean([t["loss"][q][m] for t in r["tests"]]) for m in ends] for r in T]) for q in names}
    say = lambda d: [round(float(x), 4) for x in RV.interval(d)] + [int((d > 0).sum())]
    over = lambda a, b: {m: say(V[b][:, j] - V[a][:, j]) for j, m in enumerate(ends)}
    C = {f"{a} over {b}": over(a, b) for a, b in (("own 16", "smooth"), ("own 16", "mixed 16"), ("own 16", "foreign 16"), ("own 16", "own 4"), ("own 16", "recall"), ("own 16", "raw, strong"), ("smooth", "raw, strong"), ("mixed 16", "smooth"),
                                               ("foreign 16", "smooth"), ("told 32", "own 16"), ("true", "own 16"), ("true", "raw, strong"))}
    lead = V["raw, strong"] - V["own 16"]
    low = lambda q, *at: all(C[q][str(m)][1] > 0 for m in at)
    return {"kinds": len(T), "loss": {q: dict(zip(ends, np.round(v.mean(0), 4).tolist())) for q, v in V.items()}, "contrasts": C,
            "lead of own 16 over the strongest conventional learner, change": {"64 to 256": say(lead[:, 1] - lead[:, 0]), "256 to 1024": say(lead[:, 2] - lead[:, 1])},
            "places right of 2": {b: {m: round(float(np.mean([t["right"][b][m] for r in T for t in r["tests"]])), 2) for m in ends} for b in T[0]["tests"][0]["right"]},
            "seconds of a birth": {b: {m: round(float(np.mean([t["seconds"][b][m] for r in T for t in r["tests"]]))) for m in ends} for b in T[0]["tests"][0]["seconds"]},
            "seconds of a life": {m: round(float(np.mean([r["seconds"][m] for r in H.values()]))) for m in map(str, LOOKS)}, "places right in lives": round(float(np.mean([r["places_right"] for r in H.values()])), 2),
            "verdicts": {"1 new operations are born better after experience with their kind: own 16 over smooth and over mixed 16 at 64, 256, 1024": low("own 16 over smooth", *AT) and low("own 16 over mixed 16", *AT),
                         "2 it grows: own 16 over own 4 at 256 and 1024": low("own 16 over own 4", 256, 1024),
                         "3 of this kind: own 16 over foreign 16 at 64, 256, 1024": low("own 16 over foreign 16", *AT),
                         "4 not recall: own 16 over the old words themselves at 256 and 1024": low("own 16 over recall", 256, 1024),
                         "5 over the strongest conventional learner at 64, 256, 1024": low("own 16 over raw, strong", *AT)}}


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    torch.set_num_threads(1)
    if a[0] == "read":
        print(json.dumps({"read_with": receipt, **read(a[1])}, indent=1).replace("\n    ", " "))
    else:
        os.makedirs(a[3], exist_ok=True)
        for i in map(int, a[4:]):
            f = os.path.join(a[3], f"{a[0] if a[0] == 'test' else 'life'}.{i}.json")
            if not os.path.exists(f):
                (live if a[0] == "live" else test)(a[1], int(a[2]), a[3], i)
                print("finished", a[0], i, flush=True)
