"""Do a learner's own theories ask better questions? (results/swm3/v3cpu/DESIGN_ASKS.md, practice, the 41 asked problems and languages of growth.py)
  asking.py ask SALT GROWTH_DIR DIR PART PARTS
  asking.py read DIR
Every way of asking starts with the same 16 rows and buys further ones from a pool of 512, 8 at a time up to 64 labels, then 16 at a time up to 128. Every reader reads the rows of every way of asking: what is a better question, and for whom?"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import growth as GR                                                                          # noqa: E402
from swm2.v3cpu import asks as AS, book as BK, chains as CH, correction as CO, formulas as FM, mend as ME, pins, revise as RV      # noqa: E402

AT, STEPS, POOL, ASKED = (16, 32, 64, 128), (16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128), 512, 512
WAYS, READERS = ("chance", "spread", "own", "line", "conventional"), ("own", "line", "conventional", "own and conventional")


def committee(who, G, U, y, k, A, seed):
    """-> weights, chances at rows A of what ``who`` holds possible after the labels y of rows U"""
    if who == "conventional":
        P = BK.ordinary(U, y, k, len(y), A)
        return np.full(len(P), 1 / len(P)), P
    M = CH.Chains(CH.line() if who == "line" else G, U, y, k, seed=seed)
    return ME.committee(*CO.theories(M, M.search(), U, A, 48), U, A, y, k)


def bought(way, G, U, y, k, seed):
    """-> rows in the order in which their labels were bought"""
    if way == "chance":
        return list(range(STEPS[-1]))
    have = list(range(STEPS[0]))
    for a, b in zip(STEPS, STEPS[1:]):
        if way == "spread":
            have += AS.spread(U, have, b - a)
            continue
        rest = np.setdiff1d(np.arange(len(U)), have)
        w, P = committee(way, G, U[have], y[have], k, U[rest], seed)
        have += rest[AS.choose(w, P, b - a, seed=seed + a)].tolist()
    return have


def ask(salt, held, d, part, parts):
    os.makedirs(d, exist_ok=True)
    for i, n in [(i, n) for i, (a, _) in enumerate(GR.lives(salt)) for n in a][int(part)::int(parts)]:
        def make():
            X, y, k, _, _ = FM.problem(n, (salt, "asked"), cuts="varied")
            U, G, s, out = BK.unit(X), torch.load(GR.file(held, "language", "own", max(GR.SIZES), i), weights_only=False)[0], GR.ONE.index(n), {}
            A, yq = U[POOL:POOL + ASKED], y[POOL:POOL + ASKED]
            lo = lambda p: float(-np.log(np.maximum(p[np.arange(ASKED), yq], 1e-4)).mean())
            for way in WAYS:
                rows = bought(way, G, U[:POOL], y[:POOL], k, s)
                out["rows", way] = rows
                for m in AT if way == "chance" else AT[1:]:
                    P = {who: np.tensordot(*committee(who, G, U[rows[:m]], y[rows[:m]], k, A, s), 1) for who in READERS[:3]}
                    P["own and conventional"] = (P["own"] + P["conventional"]) / 2
                    out |= {(way, who, m): lo(p) for who, p in P.items()}
            return out
        GR.kept(GR.file(d, "ask", n), make)
        print(i, n, flush=True)


def read(d):
    fam = FM.families()
    R = {n: torch.load(GR.file(d, "ask", n), weights_only=False) for n in GR.ONE}
    F = list(dict.fromkeys(fam[n] for n in GR.ONE))
    g = lambda way, who: np.array([np.mean([[R[n][way if m > AT[0] else "chance", who, m] for m in AT] for n in GR.ONE if fam[n] == f], 0) for f in F])
    say = lambda v: {str(m): [round(float(x), 4) for x in RV.interval(v[:, j])] for j, m in enumerate(AT) if j}
    return {"formulas": len(R), "families": len(F), "labels": AT, "loss, rows bought by .. read by ..": {f"{a} | {b}": np.round(g(a, b).mean(0), 4).tolist() for b in READERS for a in WAYS},
            "saved over rows by chance": {f"{a} | {b}": say(g("chance", b) - g(a, b)) for b in READERS for a in WAYS[1:]},
            "own questions over": {f"{a} | {b}": say(g(a, b) - g("own", b)) for b in READERS for a in WAYS[1:] if a != "own"}, "own asking and reading over conventional asking and reading": say(g("conventional", "conventional") - g("own", "own and conventional")),
            "the same, rows by chance": say(g("chance", "conventional") - g("chance", "own and conventional"))}


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    if sys.argv[1] == "ask":
        ask(*sys.argv[2:])
    else:
        print(json.dumps(read(*sys.argv[2:]) | {"receipt": receipt}, indent=1))
