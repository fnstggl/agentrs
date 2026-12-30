"""An operation on two inner parts that is on no list (results/swm3/v3cpu/DESIGN_PLANES.md), practice on the 41 asked problems and the languages of growth.py
  plane_life.py ask SALT GROWTH_DIR DIR PART PARTS     act one: corrected theories (sums), free functions on two inner parts (planes), both by their evidence
  plane_life.py read DIR"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import growth as GR                                                                          # noqa: E402
from swm2.v3cpu import book as BK, chains as CH, correction as CO, formulas as FM, pins, planes as PL, revise as RV      # noqa: E402

AT, SEEN = (16, 32, 64, 128), ("I.44.4", "I.13.12", "I.18.12", "I.6.2b")


def answer(G, U, y, k, A, free, seed):
    """U labelled rows, y their labels, A asked rows, ``free`` rows without labels -> forecasts and evidence of both groups, the best planes"""
    M = CH.Chains(G, U, y, k, seed=seed)
    a = CO.Corrected(*CO.theories(M, M.search(), U, A), U, A, y, k, "sum", seed=seed, resample=True)
    P = {"sums": a.forecasts()[0]}
    T = M.terms(torch.cat([torch.as_tensor(U), torch.as_tensor(free)]))
    L = PL.Planes(T, y, k)
    H = L.search()
    b = CO.Corrected(*PL.places(L, H, T, M.terms(torch.as_tensor(A))), U, A, y, k, "sum", seed=seed, resample=True)
    P["planes"], share, _ = b.forecasts()
    w = 1 / (1 + np.exp(np.clip(a.evidence - b.evidence, -50, 50)))
    P["both"] = (1 - w) * P["sums"] + w * P["planes"]
    return P, w, H[:3], (M.tried, L.tried)


def ask(salt, held, d, part, parts):
    os.makedirs(d, exist_ok=True)
    for i, n in [(i, n) for i, (a, _) in enumerate(GR.lives(salt)) for n in a][int(part)::int(parts)]:
        def make():
            X, y, k, _, at = FM.problem(n, (salt, "asked"), cuts="varied")
            U, out = BK.unit(X), {"at": at}
            A, yq = U[512:1536], y[512:1536]
            G = torch.load(GR.file(held, "language", "own", max(GR.SIZES), i), weights_only=False)[0]
            for m in AT:
                P, w, H, work = answer(G, U[:m], y[:m], k, A, U[256:512], m)
                for q, p in P.items():
                    out[f"{q}|{m}"] = float(-np.log(np.maximum(p[np.arange(1024), yq], 1e-4)).mean())
                out[f"weight|{m}"], out[f"best|{m}"], out[f"work|{m}"] = w, H, work
            return out
        GR.kept(GR.file(d, "ask", n), make)
        print(i, n, flush=True)


def read(d):
    fam, have = FM.families(), [n for n in GR.ONE if os.path.exists(GR.file(d, "ask", n))]
    R = {n: torch.load(GR.file(d, "ask", n), weights_only=False) for n in have}

    def table(names):
        F = list(dict.fromkeys(fam[n] for n in names))
        g = {q: np.array([np.mean([[R[n][f"{q}|{m}"] for m in AT] for n in names if fam[n] == f], 0) for f in F]) for q in ("sums", "planes", "both", "weight")}
        say = lambda v: {str(m): [round(float(x), 4) for x in RV.interval(v[:, j])] for j, m in enumerate(AT)}
        return {"formulas": len(names), "families": len(F), "loss": {q: np.round(g[q].mean(0), 4).tolist() for q in ("sums", "planes", "both")}, "weight of the planes": np.round(g["weight"].mean(0), 3).tolist(),
                "both over sums": say(g["sums"] - g["both"]), "planes over sums": say(g["sums"] - g["planes"]), "both over sums, growth 16 to 128": [round(float(x), 4) for x in RV.interval((g["sums"] - g["both"])[:, 3] - (g["sums"] - g["both"])[:, 0])]}
    return {"labels": AT, "all": table(have), "without the four laws seen before": table([n for n in have if n not in SEEN])}


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    if sys.argv[1] == "ask":
        ask(*sys.argv[2:])
    else:
        print(json.dumps(read(sys.argv[2]) | {"receipt": receipt}, indent=1))
