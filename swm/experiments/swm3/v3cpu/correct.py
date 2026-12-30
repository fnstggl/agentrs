"""Does a learned correction of a theory's own systematic error pay for later labels? (results/swm3/v3cpu/DESIGN_CORRECTION.md, practice, the 41 asked problems and the languages of growth.py)
  correct.py ask SALT GROWTH_DIR DIR PART PARTS     every problem, languages own (28 finds, families left out) and line (plain columns); theory alone (the exact mixture of the search), either .. or, sum
  correct.py read DIR
The theories and their chances before any label come from one and the same search for all three; what differs is only which sums are allowed"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import growth as GR                                                                          # noqa: E402
from swm2.v3cpu import book as BK, chains as CH, correction as CO, formulas as FM, pins, revise as RV      # noqa: E402

AT, KINDS, LANGS = (16, 32, 64, 128), ("either", "sum"), ("own", "line")


def ask(salt, held, d, part, parts):
    os.makedirs(d, exist_ok=True)
    for i, n in [(i, n) for i, (a, _) in enumerate(GR.lives(salt)) for n in a][int(part)::int(parts)]:
        def make():
            X, y, k, t, at = FM.problem(n, (salt, "asked"), cuts="varied")
            U, out = BK.unit(X), {}
            A, yq = U[512:1536], y[512:1536]
            lo = lambda p: float(-np.log(np.maximum(p[np.arange(1024), yq], 1e-4)).mean())
            for lang in LANGS:
                G = CH.line() if lang == "line" else torch.load(GR.file(held, "language", "own", max(GR.SIZES), i), weights_only=False)[0]
                for m in AT:
                    M = CH.Speaker([G], U[:m], y[:m], k, seed=GR.ONE.index(n))
                    H = M.search()
                    w, P = M.forecasts(H, A)
                    out[f"{lang} theory|{m}"] = lo(np.einsum("h,hrk->rk", w, P))
                    V, W, C, logp = CO.theories(M.by[0], [(v, e) for v, (_, e) in H], U[:m], A)
                    for kind in KINDS:
                        c = CO.Corrected(V, W, C, logp, U[:m], A, y[:m], k, kind, seed=m)
                        p, share, who = c.forecasts()
                        alone = sum(float(s) for s, q in zip(share, c.M) if q[1] == 0)
                        free = sum(float(s) for s, q in zip(share, c.M) if q[0] == 0)
                        out[f"{lang} {kind}|{m}"], out[f"share {lang} {kind}|{m}"] = lo(p), (alone, 1 - alone - free, free)
            return out
        GR.kept(GR.file(d, "ask", n), make)
        print(i, n, flush=True)


def read(d):
    fam, have = FM.families(), [n for n in GR.ONE if os.path.exists(GR.file(d, "ask", n))]
    R = {n: torch.load(GR.file(d, "ask", n), weights_only=False) for n in have}
    F = list(dict.fromkeys(fam[n] for n in have))
    get = lambda q: np.array([np.mean([[R[n][f"{q}|{m}"] for m in AT] for n in have if fam[n] == f], 0) for f in F])
    say = lambda v: {str(m): [round(float(x), 4) for x in RV.interval(v[:, j])] for j, m in enumerate(AT)}
    names = [f"{a} {b}" for a in LANGS for b in ("theory", *KINDS)]
    g = {q: get(q) for q in names}
    over = {f"{a} sum over {a} {b}": say(g[f"{a} {b}"] - g[f"{a} sum"]) for a in LANGS for b in ("either", "theory")}
    over |= {f"own {b} over line {b}": say(g[f"line {b}"] - g[f"own {b}"]) for b in ("theory", *KINDS)}
    lead = g["own either"] - g["own sum"]
    grow = [round(float(x), 4) for x in RV.interval(lead[:, 3] - lead[:, 0])]
    o = np.argsort(g["own theory"][:, 3])
    half = {w: say(lead[i]) for w, i in (("theory good (half)", o[:len(o) // 2]), ("theory poor (half)", o[len(o) // 2:]))}
    return {"formulas": len(have), "families": len(F), "labels": AT, "loss": {q: np.round(g[q].mean(0), 4).tolist() for q in names}, "over": over, "own sum over own either, growth 16 to 128": grow, "own sum over own either, by how good the theory is (split by a result, descriptive)": half,
            "share alone, both, function alone": {f"{a} {b}": np.round(np.mean([[R[n][f"share {a} {b}|{m}"] for m in AT] for n in have], 0), 3).tolist() for a in LANGS for b in ("either", "sum")}}


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    if sys.argv[1] == "ask":
        ask(*sys.argv[2:])
    else:
        print(json.dumps(read(sys.argv[2]) | {"receipt": receipt}, indent=1))
