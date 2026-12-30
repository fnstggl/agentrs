"""The closed-form correction (mend.py) beside the sampled one (results/swm3/v3cpu/DESIGN_CORRECTION.md, "mend", practice, the 41 asked problems of correct.py)
  mended.py ask SALT GROWTH_DIR DIR PART PARTS
  mended.py read DIR CORRECT_DIR"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import correct as CR                                                                         # noqa: E402
import growth as GR                                                                          # noqa: E402
from swm2.v3cpu import book as BK, chains as CH, correction as CO, formulas as FM, mend as ME, pins, revise as RV      # noqa: E402

AT, LANGS, MOST, KINDS = CR.AT, CR.LANGS, (12, 48), ("theory", "mended", "either", "half", "free", "average", "geometric")


def ask(salt, held, d, part, parts):
    os.makedirs(d, exist_ok=True)
    for i, n in [(i, n) for i, (a, _) in enumerate(GR.lives(salt)) for n in a][int(part)::int(parts)]:
        def make():
            X, y, k, _, _ = FM.problem(n, (salt, "asked"), cuts="varied")
            U, out = BK.unit(X), {}
            A, yq = U[512:1536], y[512:1536]
            for lang in LANGS:
                G = CH.line() if lang == "line" else torch.load(GR.file(held, "language", "own", max(GR.SIZES), i), weights_only=False)[0]
                for m in AT:
                    M = CH.Speaker([G], U[:m], y[:m], k, seed=GR.ONE.index(n))
                    T = [(v, e) for v, (_, e) in M.search()]
                    for most in MOST if lang == "own" else MOST[:1]:
                        z = time.process_time()
                        P, _ = ME.forecasts(*CO.theories(M.by[0], T, U[:m], A, most), U[:m], A, y[:m], k)
                        out[f"seconds {lang} {most}|{m}"] = time.process_time() - z
                        out |= {f"{lang} {q} {most}|{m}": float(-np.log(np.maximum(p[np.arange(1024), yq], 1e-4)).mean()) for q, p in P.items()}
            return out
        GR.kept(GR.file(d, "ask", n), make)
        print(i, n, flush=True)


def read(d, sampled):
    fam = FM.families()
    R = {n: torch.load(GR.file(d, "ask", n), weights_only=False) | {f"sampled {q}": v for q, v in torch.load(GR.file(sampled, "ask", n), weights_only=False).items() if not q.startswith("share")} for n in GR.ONE}
    F = list(dict.fromkeys(fam[n] for n in GR.ONE))
    g = lambda q: np.array([np.mean([[R[n][f"{q}|{m}"] for m in AT] for n in GR.ONE if fam[n] == f], 0) for f in F])
    say = lambda v: {str(m): [round(float(x), 4) for x in RV.interval(v[:, j])] for j, m in enumerate(AT)}
    names = [f"{a} {q} {t}" for a in LANGS for t in (MOST if a == "own" else MOST[:1]) for q in KINDS] + [f"sampled {a} {q}" for a in LANGS for q in ("theory", "either", "sum")]
    pairs = [(f"own {a}", b) for a in ("mended 12", "either 12", "half 12", "either 48", "half 48") for b in ("own theory 12", "sampled own sum", "own average 12", "own geometric 12")] + [("line either 12", "sampled line sum"), ("line either 12", "line theory 12"), ("own either 12", "line either 12"), ("sampled own sum", "sampled line sum")]
    return {"formulas": len(R), "families": len(F), "labels": AT, "loss": {q: np.round(g(q).mean(0), 4).tolist() for q in names}, "over": {f"{a} over {b}": say(g(b) - g(a)) for a, b in pairs},
            "seconds": {f"{a} {t}": [round(float(np.mean([R[n][f"seconds {a} {t}|{m}"] for n in R])), 2) for m in AT] for a in LANGS for t in (MOST if a == "own" else MOST[:1])}}


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    if sys.argv[1] == "ask":
        ask(*sys.argv[2:])
    else:
        print(json.dumps(read(*sys.argv[2:]) | {"receipt": receipt}, indent=1))
