"""My own reading of the GPU worker's crossed test (F144, F146) from its files alone: every graph on every fit; who saw which labels; the table again, by history.
crossed.py FOLDER OUT.json      FOLDER holds pd1_public.npz, pd1_private.npz, pd1_crossfit.npz (opened practice packet)"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import deployment as DE                                                                      # noqa: E402
from swm2.v3cpu import revise as RV                                                          # noqa: E402

GRAPHS, FITS = ("locked at 24", "told most", "chance", "crossed replies"), ("common 24", "told most", "chance", "crossed replies")


def facts(z):
    S, W = DE.seen(z), {q: z[f"rows:{q}"] for q in FITS[1:]}
    arms = [f"{g} | {f}" for g in GRAPHS for f in FITS]
    lone = {a: S[a]["labels, mean and most"][1] for a in arms}
    fit = all((z[f"fitted:{g} | {f}"] == z[f"fitted:{GRAPHS[0]} | {f}"]).all() for g in GRAPHS for f in FITS)
    out = {"arms refused": [a for a in arms if not S[a]["allowed"]], "labels seen, most": lone, "every graph met the same rows in a fit": bool(fit), "first sixteen bought alike": bool(all((v[..., :16] == W["chance"][..., :16]).all() for v in W.values())),
           "informative and chance lots share no row": all(not set(a[16:]) & set(b[16:]) for a, b in zip(W["told most"].reshape(-1, 24), W["chance"].reshape(-1, 24))), "their halves of the pool share no row": not bool((z["sale:told most"] & z["sale:chance"]).any()),
           "graph is one array for all its fits": len({q for q in z if q.startswith("graph:")}) == 4}
    y = dict(z) | {"released:chance | chance": z["released:chance | chance"].copy()}
    y["released:chance | chance"][0, 0, np.flatnonzero(~y["used:chance | chance"][0, 0])[0]] = True
    G = dict(z) | {"graph:chance": z["graph:chance"].copy()}
    G["graph:chance"][3, 1, 4321] += 1
    same = lambda g: bool((g["graph:chance"] == z["graph:chance"]).all())
    out["planted hidden row refused"], out["planted change of one of 8,454 numbers seen"] = not DE.seen(y)["chance | chance"]["allowed"], same(z) and not same(G)
    return out


def table(z, pub, prv):
    P, h = z["pairs"], pub["history"][z["pairs"]]
    y, away = prv["yq"][P], prv["away"][P].astype(float)[:, None]
    hit = {(g, f): -np.log(np.maximum(np.take_along_axis(z[f"arm:{g} | {f}"].astype(float), y[..., None], -1)[..., 0], 1e-12)) for g in GRAPHS for f in FITS}
    say = lambda d: [round(float(v), 3) for v in RV.interval(np.array([d[h == u].mean() for u in dict.fromkeys(h.tolist())]))]
    out = {}
    for name, w in (("beyond the border", away), ("inside", 1 - away)):
        L = {q: (v * w).sum(-1) / w.sum(-1) for q, v in hit.items()}
        over = lambda a, b: say((L[a] - L[b]).mean(1))
        out[name] = {"loss": {g: {f: round(float(L[g, f].mean()), 3) for f in FITS} for g in GRAPHS}, "graph of the informative lot over that of chance, on informative rows": over(("chance", "told most"), ("told most", "told most")), "the same on chance rows": over(("chance", "chance"), ("told most", "chance")),
                     "whole path": over(("chance", "chance"), ("told most", "told most")), "graph found again at 32 over the one locked at 24, same chance rows": over(("locked at 24", "chance"), ("chance", "chance"))}
    return out | {"histories": len(set(h.tolist())), "pairs": len(P)}


if __name__ == "__main__":
    z, pub, prv = (dict(np.load(os.path.join(sys.argv[1], f"pd1_{q}.npz"), allow_pickle=False)) for q in ("crossfit", "public", "private"))
    R = {"facts": facts(z), "table": table(z, pub, prv)}
    json.dump(R, open(sys.argv[2], "w"), indent=1)
    print(json.dumps(R, indent=1))
