"""My own reading of the GPU worker's crossed test (F144, F146) from its files alone: every graph on every fit; who saw which labels; the table again, by history.
crossed.py FOLDER OUT.json      FOLDER holds pd1_public.npz, pd1_private.npz, pd1_crossfit.npz (opened practice packet)
``refit`` takes nothing but the locked graph (8,454 numbers) and the row numbers: my own lines compute its two quantities, my own ordinary reader is fitted to the labels of those rows, my own questions of the packet judge it (R000103: a regrade of their forecasts is no refit)"""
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


def bilinear(T, a, b):
    a, b = (np.clip((np.asarray(v, float) + 4) * 8, 0, 63.99999) for v in (a, b))
    i, j = a.astype(int), b.astype(int)
    f, g = a - i, b - j
    return T[i, j] * (1 - f) * (1 - g) + T[i + 1, j] * f * (1 - g) + T[i, j + 1] * (1 - f) * g + T[i + 1, j + 1] * f * g


def refit(z, pub, prv, y_pool, only=None):
    """Loss beyond the border of every graph on every fit, all from the graph itself [graphs, fits, pairs, twins]"""
    from swm2.v3cpu import sharpen as SH
    raw = lambda n, i: pub[f"{n}_half"][i].astype(np.float32) * pub[f"{n}_scale"][i] + pub[f"{n}_zero"][i]
    out = np.full((len(GRAPHS), len(FITS), len(z["pairs"]), 2), np.nan)
    for e, i in enumerate(z["pairs"][:only]):
        k, d, h, slot = int(pub["k"][i]), int(pub["d"][i]), int(pub["history"][i]), pub["binding"][i].reshape(4)
        here, donor = raw("here", i)[:, :d], raw("donor_X", i)[:, :d]
        D, X = (donor - donor.mean(0)) / donor.std(0), (here - here[-256:].mean(0)) / here[-256:].std(0)
        bank = [T for T in pub["banks"][h, 1].astype(float) if np.abs(T).max() > 0]
        words = [(T, w) for T in bank for w in (0, 1)]
        said = lambda q, w, x: bilinear(words[w][0].T if words[w][1] else words[w][0], x[:, slot[2 * q]], x[:, slot[2 * q + 1]])
        unit = lambda v, r: (v - r.mean(0)) / r.std(0)
        dy, best = pub["donor_y"][i].astype(int), None                                       # which two words the donor used: by its own 1,024 labels
        for a in range(len(words)):
            for b in range(len(words)):
                V = np.stack([said(0, a, D), said(1, b, D)], 1)
                V = unit(V, V)
                near = ((V[768:, None] - V[None, :768]) ** 2).sum(-1).argsort(1)[:, :9]
                hit = np.mean((dy[near] == dy[768:, None]).mean(1))
                if best is None or hit > best[0]:
                    best = hit, a, b
        old = [said(0, best[1], X), said(1, best[2], X)]
        s = [c for c in range(d) if here[:8, c].max() < here[8:-256, c].min() or here[:8, c].min() > here[8:-256, c].max()]
        up = here[8:-256, s[0]].min() > here[:8, s[0]].max()
        v = here[:, s[0]] if up else -here[:, s[0]]
        out_side = v > (max(v[:8].max(), np.sort(v[-256:])[127]) + min(v[8:-256].min(), np.sort(v[-256:])[128])) / 2
        for t in (0, 1):
            y, yq, away = np.r_[pub["first_y"][i], y_pool[i, t]].astype(int), prv["yq"][i, t].astype(int), prv["away"][i].astype(bool)
            for gi, g in enumerate(GRAPHS):
                G = z[f"graph:{g}"][e, t].astype(float)
                q, a, b, c = G[:4].astype(int)
                new = np.clip(bilinear(G[4229:].reshape(65, 65), np.clip(bilinear(G[4:4229].reshape(65, 65), X[:, a], X[:, b]), -4, 4), X[:, c]), -4, 4)
                V = np.stack([np.where(out_side, new, old[j]) if j == q else old[j] for j in (0, 1)], 1)
                V = unit(V, V[-256:])
                for fi, f in enumerate(FITS):
                    r = np.r_[np.arange(8), 8 + np.flatnonzero(z[f"fitted:{g} | {f}"][e, t])]
                    P = SH.readout(V[r], y[r], k, V[-256:][away])
                    out[gi, fi, e, t] = -np.log(np.maximum(P[np.arange(away.sum()), yq[away]], 1e-4)).mean()
    return out


if __name__ == "__main__":
    z, pub, prv = (dict(np.load(os.path.join(sys.argv[1], f"pd1_{q}.npz"), allow_pickle=False)) for q in ("crossfit", "public", "private"))
    y = np.load(os.path.join(sys.argv[1], "pd1_replies.npz"))["replies"]
    L, h = refit(z, pub, prv, y), pub["history"][z["pairs"]]
    say = lambda d: [round(float(v), 3) for v in RV.interval(np.array([d[h == u].mean() for u in dict.fromkeys(h.tolist())]))]
    over = lambda a, b: say((L[GRAPHS.index(a[0]), FITS.index(a[1])] - L[GRAPHS.index(b[0]), FITS.index(b[1])]).mean(1))
    mine = {"loss": {g: {f: round(float(L[i, j].mean()), 3) for j, f in enumerate(FITS)} for i, g in enumerate(GRAPHS)}, "graph of the informative lot over that of chance, on informative rows": over(("chance", "told most"), ("told most", "told most")), "the same on chance rows": over(("chance", "chance"), ("told most", "chance")),
            "whole path": over(("chance", "chance"), ("told most", "told most")), "graph found again at 32 over the one locked at 24, same chance rows": over(("locked at 24", "chance"), ("chance", "chance")), "the same on informative rows": over(("locked at 24", "told most"), ("told most", "told most"))}
    R = {"facts": facts(z), "table from their forecasts": table(z, pub, prv), "my own refit of the locked graphs, beyond the border": mine}
    json.dump(R, open(sys.argv[2], "w"), indent=1)
    print(json.dumps(mine, indent=1))
