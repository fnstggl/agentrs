"""My own reading of the GPU worker's crossed test (F144, F146) from its files alone: every graph on every fit; who saw which labels; the table again, by history.
crossed.py FOLDER OUT.json      FOLDER holds pd1_public.npz, pd1_private.npz, pd1_crossfit.npz (opened practice packet)
``refit`` takes nothing but the locked graph (8,454 numbers) and the row numbers: my own lines compute its two quantities, my own ordinary reader is fitted to the labels of those rows, my own questions of the packet judge it (R000103: a regrade of their forecasts is no refit)"""
import json
import os
import sys
from types import SimpleNamespace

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


def readout(F, y, Q, k):
    """The published readout written again from its description (float64, numpy): rows standardized by themselves, half linear and half radial likeness, ridge for three strengths and four sharpnesses, mixed by half the leave-one-out score"""
    mu, var = F.mean(0), F.var(0)
    s = np.sqrt(var + 1e-4 * mu ** 2 + 1e-6)
    size = np.sqrt(max((var / s ** 2).sum(), 1e-3))
    A, W = (np.clip((v - mu) / s, -6, 6) / size for v in (F, Q))
    like = lambda B: .5 * (B @ A.T + np.exp(-.5 * np.maximum(((B[:, None] - A[None]) ** 2).sum(-1), 0)))
    Y = np.eye(k)[y] - 1 / k

    def say(v):
        v = np.exp(v - v.max(1, keepdims=True))
        return np.log(v / v.sum(1, keepdims=True) * (1 - 1e-3) + 1e-3 / k)
    own, new = [], []
    for lam in (.03, .3, 3.):
        V = np.linalg.inv(like(A) + lam * np.eye(len(y)))
        a = V @ Y
        for tau in (1., 2., 4., 8.):
            own.append(say((Y - a / np.diag(V)[:, None]) * tau))
            new.append(say(like(W) @ a * tau))
    w = .5 * np.array([o[np.arange(len(y)), y].sum() for o in own])
    w = np.exp(w - w.max())
    return np.einsum("p,pqk->qk", w / w.sum(), np.exp(np.stack(new)))


def standard(T):
    g = np.exp(-np.linspace(-4, 4, 65) ** 2 / 2)
    w = np.outer(g, g) / g.sum() ** 2
    m = (T * w).sum()
    return (T - m) / np.sqrt(((T - m) ** 2 * w).sum())


def problem(z, pub, e):
    """One pair as numbers: standardized rows, the donor's words on them, which rows lie beyond the border"""
    i = int(z["pairs"][e])
    raw = lambda n: pub[f"{n}_half"][i].astype(np.float32) * pub[f"{n}_scale"][i] + pub[f"{n}_zero"][i]
    k, d, h, slot = int(pub["k"][i]), int(pub["d"][i]), int(pub["history"][i]), pub["binding"][i].reshape(4)
    here, donor = raw("here")[:, :d], raw("donor_X")[:, :d]
    D, X = (donor - donor.mean(0)) / donor.std(0), (here - here[-256:].mean(0)) / here[-256:].std(0)
    words = [(T.T if w else T) for T in (standard(T) for T in pub["banks"][h, 1].astype(float) if np.abs(T).max() > 0) for w in (0, 1)]
    said = lambda q, x: np.stack([np.clip(bilinear(T, x[:, slot[2 * q]], x[:, slot[2 * q + 1]]), -4, 4) for T in words])
    s = [c for c in range(d) if here[:8, c].max() < here[8:-256, c].min() or here[:8, c].min() > here[8:-256, c].max()]
    up = here[8:-256, s[0]].min() > here[:8, s[0]].max()
    v = here[:, s[0]] if up else -here[:, s[0]]
    out_side = v > (max(v[:8].max(), np.sort(v[-256:])[127]) + min(v[8:-256].min(), np.sort(v[-256:])[128])) / 2
    dy, S0, S1, best = pub["donor_y"][i].astype(int), said(0, D), said(1, D), []
    for a in range(len(words)):                                                              # which two words the donor used, by its own 1,024 labels: a list, best first
        for b in range(len(words)):
            V = np.stack([S0[a], S1[b]], 1)
            near = ((V[768:, None] - V[None, :768]) ** 2).sum(-1).argsort(1)[:, :9]
            best.append((np.mean((dy[near] == dy[768:, None]).mean(1)), a, b))
    return SimpleNamespace(i=i, k=k, X=X, here=(said(0, X), said(1, X)), out=out_side, words=[(a, b) for _, a, b in sorted(best, reverse=True)])


def quantities(P, words, G):
    """The two numbers of a locked graph on all rows: the donor's, beyond the border one of them replaced by g(f(a, b), c)"""
    q, a, b, c = np.asarray(G[:4]).astype(int)
    old = [P.here[0][words[0]], P.here[1][words[1]]]
    new = np.clip(bilinear(G[4229:].reshape(65, 65), np.clip(bilinear(G[4:4229].reshape(65, 65), P.X[:, a], P.X[:, b]), -4, 4), P.X[:, c]), -4, 4)
    return np.stack([np.where(P.out, new, old[j]) if j == q else old[j] for j in (0, 1)], 1)


def refit(z, pub, prv, y_pool, only=None):
    """-> loss beyond the border of every graph on every fit with MY reader [graphs, fits, pairs, twins]; the largest difference between the published forecasts and the published readout run by my lines [the same, 3]: on the graph as it is, with field 4,321 moved
    by one, with the inner table moved by one where most rows read it (forecasts held fixed in both plants)"""
    from swm2.v3cpu import sharpen as SH
    n = len(z["pairs"][:only])
    out, far = np.full((len(GRAPHS), len(FITS), n, 2), np.nan), np.full((len(GRAPHS), len(FITS), n, 2, 3), np.nan)
    for e in range(n):
        P = problem(z, pub, e)
        i, rows = P.i, lambda g, f, t: np.r_[np.arange(8), 8 + np.flatnonzero(z[f"fitted:{g} | {f}"][e, t])]
        y = [np.r_[pub["first_y"][i], y_pool[i, t]].astype(int) for t in (0, 1)]
        apart = lambda V, g, f, t: float(np.abs(readout(V[rows(g, f, t)], y[t][rows(g, f, t)], V[-256:], P.k) - z[f"arm:{g} | {f}"][e, t, :, :P.k]).max())
        g0, f0 = GRAPHS[0], FITS[0]                                                          # of the donor's words the pair that replays ONE fit; all others are the test
        words = min(P.words, key=lambda w: apart(quantities(P, w, z[f"graph:{g0}"][e, 0].astype(float)), g0, f0, 0))
        for t in (0, 1):
            yq, away = prv["yq"][i, t].astype(int), prv["away"][i].astype(bool)
            for gi, g in enumerate(GRAPHS):
                G = z[f"graph:{g}"][e, t].astype(float)
                H, J = G.copy(), G.copy()
                H[4321] += 1
                u, v = (np.clip((P.X[P.out][:, int(G[j])] + 4) * 8, 0, 63.99).astype(int) for j in (1, 2))
                J[4 + np.bincount(u * 65 + v).argmax()] += 1
                V = [quantities(P, words, q) for q in (G, H, J)]
                W = (V[0] - V[0][-256:].mean(0)) / V[0][-256:].std(0)
                for fi, f in enumerate(FITS):
                    r = rows(g, f, t)
                    far[gi, fi, e, t] = [apart(q, g, f, t) for q in V]
                    Q = SH.readout(W[r], y[t][r], P.k, W[-256:][away])
                    out[gi, fi, e, t] = -np.log(np.maximum(Q[np.arange(away.sum()), yq[away]], 1e-4)).mean()
    return out, far


if __name__ == "__main__":
    z, pub, prv = (dict(np.load(os.path.join(sys.argv[1], f"pd1_{q}.npz"), allow_pickle=False)) for q in ("crossfit", "public", "private"))
    y = np.load(os.path.join(sys.argv[1], "pd1_replies.npz"))["replies"]
    (L, far), h = refit(z, pub, prv, y), pub["history"][z["pairs"]]
    say = lambda d: [round(float(v), 3) for v in RV.interval(np.array([d[h == u].mean() for u in dict.fromkeys(h.tolist())]))]
    over = lambda a, b: say((L[GRAPHS.index(a[0]), FITS.index(a[1])] - L[GRAPHS.index(b[0]), FITS.index(b[1])]).mean(1))
    mine = {"loss": {g: {f: round(float(L[i, j].mean()), 3) for j, f in enumerate(FITS)} for i, g in enumerate(GRAPHS)}, "graph of the informative lot over that of chance, on informative rows": over(("chance", "told most"), ("told most", "told most")), "the same on chance rows": over(("chance", "chance"), ("told most", "chance")),
            "whole path": over(("chance", "chance"), ("told most", "told most")), "graph found again at 32 over the one locked at 24, same chance rows": over(("locked at 24", "chance"), ("chance", "chance")), "the same on informative rows": over(("locked at 24", "told most"), ("told most", "told most"))}
    exact = {"fits": int(far[..., 0].size), "replayed within .001": int((far[..., 0] < 1e-3).sum()), "largest difference": float(far[..., 0].max()), "field 4,321 moved by one: fits whose forecasts no longer follow": int((far[..., 1] > 1e-3).sum()),
             "a number that rows read moved by one: fits whose forecasts no longer follow": int((far[..., 2] > 1e-3).sum())}
    print(exact)
    R = {"the published forecasts replayed from graph and row numbers": exact, "facts": facts(z), "table from their forecasts": table(z, pub, prv), "my own refit of the locked graphs, beyond the border": mine}
    json.dump(R, open(sys.argv[2], "w"), indent=1)
    print(json.dumps(mine, indent=1))
