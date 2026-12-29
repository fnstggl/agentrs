"""New readout or new features (R000055/F103, results/swm3/v3cpu/DESIGN_PRIORITY.md, third part)
  features.py dev FROM TO SALT WORDS OUT.npz ; features.py lock SALT WORDS LOCK.json OUT.npz ...   practice groups, the blind weights, all contrasts
  features.py own PUBLIC REPLIES PRIVATE OUT.npz [FROM TO] ; features.py judge LOCK.json PUBLIC PRIVATE OUT.npz ..."""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import bank as PLAY                                                                          # noqa: E402
import revise as ROOM                                                                        # noqa: E402
from swm2.investigation import classic as CL, episodes as E                                  # noqa: E402
from swm2.v3cpu import bank as BK, features as FE, pins, reader as RD, revise as RV          # noqa: E402

TABLES, FIXED = ("true", "rough", "ripe"), ("shared", "split", "edit", "raw outside")
CHOSEN = ("cross-fitted", "pooled", "told kind")
ARMS = tuple(f"{t}: {a}" for t in TABLES for a in (*FIXED, *CHOSEN))
CANDS = [(n, i, o, s) for n in range(3) for i in range(BK.SIZE) for o in (0, 1) for s in (1, -1)]


def fitted(Z, y, k, light=False):
    """Kernel solve and twelve small networks, evenly (``light``: the solve alone, for searching)"""
    f = ROOM.fitted(Z.astype(np.float32), y, k)
    if light or len(np.unique(y)) < 2:
        return f
    return lambda A: .5 * f(A.astype(np.float32)) + .5 * RD.networks(Z.astype(np.float32), y, k, A.astype(np.float32), steps=300)


def placed(X, y, k, bank, pairs, rows=384):
    """Which table, read in which order, stands for each of the three nodes of the donor? One node after the other, twice, half of the rows foretelling the other"""
    h, raw, best = rows // 2, [X[:rows][:, list(p)] for p in pairs], [None] * 3
    V = [[np.clip(BK.read(t, X[:rows], p, o), -4, 4) for t in bank for o in (0, 1)] for p in pairs]
    score = lambda Z: RV.loss(PLAY.quick(Z[:h], y[:h], k)(Z[h:]), y[h:rows]) + RV.loss(PLAY.quick(Z[h:], y[h:rows], k)(Z[:h]), y[:h])
    for node in (0, 1, 2, 0, 1, 2):
        rest = np.concatenate([raw[m] if best[m] is None else V[m][best[m]][:, None] for m in range(3) if m != node], 1)
        best[node] = int(np.argmin([score(np.c_[v, rest]) for v in V[node]]))
    return [(b // 2, b % 2) for b in best]


def group(pub, host, prv):
    """-> log probabilities [arms, recipients, questions, 4], the edits chosen [tables, recipients, (node, is it the needed operation)]"""
    X, k, dy, pairs = RV.inputs(pub["seed"], pub["d"], RV.DONOR + 2048).astype(float), int(pub["k"]), pub["donor_y"].astype(int), np.asarray(pub["slots"]).reshape(3, 2)
    side = int(prv["telling"])                                                               # purchases are fixed: which lot is which is seen from the inputs (revise.outside); here simply taken
    ins, out_, at = np.r_[pub["first"], pub["lots"][1 - side]], pub["lots"][side], pub["asked"]
    c = prv["column"]
    away = X[at][:, c] * prv["side"] > 0
    res, picks = {a: [] for a in ARMS}, np.zeros((len(TABLES), len(FE.KINDS), 2), int)
    banks = {"rough": pub["bank"][0], "ripe": pub["bank"][1]}
    nodes = {b: [(banks[b][t], o) for t, o in placed(X, dy, k, banks[b], pairs)] for b in banks}
    nodes["true"], banks["true"] = [(BK.true(o), 0) for o in prv["ops"]], [BK.true(BK.OPS[i % 4]) for i in range(BK.SIZE)]
    J, D = {"in": ins, "out": out_, "at": at, "donor": np.arange(RV.DONOR)}, np.arange(RV.DONOR)
    see = lambda b, j, new=None: np.clip(np.stack([BK.read(banks[b][new[1]], X[j], pairs[n], new[2], new[3]) if new is not None and n == new[0] else BK.read(t, X[j], pairs[n], o) for n, (t, o) in enumerate(nodes[b])], 1), -4, 4)
    base = {b: {q: see(b, j) for q, j in J.items()} for b in TABLES}
    kept = {b: PLAY.tuned(base[b]["donor"][:640], dy[:640], k) for b in TABLES}
    P = {b: np.stack([kept[b](see(b, out_, e)) for e in CANDS]) for b in TABLES}               # what the donor's readout says of the bought outside rows under every edit
    lots = [np.arange(i, i + RV.LOT) for i in range(0, FE.ROWS, RV.LOT)]
    raw = lambda j: np.clip(X[j], -4, 4)
    for r in range(len(FE.KINDS)):
        yi, yo = np.r_[pub["first_y"], host[r, 1 - side]].astype(int), host[r, side].astype(int)
        kind = FE.KINDS[prv["kind"][r]]
        alone = fitted(raw(out_), yo, k)(raw(at))
        for ti, b in enumerate(TABLES):
            B = base[b]
            Zi, zi = np.r_[B["donor"], B["in"]], np.r_[dy, yi]
            known = fitted(Zi, zi, k)(B["at"])
            ev = np.log(P[b][:, np.arange(FE.ROWS), yo])                                     # [edits, rows]
            e = int(ev.sum(1).argmax())
            new = np.where(away[:, None], see(b, at, CANDS[e]), B["at"])
            F = {"shared": fitted(np.r_[Zi, B["out"]], np.r_[zi, yo], k)(B["at"]), "split": np.where(away[:, None], fitted(B["out"], yo, k)(B["at"]), known), "edit": fitted(np.r_[Zi, see(b, out_, CANDS[e])], np.r_[zi, yo], k)(new), "raw outside": np.where(away[:, None], alone, known)}
            s = dict.fromkeys(FIXED, 0.)                                                     # what every way foretold of the next four outside rows, always from the rows before
            keep = np.log(kept[b](B["out"])[np.arange(FE.ROWS), yo])
            for i in lots:
                past = np.arange(i[0])
                w = ev[:, past].sum(1)
                s["shared"] += keep[i].sum()
                s["edit"] += ev[int(w.argmax()) if i[0] else 0, i].sum() if i[0] else keep[i].sum()
                for a, Z in (("split", B["out"]), ("raw outside", raw(out_))):
                    q = fitted(Z[past], yo[past], k, True)(Z[i]) if len(np.unique(yo[past])) > 1 else np.full((len(i), k), 1 / k)
                    s[a] += np.log(np.maximum(q[np.arange(len(i)), yo[i]], 1e-4)).sum()
            v = np.array([s[a] for a in FIXED])
            w = np.exp(v - v.max())
            F["cross-fitted"], F["pooled"] = F[FIXED[int(v.argmax())]], sum(a * F[f] for a, f in zip(w / w.sum(), FIXED))
            F["told kind"] = F[{"holds": "shared", "new readout": "split", "changed feature": "edit", "noise": "shared"}[kind]]
            for a, p in F.items():
                l = np.full((RV.ASKED, 4), -np.inf)
                p = np.clip(p, 1e-6, None)
                l[:, :k] = np.log(p / p.sum(1, keepdims=True))
                res[f"{b}: {a}"].append(l)
            what = [BK.OPS[i % 4] for i in range(BK.SIZE)] if b == "true" else prv["what"]
            picks[ti, r] = CANDS[e][0], int(CANDS[e][0] == int(prv["node"]) and what[CANDS[e][1]] == str(prv["new"]))
    return np.stack([res[a] for a in ARMS]), picks


def own(pub, rep, prv, out, a=0, b=None):
    G = range(int(a), len(pub["seed"]) if b is None else int(b))
    Z = [group({q: v[g] for q, v in pub.items()}, rep["replies"][g], {q: v[g] for q, v in prv.items()}) for g in G]
    np.savez_compressed(out, logp=np.stack([z[0] for z in Z], 1).astype(np.float32), picks=np.stack([z[1] for z in Z]), groups=np.array(G), arms=np.array(ARMS))


def joined(files):
    P = [dict(np.load(f)) for f in files]
    assert all((p["arms"] == P[0]["arms"]).all() for p in P)
    g = np.concatenate([p["groups"] for p in P])
    o = np.argsort(g)
    assert (g[o] == np.arange(len(g))).all()
    return dict(logp=np.concatenate([p["logp"] for p in P], 1)[:, o], picks=np.concatenate([p["picks"] for p in P])[o], arms=[str(a) for a in P[0]["arms"]])


def right(prv, logp):
    """Probability of the right answer [arms, groups, kinds, questions]"""
    p = np.exp(np.take_along_axis(np.asarray(logp, float), np.broadcast_to(prv["yq"][None, ..., None].astype(int), (*logp.shape[:-1], 1)), -1)[..., 0])
    o = np.argsort(prv["kind"], 1)
    return np.maximum(np.take_along_axis(p, np.broadcast_to(o[None, ..., None], p.shape), 2), 1e-4)


def lock(prv, z):
    """Blind: for every kind of table four weights, the same for everybody, least loss over all practice questions"""
    p = right(prv, z["logp"])
    return {t: CL.shares_of(np.stack([p[z["arms"].index(f"{t}: {a}")] for a in FIXED]), 3000).round(5).tolist() for t in TABLES}


def judged(prv, z, weights):
    p, arms = right(prv, z["logp"]), list(z["arms"])
    for t in TABLES:
        p = np.concatenate([p, sum(w * p[arms.index(f"{t}: {a}")] for w, a in zip(weights[t], FIXED))[None]])
        arms.append(f"{t}: blind")
    l, away = -np.log(p), prv["away"][None, :, None]
    far = (l * away).sum(-1) / away.sum(-1)                                                  # [arms, groups, kinds]
    whole = l.mean(-1)
    A = lambda t, a: arms.index(f"{t}: {a}")
    out = {"groups": len(prv["kind"]), "blind weights": weights, "loss outside": {k: {a: round(float(far[i, :, j].mean()), 4) for i, a in enumerate(arms)} for j, k in enumerate(FE.KINDS)}, "loss, all": {a: round(float(whole[i].mean()), 4) for i, a in enumerate(arms)}}
    D = lambda x, t, a, b, j=None: RV.interval((x[A(t, b)] - x[A(t, a)])[:, j] if j is not None else (x[A(t, b)] - x[A(t, a)]).mean(1))
    n, c = FE.KINDS.index("new readout"), FE.KINDS.index("changed feature")
    for t in TABLES:
        out[t] = {"split over shared, new readout": D(far, t, "split", "shared", n), "edit over split, new readout": D(far, t, "edit", "split", n), "edit over split, changed feature": D(far, t, "edit", "split", c), "split over shared, changed feature": D(far, t, "split", "shared", c), "edit over shared, changed feature": D(far, t, "edit", "shared", c),
                  **{f"{a} over {b}, all": D(whole, t, a, b) for a in ("cross-fitted", "pooled", "told kind") for b in (*FIXED, "blind")}, "blind over the best fixed, all": min((D(whole, t, "blind", b) for b in FIXED), key=lambda v: v[0])}
        i, o = TABLES.index(t), np.argsort(prv["kind"], 1)
        q = np.take_along_axis(z["picks"][:, i], o[..., None], 1)
        out[t]["edits: right node and operation, changed feature"] = round(float(q[:, c, 1].mean()), 3)
        out[t]["edits of the idle node by kind"] = {k: round(float((q[:, j, 0] == prv["idle"]).mean()), 3) for j, k in enumerate(FE.KINDS)}
        out[t]["verdict: the distinction is worth having"] = out[t]["split over shared, new readout"][1] > 0 and out[t]["edit over split, changed feature"][1] > 0
    return out


if __name__ == "__main__":
    receipt, a, load = pins.preflight(), sys.argv[2:], lambda f: dict(np.load(f))
    if sys.argv[1] == "dev":
        own(*FE.pack(("dev", a[2]), a[1], E.TRAIN_FAM, load(a[3]), PLAY.points()), a[4], a[0], a[1])
    elif sys.argv[1] == "lock":
        z = joined(a[3:])
        prv = FE.pack(("dev", a[0]), len(z["picks"]), E.TRAIN_FAM, load(a[1]), PLAY.points())[2]
        w = lock(prv, z)
        json.dump(w, open(a[2], "w"))
        print(json.dumps({"read_with": receipt, **judged(prv, z, w)}, indent=1))
    elif sys.argv[1] == "own":
        own(load(a[0]), load(a[1]), load(a[2]), *a[3:])
    else:
        print(json.dumps({"read_with": receipt, **judged(load(a[2]), joined(a[3:]), json.load(open(a[0])))}, indent=1))
