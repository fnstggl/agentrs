"""Packet V5: is the value of an ordered edit in the rows of the fit or in the routing of new questions, and does it hold for tables a learner found by itself? (R000050/F97, results/swm3/v3cpu/DESIGN_LINKED.md)"""
import numpy as np

from . import revise as RV, roles as RO

SETS = ("true", "found")


def pick(words, op, i):
    """The words standing for an operation that have most origins behind them, one of each stream, in turn. ``words`` {names, tables, kin [words, (origins, of them of this operation, stream, training)]}"""
    best = {}
    for j in np.flatnonzero(words["names"] == op):
        q = tuple(words["kin"][j][2:])
        if q not in best or words["kin"][j][0] > words["kin"][best[q]][0]:
            best[q] = int(j)
    if not best:
        raise RuntimeError(f"no word for {op}")
    return sorted(best.values())[i % len(best)]


def placed(X, y, k, tables, slots, fitted):
    """In which order the found tables read the donor's slots: the order with which one half of the donor's rows foretells the other half best (nothing hidden is needed)"""
    n, score = len(y) // 2, {}
    for o in ((0, 0), (0, 1), (1, 0), (1, 1)):
        Z = RO.quantities(X, tables, slots, o)
        Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
        score[o] = RV.loss(fitted(Z[:n], y[:n], k)(Z[n:]), y[n:])
    return min(score, key=score.get)


def group(key, fams, words, i, fitted):
    pub, host, prv = RO.group(key, fams, even=i % 4 == 3, half=True)
    X = RV.inputs(pub["seed"], pub["d"], RV.DONOR).astype(float)
    ops = [(RO.ORDERED + RO.EVEN)[j] if isinstance(j, (int, np.integer)) else str(j) for j in prv["op"]]
    w = [pick(words, o, i // 4 + 7 * j) for j, o in enumerate(ops)]
    found = np.array([words["tables"][j] for j in w], np.float32)
    o = placed(X, pub["donor_y"].astype(int), pub["k"], found, pub["slots"], fitted)
    found = np.stack([t.T if q else t for t, q in zip(found, o)])
    return dict(pub, tables=np.stack([pub["tables"], found])), host, dict(prv, even=np.array(i % 4 == 3), words=np.array(w), turned=np.array(o))


def pack(secret, n, fams, words, fitted):
    G = [group((secret, i), fams, words, i, fitted) for i in range(int(n))]
    pub = {q: np.stack([g[0][q] for g in G]) for q in G[0][0]}
    rep = dict(replies=np.stack([g[1] for g in G]), crossed=np.stack([g[1][RV.crossed(g[2]["kind"], RO.ROLES)] for g in G]))
    return pub, rep, {q: np.stack([g[2][q] for g in G]) for q in G[0][2]}


def sides(pub, prv):
    """Which questions lie outside the donor's region [groups, 4, ASKED]"""
    return np.stack([(p := RV.inputs(s, d, RV.DONOR + 2048)[:, c] * e)[a] >= 0 for s, d, c, e, a in zip(pub["seed"], pub["d"], prv["column"], prv["side"], pub["asked"])])


def losses(pub, prv, logp):
    """``logp`` [arms, groups, 4, ASKED, 4] -> mean loss {side: [arms, groups, kinds]}, nan where a kind has no question on that side"""
    lp, G = np.asarray(logp, float), len(prv["kind"])
    if lp.shape[1:] != (G, 4, RV.ASKED, 4) or np.abs(np.exp(lp).sum(-1) - 1).max() > .001:
        raise RV.Refused("shape or sum of probabilities")
    l = -np.maximum(np.take_along_axis(lp, np.broadcast_to(prv["yq"][None, ..., None].astype(int), (*lp.shape[:-1], 1)), -1)[..., 0], np.log(1e-4))
    s, order, out = sides(pub, prv), np.argsort(prv["kind"], 1), {}
    for side, m in (("inside", ~s), ("outside", s)):
        with np.errstate(invalid="ignore"):
            v = (l * m[None]).sum(-1) / np.where(m.sum(-1), m.sum(-1), np.nan)[None]
        out[side] = np.take_along_axis(v, np.broadcast_to(order[None], v.shape), 2)
    return out
