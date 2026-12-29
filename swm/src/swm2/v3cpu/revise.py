"""When should a discovery be revised? Donor with a law, four recipients that cannot be told apart from their first eight rows, paid lots of labels (results/swm3/v3cpu/DESIGN_REVISE.md, R000046/F93)"""
import hashlib

import numpy as np
from scipy import stats

from ..investigation import episodes as E

INPUTS = ("holds", "column swapped", "merged", "no value")                                    # packet V2 (R000048/F95): here the contradiction without consequence is the swapped law
KINDS, FIRST, LOT, LOTS, ASKED, DONOR, PRICE, REF = ("holds", "reversed", "other", "no value"), 8, 4, 6, 256, 1024, 0.01, 1024


class Refused(ValueError):
    pass


def inputs(seed, d, n):
    return np.random.default_rng(int(seed)).normal(0, 1, (n, int(d))).astype(np.float32)


def _law(r, X, fams):
    active = r.permutation(X.shape[1])[:int(r.integers(2, 5))]
    s = E._score(str(fams[int(r.integers(len(fams)))]), r, X[:, active].astype(float))
    s = (s - s[-REF:].mean()) / (s[-REF:].std() + 1e-9)
    return s + r.choice([0, 0.1]) * r.normal(0, 1, len(s))


def group(key, fams, kinds=KINDS):
    """``kinds``: KINDS or INPUTS; -> what the learner may see, the lots (host), the rest (judge). All rows are numbers of rows of ``inputs(seed, d, ...)``"""
    for t in range(400):
        r = np.random.default_rng(int.from_bytes(hashlib.sha256(repr((key, t)).encode()).digest()[:8], "big"))
        d, k, seed, n = int(r.integers(6, 11)), int(r.integers(2, 5)), int(r.integers(2 ** 62)), DONOR + 2048 + REF
        X = inputs(seed, d, n)
        c, side = int(r.integers(d)), int(r.choice([-1, 1]))
        inside = side * X[:, c] < 0
        bins = lambda s: np.searchsorted(np.quantile(s[-REF:], np.arange(1, k) / k), s)
        start = r.bit_generator.state
        f, h, names = bins(_law(r, X, fams)), bins(_law(r, X, fams)), r.permutation(k)
        laws = {"holds": f, "reversed": np.where(inside, f, k - 1 - f), "other": np.where(inside, f, h)}
        if kinds == INPUTS:                                                                  # drawn from a stream of its own: the groups of the first packet stay what they were
            a, again = np.random.default_rng(seed % 2 ** 32), np.random.default_rng(0)
            again.bit_generator.state = start
            used, p = again.permutation(d)[:int(again.integers(2, 5))], np.arange(d)
            i, j = int(a.choice(used)), int(a.choice([q for q in range(d) if q not in used]))
            p[[i, j]], again.bit_generator.state = p[[j, i]], start
            g, one = bins(_law(again, X[:, p], fams)), int(a.integers(k - 1))
            laws |= {"column swapped": np.where(inside, f, g), "merged": np.where(inside, f, np.where(f == one, one + 1, f))}
            if (f[~inside] != g[~inside]).mean() < .15:                                      # an exchange nobody would notice
                continue
        laws["no value"] = laws["column swapped" if kinds == INPUTS else "reversed"]
        pool, out = np.arange(DONOR, DONOR + 2048), {}
        ins, outs = pool[inside[pool]], pool[~inside[pool]]
        first = ins[:FIRST]
        if len(np.unique(f[first])) < 2 or np.bincount(f[:DONOR], minlength=k).min() < DONOR / k / 3 or (f[outs] == h[outs]).mean() > (1 / k + 1) / 2:
            continue
        lots = {"inside": ins[FIRST:FIRST + LOT * LOTS], "outside": outs[:LOT * LOTS]}
        swap = bool(r.integers(2))                                                           # which name the telling lot carries
        both = [lots["inside"], lots["outside"]][::-1 if swap else 1]
        qi, qo = ins[200:200 + ASKED], outs[200:200 + ASKED]
        mixed = np.sort(np.concatenate([qi[:ASKED // 4], qo[:3 * ASKED // 4]]))
        order = r.permutation(4)
        pub = dict(seed=seed, d=d, k=k, donor_y=names[f[:DONOR]].astype(np.uint8), first=first, first_y=names[f[first]].astype(np.uint8), lots=np.stack(both), asked=np.stack([np.sort(qi) if kinds[j] == "no value" else mixed for j in order]))
        host = np.stack([names[laws[kinds[j]][np.stack(both)]] for j in order]).astype(np.uint8)      # [4, 2, LOT * LOTS]
        prv = dict(kind=order, telling=np.array(0 if swap else 1), yq=np.stack([names[laws[kinds[j]][q]] for j, q in zip(order, pub["asked"])]).astype(np.uint8), column=np.array(c), side=np.array(side))
        return pub, host, prv
    raise RuntimeError("no group found")


class Host:
    """Sells lots. A learner gets no other access to labels after the first eight rows"""

    def __init__(self, host, source=None):
        """``source`` [4]: whose answers a recipient hears instead of its own (feedback crossed)"""
        self.y, self.bought, self.source = host, np.zeros((4, 2), int), np.arange(4) if source is None else np.asarray(source)

    def buy(self, recipient, lot):
        n = self.bought[recipient, lot]
        if n >= LOTS:
            raise Refused("no more lots of this kind")
        self.bought[recipient, lot] += 1
        return self.y[self.source[recipient], lot, n * LOT:(n + 1) * LOT].copy()


def crossed(kind, kinds=KINDS):
    """Whom a recipient hears when feedback is crossed: always one with another law outside (the changed law of *no value* is that of the second kind, so neither ever hears the other)"""
    at = {kinds[j]: i for i, j in enumerate(kind)}
    hears = dict(zip(kinds, (kinds[1], kinds[2], kinds[0], kinds[0])))
    return np.array([at[hears[kinds[j]]] for j in kind])


def loss(p, y):
    """Probabilities [ASKED, k] -> mean log loss, probabilities below 1e-4 raised"""
    p = np.clip(np.asarray(p, float), 1e-4, None)
    return float(-np.log((p / p.sum(1, keepdims=True))[np.arange(len(y)), y]).mean())


def interval(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    return [round(float(x.mean()), 4), round(float(x.mean() - h), 4), round(float(x.mean() + h), 4)]


def compare(L, lots, a, b, kinds=KINDS):
    """``L[arm]`` [groups, kinds] losses, ``lots[arm]`` lots bought: a over b with the price, groups as units -> all kinds together, every kind, and the relative gain"""
    n = {q: L[q] + PRICE * lots[q] for q in (a, b)}
    d = n[b] - n[a]
    return {"all": interval(d.mean(1)), "relative": round(float(d.mean() / n[b].mean()), 4), **{k: interval(d[:, i]) for i, k in enumerate(kinds)}}


def pack(secret, n, fams, kinds=KINDS):
    """``n`` groups drawn with a secret -> what is open, the replies (to be read through ``Host`` only), what stays with the judge"""
    G = [group((secret, i), fams, kinds) for i in range(int(n))]
    pub = {q: np.stack([g[0][q] for g in G]) for q in G[0][0]}
    rep = dict(replies=np.stack([g[1] for g in G]), crossed=np.stack([g[1][crossed(g[2]["kind"], kinds)] for g in G]))
    return pub, rep, {q: np.stack([g[2][q] for g in G]) for q in G[0][2]}


def judged(pub, prv, logp, lots, arms, cheap, kinds=KINDS):
    """``logp`` [arms, groups, 4, ASKED, 4] log probabilities (-inf beyond k), ``lots`` [arms, groups, 4, 2] lots bought of either name -> loss plus price by kind, every arm over every arm named in ``cheap``"""
    lp, G = np.asarray(logp, float), len(prv["kind"])
    if lp.shape != (len(arms), G, 4, ASKED, 4) or np.abs(np.exp(lp).sum(-1) - 1).max() > .001 or np.min(lots) < 0 or np.max(lots) > LOTS:
        raise Refused("shape, sum of probabilities or number of lots")
    L, N = {}, {}
    for a, name in enumerate(arms):
        l = -np.maximum(np.take_along_axis(lp[a], prv["yq"][..., None].astype(int), -1)[..., 0], np.log(1e-4)).mean(-1)
        order = np.argsort(prv["kind"], 1)
        L[name], N[name] = np.take_along_axis(l, order, 1), np.take_along_axis(np.asarray(lots[a]).sum(-1), order, 1).astype(float)
    tell = {name: np.take_along_axis(np.take_along_axis(np.asarray(lots[a]), prv["telling"][:, None, None], -1)[..., 0], np.argsort(prv["kind"], 1), 1).mean(0).round(2).tolist() for a, name in enumerate(arms)}
    return {"loss with price": {a: [round(float((L[a] + PRICE * N[a]).mean()), 4), *(L[a] + PRICE * N[a]).mean(0).round(4).tolist()] for a in arms}, "telling lots by kind": tell, "lots by kind": {a: N[a].mean(0).round(2).tolist() for a in arms},
            "over": {f"{a} over {b}": compare(L, N, a, b, kinds) for a in arms for b in cheap if a != b}}
