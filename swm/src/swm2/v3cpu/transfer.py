"""Does structure found with plenty of rows on one problem help with 8 or 32 rows of another one? (R000038/F85) Protocol, public part and judge.

``S`` sources with 2048 rows each and ``R`` recipients with 32 (the first 8 are the fork). Every recipient is offered two sources, in random order. The researcher gets no hint which of the two, if any, shares its mechanism:
  shared  one offer was made by the same mechanism with all coefficients drawn anew, the other by a different mechanism with as many classes
  orphan  both offers were made by different mechanisms
  noise   the answers of the recipient follow no law from the ninth row on (and in the queries); every change is wasted
How the inputs of a problem look is drawn for each problem by itself, so equal looks say nothing about the mechanism. Only a structure may be carried over; weights, optimizer, scores and states are made anew.

What is handed over is small: a seed for the inputs of every problem and the answers to its rows; ``inputs`` gives the rows. Laws, kinds and the answers to the queries stay with the judge until the forecasts are in."""
import hashlib
import json

import numpy as np

from .challenge import CH, C, L, Refused, digest

ROWS, FORK, AFTER, Q = 2048, 8, 32, 256
KINDS = ("shared", "orphan", "noise")
FIXED = ("fixed/at8", "fixed/at32", "restart/at32")                                          # strongest affordable rival without any source: its choice at 8 rows, at 32 rows, and a fresh start at 32
ARM = ("offer8", "offer32", "replay32")                                                      # per offer: a fresh learner with the structure of that source, from 8 rows, from 32, from the same 8 with the 24 further places filled by replay


def inputs(seed, n, more=0):
    """Rows, queries and further rows of a problem in one of four looks -> [n + Q + more, 8, 4]. A longer call starts with the rows of a shorter one"""
    a, b = (np.random.default_rng([85, int(seed), i]) for i in range(2))
    s, m = int(a.integers(4)), n + Q + more
    x = a.normal(size=(m, L, CH))
    if s == 1:
        x = np.eye(CH)[b.integers(0, CH, (m, L))] * 2 - .5 + .3 * x
    elif s == 2:
        x[:, 1:] = .6 * x[:, 1:] + .8 * x[:, :-1]
    elif s == 3:
        x = x * np.exp(.5 * b.normal(size=(m, L, 1)))
    return x.astype(np.float32)


def problem(r, law, k, n, noise=.05, noisy=False):
    """-> seed, answers to n rows, answers to the queries"""
    for _ in range(200):
        seed = int(r.integers(2 ** 31))
        z = law(inputs(seed, n, 4096))
        cut = np.quantile(z[n + Q:], np.arange(1, k) / k)
        names = r.permutation(k)
        y = names[np.searchsorted(cut, z[:n + Q])]
        y = np.where(r.random(len(y)) < noise, r.integers(0, k, len(y)), y)
        if noisy:
            y[FORK:] = r.integers(0, k, len(y) - FORK)
        if len(set(y[:FORK])) >= 2 and np.bincount(y[:n], minlength=k).min() > 0:
            return seed, y[:n].astype(np.uint8), y[n:].astype(np.uint8)
    raise RuntimeError("no problem with two classes in the first rows")


def make(mechanism, key, sources=64, orphans=16, noise=16):
    """``mechanism(r, i)`` -> (family, structure, draw) with draw(r) -> a law with fresh coefficients. -> public part, private part"""
    r = np.random.default_rng(np.frombuffer(hashlib.sha256(key).digest(), np.uint32))
    M, z = [mechanism(r, i) for i in range(sources)], r.permutation(sources)                 # the number of a source says nothing about it
    M, ks = [M[i] for i in z], np.array([2 + i % (C - 1) for i in z])
    fam = np.array([m[0] for m in M])
    S = [problem(r, m[2](r), k, ROWS) for m, k in zip(M, ks)]
    kinds = np.array(["shared"] * sources + ["orphan"] * orphans + ["noise"] * noise)
    own = np.concatenate([np.arange(sources), r.choice(sources, orphans + noise, replace=False)])    # the mechanism a recipient follows; an orphan's own source is never offered
    used, offers, true, P = np.zeros(sources, int), [], [], []
    for i, (t, s) in enumerate(zip(kinds, own)):
        other = [j for j in range(sources) if ks[j] == ks[s] and fam[j] != fam[s]]
        if len(other) < 2:
            raise Refused("too few sources of other families with as many classes")
        other = sorted(other, key=lambda j: (used[j], r.random()))
        two = [int(s), other[0]] if t != "orphan" else other[:2]
        for j in two[1:] if t != "orphan" else two:
            used[j] += 1
        turn = r.permutation(2)
        offers.append([two[j] for j in turn])
        true.append(int(np.argmin(turn)) if t == "shared" else -1)
        P.append(problem(r, M[s][2](r), ks[s], AFTER, noisy=t == "noise"))
    z = r.permutation(len(P))
    pick = lambda a: np.stack([a[i] for i in z])
    pub = dict(source_seed=np.array([a for a, _, _ in S]), source_k=ks, source_y=np.stack([b for _, b, _ in S]), seed=pick([a for a, _, _ in P]), k=pick(ks[own]), y=pick([b for _, b, _ in P]), offers=pick(offers))
    return pub, dict(source_yq=np.stack([c for _, _, c in S]), yq=pick([c for _, _, c in P]), kind=pick(kinds), true=pick(true), family=pick(fam[own]), source_family=fam, structure=np.array([json.dumps(m[1]) for m in M]))


def _loss(l, y, k, what):
    l = np.asarray(l, float)
    on = (np.arange(C)[None] < k[:, None]).reshape((len(k),) + (1,) * (l.ndim - 2) + (C,))
    if l.shape[-1] != C or l.shape[-2] != y.shape[-1] or np.isnan(l).any() or not np.allclose((np.exp(l) * on).sum(-1), 1, atol=2e-3):
        raise Refused(f"{what}: forecasts are no probabilities over the classes of the problem")
    y = np.broadcast_to(y.reshape((len(k),) + (1,) * (l.ndim - 3) + (-1,)), l.shape[:-1])
    return -np.clip(np.take_along_axis(l, y[..., None].astype(int), -1)[..., 0], -20, 0).mean(-1)


def judge(pub, private, answers, margin=.01, rounds=4000):
    """``answers``: "digest" of the public part; ``FIXED`` [R, Q, C]; for every arm (a way of finding structure, e.g. evolution, scout, blind) "ARM/offer8|offer32|replay32" [R, 2, Q, C], "ARM/work" [R, 2] all-in units of the
    recipient, "ARM/search" [S] units spent on every source, failed proposals included, and "ARM/refit" [S, Q, C]: the chosen structure trained anew on its own source. Log probabilities everywhere. -> report"""
    if answers.get("digest") != digest(pub):
        raise Refused("answers to other rows")
    arms = sorted({k.split("/")[0] for k in answers if "/" in k} - {"fixed", "restart"})
    miss = [f for f in FIXED if f not in answers] + [f"{a}/{w}" for a in arms for w in ARM + ("work", "search", "refit") if f"{a}/{w}" not in answers]
    if miss or not arms:
        raise Refused(f"missing: {miss or 'an arm'}")
    r, kind, true, fam = np.random.default_rng(0), private["kind"], private["true"], private["family"]
    F = {f: _loss(answers[f], private["yq"], pub["k"], f) for f in FIXED}

    def interval(d):
        b = d[r.integers(0, len(d), (rounds, len(d)))].mean(1)
        return [round(float(v), 4) for v in (d.mean(), np.quantile(b, .025), np.quantile(b, .975))]
    sh = np.flatnonzero(kind == "shared")
    strong = min(("fixed/at32", "restart/at32"), key=lambda f: F[f][sh].mean())
    out = {"pairs": {t: int((kind == t).sum()) for t in KINDS}, "strongest rival without a source": strong, "loss without a source, shared": {f: round(float(v[sh].mean()), 4) for f, v in F.items()}, "arms": {}}
    for a in arms:
        L = {w: _loss(answers[f"{a}/{w}"], private["yq"], pub["k"], f"{a}/{w}") for w in ARM}
        for w in ("work", "search"):
            v = np.asarray(answers[f"{a}/{w}"])
            if v.dtype.kind not in "iu" or (v <= 0).any():
                raise Refused(f"{a}/{w}: work is charged in positive whole units")
        t, u = {w: v[sh, true[sh]] for w, v in L.items()}, {w: v[sh, 1 - true[sh]] for w, v in L.items()}
        d, f = u["offer32"] - t["offer32"], F[strong][sh] - t["offer32"]
        edge = {n: F[f"fixed/at{n}"][sh] - t[f"offer{n}"] for n in (8, 32)}
        noise = {w: interval(L["offer32"][kind == w].mean(1) - F[strong][kind == w]) for w in ("orphan", "noise") if (kind == w).any()}
        families = {str(g): [round(float(d[fam[sh] == g].mean()), 4), round(float(f[fam[sh] == g].mean()), 4)] for g in sorted(set(fam[sh]))}
        one, two = interval(d), interval(f)
        v = "SUPPORTED" if min(one[0], two[0]) >= margin and min(one[1], two[1]) > 0 else "UNSUPPORTED" if one[2] < margin or two[2] < margin else "INCONCLUSIVE"
        out["arms"][a] = {"reuse": v, "same mechanism over another one, 32 rows": one, "same mechanism over the strongest rival, 32 rows": two, "same mechanism over another one, 8 rows": interval(u["offer8"] - t["offer8"]),
                          "edge over the rival at 8 rows": interval(edge[8]), "edge at 32 less edge at 8": interval(edge[32] - edge[8]), "new rows over replay": interval(t["replay32"] - t["offer32"]),
                          "loss of an offer over the rival": noise, "by family (over another one, over the rival)": families,
                          "loss": {"same": {w: round(float(x.mean()), 4) for w, x in t.items()}, "other": {w: round(float(x.mean()), 4) for w, x in u.items()}},
                          "refit on its own source": round(float(_loss(answers[f"{a}/refit"], private["source_yq"], pub["source_k"], f"{a}/refit").mean()), 4),
                          "work": {"recipient": float(np.mean(answers[f"{a}/work"])), "source": float(np.mean(answers[f"{a}/search"]))}}
    return out
