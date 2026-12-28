"""§12 repaired: growing the representation of a finished learner without touching the learner.

Updater: solve (closed-form belief with one common prior width), law (the trained belief), revised (the trained belief plus learned weighing of old evidence, ``revise``).
Growth:  none, or programs invented from evidence: own runs / runs of an unrelated world / own runs with increments of another moment / pure noise. The same adoption rule for all: gain on held-out runs.
Before anything is adopted the grown learner must be the old one: ``preserved`` measures the largest change of belief, weights and long predictions at every number of runs.
"""
from __future__ import annotations

import copy

import numpy as np

from . import hybrid as H
from . import induce as I
from . import labs as L
from . import revise as V
from . import scholar as Z
from .lives import learn, load_library, score
from .rec import result, rng, stable_seed

KS, WHEN = (4, 6, 8, 12), 6
UPDATERS = ("solve", "law", "revised")
EVIDENCE = ("own", "unrelated", "shuffled", "noise")


def plain(prior):
    """The same features, but no learned statement about which of them matter and no learned shrinking."""
    p = copy.copy(prior)
    p.logv = np.full_like(prior.logv, float(np.mean(prior.logv)))
    p.tighten = lambda c, n: np.zeros(n)
    return p


class Quiet(H.Hybrid):
    """A program that is switched off (``seen`` >= 1e12) can never be used. Impossible odds alone were not enough: 27 nats of evidence overcame them, so the control "no programs" of ``lives`` did use some."""

    def select(self, F, r, one, w, odds, item, *a, **k):
        off = np.array([q["seen"] >= 1e12 for q in self.lib.items] + [False])
        return super().select(F, r, one, w, np.where(off, -1e9, odds), item, *a, **k)


class Revised(Quiet):
    """Old evidence is weighed by ``revise`` (rule "both"): the noise of doubted rows is enlarged, everything else stays the trained learner."""

    def __init__(self, prior, library, numbers, **kw):
        super().__init__(prior, library, **kw)
        self.numbers = numbers

    def rows(self, b):
        r, v0, age = super().rows(b)
        n = len(b.runs)
        if n > 1:
            h = {"runs": b.runs, "N": b.N, "M": b.M, "dt": b.dt}
            a = V.weights("both", V.Belief(h, self.prior), n, self.numbers)                    # [n,C]
            b.trust = a
            s0 = np.exp(self.prior.logs)
            w = np.repeat(a, [q["T"] for q in b.runs], 0)
            v0 = (s0 + v0) / np.maximum(w, 1e-3) - s0
        return r, v0, age


def make(kind, prior, library, numbers=None):
    if kind == "revised":
        return Revised(prior, library, numbers)
    return Quiet(plain(prior) if kind == "solve" else prior, library)


def evidence(lab, r, n):
    return [lab.run(L.sample_action(lab.spec, r)) for _ in range(n)]


def spoil(obs, how, r):
    out = []
    for o in obs:
        y = o["y"].copy()
        d = np.diff(y, axis=0)
        d = d[r.permutation(len(d))] if how == "shuffled" else r.normal(0, d.std(0) + 1e-9, d.shape)
        out.append(dict(o, y=np.concatenate([y[:1], y[0] + np.cumsum(d, 0)])))
    return out


def preserved(prior, numbers, w, obs):
    """Attach programs that evidence has not asked for. Largest difference between the old learner and the grown one before adoption, at every number of runs."""
    j = L.Judge(w, 4, menu=1)
    out = {}
    for u in UPDATERS:
        old, new = make(u, prior, load_library("none"), numbers), None
        lib = load_library("none")
        for q in Z.RICH[:6]:
            lib.add(q, "attached")
        for q in lib.items:
            q["seen"] = 1e12
        new = make(u, prior, lib, numbers)
        a, b, d = old.begin(w.spec()), new.begin(w.spec()), []
        for o in obs:
            a.add(o), b.add(o)
            old.update(a), new.update(b)
            d.append([float(np.abs(a.hyps[0]["net"] - b.hyps[0]["net"]).max()), float(np.abs(old.predict(a, j.y0, j.U, w.T_long) - new.predict(b, j.y0, j.U, w.T_long)).max()),
                      float(np.abs(getattr(a, "trust", np.zeros(1)) - getattr(b, "trust", np.zeros(1))).max())])
        out[u] = {"belief": max(x[0] for x in d), "36 step prediction": max(x[1] for x in d), "weights of old runs": max(x[2] for x in d), "runs checked": len(d), "class before and after": [type(old).__name__, type(new).__name__]}
    return out


def exam_quiet(net, sets=(("train", 2), ("dev", 6)), ks=(1, 2, 4, 8, 12), first=2000):
    """The network strictly without programs, on the worlds of ``lives.exam``: the honest version of its control "none"."""
    out, pr = {}, H.Prior(net)
    for split, per in sets:
        x, fam = [], []
        for f in L.families(split):
            for i in L.usable(split, f, per, first=first)[0]:
                w, j, _ = L.cached(split, f, i)
                x.append(learn(Quiet(pr, load_library("none"), seed=0), w, j, 0, ks)[0])
                fam.append(f)
        x = np.array(x)
        out[split] = {"ks": ks, "x": x.round(4).tolist(), "fam": fam, "mean": np.mean([x[[g == f for g in fam]].mean(0) for f in sorted(set(fam))], 0).round(4).tolist()}
    return {"tag": "strictly none", "sets": out}


def study(net, family, split, numbers="E1.revision.tune.0", worlds=4, tries=1000, first=6000):
    TH = result(numbers)["both"]["numbers"] if isinstance(numbers, str) else numbers
    pr = H.Prior(net)
    fams = L.families("train")
    rows, keep = [], None
    for i in L.usable(split, family, worlds, first=first)[0]:
        w, j, _ = L.cached(split, family, i)
        r = rng("growth", family, i)
        lab = L.Lab(w, 1e9)
        obs = evidence(lab, r, max(KS))
        f2 = fams[int(r.integers(len(fams)))]
        un = L.cached("train", f2, L.usable("train", f2, 1, first=9000)[0][0])[0]
        ev = {"own": obs[:WHEN], "unrelated": evidence(L.Lab(un, 1e9), r, WHEN), "shuffled": spoil(obs[:WHEN], "shuffled", r), "noise": spoil(obs[:WHEN], "noise", r)}
        if keep is None:
            keep = preserved(pr, TH, w, obs[:8])
        for u in UPDATERS:
            row = {"family": family, "world": i, "updater": u, "x": {}, "made": {}}
            for g in ("none",) + EVIDENCE:
                lib = load_library("none")
                if g != "none":
                    s = make(u, pr, lib, TH)
                    b = s.begin(un.spec() if g == "unrelated" else w.spec())
                    for o in ev[g]:
                        b.add(o)
                    s.update(b)
                    z, looked = I.invent(s, b, I.Proposer(True), stable_seed("growth", family, i, u, g), tries)
                    row["made"][g] = [I.G.show(z["program"]), round(z["held"], 1)] if z else None
                    if z:
                        k = lib.add(z["program"], "invented")
                        if k is not None:
                            lib.items[k].update(used=1.0, seen=1.0)
                s = make(u, pr, lib, TH)
                b, out = s.begin(w.spec()), []
                for k, o in enumerate(obs, 1):
                    b.add(o)
                    if k in KS:
                        s.update(b)
                        out.append(round(float(score(j, s.predict(b, j.y0, j.U, w.T_long))), 4))
                row["x"][g] = out
            rows.append(row)
    return {"rows": rows, "ks": KS, "preserved": keep, "net": net}
