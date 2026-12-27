"""E17: how much would it be worth to know the mechanism? An upper bound for what practice could give, measured before anything is built for it.

A privileged learner is told the kind of mechanism of a world (its program with open numbers, and which channel and unit is what) and has to find only the numbers of this one law from the same experiments. On the kinds of the
practice worlds everything it is told could in principle have been learned in practice: 60 worlds of every kind were seen there. On new kinds it could not; there the bound says what a person who recognises the mechanism has in hand.

The numbers are searched by simulation: 800 laws drawn from the kind, then differential evolution over the random numbers a law is made of. It never sees the truth or the questions.
"""
from __future__ import annotations

import copy

import numpy as np

from . import grown
from . import labs as L
from .ceiling import believe
from .labs import rng

KS = (1, 2, 3, 4, 6, 12)
SIZE = 160


class Dial:
    """Looks like a random generator, but every number comes from a given list of values between 0 and 1: a law becomes a point that can be searched."""

    def __init__(self, q):
        self.q, self.i = q, 0

    def _take(self, size=None):
        n = int(np.prod(size)) if size is not None else 1
        if self.i + n > len(self.q):
            raise ValueError("law needs more numbers")
        v = self.q[self.i:self.i + n]
        self.i += n
        return v.reshape(size) if size is not None else float(v[0])

    def random(self, size=None):
        return self._take(size)

    def uniform(self, a=0.0, b=1.0, size=None):
        return a + (np.asarray(b) - a) * self._take(size)

    def normal(self, m=0.0, s=1.0, size=None):
        from scipy.special import ndtri
        return m + s * ndtri(np.clip(self._take(size), 1e-6, 1 - 1e-6))

    def integers(self, a, b=None, size=None):
        a, b = (0, a) if b is None else (a, b)
        v = np.minimum(a + np.floor((b - a) * np.asarray(self._take(size))), b - 1).astype(int)
        return v if size is not None else int(v)

    def choice(self, c, size=None, replace=True, p=None):
        c = np.arange(c) if np.isscalar(c) else np.asarray(c)
        if not replace and size is not None:
            return c[np.argsort(self._take(len(c)))[: int(np.prod(size))]]
        i = np.searchsorted(np.cumsum(p if p is not None else np.full(len(c), 1 / len(c))), np.asarray(self._take(size)) * (1 - 1e-12), side="right").clip(0, len(c) - 1)
        return c[i]

    def permutation(self, n):
        c = np.arange(n) if np.isscalar(n) else np.asarray(n)
        return c[np.argsort(self._take(len(c)))]


def candidate(w, q, nsub=None):
    """The world of a candidate law: channels, units and signs of ``w``, numbers from q, without chance."""
    p = L.REG[w.family]["make"](Dial(q))
    if (p["N"], p["M"], p.get("D", p["N"])) != (w.N, w.M, w.D):
        return None
    c = copy.copy(w)
    c.p, c.own = p, "run" in p
    if nsub:
        c.nsub = nsub
    return c


class Still:
    """Chance that never strikes: no event happens, every shock is zero."""
    random = staticmethod(lambda size=None: 1.0 if size is None else np.ones(size))
    normal = staticmethod(lambda m=0.0, s=1.0, size=None: 0.0 if size is None else np.zeros(size))


def course(c, j):
    """What a law predicts for the questions: with chance the mean of 16 runs."""
    return np.mean([c.simulate(j.y0, j.U, c.T_long, np.random.default_rng(q)) for q in range(16 if c.chance else 1)], 0)


def gaps(w, q, obs, size, law=None):
    """Differences between evidence and candidate, per channel in units of the expected noise; None if it is no law of this kind."""
    try:
        c = candidate(w, q, nsub=max(2, w.nsub // 2)) if law is None else law
        if c is None:
            return None
        T = max(o["T"] for o in obs)
        Y = c.simulate(np.array([o["y"][0] for o in obs]), np.stack([np.concatenate([o["U"], np.zeros((T - o["T"], w.M))]) for o in obs]), T, Still())
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return None
    return np.nan_to_num(np.concatenate([(y[: o["T"] + 1] - o["y"]) / size for o, y in zip(obs, Y)]), nan=1e3).clip(-1e3, 1e3)


def misfit(w, q, obs, size, law=None):
    """Minus the log probability of the evidence per number, with a floor for what the candidate cannot follow (chance, small differences in the start)."""
    e = gaps(w, q, obs, size, law)
    return 1e9 if e is None else float(np.mean(np.log((e ** 2).mean(0) + 2 * (obs[0]["sigma"] / size) ** 2 + 1e-4)))


def used_by(family, q):
    """How many numbers the law at this point is made of."""
    d = Dial(q)
    L.REG[family]["make"](d)
    return d.i


def polish(w, q, obs, size, nfev=25):
    """Exact search near a candidate: least squares over the numbers the law really uses."""
    from scipy.optimize import least_squares
    n, z = used_by(w.family, q), q.copy()
    unit = np.sqrt((2 * (obs[0]["sigma"] / size) ** 2 + 1e-4))

    def f(v):
        z[:n] = v
        e = gaps(w, z, obs, size)
        return np.full(sum(o["T"] + 1 for o in obs) * w.N, 1e3) if e is None else (e / unit).ravel()
    try:
        r = least_squares(f, q[:n].clip(1e-6, 1 - 1e-6), bounds=(0, 1), diff_step=1e-4, max_nfev=nfev, loss="soft_l1", f_scale=3.0)
        z[:n] = r.x
    except ValueError:
        return q
    return z.copy()


def search(w, obs, seed=0, first=800, rounds=10, each=120, near=8):
    r = rng("known", seed, len(obs), *w.key)
    y = np.concatenate([o["y"] for o in obs])
    size = y.std(0) + 2 * obs[0]["sigma"]
    P = r.random((first, SIZE))
    v = np.array([misfit(w, q, obs, size) for q in P])
    i = np.argsort(v)[:40]
    P, v = P[i], v[i]
    for g in range(rounds):
        a, b, c = (r.integers(40, size=each) for _ in range(3))
        a = np.minimum(a, r.integers(40, size=each))
        step = np.where(r.random((each, 1)) < 0.5, r.uniform(0.3, 0.9, (each, 1)), 0.0) * (P[b] - P[c]) + r.normal(size=(each, SIZE)) * 0.15 * 0.75 ** g * (r.random((each, SIZE)) < 0.3)
        q = np.abs(P[a] + step)
        q = np.where(q > 1, 2 - q, q).clip(0, 1)
        u = np.array([misfit(w, z, obs, size) for z in q])
        P, v = np.concatenate([P, q]), np.concatenate([v, u])
        i = np.argsort(v)[:40]
        P, v = P[i], v[i]
    for q in [P[k] for k in np.unique(np.concatenate([np.arange(near // 2), np.linspace(near // 2, 39, near // 2).astype(int)]))]:
        z = polish(w, q, obs, size)
        P, v = np.concatenate([P, z[None]]), np.append(v, misfit(w, z, obs, size))
    i = np.argsort(v)[:40]
    return P[i], v[i]


def exam(family, split, first, nets, n=2, ks=KS, told=True):
    """nets {name: tag} on the same evidence. The random experiments are those of ``steady.exam``."""
    from . import newkinds                                                                   # noqa: F401
    rows = []
    for i in L.usable(split, family, n, first=first, limit=400)[0]:
        w, j, _ = L.cached(split, family, i)
        lab, r = L.Lab(w, 1e9), rng("steady exam", 0, *w.key)
        obs, x = [lab.run(L.sample_action(lab.spec, r)) for _ in range(max(ks))], {}
        score = lambda Y: round(float(np.log(np.mean(j.errors(Y) ** 2) + 0.01)), 4)
        for k in ks:
            with grown.inside("after"):
                for a, net in nets.items():
                    s, b = believe(net, "base", lab.spec, obs[:k])
                    x.setdefault(a, []).append(score(s.predict(b, j.y0, j.U, w.T_long)))
            if told:
                P, v = search(w, obs[:k])
                x.setdefault("told the kind", []).append(score(course(candidate(w, P[0]), j)))
                x.setdefault("misfit", []).append(round(float(v[0]), 3))
                size = np.concatenate([o["y"] for o in obs[:k]]).std(0) + 2 * obs[0]["sigma"]
                x.setdefault("misfit of the law itself", []).append(round(misfit(w, None, obs[:k], size, law=w), 3))
        x["the law itself"] = score(course(w, j))                                                # no error except for chance; only to check the search
        rows.append({"family": family, "world": i, "x": x})
    return {"family": family, "ks": list(ks), "nets": nets, "rows": rows}


RULE = ("Practice kinds, experiments to 12.5 % (capped at 24), mean over kinds of the log ratio practised learner / told the kind. At least log 3: practice could give much more than it gives now, and a learner that keeps mechanisms is built. "
        "Below: knowledge of mechanisms is not what is missing here, nothing is built.")


def table(split):
    from . import rec as R
    X, f = {}, []
    for k in (L.families("train") if split == "train" else [k for k in L.REG if L.REG[k]["split"] == "fresh"]):
        for q in R.result(f"E17.exam.{split}.{k}")["rows"]:
            f.append(k)
            for a, v in q["x"].items():
                X.setdefault(a, []).append(v)
    return {a: np.array(v) for a, v in X.items()}, np.array(f)


def judge(X, f, ks=KS):
    from . import sustain as Z
    from .claims import boot
    c = {a: np.log([Z.cost([0.01, *v], [0, *ks], -2) for v in X[a]]) for a in X if X[a].ndim == 2 and "misfit" not in a}
    r = boot(c["practised"] - c["told the kind"], f)
    return {"log ratio of experiments, practised / told the kind": r, "factor": round(float(np.exp(r[0])), 2), "build": r[0] >= np.log(3), "experiments (geometric mean, 24 = not reached)": {a: round(float(np.exp(np.mean([v[f == k].mean() for k in np.unique(f)]))), 2) for a, v in c.items()},
            "error": {a: [round(float(np.mean([v[f == k][:, i].mean() for k in np.unique(f)])), 2) for i in range(len(ks))] for a, v in X.items() if v.ndim == 2}, "error by the law itself": round(float(np.mean([X["the law itself"][f == k].mean() for k in np.unique(f)])), 2),
            "practised - told the kind, all numbers of experiments": boot((X["practised"] - X["told the kind"]).mean(1), f)}
