"""One life through a book of problems (DESIGN_FORMULAS.md). Every problem is met once: first forecast from its first few labels with what the learner knows by then, then lived through with all its labels: the learner scores its own forecasts
(``Trust``: how far to believe the memory and each ordinary learner, by number of labels; ``edits.Habit``: how computations are reused), finds the number behind the answers (``values.find``) and stores it. Nothing says that anything returns.
Several memories and parts of a memory are lived with side by side, each with a trust and a habit of its own"""
import time

import numpy as np
import torch

from . import edits as ED, formulas as FM, panel as PA, reader as RD, rivals, sharpen as SH, values as VA

AT, LABELS, OWN, JUDGE = (16, 24, 32, 64, 128), 1024, slice(512, 1024), slice(1024, 1536)
MOST = {16: 999, 24: 999, 32: 999, 64: 40, 128: 24}                                          # items looked at again when there are more labels


def unit(X):
    return ((X - X[:256].mean(0)) / X[:256].std(0)).astype(np.float32)


def soft(p):
    p = np.sqrt(p)
    return p / p.sum(1, keepdims=True)


class Trust:
    """Weights of several forecasters by number of labels, from their scores on problems lived through (every problem counts as ``worth`` labels)"""

    def __init__(self, worth=20.):
        self.past, self.worth = {}, worth

    def note(self, n, P, y):
        """P [forecasters, rows, k], y [rows]"""
        self.past.setdefault(n, []).append(np.maximum(P[:, np.arange(len(y)), y], 1e-4))

    def weights(self, n, c):
        w = np.full(c, 1 / c)
        if n not in self.past:
            return w
        Q = np.stack(self.past[n], 1)                                                        # [forecasters, problems, rows]
        for _ in range(100):
            r = w[:, None, None] * Q
            w = (r / r.sum(0)).mean(2).sum(1) * self.worth + 1.
            w = w / w.sum()
        return w

    def mix(self, n, P):
        return np.tensordot(self.weights(n, len(P)), P, 1)


class Belief:
    """What one memory says about one problem as labels come; ``parts`` {name: items it may use}"""

    def __init__(self, items, U, y, k, habit, seed, ask):
        self.items, self.U, self.y, self.k, self.habit, self.seed, self.ask, self.found = items, U, y, k, habit, seed, ask, None

    def forecast(self, n, parts):
        """-> {part: (probabilities at the rows asked, hypotheses)}; None where a part is empty"""
        R = ED.Recall(self.items, self.U[:n], self.y[:n], self.k, seed=self.seed, habit=self.habit)
        only, seeds = list(self.items), None
        if self.found is not None:
            seeds, best = {q: [*dict.fromkeys(h[2] for h in H)][:4] for q, H in self.found.items()}, sorted(self.found, key=lambda q: -self.found[q][0][0])
            only = [*dict.fromkeys(q for p in parts.values() for q in [q for q in best if q in p][:MOST[n]])]
        new = R.search(only, seeds)
        self.found = {**(self.found or {}), **new}
        out = {}
        for name, p in parts.items():
            H = ED.merged({q: h for q, h in new.items() if q in p})
            out[name] = (R.answer(H, self.ask), H) if H else None
        return out


def ordinary(U, y, k, n, A):
    """The four parts of the strongest conventional learner -> [4, rows, k]"""
    return np.stack([RD.networks(U[:n], y[:n], k, A), rivals.forecast(U[:n], y[:n], k, A, PA.chosen("mech", 128 if n >= 128 else 32)[0]), RD.boosted(U[:n], y[:n], k, A), SH.readout(U[:n], y[:n], k, A)])


class Life:
    """The memories, each with its habit, and the trusts of one life. ``forecast`` a problem from its first labels, ``score`` it once the other labels are there, then ``store`` what is behind it"""

    def __init__(self, known):
        """known {memory: items}; the memory "own, no habit" is that of "own", used without counting"""
        self.know, self.trust = known, {}
        if "own" in known:
            self.know["own, no habit"] = known["own"]
        self.habit = {a: ED.Habit(learn=a != "own, no habit") for a in self.know}

    def forecast(self, U, y, k, ask, parts=None, seed=0, at=AT, also=()):
        """U rows in units of the rows seen, y labels (only the first ``at`` are read), ask: rows asked. parts {memory: {name: items}} -> yields n, {arm: [forecasters, rows, k] or None}, {arm: hypotheses}, seconds; ``also``: arms reported when empty"""
        parts = {a: (parts or {}).get(a) or {a: set(v)} for a, v in self.know.items() if v}
        belief = {a: Belief(self.know[a], U, y, k, self.habit[a], seed, ask) for a in parts}
        for n in at:
            O = ordinary(U, y, k, n, ask)
            arms, tops, sec = {"conventional": np.concatenate([O, soft(O.mean(0))[None]])}, {}, {}
            for a, B in belief.items():
                z = time.process_time()
                for q, v in B.forecast(n, parts[a]).items():
                    if v is not None:
                        arms[q], tops[q] = np.concatenate([O, v[0][None], soft(v[0])[None]]), v[1]
                sec[a] = time.process_time() - z
            yield n, {**dict.fromkeys(q for q in also if q not in arms), **arms}, tops, sec

    def mix(self, arm, n, P):
        return self.trust.setdefault(arm, Trust()).mix(n, P)

    def score(self, n, arms, tops, rows, y, d, last):
        """The rows of the asked ones whose labels came later, y their labels; d columns; ``last``: the largest number of labels, where the habit is counted"""
        for q, P in arms.items():
            if P is not None:
                self.trust.setdefault(q, Trust()).note(n, P[:, rows], y)
        if last:
            for a in self.know:
                if a in tops:
                    self.habit[a].note(tops[a], d)


def store(items, name, X, y, k):
    f, c, l = VA.find(unit(X)[:LABELS], y[:LABELS], k)
    items[name] = (f, len(c))
    return c, l


def blank(m, seed):
    """A computation nobody taught: the same small net from its random start"""
    f = VA.Value(m, 7000 + seed)
    return f.settle(torch.as_tensor(np.random.default_rng(seed).uniform(-1.732, 1.732, (2048, m)), dtype=torch.float32)), m


def truth(name):
    """The formula itself, by rank (privileged)"""
    m = FM.F[name][0]
    o = np.sort(FM.standard(name, np.random.default_rng(1).uniform(-1.732, 1.732, (4096, m))))
    return (lambda x: torch.tensor(np.nan_to_num(FM.norm.ppf(np.clip((np.searchsorted(o, FM.standard(name, x.numpy())) + .5) / 4097, .004, .996))), dtype=torch.float32)), m


def person():
    """Primitive computations a person would write down first (inputs back in their range)"""
    back = lambda x: (3 + 2 / 3 ** .5 * x).unbind(-1)

    def q(f, m):
        v = f(*back(torch.as_tensor(np.random.default_rng(2).uniform(-1.732, 1.732, (4096, m)), dtype=torch.float32)))
        return lambda x: (f(*back(x)) - v.mean()) / v.std()
    P = {"column": (1, lambda a: a), "a + b": (2, lambda a, b: a + b), "a - b": (2, lambda a, b: a - b), "a b": (2, lambda a, b: a.abs().log() + b.abs().log()), "a / b": (2, lambda a, b: a.abs().clamp(min=.1).log() - b.abs().clamp(min=.1).log()),
         "a b^2": (2, lambda a, b: a.abs().clamp(min=.1).log() + 2 * b.abs().clamp(min=.1).log()), "a / b^2": (2, lambda a, b: a.abs().clamp(min=.1).log() - 2 * b.abs().clamp(min=.1).log()), "a b c": (3, lambda *x: sum(v.abs().clamp(min=.1).log() for v in x)),
         "a b / c": (3, lambda a, b, c: a.abs().clamp(min=.1).log() + b.abs().clamp(min=.1).log() - c.abs().clamp(min=.1).log()), "a b / (c d)": (4, lambda a, b, c, d: sum(s * v.abs().clamp(min=.1).log() for s, v in ((1, a), (1, b), (-1, c), (-1, d)))),
         "a sin b": (2, lambda a, b: a * b.sin()), "a cos b": (2, lambda a, b: a * b.cos()), "sin(a b)": (2, lambda a, b: (a * b).sin()), "a^2 + b^2": (2, lambda a, b: a ** 2 + b ** 2), "(a - b)^2": (2, lambda a, b: (a - b) ** 2), "exp(-a b / c)": (3, lambda a, b, c: torch.exp(-a * b / c.abs().clamp(min=.1)))}
    return {n: (q(f, m), m) for n, (m, f) in P.items()}
