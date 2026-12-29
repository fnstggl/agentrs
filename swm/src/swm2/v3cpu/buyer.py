"""Which rows are worth their labels? (R000066/F114; results/swm3/v3cpu/DESIGN_FORK.md). An ordinary buyer with one belief over the binding of a law and the units of the sensors.
  Belief    the bindings (one view of the inputs each) times draws of zero and scale of the columns in use, weighed by the labels opened so far (unitbelief.posterior)
  pick      a lot out of the open rows: by chance (the order of the offers), by disagreement (what the hypotheses disagree about most), or by worth (what the joint labels of the lot say about the labels of the public questions)
Units come from all visible inputs, bought or not, so that no policy has better calibration than another; what the labels say about the units is part of the reply."""
import copy

import numpy as np

from . import unitbelief as UB

KINDS = ("chance", "disagree", "worth")


class Belief:
    """``views``: one function a binding, rows in visible units -> quantities of ``law``; ``X``: all visible rows and then the questions, in units of the first ``n``"""

    def __init__(self, views, law, X, n, cols, draws=128):
        self.views, self.law, self.X, self.n, self.cols, self.draws = views, law, X, n, list(cols), draws

    def told(self, rows, y, seed=0):
        """After the labels ``y`` of ``rows`` -> self with draws and log evidence for every binding"""
        rows = [int(i) for i in rows]
        self.S, e = [], []
        for v in self.views:
            s, l = UB.posterior(v, self.law, self.X[rows], y, self.n, self.cols, draws=self.draws, seed=seed)
            self.S.append(s), e.append(l)
        self.w = np.exp(np.array(e) - np.logaddexp.reduce(e))
        return self

    def says(self, rows, most=48):
        """What every hypothesis says -> probabilities [hypotheses, rows, k], shares [hypotheses]"""
        P, w = [], []
        for v, s, a in zip(self.views, self.S, self.w):
            s = s[np.linspace(0, len(s) - 1, min(most, len(s))).astype(int)]
            Z = np.repeat(self.X[None, rows].astype(float), len(s), 0)
            Z[..., self.cols] = (Z[..., self.cols] - s[:, None, :, 0]) * np.exp(-s[:, None, :, 1])
            P.append(np.exp(self.law(v(Z.reshape(-1, Z.shape[-1])).reshape(len(s), len(rows), -1))))
            w.append(np.full(len(s), a / len(s)))
        return np.concatenate(P), np.concatenate(w)

    def forecast(self, rows, only=None):
        """Mixture over the bindings, or one of them -> [rows, k]"""
        p = [UB.averaged(v, self.law, self.X[rows], s, self.cols) for v, s in zip(self.views, self.S)]
        return p[only] if only is not None else sum(a * q for a, q in zip(self.w, p))


def entropy(p, axis=-1):
    return -(p * np.log(np.maximum(p, 1e-12))).sum(axis)


def worth(P, w, A, lot):
    """P [hypotheses, open rows, k] and A [hypotheses, questions, k]: a lot built row by row, each time the row whose label, together with those already in the lot, says most about the labels of the questions (mean mutual information;
    all joint labels of the lot, nothing is opened) -> places in the open rows"""
    H, M, k = P.shape
    a, joint, got = A.reshape(H, -1), w[None], []                                            # joint [outcomes so far, hypotheses]: probability of outcome and hypothesis
    for _ in range(lot):
        best = None
        for j in range(M):
            if j in got:
                continue
            q = (joint[:, None] * P[:, j].T[None]).reshape(-1, H)                            # [outcomes x k, hypotheses]
            both = q @ a
            alone = q.sum(1, keepdims=True) * (w @ a)[None]
            v = float((both * np.log(np.maximum(both, 1e-14) / np.maximum(alone, 1e-14))).sum())
            if best is None or v > best[0]:
                best = (v, j, q)
        got.append(best[1])
        joint = best[2]
    return got


def disagree(P, w, lot):
    """The same with the information about the hypotheses themselves: where they contradict each other most, given what the lot already says"""
    H, M, k = P.shape
    joint, got = w[None], []
    for _ in range(lot):
        best = None
        for j in range(M):
            if j in got:
                continue
            q = (joint[:, None] * P[:, j].T[None]).reshape(-1, H)
            v = float(entropy(q.sum(1), 0) - (w * entropy(P[:, j])).sum())
            if best is None or v > best[0]:
                best = (v, j, q)
        got.append(best[1])
        joint = best[2]
    return got


def pick(belief, kind, open_, asked, lot=4):
    """-> rows of the lot, out of ``open_`` (numbers of rows, in the order of the offer)"""
    if kind == "chance":
        return list(open_[:lot])
    P, w = belief.says(list(open_))
    at = worth(P, w, belief.says(list(asked))[0], lot) if kind == "worth" else disagree(P, w, lot)
    return [open_[j] for j in at]


class Open:
    """The same buyer when the list of what may have changed is long (every pair of columns for either quantity): importance sampling over all changes at once, sequential Monte Carlo only for the likeliest at the end.
    ``views``: one a change, ``prior``: shares, ``uses``: columns every change needs, ``d``: columns with units in question"""

    def __init__(self, views, prior, law, X, n, uses, d, draws=48, best=8, seed=0):
        self.views, self.prior, self.law, self.X, self.n, self.uses, self.best = views, np.log(prior), law, X, n, [sorted(u) for u in uses], best
        r = self.r = np.random.default_rng(seed)
        self.s = r.normal(size=(draws, d, 2)) * np.array([1 / np.sqrt(n), 1 / np.sqrt(2 * (n - 1))])
        Z = self._in_units(np.arange(draws), np.arange(n)).reshape(-1, X.shape[1])
        self.lp = np.stack([law(v(Z)).reshape(draws, n, -1).astype(np.float32) for v in views])       # [changes, draws, visible rows, k]

    def other(self, prior):
        """The same forecasts under another prior"""
        o = copy.copy(self)
        o.prior = np.log(np.asarray(prior) / np.sum(prior))
        return o

    def _in_units(self, draw, rows):
        d, s = self.s.shape[1], self.s[draw]
        Z = np.repeat(self.X[None, rows].astype(float), len(s), 0)
        Z[..., :d] = (Z[..., :d] - s[:, None, :, 0]) * np.exp(-s[:, None, :, 1])
        return Z

    def told(self, rows, y, seed=0):
        rows, y = np.asarray(rows, int), np.asarray(y, int)
        e = np.take_along_axis(self.lp[:, :, rows], y[None, None, :, None], 3)[..., 0].sum(2) + self.prior[:, None] if len(rows) else np.repeat(self.prior[:, None], self.lp.shape[1], 1)
        w = np.exp(e - np.logaddexp.reduce(e.ravel()))
        self.w, self.each, self.rows, self.y = w.sum(1) / w.sum(), w / w.sum(), rows, y
        return self

    def says(self, rows, most=192):
        """Changes and units drawn together from the belief -> probabilities [drawn, rows, k], even shares"""
        r = np.random.default_rng(len(self.rows))
        at = r.choice(self.each.size, most, p=self.each.ravel())
        h, s = np.unravel_index(at, self.each.shape)
        if max(rows) < self.n:
            return np.exp(self.lp[h, s][:, list(rows)].astype(float)), np.full(most, 1 / most)
        out = np.zeros((most, len(rows), self.lp.shape[3]))
        for j in np.unique(h):
            i = np.flatnonzero(h == j)
            out[i] = np.exp(self.law(self.views[j](self._in_units(s[i], list(rows)).reshape(-1, self.X.shape[1])))).reshape(len(i), len(rows), -1)
        return out, np.full(most, 1 / most)

    def settle(self):
        """Sequential Monte Carlo for the likeliest changes: exact shares among them -> (numbers of the changes, shares, draws)"""
        top = np.argsort(-self.w, kind="stable")[:self.best]
        got = [UB.posterior(self.views[j], self.law, self.X[self.rows], self.y, self.n, self.uses[j], draws=64) for j in top]
        e = np.array([l for _, l in got]) + self.prior[top]
        return top, np.exp(e - np.logaddexp.reduce(e)), [s for s, _ in got]

    def forecast(self, rows, settled=None):
        top, w, S = settled or self.settle()
        return sum(a * UB.averaged(self.views[j], self.law, self.X[rows], s, self.uses[j], most=24) for j, a, s in zip(top, w, S) if a > 1e-3)
