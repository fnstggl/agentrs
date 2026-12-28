"""The same problem seen in other axes (review R000032/F78). The rows are brought into the coordinates of the first eight rows as always; then the continuous inputs that vary there are turned by a random
rotation (``rotated``), or the same inputs change places (``permuted``, the placebo), or nothing happens (``original``). Support rows, judging rows and labels stay the same.

Every learner gets rows that are already in these coordinates, with a transform that does nothing: the comparison is about axes and not about scales."""
import numpy as np

from ..investigation import episodes as E
from . import coords as CO

VIEWS = ("original", "permuted", "rotated")


def turn(X8, mu, sd, kind, key):
    """-> matrix [d, d] for rows in the coordinates (mu, sd), fixed by the first eight rows and ``key`` alone"""
    d = X8.shape[1]
    live = [j for j in range(d) if sd[j] > 0 and len(np.unique(X8[np.isfinite(X8[:, j]), j])) >= 6]
    Q, r = np.eye(d), np.random.default_rng(key)
    if kind == "original" or len(live) < 2:
        return Q, len(live)
    if kind == "permuted":
        R = np.eye(len(live))[r.permutation(len(live))]
    else:
        q, t = np.linalg.qr(r.normal(size=(len(live), len(live))))
        R = q * np.sign(np.diag(t))
    Q[np.ix_(live, live)] = R
    return Q, len(live)


class View:
    """A host whose raw rows are the turned coordinates. ``original`` differs from the plain host only by having been scaled before."""

    def __init__(self, host, kind):
        self.host, self.view = host, kind
        for a in ("kind", "salt", "pool", "B", "k", "d", "source", "query", "repeats", "judge", "judge_each"):
            setattr(self, a, getattr(host, a))
        self.T = {}

    def _see(self, i, X):
        if i not in self.T:
            X8 = np.stack([x for _, x, _ in self.host.rows(i, 8)])
            mu, sd = CO.fit(X8)
            self.T[i] = (mu, sd, *turn(X8, mu, sd, self.view, [11, self.host.salt, i]))
        mu, sd, Q, _ = self.T[i]
        return CO.apply(X, mu, sd, E.D)[:, :len(mu)].astype(float) @ Q

    def turned(self, i):
        self._see(i, self.host.rows(i, 8)[0][1][None])
        return self.T[i][3]

    def rows(self, i, n):
        R = self.host.rows(i, n)
        return [(j, x, y) for (j, _, y), x in zip(R, self._see(i, np.stack([x for _, x, _ in R])))]

    def questions(self, i):
        q, xs = self.host.questions(i)
        return q, list(self._see(i, np.stack(xs)))
