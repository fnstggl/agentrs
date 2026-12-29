"""Rank the expected reduction in deployment loss from funding three more observations.
No task index, hidden graph, judge data or future answer enters any decision.
"""
from dataclasses import dataclass
import numpy as np


def features(view):
    a = np.asarray(view, dtype=float)
    if a.shape != (4, 5) or not np.isfinite(a).all():
        raise ValueError('need four visible forecast packets')
    one, avg, err, nxt, mu = a.T
    # err is winner forecast minus the answer on purchase one.
    response = one - err
    base = np.stack([abs(err), abs(avg-response), abs(one-avg), abs(nxt-mu),
                     abs(avg), abs(mu), abs(response), abs(nxt-avg)], 1)
    return np.log1p(10*base)


def ranking(scores, tie):
    s = np.asarray(scores, dtype=float)
    if s.shape != (4,) or not np.isfinite(s).all() or sorted(tie) != list(range(4)):
        raise ValueError('invalid scores or tie key')
    return np.argsort(np.lexsort((tie, -s))) < 2


@dataclass(frozen=True)
class Allocator:
    coefficients: tuple

    @staticmethod
    def train(views, gains, penalty):
        x = np.stack([features(v) for v in views])
        y = np.asarray(gains, dtype=float)
        if y.shape != x.shape[:2] or not np.isfinite(y).all() or penalty <= 0:
            raise ValueError('bad training cases')
        # Center within a history. Only comparisons across its four recipients matter.
        z = (x-x.mean(1, keepdims=True)).reshape(-1, x.shape[-1])
        d = (y-y.mean(1, keepdims=True)).reshape(-1)
        w = np.linalg.solve(z.T @ z + penalty*np.eye(z.shape[1]), z.T @ d)
        return Allocator(tuple(map(float, w)))

    def scores(self, view):
        return features(view) @ np.asarray(self.coefficients)

    def decide(self, view, tie):
        return ranking(self.scores(view), tie)


def heuristics(view):
    x = features(view)
    return dict(surprise=x[:,0], mean_error=x[:,1], initial_split=x[:,2],
                next_split=x[:,3], next_size=x[:,5], total=x[:,:4].sum(1))
