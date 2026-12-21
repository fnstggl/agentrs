"""Near-miss evidence from a failed search (next-generation track).

A candidate Grid program that is not demo-consistent can still be informative. Its partial agreement is scored
per demonstration against controls that a trivial program also achieves:

  same in/out shape:  gain   = fraction of the cells the task CHANGES (y != x) that the candidate gets right
                      damage = fraction of the cells the task KEEPS (y == x) that the candidate breaks
                      s      = gain - damage           (identity -> 0; "blank everything" is penalised by damage)
  other shapes:       s = -1 unless the candidate has the output's shape; then agreement on the union of
                      foreground cells of output and candidate (background = the output's most common colour),
                      minus the same score of the best trivial candidate (blank of that shape / tiled input crop)

A candidate's score is the mean over demonstrations and its consistency the minimum: evidence must hold on every
demonstration (cross-demonstration check). Only candidates above the trivial baselines by a margin, and positive on
every demonstration, count. Partial agreement is uncertain evidence, never a verified rule.
"""
from __future__ import annotations

import numpy as np


def _bg(g: np.ndarray) -> int:
    v, c = np.unique(g, return_counts=True)
    return int(v[np.argmax(c)])


def demo_score(x: np.ndarray, y: np.ndarray, c) -> float:
    if not isinstance(c, np.ndarray) or c.ndim != 2 or c.shape != y.shape:
        return -1.0
    if x.shape == y.shape:
        D = y != x
        nd, nk = int(D.sum()), int((~D).sum())
        gain = float((c[D] == y[D]).mean()) if nd else 1.0
        damage = float((c[~D] != y[~D]).mean()) if nk else 0.0
        return gain - damage
    b = _bg(y)
    fg = (y != b) | (c != b)
    if not fg.any():
        return 1.0
    s = float((c[fg] == y[fg]).mean())
    triv = 0.0                                                  # blank grid of the right shape scores 0 here
    return s - triv


def trivial_scores(xs, ys) -> dict:
    """Scores of the trivial candidates every search also generates: identity and a blank (background) grid."""
    out = {}
    ident = [demo_score(x, y, x) for x, y in zip(xs, ys)]
    blank = [demo_score(x, y, np.full(y.shape, _bg(x), dtype=y.dtype)) for x, y in zip(xs, ys)]
    out["identity"] = (float(np.mean(ident)), float(np.min(ident)))
    out["blank"] = (float(np.mean(blank)), float(np.min(blank)))
    return out


class NearMissCollector:
    """Callback for enumerate_programs(observe=...): keeps the best-scoring non-consistent Grid candidates."""

    def __init__(self, demo_in, demo_out, keep: int = 64, margin: float = 0.05, keep_vals: bool = False):
        self.xs, self.ys = list(demo_in), list(demo_out)
        self.keep, self.margin, self.keep_vals = keep, margin, keep_vals
        tr = trivial_scores(self.xs, self.ys)
        self.floor = max(v[0] for v in tr.values())
        self.trivial = tr
        self.items: list = []                                   # (score, consistency, evals, lp, expr)
        self.n_seen = 0
        self._min = -1e9

    def __call__(self, expr, vals, lp, evals):
        self.n_seen += 1
        ss = [demo_score(x, y, v) for x, y, v in zip(self.xs, self.ys, vals)]
        mn = min(ss)
        if mn <= 0.0:
            return
        sc = float(np.mean(ss))
        if sc < self.floor + self.margin or sc <= self._min:
            return
        self.items.append((sc, mn, evals, lp, expr) + ((vals,) if self.keep_vals else ()))
        if len(self.items) > 4 * self.keep:
            self.items.sort(key=lambda r: (-r[0], -r[3]))
            self.items = self.items[:self.keep]
            self._min = self.items[-1][0]

    def best(self, n: int | None = None) -> list:
        it = sorted(self.items, key=lambda r: (-r[0], -r[3]))
        return it[:n or self.keep]
