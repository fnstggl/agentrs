"""Which task to work on next? The ladder experiment gives its improver one level after the other, in the right order (PREREG_LADDER.md names this as a limit). Here all tasks lie in one
pool from the start and nobody says which can be solved now: a task of level 3 is hopeless until enough of level 2 has been discovered, and some tasks stay hopeless for ever (pure noise, or
a deep mechanism whose parts occur nowhere else). An attempt is one search with the tools at hand; attempts are what is limited. What is found goes into the memory at once.

Orders:
  shuffled   again and again through all tasks in random order
  unsolved   random among those not solved by the learner's own measure
  news       unsolved ones for which most tools have changed since the last attempt, then those tried least (a failed search with the same tools fails again)
  pilot      a cheap trial first: every tool once on every unsolved task, no pairs; then those where the trial promises most among the ones with news
  learned    linear model of what an attempt will bring, learned from the attempts of this life (Thompson sampling); ``prior``: starts with what earlier lives have taught
  level      privileged: is told the level, works on the lowest one with something left to find
  no memory  order ``unsolved``, but random tools instead of discoveries"""
from __future__ import annotations

import numpy as np

from . import builder as U
from . import ladder as L
from . import memory as Y
from . import sources as S

D = U.D
SOLVED = 0.7                                                                                 # own leave-one-out error fell to less than half


def pool(seed, W, each=24, noise=16, foreign=16, n=128):
    """-> (World of all tasks in random order, level of every task; 0 = hopeless). Known to the examiner only."""
    alien, kind = L.ladder(seed + 7000), []
    if alien is None:
        raise RuntimeError(f"seed {seed}: no second ladder")
    kinds = [g + 1 for g in range(len(W)) for _ in range(each)] + [0] * noise + [-1] * foreign
    kinds = [kinds[i] for i in S.rng("agenda", seed).permutation(len(kinds))]
    it = iter(kinds)

    def f(r, X, sp):
        k = next(it)
        kind.append(k)
        if k == 0:
            return 0 * X[0], []
        mechs = alien[-1] if k == -1 else W[k - 1]
        i = int(r.integers(len(mechs)))
        return U.apply(mechs[i], [X[j] for j in r.permutation(D)[:2]], sp.ntr) * r.choice([-1, 1]) * r.uniform(0.8, 1.2), [i]
    return U.World(("agenda", seed), len(kinds), n, noise=0.2, funcs=f), np.array(kind)


def trial(w, tools, ix):
    """The cheap look: best promise of a single use of each tool. -> [len(ix), tools]"""
    out, q = np.zeros((len(ix), max(1, len(tools)))), w.clone(ix)
    if tools:
        q.library, q.reach = list(tools), False
        P, C = q.candidates()
        s, k = q.promise(P, C), P[:, 1] - len(U.OPS)
        good = k >= 0
        np.maximum.at(out, (P[good, 0], k[good]), s[good])
    return out, q.cost["candidates"]


class Linear:
    """Bayesian linear regression; a drawn set of weights decides (Thompson sampling)."""

    def __init__(self, k, prior=None):
        self.A, self.b = (np.eye(k), np.zeros(k)) if prior is None else (prior[0].copy(), prior[1].copy())

    def seen(self, X, y, noise=0.3):
        self.A += X.T @ X / noise ** 2
        self.b += X.T @ y / noise ** 2

    def draw(self, r):
        V = np.linalg.inv(self.A)
        return r.multivariate_normal(V @ self.b, (V + V.T) / 2)


NAMES = ("one", "never tried", "tries", "news", "news and tried", "own error", "last progress", "trial", "trial of news", "recent success", "recent success of first tries")


def live(seed, order, W=None, rounds=40, size=8, hand=12, prior=None, each=24, stop=None):
    """One life with one pool. -> record: found per level after every round, tasks attempted, candidates."""
    W = W or L.ladder(seed)
    w, kind = pool(seed, W, each)
    r, store, B = S.rng("agenda life", seed, order), Y.Memory(), w.B
    start, best = w.loo.copy(), w.loo.copy()
    tries, last, at, solved = np.zeros(B, int), np.zeros(B), [frozenset()] * B, np.zeros(B, bool)
    model, cost, rec, line, recent = Linear(len(NAMES), prior), 0, [], [], []
    for k in range(rounds):
        tools = L.chance((seed, "agenda", k), hand + 2) if order == "no memory" else store.library(hand)
        have = frozenset(map(str, tools))
        news = np.array([len(have - a) for a in at])
        free = np.flatnonzero(~solved)
        X = None
        if order == "shuffled":
            line = line if len(line) >= size else line + r.permutation(B).tolist()
            ix, line = np.array(line[:size]), line[size:]
        elif order in ("unsolved", "no memory"):
            ix = r.permutation(free)[:size]
        elif order == "news":
            ix = free[np.lexsort((r.random(len(free)), tries[free], -news[free]))][:size]
        elif order == "level":
            left = [g + 1 for g in range(len(W)) if L.found(store, W[g], hand) < len(W[g])] or [len(W)]
            c = next((c for c in (free[(kind[free] == g) & ((news[free] > 0) | (tries[free] == 0))] for g in left) if len(c)), free)
            ix = c[np.lexsort((r.random(len(c)), tries[c]))][:size]
        else:
            T, c = trial(w, tools, free)
            cost += c
            new = np.array([[str(t) not in at[i] for t in tools] or [False] for i in free])
            top, fresh = T.max(1), np.where(new, T, 0).max(1)
            if order == "pilot":
                ix = free[np.lexsort((r.random(len(free)), tries[free], -np.round(fresh, 2), (news[free] == 0) & (tries[free] > 0)))][:size]
            else:
                a, b = [np.mean([p for p, first in recent[-24:] if first or not q] or [0.5]) for q in (0, 1)]
                X = np.stack([np.ones(len(free)), tries[free] == 0, np.log1p(tries[free]), news[free] / hand, (news[free] / hand) * (tries[free] > 0), np.log(best[free]), last[free], np.minimum(top, 3), np.minimum(fresh, 3),
                              np.full(len(free), a), np.full(len(free), b) * (tries[free] == 0)], 1).astype(float)
                ix = free[np.argsort(-(X @ model.draw(r)), kind="stable")][:size]
        if not len(ix):
            break
        q = w.clone(ix)
        L.search(q, tools)
        gain = np.log(best[ix]) - np.log(q.loo)                                              # the learner's own measure: how much less error than before this attempt
        for a, i in enumerate(ix):
            for j in range(D, q.m[a]):
                t = Y.strip(q.trees[a][j])[0]
                if U.size(t)[1] >= 2 and U.size(t)[0] <= 2:
                    v = Y.worth(q, a, j)
                    if v > 0.1:
                        store.add(t, v, int(i))
            recent.append((float(gain[a] > SOLVED), bool(tries[i] == 0)))
            at[i] = have
        if X is not None:
            model.seen(X[np.searchsorted(free, ix)], np.clip(gain, 0, 3))
        tries[ix] += 1
        last[ix], best[ix] = np.clip(gain, 0, 3), np.minimum(best[ix], q.loo)
        solved[ix] |= np.log(start[ix] / best[ix]) > SOLVED
        cost += q.cost["candidates"]
        rec.append({"found": [L.found(store, m, 99) for m in W], "kinds": kind[ix].tolist(), "solved": int(solved.sum()), "candidates": cost})
        if stop and stop(rec):
            break
    return {"order": order, "rounds": rec, "kinds": kind.tolist(), "solved": solved.tolist(), "tries": tries.tolist(), "store": [str(t) for t in store.library(99)], "hand": [str(t) for t in store.library(20)]}, (model.A, model.b)


def curve(rec, rounds):
    """Mechanisms found (all levels) after 0, 1, .. rounds."""
    c = [0] + [sum(q["found"]) for q in rec["rounds"]]
    return np.array(c + [c[-1]] * (rounds + 1 - len(c)))
