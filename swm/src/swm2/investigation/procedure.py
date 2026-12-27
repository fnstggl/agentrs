"""An improver that changes its own procedure (EXECUTION_PRIORITIES 1 to 3), small enough for exact controls.

A procedure is what a learner does with experience: how it searches, when it believes a hypothesis, how many of its discoveries it keeps at hand, what it stores. (How far an edit goes
is fixed: inside one life it has no effect, so selection could not act on it; found by the second verification, VERIFICATION.md V2.) One generation: the improver makes edited copies of itself, lets every copy live through a small world of its own
(two stages of experience, then new tasks) and keeps the one whose solutions hold best on rows it kept back. The survivor makes the next edits.

  recursive   as described: generation g + 1 is edited by, and starts from, generation g
  frozen      the same number of copies on the same worlds, but all of them are edits of the first procedure made by the first procedure; the best so far counts. The honest rival:
              search without accumulation at equal computation
  drift       a random copy survives: change without selection
  learned     like recursive, but which edits are tried is decided by what earlier edits of this lineage have brought (``Experience``): it learns from the outcomes of its own changes
  carried     the same, with the recorded outcomes of earlier lineages, which lived in other worlds
  heir        random edits like recursive, but it starts from the procedure the last earlier life ended with: inheriting the result without knowing what brought it
  misled      carried, with the outcomes of the earlier lineages exchanged among the copies of each generation: experience without meaning

Provenance: the settings and their ranges are written by Claude; only the choice among them comes from the learner. "Improves itself" here never means "wrote new code"."""
from __future__ import annotations

import numpy as np

from . import builder as U
from . import doubt as Q
from . import ladder as L
from . import memory as Y
from . import sources as S

START = dict(null=False, single=0.1, pair=0.1, excess=0.05, turns=3, tools=12, worth=0.1, support=2)      # the procedure of the ladder experiment
RANGE = dict(single=(0.01, 1.5), pair=(0.01, 1.5), excess=(0.0, 0.5), turns=(1, 4), tools=(2, 24), worth=(0.02, 0.8), support=(1, 3))
WHOLE = ("turns", "tools", "support")


def edit(p, r):
    """A copy with one setting changed: a factor of e (standard deviation) for numbers."""
    k = str(r.choice(list(START)))
    if k == "null":
        return {**p, k: not p[k]}
    lo, hi = RANGE[k]
    v = np.exp(np.log(max(p[k], 0.02)) + r.normal())
    if k in WHOLE:
        v = round(v)
        v = p[k] + int(r.choice([-1, 1])) if v == p[k] else v
    return {**p, k: type(START[k])(min(max(v, lo), hi))}


def rule(p):
    return (Q.null(p["excess"]), 19) if p["null"] else (Q.fixed(p["single"], p["pair"]), 1)


def discover(p, W, key, count=12, stages=2, n=128):
    """Stages of experience with this procedure: -> (memory, candidates looked at)"""
    store, tools, cost = Y.Memory(), [], 0
    f, K = rule(p)
    for g in range(stages):
        for s in range(0, count, 6):
            w = L.world(("live", *key, g, s), 6, n, W[g], share=0.75)
            Q.grow(w, tools, f, p["turns"], K, ("live", *key, g, s))
            for i in range(w.B):
                for j in range(U.D, w.m[i]):
                    t = Y.strip(w.trees[i][j])[0]
                    if U.size(t)[1] >= 2 and U.size(t)[0] <= 2:
                        v = Y.worth(w, i, j)
                        if v > p["worth"]:
                            store.add(t, v, store.log["tasks"] + i)
            store.log["tasks"] += w.B
            cost += w.cost["candidates"]
        tools = store.library(p["tools"], p["support"])
    return store, cost


def solve(p, tools, w, key):
    f, K = rule(p)
    return Q.grow(w, tools, f, p["turns"], K, key)


def live(p, seed, each=6, n=48, back=80):
    """One small world of practice. Score: log loss on the rows the learner kept back, new tasks of levels 1 to 3 (level 3 was never met: it needs what level 2 taught)."""
    W = L.ladder(seed, levels=3)
    store, cost = discover(p, W, (seed,))
    tools, G = store.library(p["tools"], p["support"]), []
    for g in range(3):
        w = L.world(("new", seed, g), each, n, W[g])
        w.Z, w.y = w.Z[..., :n + back], w.y[:, :n + back]
        w.fit()
        G += solve(p, tools, w, ("new", seed, g)).tolist()
        cost += w.cost["candidates"]
    return float(np.mean(np.clip(G, -4, 2))), cost


def several(p, r):
    """One to three edits in a row; the result differs from ``p``."""
    while True:
        q = p
        for _ in range(int(r.integers(1, 4))):
            q = edit(q, r)
        if q != p:
            return q


def where(p):
    """A procedure as a point: every setting on its own scale between 0 and 1."""
    f = lambda k: float(p[k]) if k == "null" else np.log(max(p[k], 0.02) / max(RANGE[k][0], 0.02)) / np.log(RANGE[k][1] / max(RANGE[k][0], 0.02))
    return np.array([f(k) for k in START])


class Experience:
    """What changes of a procedure have brought: pairs (parent, copy, score of the copy minus score of the parent in the same world). A Gaussian process over procedures, seen only through
    such differences; how smooth and how noisy the world is, is chosen by the likelihood of the recorded outcomes. ``draw`` picks edits by Thompson sampling. A known method (Bayesian
    optimisation with paired comparisons), put in by Claude; what it knows comes from the learner's own trials."""

    def __init__(self, past=()):
        self.rows = [tuple(map(np.asarray, (a, b))) + (float(y),) for a, b, y in past]

    def add(self, parent, copies, scores):
        self.rows += [(where(parent), where(q), float(s - scores[0])) for q, s in zip(copies[1:], scores[1:])]

    @staticmethod
    def cov(A, B, l, v):
        """Covariance of differences f(a1) - f(a0) and f(b1) - f(b0)."""
        k = lambda x, y: v * np.exp(-((x[:, None] - y[None]) ** 2).sum(-1) / (2 * l * l))
        return k(A[1], B[1]) - k(A[1], B[0]) - k(A[0], B[1]) + k(A[0], B[0])

    def fit(self):
        P, y = tuple(np.stack([q[i] for q in self.rows]) for i in (0, 1)), np.clip([q[2] for q in self.rows], -2, 2)
        best = None
        for l in (0.3, 0.6, 1.2, 2.4):
            for v in (0.05, 0.2, 0.8):
                for s in (0.05, 0.1, 0.2, 0.4):
                    K = self.cov(P, P, l, v) + s * s * np.eye(len(y))
                    a = np.linalg.solve(K, y)
                    e = float(y @ a + np.linalg.slogdet(K)[1])
                    if best is None or e < best[0]:
                        best = (e, l, v, K, a)
        return P, best

    def draw(self, parent, pool, count, r):
        """The ``count`` most promising different edits out of ``pool``; every pick follows one sample of what the world may be like."""
        if not self.rows:
            return pool[:count]
        P, (_, l, v, K, a) = self.fit()
        X = np.stack([where(q) for q in pool])
        Q = (np.repeat(where(parent)[None], len(X), 0), X)
        c = self.cov(Q, P, l, v)
        m, V = c @ a, self.cov(Q, Q, l, v) - c @ np.linalg.solve(K, c.T)
        got = []
        for f in r.multivariate_normal(m, (V + V.T) / 2 + 1e-9 * np.eye(len(m)), 20 * count, method="eigh"):
            i = int(np.argmin(f))
            if i not in got and f[i] < 0:
                got.append(i)
            if len(got) == count:
                break
        got += [i for i in range(len(pool)) if i not in got][:count - len(got)]
        return [pool[i] for i in got]


def history(records):
    """Outcomes of finished lineages as experience for later ones: [(parent, copy, difference)], one block per generation."""
    out = []
    for L in records:
        for a, b in zip(L, L[1:]):
            C = [{**a["procedure"], **q} for q in b["tried"]]
            e = Experience()
            e.add(C[0], C, b["scores"])
            out.append([(x.tolist(), y.tolist(), s) for x, y, s in e.rows])
    return out


def generations(kind, seed, gens=3, copies=6, live=live, past=(), start=None, match=None):
    """-> [{procedure, scores, candidates}] for I0 .. I_gens (``start``: another first procedure than START, for the heir). Every generation practises in one new world; parent and copies live through the same one. ``past``: see ``history``.
    ``match``: candidates per generation; whoever has looked at fewer tries further copies until equal (the rivals ``frozen`` and ``drift``). ``fooled``: learns from its own outcomes, but
    they are exchanged among the copies of every generation before it remembers them (choosing the survivor still uses the true ones)."""
    r, p = S.rng("procedure", kind if kind == "drift" else "edits", seed), dict(start or START)
    out = [{"procedure": dict(p), "candidates": 0}]
    pool, rows = [], []                                                                      # frozen: everything tried so far, with its scores
    for block in past if kind in ("carried", "misled") else ():
        o = S.rng("misled", seed, len(rows)).permutation(len(block)) if kind == "misled" else range(len(block))
        rows += [(a, b, block[j][2]) for (a, b, _), j in zip(block, o)]
    know = Experience(rows)
    for g in range(gens):
        maker = p if kind != "frozen" else START
        E = [several(maker, r) for _ in range(100 if kind in ("learned", "carried", "misled", "fooled") else copies)]
        C = [dict(p)] + (know.draw(p, E, copies, r) if len(E) > copies else E)
        s, c = map(list, zip(*[live(q, 3000 + 10 * seed + g) for q in C]))
        while match and sum(c) < match[g]:
            C.append(several(maker, r))
            a, b = live(C[-1], 3000 + 10 * seed + g)
            s.append(a), c.append(b)
        if kind == "drift":
            k = 1 + int(r.integers(len(C) - 1))
        else:
            k = int(np.argmin(s))
        pool.append([round(float(v), 4) for v in s])
        know.add(p, C, s if kind != "fooled" else [s[0], *[s[1 + j] for j in S.rng("fooled", seed, g).permutation(len(s) - 1)]])
        p = dict(C[k])
        out.append({"procedure": dict(p), "scores": pool[-1], "chosen": k, "candidates": int(sum(c)), "tried": [{a: b for a, b in q.items() if b != C[0][a]} for q in C]})
    return out
