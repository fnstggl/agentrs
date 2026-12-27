"""An improver that changes its own procedure (EXECUTION_PRIORITIES 1 to 3), small enough for exact controls.

A procedure is what a learner does with experience: how it searches, when it believes a hypothesis, how many of its discoveries it keeps at hand, what it stores, and how it changes
itself (``wild``: how many settings one edit touches, ``bold``: how far). One generation: the improver makes edited copies of itself, lets every copy live through a small world of its own
(two stages of experience, then new tasks) and keeps the one whose solutions hold best on rows it kept back. The survivor makes the next edits.

  recursive   as described: generation g + 1 is edited by, and starts from, generation g
  frozen      the same number of copies on the same worlds, but all of them are edits of the first procedure made by the first procedure; the best so far counts. The honest rival:
              search without recursion at equal computation
  drift       a random copy survives: change without selection

Provenance: the settings and their ranges are written by Claude; only the choice among them comes from the learner. "Improves itself" here never means "wrote new code"."""
from __future__ import annotations

import numpy as np

from . import builder as U
from . import doubt as Q
from . import ladder as L
from . import memory as Y
from . import sources as S

START = dict(null=False, single=0.1, pair=0.1, excess=0.05, turns=3, tools=12, worth=0.1, support=2, wild=1, bold=1.0)      # the procedure of the ladder experiment
RANGE = dict(single=(0.01, 1.5), pair=(0.01, 1.5), excess=(0.0, 0.5), turns=(1, 4), tools=(2, 24), worth=(0.02, 0.8), support=(1, 3), wild=(1, 4), bold=(0.3, 2.5))
WHOLE = ("turns", "tools", "support", "wild")


def edit(p, r):
    """A copy of the procedure edited by itself."""
    q = dict(p)
    for k in r.permutation(list(START))[:p["wild"]]:
        k = str(k)
        if k == "null":
            q[k] = not p[k]
            continue
        lo, hi = RANGE[k]
        v = np.exp(np.log(max(p[k], 0.02)) + p["bold"] * r.normal())
        if k in WHOLE:
            v = round(v)
            v = p[k] + int(r.choice([-1, 1])) if v == p[k] else v
        q[k] = type(START[k])(min(max(v, lo), hi))
    return q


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


def generations(kind, seed, gens=3, copies=6, live=live):
    """-> [{procedure, scores, candidates}] for I0 .. I_gens. Every generation practises in one new world; parent and copies live through the same one."""
    r, p, out = S.rng("procedure", kind if kind == "drift" else "edits", seed), dict(START), [{"procedure": dict(START), "candidates": 0}]
    pool = []                                                                                # frozen: everything tried so far, with its scores
    for g in range(gens):
        maker = p if kind != "frozen" else START
        C = [dict(p)] + [edit(maker, r) for _ in range(copies)]
        s, c = zip(*[live(q, 3000 + 10 * seed + g) for q in C])
        if kind == "drift":
            k = 1 + int(r.integers(copies))
        else:
            k = int(np.argmin(s))
        pool.append([round(float(v), 4) for v in s])
        p = dict(C[k])
        out.append({"procedure": dict(p), "scores": pool[-1], "chosen": k, "candidates": int(sum(c)), "tried": [{a: b for a, b in q.items() if b != C[0][a]} for q in C]})
    return out
