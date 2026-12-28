"""Practice for an improver that is guaranteed to contain something to win: a working learner with one or two parts replaced by worse programs. The damage is random and measured, the improver sees only the damaged learner.

Why: the survey of self-edits (``terrain``) found no edit of the improver that makes a measurable difference, and the budget curves (``terrain.ceiling``) showed that one of the three practice learners has nothing to win at all. On such problems no improver can look better than another.

``Taste``: what an improver can learn from many such problems: how much a change is worth, from what the present program does, what the new one does and what the inputs of the slot are called.
Fitted on the gains the improver itself measured (every measurement is charged), used as first expectation for a new learner (role ``screen``); measurements on the learner at hand correct it.
"""
from __future__ import annotations

import functools

import numpy as np

from . import graph as G
from . import improve as I
from . import targets as T
from .induce import Proposer
from .rec import rng

K = I.K
LOST = (0.25, 3.0)                                                                           # a damage costs at least and at most so much


class Damaged(T.Target):
    """The slots of ``base`` with a worse start. Deterministic in (base, seed)."""

    def __init__(self, base, seed):
        self.base, self.seed, self.name = T.target(base), int(seed), f"damaged.{base}.{seed}"
        self.slots, self.cost = self.base.slots, self.base.cost
        r, prop = rng("damage", base, int(seed)), Proposer(True)
        good = {k: G.canon(v) for k, v in self.base.start.items()}
        ref = [self.base.score(good, 900000 + b) for b in range(3)]
        best, self.tries = None, 0
        for _ in range(60):
            P = dict(good)
            for s in r.permutation(sorted(good))[: 1 + int(r.random() < 0.3)]:
                q = I.propose(prop, ("fresh", "edit", "join", "number")[int(r.integers(4))], good[s], [], self.slots[s], r)
                if q is not None:
                    P[s] = q
            if P == good:
                continue
            self.tries += 1
            lost = float(np.mean([a - self.base.score(P, 900000 + b) for b, a in enumerate(ref)]))
            if LOST[0] <= lost <= LOST[1]:
                best = P, lost
                break
        if best is None:
            raise ValueError(f"no suitable damage for {self.name}")
        self.start, self.lost = best

    def score(self, P, b, purpose="search"):
        return self.base.score(P, b, purpose)


@functools.lru_cache(maxsize=None)
def damaged(base, seed):
    return Damaged(base, seed)


def ceiling(base="fast", seeds=tuple(range(12)), budgets=(20, 40, 80, 160, 320), style=None, improver="I0"):
    """How much of the damage is repaired with more and more evaluations; on worlds the search did not see."""
    imp, arch = I.load(improver)
    out, lost = {b: [] for b in budgets}, []
    for q in seeds:
        t = damaged(base, q)
        lost.append(t.lost)
        for b in budgets:
            z = I.improve(t, imp, b, ("repair", base, q), archive=arch, style=style)
            out[b].append(I.worth(t.name, z["programs"], ("repair", base, q), 4, "practice end"))
    return {"base": base, "lost": lost, "gain": {str(b): v for b, v in out.items()}}


BASES = ("fast", "ridge", "tracer", "fast", "ridge", "tracer", "training")                     # the healthy ones among them are the practice learners of the first lineages; training costs ten times as much, so it comes less often


def practise(imp, problems, budget=40, tag="p", first=0, every=60, taste=True, mix=False, shuffle=False, bases=BASES):
    """Ordinary learning of an improver on damaged learners: what changes are worth (``taste``) and, if asked, what kinds of changes and building blocks helped (``mix``; hurts with much practice, because the table narrows down what is proposed). ``shuffle`` (control): gains exchanged between rows."""
    imp = I.Improver(imp.roles, imp.table)
    rows, log = list((imp.table.get("taste") or {"rows": ()})["rows"]), []
    for q in range(problems):
        t = damaged(bases[q % len(bases)], 100000 + stable(tag) + first + q)
        z = I.improve(t, imp, budget, ("practise", tag, first + q))
        log.append({"problem": t.name, "lost": round(t.lost, 3), "kept": round(sum(k["gain"] for k in z["kept"]), 3), "tried": z["tried"]})
        if mix:
            pr = Proposer(True)
            pr.count = imp.table["count"]
            for s, p, mv, v, m in z["credit"]:
                if v > 0:
                    pr.credit(p, min(v, 1.0))
            imp.table["count"] = pr.count
            for m in I.MOVES:
                imp.table["moves"][m] = [0.7 * a + 0.3 * b for a, b in zip(imp.table["moves"][m], z["moves"][m])]
        rows += z["rows"]
        if taste and ((q + 1) % every == 0 or q == problems - 1):
            R = rows
            if shuffle:
                p = rng("shuffled taste", tag, q).permutation(len(rows))
                R = [(*r[:5], *rows[i][5:]) for r, i in zip(rows, p)]
            t_ = I.Taste(R)
            t_.fit()
            imp.table["taste"] = {"rows": tuple(R), "hyper": t_.h}
    return imp, {"log": log, "rows": len(rows), "hyper": imp.table.get("taste", {}).get("hyper"), "evaluations": problems * budget}


def stable(tag):
    return I.stable_seed("damage for practice", tag) % 100000


def forecast(rows, train=0.6, seed=0):
    """Can it tell good changes before measuring them? Fit on some learners, predict the gains of others: rank correlation inside a learner, against the shuffled fit."""
    names = sorted({r[0] for r in rows})
    np.random.default_rng(seed).shuffle(names)
    A = set(names[: int(train * len(names))])
    R, Q = [r for r in rows if r[0] in A], [r for r in rows if r[0] not in A]
    out = {}
    for k in ("real", "shuffled"):
        X = R if k == "real" else [(*r[:5], *R[i][5:]) for r, i in zip(R, np.random.default_rng(1).permutation(len(R)))]
        t = I.Taste(X)
        ml = t.fit()
        c, top = [], []
        for n in sorted({q[0] for q in Q}):
            for s in sorted({q[1:3] for q in Q if q[0] == n}, key=str):
                q = [x for x in Q if x[0] == n and x[1:3] == s]
                if len(q) > 3:
                    m, y = t(q, [])[0], np.array([x[5] for x in q])
                    if np.std(m) > 0 and np.std(y) > 0:
                        c.append(np.corrcoef(np.argsort(np.argsort(m)), np.argsort(np.argsort(y)))[0, 1])
                    top.append(y[int(np.argmax(m))] - y.mean())
        out[k] = {"rank correlation": float(np.mean(c)), "se": float(np.std(c) / np.sqrt(len(c))), "learner slots": len(c), "first choice above the average": float(np.mean(top)), "hyper": t.h, "likelihood": ml[0]}
    return out


def exam(improvers, bases=("fast", "ridge", "tracer"), problems=12, budget=40, first=500000, n=4, tag="exam", undamaged=False, purpose="final"):
    """Every improver on the same problems with the same evaluations; what each made is measured on worlds no search saw. improvers: {name: tag or (roles, table, archive)}."""
    imps = {k: I.load(v) if isinstance(v, str) else (I.Improver(v[0], v[1]), v[2]) for k, v in improvers.items()}
    rows = []
    for b in bases:
        for q in range(problems):
            t = T.target(b) if undamaged else damaged(b, first + q)
            e = {}
            for k, (imp, arch) in imps.items():
                z = I.improve(t, imp, budget, (tag, b, q), archive=arch)
                e[k] = {"gain": I.worth(t.name, z["programs"], (tag, b, q), n, purpose), "tried": z["tried"], "kept": len(z["kept"]), "programs": {s: G.show(p) for s, p in z["programs"].items()}}
            rows.append({"base": b, "problem": q, "lost": getattr(t, "lost", 0.0), "arms": e})
    return {"rows": rows, "budget": budget, "undamaged": undamaged}


def discover(target="tuned", rounds=10, budget=80, seed=0, learn=True, style=None, improver="I0", n=8, check=6):
    """A longer search on one learner: rounds that start from the best program so far; what changes are worth is learned across the rounds (``learn``). After every round its result is compared with the best on fresh
    practice measurements, which are charged. Same evaluations for every arm. Result in the form of ``improve.trial``, so that ``rules`` can race what was found."""
    imp, arch = I.load(improver)
    t = T.target(target)
    best, rows, log = {k: G.canon(v) for k, v in t.start.items()}, list((imp.table.get("taste") or {"rows": ()})["rows"]), []
    spent = tried = 0
    for k in range(rounds):
        z = I.improve(t, imp, budget, ("discover", target, seed, k), archive=arch, start=best, style=style)
        d = np.concatenate([np.asarray(t.score(z["programs"], I.stable_seed("check", seed, k, b) % 100000 + 300000)) - np.asarray(t.score(best, I.stable_seed("check", seed, k, b) % 100000 + 300000)) for b in range(check)]) if z["programs"] != best else np.zeros(2)
        up = float(d.mean() - d.std(ddof=1) / np.sqrt(len(d)))
        spent, tried = spent + z["spent"] + (2 * check if z["programs"] != best else 0), tried + z["tried"]
        log.append({"round": k, "found": {s: G.show(p) for s, p in z["programs"].items()}, "checked": round(float(d.mean()), 3), "taken": up > 0})
        if up > 0:
            best = z["programs"]
        rows += z["rows"]
        if learn and not style:
            t_ = I.Taste(rows)
            t_.fit()
            imp.table["taste"] = {"rows": tuple(rows), "hyper": t_.h}
    return {"target": target, "improver": improver, "budget": rounds * budget, "log": log, "rows": [{"rep": seed, "gain": I.worth(target, best, ("discover", seed), n, "final"), "spent": spent, "tried": tried, "kept": [], "programs": {s: G.show(p) for s, p in best.items()}, "raw": best}]}
