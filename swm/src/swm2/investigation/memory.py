"""Persistent memory of computations that the learner found itself, and the worlds that test whether it is reused in new combinations (EXECUTION_PRIORITIES section 8).

Experience: tasks with ONE hidden mechanism each (arguments, sign, size and noise differ), mixed with tasks that hold none of them. The learner solves every task by growing a
program, keeps the parts whose removal makes its own leave-one-out error worse, strips the argument names, and merges computations that BEHAVE alike on fixed probe rows. What
helped in at least two tasks is offered later as one step. The mechanisms of a world and their number are never shown to it; no independent row is read."""
from __future__ import annotations

import itertools
import json

import numpy as np

from . import builder as U
from . import sources as S

D, OPS, UNARY, COMM = U.D, U.OPS, U.UNARY, U.COMM
PROBE = np.random.default_rng(20261227).normal(size=(5, 400))


def strip(tree):
    """(tree with arguments renamed 0, 1, .. in order of appearance, original arguments)"""
    names = {}

    def f(t):
        return names.setdefault(t, len(names)) if isinstance(t, int) else (t[0], *[f(x) for x in t[1:]])
    return f(tree), list(names)


def nodes(t):
    return 0 if isinstance(t, int) else 1 + sum(nodes(x) for x in (t[1:2] if t[0] in UNARY else t[1:]))


def behaviour(t):
    """Values on the probe rows for every order of the arguments."""
    a = U.size(t)[0]
    return np.stack([U.apply(t, [PROBE[j] for j in p], PROBE.shape[1]) for p in itertools.permutations(range(a))])


def alike(s, t, level=0.97):
    """Do two computations behave alike under some order of arguments (sign does not matter: the reader chooses it)?"""
    if U.size(s)[0] != U.size(t)[0]:
        return False
    a, B = behaviour(s)[0], behaviour(t)
    a, B = a - a.mean(), B - B.mean(1, keepdims=True)                                        # a true correlation: clipped tails make the variance smaller than one
    return bool(np.max(np.abs(B @ a) / (np.linalg.norm(B, axis=1) * np.linalg.norm(a) + 1e-12)) > level)


def tup(t):
    return t if isinstance(t, int) else (t[0], *[tup(x) for x in t[1:]])


class Memory:
    def __init__(self):
        self.items, self.log = [], {"tasks": 0, "offered": 0, "merged": 0, "candidates": 0}

    def add(self, tree, gain, task):
        self.log["offered"] += 1
        t, _ = strip(tree)
        for it in self.items:
            if alike(it["tree"], t):
                it["gain"] += gain * (task not in it["tasks"])
                it["tasks"] = sorted({*it["tasks"], task})
                if nodes(t) < nodes(it["tree"]):
                    it["tree"] = t
                self.log["merged"] += 1
                return
        self.items.append({"tree": t, "gain": gain, "tasks": [task]})

    def library(self, k=8, support=2):
        """The abstractions offered to later tasks: found in several tasks, ordered by what they gained in all of them."""
        good = [it for it in self.items if len(it["tasks"]) >= support]
        return [it["tree"] for it in sorted(good, key=lambda it: -it["gain"])[:k]]

    def save(self, path):
        json.dump({"items": self.items, "log": self.log}, open(path, "w"))

    @classmethod
    def load(cls, path):
        m, d = cls(), json.load(open(path))
        m.items, m.log = [dict(it, tree=tup(it["tree"])) for it in d["items"]], d["log"]
        return m


def worth(w, i, j):
    """What the learner's own leave-one-out error loses when node j is taken out of the reader of problem i."""
    n, keep = w.n, [q for q in range(w.m[i]) if q != j]
    T = w.Z[i][keep][:, :n]
    Gi = np.linalg.inv(T @ T.T + w.lam[i] * np.eye(len(keep)))
    e = (w.y[i, :n] - (Gi @ (T @ w.y[i, :n])) @ T) / np.maximum(1 - np.einsum("mr,ml,lr->r", T, Gi, T) - 1 / n, 0.02)
    return float(np.log((e ** 2).mean()) - np.log(w.loo[i]))


def acquire(mem, w, chooser, turns=5, least=0.1, first=0):
    """Solve the tasks of ``w`` and store what helped. Task numbers start at ``first``."""
    U.grow(w, chooser, turns)
    for i in range(w.B):
        for j in range(D, w.m[i]):
            t = w.trees[i][j]
            if U.size(strip(t)[0])[1] >= 2 and U.size(strip(t)[0])[0] <= 4:
                g = worth(w, i, j)
                if g > least:
                    mem.add(t, g, first + i)
    mem.log["tasks"] += w.B
    mem.log["candidates"] += w.cost["candidates"]
    return mem


# ---------------------------------------------------------------- worlds
def random_tree(r, args=3):
    """A mechanism: two or three operations on ``args`` different arguments."""
    two, one = [o for o in OPS if o not in UNARY], [o for o in OPS if o in UNARY]
    for _ in range(1000):
        a = two[r.integers(len(two))]
        t = (a, 0, 1)
        if args == 3:
            b = two[r.integers(len(two))]
            t = (b, t, 2) if r.random() < 0.7 else (b, 2, t)
        else:
            u = one[r.integers(len(one))]
            t = (u, t, t)
        v = behaviour(t)[0]
        F = [PROBE[j] for j in range(args)]
        F += [U.std(U.V.compute(o, F[i], F[j]), PROBE.shape[1]) for o in OPS for i in range(args) for j in range(args) if i != j or o in UNARY]
        A = np.stack([U.std(f, PROBE.shape[1]) for f in F])
        w = np.linalg.solve(A @ A.T + 4 * np.eye(len(A)), A @ v)
        if v.std() > 0.5 and ((v - w @ A) ** 2).mean() > 0.35:                                # one operation on the inputs must not do
            return strip(t)[0]
    raise RuntimeError("no mechanism found")


def mechanisms(seed, k=4, avoid=()):
    r, out = S.rng("mechanisms", seed, len(avoid)), []
    while len(out) < k:
        t = random_tree(r, 3 if r.random() < 0.75 else 2)
        if not any(alike(t, s, 0.8) for s in [*out, *avoid]):
            out.append(t)
    return out


def tasks(key, B, n, mechs, kind, noise=0.2, share=1.0, library=(), slots=8):
    """kind: single | sum2 | sum3 | nest2 (one mechanism works on the output of another) | nest3. ``share``: part of the tasks that hold a mechanism at all.
    ``truth`` of the world: list of the numbers of the mechanisms in every task."""
    def f(r, X, sp):
        if r.random() >= share:
            v, _ = U.V.hidden(r, X, int(r.integers(1, 3)), int(r.integers(1, 3)), "any", sp)
            return v, []
        k = int(kind[-1]) if kind != "single" else 1
        ids = [int(i) for i in r.permutation(len(mechs))[:k]]
        if kind.startswith("nest"):
            v = None
            for i in ids:
                a = U.size(mechs[i])[0]
                g = [X[j] for j in r.permutation(D)[:a]]
                if v is not None:
                    g[int(r.integers(a))] = v
                v = U.apply(mechs[i], g, sp.ntr)
            return v * r.choice([-1, 1]) * r.uniform(0.9, 1.3), ids
        parts = [U.apply(mechs[i], [X[j] for j in r.permutation(D)[:U.size(mechs[i])[0]]], sp.ntr) * r.choice([-1, 1]) * r.uniform(0.8, 1.2) for i in ids]
        return np.sum(parts, 0), ids
    return U.World(("tasks", kind, *key), B, n, slots=slots, noise=noise, funcs=f, library=library)


def learn(mem, key, count, mechs, n=128, noise=0.2, share=0.7, deep=True, least=0.1, turns=4, group=4):
    """Experience of ``count`` tasks one group after the other. ``deep``: exhaustive search over two operations at once (expensive, needs many rows) instead of one."""
    lib = tuple(U.two_steps()) if deep else ()
    for g in range(0, count, group):
        w = tasks(("experience", *key, g), min(group, count - g), n, mechs, "single", noise, share, lib)
        w.reach = False
        acquire(mem, w, U.loo(least), turns, first=mem.log["tasks"])
    return mem
