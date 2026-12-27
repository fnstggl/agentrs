"""Building a representation from few labelled rows: which computation should be added next?

A program is a growing list of nodes with a shrunken linear reader. EVERY possible next node (operation on two existing nodes, or a stored abstraction on inputs) is computed;
what is learned is the judgement of its behaviour: values of the candidate, residual of the current program, the rows and their number. Experience comes from independent
outcomes in practice worlds. ``loo`` (greedy selection by exact leave-one-out error, stopping included) is the conventional method; ``Judge`` starts as exactly that method
and can only differ by what it learned (FAILURE_LEDGER V11)."""
from __future__ import annotations

import functools
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import invent as V
from . import sources as S
from . import supervision as SV

D, OPS, UNARY, COMM = V.D, V.OPS, V.UNARY, V.COMM
LAMS = np.array([0.3, 1.0, 3.0, 10.0, 30.0])
NQ = 256                                                                                     # independent rows: labels in practice, the score when judged; no method reads them


def std(c, n):
    return V.std(c, n)


class Static:
    """Description of a family of hidden functions for ``invent.hidden``."""
    ops, held, seg = OPS, V.HELD_PAIRS, None

    def __init__(self, n):
        self.ntr = n


KINDS = dict(V.KINDS, simple=dict(terms=(1, 1), depth=(1, 1), pairs="seen"))


def apply(tree, x, n):
    """A stored abstraction on arguments. tree: argument number or (op, left, right); x [arguments, ..., rows]. Inner values are standardised on the learning rows
    exactly as in a program that grows node by node, so a stored computation is the same computation that was found (tested). Operations with constants of their own
    (``whole``, forms.py) keep them inside a computation: then the computation is one fixed function of its inputs, the same in every task."""
    return x[tree] if isinstance(tree, int) else std(value(tree, x, n), n)


def value(tree, x, n):
    """The same before the last standardisation."""
    if isinstance(tree, int):
        return x[tree]
    part = lambda t: np.clip(value(t, x, n), -6, 6) if not isinstance(t, int) and getattr(V.LEARNED.get(t[0]), "whole", False) else apply(t, x, n)
    a = part(tree[1])
    return V.compute(tree[0], a, a if tree[0] in UNARY else part(tree[2]))


def swift(tree, x, n, memo=None):
    """``apply`` in single precision without spare copies, for searches over many candidates whose winner is computed again with ``apply`` (tested equal to 1e-4)."""
    if isinstance(tree, int):
        return x[tree]
    if tree[0] in V.LEARNED:
        return apply(tree, x, n)
    a = swift(tree[1], x, n)
    c = V.compute(tree[0], a, a if tree[0] in UNARY else swift(tree[2], x, n))
    t = c[..., :n]
    m = np.einsum("...i->...", t)[..., None] / np.float32(n)
    c = c - m
    t = c[..., :n]
    s = np.sqrt(np.einsum("...i,...i->...", t, t) / np.float32(n))[..., None]
    c *= np.where(s < 1e-6, np.float32(0), 1 / np.maximum(s, np.float32(1e-6)))
    return np.clip(c, -6, 6, out=c)


def size(tree):
    """(number of arguments, depth)"""
    if isinstance(tree, int):
        return tree + 1, 0
    q = [size(t) for t in tree[1:]]
    return max(a for a, _ in q), 1 + max(d for _, d in q)


@functools.lru_cache(None)
def two_steps():
    """Every computation of two operations on different arguments, once: the library of an exhaustive two-step search."""
    out = []
    for i in OPS:
        a = (i, 0, 0) if i in UNARY else (i, 0, 1)
        k = 1 if i in UNARY else 2
        for o in OPS:
            out += [(o, a, a)] if o in UNARY else [(o, a, k)] if o in COMM else [(o, a, k), (o, k, a)]
    return out


@functools.lru_cache(None)
def places(a, m):
    """All argument tuples: distinct nodes, at most one of which is not an input."""
    return np.array([t for t in np.ndindex(*[int(m)] * a) if len(set(t)) == a and sum(v >= D for v in t) <= 1])


class World:
    """B problems with ``n`` labelled rows each. ``data``: optional (X [B, D, n + NQ], y [B, n + NQ]) from elsewhere, for example real tables."""

    def __init__(self, key, B, n, kind="practice", slots=8, noise=None, data=None, library=(), funcs=None):
        self.B, self.n, self.M, self.kind, self.library = B, n, D + slots, kind, list(library)
        R = n + NQ
        self.Z, self.y, self.truth = np.zeros((B, self.M, R)), np.zeros((B, R)), []
        k, sp = KINDS.get(kind), Static(n)
        for i in range(B):
            r = S.rng("builder", kind, *key, i)
            if data is not None:
                X, y = std(np.asarray(data[0][i], float), n), np.asarray(data[1][i], float)
            else:
                X = std(r.normal(0, 1, (D, R)) if r.random() < 0.6 else r.uniform(-1.7, 1.7, (D, R)), n)
                f, d = funcs(r, X, sp) if funcs else V.hidden(r, X, int(r.integers(k["terms"][0], k["terms"][1] + 1)), int(r.integers(k["depth"][0], k["depth"][1] + 1)), k["pairs"], sp)
                y = f + X.T @ (r.normal(0, 0.4, D) * (r.random(D) < 0.5)) + r.normal(0, noise if noise is not None else r.choice([0.1, 0.3, 0.6]), R)
                self.truth.append(d)
            self.Z[i, :D], self.y[i] = X, (y - y[:n].mean()) / (y[:n].std() + 1e-9)
        self.m, self.stopped = np.full(B, D), np.zeros(B, bool)
        self.names = [[(f"x{j}", 0) for j in range(D)] for _ in range(B)]                    # text and depth
        self.trees = [list(range(D)) for _ in range(B)]
        self.short = None                                                                    # only so many candidates per problem, the best by leave-one-out error, are handed on
        self.used, self.only, self.reach = [[] for _ in range(B)], None, True                                  # abstractions taken; per problem which ones are offered (None: all)
        self.cost = {"candidates": 0, "refits": 0}
        self.fit()

    def fit(self):
        n = self.n
        T, y = self.Z[..., :n], self.y[:, :n]
        A = T @ T.swapaxes(1, 2)
        best = None
        for lam in LAMS:                                                                     # strength of shrinkage by leave-one-out error, per problem
            Gi = np.linalg.inv(A + lam * np.eye(self.M))
            w = (Gi @ (T @ y[..., None]))[..., 0]
            p = np.einsum("bm,bmr->br", w, self.Z)
            h = np.einsum("bmr,bml,blr->br", T, Gi, T, optimize=True) + 1 / n
            e = (y - p[:, :n]) / np.maximum(1 - h, 0.02)
            q = (e ** 2).mean(1)
            if best is None:
                best = [q, Gi, p, h, np.full(self.B, lam)]
            else:
                b = q < best[0]
                for k, v in enumerate((q, Gi, p, h, np.full(self.B, lam))):
                    best[k] = np.where(b.reshape(-1, *[1] * (np.ndim(v) - 1)), v, best[k])
        self.loo, self.Gi, self.p, self.h, self.lam = best
        self.cost["refits"] += len(LAMS)

    def loss(self):
        """Independent squared error, in units of the variance of the learning targets."""
        return ((self.y - self.p)[:, self.n:] ** 2).mean(1)

    def candidates(self):
        """Every next node of every problem that has not stopped: arrays (problem, op, i, j), values [N, rows]. Copies of existing nodes are left out."""
        P, C = [], []
        M = self.M
        act = ~self.stopped & (self.m < M)
        ok = V.canonical(M, OPS)[0].numpy()[None] & (np.arange(M)[None] < self.m[:, None])[:, None, :, None] & (np.arange(M)[None] < self.m[:, None])[:, None, None, :] & act[:, None, None, None]
        for k, op in enumerate(OPS):
            b, i, j = np.nonzero(ok[:, k])
            if len(b):
                C.append(std(V.compute(op, self.Z[b, i], self.Z[b, i] if op in UNARY else self.Z[b, j]), self.n))
                P.append(np.stack([b, np.full(len(b), k), i, j], 1))
        for k, tree in enumerate(self.library):
            a, _ = size(tree)
            for i in np.flatnonzero(act & (self.only[:, k] if self.only is not None else True)):
                g = places(a, self.m[i] if self.reach else D)                                                      # arguments: inputs, at most one of them an earlier node (abstractions of abstractions)
                C.append(apply(tree, [self.Z[i, g[:, q]] for q in range(a)], self.n))
                P.append(np.stack([np.full(len(g), i), np.full(len(g), len(OPS) + k), g @ (M ** np.arange(a)), np.zeros(len(g), int)], 1))
        if not P:
            return np.zeros((0, 4), int), np.zeros((0, self.n + NQ))
        P, C = np.concatenate(P), np.concatenate(C)
        o = np.argsort(P[:, 0], kind="stable")
        P, C = P[o], C[o]
        self.cost["candidates"] += len(P)
        T = C[:, :self.n]
        big = np.abs(np.einsum("cmr,cr->cm", self.Z[P[:, 0], :, :self.n], T)) / self.n
        good = (np.abs(T).max(1) > 1e-9) & (big.max(1) < 0.999)
        P, C = P[good], C[good]
        if self.short and len(P):
            q = self.promise(P, C)
            o = np.lexsort((-q, P[:, 0]))
            rank = np.arange(len(o)) - np.searchsorted(P[o, 0], P[o, 0])
            o = np.sort(o[rank < self.short])
            P, C = P[o], C[o]
        return P, C

    def outcomes(self, P, C):
        """Closed form for every candidate: what the reader would be with it. -> dict with learning-row quantities; ``gain`` (independent rows) is for labels only."""
        n, b = self.n, P[:, 0]
        T, e = self.Z[..., :n], (self.y - self.p)
        q = np.einsum("cmr,cr->cm", T[b], C[:, :n])
        w = np.einsum("cml,cl->cm", self.Gi[b], q)
        rest = C - np.einsum("cm,cmr->cr", w, self.Z[b])
        den = (C[:, :n] ** 2).sum(1) + self.lam[b] - (q * w).sum(1)
        r = (C[:, :n] * e[b, :n]).sum(1) / den
        new = e[b] - r[:, None] * rest
        h = self.h[b] + rest[:, :n] ** 2 / den[:, None]
        loo = ((new[:, :n] / np.maximum(1 - h, 0.02)) ** 2).mean(1)
        fit0, now = (e[:, :n] ** 2).mean(1)[b], self.loss()[b]
        return {"loo": np.log(self.loo[b]) - np.log(np.maximum(loo, 1e-6)), "fit": np.log(np.maximum(fit0, 1e-6)) - np.log(np.maximum((new[:, :n] ** 2).mean(1), 1e-6)),
                "gain": np.log(np.maximum(now, 1e-6)) - np.log(np.maximum((new[:, n:] ** 2).mean(1), 1e-6)), "rest": rest[:, :n] / np.sqrt(den)[:, None], "h": h, "r": r}

    def promise(self, P, C, chunk=4000):
        """``outcomes(P, C)["loo"]`` alone, without touching the independent rows; in blocks that stay in the cache."""
        n, out = self.n, np.zeros(len(P))
        for s in range(0, len(P), chunk):
            b, c = P[s:s + chunk, 0], C[s:s + chunk, :n]
            for i in np.unique(b):
                k = np.flatnonzero(b == i)
                k = slice(k[0], k[-1] + 1) if k[-1] - k[0] + 1 == len(k) else k
                m = self.m[i]
                T, x = self.Z[i, :m, :n], c[k]
                q = x @ T.T
                w = q @ self.Gi[i][:m, :m]
                rest = x - w @ T
                den = (x ** 2).sum(1) + self.lam[i] - (q * w).sum(1)
                e = (self.y - self.p)[i, :n]
                new = e - ((x @ e) / den)[:, None] * rest
                h = self.h[i] + rest ** 2 / den[:, None]
                out[np.arange(s, min(s + chunk, len(P)))[k]] = np.log(self.loo[i]) - np.log(np.maximum(((new / np.maximum(1 - h, 0.02)) ** 2).mean(1), 1e-6))
        return out

    def add(self, P, C, choice):
        """choice: per problem the index of a candidate, or -1 for stop."""
        for i, c in enumerate(choice):
            if self.stopped[i]:
                continue
            if c < 0 or self.m[i] >= self.M:
                self.stopped[i] = True
                continue
            _, k, a, b = P[c]
            k = int(k)
            self.Z[i, self.m[i]] = C[c]
            if k >= len(OPS):
                self.note(i, k - len(OPS), [int(a // self.M ** q % self.M) for q in range(size(self.library[k - len(OPS)])[0])])
            else:
                op, x, z = OPS[k], self.names[i][a], self.names[i][b]
                self.names[i].append((f"{op}({x[0]})" if op in UNARY else f"{op}({x[0]},{z[0]})", 1 + (x[1] if op in UNARY else max(x[1], z[1]))))
                self.trees[i].append((op, self.trees[i][a], self.trees[i][a] if op in UNARY else self.trees[i][b]))
            self.m[i] += 1
        self.fit()

    def note(self, i, k, g):
        """Names of the new node: abstraction k on the nodes g."""
        t = self.library[k]
        self.names[i].append((f"M{k}({','.join(self.names[i][v][0] for v in g)})", size(t)[1] + max(self.names[i][v][1] for v in g)))
        self.trees[i].append(put(t, [self.trees[i][v] for v in g]))
        self.used[i].append(k)

    def inner(self, i):
        """Every stored computation on the inputs of problem i, equal ones once: (values [N, rows], [(abstraction, arguments)])."""
        n, X, I, tag = self.n, self.Z[i, :D], [], []
        for k, t in enumerate(self.library):
            g = places(size(t)[0], D)
            I.append(apply(t, [X[g[:, q]] for q in range(g.shape[1])], n))
            tag += [(k, tuple(int(v) for v in x)) for x in g]
        I = np.concatenate(I)
        _, first = np.unique(np.round(I[:, :n], 6), axis=0, return_index=True)
        first = first[np.abs(I[first][:, :n]).max(1) > 1e-9]
        return I[first], [tag[f] for f in first]

    def outer(self, i, I, library=None, chunk=40000):
        """For every row of ``I``: the best stored computation that takes it as one argument and inputs as the others. -> (gain in leave-one-out error [N], [(abstraction, slot, inputs)])"""
        n, X, f = self.n, self.Z[i, :D], np.float32                                          # single precision: this is where nearly all time goes; what is chosen is computed again exactly
        m = self.m[i]
        Z, e, h, lam, G = self.Z[i, :m, :n].astype(f), (self.y - self.p)[i, :n].astype(f), self.h[i].astype(f), f(self.lam[i]), self.Gi[i][:m, :m].astype(f)
        best, what, I, X = np.full(len(I), np.inf), [None] * len(I), I[:, :n].astype(f), X[:, :n].astype(f)
        for k, t in enumerate(self.library if library is None else library):
            a = size(t)[0]
            rest = places(a - 1, D) if a > 1 else np.zeros((1, 0), int)
            for slot in range(a):
                per = max(1, chunk // len(rest))
                for s0 in range(0, len(I), per):
                    J, args, q = I[s0:s0 + per, None, :n], [], 0
                    for v in range(a):
                        args.append(np.broadcast_to(J if v == slot else X[rest[:, q], :n][None], (len(J), len(rest), n)))
                        q += v != slot
                    c = swift(t, args, n).reshape(-1, n)
                    self.cost["candidates"] += len(c)
                    qz = c @ Z.T
                    w = qz @ G
                    r1 = c - w @ Z
                    den = (c ** 2).sum(1) + lam - (qz * w).sum(1)
                    new = e - ((c @ e) / den)[:, None] * r1
                    loo = ((new / np.maximum(1 - h - r1 ** 2 / den[:, None], 0.02)) ** 2).mean(1)
                    loo[np.abs(c).max(1) < 1e-9] = np.inf
                    loo = loo.reshape(len(J), len(rest))
                    b = loo.argmin(1)
                    v = loo[np.arange(len(J)), b]
                    for u in np.flatnonzero(v < best[s0:s0 + per]):
                        best[s0 + u], what[s0 + u] = v[u], (k, slot, rest[b[u]])
        return np.log(self.loo[i]) - np.log(np.maximum(best, 1e-6)), what

    def ahead(self, i, least=0.2, scout=None, keep=8):
        """Two abstractions at once; the first one need not gain anything by itself. Adds both and returns True when the pair lowers the leave-one-out error of problem i by more
        than ``least``. The caller refits. ``scout(world, i, values)`` -> score of every inner computation: only the ``keep`` best are then tried with every outer one."""
        if self.m[i] + 2 > self.M or not self.library:
            return False
        I, tag = self.inner(i)
        self.cost["inner"] = self.cost.get("inner", 0) + len(I)
        if scout is not None:
            o = np.argsort(-scout(self, i, I), kind="stable")[:keep]
            I, tag = I[o], [tag[c] for c in o]
        g, what = self.outer(i, I)
        c = int(np.argmax(g))
        if not g[c] > least:
            return False
        k, slot, rest = what[c]
        m = self.m[i]
        self.Z[i, m] = I[c]
        self.note(i, *tag[c])
        a = [int(v) for v in rest]
        a.insert(slot, int(m))
        self.Z[i, m + 1] = apply(self.library[k], [self.Z[i, v] for v in a], self.n)
        self.note(i, k, a)
        self.m[i] += 2
        return True

    def clone(self, rows):
        q = object.__new__(World)
        q.__dict__.update(self.__dict__)
        rows = np.asarray(rows)
        for k in ("Z", "y", "m", "stopped", "loo", "Gi", "p", "h", "lam"):
            setattr(q, k, getattr(self, k)[rows].copy())
        q.B, q.names, q.trees, q.used, q.cost = len(rows), [list(self.names[i]) for i in rows], [list(self.trees[i]) for i in rows], [list(self.used[i]) for i in rows], dict.fromkeys(self.cost, 0)
        q.only = None if self.only is None else self.only[rows]
        return q


def put(tree, g):
    return g[tree] if isinstance(tree, int) else (tree[0], *[put(t, g) for t in tree[1:]])


def best(P, score, B, least=0.0):
    """Highest score per problem, -1 where none exceeds ``least``."""
    out = np.full(B, -1)
    if len(P):
        o = np.lexsort((-score, P[:, 0]))
        b, first = np.unique(P[o, 0], return_index=True)
        c = o[first]
        out[b] = np.where(score[c] > least, c, -1)
    return out


def grow(w, chooser, turns=6):
    """Repeat: compute all candidates, choose, refit. Returns the independent loss after every turn [turns + 1, B]."""
    out = [w.loss()]
    for _ in range(turns):
        P, C = w.candidates()
        if len(P):
            w.add(P, C, chooser(w, P, C))
        out.append(w.loss())
    return np.array(out)


def grow_ahead(w, chooser, turns=6, least=0.2, scout=None, keep=8, pairs=99):
    """Like ``grow``, but in the first ``pairs`` turns the best pair of stored computations, one inside the other, competes with the chosen single step and is taken when it promises
    more than ``least`` above it. (Trying pairs only when nothing else helps is a trap: a small first gain blocks them, FAILURE_LEDGER V14.)"""
    out = [w.loss()]
    for t in range(turns):
        P, C = w.candidates()
        c, two = np.full(w.B, -1), np.zeros(w.B, bool)
        if len(P):
            s, c = w.promise(P, C), chooser(w, P, C)
        if t < pairs:
            for i in np.flatnonzero(~w.stopped):
                two[i] = w.ahead(i, least + (max(0.0, s[c[i]]) if c[i] >= 0 else 0.0), scout, keep)
        was = w.stopped.copy()
        w.stopped |= two                                                                     # those already have their two nodes
        w.add(P, C, np.where(two, -2, c))
        w.stopped = np.where(two, was, w.stopped)
        out.append(w.loss())
    return np.array(out)


def loo(least=0.02):
    """Conventional: greedy by exact leave-one-out error, stops when no candidate promises more than ``least``."""
    return lambda w, P, C: best(P, w.promise(P, C), w.B, least)


def fitted(turns):
    """Greedy by the fit on the learning rows, always ``turns`` nodes."""
    return lambda w, P, C: best(P, w.outcomes(P, C)["fit"] if w.m.max() < D + turns else np.full(len(P), -1.0), w.B)


def oracle(least=0.0):
    """Privileged: greedy by the independent rows. Not a learner; shows what better judgement of single steps could give."""
    return lambda w, P, C: best(P, w.outcomes(P, C)["gain"], w.B, least)


# ---------------------------------------------------------------- the learned judge
KOPS = len(OPS) + 1                                                                          # one more: "a stored abstraction"
NG = KOPS + 13


def describe(w, P, C, o):
    """What the judge may see of every candidate: rows [N, n, 6] and summary [N, NG]. Nothing here reads an independent row (tested)."""
    n, b = w.n, P[:, 0]
    e = (w.y - w.p)[b, :n]
    h = np.clip(w.h[b], 0, 0.98)
    rows = np.stack([C[:, :n], o["rest"] * math.sqrt(n), e, e / (1 - h), w.y[b, :n], h], -1)
    dep = np.zeros((len(P), 2))
    for k, (q, op, i, j) in enumerate(P):
        if op < len(OPS):
            dep[k] = w.names[q][i][1], w.names[q][j][1]
        else:
            dep[k] = size(w.library[op - len(OPS)])[1], 0
    top, cnt = np.full(w.B, -9.0), np.bincount(b, minlength=w.B)
    np.maximum.at(top, b, o["loo"])
    cor = np.abs((o["rest"] * e).sum(1)) / np.sqrt((o["rest"] ** 2).sum(1) * (e ** 2).sum(1) + 1e-9)
    G = np.stack([o["loo"], o["fit"], o["loo"] - top[b], np.full(len(P), np.log(n / 32)), np.log(w.lam[b]) / 3, dep[:, 0] / 3, dep[:, 1] / 3, (w.m[b] - D) / 8, np.log(w.loo[b]), np.log((e ** 2).mean(1) + 1e-6),
                  np.log(cnt[b] / 200), cor, np.clip(np.abs(o["r"]), 0, 3)], 1)
    kind = np.eye(KOPS)[np.minimum(P[:, 1], KOPS - 1)]
    f = lambda x: torch.as_tensor(np.clip(np.nan_to_num(x), -6, 6), dtype=torch.float32)
    return f(rows), f(np.concatenate([kind, G], 1))


class Judge(nn.Module):
    """score = b * (leave-one-out gain) + what experience adds. The last layers start at zero: untrained it IS the conventional greedy method, threshold included.
    ``see``: "all"; "summary" (no rows); "rows" (no name of the operation). ``bar``: the gain below which the untrained judge stops."""

    def __init__(self, d=32, wide=64, see="all", bar=0.02):
        super().__init__()
        self.cfg = dict(d=d, wide=wide, see=see, bar=bar)
        self.see, self.bar = see, bar
        self.row = nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.mix = nn.Sequential(nn.Linear(2 * d + NG, wide), nn.GELU())
        self.cmp = nn.Sequential(nn.Linear(2 * wide, wide), nn.GELU(), nn.Linear(wide, wide), nn.GELU())
        self.out, self.stop, self.beta = nn.Linear(wide, 2), nn.Linear(wide, 1), nn.Parameter(torch.tensor(3.0))
        for l in (self.out, self.stop):
            nn.init.zeros_(l.weight), nn.init.zeros_(l.bias)

    def forward(self, rows, G, b, B):
        """-> choice scores [N], predicted gains [N], score of stopping [B]"""
        loo = G[:, KOPS]
        if self.see == "summary":
            rows = torch.zeros_like(rows)
        if self.see == "rows":
            G = torch.cat([torch.zeros_like(G[:, :KOPS]), G[:, KOPS:]], 1)
        x = self.row(rows)
        x = self.mix(torch.cat([x.mean(1), x.amax(1), G], 1))
        a = torch.exp(10 * (loo - torch.full((B,), -9.0).scatter_reduce(0, b, loo, "amax")[b]))[:, None]          # the company of the best candidates of the same problem
        ctx = x.new_zeros(B, x.shape[1]).index_add(0, b, a * x) / (x.new_zeros(B, 1).index_add(0, b, a) + 1e-9)
        o = self.out(self.cmp(torch.cat([x, ctx[b]], 1)))
        k = self.beta.exp()
        return k * loo + o[:, 0], loo + o[:, 1], k * self.bar + self.stop(ctx)[:, 0]


def judged(net, sample=None):
    def f(w, P, C):
        with torch.no_grad():
            R, G = describe(w, P, C, w.outcomes(P, C))
            s, _, stop = net(R, G, torch.as_tensor(P[:, 0]), w.B)
        s, stop = s.numpy().astype(float), stop.numpy().astype(float)
        if sample is not None:
            s, stop = s + sample.gumbel(size=s.shape), stop + sample.gumbel(size=stop.shape)
        c = best(P, s, w.B, -np.inf)
        return np.where((c >= 0) & (s[c] > stop), c, -1)
    return f


def objective(net, rows, G, b, B, gt, calm):
    """Expected independent gain of the net's own choice (exact, over all candidates and stopping), and the error of its predicted gains."""
    sc, pred, stop = net(rows, G, b, B)
    top = torch.full((B,), -1e9).scatter_reduce(0, b, sc, "amax").maximum(stop).detach()
    Z = torch.exp(stop - top) + torch.zeros(B).index_add(0, b, torch.exp(sc - top[b]))
    pi = torch.exp(sc - top[b]) / Z[b]
    act = torch.zeros(B, dtype=torch.bool).index_fill(0, b, True).float()
    ps = torch.exp(stop - top) / Z
    ent = -torch.zeros(B).index_add(0, b, pi * torch.log(pi + 1e-9)) - ps * torch.log(ps + 1e-9)
    got = torch.zeros(B).index_add(0, b, pi * gt)
    n1 = torch.bincount(b, minlength=B).clamp(min=1)
    mse = torch.zeros(B).index_add(0, b, (pred - gt) ** 2 * (0.5 / n1[b] + 0.5 * pi.detach()))
    return ((-got - calm * ent + mse) * act).sum() / act.sum(), sc, stop, got, ps, act


def bank(key, worlds, B=8, turns=3, rows=(16, 24, 32, 48, 64), short=32, kind="practice", log=None, source=None):
    """Practice states computed once: shortlists of the search over all computations of one and two operations, with the independent gain of every candidate. The states are met by a
    greedy search that sometimes takes another good candidate. List of (rows, summary, problem, gain, B). ``source(rng, key)`` -> World: practice from elsewhere, single operations only."""
    out, lib, t0 = [], [] if source else two_steps(), time.time()
    for q in range(worlds):
        if q % 50 == 0:
            SV.breathe()
        r = S.rng("judge bank", key, q)
        w = source(r, ("bank", key, q)) if source else World(("bank", key, q), B, int(r.choice(rows)), kind, library=lib)
        w.short = short
        for _ in range(turns):
            P, C = w.candidates()
            if not len(P):
                break
            o = w.outcomes(P, C)
            a, g = describe(w, P, C, o)
            out.append((a.half(), g, torch.as_tensor(P[:, 0]), torch.as_tensor(np.clip(o["gain"], -1.5, 3), dtype=torch.float32), B))
            w.add(P, C, best(P, o["loo"] + 0.05 * r.gumbel(size=len(P)), w.B, 0.05))
        if log and (q + 1) % log == 0:
            print("bank", key, q + 1, len(out), round(time.time() - t0), "s", flush=True)
    return out


def learn_bank(net, states, steps, group=2, lr=1e-3, seed=0, calm=0.01, wrong=False, log=None, keep=0.1):
    """Like ``learn`` on stored states. A tenth of them only chooses when to stop learning. ``wrong``: the gains of a problem are exchanged among its candidates, the same way every time."""
    r = S.rng("judge learns", seed)
    if wrong:
        new = []
        for a, g, b, y, B in states:
            k = np.lexsort((r.random(len(y)), b.numpy()))
            new.append((a, g, b, y[torch.as_tensor(k)], B))
        states = new
    n = max(4, int(keep * len(states)))
    held, states = states[-n:], states[:-n]
    o, todo, hist, best_, t0 = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3), [], [], (1e9, None, 0), time.time()

    def check():
        with torch.no_grad():
            z = [objective(net, a.float(), g, b, B, y, 0.0) for a, g, b, y, B in held]
        return float(np.mean([-float((x[3] * x[5]).sum() / x[5].sum()) for x in z]))
    for s in range(steps):
        if s % max(1, steps // 20) == 0:
            v = check()
            hist.append(round(-v, 4))
            if v < best_[0]:
                best_ = (v, {k: x.clone() for k, x in net.state_dict().items()}, s)
        for g_ in o.param_groups:
            g_["lr"] = lr * min(1, (s + 1) / 30) * (1 - 0.9 * s / steps)
        o.zero_grad(set_to_none=True)
        for _ in range(group):
            todo = todo or r.permutation(len(states)).tolist()
            a, g, b, y, B = states[todo.pop()]
            (objective(net, a.float(), g, b, B, y, calm)[0] / group).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        o.step()
    v = check()
    hist.append(round(-v, 4))
    if v < best_[0]:
        best_ = (v, {k: x.clone() for k, x in net.state_dict().items()}, steps)
    net.load_state_dict(best_[1])
    return {"kept_out_gain": hist, "taken_at": best_[2], "states": len(states), "wall_s": round(time.time() - t0)}


def learn(net, steps, source, B=16, turns=4, lr=1e-3, seed=0, calm=0.01, log=None, minutes=None, wrong=False):
    """Experience: in practice worlds every candidate's independent gain is computed; the choice probabilities climb the expected gain (exact gradient), a second head predicts it.
    ``source(rng, key)`` -> World. ``wrong``: gains shuffled among the candidates of a problem (negative control)."""
    o, hist, t0 = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3), [], time.time()
    for s in range(steps):
        r = S.rng("judge", seed, s)
        if log and s % 50 == 0:
            SV.breathe()                                                                     # an unread review stops long practice here (R000004/F13, R000006)
        w = source(r, ("learn", seed, s))
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 30) * (1 - 0.9 * s / steps)
        rec = []
        for t in range(turns):
            P, C = w.candidates()
            if not len(P):
                break
            q = w.outcomes(P, C)
            gain = np.clip(q["gain"], -1.5, 3)
            b = torch.as_tensor(P[:, 0])
            if wrong:
                k = np.lexsort((r.random(len(P)), P[:, 0]))
                gain = gain[k]
            gt = torch.as_tensor(gain, dtype=torch.float32)
            loss, sc, stop, got, ps, act = objective(net, *describe(w, P, C, q), b, w.B, gt, calm)
            o.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if torch.isfinite(loss):
                o.step()
            rec.append([float((got * act).sum() / act.sum()), float((ps * act).sum() / act.sum())])
            s2, st = sc.detach().numpy().astype(float) + r.gumbel(size=len(P)), stop.detach().numpy().astype(float) + r.gumbel(size=w.B)      # the next state comes from its own choices
            c = best(P, s2, w.B, -np.inf)
            w.add(P, C, np.where((c >= 0) & (s2[c] > st), c, -1))
        hist.append([sum(x[0] for x in rec), rec[0][1] if rec else 0])
        if log and (s + 1) % log == 0:
            print(f"  step {s + 1} expected gain {np.mean([h[0] for h in hist[-log:]]):.3f} stop {np.mean([h[1] for h in hist[-log:]]):.2f} beta {float(net.beta):.2f} {time.time() - t0:.0f} s", flush=True)
        if minutes and time.time() - t0 > 60 * minutes:
            break
    return {"hist": np.round(np.array(hist)[::max(1, len(hist) // 100)], 3).tolist(), "steps": s + 1, "wall_s": round(time.time() - t0)}


def practice(B=16, kinds=("practice",), rows=(16, 24, 32, 48, 64, 96), slots=8, library=()):
    return lambda r, key: World(key, B, int(r.choice(rows)), kinds[int(r.integers(len(kinds)))], slots, library=library)


def exam(chooser, key, kinds=("practice", "newpairs", "deeper"), rows=(16, 32, 64), count=48, turns=6, library=(), short=None, group=None, **kw):
    """Fresh problems, equal for all methods: mean log independent loss relative to the start, after every turn, and the number of nodes."""
    out = {}
    for k in kinds:
        for n in rows:
            w = World(("exam", key, n), count, n, k, library=library, **kw)
            if group:                                                                        # large searches in parts; the problems stay the same
                parts, cost = [w.clone(q) for q in np.array_split(np.arange(count), max(1, count // group))], 0
                for q in parts:
                    q.short = short
                L = np.concatenate([np.log(grow(q, chooser, turns)) for q in parts], 1)
                out[f"{k} {n}"] = {"gain": np.round(L[-1] - L[0], 4).tolist(), "curve": np.round((L - L[0]).mean(1), 4).tolist(), "nodes": round(float(np.mean([(q.m - D).mean() for q in parts])), 2), "candidates": sum(q.cost["candidates"] for q in parts)}
                continue
            L = np.log(grow(w, chooser, turns))
            out[f"{k} {n}"] = {"gain": np.round(L[-1] - L[0], 4).tolist(), "curve": np.round((L - L[0]).mean(1), 4).tolist(), "nodes": round(float((w.m - D).mean()), 2), "candidates": w.cost["candidates"]}
    return out
