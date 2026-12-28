"""Which worlds are of one kind? The learner finds out by itself, from its own experiments, without names of kinds (``sleep``).

1  Every world gets a small space of laws of its own; how probable does it make the evidence of every other world? How generous a space is and how difficult a world is are taken out. What remains is a rough mutual resemblance.
2  Rough groups from that. Then every group learns a space, and every world goes to the group that explains it best. A world is only ever scored by spaces that were learned from other worlds: a group in two halves, each half judges the
   other. Otherwise groups keep their members just because they learned them. Groups of one kind run together this way, and so do some groups of different kinds.
3  So every group tries to come apart in two, and stays apart if worlds nobody learned from are explained better that way (mean gain above two standard errors).
4  Once more everyone chooses freely; groups of fewer than three worlds are not kept. Every remaining group is a kind.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import laws as W
from .rec import rng

SMALL = dict(R=8, h=48, rounds=8, steps=50)


class Pool:
    def __init__(self, D, size, per=None, seed=0):
        N, M = size
        at = np.where((D["N"] == N) & (D["M"] == M))[0]
        if per:                                                                              # the first so many of every kind (chosen by the experimenter; the learner sees one heap)
            at = np.concatenate([[i for i in at if D["family"][i] == f][:per] for f in sorted(set(D["family"][at]))]).astype(int)
        self.at = rng("heap", seed, N, M).permutation(at)                                    # no order to learn from
        self.n, self.size = len(self.at), size
        self.D = {k: (v[self.at] if isinstance(v, np.ndarray) else v) for k, v in D.items() if k in ("y", "U", "n", "sig", "N", "M", "dt")}
        self.D["family"] = np.array([f"w{i}" for i in range(self.n)])                        # names of kinds are gone from here on
        self.E = [W.worlds(self.D, f"w{i}", None, size) for i in range(self.n)]
        self.A = W.orders(N, M)
        self.learned = 0

    def learn(self, m, **kw):
        P = dict(self.D, family=np.where(np.isin(np.arange(self.n), m), "c", "-"))
        self.learned += 1
        return W.learn(P, "c", size=self.size, **kw)

    def evidence(self, K, J):
        """Mean log probability per measured number, worlds J."""
        e = np.full(self.n, -np.inf)
        for j in J:
            E = self.E[j]
            s = W.assign(K, E["y"][0], E["U"][0], E["sig"][0], E["live"][0], E["dt"], self.A)
            e[j] = float(torch.logsumexp(s, 0)) / float(E["live"][0].sum()) / self.size[0]
        return e

    def cross(self, m, J, seed):
        m = rng("halves", seed, *m).permutation(m)
        a, b = m[::2], m[1::2]
        ea, eb = (self.evidence(self.learn(q, seed=seed, **SMALL)[0], J) for q in (a, b))
        x = (ea + eb) / 2
        x[a], x[b] = eb[a], ea[b]
        return x


def resemblance(S):
    off = ~np.eye(len(S), dtype=bool)
    Z = np.where(off, S, np.nan)
    Z = np.clip(Z, np.nanpercentile(Z, 2), None)
    for _ in range(3):
        Z = Z - np.nanmedian(Z, 0, keepdims=True)
        Z = Z - np.nanmedian(Z, 1, keepdims=True)
    Z = np.nan_to_num(Z)
    return (Z + Z.T) / 2


def tree(Y, k, way):
    from scipy.cluster.hierarchy import fcluster, linkage
    d = Y.max() - Y
    np.fill_diagonal(d, 0)
    return fcluster(linkage(d[np.triu_indices(len(Y), 1)], way), k, "maxclust")


def settle(P, g, rounds, log, first):
    """Every world to the group that explains it best, judged by spaces learned without it."""
    J = np.arange(P.n)
    for it in range(rounds):
        U = [c for c in np.unique(g) if (g == c).sum() >= 3]
        if len(U) < 2:
            return np.full(P.n, U[0] if U else 0)
        new = np.array(U)[np.stack([P.cross(np.where(g == c)[0], J, first + it) for c in U]).argmax(0)]
        log.append([len(U), int((new != g).sum())])
        done, g = (new == g).all(), new
        if done:
            break
    return g


def part(P, Y, m, seed):
    """Best way to take a group apart -> (gain per number, in standard errors, sides) or None."""
    whole, best, d = P.cross(m, m, seed)[m], None, Y[np.ix_(m, m)]
    u = np.linalg.svd(d - d.mean(0))[0][:, 0]
    for s in (tree(d, 2, "ward") - 1, (u > np.median(u)).astype(int)):
        ok = lambda s: min((s == 0).sum(), (s == 1).sum()) >= 4
        X = None
        for it in range(5):
            if not ok(s):
                break
            X = np.stack([P.cross(m[s == c], m, seed + 1 + it)[m] for c in (0, 1)])
            new = X.argmax(0)
            if (new == s).all() or it == 4:
                break
            s = new
        if ok(s) and X is not None:
            v = X[s, np.arange(len(m))] - whole
            q = (float(v.mean()), float(v.mean() / (v.std() / np.sqrt(len(m)) + 1e-9)), s.copy())
            best = q if best is None or q[0] > best[0] else best
    return best


def groups(P):
    """-> list of arrays of worlds, log"""
    log = {"settle": [], "splits": [], "again": []}
    S = np.stack([P.evidence(P.learn([i], R=6, h=48, rounds=4, steps=60)[0], range(P.n)) for i in range(P.n)])
    Y = resemblance(S)
    g = settle(P, tree(Y, max(1, P.n // 8), "average"), 8, log["settle"], 0)
    todo, done, n = [np.where(g == c)[0] for c in np.unique(g)], [], 0
    while todo:
        m, n = todo.pop(), n + 1
        b = part(P, Y, m, 100 * n) if len(m) >= 8 else None
        log["splits"].append([len(m), None if b is None else [round(b[0], 4), round(b[1], 2), int((b[2] == 0).sum())]])
        if b and b[0] > 0 and b[1] > 2:
            todo += [m[b[2] == 0], m[b[2] == 1]]
        else:
            done.append(m)
    g = np.zeros(P.n, int)
    for i, m in enumerate(done):
        g[m] = i
    if len(done) > 1:
        g = settle(P, g, 3, log["again"], 50)
    return [m for m in (np.where(g == c)[0] for c in np.unique(g)) if len(m) >= 3], log


def agreement(a, b):
    """Adjusted Rand index: 1 the same groups, 0 what chance gives."""
    a, b = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    C = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(C, (a, b), 1)
    c = lambda x: float((x * (x - 1) / 2).sum())
    e, top = c(C.sum(0)) * c(C.sum(1)) / c(np.array([len(a)])), (c(C.sum(0)) + c(C.sum(1))) / 2
    return round((c(C) - e) / (top - e), 4) if top > e else 1.0


def sleep(dataset, size, name, per=None, seed=0, exchanged=False, **kw):
    """Sorts a heap of worlds and keeps a space for every group (file as ``recall.school`` makes it, so that ``recall.exam`` can use it). exchanged: control, the same sizes of groups with worlds put in at random."""
    from . import packs, recall
    D, t0, size = packs.load(dataset), time.process_time(), tuple(size)
    P = Pool(D, size, per, seed)
    G, log = groups(P)
    if exchanged:
        q = rng("exchanged", seed, *size).permutation(P.n)
        G = [q[m] for m in G]
    out = {}
    for i, m in enumerate(G):
        K, h = P.learn(m, **kw)
        out[f"group{seed}.{i}/{size[0]}{size[1]}", max(recall.LEVELS)] = (K, len(m), recall.typical(K, dict(P.D, family=np.where(np.isin(np.arange(P.n), m), "c", "-")), "c", size, None, h["roles"]))
    recall.store(name, out)
    g, true = np.full(P.n, -1), D["family"][P.at]                                            # only for the record
    for i, m in enumerate(G):
        g[m] = i
    few = [i for i in range(P.n) if g[i] < 0]
    g[few] = np.arange(len(few)) + len(G)
    return {"worlds": P.n, "groups": [{str(k): int(v) for k, v in zip(*np.unique(true[m], return_counts=True))} for m in G], "alone": len(few), "agreement": agreement(g, true), "log": log, "spaces learned": P.learned, "cpu_s": round(time.process_time() - t0, 1)}
