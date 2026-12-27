"""Delayed value in the construction of representations: which intermediate computation will be useful to ANOTHER computation, although it explains nothing by itself?

Setting: a library of stored computations and a problem in which one of them works on the output of another. Trying every pair is exact and expensive (``World.ahead`` without a
scout). A scout scores every inner computation from the learning rows; only the best few are tried with every outer one. The learned scout sees rows of (inner value, one input,
residual), one set for every input, and never the name of a computation. Experience: practice worlds with mechanisms of their own, in which the full search has been done; the
label of an inner computation is what the best outer one gained on INDEPENDENT rows, i.e. its delayed value, not its present one."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn

from . import builder as U
from . import memory as Y
from . import pool as P
from . import sources as S
from . import supervision as SV

D = U.D
PRIMITIVES = [(o, 0, 0) if o in U.UNARY else (o, 0, 1) for o in U.OPS] + [(o, 1, 0) for o in U.OPS if o not in U.UNARY and o not in U.COMM]


def chance(seed=0):
    return lambda w, i, I: S.rng("scout", seed, i, len(I)).random(len(I))


def present(w, i, I):
    """Myopic: what the inner computation gains by itself."""
    P, C = np.tile([i, 0, 0, 0], (len(I), 1)), I
    return w.outcomes(P, C)["loo"]


def screen(w, i, I):
    """Conventional and strong: the best single operation on the inner value and one input."""
    return w.outer(i, I, PRIMITIVES)[0]


def dependence(w, i, I):
    """Conventional: distance correlation of the inner value with the residual (sees any dependence of one variable)."""
    def centre(x):
        d = np.abs(x[..., None] - x[..., None, :])
        return d - d.mean(-1, keepdims=True) - d.mean(-2, keepdims=True) + d.mean((-1, -2), keepdims=True)
    a, b = centre(I[:, :w.n]), centre((w.y - w.p)[i, :w.n])
    return (a * b).sum((1, 2)) / np.sqrt((a ** 2).sum((1, 2)) * (b ** 2).sum() + 1e-12)


def rows(w, i, I):
    return stack(I[:, :w.n], w.Z[i, :D, :w.n], (w.y - w.p)[i, :w.n])


def stack(I, X, e):
    f = np.empty((len(I), D, len(e), 3), np.float32)
    f[..., 0], f[..., 1], f[..., 2] = I[:, None], X[None], e / (e.std() + 1e-9)
    return torch.as_tensor(np.clip(f, -4, 4))


class Scout(nn.Module):
    """Rows of (value, input, residual) -> mean -> one vector per input -> the strongest input -> score. Even in none of its arguments; learned from outcomes only."""

    def __init__(self, d=32, wide=64, kind="mlp"):
        """kind "product": learned functions of each single quantity, multiplied and averaged over the rows (interactions of two and three quantities) instead of one network on all three."""
        super().__init__()
        self.cfg = dict(d=d, wide=wide, kind=kind)
        self.kind = kind
        if kind == "product":
            self.one = nn.ModuleList(nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, d)) for _ in range(3))
            self.pair = nn.Sequential(nn.Linear(4 * d + 1, wide), nn.GELU(), nn.Linear(wide, wide))
            self.out = nn.Sequential(nn.Linear(2 * wide, wide), nn.GELU(), nn.Linear(wide, 1))
            return
        self.row = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.pair = nn.Sequential(nn.Linear(d + 1, wide), nn.GELU(), nn.Linear(wide, wide))
        self.out = nn.Sequential(nn.Linear(2 * wide, wide), nn.GELU(), nn.Linear(wide, 1))

    def forward(self, f):
        n = f.shape[2]
        if self.kind == "product":
            a, b, c = [g(f[..., q:q + 1]) for q, g in enumerate(self.one)]
            a, b, c = [x - x.mean(2, keepdim=True) for x in (a, b, c)]
            x = torch.cat([(a * c).mean(2), (a * b * c).mean(2), (a * b).mean(2), (b * c).mean(2)], -1) * math.sqrt(n)
        else:
            x = self.row(f).mean(2) * math.sqrt(n)                                           # in units of its own sampling noise
        x = self.pair(torch.cat([x, x.new_full((*x.shape[:2], 1), math.log(n / 48))], -1))
        return self.out(torch.cat([x.mean(1), x.amax(1)], -1))[..., 0]


PLACES = [(a, b) for a in range(D) for b in range(D) if a != b]


class Filters(nn.Module):
    """A memory made searchable: every stored outer computation h(z, x, x') is represented by a sum of products of learned functions of one quantity. All inner computations, places of
    arguments and outer computations are then compared with the residual in a few matrix products instead of one evaluation per pair. The best ``top`` matches of an inner computation
    are computed row by row; its score is the evidence for the best of them. Layout of the network: Claude. What it knows about a memory: learned from tasks or examples the learner
    makes from that memory."""

    def __init__(self, heads, rank=96, hid=48, top=3):
        super().__init__()
        self.cfg = dict(heads=heads, rank=rank, hid=hid, top=top)
        self.kind, self.top = "filters", top
        self.one = nn.ModuleList(nn.Sequential(nn.Linear(1, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, rank)) for _ in range(3))
        self.W = nn.Parameter(torch.randn(heads, rank) / math.sqrt(rank))
        self.b, self.t = nn.Parameter(torch.zeros(heads)), nn.Parameter(torch.zeros(()))

    def values(self, z, x, y):
        """[..., rows] each -> value of every head [..., rows, heads]"""
        a, b, c = [g(v[..., None]) for g, v in zip(self.one, (z, x, y))]
        return (a * b * c) @ self.W.T

    def forward(self, f):
        I, X, e = f[:, 0, :, 0], f[0, :, :, 1], f[0, 0, :, 2]
        C, n = I.shape
        A, B, G = self.one[0](I[..., None]), self.one[1](X[..., None]), self.one[2](X[..., None])                             # [C, n, R], [D, n, R]
        P = B[[a for a, _ in PLACES]] * G[[b for _, b in PLACES]]                            # [places, n, R]
        with torch.no_grad():                                                                # where to look: covariance with the residual under every head
            T = torch.bmm((A * e[None, :, None]).permute(2, 0, 1), P.permute(2, 1, 0)).permute(1, 2, 0) @ self.W.T            # [C, places, heads]
            ix = T.abs().flatten(1).topk(self.top, 1).indices
        k, q = ix % self.W.shape[0], ix // self.W.shape[0]
        v = torch.einsum("cnr,cmnr,cmr->cmn", A, P[q], self.W[k])                            # the chosen matches exactly
        Q, _ = torch.linalg.qr(torch.cat([torch.ones(1, n), X]).T)                           # what the straight line already explains does not count
        v = v - (v @ Q) @ Q.T
        r = e - Q @ (Q.T @ e)
        c = (v @ r) / (v.norm(dim=-1) * r.norm() + 1e-6)
        return torch.logsumexp(-0.5 * n * torch.exp(self.t) * torch.log1p(-0.995 * c ** 2) + self.b[k], 1)


def heads(library):
    return [(k, s) for k, t in enumerate(library) for s in range(U.size(t)[0])]


def distil(net, library, steps, seed=0, lr=3e-3, rows=384):
    """The rival without any task: heads learn to imitate the stored computations on made-up inputs. Loss: share of variance not imitated."""
    H, r, o = heads(library), S.rng("distil", seed, len(library)), torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    hist = []
    for s in range(steps):
        if s % 100 == 0:
            SV.breathe()
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 30) * (1 - 0.95 * s / steps)
        X = r.normal(size=(5, rows)).astype(np.float32)
        t = library[int(r.integers(len(library)))]
        z = U.swift(t, [X[2 + q] for q in range(U.size(t)[0])], rows) if r.random() < 0.8 else X[2]                             # inner values have the shapes that stored computations make
        Y_ = []
        for k, slot in H:
            a = [X[0], X[1]][:U.size(library[k])[0] - 1]
            a.insert(slot, z)
            Y_.append(U.swift(library[k], a, rows))
        y = torch.as_tensor(np.stack(Y_, 1))
        p = net.values(torch.as_tensor(z), torch.as_tensor(X[0]), torch.as_tensor(X[1]))
        q = p - p.mean(0)
        loss = (1 - (q * y).mean(0) ** 2 / ((q ** 2).mean(0) * (y ** 2).mean(0) + 1e-6)).mean() + 0.01 * (torch.log((q ** 2).mean(0) + 1e-6) ** 2).mean()
        o.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        o.step()
        hist.append(float(loss.detach()))
    return [round(float(np.mean(hist[k:k + 50])), 3) for k in range(0, steps, max(50, steps // 10))]


def exact(w, i, I, tasks_, chunk=20000):
    """The learner's own leave-one-out gain of named pairs (inner number, place, head), computed from the stored computations themselves; the same formula as ``World.outer``."""
    n, m, X, H = w.n, w.m[i], w.Z[i, :D, :w.n], heads(w.library)
    Z, e, h, lam, G = w.Z[i, :m, :n], (w.y - w.p)[i, :n], w.h[i], w.lam[i], w.Gi[i][:m, :m]
    c, p, q = [np.asarray(v, int) for v in tasks_]
    out, A = np.zeros(len(c)), np.array(PLACES)
    for v in np.unique(q):
        k, slot = H[v]
        t, own = w.library[k], np.flatnonzero(q == v)
        for s0 in range(0, len(own), chunk):
            ix = own[s0:s0 + chunk]
            a = [X[A[p[ix], j]] for j in range(U.size(t)[0] - 1)]
            a.insert(slot, I[c[ix], :n])
            C = U.swift(t, a, n)
            qz = C @ Z.T
            u = qz @ G
            r1, den = C - u @ Z, (C ** 2).sum(1) + lam - (qz * u).sum(1)
            new = e - ((C @ e) / den)[:, None] * r1
            loo = ((new / np.maximum(1 - h - r1 ** 2 / den[:, None], 0.02)) ** 2).mean(1)
            loo[np.abs(C).max(1) < 1e-9] = np.inf
            out[ix] = np.log(w.loo[i]) - np.log(np.maximum(loo, 1e-6))
    w.cost["candidates"] += len(c)
    return out


def allowed(library):
    """[places, heads]: a computation with one free argument is asked once per input, not once per pair of inputs."""
    two = np.array([U.size(library[k])[0] < 3 for k, _ in heads(library)])
    first = np.array([b == (a + 1) % D for a, b in PLACES])
    return first[:, None] | ~two[None]


def propose(net, w, i, I, many=1024, wide=3072, part=512):
    """The filters look at every pair (matrix products only) and name the ``many`` most promising ones. -> (inner numbers, places, heads)"""
    f, ok = rows(w, i, I[:1]), torch.as_tensor(allowed(w.library))
    X, e, n = f[0, :, :, 1], f[0, 0, :, 2], w.n
    Q, _ = torch.linalg.qr(torch.cat([torch.ones(1, n), X]).T)
    e = e - Q @ (Q.T @ e)
    with torch.no_grad():
        B, G = net.one[1](X[..., None]), net.one[2](X[..., None])
        P = (B[[a for a, _ in PLACES]] * G[[b for _, b in PLACES]]).permute(2, 1, 0)         # [R, n, places]
        best, where = [], []
        for s0 in range(0, len(I), part):
            z = torch.as_tensor(np.clip(I[s0:s0 + part, :n], -4, 4), dtype=torch.float32)
            A = net.one[0](z[..., None])
            T = (torch.bmm((A * e[None, :, None]).permute(2, 0, 1), P).permute(1, 2, 0) @ net.W.T).abs()
            T = torch.where(ok[None], T, T.new_tensor(-1.0)).flatten()
            v, ix = T.topk(min(wide * part // max(len(I), part) + 1, len(T)))
            best.append(v), where.append(ix + s0 * ok.numel())
        ix = torch.cat(where)
        q, p, c = ix % ok.shape[1], ix // ok.shape[1] % ok.shape[0], ix // ok.numel()
        z = torch.as_tensor(np.clip(I[:, :n], -4, 4), dtype=torch.float32)
        A, corr = net.one[0](z[..., None]), []
        for u in torch.arange(len(ix)).split(4096):                                          # the correlation of the imitated pair, row by row
            v = torch.einsum("mnr,mnr,mr->mn", A[c[u]], P.permute(2, 1, 0)[p[u]], net.W[q[u]])
            v = v - (v @ Q) @ Q.T
            corr.append((v @ e).abs() / (v.norm(dim=-1) * e.norm() + 1e-6))
        o = torch.cat(corr).argsort(descending=True)[:many]
    return c[o].numpy(), p[o].numpy(), q[o].numpy()


def random_pairs(seed=0):
    def f(w, i, I, many):
        ok, r = allowed(w.library), S.rng("random pairs", seed, i, len(I), many)
        P, Q = np.nonzero(ok)
        j = r.integers(len(P), size=many)
        return r.integers(len(I), size=many), P[j], Q[j]
    return f


def learned(net):
    if getattr(net, "kind", "") == "filters":
        def g(w, i, I):
            with torch.no_grad():
                return torch.cat([net(rows(w, i, x)) for x in np.array_split(I, len(I) // 1024 + 1)]).numpy()
        return g

    def f(w, i, I):
        with torch.no_grad():
            return torch.cat([net(x) for x in rows(w, i, I).split(256)]).numpy()
    return f


def lesson(key, n, kind="nest2", extra=2):
    """One practice problem: (rows, delayed value of every inner computation). ``extra`` mechanisms of the library do not occur in the problem. All mechanisms come from the practice
    half of the stock; no relative of them is ever examined. (Until 2026-12-27 10:10 they came from ``memory.mechanisms``, which knows only 14: bank "a", ledger V19.)"""
    r = S.rng("lesson", *key)
    m = P.pick(0, ("lesson", *key), 2 + extra)
    w = Y.tasks(("lesson", *key), 1, n, m, kind, library=m, noise=float(r.choice([0.1, 0.2, 0.3])))
    I, _ = w.inner(0)
    g, what = w.outer(0, I)
    top = np.argsort(-g)[:64]                                                                # the independent rows decide among those the learner's own error calls good
    v = np.zeros(len(I))
    for c in top:
        k, slot, rest = what[c]
        a = [w.Z[0, q] for q in rest]
        a.insert(slot, I[c])
        o = w.outcomes(np.array([[0, 0, 0, 0]]), U.apply(m[k], a, n)[None])
        v[c] = max(0.0, float(o["gain"][0]))
    return (I[:, :n], w.Z[0, :D, :n], (w.y - w.p)[0, :n]), torch.as_tensor(v, dtype=torch.float32)


def bank(name, count, sizes=(32, 48, 64), start=0):
    """Practice problems computed once and used by every arm: list of ((values, inputs, residual), delayed values). Problems that nobody can solve are left out."""
    out, t0 = [], time.time()
    for q in range(start, start + count):
        if (q - start) % 200 == 0:
            SV.breathe()
        z = S.rng("bank size", name, q)
        (I, X, e), v = lesson(("bank", name, q), int(z.choice(sizes)), extra=int(z.integers(1, 7)))
        if float(v.max()) >= 0.3:
            out.append((I.astype(np.float32), X.astype(np.float32), e.astype(np.float32), v.numpy()))
    return out, {"problems": count, "kept": len(out), "wall_s": round(time.time() - t0)}


def dream(library, key, n):
    """A practice task the learner makes up itself from its OWN stored computations: one works on the output of another, plus the usual straight line and noise. Which inner computation
    is the right one is known without any search, because the learner built the task. No row of any real task is used."""
    r, made = S.rng("dream", *key), {}

    def f(q, X, sp):
        i, j = r.permutation(len(library))[:2] if len(library) > 1 else (0, 0)
        a, b = U.size(library[i])[0], U.size(library[j])[0]
        made["inner"] = U.apply(library[i], [X[c] for c in r.permutation(D)[:a]], sp.ntr)
        g = [X[c] for c in r.permutation(D)[:b]]
        g[int(r.integers(b))] = made["inner"]
        return U.apply(library[j], g, sp.ntr) * r.choice([-1, 1]) * r.uniform(0.9, 1.3), [int(i), int(j)]
    w = U.World(("dream", *key), 1, n, noise=float(r.choice([0.1, 0.2, 0.3])), funcs=f, library=library)
    I, _ = w.inner(0)
    A, b = I[:, :n] - I[:, :n].mean(1, keepdims=True), made["inner"][:n] - made["inner"][:n].mean()
    v = (np.abs(A @ b) / (np.linalg.norm(A, axis=1) * np.linalg.norm(b) + 1e-12) > 0.98).astype(np.float32)
    return (I[:, :n].astype(np.float32), w.Z[0, :D, :n].astype(np.float32), (w.y - w.p)[0, :n].astype(np.float32)), v


class Dreams:
    """Endless supply of ``dream``: every index is a new task."""

    def __init__(self, library, key, count, sizes=(32, 48, 64)):
        self.library, self.key, self.count, self.sizes = library, key, count, sizes

    def __len__(self):
        return self.count

    def __getitem__(self, k):
        (I, X, e), v = dream(self.library, (*self.key, k), int(self.sizes[k % len(self.sizes)]))
        return I, X, e, v


def learn(net, steps, lessons, seed=0, group=4, lr=3e-3, temp=0.2, wrong=False, log=None, sample=160, least=0.1):
    """List-wise: the scores of the inner computations of a problem should rank them by delayed value. ``wrong``: values shuffled within the problem."""
    o, hist, t0 = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3), [], time.time()
    order = S.rng("scout order", seed)
    todo = []
    for s in range(steps):
        if log and s % 50 == 0:
            SV.breathe()
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 30) * (1 - (1 - least) * s / steps)
        loss, hit = 0.0, []
        for _ in range(group):
            todo = todo or order.permutation(len(lessons)).tolist()
            k = todo.pop()
            I, X, e, v = lessons[k]
            r = S.rng("scout learns", seed, s, k)
            if wrong:
                v = v[S.rng("wrong", k).permutation(len(v))]                                 # the same wrong lesson every time it is seen
            ix = np.unique(np.r_[np.argsort(-v)[:16], r.permutation(len(v))[:sample]])
            X = X[r.permutation(D)]
            z, t = net(stack(I[ix], X, e)), torch.as_tensor(v[ix])
            loss = loss - (torch.softmax(t / temp, 0) * torch.log_softmax(z, 0)).sum()
            hit.append(float(t[z.detach().topk(8).indices].max() > 0.7 * t.max()))
        o.zero_grad(set_to_none=True)
        (loss / group).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        o.step()
        hist.append((float(loss.detach()) / group, float(np.mean(hit))))
        if log and (s + 1) % log == 0:
            print(f"  scout {s + 1} loss {np.mean([h[0] for h in hist[-log:]]):.3f} found among 8: {np.mean([h[1] for h in hist[-log:]]):.2f} {time.time() - t0:.0f} s", flush=True)
    return {"hist": np.round(np.array(hist)[::max(1, len(hist) // 100)], 3).tolist(), "wall_s": round(time.time() - t0)}
