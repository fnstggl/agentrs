"""Failure-conditioned invention of computational structure (EXECUTION_PRIORITIES 5-8).

A program is a growing list of computed nodes over the inputs; a linear reader is refitted on the learning rows after every change. The inventor sees rows of
(node values, target, prediction, residual) of the CURRENT program and proposes new nodes op(a, b), arguments being any existing node, so compositions of any
depth arise by repetition. It is trained by nothing but the validated gain of its own proposals on rows neither it nor the reader has used.

Human-supplied (class A): the operations in ``OPS``, the linear reader, the pairwise read-out. Not supplied: which compositions are useful, when, and why.
Proposals are put into canonical form and compared by behaviour before anything is evaluated: copies of an existing node and duplicates are counted, never
evaluated twice and never credited; ``stop`` is always possible.
"""
from __future__ import annotations

import hashlib
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import core as CO
from . import sources as S
from . import supervision as SV

OPS = ("mul", "gate", "max", "step", "abs", "sin", "ratio", "near")
COMM = {"mul", "max", "near"}
UNARY = {"step", "abs", "sin", "flip", "leak", "prev"}
D, NTR, NVA, NTE, LAM = 6, 64, 64, 128, 0.3


FOLDS = ("hold", "flip", "peak", "leak", "prev")


def fold(op, a, b, seg):
    """A node with a state that runs through every sequence. ``seg``: [(sequences, steps)] laid out one after the other along the last axis; the state starts anew in every sequence."""
    out, i = np.empty_like(a), 0
    for c, L in seg:
        A, C = a[..., i:i + c * L].reshape(*a.shape[:-1], c, L), b[..., i:i + c * L].reshape(*a.shape[:-1], c, L)
        H, h = np.empty_like(A), (np.ones if op == "flip" else np.zeros)(A.shape[:-1])
        for t in range(L):
            x = A[..., t]
            if op == "hold":                                                                 # keep a from the last moment at which b was positive
                h = np.where(C[..., t] > 0, x, h)
            elif op == "flip":                                                                # change sign whenever a is positive: parity of the events so far
                h = np.where(x > 0, -h, h)
            elif op == "peak":                                                                # largest a since b was last positive
                h = np.where((C[..., t] > 0) | (t == 0), x, np.maximum(h, x))
            elif op == "leak":
                h = 0.7 * h + x
            H[..., t] = h if op != "prev" else (A[..., t - 1] if t else 0.0)
        out[..., i:i + c * L] = H.reshape(*a.shape[:-1], c * L)
        i += c * L
    return out


LEARNED = {}                                                                                 # operations made by a learner (forms.py): name -> function of two arrays


def compute(op, a, b, seg=None):
    """One node from two arrays [..., rows]."""
    if op in LEARNED:
        return LEARNED[op](a, b)
    if op in FOLDS:
        return fold(op, a, b, seg)
    if op == "mul":
        return a * b
    if op == "gate":
        return a * (b > 0)
    if op == "max":
        return np.maximum(a, b)
    if op == "step":
        return (a > 0).astype(a.dtype)
    if op == "abs":
        return np.abs(a)
    if op == "sin":
        return np.sin(2.5 * a)
    if op == "ratio":
        return a / (0.4 + b * b)
    return np.exp(-2 * (a - b) ** 2)


def std(c, tr=None):
    tr = tr or NTR
    m, s = c[..., :tr].mean(-1, keepdims=True), c[..., :tr].std(-1, keepdims=True)
    return np.where(s < 1e-6, 0.0, np.clip((c - m) / np.maximum(s, 1e-6), -6, 6))


# which pairs (outer, inner) of operations never occur nested during practice
HELD_PAIRS = {("mul", "gate"), ("gate", "abs"), ("step", "mul"), ("abs", "max"), ("sin", "mul"), ("max", "step"), ("ratio", "step"), ("near", "sin")}


def hidden(r, X, terms, depth, pairs, sp):
    """A hidden function: ``terms`` nodes of nesting ``depth``. pairs: 'seen' avoids HELD_PAIRS, 'held' uses one in every nested node."""
    out, desc = [], []

    def node(k, outer=None):
        if k == 0:
            j = int(r.integers(X.shape[0]))
            return X[j], f"x{j}"
        for _ in range(200):
            op = sp.ops[int(r.integers(len(sp.ops)))]
            if outer is None or (pairs == "any") or (((outer, op) in sp.held) == (pairs == "held")):
                break
        a, da = node(k - 1, op)
        b, db = node(0)
        return std(compute(op, a, b, sp.seg), sp.ntr), f"{op}({da})" if op in UNARY else f"{op}({da},{db})"
    for _ in range(terms):
        for _ in range(50):
            v, t = node(depth)
            if v[:sp.ntr].std() > 0.3 and (sp.seg is None or any(f in t for f in FOLDS)):
                break
        out.append(v * r.choice([-1, 1]) * r.uniform(0.7, 1.3))
        desc.append(t)
    return np.sum(out, 0), desc


KINDS = {"practice": dict(terms=(1, 2), depth=(1, 2), pairs="seen"), "newpairs": dict(terms=(1, 2), depth=(2, 2), pairs="held"), "deeper": dict(terms=(1, 1), depth=(3, 3), pairs="any"),
         "longer": dict(terms=(4, 5), depth=(1, 2), pairs="seen")}


class Problems:
    """B problems with their current programs. Everything an inventor may read comes from ``view``: learning rows only."""
    ops, held, seg, tag, ntr, nva, nte = OPS, HELD_PAIRS, None, "invent", NTR, NVA, NTE

    def make(self, r):
        """Inputs [D, rows]."""
        n = self.rows()
        return r.normal(0, 1, (D, n)) if r.random() < 0.6 else r.uniform(-1.7, 1.7, (D, n))

    def rows(self):
        return self.ntr + self.nva + self.nte

    def __init__(self, key, B, kind="practice", slots=20):
        k = KINDS[kind]
        n = self.rows()
        self.B, self.M, self.kind = B, D + slots, kind
        self.Z, self.y, self.truth = np.zeros((B, self.M, n)), np.zeros((B, n)), []
        for i in range(B):
            r = S.rng(self.tag, kind, *key, i)
            X = std(self.make(r), self.ntr)
            f, d = hidden(r, X, int(r.integers(k["terms"][0], k["terms"][1] + 1)), int(r.integers(k["depth"][0], k["depth"][1] + 1)), k["pairs"], self)
            y = f + X.T @ (r.normal(0, 0.4, D) * (r.random(D) < 0.5)) + r.normal(0, 0.15, n)
            self.Z[i, :D], self.y[i] = X, (y - y[:self.ntr].mean()) / y[:self.ntr].std()
            self.truth.append(d)
        self.m = np.full(B, D)
        self.names = [[f"x{j}" for j in range(D)] for _ in range(B)]
        self.stopped = np.zeros(B, bool)
        self.count = {k: 0 for k in ("proposed", "illegal", "parent_copy", "duplicate", "evaluated", "useful", "stop")}
        self.fit()

    def _solve(self, A, y):
        """Ridge readers. A [..., nodes, rows], y [..., rows] -> prediction on all rows. Absent nodes are zero rows and cost nothing."""
        T = A[..., :self.ntr]
        G = T @ np.swapaxes(T, -1, -2) + LAM * self.ntr / 64 * np.eye(A.shape[-2])
        w = np.linalg.solve(G, T @ y[..., :self.ntr, None])
        return (np.swapaxes(A, -1, -2) @ w)[..., 0]

    def fit(self):
        self.p = self._solve(self.Z, self.y)
        e = (self.y - self.p) ** 2
        k = self.ntr + self.nva + self.nte
        self.far = e[:, k:].mean(1) if e.shape[1] > k else None                               # rows of another kind than those of the problem (longer sequences)
        self.va, self.te = e[:, self.ntr:self.ntr + self.nva].mean(1), e[:, self.ntr + self.nva:self.ntr + self.nva + self.nte].mean(1)

    def view(self):
        """(cells [B, rows, nodes, 1 + 3], node mask). Learning rows only: value, target, prediction, residual."""
        Z, y, p = self.Z[:, :, :self.ntr], self.y[:, :self.ntr], self.p[:, :self.ntr]
        r = y - p
        r = r / (r.std(1, keepdims=True) + 1e-6)
        g = np.stack([y, p, r], -1)[:, :, None].repeat(self.M, 2)
        return torch.as_tensor(np.concatenate([Z.transpose(0, 2, 1)[..., None], g], -1), dtype=torch.float32), torch.as_tensor(np.arange(self.M)[None] < self.m[:, None])

    def evaluate(self, prop, budget):
        """prop: per problem a list of (op, a, b) in order of preference, or None for stop. Evaluates the first ``budget`` proposals that differ from the parent
        and from each other in behaviour. Returns gains per proposal (nan = not evaluated) in validation loss relative to the current one."""
        B = self.B
        gain = [np.full(len(p), np.nan) for p in prop]
        cand, key, val = [], [], {}
        if self.seg:                                                                         # state loops are slow one by one: compute them together, per operation
            todo = {}
            for i, ps in enumerate(prop):
                for q in ps:
                    if q is not None and max(q[1:]) < self.m[i]:
                        op, a, b = q
                        todo.setdefault(op, set()).add((i, min(a, b) if op in COMM else a, a if op in UNARY else max(a, b) if op in COMM else b))
            for op, k in todo.items():
                k = sorted(k)
                i, a, b = np.array(k).T
                val.update({(op, *q): c for q, c in zip(k, std(compute(op, self.Z[i, a], self.Z[i, b], self.seg), self.ntr))})
        for i, ps in enumerate(prop):
            seen, done = set(), 0
            for j, q in enumerate(ps):
                self.count["proposed"] += 1
                if q is None:
                    gain[i][j] = 0.0
                    self.count["stop"] += 1
                    continue
                if done >= budget:
                    continue
                op, a, b = q
                if max(a, b) >= self.m[i] or (a == b and op not in UNARY and op != "mul"):
                    self.count["illegal"] += 1
                    continue
                if op in COMM and a > b:
                    a, b = b, a
                c = val[op, i, a, a if op in UNARY else b] if self.seg else std(compute(op, self.Z[i, a], self.Z[i, a] if op in UNARY else self.Z[i, b], self.seg), self.ntr)
                t = c[:self.ntr]
                if np.abs(t).max() < 1e-9 or (np.abs(self.Z[i, :self.m[i], :self.ntr] @ t) / self.ntr > 0.999).any():
                    self.count["parent_copy"] += 1                                             # computes what a node of the parent already computes (up to scale and sign)
                    gain[i][j] = 0.0
                    continue
                h = tuple(np.round(t[:24] * np.sign(t[np.abs(t).argmax()]), 3))
                if h in seen:
                    self.count["duplicate"] += 1
                    continue
                seen.add(h)
                done += 1
                cand.append(c)
                key.append((i, j))
        self.count["evaluated"] += len(cand)
        if cand:
            ix = np.array(key)[:, 0]
            A = np.concatenate([self.Z[ix], np.stack(cand)[:, None]], 1)
            p = self._solve(A, self.y[ix])
            e = ((self.y[ix] - p) ** 2)[:, self.ntr:self.ntr + self.nva].mean(1)
            for (i, j), x in zip(key, e):
                gain[i][j] = math.log(max(self.va[i], 1e-4) / max(x, 1e-4))
        return gain

    def everything(self, rows="validation"):
        """Validated gain of every possible next node [B, ops * M * M]; nan where there is no such node, 0 for copies of existing ones. Same numbers as ``evaluate`` (tested),
        by the Schur complement of the ridge reader instead of refitting. Used for labels in practice only, never when the inventor is judged.
        ``rows="learning"``: the gain on the learning rows, which a conventional search may look at for every candidate before it spends validations (opponent ``screen``)."""
        n, M, seg = self.ntr + self.nva, self.M, self.seg and self.seg[:2]
        Z, y, p = self.Z[..., :n], self.y[:, :n], self.p[:, :n]
        T = Z[..., :self.ntr]
        Gi = np.linalg.inv(T @ np.swapaxes(T, -1, -2) + LAM * self.ntr / 64 * np.eye(M))
        ok = canonical(M, self.ops)[0].numpy()[None] & (np.arange(M)[None] < self.m[:, None])[:, None, :, None] & (np.arange(M)[None] < self.m[:, None])[:, None, None, :]
        out = np.full((self.B, len(self.ops), M, M), np.nan)
        for k, op in enumerate(self.ops):
            b, i, j = np.nonzero(ok[:, k])
            c = std(compute(op, Z[b, i], Z[b, i] if op in UNARY else Z[b, j], seg), self.ntr)
            q = np.einsum("cmn,cn->cm", T[b], c[:, :self.ntr])                                    # existing nodes times the new one
            w = np.einsum("cml,cl->cm", Gi[b], q)
            rest = c - np.einsum("cm,cmn->cn", w, Z[b])                                       # the part of the new node that the existing ones do not predict
            r = (c[:, :self.ntr] * (y - p)[b, :self.ntr]).sum(1) / ((c[:, :self.ntr] ** 2).sum(1) + LAM * self.ntr / 64 - (q * w).sum(1))
            part, now = (slice(self.ntr, n), self.va) if rows == "validation" else (slice(0, self.ntr), ((y - p)[:, :self.ntr] ** 2).mean(1))
            e = ((y[b] - p[b] - r[:, None] * rest)[:, part] ** 2).mean(1)
            g = np.log(np.maximum(now[b], 1e-4) / np.maximum(e, 1e-4))
            copy = (np.abs(c[:, :self.ntr]).max(1) < 1e-9) | (np.abs(q / self.ntr) > 0.999).any(1)
            out[b, k, i, j] = np.where(copy, 0.0, g)
        return out.reshape(self.B, -1)

    def accept(self, prop, gain, least=0.01):
        """Add the best validated node of every problem, if it helps."""
        for i, (ps, g) in enumerate(zip(prop, gain)):
            if self.stopped[i] or not len(g) or not np.isfinite(g).any():
                continue
            j = int(np.nanargmax(g))
            if ps[j] is None or g[j] < least or self.m[i] >= self.M:
                continue
            op, a, b = ps[j]
            self.Z[i, self.m[i]] = std(compute(op, self.Z[i, a], self.Z[i, a] if op in UNARY else self.Z[i, b], self.seg), self.ntr)
            na, nb = self.names[i][a], self.names[i][b]
            self.names[i].append(f"{op}({na})" if op in UNARY else f"{op}({na},{nb})")
            self.m[i] += 1
            self.count["useful"] += 1
        self.fit()


class Sequences(Problems):
    """The same construction over time: rows are steps of sequences and some operations carry a state, so a program is a recurrent specialist. The hidden function
    always contains a state. Statistics and reader come from 16 learning sequences of 12 steps."""
    ops = ("mul", "gate", "max", "step", "abs") + FOLDS
    held = {("mul", "flip"), ("gate", "hold"), ("max", "leak"), ("step", "peak"), ("abs", "prev"), ("hold", "mul"), ("flip", "gate"), ("peak", "abs"), ("leak", "step"), ("prev", "max")}
    seg, tag, ntr, nva, nte = [(16, 12)] * 3, "invent sequences", 192, 192, 192
    SEE = np.random.default_rng(0).permutation(192)[:96]                                       # the inventor reads half of the learning steps

    def rows(self):
        return sum(c * L for c, L in self.seg)

    def view(self):
        X, m = super().view()
        return X[:, self.SEE], m


class Long(Sequences):
    """For judging only: 8 more sequences, eight times as long as any the program was fitted on. Nothing is refitted."""
    seg = [(16, 12)] * 3 + [(8, 96)]


class Inventor(nn.Module):
    """Cells (row, node) -> attention among the nodes of a row -> learned statistics over rows for every ordered pair of nodes and every operation."""

    def __init__(self, d=32, layers=2, rank=16, ops=OPS):
        super().__init__()
        self.cfg, self.ops = dict(d=d, layers=layers, rank=rank, ops=ops), ops
        self.inp = nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, d))
        self.rows = nn.ModuleList(CO.Block(d, 2) for _ in range(layers))
        self.u, self.v = nn.Linear(d, rank * len(ops)), nn.Linear(d, rank * len(ops))
        self.mix = nn.Sequential(nn.Linear(rank, 32), nn.GELU(), nn.Linear(32, 2))
        self.op = nn.Parameter(torch.zeros(len(ops), 2))
        self.stop = nn.Linear(d, 2)
        nn.init.zeros_(self.stop.weight)
        self.rank = rank

    def forward(self, X, mask):
        """-> preferences and predicted gains [B, ops * M * M + 1]; the last entry is stop."""
        B, n, M, _ = X.shape
        z = X[..., 0]
        h = self.inp(torch.cat([X, (z * X[..., 3])[..., None], (z.abs() * X[..., 3])[..., None]], -1)).reshape(B * n, M, -1)
        am = mask[:, None].expand(B, n, M).reshape(B * n, 1, 1, M)
        for b in self.rows:
            h = b(h, None, am)
        h = CO.norm(h).reshape(B, n, M, -1)
        K = len(self.ops)
        u, v = self.u(h).reshape(B, n, M, K, self.rank), self.v(h).reshape(B, n, M, K, self.rank)
        s = torch.einsum("bnikr,bnjkr->bkijr", u, v) / n                                      # a statistic over rows of a function of node i times a function of node j
        o = self.mix(CO.norm(s) * torch.log1p(s.norm(dim=-1, keepdim=True))) + self.op[None, :, None, None]
        ok = mask[:, None, :, None] & mask[:, None, None, :] & canonical(M, self.ops)
        g = (h.mean(1) * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        st = self.stop(g)
        pi = torch.cat([o[..., 0].masked_fill(~ok, -1e9).reshape(B, -1), st[:, :1]], 1)
        return pi, torch.cat([o[..., 1].reshape(B, -1), st[:, 1:]], 1)


def canonical(M, ops=OPS):
    """[1, ops, M, M]: one entry per distinct computation; op(a, b) = op(b, a) and op(a) appear once."""
    i, j = torch.arange(M)[:, None], torch.arange(M)[None]
    return torch.stack([i <= j if o == "mul" else i < j if o in COMM else i == j if o in UNARY else i != j for o in ops])[None]


def unindex(k, M, ops=OPS):
    if k == len(ops) * M * M:
        return None
    return ops[k // (M * M)], k // M % M, k % M


NOTHING = {"full": lambda X: X,
           "nofailure": lambda X: torch.cat([X[..., :1], X[..., 1:] * 0], -1),                 # only the inputs and the program
           "targetonly": lambda X: torch.cat([X[..., :2], X[..., 2:] * 0], -1),                # the task, but not where the current program fails
           "shuffled": lambda X: torch.cat([X[..., :1], torch.roll(X[..., 1:], 1, 0)], -1)}    # failures of another problem


def propose(net, pb, K, see, r, eps=0.0, greedy=False):
    """K proposals per problem: the best K, or a sample without replacement (Gumbel) with a share ``eps`` of uniform ones."""
    if isinstance(net, str) and net == "screen":                                             # conventional: fit every candidate on the learning rows, propose the best
        pi = torch.as_tensor(np.nan_to_num(np.concatenate([pb.everything("learning"), np.full((pb.B, 1), np.nan)], 1), nan=-1e9), dtype=torch.float32)
        ix = pi.topk(K, 1).indices
        return ix, [[unindex(int(k), pb.M, pb.ops) for k in row] for row in ix], pi, None
    X, mask = pb.view()
    if net is None:                                                                          # random programs over the same operations
        pi = torch.where(mask[:, None, :, None] & mask[:, None, None, :] & canonical(pb.M, pb.ops), 0.0, -1e9).reshape(pb.B, -1)
        pi, q = torch.cat([pi, torch.full((pb.B, 1), -1e9)], 1), None
    else:
        pi, q = net(see(X), mask)
    with torch.no_grad():
        s = pi.detach()
        if not greedy or net is None:
            s = torch.log_softmax(s, 1)
            if eps:
                ok = pi > -1e8
                s = torch.log((1 - eps) * s.exp() + eps * ok / ok.sum(1, keepdim=True) + 1e-30).masked_fill(~ok, -1e9)
            s = s + torch.as_tensor(r.gumbel(size=tuple(s.shape)), dtype=torch.float32)
        ix = s.topk(min(K, s.shape[1]), 1).indices
    return ix, [[unindex(int(k), pb.M, pb.ops) for k in row] for row in ix], pi, q


def practise(net, steps, arm="full", K=8, B=24, turns=3, lr=1e-3, seed=0, temp=0.15, minutes=None, log=None, kind="practice", key="practice", labels="own", world=Problems):
    """Learn from the validated results of modifications: per problem the advantages set the target distribution (stop counts as gain 0).
    labels="own": only the proposals that were made and evaluated; "all": of every possible next node (excellent evidence first), while programs still grow by own proposals."""
    o = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    see, hist, losses, t0, c0, tot = NOTHING[arm], [], [], time.time(), time.process_time(), {}
    for s in range(steps):
        r = S.rng("inventor", seed, s)
        if log and s % 50 == 0:
            SV.breathe()                                                                     # an unread review stops long practice here (R000004/F13, R000006)
        pb = world((key, seed, s), B, kind, slots=turns)
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 30) * (1 - 0.9 * s / steps)
        start = pb.va.copy()
        for turn in range(turns):
            ix, pr, pi, q = propose(net, pb, 2 * K, see, r, eps=max(0.1, 0.5 - s / steps))
            G = pb.evaluate(pr, K)
            g = torch.as_tensor(np.stack(G), dtype=torch.float32)
            ok = torch.isfinite(g)
            g = torch.nan_to_num(g).clamp(-1, 2)
            lp = torch.gather(pi, 1, ix).masked_fill(~ok, -1e9)
            lps, qs = torch.cat([lp, pi[:, -1:]], 1), torch.cat([torch.gather(q, 1, ix), q[:, -1:]], 1)
            gs, oks = torch.cat([g, torch.zeros(pb.B, 1)], 1), torch.cat([ok, torch.ones(pb.B, 1, dtype=torch.bool)], 1)
            target = torch.softmax((gs / temp).masked_fill(~oks, -1e9), 1)
            allp = torch.log_softmax(pi, 1)
            if labels == "all":
                a = torch.as_tensor(pb.everything(), dtype=torch.float32)
                gs = torch.cat([torch.nan_to_num(a).clamp(-1, 2), torch.zeros(pb.B, 1)], 1)
                oks = torch.cat([torch.isfinite(a), torch.ones(pb.B, 1, dtype=torch.bool)], 1)
                target = torch.softmax((gs / temp).masked_fill(~oks, -1e9), 1)
                actor = -(target * allp.masked_fill(~oks, 0)).sum(1)
                critic = (F.huber_loss(q, gs, reduction="none") * oks).sum(1) / oks.sum(1)
                floor = -(target * torch.log(target + 1e-12)).sum(1)                         # entropy of the labels: the loss of a perfect inventor
                losses.append(float((actor - floor).mean().detach()))
                o.zero_grad()
                (actor + critic).mean().backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                o.step()
                pb.accept(pr, G)
                continue
            share = torch.logsumexp(torch.cat([torch.gather(allp, 1, ix).masked_fill(~ok, -1e9), allp[:, -1:]], 1), 1)   # probability already spent on what was evaluated
            actor = -(target * torch.log_softmax(lps, 1).masked_fill(~oks, 0)).sum(1)
            best = gs.max(1).values
            pull = -share * (best > 0.05)                                                     # useful things found: make them likely among ALL proposals, not only among the tried
            critic = (F.huber_loss(qs, gs, reduction="none") * oks).sum(1) / oks.sum(1)
            loss = (actor + 0.2 * pull + critic).mean()
            o.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            o.step()
            pb.accept(pr, G)
        hist.append(round(float(np.log(start / pb.va).mean()), 4))
        for k, v in pb.count.items():
            tot[k] = tot.get(k, 0) + v
        if log and s % log == log - 1:
            print(arm, s + 1, "gain", round(np.mean(hist[-log:]), 4), "excess", round(float(np.mean(losses[-turns * log:])), 4) if losses else None, {k: round(v / (s + 1) / B / turns, 2) for k, v in tot.items()}, round(time.time() - t0), "s", flush=True)
        if minutes and time.time() - t0 > 60 * minutes:
            break
    return {"gain": hist, "excess": [round(x, 4) for x in losses], "labels": labels, "counts": tot, "cpu_s": round(time.process_time() - c0, 1), "steps": len(hist)}


@torch.no_grad()
def judge(net, kind, arm="full", turns=6, K=8, B=64, salt=0, see=None, world=Problems):
    """Independent loss (rows used by nobody) after every turn, relative to the start, per problem; and how often the hidden structure was found."""
    pb, r, out = world(("judge", salt), B, kind, slots=turns), S.rng("judge", kind, salt), []
    t0, l0 = pb.te.copy(), pb.far
    name = hashlib.sha256(pb.Z[:, :D].tobytes() + pb.y.tobytes()).hexdigest()[:16]            # all judging problems, not a sample of their descriptions
    for _ in range(turns):
        _, pr, _, _ = propose(net, pb, 2 * K, see or NOTHING[arm], r)
        pb.accept(pr, pb.evaluate(pr, K))
        out.append(np.log(pb.te / t0).round(4).tolist())
    more = {"problems": name, "arm": arm, "budget": K}
    more |= {"long_start": l0.round(5).tolist(), "long_end": pb.far.round(5).tolist()} if pb.far is not None else {}
    return {"log_ratio": out, "start": t0.round(5).tolist(), "end": pb.te.round(5).tolist(), **more, "counts": pb.count, "programs": [n[D:] for n in pb.names[:4]], "truth": pb.truth[:4]}
