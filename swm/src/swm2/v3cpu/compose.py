"""Laws changed by several edits at once, and ordinary search for the edits (results/swm3/v3cpu/DESIGN_REVISE.md, third part)

A state is (src, sign): column c of the donor's function reads sign[c] * x[src[c]]. Class maps are weighed for every state at once."""
import hashlib
import itertools

import numpy as np

from . import revise as RV

SEVERAL = ("holds", "two edits", "four edits", "no value")


def start(d):
    return tuple(range(d)), (1,) * d


def edits(d):
    return [("exchange", i, j) for i in range(d) for j in range(i)] + [("read", i, j) for i in range(d) for j in range(d) if i != j] + [("turn", i, i) for i in range(d)]


def apply(state, e):
    """An edit acts on what the donor's columns read at present"""
    src, sign = list(state[0]), list(state[1])
    kind, i, j = e
    if kind == "exchange":
        src[i], src[j], sign[i], sign[j] = src[j], src[i], sign[j], sign[i]
    elif kind == "read":
        src[i], sign[i] = src[j], sign[j]
    else:
        sign[i] = -sign[i]
    return tuple(src), tuple(sign)


def view(X, state):
    return X[:, list(state[0])] * np.array(state[1], np.float32)


def group(key, fams, least=.08):
    """Like ``revise.group``, kinds SEVERAL; the private part holds the true state and class map of every recipient"""
    kinds = SEVERAL
    for t in range(4000):
        r = np.random.default_rng(int.from_bytes(hashlib.sha256(repr(("several", key, t)).encode()).digest()[:8], "big"))
        d, k, seed, n = int(r.integers(6, 11)), int(r.integers(2, 5)), int(r.integers(2 ** 62)), RV.DONOR + 2048 + RV.REF
        X = RV.inputs(seed, d, n)
        c, side = int(r.integers(d)), int(r.choice([-1, 1]))
        inside, pool = side * X[:, c] < 0, np.arange(RV.DONOR, RV.DONOR + 2048)
        E, eye = edits(d), np.arange(k)
        maps = [np.array(m) for m in itertools.product(range(k), repeat=k) if (np.array(m) != eye).any() and len(set(m)) > 1] or [eye[::-1]]
        draw = lambda m: [E[int(i)] for i in r.integers(len(E), size=m)]
        plans = {"holds": ([], eye), "two edits": (draw(1), maps[int(r.integers(len(maps)))]) if r.random() < .5 else (draw(2), eye), "four edits": (draw(3), maps[int(r.integers(len(maps)))])}

        def reach(es):
            s = start(d)
            for e in es:
                s = apply(s, e)
            return s
        want = {q: (reach(es), m) for q, (es, m) in plans.items()}
        less = {q: [(reach(es[:i] + es[i + 1:]), m) for i in range(len(es))] + ([(reach(es), eye)] if (m != eye).any() else []) for q, (es, m) in plans.items()}
        states = list(dict.fromkeys([s for s, _ in want.values()] + [s for v in less.values() for s, _ in v]))
        Z = np.concatenate([view(X[pool], s) for s in states] + [X])
        score = RV._law(r, Z, fams)
        b = np.searchsorted(np.quantile(score[-RV.REF:], np.arange(1, k) / k), score)
        f, at = b[len(states) * len(pool):], {s: b[i * len(pool):(i + 1) * len(pool)] for i, s in enumerate(states)}
        out = ~inside[pool]
        law = {q: m[at[s]] for q, (s, m) in want.items()}
        if any((law[q][out] != m[at[s]][out]).mean() < least for q in kinds[1:3] for s, m in less[q]) or np.bincount(f[:RV.DONOR], minlength=k).min() < RV.DONOR / k / 3:
            continue
        ins, outs, base = pool[~out], pool[out], RV.DONOR
        first = ins[:RV.FIRST]
        if len(np.unique(f[first])) < 2 or any(len(np.unique(law[q][out])) < 2 for q in kinds[:3]):
            continue
        law["no value"] = law["four edits"]
        want["no value"] = want["four edits"]
        full = {q: np.where(inside[pool], f[pool], v) for q, v in law.items()}
        names, swap, w = r.permutation(k), bool(r.integers(2)), RV.LOT * RV.LOTS
        both = np.stack([ins[RV.FIRST:RV.FIRST + w], outs[:w]][::-1 if swap else 1])
        qi, qo = ins[200:200 + RV.ASKED], outs[200:200 + RV.ASKED]
        mixed, order = np.sort(np.concatenate([qi[:RV.ASKED // 4], qo[:3 * RV.ASKED // 4]])), r.permutation(4)
        pub = dict(seed=seed, d=d, k=k, donor_y=names[f[:RV.DONOR]].astype(np.uint8), first=first, first_y=names[f[first]].astype(np.uint8), lots=both, asked=np.stack([np.sort(qi) if kinds[j] == "no value" else mixed for j in order]))
        host = np.stack([names[full[kinds[j]][both - base]] for j in order]).astype(np.uint8)
        back = np.argsort(names)
        prv = dict(kind=order, telling=np.array(0 if swap else 1), yq=np.stack([names[full[kinds[j]][q - base]] for j, q in zip(order, pub["asked"])]).astype(np.uint8), column=np.array(c), side=np.array(side),
                   src=np.stack([np.r_[want[kinds[j]][0][0], np.full(10 - d, -1)] for j in order]), sign=np.stack([np.r_[want[kinds[j]][0][1], np.full(10 - d, 0)] for j in order]), map=np.stack([np.r_[names[want[kinds[j]][1][back]], np.full(4 - k, -1)] for j in order]))
        return pub, host, prv
    raise RuntimeError("no group found")


def donor(X, y, k, seed=0, nets=6, width=64, steps=400, decay=.02):
    """The donor's learned function: ``nets`` small networks trained together on its rows, averaged -> function of rows to probabilities. Fast, since a search asks it hundreds of thousands of times"""
    import torch
    g, d = torch.Generator().manual_seed(seed), X.shape[1]
    A, t = torch.from_numpy(np.asarray(X, np.float32)), torch.from_numpy(np.asarray(y, int))
    shape = [(d, width), (width, width), (width, k)]
    W = [(torch.randn(nets, a, b, generator=g) * (2 / a) ** .5 * (1 if b != k else .1)).requires_grad_() for a, b in shape]
    B = [torch.zeros(nets, 1, b).requires_grad_() for _, b in shape]

    def run(Z, W, B):
        h = Z[None].expand(nets, *Z.shape)
        for i, (w, b) in enumerate(zip(W, B)):
            h = torch.baddbmm(b.expand(nets, h.shape[1], w.shape[2]), h, w)
            h = torch.nn.functional.silu(h) if i < 2 else h
        return h
    o = torch.optim.AdamW([{"params": W, "weight_decay": decay * 10}, {"params": B, "weight_decay": 0.}], 5e-3)
    pick = torch.rand(nets, len(A), generator=g) < .85                                       # every network misses other rows
    for i in range(steps):
        for q in o.param_groups:
            q["lr"] = 5e-3 * .5 * (1 + np.cos(np.pi * i / steps)) + 1e-5
        l = torch.nn.functional.cross_entropy(run(A, W, B).flatten(0, 1), t.repeat(nets), reduction="none").view(nets, -1)
        z = (l * pick).sum() / pick.sum() * nets
        o.zero_grad()
        z.backward()
        o.step()
    W, B = [w.detach() for w in W], [b.detach() for b in B]

    def f(Z):
        with torch.no_grad():
            return np.concatenate([run(torch.from_numpy(np.asarray(Z[i:i + 8192], np.float32)), W, B).softmax(-1).mean(0).numpy() for i in range(0, len(Z), 8192)]).astype(float)
    return f


class Search:
    """States on inputs, all class maps at once. ``f`` is the donor's function; only rows given to it are counted"""

    def __init__(self, f, X, y, k, price=None):
        self.f, self.X, self.y, self.k, self.d, self.calls = f, X, y.astype(int), k, X.shape[1], 0
        self.maps = np.array(list(itertools.product(range(k), repeat=k)))                    # [k^k, k]
        same = (self.maps == np.arange(k)).all(1)
        self.price = np.log(len(edits(self.d))) if price is None else price                  # of one edit on inputs
        self.prior = np.where(same, np.log(.5), np.log(.5 / max(len(self.maps) - 1, 1)))
        self.seen = {}

    def value(self, states, depth):
        """Evidence plus prior of every class map for new states, kept in ``seen``"""
        new = [s for s in dict.fromkeys(states) if s not in self.seen]
        for a in range(0, len(new), 256):
            part = new[a:a + 256]
            P = self.f(np.concatenate([view(self.X, s) for s in part])).reshape(len(part), len(self.X), self.k)
            self.calls += len(part) * len(self.X)
            hit = (self.maps[:, :, None] == self.y[None, None]).astype(float)                # map sends the donor's class a to the label of row n
            L = np.log(.98 * np.einsum("sna,man->smn", P, hit) + .02 / self.k).sum(-1)
            for s, l in zip(part, L):
                self.seen[s] = l + self.prior - depth * self.price
        return self

    def best(self, n):
        return sorted(self.seen, key=lambda s: -self.seen[s].max())[:n]

    def beam(self, width, depth=4):
        E, front = edits(self.d), [start(self.d)]
        self.value(front, 0)
        for t in range(1, depth + 1):
            born = [s for s in dict.fromkeys(apply(b, e) for b in front for e in E) if s not in self.seen]
            if not born:
                break
            self.value(born, t)
            front = sorted(born, key=lambda s: -self.seen[s].max())[:width]
        return self

    def random(self, calls, r, depth=4):
        E = edits(self.d)
        self.value([start(self.d)], 0)
        while self.calls < calls:
            t = int(r.integers(1, depth + 1))
            born = []
            for _ in range(64):
                s = start(self.d)
                for i in r.integers(len(E), size=t):
                    s = apply(s, E[int(i)])
                born.append(s)
            self.value(born, t)
        return self

    def answer(self, Z, keep=24, extra=()):
        """Average over the best states and all class maps -> probabilities for rows ``Z``; the function is asked only for the states kept"""
        S = self.best(keep) + [s for s in extra if s in self.seen]
        S = list(dict.fromkeys(S))
        e = np.stack([self.seen[s] for s in S])
        w = np.exp(e - e.max())
        w /= w.sum()
        P = self.f(np.concatenate([view(Z, s) for s in S])).reshape(len(S), len(Z), self.k)
        out = np.zeros((len(Z), self.k))
        for c in range(self.k):
            out[:, c] = np.einsum("sna,sma->n", P, w[:, :, None] * (self.maps == c)[None])
        return .98 * out + .02 / self.k
