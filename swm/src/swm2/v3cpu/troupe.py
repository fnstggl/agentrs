"""A maker of operations learned where nothing is given: every stored problem has an operation of its own, at places not surely known, behind an unknown readout with noise. ``chorus.py`` with the learned maker of ``maker.py`` in place of a
linear space: u_j = net(x; z_j). The labels speak through the left-out loss of a smooth readout of the two quantities; every problem keeps a few *voices* (places, order of inputs, code) and looks for better ones among many codes of the maker as it is now
(results/swm3/v3cpu/DESIGN_TROUPE.md)"""
import itertools

import numpy as np
import torch

from . import sharpen as SH
from .maker import Maker


def bumps(u, n=6):
    """n smooth waves of a standardised quantity, slower ones first: [...] -> [..., n]"""
    u = u.clamp(-3, 3) * (np.pi / 6.5)
    return torch.stack([torch.ones_like(u)] + [f(m * u) for m in range(1, n // 2 + 1) for f in (torch.sin, torch.cos)][:n - 1], -1)


SIZE = torch.tensor([[(.55 ** (((i + 1) // 2) + ((j + 1) // 2))) for j in range(6)] for i in range(6)]).reshape(-1)


def quick(Z, y, k, noise=(.3, 3.)):
    """Left-out loss of a smooth readout of two quantities in 36 products of waves (slower ones weigh more): ``chorus.left`` at a small part of its price. Z [b, n, 2], y [b, n], k [b] -> [b]"""
    b, n = y.shape
    K = int(k.max())
    dead = torch.arange(K)[None] >= k[:, None]
    O = torch.nn.functional.one_hot(y, K).float() - (~dead / k[:, None])[:, None]
    Z = (Z - Z.mean(1, keepdim=True)) / (Z.std(1, keepdim=True) + 1e-4)
    B = (bumps(Z[..., 0])[..., :, None] * bumps(Z[..., 1])[..., None, :]).flatten(-2) * SIZE
    G, R, L = B.transpose(1, 2) @ B, B.transpose(1, 2) @ O, []
    for s in noise:
        A = torch.linalg.inv(G + s * torch.eye(36))
        BA = B @ A
        h = (BA * B).sum(-1).clamp(max=.98)
        f = O - (O - BA @ R) / (1 - h)[..., None]
        L += [torch.log_softmax((f * t).masked_fill(dead[:, None], -1e4), -1).gather(2, y[..., None])[..., 0].sum(1) for t in SH.SHARP]
    return (np.log(len(L)) - torch.logsumexp(torch.stack(L), 0)) / n


def orders(where):
    return [(a, b) for p, q in where for a, b in itertools.product((tuple(p), tuple(p)[::-1]), (tuple(q), tuple(q)[::-1]))]


class Troupe:
    """``P``: [(inputs, labels, classes, [(pair, pair), ...] likely places)]"""

    def __init__(self, P, M=None, seed=0, rows=128, voices=4, tries=3, **how):
        self.M, self.g, self.rows, self.V, self.tries = M or Maker(seed=seed, **how), torch.Generator().manual_seed(seed), rows, voices, tries
        self.N = min(len(y) for _, y, _, _ in P)
        self.X = [torch.as_tensor(np.asarray(x[:self.N]), dtype=torch.float32) for x, _, _, _ in P]
        self.y = torch.stack([torch.as_tensor(np.asarray(y[:self.N])).long() for _, y, _, _ in P])
        self.k = torch.tensor([k for _, _, k, _ in P])
        self.where = [orders(w) for *_, w in P]
        self.at, self.z = [None] * len(P), [None] * len(P)
        self.like = [torch.full((len(w),), float("nan")) for w in self.where]                # how well every place and order did lately, a row

    @torch.no_grad()
    def look(self, j, codes=64, rows=None, sure=1., every=False):
        """Problem j hears new codes of the maker at some places and orders (likelier ones more often, never tried ones first) on some of its rows and draws its voices by what the labels say; the voices it had stay in the draw"""
        ix = torch.randperm(self.N, generator=self.g)[:rows or self.rows]
        W, S, L, A, e = self.where[j], [], [], [], self.like[j]
        if every or len(W) <= self.tries:
            T = range(len(W))
        else:
            q = torch.where(e.isnan(), 1e3, sure * len(ix) * e)
            q = q + 1 - torch.log(-torch.log(torch.rand(len(W), generator=self.g)))
            T = sorted({*q.topk(self.tries).indices.tolist(), *(self.at[j].tolist() if self.at[j] is not None else ())})
        for a in T:
            s = torch.randn(codes, self.M.z, generator=self.g)
            if self.at[j] is not None:
                s = torch.cat([s, self.z[j][self.at[j] == a]])
            Z = torch.stack([self.M(self.X[j][ix][:, list(v)][None], s[None])[0] for v in W[a]], -1)
            l = -len(ix) * quick(Z, self.y[j, ix].expand(len(s), -1), self.k[j].expand(len(s)))
            now = l.max() / len(ix)
            e[a] = now if e[a].isnan() else .7 * e[a] + .3 * now
            S.append(s), L.append(l), A.append(torch.full((len(s),), a))
        l, at, s = torch.cat(L), torch.cat(A), torch.cat(S)
        i = torch.multinomial(torch.softmax(sure * (l - l.max()), 0).clamp(min=1e-12), self.V, replacement=True, generator=self.g)
        self.at[j], self.z[j] = at[i], s[i]
        return float(l.max()) / len(ix)

    def said(self, J, ix, z):
        """Log probability of the rows of problems J under their voices: z [J, V, code] -> [J, V]"""
        x = [torch.stack([torch.stack([self.X[j][ix][:, list(self.where[j][int(a)][s])] for a in self.at[j]]) for j in J]) for s in (0, 1)]
        V = z.shape[1]
        flat = z.reshape(-1, 1, z.shape[-1])
        Z = torch.stack([self.M(v.reshape(-1, len(ix), 2), flat)[:, 0] for v in x], -1)
        return -len(ix) * quick(Z, self.y[J][:, ix].repeat_interleave(V, 0), self.k[J].repeat_interleave(V)).reshape(len(J), V)

    def learn(self, steps, lr=5e-3, batch=8, hold=.5, codes=64, moves=3, tell=None, blur=0., most=1.):
        """Every step some problems look for voices, then maker and codes follow the gradient. ``hold``: how much a code that is moved is drawn to the prior. ``blur``: the net has to serve
        a whole neighbourhood of every code (share of fresh noise in the code), else the space between the codes means nothing; ``most``: how far the labels are trusted at the end when voices are drawn"""
        o, run = torch.optim.AdamW(self.M.parameters(), lr=lr, weight_decay=1e-4), []
        for t in range(steps):
            for q in o.param_groups:
                q["lr"] = lr * min(1, (t + 1) / 20) * (.52 + .48 * np.cos(np.pi * t / steps))
            J = torch.randperm(len(self.X), generator=self.g)[:batch]
            run.append(np.mean([self.look(int(j), codes, sure=most * min(1., .1 + 1.5 * t / steps)) for j in J]))
            z = torch.stack([self.z[int(j)] for j in J])
            for _ in range(moves):
                z.requires_grad_(True)
                l = self.said(J, torch.randperm(self.N, generator=self.g)[:self.rows], (1 - blur ** 2) ** .5 * z + blur * torch.randn(z.shape, generator=self.g))
                e = l - hold * (z ** 2).sum(-1)
                o.zero_grad()
                (-e.mean() / self.rows).backward()
                torch.nn.utils.clip_grad_norm_(self.M.parameters(), 1.)
                o.step()
                with torch.no_grad():
                    z = (z - .05 * z.grad / (z.grad.norm(dim=-1, keepdim=True) + 1e-9)).detach()
            for j, q in zip(J, z):
                self.z[int(j)] = q
            if tell and (t + 1) % tell == 0:
                print("   ", t + 1, round(float(np.mean(run[-tell:])), 4), flush=True)
        return run

    @torch.no_grad()
    def best(self, j, codes=768):
        """-> places and word of problem j now"""
        self.look(j, codes, every=True)
        ix = torch.arange(self.N)[::max(1, self.N // 256)]
        l = self.said(torch.tensor([j]), ix, self.z[j][None])[0]
        i = int(l.argmax())
        return self.where[j][int(self.at[j][i])], self.word(self.z[j][i])

    def word(self, z):
        return word(self.M, z)


def word(M, z):
    def f(a, b):
        a, b = np.broadcast_arrays(np.asarray(a, np.float32), np.asarray(b, np.float32))
        with torch.no_grad():
            return M(torch.tensor(np.stack([a.ravel(), b.ravel()], -1))[None], z[None, None])[0, 0].double().numpy().reshape(a.shape)
    return f


def birth(M, X, y, k, where, ask, seed=0, codes=384, judge=384, keep=24, moves=25, speak=4, olds=(), hold=1.):
    """A new problem with labels on its first len(y) rows, X in units of these rows. Hypotheses: codes of the maker and old words at every likely place in every order; the likeliest codes are moved by the labels; the best few speak, weighed by the
    left-out loss of the rows heard. -> probabilities at the rows ``ask``, {places: weight}, (place, order), word of the best"""
    from . import chorus as CH
    g, x, n = torch.Generator().manual_seed(seed), torch.as_tensor(np.asarray(X), dtype=torch.float32), len(y)
    ix = torch.randperm(n, generator=g)[:judge]
    t, m, W = torch.as_tensor(np.asarray(y)).long(), len(ix), orders(where)
    slow = lambda Z: torch.cat([CH.left(b, t[ix].expand(len(b), -1), torch.full((len(b),), k)) for b in Z.split(32)])
    H = []                                                                                   # [score a row, order, code or None, old word or None]
    with torch.no_grad():
        for a, (p, q) in enumerate(W):
            z = torch.randn(codes, M.z, generator=g)
            Z = torch.stack([M(x[ix][:, list(v)][None], z[None])[0] for v in (p, q)], -1)
            l = torch.cat([quick(b, t[ix].expand(len(b), -1), torch.full((len(b),), k)) for b in Z.split(128)])
            H += [(float(l[i]), a, z[i]) for i in l.argsort()[:keep]]
    H.sort(key=lambda h: h[0])
    H = H[:keep]
    at, z = torch.tensor([h[1] for h in H]), torch.stack([h[2] for h in H])
    rows = [torch.stack([x[ix][:, list(W[int(a)][s])] for a in at]) for s in (0, 1)]
    best, bz = torch.full((len(z),), float("inf")), z.clone()
    z = z.clone().requires_grad_(True)
    o = torch.optim.Adam([z], lr=.08)
    for i in range(moves + 1):
        Z = torch.stack([M(r, z[:, None])[:, 0] for r in rows], -1)
        l = quick(Z, t[ix].expand(len(z), -1), torch.full((len(z),), k)) + hold * (z ** 2).sum(-1) / 2 / m
        with torch.no_grad():
            up = l < best
            best, bz = torch.where(up, l, best), torch.where(up[:, None], z, bz)
        o.zero_grad()
        l.sum().backward()
        o.step()
    with torch.no_grad():
        cols = [torch.stack([M(x[:, list(W[int(a)][s])][None], c[None, None])[0, 0] for s in (0, 1)], -1) for a, c in zip(at, bz)]
        place, words = at.tolist(), [word(M, c) for c in bz]
        for w in olds:
            for a, (p, q) in enumerate(W):
                cols.append(torch.as_tensor(np.stack([w(x[:, v[0]].numpy(), x[:, v[1]].numpy()) for v in (p, q)], -1), dtype=torch.float32))
                place.append(a), words.append(w)
        cols = torch.stack(cols)
        if olds:                                                                             # many old words: the quick loss first
            l = torch.cat([quick(b, t[ix].expand(len(b), -1), torch.full((len(b),), k)) for b in cols[:, ix].split(128)])
            i = l.argsort()[:2 * keep]
            cols, place, words = cols[i], [place[j] for j in i], [words[j] for j in i]
        s = slow(cols[:, ix])
    w = torch.softmax(-n * s, 0)
    top = w.argsort(descending=True)[:speak]
    w = (w[top] / w[top].sum()).numpy()
    X = np.asarray(X, np.float32)
    P = sum(b * SH.readout(np.c_[cols[i][:n].numpy(), X[:n]], np.asarray(y), k, np.c_[cols[i][ask].numpy(), X[ask]]) for b, i in zip(w, top) if b > .02) / max(1e-9, sum(b for b in w if b > .02))
    say = {}
    for b, i in zip(w, top):
        q = frozenset(map(frozenset, W[place[i]]))
        say[q] = say.get(q, 0) + float(b)
    return P, say, W[place[int(top[0])]], words[int(top[0])]
