"""Operations learned from a stream of problems, many independent streams at once (R000056/F104; the CPU worker's V80 is the same idea on twelve worlds, this is my own code and my own world).

A stream has four hidden operations: functions of two numbers, half of them drawn afresh, so nobody can know them. Every problem uses two of them on two pairs of its columns, with a readout, columns and classes of its own. Nothing is said.
  alone     the first four problems, each by itself: which four columns matter (networks, columns shuffled), then three pairings x several starts of a net made of two small functions and a readout; the one that foretells kept-back rows best
  joined    of the eight functions found, the four that explain the four problems best together become the WORDS of the stream
  explain   which two words on which ordered pairs of columns foretell the labels of a problem best (every row left out); all pairs are listed
  ripen     all words move together on the problems explained so far; a state is kept only if it foretells kept-back rows better
Shapes: S streams, T words; a word is a small network 2 -> H -> H -> 1."""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch

C, D, H, ROWS, ASKED, KEPT = 4, 10, 48, 1024, 512, 128
PAIRS = torch.tensor(list(itertools.permutations(range(D), 2)))                              # ordered pairs of columns
WIDTHS, SHARP, NOISE = (.2, .5, 1.2), (2., 5., 10.), .1
KNOWN = (lambda a, b: np.arctan2(a, b), lambda a, b: np.sin(2 * a + .7 * b), lambda a, b: a * np.exp(-b ** 2 / 2), lambda a, b: np.maximum(a, 2 * b),
         lambda a, b: np.sqrt(a ** 2 + b ** 2), lambda a, b: np.minimum(np.abs(a), np.abs(b)), lambda a, b: a * b, lambda a, b: np.cos(a - b))


# ---------------------------------------------------------------- the world
def operation(r):
    if r.random() < .5:
        return KNOWN[int(r.integers(len(KNOWN)))]
    W, p, o = r.normal(0, .9, (10, 2)), r.uniform(0, 6.3, 10), r.normal(0, 1, 10)
    return lambda a, b: np.sin(a[..., None] * W[:, 0] + b[..., None] * W[:, 1] + p) @ o


def operations(seed, s):
    """Four operations of a stream, none a readable copy of another"""
    r, x = np.random.default_rng([seed, s, 1]), np.random.default_rng(0).normal(size=(2, 2000))
    out, v = [], []
    while len(out) < 4:
        f = operation(r)
        z = f(*x)
        z = (z - z.mean()) / z.std()
        w = f(*x[::-1])
        w = (w - w.mean()) / w.std()
        if all(max(abs(np.mean(z * u)), abs(np.mean(w * u))) < .7 for u in v):
            out.append(f), v.append(z)
    return out


def problem(ops, two, key, n=ROWS + ASKED):
    """-> inputs [n, D] (zero beyond d), labels, classes, columns, the two operations' values"""
    r = np.random.default_rng(key)
    while True:
        d, k = int(r.integers(6, D + 1)), int(r.integers(2, C + 1))
        X = r.normal(0, 1, (n, D)).astype(np.float32)
        X[:, d:] = 0
        c = r.permutation(d)[:4]
        q = np.stack([ops[two[j]](X[:, c[2 * j]], X[:, c[2 * j + 1]]) for j in (0, 1)], 1)
        q = ((q - q.mean(0)) / q.std(0)).clip(-4, 4)
        W, o, p = r.normal(0, 1.2, (12, 2)), r.normal(0, 1, 12), r.uniform(0, 6.3, 12)
        s = np.sin(q @ W.T + p) @ o
        y = np.searchsorted(np.quantile(s, np.arange(1, k) / k), s)
        if np.bincount(y[:8], minlength=k).max() < 8:
            return X, y, d, k, c, q.astype(np.float32)


def balanced(r, n):
    """n problems' pairs of operations; every four problems use every operation twice"""
    out = []
    while len(out) < n:
        a = r.permutation(4)
        b = r.permutation(4)
        out += [(int(a[0]), int(a[1])), (int(a[2]), int(a[3])), (int(b[0]), int(b[1])), (int(b[2]), int(b[3]))]
    return out[:n]


class Problems:
    """[S, P, ...] problems of S streams on the card"""

    def __init__(self, seed, streams, P, part, dev="cuda", n=ROWS + ASKED, foreign=False):
        got = []
        for s in streams:
            ops, two = operations(seed, s + 100000 * foreign), balanced(np.random.default_rng([seed, s, 2, part]), P)
            got += [(*problem(ops, two[i], [seed, s, 3 + part, i], n), two[i]) for i in range(P)]
        S = len(streams)
        t = lambda j, ty=None: torch.as_tensor(np.stack([np.asarray(g[j]) for g in got]), device=dev).view(S, P, *np.shape(got[0][j]))
        self.X, self.y, self.d, self.k, self.columns, self.q, self.two = t(0), t(1).long(), t(2), t(3), t(4), t(5), t(6)
        self.S, self.P, self.dev = S, P, dev

    def rows(self, a, b):
        """The same problems, other rows of them"""
        new = object.__new__(Problems)
        new.__dict__.update(self.__dict__)
        new.X, new.y, new.q = self.X[:, :, a:b], self.y[:, :, a:b], self.q[:, :, a:b]
        return new


# ---------------------------------------------------------------- small networks, many at once
def linear(M, a, b, g, gain=2.0):
    return (torch.randn(M, a, b, device="cuda", generator=g) * math.sqrt(gain / a)).requires_grad_(), (torch.randn(M, 1, b, device="cuda", generator=g) * .3).requires_grad_()


def words(M, g):
    """M functions of two numbers"""
    return [*linear(M, 2, H, g), *linear(M, H, H, g), *linear(M, H, 1, g, 1.0)]


def say(P, x):
    """[M, n, 2] -> [M, n]"""
    h = torch.nn.functional.gelu(torch.baddbmm(P[1], x, P[0]))
    h = torch.nn.functional.gelu(torch.baddbmm(P[3], h, P[2]))
    return torch.baddbmm(P[5], h, P[4])[..., 0]


def unit(v):
    return ((v - v.mean(-1, keepdim=True)) / (v.std(-1, keepdim=True) + 1e-4)).clamp(-6, 6)


def descend(P, loss, steps, lr, wd=.01):
    """``loss`` (step) -> [models]; every model has its own problem, so their sum is descended"""
    o = torch.optim.AdamW([dict(params=[p for p in P if p.shape[1] > 1], weight_decay=wd), dict(params=[p for p in P if p.shape[1] == 1], weight_decay=0.)], lr=lr, betas=(.9, .98), fused=True)
    for t in range(steps):
        for q in o.param_groups:
            q["lr"] = lr * min(1, (t + 1) / 20) * (.02 + .98 * (.5 + .5 * math.cos(math.pi * t / steps)))
        with torch.enable_grad():
            l = loss(t).sum()
        o.zero_grad()
        l.backward()
        o.step()


def ce(z, y, k):
    """[M, n, C] scores -> mean loss [M]"""
    no = torch.arange(C, device=z.device)[None, None] >= k[:, None, None]
    return -torch.log_softmax(z.masked_fill(no, -1e9), 2).gather(2, y[..., None])[..., 0].mean(1)


# ---------------------------------------------------------------- the first problems, alone
@torch.no_grad()
def relevant(X, y, k, d, nets):
    """[M, 4] the columns whose shuffling costs networks most. ``nets``: (X, y, k, questions) -> log probabilities"""
    M, n, g = len(X), 512, torch.Generator("cuda").manual_seed(5)
    Q = X[:, :n][:, None].repeat(1, D + 1, 1, 1)
    for c in range(D):
        Q[:, c + 1, :, c] = Q[:, c + 1, torch.randperm(n, device="cuda", generator=g), c]
    a = nets(X, y, k, Q.flatten(1, 2)).view(M, D + 1, n, C)
    l = -a.gather(3, y[:, None, :n, None].expand(-1, D + 1, -1, -1))[..., 0].mean(2)
    return (l[:, 1:] - l[:, :1]).masked_fill(torch.arange(D, device="cuda")[None] >= d[:, None], -1e9).topk(4, 1).indices.sort(1).values


PAIRINGS = torch.tensor([[0, 1, 2, 3], [0, 2, 1, 3], [0, 3, 1, 2]])


def alone(X, y, k, cols, starts=4, steps=900, seed=0):
    """Every problem by itself -> functions (for 2 M words), their columns [M, 4], kept-back loss [M]"""
    M, g = len(X), torch.Generator("cuda").manual_seed(seed)
    N = M * 3 * starts
    c = cols[:, PAIRINGS.cuda()].repeat_interleave(starts, 1).flatten(0, 1)                  # [N, 4]
    up = lambda v: v.repeat_interleave(3 * starts, 0)
    x = up(X[:, :ROWS]).gather(2, c[:, None].expand(-1, ROWS, -1))
    yy, kk, cut = up(y[:, :ROWS]), up(k), ROWS - KEPT
    W, R = words(2 * N, g), [*linear(N, 2, H, g), *linear(N, H, H, g), *linear(N, H, C, g, .1)]

    def f(x):
        v = say(W, torch.stack([x[..., :2], x[..., 2:]], 1).flatten(0, 1))
        v = unit(v).view(N, 2, -1).transpose(1, 2)
        h = torch.nn.functional.gelu(torch.baddbmm(R[1], v, R[0]))
        h = torch.nn.functional.gelu(torch.baddbmm(R[3], h, R[2]))
        return torch.baddbmm(R[5], h, R[4])

    def loss(t):
        i = torch.randint(cut, (N, 256), device="cuda", generator=g)
        return ce(f(x.gather(1, i[..., None].expand(-1, -1, 4))), yy.gather(1, i), kk)
    descend([*W, *R], loss, steps, 5e-3)
    with torch.no_grad():
        l = ce(f(x[:, cut:]), yy[:, cut:], kk).view(M, -1)
        best, j = l.min(1)
        i = torch.arange(M, device="cuda") * 3 * starts + j
        two = (i[:, None] * 2 + torch.arange(2, device="cuda")).flatten()
        return [p.detach()[two].clone() for p in W], c[i], best


# ---------------------------------------------------------------- evidence
def left_out(V, y, k, on=None):
    """Mean loss of every row foretold by the others from quantities V [B, n, q]; kernel readout, its settings weighed by their evidence -> [B]"""
    n = V.shape[1]
    d = ((V[:, :, None] - V[:, None]) ** 2).sum(-1)
    no = torch.arange(C, device=V.device)[None, None] >= k[:, None, None]
    Y = (torch.nn.functional.one_hot(y, C).to(V.dtype) - 1 / k[:, None, None]).masked_fill(no, 0)
    L, I = [], NOISE * torch.eye(n, device=V.device)
    for w in WIDTHS if n > 32 else WIDTHS[1:]:
        A = torch.cholesky_inverse(torch.linalg.cholesky(torch.exp(-d / (2 * w * w)) + I))
        f = Y - (A @ Y) / A.diagonal(dim1=1, dim2=2)[..., None]
        L += [torch.log_softmax((f * t).masked_fill(no, -1e9), 2).gather(2, y[..., None])[..., 0].sum(1) for t in SHARP]
    return (math.log(len(L)) - torch.logsumexp(torch.stack(L), 0)) / n


@torch.no_grad()
def scored(V, y, k, room=2 ** 24):
    """left_out for sets of quantities: V [M, sets, n, q], y [M, n], k [M] -> [M, sets]"""
    M, N = V.shape[:2]
    chunk = max(room // V.shape[2] ** 2, 1)
    V, r = V.flatten(0, 1), torch.arange(M, device=V.device).repeat_interleave(N)
    return torch.cat([left_out(V[i], y[r[i]], k[r[i]]) for i in torch.arange(M * N, device=V.device).split(chunk)]).view(M, N)


@torch.no_grad()
def joined(W, X, y, k, cols, P, T=4, rows=256):
    """W: 2 P functions of every stream (problem by problem), X [S P, ..]. -> the T words of every stream, for every problem its two words with their columns"""
    M, S, N = len(X), len(X) // P, 2 * P
    x = X[:, :rows].gather(2, cols[:, None].expand(-1, rows, -1))                            # [M, rows, 4]
    lib = [p.view(S, N, *p.shape[1:]).repeat_interleave(P, 0).flatten(0, 1) for p in W]      # the N functions of the stream for each of its problems
    V = []
    for q in (0, 1):
        for turn in (0, 1):
            z = x[..., [2 * q + turn, 2 * q + 1 - turn]]
            V.append(unit(say(lib, z.repeat_interleave(N, 0))).view(M, N, rows))
    a, b = torch.stack(V[:2], 2).flatten(1, 2), torch.stack(V[2:], 2).flatten(1, 2)          # [M, 2 N, rows]: word * 2 + turned
    two = torch.stack([a[:, :, None].expand(-1, -1, 2 * N, -1), b[:, None].expand(-1, 2 * N, -1, -1)], -1).flatten(1, 2)
    L = scored(two, y[:, :rows], k).view(M, 2 * N, 2 * N)
    sets = list(itertools.combinations(range(N), T))
    tot = torch.stack([L[:, [2 * w + o for w in s for o in (0, 1)]][:, :, [2 * w + o for w in s for o in (0, 1)]].flatten(1).amin(1).view(S, P).sum(1) for s in sets], 1)
    pick = torch.tensor(sets, device="cuda")[tot.argmin(1)]                                  # [S, T]
    words_ = [p.view(S, N, *p.shape[1:])[torch.arange(S, device="cuda")[:, None], pick].flatten(0, 1).clone() for p in W]
    sub = pick.repeat_interleave(P, 0)
    at = (sub[..., None] * 2 + torch.arange(2, device="cuda")).flatten(1)
    l = L.gather(1, at[..., None].expand(-1, -1, 2 * N)).gather(2, at[:, None].expand(-1, 2 * T, -1)).flatten(1)
    v, j = l.min(1)
    i = torch.stack([j // (2 * T), j % (2 * T)], 1)                                          # word * 2 + turned, numbers within the T words
    w, t = i // 2, i % 2
    c = torch.stack([torch.where((t[:, q] == 1)[:, None], cols[:, [2 * q + 1, 2 * q]], cols[:, [2 * q, 2 * q + 1]]) for q in (0, 1)], 1)
    return words_, (w, c), v


@torch.no_grad()
def explain(W, T, X, y, k, d, rows=192, best=3, chunk=8):
    """W: T words of each of M problems [M T, ..]. Every word on every ordered pair of columns; the ``best`` single ones, each completed by the best second on other columns -> words [M, 2], columns [M, 2, 2], loss"""
    A, B, L_, pairs = [], [], [], PAIRS.cuda()
    N = T * len(pairs)
    for i in torch.arange(len(X), device="cuda").split(chunk):
        m, r = len(i), torch.arange(len(i), device="cuda")
        x = X[i, :rows][:, :, pairs].permute(0, 2, 1, 3)                                     # [m, pairs, rows, 2]
        w = [p.view(-1, T, *p.shape[1:])[i].flatten(0, 1) for p in W]
        V = unit(say(w, x.flatten(1, 2).repeat_interleave(T, 0)).view(m, N, -1))
        bad = (pairs[None] >= d[i][:, None, None]).any(2).repeat(1, T)
        one = scored(V[..., None], y[i, :rows], k[i]).masked_fill(bad, 1e9)
        got = []
        for q in one.topk(best, 1, largest=False).indices.unbind(1):
            two = scored(torch.stack([V[r, q][:, None].expand_as(V), V], -1), y[i, :rows], k[i])
            same = (pairs[q % len(pairs)].sort(1).values[:, None] == pairs[None].sort(2).values).all(2).repeat(1, T)
            v, j = two.masked_fill(bad | same, 1e9).min(1)
            got.append((v, q, j))
        v, q, j = (torch.stack(z, 1) for z in zip(*got))
        b = v.argmin(1)
        q, j = q[r, b], j[r, b]
        A.append(torch.stack([q // len(pairs), j // len(pairs)], 1)), B.append(torch.stack([pairs[q % len(pairs)], pairs[j % len(pairs)]], 1)), L_.append(v[r, b])
    return torch.cat(A), torch.cat(B), torch.cat(L_)


def used(W, T, w, c, X):
    """Values of the words a problem uses. W [S T, ..]; w [S, P, 2], c [S, P, 2, 2], X [S, P, n, D] -> [S, P, n, 2]"""
    S, P, n = X.shape[:3]
    x = torch.stack([X.gather(3, c[:, :, q, None].expand(-1, -1, n, -1)) for q in (0, 1)], 2)      # [S, P, 2, n, 2]
    j = (torch.arange(S, device=X.device)[:, None, None] * T + w).flatten()
    return unit(say([p[j] for p in W], x.flatten(0, 2)).view(S, P, 2, n)).transpose(2, 3)


def ripen(W, T, kin, steps=400, lr=2e-3, rows=256, at_once=2, every=50, seed=0):
    """``kin``: (words [S, P, 2], columns [S, P, 2, 2], X [S, P, ROWS, D], y, k). -> moved words, kept-back loss at every look [looks, S]"""
    w, c, X, y, k = kin
    S, P, g, r = len(w), w.shape[1], torch.Generator("cuda").manual_seed(seed), torch.arange(len(w), device="cuda")
    W = [p.detach().clone().requires_grad_() for p in W]
    cut = ROWS - KEPT
    x = torch.stack([X[:, :, :ROWS].gather(3, c[:, :, q, None].expand(-1, -1, ROWS, -1)) for q in (0, 1)], 2)      # only the columns in use

    def loss(i, at):
        """[S, a] problems, [S, a, n] rows -> [S]"""
        a, n = at.shape[1:]
        z = x[r[:, None], i].gather(3, at[:, :, None, :, None].expand(-1, -1, 2, -1, 2))
        j = (r[:, None, None] * T + w[r[:, None], i]).flatten()
        v = say([p[j] for p in W], z.flatten(0, 2)).view(S * a, 2, n)
        return left_out(unit(v).transpose(1, 2), y[r[:, None], i].gather(2, at).flatten(0, 1), k[r[:, None], i].flatten()).view(S, a).mean(1)

    @torch.no_grad()
    def kept():
        """Kept-back rows, foretold among 256 rows of which they are half: the same measure for every state"""
        at = torch.cat([torch.arange(KEPT, device="cuda"), torch.arange(cut, ROWS, device="cuda")])[None].expand(S, 1, -1)
        return torch.stack([loss(torch.full((S, 1), p, device="cuda"), at) for p in range(P)]).mean(0)
    best, state, log = kept(), [p.detach().clone() for p in W], []
    log.append(best)
    o = torch.optim.Adam(W, lr=lr, fused=True)
    for t in range(steps):
        for q in o.param_groups:
            q["lr"] = lr * min(1, (t + 1) / 20) * (.02 + .98 * (.5 + .5 * math.cos(math.pi * t / steps)))
        i = torch.rand(S, P, device="cuda", generator=g).topk(min(at_once, P), 1).indices
        at = torch.rand(S, i.shape[1], cut, device="cuda", generator=g).topk(rows, 2).indices
        with torch.enable_grad():
            l = loss(i, at).sum()
        o.zero_grad()
        l.backward()
        n = torch.stack([p.grad.view(S, -1).square().sum(1) for p in W]).sum(0).sqrt()       # every stream is clipped for itself
        for p in W:
            p.grad.mul_((1 / n.clamp(min=1)).repeat_interleave(T).view(-1, *(1,) * (p.dim() - 1)))
        o.step()
        if (t + 1) % every == 0:
            e = kept()
            log.append(e)
            won = e < best
            best = torch.where(won, e, best)
            for p, q in zip(W, state):
                m = won.repeat_interleave(T).view(-1, *(1,) * (p.dim() - 1))
                q.copy_(torch.where(m, p.detach(), q))
    return state, torch.stack(log)


# ---------------------------------------------------------------- a fresh problem
@torch.no_grad()
def baked(W):
    """The scale of a word fixed once, on a common sample of inputs: no row of a problem changes it"""
    x = torch.randn(1, 8192, 2, device="cuda", generator=torch.Generator("cuda").manual_seed(3))
    v = torch.cat([say([p[i] for p in W], x.expand(len(i), -1, -1)) for i in torch.arange(len(W[0]), device="cuda").split(64)])
    m, s = v.mean(1)[:, None, None], v.std(1)[:, None, None] + 1e-4
    return [*W[:4], W[4] / s, (W[5] - m) / s]


@torch.no_grad()
def values(W, T, X):
    """W: T words of each of M problems, or per problem a list of T functions. X [M, n, D] -> [M, T x pairs, n]"""
    M, n, pairs = len(X), X.shape[1], PAIRS.cuda()
    x = X[:, :, pairs].permute(0, 2, 1, 3)
    if torch.is_tensor(W[0]):
        return say(W, x.flatten(1, 2).repeat_interleave(T, 0)).view(M, -1, n).clamp(-6, 6)
    r, z, out = np.random.default_rng(3).normal(size=(2, 8192)), x.cpu().numpy().astype(float), []
    for m in range(M):
        for f in W[m]:
            v = f(*r)
            out.append(((f(z[m, ..., 0], z[m, ..., 1]) - v.mean()) / v.std()).clip(-6, 6))
    return torch.as_tensor(np.stack(out).reshape(M, -1, n), dtype=torch.float32, device="cuda")


@torch.no_grad()
def search(V, y, k, bad, best=24, K=64):
    """V [M, N, n]: the ``best`` single quantities, each with every second one on another pair of columns -> the K best sets [M, K, 2], their mean left-out loss, how many sets there are"""
    M, N, n = V.shape
    P, r = len(PAIRS), torch.arange(M, device=V.device)
    two = PAIRS.cuda().sort(1).values
    code = (two[:, 0] * D + two[:, 1]).repeat(N // P)                                        # the unordered pair of a quantity
    one = scored(V[..., None], y, k).masked_fill(bad, 1e9)
    top = one.topk(best, 1, largest=False).indices
    place = torch.full((M, N), best, device=V.device).scatter(1, top, torch.arange(best, device=V.device).expand(M, -1))
    L, few = [], max(1, 2 ** 20 // (M * N * n))
    for a in range(0, best, few):
        q = top[:, a:a + few]                                                                # [M, few]
        l = scored(torch.stack([V[r[:, None], q][:, :, None].expand(-1, -1, N, -1), V[:, None].expand(-1, q.shape[1], -1, -1)], -1).flatten(1, 2), y, k).view(M, -1, N)
        L.append(l.masked_fill(bad[:, None] | bad[r[:, None], q][..., None] | (code[q][..., None] == code[None, None]) | (place[:, None] < torch.arange(a, a + q.shape[1], device=V.device)[None, :, None]), 1e9))
    l, i = torch.cat(L, 1).flatten(1).topk(K, 1, largest=False)
    c = (~bad).sum(1).double()
    return torch.stack([top.gather(1, i // N), i % N], 2), l, (c * c / 2).log().float()


@torch.no_grad()
def foretell(V, y, k, Q):
    """V [B, n, q], Q [B, a, q] -> log probabilities [B, a, C]; kernel readouts, their settings weighed by the rows left out"""
    n = V.shape[1]
    d, e = ((V[:, :, None] - V[:, None]) ** 2).sum(-1), ((Q[:, :, None] - V[:, None]) ** 2).sum(-1)
    no = torch.arange(C, device=V.device)[None, None] >= k[:, None, None]
    Y = (torch.nn.functional.one_hot(y, C).to(V.dtype) - 1 / k[:, None, None]).masked_fill(no, 0)
    L, P, I = [], [], NOISE * torch.eye(n, device=V.device)
    for w in WIDTHS if n > 32 else WIDTHS[1:]:
        A = torch.cholesky_inverse(torch.linalg.cholesky(torch.exp(-d / (2 * w * w)) + I))
        f, g = Y - (A @ Y) / A.diagonal(dim1=1, dim2=2)[..., None], torch.exp(-e / (2 * w * w)) @ (A @ Y)
        for t in SHARP:
            L.append(torch.log_softmax((f * t).masked_fill(no, -1e9), 2).gather(2, y[..., None])[..., 0].sum(1))
            P.append(torch.log_softmax((g * t).masked_fill(no, -1e9), 2))
    return torch.logsumexp(torch.stack(P) + torch.log_softmax(torch.stack(L), 0)[:, :, None, None], 0)


@torch.no_grad()
def raw(X, d):
    """All sets of one to four columns, the others zero, one scale for all sizes -> [M, sets, n, D], which do not exist"""
    s = [c for r in (1, 2, 3, 4) for c in itertools.combinations(range(D), r)]
    m = torch.zeros(len(s), D, device=X.device)
    for i, c in enumerate(s):
        m[i, list(c)] = 1 / math.sqrt(len(c))
    return X[:, None] * m[None, :, None], ((m > 0)[None] & (torch.arange(D, device=X.device)[None] >= d[:, None])[:, None]).any(2)


def mixed(P, w):
    """P [M, K, a, C] log probabilities, w [M, K] log weights"""
    return torch.logsumexp(P + torch.log_softmax(w, 1)[:, :, None, None], 1)


def folds(V, y, k, width=16, steps=120, lr=2e-2, parts=4):
    """Another score for the same sets: V [B, n, q], y [B, n], k [B] -> [B] mean loss of rows kept back by small networks, four parts, each fitted on the other three"""
    B, n = V.shape[:2]
    g = torch.Generator("cuda").manual_seed(11)
    part = (torch.arange(n, device="cuda") % parts)[None].expand(parts, -1) == torch.arange(parts, device="cuda")[:, None]
    away = part.repeat(B, 1)                                                                 # [B parts, n]
    up = lambda v: v.repeat_interleave(parts, 0)
    x, yy, kk, M = up(V), up(y), up(k), B * parts
    no = torch.arange(C, device="cuda")[None, None] >= kk[:, None, None]
    P = [*linear(M, V.shape[2], width, g), *linear(M, width, width, g), *linear(M, width, C, g, .1)]

    def each():
        h = torch.nn.functional.gelu(torch.baddbmm(P[1], x, P[0]))
        h = torch.nn.functional.gelu(torch.baddbmm(P[3], h, P[2]))
        return -torch.log_softmax(torch.baddbmm(P[5], h, P[4]).masked_fill(no, -1e9), 2).gather(2, yy[..., None])[..., 0]
    descend(P, lambda t: (each() * ~away).sum(1) / (~away).sum(1), steps, lr, wd=.1)
    with torch.no_grad():
        return ((each() * away).sum(1).view(B, parts).sum(1) / n).detach()
