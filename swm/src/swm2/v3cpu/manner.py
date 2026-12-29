"""Learning a kind of operation from the paid labels of past problems alone. u(x) = features(x) . w, w = m + L z, z normal: without experience a smooth random field (the generic reader), with experience the mean and the covariance of w
are those that make the labels of past problems likely (Monte Carlo EM: every past problem keeps its z, moved by elliptical slices, so nothing but labels is used). This is conventional empirical Bayes with a full covariance; it is the
rival that a learned network has to beat, and the null hypothesis that a kind is no more than which directions of w vary together"""
import copy

import numpy as np
import torch

from .kinds import BINS, C


class Manner:
    def __init__(self, D=192, seed=0, lengths=(.5, 1., 2.)):
        r = np.random.default_rng(seed)
        self.W = torch.tensor(r.normal(size=(2, D)) / r.choice(lengths, D), dtype=torch.float32)
        self.b = torch.tensor(r.uniform(0, 2 * np.pi, D), dtype=torch.float32)
        self.m, self.L, self.D, self.s = torch.zeros(D), torch.eye(D), D, 0.

    def see(self, x):
        return torch.cos(torch.as_tensor(x) @ self.W + self.b) * (2 / self.D) ** .5

    def maps(self, x):
        """u at rows x = A z + off, z normal: [problems, rows, D], [problems, rows]"""
        F = self.see(x)
        return F @ self.L, F @ self.m

    def copy(self):
        return copy.deepcopy(self)


class Pointwise:
    """The control of R000080/F129: at every single row the very forecast of ``M`` before any label (same mean, same variance), but what one row says about another is taken from ``other`` (the mixed past at equal practice)"""

    def __init__(self, M, other):
        self.M, self.other, self.D, self.s = M, other, M.D, 0.

    def maps(self, x):
        (A, off), (B, _) = self.M.maps(x), self.other.maps(x)
        return B * A.norm(dim=-1, keepdim=True) / B.norm(dim=-1, keepdim=True), off


def fits(u, cu):
    """Probabilities of given labels' curves: u [B, K, n], cu [B, n, BINS] -> [B, K, n]"""
    z = (u.clamp(-4, 4) + 4) * (BINS - 1) / 8
    i = z.long().clamp(max=BINS - 2)
    c = cu[:, None].expand(-1, u.shape[1], -1, -1)
    a, b = c.gather(-1, i[..., None])[..., 0], c.gather(-1, i[..., None] + 1)[..., 0]
    return a + (z - i) * (b - a)


def heard(D, at):
    """The curve of the label that came, rows ``at``: [B, n, BINS]"""
    y = torch.as_tensor(D["y"][:, at]).long()
    return torch.as_tensor(D["curves"][:, at]).gather(2, y[:, :, None, None].expand(-1, -1, 1, BINS))[:, :, 0]


def blurred(cu, s):
    """Curves for u + s * normal noise: what the features cannot follow (steps, edges)"""
    if not s:
        return cu
    k = torch.arange(-8, 9, dtype=torch.float32) * 8 / (BINS - 1)
    k = torch.exp(-k ** 2 / 2 / s ** 2)
    f = torch.nn.functional.pad(cu.reshape(-1, 1, BINS), (8, 8), mode="replicate")
    return torch.nn.functional.conv1d(f, (k / k.sum())[None, None]).reshape(cu.shape)


def spoken(z, A, off, curves):
    """Forecast of every class at the questions, the mean over particles: curves [B, q, C, BINS] -> [B, q, C]"""
    u = z @ A.transpose(1, 2) + off[:, None]
    return torch.stack([fits(u, curves[:, :, c]).mean(1) for c in range(C)], 2)


def answers(M, D, labels, ask, y=None, K=32, steps=320, keep=8, seed=0, start=None, upto=None):
    """Probabilities of every class at rows ``ask`` after ``labels`` rows; ``y`` other replies than the stored ones; ``start`` particles to go on from (and ``steps`` then counts the further steps) -> [B, q, C], particles, and with
    ``upto`` the log probability [B] that was given to the labels of rows ``labels`` to ``upto`` before they were heard"""
    g = torch.Generator().manual_seed(seed)
    A, off = M.maps(D["x"])
    z = torch.randn(len(A), K, M.D, generator=g) if start is None else start
    p, cq, H = torch.zeros(len(A), ask.stop - ask.start, C), torch.as_tensor(D["curves"][:, ask]), D if y is None else {**D, "y": y}
    said, block = [], slice(labels, upto or labels)
    ahead = heard(H, block) if upto else None
    if labels:
        cu = heard(H, slice(0, labels))
        z, _ = slices(z, A[:, :labels], off[:, :labels], cu, steps // 2, g)
    for _ in range(keep):
        z = slices(z, A[:, :labels], off[:, :labels], cu, steps // (2 * keep), g)[0] if labels else torch.randn(z.shape, generator=g)
        p += spoken(z, A[:, ask], off[:, ask], cq) / keep
        if upto:
            said.append(fits(z @ A[:, block].transpose(1, 2) + off[:, None, block], ahead).log().sum(-1))
    return p.numpy(), z, torch.logsumexp(torch.cat(said, 1), 1).numpy() - np.log(keep * z.shape[1]) if upto else None


def slices(z, A, off, cu, steps, g, trust=1.):
    """Elliptical slices of z [B, K, D]; u = off + z A', A [B, n, D], off [B, n]"""
    say = lambda u: trust * fits(u + off[:, None], cu).log().sum(-1)
    u = z @ A.transpose(1, 2)
    now = say(u)
    for _ in range(steps):
        e = torch.randn(z.shape, generator=g)
        ue, level = e @ A.transpose(1, 2), now + torch.rand(now.shape, generator=g).log()
        t = torch.rand(now.shape, generator=g) * 2 * np.pi
        lo, hi, open_ = t - 2 * np.pi, t.clone(), torch.ones_like(now, dtype=torch.bool)
        best, bu, bl = torch.zeros_like(now), u.clone(), now.clone()
        for _ in range(12):
            c, s = torch.cos(t)[..., None], torch.sin(t)[..., None]
            v = u * c + ue * s
            l = say(v)
            ok = open_ & (l > level)
            best, bl = torch.where(ok, t, best), torch.where(ok, l, bl)
            bu = torch.where(ok[..., None], v, bu)
            open_ &= ~ok
            if not open_.any():
                break
            lo, hi = torch.where(t < 0, t, lo), torch.where(t >= 0, t, hi)
            t = torch.where(open_, lo + torch.rand(now.shape, generator=g) * (hi - lo), t)
        z = z * torch.cos(best)[..., None] + e * torch.sin(best)[..., None]
        u, now = bu, bl
    return z, now


def read(M, D, labels, ask, K=32, steps=160, keep=4, seed=0, trust=1., whole=False):
    """After ``labels`` rows of every problem: probabilities of the labels at rows ``ask`` -> mean loss per problem"""
    g = torch.Generator().manual_seed(seed)
    A, off = M.maps(D["x"])
    B = len(A)
    z = torch.randn(B, K, M.D, generator=g)
    p = torch.zeros(B, ask.stop - ask.start)
    cq = blurred(heard(D, ask), M.s)
    if labels:
        cu = blurred(heard(D, slice(0, labels)), M.s)
        z, _ = slices(z, A[:, :labels], off[:, :labels], cu, steps // 2, g, trust)
    for _ in range(keep):
        if labels:
            z, _ = slices(z, A[:, :labels], off[:, :labels], cu, steps // (2 * keep), g, trust)
        else:
            z = torch.randn(B, K, M.D, generator=g)
        p += fits(z @ A[:, ask].transpose(1, 2) + off[:, None, ask], cq).mean(1) / keep
    return p if whole else -p.clamp(min=1e-6).log().mean(1).numpy()


def practise(M, D, rounds=60, K=6, steps=8, weight=24., seed=0, held=10, check=10, full=True, over=1.):
    """EM over past problems. ``weight``: how many problems the generic covariance counts for. A tenth of the past problems is only forecast (second half of their labels from the first) and says when to stop -> learned Manner, book"""
    g, B, n = torch.Generator().manual_seed(seed), len(D["y"]), D["rows"]
    own, off_ = [i for i in range(B) if i % held], [i for i in range(B) if i % held == 0]
    cut = lambda i: {q: (v[i] if isinstance(v, np.ndarray) and len(v) == B else v) for q, v in D.items()}
    P, O, M = cut(own), cut(off_), M.copy()
    F, cu, z = M.see(P["x"][:, :n]), blurred(heard(P, slice(0, n)), M.s), torch.randn(len(own), K, M.D, generator=g)
    ex = lambda M: float(read(M, O, n // 2, slice(n // 2, n), K=16, steps=80, seed=1).mean())
    book = [(0, ex(M))]
    best = (book[0][1], M.copy())
    for t in range(1, rounds + 1):
        z, _ = slices(z, F @ M.L, F @ M.m, cu, steps, g)
        w = (M.m + z @ M.L.T).reshape(-1, M.D)
        s, N = w - (m := w.sum(0) / (len(w) + K * weight / 4)), len(own)
        if full:
            V = (weight * torch.eye(M.D) + s.T @ s / K) / (weight + N)
        else:                                                                                # thin: one size for every length scale
            m, V = torch.zeros(M.D), torch.diag(torch.full((M.D,), float((weight + (w ** 2).mean() * N) / (weight + N))))
        if over > 1 and t <= .7 * rounds:                                                    # a step beyond the EM step, along the line of covariances
            Li = torch.linalg.solve_triangular(M.L, torch.eye(M.D), upper=False)
            e, Q = torch.linalg.eigh(Li @ V @ Li.T)
            H = M.L @ (Q * e.clamp(.1, 10.) ** (over / 2))
            V, m = H @ H.T, M.m + over * (m - M.m)
        L = torch.linalg.cholesky(V + 1e-5 * torch.eye(M.D))
        z = torch.linalg.solve_triangular(L, (w - m).T, upper=False).T.reshape(z.shape)      # the functions stay, the coordinates change
        M.m, M.L = m, L
        if t % check == 0:
            book.append((t, ex(M)))
            if book[-1][1] < best[0]:
                best = (book[-1][1], M.copy())
    return best[1], book


def told(M, op, g, count=3000, weight=24.):
    """Room: the same prior with the mean and covariance of ``count`` true operations of the kind (privileged)"""
    x = np.random.default_rng(9).normal(size=(600, 2)).astype(np.float32) * 1.3
    F, W, M = M.see(x), [], M.copy()
    H = torch.linalg.solve(F.T @ F + .02 * torch.eye(M.D), F.T)
    U = []
    while len(U) < count:
        f = op(g)
        if f is not None:
            U.append(f(x))
    W = torch.tensor(np.array(U), dtype=torch.float32) @ H.T
    M.m = W.mean(0)
    s = W - M.m
    M.L = torch.linalg.cholesky((s.T @ s + 1. * torch.eye(M.D) * .05) / count + 1e-5 * torch.eye(M.D))
    return M


def recall(M, D, past, labels, ask, seed=0, K=8, generic=1024, steps=160, whole=False):
    """No abstraction: the operations of the past themselves (particles of every past problem under the generic reader) and as many generic functions as candidates, half the belief each, weighed by the labels"""
    g, n = torch.Generator().manual_seed(seed), past["rows"]
    F = M.see(past["x"][:, :n])
    z, _ = slices(torch.randn(len(F), K, M.D, generator=g), F @ M.L, F @ M.m, blurred(heard(past, slice(0, n)), M.s), steps, g)
    W = torch.cat([z.reshape(-1, M.D), torch.randn(generic, M.D, generator=g)])
    old = torch.arange(len(W)) < len(F) * K
    prior = torch.where(old, -np.log(2 * len(F) * K), -np.log(2 * generic))
    out, A = [], M.see(D["x"])
    cu, cq = blurred(heard(D, slice(0, labels)), M.s) if labels else None, None if whole else blurred(heard(D, ask), M.s)
    for b in range(len(A)):
        u = (W @ A[b].T)[None]
        w = prior + (fits(u[..., :labels], cu[b:b + 1]).log().sum(-1)[0] if labels else 0)
        if whole:
            out.append(torch.stack([torch.softmax(w, 0) @ fits(u[..., ask], torch.as_tensor(D["curves"][b:b + 1, ask, c]))[0] for c in range(C)], 1).numpy())
            continue
        p = torch.softmax(w, 0) @ fits(u[..., ask], cq[b:b + 1])[0]
        out.append(float(-p.clamp(min=1e-6).log().mean()))
    return np.array(out)


def proof(M, D, rows, draws=2000, seed=0):
    """Log evidence of the labels of rows 0 to ``rows`` under a Manner, by draws of the values at those rows: [problems]"""
    g, (A, off) = torch.Generator().manual_seed(seed), M.maps(D["x"][:, :rows])
    cu = blurred(heard(D, slice(0, rows)), M.s)
    H = torch.linalg.cholesky(A @ A.transpose(1, 2) + 1e-4 * torch.eye(rows))
    out = []
    for b in range(0, len(A), 64):
        u = torch.randn(len(A[b:b + 64]), draws, rows, generator=g) @ H[b:b + 64].transpose(1, 2) + off[b:b + 64, None]
        out.append(torch.logsumexp(fits(u, cu[b:b + 64]).log().sum(-1), 1) - np.log(draws))
    return torch.cat(out)


def part(D, i):
    n = len(D["y"])
    return {q: (v[i] if isinstance(v, np.ndarray) and len(v) == n else v) for q, v in D.items()}


class Manners:
    """Several kinds in one stream, unmarked: a mixture of Manners with shares; which kind a problem is of is only ever inferred from its labels"""

    def __init__(self, parts, share):
        self.parts, self.share = parts, np.asarray(share, float)

    def odds(self, D, rows, seed=0):
        """Belief in every kind after ``rows`` labels: [problems, kinds]"""
        l = torch.tensor(np.log(self.share))[None].expand(len(D["y"]), -1)
        if rows:
            l = l + torch.stack([proof(M, D, rows, seed=seed) for M in self.parts], 1)
        return torch.softmax(l, 1).numpy()

    def read(self, D, labels, ask, seed=0, **how):
        w = self.odds(D, labels, seed)
        p = sum(torch.tensor(w[:, g:g + 1], dtype=torch.float32) * read(M, D, labels, ask, seed=seed, whole=True, **how) for g, M in enumerate(self.parts))
        return -p.clamp(min=1e-6).log().mean(1).numpy()


def sorted_out(M, D, G=6, rounds=40, K=6, steps=8, weight=24., seed=0, held=10, check=5, heat=(.2, 1.)):
    """Discover kinds: EM for a mixture of ``G`` Manners that all start as the pooled one ``M``, the first beliefs at random; the evidence is heated up from ``heat[0]`` to ``heat[1]``. Each kind is drawn towards the pooled one"""
    g, r, n = torch.Generator().manual_seed(seed), np.random.default_rng(seed), D["rows"]
    B = len(D["y"])
    own, off = [i for i in range(B) if i % held], [i for i in range(B) if i % held == 0]
    P, O = part(D, own), part(D, off)
    F, cu = M.see(P["x"][:, :n]), heard(P, slice(0, n))
    R, Z = r.dirichlet(np.ones(G) * .3, len(own)), torch.randn(G, len(own), K, M.D, generator=g)
    now = Manners([M.copy() for _ in range(G)], np.ones(G) / G)
    ex = lambda q: float(q.read(O, n // 2, slice(n // 2, n), K=16, steps=80, seed=1).mean())
    best, book, V0 = (ex(Manners([M], [1.])), Manners([M], [1.])), [], M.L @ M.L.T
    book.append((0, best[0]))
    for t in range(1, rounds + 1):
        for j, q in enumerate(now.parts):
            i = np.flatnonzero(R[:, j] > .03)
            if len(i) < 4:
                q.m, q.L = M.m.clone(), M.L.clone()
                continue
            z, _ = slices(Z[j, i], F[i] @ q.L, F[i] @ q.m, cu[i], steps, g)
            w, a = q.m + z @ q.L.T, torch.tensor(R[i, j], dtype=torch.float32)
            N = float(a.sum())
            m = (weight / 4 * M.m + (a[:, None] * w.mean(1)).sum(0)) / (N + weight / 4)
            s = (w - m) * a[:, None, None].sqrt()
            L = torch.linalg.cholesky((weight * V0 + s.reshape(-1, M.D).T @ s.reshape(-1, M.D) / K) / (weight + N) + 1e-5 * torch.eye(M.D))
            Z[j, i] = torch.linalg.solve_triangular(L, (w - m).reshape(-1, M.D).T, upper=False).T.reshape(z.shape)
            q.m, q.L = m, L
        h = heat[0] + (heat[1] - heat[0]) * min(1, 2 * t / rounds)
        now.share = (R.sum(0) + 1) / (len(own) + G)
        l = np.log(now.share) + h * np.stack([proof(q, P, n, draws=600, seed=seed + 7 * t).numpy() for q in now.parts], 1)
        R = np.exp(l - l.max(1, keepdims=True))
        R /= R.sum(1, keepdims=True)
        if t % check == 0:
            book.append((t, ex(now), np.round(np.sort(now.share)[::-1], 2).tolist()))
            if book[-1][1] < best[0]:
                best = (book[-1][1], copy.deepcopy(now))
    return best[1], book
