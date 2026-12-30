"""Round 55: the strongest cheap proposer of hidden places I can write down, the rival of anything learned. Every place (which quantity, a, b inside, c beside) is scored by a Gaussian process: for u = g(f(a, b), c) with f and g waves of unit spread the
kernel is known in closed form, exp(-l dc^2 / 2) (1 + 2 l (1 - exp(-m (da^2 + db^2) / 2)))^(-1/2), and the labels enter by their exact likelihood curves (expectation propagation on the grid of the quantity). No training, no truth, no question.
The search may start from its belief: places are drawn from it and weighed back, so that what the search converges to is unchanged.

screen.py look PREFIX OUT [each=2 totals=16,32,64,256]        screen.py search PREFIX SOURCES OUT [each=2 totals=64]"""
from __future__ import annotations

import itertools
import math
import os
import sys
import time

import numpy as np
import torch

import evidence
import nested as NS
import ordinary as O
import parts as PA
import probe as PB
import twins as TW
from swm2.v3gpu import compose as CO, contract, episode as E, forge as FO, inventor as I, records as RD

SCALES = [(l, m) for l in (.4, .81, 1.6) for m in (.4, .81, 1.6)]                            # squared frequencies of g and f; .81 is that of the waves


def every_place(columns):
    """[P, 4] with a before b: exchanging the two inside gives the same function"""
    return torch.tensor([(q, a, b, c) for q in (0, 1) for a, b in itertools.combinations(columns, 2) for c in columns if c not in (a, b)], device="cuda")


def kernel(X, places, l, m):
    """X [n, D] -> [P, n, n]"""
    d2 = (X.T[:, :, None] - X.T[:, None]) ** 2                                               # [D, n, n]
    a, b, c = places[:, 1], places[:, 2], places[:, 3]
    return torch.exp(-l * d2[c] / 2) / torch.sqrt(1 + 2 * l * (1 - torch.exp(-m * (d2[a] + d2[b]) / 2)))


def evidences(K, says, rounds=8, damp=.7, real=torch.float32):
    """Expectation propagation. K [P, n, n], says [P or 1, n, BINS]: log likelihood of every label over the quantity -> log evidence [P]"""
    P, n, u = len(K), K.shape[1], I.GRID.cuda().to(real)                                     # single precision will do: 1 + s K s is never near singular (checked against double)
    K, L, eye = K.to(real) + 1e-4 * torch.eye(n, device="cuda"), says.to(real).expand(P, -1, -1), torch.eye(n, device="cuda", dtype=real)
    t, v = torch.zeros(P, n, device="cuda", dtype=real), torch.zeros(P, n, device="cuda", dtype=real)      # precision and precision times mean of the sites
    du = math.log(float(u[1] - u[0]))

    def post(t, v):
        s = t.sqrt()
        C = torch.linalg.cholesky(eye + s[:, :, None] * K * s[:, None])
        A = torch.linalg.solve_triangular(C, s[:, :, None] * K, upper=False)
        S = K - A.transpose(1, 2) @ A
        return C, S.diagonal(dim1=1, dim2=2), (S @ v[..., None])[..., 0]

    def tilted(var, mean, t, v):
        w = (1 / var - t).clamp(min=1e-3)                                                    # the cavity
        cm, cv = (mean / var - v) / w, 1 / w
        z = L - (u - cm[..., None]) ** 2 / (2 * cv[..., None]) - .5 * torch.log(2 * math.pi * cv)[..., None] + du
        Z = torch.logsumexp(z, 2)
        p = (z - Z[..., None]).exp()
        m = p @ u
        return cm, cv, Z, m, (p * (u - m[..., None]) ** 2).sum(2).clamp(min=1e-4)
    for i in range(rounds):
        _, var, mean = post(t, v)
        cm, cv, Z, m, s2 = tilted(var, mean, t, v)
        t2 = (1 / s2 - 1 / cv).clamp(min=1e-6)
        v2 = m / s2 - cm / cv
        t, v = t + damp * (t2 - t), v + damp * (v2 - v)
    C, var, mean = post(t, v)
    cm, cv, Z, _, _ = tilted(var, mean, t, v)
    # log Z = sum(log Z_i + log normalisers of the sites against their cavities) + the Gaussian integral
    part = Z + .5 * torch.log1p(t * cv) + .5 * (cm ** 2 * t - 2 * cm * v - v ** 2 * cv) / (1 + t * cv)
    return part.sum(1) - C.diagonal(dim1=1, dim2=2).log().sum(1) + .5 * (v * mean).sum(1)


@torch.no_grad()
def screened(s, j, y, chunk=1024, scales=SCALES):
    """A shop with the rows j bought and their labels -> [([P, 4] places, [P] log belief)] a problem"""
    out, D, r = [], s.view()["open"], torch.arange(s.B, device="cuda")[:, None]
    X, cu, u = s.open[r, j], D.transpose(1, 2)[r, j], I.GRID.cuda()                          # [B, n, D], [B, n, 2, C, BINS]
    for b in range(s.B):
        P = every_place(s.columns[b, :int(s.count[b])].tolist())
        n = j.shape[1]
        L = I.decode(u[None, :, None].expand(2, -1, n), cu[b].transpose(0, 1).float(), s.k[b].expand(2)).gather(3, y[b][None, None, :, None].expand(2, len(u), -1, 1))[..., 0].transpose(1, 2)      # [2, n, BINS]
        e = []
        for l, m in scales:
            e.append(torch.cat([evidences(kernel(X[b], p, l, m), L[p[:, 0]]) for p in P.split(max(32, chunk * 56 ** 2 // max(n, 56) ** 2))]))
        e = torch.stack(e)
        w = torch.logsumexp(e, 0)
        out.append((P, torch.log_softmax(w, 0).float(), torch.logsumexp(e, 1).softmax(0)))
    return out


@torch.no_grad()
def knowing(source, H, seed=77, draws=4096, rank=128, fs=16):
    """What a maker knows of its kind, as a covariance: features of g on the grid of its two inputs [H, 65, 65, rank] and some f as tables [H, fs, 65, 65]. Made once a history, not once a problem"""
    torch.manual_seed(seed)                                                                  # the factorisation draws too
    G, g, Phi, F = FO.grid()[0].view(-1, 2), torch.Generator("cuda").manual_seed(seed), [], []
    for h in range(H):
        src = source.serve(torch.full((1,), h, device="cuda"))
        T = torch.cat([src(torch.randn(1, 256, source.z + 1, device="cuda", generator=g), G[None, None].expand(1, 256, -1, -1))[0].clamp(-4, 4) for _ in range(draws // 256)])
        U, S, _ = torch.svd_lowrank(T.T / math.sqrt(draws), q=rank + 32, niter=4)
        Phi.append((U * S)[:, :rank].view(65, 65, rank))
        F.append(T[:fs].view(fs, 65, 65))
    return torch.stack(Phi), torch.stack(F)


def look_up(T, x, y):
    """T [.., 65, 65] or [65, 65, R] read at x, y (any shape), linear between the points"""
    u, v = (((q.clamp(-4, 4) + 4) * 8) for q in (x, y))
    i, j = u.long().clamp(max=63), v.long().clamp(max=63)
    p, q, f = u - i, v - j, T.flatten(0, 1)
    if T.ndim == 3:
        p, q = p[..., None], q[..., None]
    return (1 - p) * (1 - q) * f[i * 65 + j] + p * (1 - q) * f[i * 65 + j + 65] + (1 - p) * q * f[i * 65 + j + 1] + p * q * f[i * 65 + j + 66]


@torch.no_grad()
def screened_by_kind(s, j, y, know, of, memory, chunk=384):
    """As ``screened``, with the kernel of the problem's own kind: f averaged over drawn operations, or one of the stored words (both ways round); half of the belief beforehand for either"""
    out, D, r = [], s.view()["open"], torch.arange(s.B, device="cuda")[:, None]
    X, cu, u = s.open[r, j], D.transpose(1, 2)[r, j], I.GRID.cuda()
    Phi, F = know
    for b in range(s.B):
        P = every_place(s.columns[b, :int(s.count[b])].tolist())
        n, (words, on), h = j.shape[1], (memory[0][b], memory[1][b]), int(of[b])
        L = I.decode(u[None, :, None].expand(2, -1, n), cu[b].transpose(0, 1).float(), s.k[b].expand(2)).gather(3, y[b][None, None, :, None].expand(2, len(u), -1, 1))[..., 0].transpose(1, 2)
        read = lambda T, p, turned=False: look_up(T, *((X[b].T[p[:, 2]], X[b].T[p[:, 1]]) if turned else (X[b].T[p[:, 1]], X[b].T[p[:, 2]])))      # [P, n]
        ev = []
        for p in P.split(max(4, chunk * 56 // max(n, 56))):
            c = X[b].T[p[:, 3]]
            K = 0.
            for f in F[h]:                                                                   # f is drawn; either way round is as likely
                U = look_up(Phi[h], read(f, p), c)                                           # [P, n, R]
                K = K + U @ U.transpose(1, 2) / len(F[h])
            e = [evidences(K, L[p[:, 0]])]
            w = [evidences((lambda U: U @ U.transpose(1, 2))(look_up(Phi[h], read(words[q], p, t), c)), L[p[:, 0]]) for q in on.nonzero()[:, 0].tolist() for t in (False, True)]
            ev.append(torch.stack([e[0], torch.logsumexp(torch.stack(w), 0) - math.log(len(w))]))
        ev = torch.cat(ev, 1)
        w = torch.logsumexp(ev, 0)
        out.append((P, torch.log_softmax(w, 0).float(), torch.logsumexp(ev, 1).softmax(0)))
    return out


def exact_two(K, says):
    """The evidence of two labels by summing over a grid: the check of ``evidences``"""
    u = I.GRID.cuda().double()
    x = torch.stack(torch.meshgrid(u, u, indexing="ij"), -1).view(-1, 2)
    K = K.double() + 1e-4 * torch.eye(2, device="cuda")
    q = torch.distributions.MultivariateNormal(torch.zeros(2, device="cuda", dtype=torch.float64), K).log_prob(x[None].transpose(0, 1).expand(-1, len(K), -1)).T
    L = says.double()
    return torch.logsumexp(q + (L[:, 0][:, :, None] + L[:, 1][:, None]).flatten(1), 1) + 2 * math.log(float(u[1] - u[0]))


class Started(PB.Prober):
    """One program for every arm (R000096/F145). First draws of places from q0, weighed back to even odds at once; later proposals of places from q1 in the share the ordinary search gives to its even ones, with their exact correction; the target is the same even
    prior times the labels whatever q0 and q1 are. A belief None is flat"""

    def proposing(self, q0, q1, sure=.9):
        ps = [torch.cat([p, p[:, [0, 2, 1, 3]]]) for p in (every_place(self.columns_[b, :int(self.count_[b])].tolist()) for b in range(len(self.count_)))]
        most, size = max(map(len, ps)), int(self.columns_.max()) + 1
        self.size_, self.P, self.many = size, torch.stack([torch.cat([p, p[:1].expand(most - len(p), -1)]) for p in ps]), torch.tensor([len(p) for p in ps], device="cuda")
        self.q, self.index = [], []
        for given in (q0, q1):
            q = torch.zeros(len(ps), most, device="cuda")
            index = torch.zeros(len(ps), 2 * size ** 3, device="cuda")
            for b, p in enumerate(ps):
                q[b, :len(p)] = 1 / len(p)
                if given is not None:
                    at, w = given[b][0], given[b][1].exp() / 2
                    t = torch.zeros(2 * size ** 3, device="cuda")
                    t[self.code(at)], t[self.code(at[:, [0, 2, 1, 3]])] = w, w
                    assert abs(float(t[self.code(p)].sum()) - 1) < 1e-3, "a belief about other places"
                    q[b, :len(p)] = sure * t[self.code(p)] + (1 - sure) / len(p)
                index[b, self.code(p)] = q[b, :len(p)] * len(p)
            self.q.append(q), self.index.append(index.clamp(min=1e-12).log())
        return self

    def of(self, s):
        self.columns_, self.count_ = s.columns, s.count
        return self

    def code(self, p):
        s = self.size_
        return ((p[..., 0] * s + p[..., 1]) * s + p[..., 2]) * s + p[..., 3]

    def share(self, p, which):
        """log of q over even odds"""
        return self.index[which].gather(1, self.code(p))

    def drawn(self, n, which):
        return self.P[torch.arange(self.B, device="cuda")[:, None], torch.multinomial(self.q[which], n, replacement=True, generator=self.g)]

    def somewhere(self, n, now=None):
        assert now is None, "later moves have their own rule"
        return self.drawn(n, 0)

    def first(self, p):
        return -self.share(p, 0)

    def jump(self, kind, p, fs, ids, now, score):
        """parts.jump with places from q1: another place, another stored function, or all of it"""
        B, K, g, rand = *p.shape[:2], self.g, lambda *s: torch.rand(*s, device="cuda", generator=self.g)
        move, how, at = torch.randint(4, (B, K), device="cuda", generator=g), torch.randint(6, (B, K), device="cuda", generator=g), torch.randint(3, (B, K, 1), device="cuda", generator=g)
        far, c = self.drawn(K, 1), p[..., 1:]
        fresh = self.columns.gather(1, (rand(B, K) * self.count[:, None]).long().clamp(max=self.columns.shape[1] - 1))[..., None]
        fresh = torch.where((c == fresh).any(2, keepdim=True), c.gather(2, at), fresh)       # one column changed; exchanged two; the other quantity
        other = (at + 1) % 3
        near = torch.where((how == 3)[..., None], p.scatter(2, at + 1, fresh), torch.where((how == 4)[..., None], p.scatter(2, at + 1, c.gather(2, other)).scatter(2, other + 1, c.gather(2, at)), torch.cat([1 - p[..., :1], c], 2)))
        go, f2, d2 = (move == 0) | (move == 3), list(fs), list(ids)
        p2 = torch.where(go[..., None], torch.where((how < 3)[..., None], far, near), p)
        fair = torch.where(go & (how < 3), self.share(p, 1) - self.share(p2, 1), 0.)
        for q in (0, 1):
            if kind[q]:
                same = rand(B, K) < .5
                (a, ia), (b, ib), on = self.stored(K), self.stored(K, ids[q]), (move == q + 1) | (move == 3)
                f2[q], d2[q] = torch.where(on[..., None], torch.where(same[..., None], b, a), fs[q]), torch.where(on, torch.where(same, ib, ia), ids[q])
        l = score(p2, *f2)
        yes = rand(B, K).log() < l - now + fair
        return torch.where(yes[..., None], p2, p), [torch.where(yes[..., None], a, b) for a, b in zip(f2, fs)], [torch.where(yes, a, b) for a, b in zip(d2, ids)], torch.where(yes, l, now)


def true_place(prv, some):
    return torch.cat([torch.as_tensor(prv["node"][some])[:, None], torch.as_tensor(prv["place"][some])], 1).cuda().repeat_interleave(2, 0)


def right(P, w, p):
    """Belief in the true place, in its columns whatever their order, in the quantity; rank of the true place"""
    e, (ab, c) = w.exp(), (p[1:3].sort().values, p[3])
    hit = (P[:, 0] == p[0]) & (P[:, 1:3].sort(1).values == ab).all(1) & (P[:, 3] == c)
    cols = (P[:, 0] == p[0]) & (P[:, 1:].sort(1).values == p[1:].sort().values).all(1)
    return dict(place=float(e[hit].sum()), columns=float(e[cols].sum()), quantity=float(e[P[:, 0] == p[0]].sum()), rank=int((w > w[hit]).sum()), of=len(P))


@torch.no_grad()
def searched(z, y, prv, some, source, lib, sizes, n, starts, say, seed=700):
    """One cold reading of n labels by searches of several sizes, each from several starts (uniform, or a belief about the places) -> {(start, size): losses}. Work of the search is counted in values of operations; a start's own seconds are told beside it"""
    W, columns, count, memory, _ = NS.problems(z, y, some)
    B, place = 2 * len(some), true_place(prv, some)
    source.serve(torch.as_tensor(z["history"][some]).cuda().repeat_interleave(2) % source.S.shape[0])
    yq, away = torch.as_tensor(prv["yq"][some]).cuda().long().flatten(0, 1), torch.as_tensor(prv["away"][some]).cuda().repeat_interleave(2, 0).float()
    lost = lambda lp: (-(lp.gather(2, yq[..., None])[..., 0].clamp(min=math.log(1e-4)) * away).sum(1) / away.sum(1)).cpu()
    b, out, view, rows = torch.arange(B, device="cuda")[:, None], {}, None, torch.arange(n - 8, device="cuda").expand(B, -1)
    for start, q in starts.items():
        for name, (pool, wide, steps) in sizes.items():
            s, t0 = CO.Shop(**W), time.time()
            s.columns, s.count, s._view = columns, count, view
            p = (PB.Prober if q is None else Started)(lib, source, memory["after 16"], steps, rows, TW.WITH, pool, wide).setting(None, "given")
            if q is not None:
                p.of(s).proposing(*q)
            p.begin(s, torch.Generator("cuda").manual_seed(seed + n))
            view = s._view
            TW.Reader.listen(p, rows, s.buy(rows))
            (at, _, _, _), w = p.believe()
            r = p.part(p.kinds, seed + n)
            r.artifact(s)
            f = s.fitted(s.open[b, rows], W["labels"][b, rows], donor_rows=512)
            g, _ = TW.after_fit(r, s, f)
            right_ = (((at == place[:, None]).all(2) | (at == place[:, None, [0, 2, 1, 3]]).all(2)).float() * w.exp()).sum(1).cpu()
            o = out[start, name] = dict(belief=lost(r.said), one=lost(E.deploy(g, f, None, None, None, donor=False)), place=right_, evidence=torch.logsumexp(torch.stack([e for _, e in p.halves], 1), 1).cpu(), work=p.meter.cpu().clone())
            say(f"  {n} labels, from {start:22s} {name:26s} {time.time() - t0:.0f} s", {k: round(float(v.mean()), 3) for k, v in o.items()}, "solved", round(float((right_ > .5).float().mean()), 3))
    return out


if __name__ == "__main__":
    contract.check()
    what, prefix, *a = sys.argv[1:]
    a, kw, say, t0 = [q for q in a if "=" not in q], dict(q.split("=", 1) for q in a if "=" in q), (lambda *q: print(*q, flush=True)), time.time()
    say("card", RD.cap(float(kw.get("gb", 6))), "GB")
    z, prv, y = (np.load(f"{prefix}_{q}.npz", allow_pickle=False) for q in ("public", "private", "replies"))
    y, H = y["replies"], len(z["banks"])
    some = np.nonzero(prv["strange"] == 0)[0]
    some = np.array([i for h in range(H) for i in some[z["history"][some] == h][:int(kw.get("each", 2))]])
    totals = [int(q) for q in kw.get("totals", "16,32,64").split(",")]
    with torch.no_grad():
        W, columns, count, memory, _ = NS.problems(z, y, some)
        B, place = 2 * len(some), true_place(prv, some)
        s = CO.Shop(**W)
        s.columns, s.count = columns, count
        s.view()
        say("problems", B, round(time.time() - t0), "s")
        r2 = torch.arange(B, device="cuda")[:, None]                                         # the approximation against the sum over a grid, two labels
        far = max(float((lambda K, L: (evidences(K, L, rounds=30) - exact_two(K, L)).abs().max())(kernel(s.open[b, 2:4], every_place(s.columns[b, :int(s.count[b])].tolist())[:64], .81, .81), I.decode(I.GRID.cuda()[None, :, None].expand(1, -1, 2),
                    s.view()["open"][b, :1, 2:4].float(), s.k[b:b + 1]).gather(3, W["labels"][b, 2:4][None, None, :, None].expand(1, len(I.GRID), -1, 1))[..., 0].transpose(1, 2).expand(64, -1, -1))) for b in range(4) if int(s.count[b]) > 5)
        say("evidence of two labels, largest distance from the sum over a grid", round(far, 4))
        m = min(248, W["labels"].shape[1])
        K, L = kernel(s.open[0, :m], every_place(s.columns[0, :int(s.count[0])].tolist())[:24], .81, .81), I.decode(I.GRID.cuda()[None, :, None].expand(1, -1, m), s.view()["open"][0, :1, :m].float(), s.k[:1]).gather(3, W["labels"][0, :m][None, None, :, None].expand(1, len(I.GRID), -1, 1))[..., 0].transpose(1, 2).expand(24, -1, -1)
        say("single against double precision,", m, "labels:", float((evidences(K, L).double() - evidences(K, L, real=torch.float64)).abs().max()))
        src = TW.sources_of(prefix + "_past.npz", H, kw, say, a[0]) if len(a) > 1 else None
        know, of = None, torch.as_tensor(z["history"][some]).cuda().repeat_interleave(2)
        if len(a) > 1 and "screen" in kw.get("starts", "screen"):                            # SOURCES given: the kind's own kernel
            t = time.time()
            know = knowing(src["maker own"], H)
            say("kernels of the kinds", round(time.time() - t, 1), "s")
        if what == "search":                                                                 # screen.py search PREFIX SOURCES OUT [totals=64 sizes=0,1 starts=uniform,screen,NAME ..]
            import find as FD
            n, lib = totals[0], O.Lib(PA.N, torch.Generator("cuda").manual_seed(4300))
            sizes = {"small (4096, 64, 40)": (4096, 64, 40), "middle (16384, 256, 100)": (16384, 256, 100), "tiny (1024, 32, 40)": (1024, 32, 40)}
            sizes, starts, rows = {k: v for i, (k, v) in enumerate(sizes.items()) if str(i) in kw.get("sizes", "0").split(",")}, {}, torch.arange(n - 8, device="cuda").expand(B, -1)
            belief = {"flat": None}
            for q in kw.get("starts", "uniform,flat:flat").split(","):                       # "uniform": the ordinary program; "a:b": first draws from a, later proposals from b, in the common one
                for name in ([] if q == "uniform" else q.split(":")):
                    if name not in belief:
                        t = time.time()
                        belief[name] = screened_by_kind(s, rows, W["labels"][:, :n - 8], know, of, memory["after 16"]) if name == "screen" else FD.proposed(FD.loaded(name)[0], s, rows, W["labels"][:, :n - 8], of + 1)
                        torch.cuda.synchronize()
                        say("belief of", name, round(time.time() - t, 1), "s", {k: round(float(np.mean([right(P, w, place[b])[k] for b, (P, w, _) in enumerate(belief[name])])), 3) for k in ("place", "columns", "quantity")})
                starts[q] = None if q == "uniform" else tuple(belief[k] for k in q.split(":"))
            R = searched(z, y, prv, some, src["maker own"], lib, sizes, n, starts, say)
            torch.save(dict(R=R, pairs=some, history=z["history"], n=n, belief={k: None if v is None else [(p.cpu(), w.cpu()) for p, w, _ in v] for k, v in belief.items()}), a[-1])
            h = of.cpu()
            by = lambda v: torch.tensor([float(v[h == q].mean()) for q in range(H)])
            for (st, size), v in R.items():
                for base in ("uniform", "flat:flat"):
                    if st != base and (base, size) in R:
                        say(f"{n} labels, {size}, {st} better than {base}:", {k: evidence.pair(by(R[base, size][k]), by(v[k]), H) for k in ("belief", "one")})
            raise SystemExit
        keep = {}
        for n in totals:
            t, rows = time.time(), torch.arange(n - 8, device="cuda").expand(B, -1)
            q = screened(s, rows, W["labels"][:, :n - 8]) if know is None else screened_by_kind(s, rows, W["labels"][:, :n - 8], know, of, memory["after 16"])
            torch.cuda.synchronize()
            R = [right(P, w, place[b]) for b, (P, w, _) in enumerate(q)]
            keep[n] = [(P.cpu(), w.cpu(), e.cpu()) for P, w, e in q], R
            m = lambda k: round(float(np.mean([r[k] for r in R])), 3)
            say(f"{n:4d} labels, screen: place {m('place')} columns {m('columns')} quantity {m('quantity')} solved {np.mean([r['place'] > .5 for r in R]):.3f} rank median {np.median([r['rank'] for r in R]):.0f} of {np.median([r['of'] for r in R]):.0f}, in the first ten {np.mean([r['rank'] < 10 for r in R]):.3f}",
                "scales", [round(float(v), 2) for v in torch.stack([e for *_, e in q]).mean(0)], f"{time.time() - t:.1f} s")
        torch.save(dict(keep=keep, pairs=some), a[-1])
