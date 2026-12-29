"""The needed operation is in NO bank. How much room is there between everything ordinary and the truth? No learned part, nothing is judged here. python absent.py NAME [problems=256 seed=5000 gb=4]

A donor's law reads two operations of two numbers each (1024 rows). In the recipient one of them is replaced by an operation nobody has seen; which node it is, the columns and the other operation are told, so that only ONE thing is missing: the function itself.
Every paid reply says, through the donor's readout, how likely each value u of the unknown operation is at that point (a, b): a curve over u. From M such curves:
  listed N     N operations of earlier experience (random waves), weighed by the product of the curves: the best one, and the mixture            process   a Gaussian process on the unknown function with these curves (elliptical slices), width chosen on practice
  own law      no operations: kernel readout on the recipient's own rows, all four columns            keep  the old operation            true  the needed one (ceiling)
Kinds of the needed operation: ``waves`` (drawn like the experience) and ``named`` (eight formulas like angle, product, larger: a kind the experience never contains).
Loss of questions beyond the border under the donor's readout. Problems are the units, 16 blocks. Positive = the first is better."""
import json
import math
import sys
import time

import numpy as np
import torch

from swm2.v3gpu import contract, records as RD, streams as ST, tables as TB
import evidence

pair = lambda a, b: evidence.pair(a, b, 16)
AT, C, U = (4, 8, 16, 24, 48, 96), 4, torch.linspace(-4, 4, 65)


class Waves:
    """N operations like those of streams.operation, mean 0 and spread 1 on normal inputs"""

    def __init__(self, N, g):
        n = lambda *s: torch.randn(*s, device="cuda", generator=g)
        self.W, self.p, self.o = n(N, 10, 2) * .9, torch.rand(N, 10, device="cuda", generator=g) * 6.3, n(N, 10)
        x = torch.randn(4096, 2, device="cuda", generator=torch.Generator("cuda").manual_seed(3))
        self.m, self.s = torch.zeros(N, device="cuda"), torch.ones(N, device="cuda")
        v = [self(x[None], i) for i in torch.arange(N, device="cuda").split(4096)]
        self.m, self.s = torch.cat([z.mean(1) for z in v]), torch.cat([z.std(1) for z in v])

    def __call__(self, x, i):
        """x [1 or len(i), n, 2] -> [len(i), n]"""
        h = torch.sin(x @ self.W[i].transpose(1, 2) + self.p[i][:, None])
        return (((h @ self.o[i][..., None])[..., 0] - self.m[i][:, None]) / self.s[i][:, None]).clamp(-4, 4)


def named(j, x):
    """Operation j of streams.KNOWN on x [n, 2]"""
    z = ST.KNOWN[j](*np.random.default_rng(3).normal(size=(2, 8192)))
    v = ST.KNOWN[j](x[:, 0].double().cpu().numpy(), x[:, 1].double().cpu().numpy())
    return torch.as_tensor((v - z.mean()) / z.std(), dtype=torch.float32, device="cuda").clamp(-4, 4)


def world(B, kind, seed, M=max(AT), Q=256):
    """-> replies: points [B, M, 2], labels, curves [B, M, 65, C]; questions the same; own columns; old and true values"""
    g, r = torch.Generator("cuda").manual_seed(seed), np.random.default_rng([seed, 9])
    n = M + Q
    two, new, out, b = Waves(2 * 4 * B, g), Waves(4 * B, g), {}, 0
    keep = lambda **v: [out.setdefault(k, []).append(z) for k, z in v.items()]
    for t in range(4 * B):
        if b == B:
            break
        X, Z = torch.randn(1024, 4, device="cuda", generator=g), torch.randn(n, 4, device="cuda", generator=g)
        f = lambda i, x: two(x[None], torch.tensor([i], device="cuda"))[0]
        if kind == "named":                                                                  # the donor's operations are of both kinds, as in the streams
            a = [int(v) for v in r.permutation(len(ST.KNOWN))[:2]]
        old, other = f(2 * t, X[:, :2]), f(2 * t + 1, X[:, 2:])
        W, o, p = (torch.as_tensor(v, dtype=torch.float32, device="cuda") for v in (r.normal(0, 1.2, (12, 2)), r.normal(0, 1, 12), r.uniform(0, 6.3, 12)))
        k = int(r.integers(2, 5))
        say = lambda q: torch.sin(q @ W.T + p) @ o
        s = say(torch.stack([old, other], 1))
        cuts = torch.quantile(s, torch.arange(1, k, device="cuda") / k)
        dy = torch.bucketize(s, cuts)
        true = named(a[0], Z[:, :2]) if kind == "named" else new(Z[None, :, :2], torch.tensor([t], device="cuda"))[0]
        zo, zk = f(2 * t + 1, Z[:, 2:]), f(2 * t, Z[:, :2])
        y, yk = torch.bucketize(say(torch.stack([true, zo], 1)), cuts), torch.bucketize(say(torch.stack([zk, zo], 1)), cuts)
        if (y != yk).float().mean() < .15 or torch.bincount(dy, minlength=k).min() < 1024 / k / 3:
            continue
        keep(donor=torch.stack([old, other], 1), dy=dy, x=Z, y=y, other=zo, true=true, old=zk, k=torch.tensor(k, device="cuda"))
        b += 1
    D = {k: torch.stack(v) for k, v in out.items()}
    D["classes"] = torch.arange(C, device="cuda")[None] < D["k"][:, None]
    u, curves = U.cuda(), []
    for i in torch.arange(B, device="cuda").split(4):                                        # the donor's readout at every value the unknown operation could take
        q = torch.stack([u[None, None].expand(len(i), n, -1), D["other"][i][..., None].expand(-1, -1, 65)], 3).flatten(1, 2)
        curves.append(TB.solved(D["donor"][i], q, D["dy"][i], torch.ones_like(D["dy"][i], dtype=torch.bool), D["classes"][i], 2).view(len(i), n, 65, C))
    D["curves"], D["M"] = torch.cat(curves), M
    return D


def read(curve, v):
    """curve [.., 65], v [..] -> the curve at v, linear between its points"""
    z = ((v.clamp(-4, 4) + 4) * 8)
    i = z.long().clamp(max=63)
    a = curve.gather(-1, i[..., None])[..., 0]
    return a + (z - i) * (curve.gather(-1, i[..., None] + 1)[..., 0] - a)


def lines(D):
    """Log likelihood of every reply as a curve over u: [B, n, 65]; a label in a hundred may be wrong"""
    return D["curves"].gather(3, D["y"][..., None, None].expand(-1, -1, 65, -1))[..., 0].clamp(min=TB.FLOOR)


def score(D, l, w=None):
    """l [B, K, questions]: log p of the true label under K hypotheses, w [B, K] their log weights -> [B] loss of the mixture"""
    return -(l if w is None else torch.logsumexp(l + torch.log_softmax(w, 1)[..., None], 1, keepdim=True)).clamp(min=math.log(1e-4)).mean((1, 2))


@torch.no_grad()
def listed(D, L, lib, N, trust=1., top=256):
    """-> {M: (best, mixture)}"""
    B, M, out = len(L), D["M"], {}
    E = []
    for i in torch.arange(N, device="cuda").split(8192):
        E.append(torch.stack([read(L[b, None, :M].expand(len(i), -1, -1), lib(D["x"][b, None, :M, :2], i)).cumsum(1)[:, [m - 1 for m in AT]] for b in range(B)]))
    E = torch.cat(E, 1) * trust                                                              # [B, N, len(AT)]
    for j, m in enumerate(AT):
        w, h = E[..., j].topk(min(top, N), 1)
        l = torch.stack([read(L[b, None, M:].expand(h.shape[1], -1, -1), lib(D["x"][b, None, M:, :2], h[b])) for b in range(B)])
        out[m] = score(D, l[:, :1]), score(D, l, w)
    return out


@torch.no_grad()
def process(D, L, width, trust=1., chains=32, steps=400, burn=200, seed=0):
    """Gaussian process with covariance exp(-|x - x'|^2 / 2 width^2) on the unknown function; elliptical slice sampling -> {M: loss of the mixture}"""
    B, M, g, out = len(L), D["M"], torch.Generator("cuda").manual_seed(seed), {}
    x = D["x"][..., :2]
    K = torch.exp(-torch.cdist(x, x).square() / (2 * width ** 2)).double()
    for m in AT:
        R = torch.linalg.cholesky(K[:, :m, :m] + 1e-4 * torch.eye(m, device="cuda"))
        A = torch.cholesky_solve(K[:, :m, M:], R)                                            # [B, m, Q]
        sd = (1 - (K[:, :m, M:] * A).sum(1)).clamp(min=1e-6).sqrt().float()
        draw = lambda: (R[:, None].float() @ torch.randn(B, chains, m, 1, device="cuda", generator=g))[..., 0]
        Lm = L[:, None, :m].expand(-1, chains, -1, -1)
        like = lambda f: trust * read(Lm, f).sum(2)
        f, tot, n = draw(), None, 0
        now = like(f)
        for t in range(steps):
            nu, bar = draw(), now + torch.log(torch.rand(B, chains, device="cuda", generator=g))
            a = torch.rand(B, chains, device="cuda", generator=g) * 2 * math.pi
            lo, hi, todo, new, val = a - 2 * math.pi, a.clone(), torch.ones_like(a, dtype=torch.bool), f, now
            for _ in range(12):
                c = f * torch.cos(a)[..., None] + nu * torch.sin(a)[..., None]
                v = like(c)
                ok = todo & (v > bar)
                new, val, todo = torch.where(ok[..., None], c, new), torch.where(ok, v, val), todo & ~ok
                if not bool(todo.any()):
                    break
                lo, hi = torch.where(a < 0, a, lo), torch.where(a < 0, hi, a)
                a = torch.where(todo, lo + (hi - lo) * torch.rand(B, chains, device="cuda", generator=g), a)
            f, now = new, val
            if t >= burn and t % 10 == 9:
                q = (f.double() @ A).float() + sd[:, None] * torch.randn(B, chains, x.shape[1] - M, device="cuda", generator=g)
                l = torch.logsumexp(read(L[:, None, M:].expand(-1, chains, -1, -1), q), 1)
                tot, n = l if tot is None else torch.logaddexp(tot, l), n + chains
        out[m] = -(tot - math.log(n)).clamp(min=math.log(1e-4)).mean(1)
    return out


@torch.no_grad()
def simple(D, L):
    M, out = D["M"], {}
    for w in ("old", "true"):
        out[{"old": "keep", "true": "true"}[w]] = {m: score(D, read(L[:, M:], D[w][:, M:])[:, None]) for m in AT}
    out["own law"] = {}
    for m in AT:
        a = TB.solved(D["x"][:, :m], D["x"][:, M:], D["y"][:, :m], torch.ones_like(D["y"][:, :m], dtype=torch.bool), D["classes"], 64)
        out["own law"][m] = -a.clamp(min=math.log(1e-4)).gather(2, D["y"][:, M:, None])[..., 0].mean(1)
    return out


if __name__ == "__main__":
    contract.check()
    name, kw, t0 = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 4))), "GB", flush=True)
    B, seed, most = int(kw.get("problems", 256)), int(kw.get("seed", 5000)), int(kw.get("most", 65536))
    lib = Waves(most, torch.Generator("cuda").manual_seed(seed + 77))
    with torch.no_grad():
        P = world(int(kw.get("tune", 64)), "waves", seed + 1)                                # practice: settings only
    LP, tried = lines(P), {}
    for trust in (.5, 1.):
        for width in (.7, 1., 1.4, 2.):
            tried[width, trust] = round(float(torch.stack([v.mean() for v in process(P, LP, width, trust).values()]).mean()), 4)
    width, trust = min(tried, key=tried.get)
    hope = {t: round(float(torch.stack([v[1].mean() for v in listed(P, LP, lib, min(most, 16384), t).values()]).mean()), 4) for t in (.5, .75, 1.)}
    tl = min(hope, key=hope.get)
    print("process", tried, "chosen", width, trust, "listed", hope, tl, round(time.time() - t0), "s", flush=True)
    res, kept = {}, {}
    for kind in ("waves", "named"):
        with torch.no_grad():
            D = world(B, kind, seed + (2 if kind == "waves" else 3))
        L = lines(D)
        A = simple(D, L) | {"process": process(D, L, width, trust)}
        for N in (64, 256, 1024, 4096, 16384, most):
            got = listed(D, L, lib, N, tl)
            A[f"listed {N}, best"], A[f"listed {N}"] = {m: v[0] for m, v in got.items()}, {m: v[1] for m, v in got.items()}
        A = {k: {m: v.float().cpu() for m, v in a.items()} for k, a in A.items()}
        print(kind, round(time.time() - t0), "s", "  loss after", AT, "replies", flush=True)
        for k, a in A.items():
            print("   ", f"{k:22s}", [round(float(a[m].mean()), 3) for m in AT], flush=True)
        over = {f"{a} over {b}, {m}": pair(A[b][m], A[a][m]) for m in AT for a, b in (("true", "process"), ("true", f"listed {most}"), (f"listed {most}", "listed 1024"), (f"listed {most}", "process"), ("process", "own law"), ("process", "keep"))}
        for k, v in over.items():
            print("       ", f"{k:44s}", v, flush=True)
        res[kind], kept[kind] = dict(loss={k: {m: round(float(v.mean()), 4) for m, v in a.items()} for k, a in A.items()}, over=over), A
    torch.save(kept, f"{RD.RUNS}/v3_absent_{name}_losses.pt")
    RD.save(f"v3_absent_{name}", dict(problems=B, seed=seed, chosen=dict(width=width, trust=trust, listed=tl), tried={str(k): v for k, v in tried.items()}, results=res, seconds=round(time.time() - t0), complete=True))
    print("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
