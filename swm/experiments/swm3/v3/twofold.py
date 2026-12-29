"""BOTH operations of a problem are unknown: how far does ordinary inference get, and what does it cost? No learned part; nothing here is judged. python twofold.py NAME [problems=128 seed=6000 kind=waves gb=6]
Known: the donor's readout of the two quantities (solved from 1024 rows, a table [C, 33, 33] over their values), the columns of either operation, the units. Every label says something about the PAIR of values at its row
  pairs N      N random pairs of drawn operations, weighed by their proof (listing: what sufficed for one unknown)
  turns        one operation at a time from the list of 65,536 given the other one, drawn by its proof, in turns; several chains, the last halves mixed (tempering tuned)
  process      both unknown functions as Gaussian processes, elliptical slices, all numbers of replies at once
  one told     the second operation given, the first from the list (round 43's problem): what the second unknown costs
  own law      kernel readout on the recipient's own rows        true   both operations given
Chance rows. Loss of 256 questions through ONE decoder (normalised over valid classes, one percent of doubt). Counted: evaluations of an operation at a row"""
import math
import sys
import time

import torch

from swm2.v3gpu import contract, inventor as I, records as RD, tables as TB
import absent as A
import evidence
import ordinary as O

AT, C, BINS = (8, 16, 24, 48, 96), I.C, I.BINS
pair = lambda a, b: evidence.pair(a, b, 16)


def decode(u, v, T, k):
    """Values u, v [B, N, n], T [B, C, BINS (v), BINS (u)] -> log probabilities [B, N, n, C]"""
    f = lambda z: (z.clamp(-4, 4) + 4) * (BINS - 1) / 8
    a, b = f(u), f(v)
    i, j = a.long().clamp(max=BINS - 2), b.long().clamp(max=BINS - 2)
    p, q, t, r = (a - i)[..., None], (b - j)[..., None], T.permute(0, 2, 3, 1).flatten(1, 2), torch.arange(len(T), device=T.device)[:, None, None]
    at = lambda i, j: t[r, j * BINS + i]
    l = (1 - p) * (1 - q) * at(i, j) + p * (1 - q) * at(i + 1, j) + (1 - p) * q * at(i, j + 1) + p * q * at(i + 1, j + 1)
    ok = (torch.arange(C, device=u.device)[None] < k[:, None])[:, None, None]
    s = torch.softmax(l.masked_fill(~ok, -torch.inf), -1)
    return ((1 - I.DOUBT) * s + I.DOUBT * ok / k[:, None, None, None]).clamp(min=1e-12).log()


def label(p, y):
    return p.gather(3, y[:, None, :, None].expand(-1, p.shape[1], -1, 1))[..., 0]


@torch.no_grad()
def world(B, kind, seed, M=max(AT), Q=256):
    """Fresh donors' readouts, two operations nobody has listed; problems where either operation matters"""
    R, g = I.readouts(256 * math.ceil(2 * B / 256), seed), torch.Generator("cuda").manual_seed(seed + 1)
    n, N = M + Q, len(R["k"])
    x = torch.randn(N, n, 4, device="cuda", generator=g)
    if kind == "named":
        o = torch.stack([torch.randperm(len(A.ST.KNOWN), generator=g, device="cuda")[:2] for _ in range(N)]).tolist()
        u, v = (torch.stack([A.named(o[i][s], x[i, :, 2 * s:2 * s + 2]) for i in range(N)]) for s in (0, 1))
    else:
        u, v = I.Waves(N, g)(x[..., :2]), I.Waves(N, g)(x[..., 2:])
    y = I.truth(R, torch.stack([u, v], 2))
    other = [I.truth(R, torch.stack([u[:, torch.randperm(n, device="cuda", generator=g)], v], 2)), I.truth(R, torch.stack([u, v[:, torch.randperm(n, device="cuda", generator=g)]], 2))]
    good = ((y != other[0]).float().mean(1) > .15) & ((y != other[1]).float().mean(1) > .15)
    i = good.nonzero()[:B, 0]
    assert len(i) == B, "too few problems"
    return dict(x=x[i], u=u[i], v=v[i], y=y[i], k=R["k"][i], T=R["table"][i].float(), M=M)


def finish(l, w):
    """l [B, N, Q] log probability of the true labels, w [B, N] log weights -> loss [B]"""
    return -torch.logsumexp(l + torch.log_softmax(w, 1)[..., None], 1).mean(1)


@torch.no_grad()
def pairs(D, lib, N, trusts, top=512, piece=32768, seed=0):
    B, M, g = len(D["k"]), D["M"], torch.Generator("cuda").manual_seed(seed)
    best = {}                                                                                # (trust, m): keys, log proof, pairs: an unbiased draw by weight (ordinary.drawn)
    for _ in range(0, N, piece):
        h = torch.randint(len(lib.m), (2, piece), device="cuda", generator=g)
        E = []
        for i in torch.arange(piece, device="cuda").split(2048):
            E.append(label(decode(lib.every(D["x"][:, :M, :2], h[0, i]), lib.every(D["x"][:, :M, 2:], h[1, i]), D["T"], D["k"]), D["y"][:, :M]).cumsum(2)[:, :, [m - 1 for m in AT]])
        E = torch.cat(E, 1)
        for t in trusts:
            for m in range(len(AT)):
                w = E[..., m] * t
                key, j = (w + O.gumbel(w.shape, g)).topk(top + 1, 1)
                a, b, c = best.get((t, m), (torch.zeros(B, 0, device="cuda"), torch.zeros(B, 0, device="cuda"), torch.zeros(B, 0, 2, dtype=torch.long, device="cuda")))
                key, i = torch.cat([a, key], 1).topk(top + 1, 1)
                best[t, m] = key, torch.cat([b, w.gather(1, j)], 1).gather(1, i), torch.cat([c, h[:, j].permute(1, 2, 0)], 1).gather(1, i[..., None].expand(-1, -1, 2))
    out = {}
    for (t, m), (key, w, h) in best.items():
        l = label(decode(lib.own(D["x"][:, M:, :2], h[:, :top, 0]), lib.own(D["x"][:, M:, 2:], h[:, :top, 1]), D["T"], D["k"]), D["y"][:, M:])
        a = w[:, :top]
        out[t, AT[m]] = finish(l, a - torch.log(-torch.expm1(-torch.exp(a - key[:, top:]))))
    return out


@torch.no_grad()
def turns(D, lib, N, trust, m, chains=8, sweeps=12, told=None, seed=0):
    """One number of labels ``m``. ``told``: the second operation is given (its true values)"""
    B, g, x, xq = len(D["k"]), torch.Generator("cuda").manual_seed(seed), D["x"][:, :m], D["x"][:, D["M"]:]
    rep = lambda t: t.repeat_interleave(chains, 0)
    X, Y, T, k = rep(x), rep(D["y"][:, :m]), rep(D["T"]), rep(D["k"])
    h = torch.randint(N, (2, B * chains), device="cuda", generator=g)
    val = [lib.own(X[..., 2 * s:2 * s + 2], h[s][:, None])[:, 0] for s in (0, 1)]            # [B chains, m]
    if told is not None:
        val[1] = rep(told[:, :m])
    said, n = None, 0
    ask = [lib.own(rep(xq)[..., 2 * s:2 * s + 2], h[s][:, None])[:, 0] for s in (0, 1)]
    if told is not None:
        ask[1] = rep(told[:, D["M"]:])
    for t in range(sweeps if told is None else 2):
        heat = trust * min(1., (t + 1) / (sweeps / 2)) if told is None else trust
        for s in (0, 1) if told is None else (0,):
            E = torch.empty(B * chains, N, device="cuda")
            for i in torch.arange(N, device="cuda").split(max(64, 196608 // m // chains)):
                f = lib.every(x[..., 2 * s:2 * s + 2], i).repeat_interleave(chains, 0)       # the same rows for all chains of a problem
                o = val[1 - s][:, None].expand(-1, len(i), -1)
                E[:, i] = label(decode(f if s == 0 else o, o if s == 0 else f, T, k), Y).sum(2)
            p = E * heat
            h[s] = (p - torch.log(-torch.log(torch.rand(p.shape, device="cuda", generator=g).clamp(1e-20, 1 - 1e-7)))).argmax(1)      # drawn by its proof
            val[s], ask[s] = lib.own(X[..., 2 * s:2 * s + 2], h[s][:, None])[:, 0], lib.own(rep(xq)[..., 2 * s:2 * s + 2], h[s][:, None])[:, 0]
            if t >= (sweeps // 2 if told is None else 0):                                    # instead of the one drawn: 64 drawn by weight, given the other one
                j, w = O.drawn(p, 64, g)
                f, o = lib.own(rep(xq)[..., 2 * s:2 * s + 2], j), ask[1 - s][:, None].expand(-1, 64, -1)
                l = torch.logsumexp(label(decode(f if s == 0 else o, o if s == 0 else f, T, k), rep(D["y"][:, D["M"]:])) + torch.log_softmax(w, 1)[..., None], 1).view(B, chains, -1)
                said, n = l if said is None else torch.logaddexp(said, l), n + 1
    return -(torch.logsumexp(said, 1) - math.log(n * chains)).mean(1)


@torch.no_grad()
def process(D, width, trust, chains=24, steps=600, burn=300, inner=8, seed=0):
    B, M, J, g = len(D["k"]), D["M"], len(AT), torch.Generator("cuda").manual_seed(seed)
    parts = []
    for s in (0, 1):
        x = D["x"][..., 2 * s:2 * s + 2]
        K = torch.exp(-torch.cdist(x, x).square() / (2 * width ** 2)).double()
        R = torch.linalg.cholesky(K[:, :M, :M] + 1e-3 * torch.eye(M, device="cuda"))
        W = torch.cholesky_solve(K[:, :M, M:], R)
        parts.append((R.float(), W.float(), (1 - (K[:, :M, M:] * W).sum(1)).clamp(min=1e-6).sqrt().float()))
    seen = (torch.arange(M, device="cuda")[None] < torch.tensor(AT, device="cuda")[:, None]).float()[None, :, None]
    draw = lambda: torch.stack([(torch.randn(B, J * chains, M, device="cuda", generator=g) @ R.transpose(1, 2)).view(B, J, chains, M) for R, _, _ in parts], 3)      # [B, J, chains, 2, M]
    like = lambda f: trust * (label(decode(f[..., 0, :].flatten(1, 2), f[..., 1, :].flatten(1, 2), D["T"], D["k"]), D["y"][:, :M]).view(B, J, chains, M) * seen).sum(3)
    rand = lambda: torch.rand(B, J, chains, device="cuda", generator=g)
    f, tot, n = draw(), None, 0
    now = like(f)
    for t in range(steps):
        nu, bar, a = draw(), now + torch.log(rand()), rand() * 2 * math.pi
        lo, hi, todo, new, val = a - 2 * math.pi, a, torch.ones_like(a, dtype=torch.bool), f, now
        for _ in range(inner):
            c = f * torch.cos(a)[..., None, None] + nu * torch.sin(a)[..., None, None]
            v = like(c)
            ok = todo & (v > bar)
            new, val, todo = torch.where(ok[..., None, None], c, new), torch.where(ok, v, val), todo & ~ok
            lo, hi = torch.where(a < 0, a, lo), torch.where(a < 0, hi, a)
            a = lo + (hi - lo) * rand()
        f, now = new, val
        if t >= burn and t % 10 == 9:
            q = [f[..., s, :].flatten(1, 2) @ W + sd[:, None] * torch.randn(B, J * chains, D["x"].shape[1] - M, device="cuda", generator=g) for s, (_, W, sd) in enumerate(parts)]
            l = torch.logsumexp(label(decode(*q, D["T"], D["k"]), D["y"][:, M:]).view(B, J, chains, -1), 2)
            tot, n = l if tot is None else torch.logaddexp(tot, l), n + chains
    return {m: -(tot[:, j] - math.log(n)).mean(1) for j, m in enumerate(AT)}


@torch.no_grad()
def simple(D):
    M, r = D["M"], {}
    ok = torch.arange(C, device="cuda")[None] < D["k"][:, None]
    for m in AT:
        p = TB.solved(D["x"][:, :M], D["x"][:, M:], D["y"][:, :M], (torch.arange(M, device="cuda") < m)[None].expand(len(ok), -1), ok, 64).exp()
        r["own law", m] = -((1 - I.DOUBT) * p.gather(2, D["y"][:, M:, None])[..., 0] + I.DOUBT / D["k"][:, None]).log().mean(1)
    r["true", 0] = -label(decode(D["u"][:, None, M:], D["v"][:, None, M:], D["T"], D["k"]), D["y"][:, M:])[:, 0].mean(1)
    return r


if __name__ == "__main__":
    contract.check()
    name, kw = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
    B, seed, t0, N = int(kw.get("problems", 128)), int(kw.get("seed", 6000)), time.time(), int(kw.get("list", 65536))
    print("card", RD.cap(float(kw.get("gb", 6))), "GB", flush=True)
    lib, lap = O.Lib(N, torch.Generator("cuda").manual_seed(4300)), lambda *a: print(*a, round(time.time() - t0), "s", flush=True)
    cut = lambda D, i: {k: v[i] if torch.is_tensor(v) else v for k, v in D.items()}
    P = world(int(kw.get("tune", 32)), "waves", seed + 50)
    lap("practice drawn")
    tried = {(w, t): round(float(torch.stack([v.mean() for v in process(P, w, t).values()]).mean()), 4) for w in (.8, 1.2) for t in (.5, 1.)}
    w, t = min(tried, key=tried.get)
    lap("process", tried)
    long = kw.get("turns", "1") == "1"                                                       # the turns are slow and superseded by refined.py both
    warm = {.35: 0.} if not long else {t_: round(float(torch.stack([turns(P, lib, N, t_, m).mean() for m in (16, 48)]).mean()), 4) for t_ in (.35, .7, 1.)}
    tt = min(warm, key=warm.get)
    lap("turns", warm)
    res = {}
    for kind in kw.get("kinds", "waves,named").split(","):
        D, L = world(B, kind, seed + (kind == "named")), {}
        for i in torch.arange(B, device="cuda").split(32):
            d = cut(D, i)
            put = lambda k, v: L.setdefault(k, []).append(v)
            for k, v in simple(d).items():
                put(k, v)
            for m, v in process(d, w, t).items():
                put(("process", m), v)
            for n in (65536, 1048576) if long else ():
                for (t_, m), v in pairs(d, lib, n, (.35, 1.)).items():
                    put((f"pairs {n}, trust {t_}", m), v)
            for m in AT if long else ():
                put(("turns", m), turns(d, lib, N, tt, m)), put(("one told", m), turns(d, lib, N, tt, m, told=d["v"]))
        L = {k: torch.cat(v) for k, v in L.items()}
        for a in dict.fromkeys(k[0] for k in L):
            print("   ", kind, a.ljust(26), [round(float(L[a, m].mean()), 3) for m in (0, *AT) if (a, m) in L], flush=True)
        over = {f"{a} over {b}, {m}": pair(L[b, m], L[a, m]) for a, b in (("turns", "process"), ("one told", "turns"), ("turns", "own law"), ("turns", "pairs 1048576, trust 0.35")) for m in AT if (a, m) in L and (b, m) in L} | {f"true over turns, {m}": pair(L["turns", m], L["true", 0]) for m in AT if long}
        for k, v in over.items():
            print("       ", kind, k.ljust(44), v, flush=True)
        res[kind] = dict(loss={f"{a} {m}": round(float(v.mean()), 4) for (a, m), v in L.items()}, over=over, by_problem={f"{a} {m}": [round(float(x), 5) for x in v] for (a, m), v in L.items()})
        lap(kind)
    RD.save(f"v3_twofold_{name}", dict(problems=B, seed=seed, listed=N, process={str(k): v for k, v in tried.items()}, turns=warm, results=res, seconds=round(time.time() - t0), complete=True))
