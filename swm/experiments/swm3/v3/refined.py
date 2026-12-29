"""A stronger ordinary reader: listed functions that are IMPROVED on the bought rows. No learned part. python refined.py NAME [seed=44 problems=64 kind=waves keep=128 steps=400 trusts=.7,1 gb=4]
The simulator's functions have 40 numbers (ten waves: direction, phase, weight). Elliptical slices in these numbers leave the exact belief unchanged (prior x proof ** trust), whatever the start; the start is a draw from the list of 65,536 by its own weights.
Random blocks of numbers move, so that a wave can be exchanged while the others stay. What an ever longer list approaches (ceiling.py), this approaches with a bounded number of evaluations.
Practice problems only (the rivals' tuning set), chance rows, one decoder (inventor.decode). Printed: loss of the questions after 8, 24, 48 labels, start and after every quarter of the moves; evaluations of a function at a row."""
import math
import sys
import time

import torch

from swm2.v3gpu import contract, inventor as I, records as RD
import ordinary as O

J = 10                                                                                       # waves of one operation


def unpack(v):
    """v [.., 4 J] normal numbers -> directions, phases, weights as inventor.Waves draws them"""
    W, z, o = v[..., :2 * J].unflatten(-1, (J, 2)) * .9, v[..., 2 * J:3 * J], v[..., 3 * J:]
    return W, 6.3 * .5 * (1 + torch.erf(z / math.sqrt(2))), o


def level(W, p, o):
    """Mean and spread of the function on normal inputs, exactly"""
    e = torch.exp(-.5 * W.square().sum(-1))
    m = (o * torch.sin(p) * e).sum(-1, keepdim=True)
    d = lambda s: torch.exp(-.5 * (W[..., :, None, :] + s * W[..., None, :, :]).square().sum(-1)) * torch.cos(p[..., :, None] + s * p[..., None, :])
    v = .5 * torch.einsum("...i,...ij,...j->...", o, d(-1) - d(1), o)[..., None] - m ** 2
    return m, v.clamp(min=1e-4).sqrt()


def values(v, x):
    """v [B, K, 4 J], x [B, n, 2] -> [B, K, n]"""
    W, p, o = unpack(v)
    m, s = level(W, p, o)
    return ((torch.einsum("bknw,bkw->bkn", torch.sin(torch.einsum("bnd,bkwd->bknw", x, W) + p[:, :, None]), o) - m) / s).clamp(-4, 4)


def packed(lib, h):
    """Listed functions h [B, K] as normal numbers"""
    z = math.sqrt(2) * torch.erfinv((lib.p[h] / 6.3 * 2 - 1).clamp(-1 + 1e-6, 1 - 1e-6))
    return torch.cat([(lib.W[h] / .9).flatten(-2), z, lib.o[h]], -1)


@torch.no_grad()
def move(v, b, trust, steps, g, inner=10, look=None):
    """Elliptical slices: v [B, K, 4 J] -> as many steps on; ``b``: bought rows (x, curves, y, k)"""
    v, now, evals = slices(v, lambda v: trust * O.true(I.decode(values(v, b.x), b.curves, b.k), b.y).sum(2), steps, g, inner, look)
    return v, now, evals * b.y.shape[1]


@torch.no_grad()
def slices(v, like, steps, g, inner=10, look=None):
    """v [B, K, F, 4 J] or [B, K, 4 J]: numbers of one or several unknown functions; ``like``: v -> log proof [B, K]. -> v, log proof, evaluations of all functions of a particle"""
    rand = lambda: torch.rand(v.shape[:2], device=v.device, generator=g)
    grow = lambda t: t[(...,) + (None,) * (v.ndim - 2)]
    now, evals, F = like(v), v.shape[1], v.shape[2:-1]
    for t in range(steps):
        wave = torch.rand(*v.shape[:2], *F, J, device=v.device, generator=g) < (1., .5, .2, .1)[t % 4]      # which waves move
        kind = grow(torch.randint(3, v.shape[:2], device=v.device, generator=g))                         # 0: all their numbers, 1: weights, 2: directions and phases
        on = torch.cat([(wave & (kind != 1)).repeat_interleave(2, -1), wave & (kind != 1), wave & (kind != 2)], -1)
        if F and t % 2:                                                                      # every other step moves one of the functions only
            on = on & (torch.arange(F[0], device=v.device)[:, None] == torch.randint(F[0], (*v.shape[:2], 1, 1), device=v.device, generator=g))
        nu, bar, a = torch.randn(v.shape, device=v.device, generator=g), now + torch.log(rand()), rand() * 2 * math.pi
        lo, hi, todo, new, val = a - 2 * math.pi, a, torch.ones_like(a, dtype=torch.bool), v, now
        for _ in range(inner):
            c = torch.where(on, v * grow(torch.cos(a)) + nu * grow(torch.sin(a)), v)
            l = like(c)
            evals += v.shape[1]
            ok = todo & (l > bar)
            new, val, todo = torch.where(grow(ok), c, new), torch.where(ok, l, val), todo & ~ok
            lo, hi = torch.where(a < 0, a, lo), torch.where(a < 0, hi, a)
            a = lo + (hi - lo) * rand()
        v, now = new, val
        if look is not None:
            look(t + 1, v)
    return v, now, evals


@torch.no_grad()
def start(lib, N, b, trust, K, g):
    """K particles drawn by the list's own weights -> normal numbers [B, K, 4 J]"""
    w = trust * O.proof(lib, N, b).sum(2)
    return packed(lib, torch.multinomial(torch.softmax(w, 1), K, replacement=True, generator=g)), w


@torch.no_grad()
def both(name, kw):
    """Two unknown operations (the problems of twofold.py): particles are PAIRS of functions, 80 numbers. Start: 65,536 pairs drawn by their proof; proof warmed up over the first third of the moves"""
    import evidence
    import twofold as T2
    t0, B, K, steps, N = time.time(), int(kw.get("problems", 128)), int(kw.get("keep", 128)), int(kw.get("steps", 1200)), 65536
    AT, trusts, seed = tuple(int(x) for x in kw.get("at", "8,24,48,96").split(",")), [float(x) for x in kw.get("trusts", ".85").split(",")], int(kw.get("seed", 6000))
    lib, res = O.Lib(N, torch.Generator("cuda").manual_seed(4300)), {}
    for kind in kw.get("kinds", "waves,named").split(","):
        D, L = T2.world(B, kind, seed + (kind == "named")), {}
        M, x, xq = D["M"], D["x"][:, :D["M"]], D["x"][:, D["M"]:]
        for m in AT:
            for trust in trusts:
                for i in torch.arange(B, device="cuda").split(32):
                    d = {k: v[i] if torch.is_tensor(v) else v for k, v in D.items()}
                    g = torch.Generator("cuda").manual_seed(77 + int(i[0]))
                    f = lambda v, x: T2.decode(values(v[:, :, 0], x[..., :2]), values(v[:, :, 1], x[..., 2:]), d["T"], d["k"])
                    say = lambda v: T2.label(f(v, d["x"][:, M:]), d["y"][:, M:])
                    proof = lambda v: T2.label(f(v, d["x"][:, :m]), d["y"][:, :m]).sum(2)
                    h = torch.randint(N, (2, N), device="cuda", generator=g)
                    w = torch.cat([T2.label(T2.decode(lib.every(d["x"][:, :m, :2], h[0, j]), lib.every(d["x"][:, :m, 2:], h[1, j]), d["T"], d["k"]), d["y"][:, :m]).sum(2) for j in torch.arange(N, device="cuda").split(2048)], 1)
                    j = torch.multinomial(torch.softmax(w * trust * .5, 1), K, replacement=True, generator=g)
                    v, warm = torch.stack([packed(lib, h[0][j]), packed(lib, h[1][j])], 2), steps // 3
                    for q in range(4):
                        v, _, _ = slices(v, lambda v: trust * (.5 + .125 * (q + 1)) * proof(v), warm // 4, g)
                    tot = []

                    def look(t, v):
                        if t % 10 == 0:
                            tot.append(torch.logsumexp(say(v), 1) - math.log(K))
                    v, now, _ = slices(v, lambda v: trust * proof(v), steps - warm, g, look=look)
                    one = lambda l: -(torch.logsumexp(torch.stack(l), 0) - math.log(len(l))).mean(1)
                    n = len(tot)
                    for k, l in {"all": tot, "first half": tot[:n // 2], "second half": tot[n // 2:]}.items():
                        L.setdefault((m, trust, k), []).append(one(l))
                    chains = torch.stack([say(v)[:, a::2].exp().mean(1) for a in (0, 1)])
                    L.setdefault((m, trust, "disagreement of two halves of the particles"), []).append((chains[0] - chains[1]).abs().mean(1))
                print(kind, m, "labels, trust", trust, {k[2]: round(float(torch.cat(v).mean()), 4) for k, v in L.items() if k[:2] == (m, trust)}, round(time.time() - t0), "s", flush=True)
        res[kind] = {f"{m} labels, trust {t}, {k}": [round(float(z), 5) for z in torch.cat(v)] for (m, t, k), v in L.items()}
    RD.save(f"v3_refined_{name}", dict(what="two unknown operations", problems=B, seed=seed, keep=K, steps=steps, by_problem=res, loss={q: {k: round(sum(v) / len(v), 4) for k, v in r.items()} for q, r in res.items()}, complete=True))


@torch.no_grad()
def opened(name, exam, rivals, kw):
    """After the examination, on its opened problems and the SAME bought rows (the list buying one at a time): the improving list beside the net and the locked ordinary whole. Trust as chosen on practice (1 up to 24 labels, .85 beyond). A diagnosis, no verdict"""
    import evidence
    import invent as V
    t0, X, r = time.time(), RD.facts(f"v3_invent_{exam}"), RD.facts(f"v3_invent_{rivals}")
    Z = torch.load(f"{RD.RUNS}/v3_invent_{rivals}_rivals.pt", weights_only=False)
    lib, K, steps, res = O.Lib(65536, torch.Generator("cuda").manual_seed(4300)), int(kw.get("keep", 128)), int(kw.get("steps", 400)), {}
    for kind in ("waves", "named"):
        W, rows, res[kind] = V.seen_by(V.problems(r["seed"], kind, r["problems"], r["open"])), Z[kind]["single", "rows"].cuda(), {}
        for m in (8, 24, 48):
            out = []
            for i in torch.arange(r["problems"], device="cuda").split(64):
                D, g = type(W)(**{k: v[i] for k, v in vars(W).items()}), torch.Generator("cuda").manual_seed(int(i[0]))
                b, trust, tot = O.rows(D, rows[i, :m]), 1. if m <= 24 else .85, []
                v, _ = start(lib, 65536, b, trust, K, g)
                move(v, b, trust, steps, g, look=lambda t, v: tot.append(torch.logsumexp(O.true(I.decode(values(v, D.z), D.asked, D.k), D.asked_y), 1) - math.log(K)) if t > steps // 4 and t % 10 == 0 else None)
                out.append(-(torch.logsumexp(torch.stack(tot), 0) - math.log(len(tot))).mean(1))
            l = torch.cat(out).cpu()
            old = {a: torch.tensor(X["results"][kind]["by_problem"][f"{a} {m}"]) for a in ("on single", "ordinary single strongest")}
            res[kind][m] = dict(loss=round(float(l.mean()), 4), **{f"over {a}": evidence.pair(v, l, 16) for a, v in old.items()}, by_problem=[round(float(x), 5) for x in l])
            print(kind, m, {k: v for k, v in res[kind][m].items() if k != "by_problem"}, {a: round(float(v.mean()), 4) for a, v in old.items()}, round(time.time() - t0), "s", flush=True)
    RD.save(f"v3_refined_{name}", dict(what="opened problems of the examination, diagnosis", exam=exam, rivals=rivals, keep=K, steps=steps, results=res, complete=True))


if __name__ == "__main__" and sys.argv[1] == "opened":
    contract.check()
    kw_ = dict(a.split("=", 1) for a in sys.argv[5:])
    print("card", RD.cap(float(kw_.get("gb", 5))), "GB", flush=True)
    opened(*sys.argv[2:5], kw_)
elif __name__ == "__main__" and sys.argv[1] == "both":
    contract.check()
    kw_ = dict(a.split("=", 1) for a in sys.argv[3:])
    print("card", RD.cap(float(kw_.get("gb", 5))), "GB", flush=True)
    both(sys.argv[2], kw_)
elif __name__ == "__main__":
    import evidence
    import invent as V
    contract.check()
    name, kw, t0 = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 4))), "GB", flush=True)
    B, K, steps, N, kind = int(kw.get("problems", 64)), int(kw.get("keep", 128)), int(kw.get("steps", 400)), 65536, kw.get("kind", "waves")
    D = V.seen_by(V.problems(int(kw.get("seed", 44)), kind, int(kw.get("stored", 128)), 256))
    D = type(D)(**{k: v[:B] for k, v in vars(D).items()})
    lib, g = O.Lib(N, torch.Generator("cuda").manual_seed(4300)), torch.Generator("cuda").manual_seed(23)
    some = torch.arange(B, device="cuda")[:, None].expand(-1, 64)
    print("listed functions written as numbers and back: mean difference", round(float((lib.own(D.x, some) - values(packed(lib, some), D.x)).abs().mean()), 4), "(their level was estimated from 2048 points)", flush=True)
    L, C, last, AT = {}, {}, f"{steps}, second half mixed", (8, 24, 48)
    trusts = [float(x) for x in kw.get("trusts", ".7,1").split(",")]
    for m in AT:
        b = O.rows(D, torch.arange(m, device="cuda").expand(B, -1))
        for trust in trusts:
            v, w = start(lib, N, b, trust, K, g)
            said = lambda v: O.true(I.decode(values(v, D.z), D.asked, D.k), D.asked_y)       # [B, K, Q]
            one = lambda v: -(torch.logsumexp(said(v), 1) - math.log(v.shape[1])).mean(1)
            tot = []
            with torch.no_grad():
                L[m, trust, "start"] = one(v)

            def look(t, v):
                if t % 10 == 0:
                    tot.append(torch.logsumexp(said(v), 1) - math.log(K))
                if t % (steps // 4) == 0:
                    L[m, trust, f"{t}"] = one(v)
                    half = tot[len(tot) // 2:]
                    L[m, trust, f"{t}, second half mixed"] = -(torch.logsumexp(torch.stack(half), 0) - math.log(len(half))).mean(1)
            v, now, C[m] = move(v, b, trust, steps, g, look=look)
            print(m, "labels, trust", trust, {k[2]: round(float(x.mean()), 4) for k, x in L.items() if k[:2] == (m, trust)}, "proof", round(float(now.mean()), 2), "evaluations", C[m], "against", N * m, "of the list", round(time.time() - t0), "s", flush=True)
    best = {m: min(trusts, key=lambda t: float(L[m, t, last].mean())) for m in AT}
    print("best trust", best, {m: round(float(L[m, best[m], last].mean()), 4) for m in AT}, flush=True)
    RD.save(f"v3_refined_{name}", dict(problems=B, kind=kind, keep=K, steps=steps, loss={f"{m} labels, trust {t}, {k}": round(float(v.mean()), 4) for (m, t, k), v in L.items()}, by_problem={f"{m}": [round(float(x), 5) for x in L[m, best[m], last]] for m in AT}, best=best, evaluations=C, complete=True))
