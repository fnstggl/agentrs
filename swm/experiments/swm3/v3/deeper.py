"""Round 46 (R000074/F122): does an operation inferred in earlier problems make a NEW COMPOSITION cheaper? python deeper.py room NAME [streams=128 history=4 each=8 kinds=waves steps=600 seed=7300 gb=5]
A stream: ``history`` problems in which only u = f(a, b) was missing (``each`` labels bought at chance), then ONE problem that needs u = g(f(a, b), c) with an unseen g. Every problem has a readout and a known quantity of its own.
ROOM, practice, no learned part, no choice of rows, the place of f is told (an upper bound of what keeping can give). Near-exact belief about functions of 40 numbers each (refined.slices); particles are pairs (f, g):
  f true       only g is unknown                      kept          f is one of the 128 functions that the history left behind (its rows are gone), g is unknown
  raw rows     f and g from the rows of the history and the new ones together: no belief made from those rows can know more; the same number of moves
  scratch      f and g from the new rows alone        foreign       kept, but the history of another stream          true        both known
Loss of 256 questions of the new problem after 8, 16, 32 labels. Streams are the units."""
import math
import sys
import time
from types import SimpleNamespace

import torch

from swm2.v3gpu import contract, inventor as I, records as RD
import absent as A
import evidence
import ordinary as O
import refined as F

K, N, TRUST, AT = 128, 65536, .85, (8, 16, 32)


def outer(v, a, c):
    """Functions v [B, K, 40] at (a [B, K, n], c [B, n]) -> [B, K, n]"""
    W, p, o = F.unpack(v)
    m, s = F.level(W, p, o)
    z = a[..., None] * W[:, :, None, :, 0] + c[:, None, :, None] * W[:, :, None, :, 1] + p[:, :, None]
    return ((torch.einsum("bknw,bkw->bkn", torch.sin(z), o) - m) / s).clamp(-4, 4)


@torch.no_grad()
def world(S, H, kind, seed, M=max(AT), Q=256):
    """-> history rows of every stream (x, curves, y, k: S x H x each), the new problem, the true inner and outer values"""
    g, c = torch.Generator("cuda").manual_seed(seed), torch.Generator().manual_seed(seed)
    T, n = H + 1, M + Q
    R, r = I.readouts(256 * math.ceil(3 * S * T / 256), seed + 1), torch.arange(S, device="cuda")
    if kind == "waves":
        w = [I.Waves(S, g) for _ in (0, 1)]

        def op(q, s, x):
            f = I.Waves.__new__(I.Waves)
            f.W, f.p, f.o, f.m, f.s = (getattr(w[q], k)[s] for k in "Wpoms")
            return f(x)
    else:
        w = [torch.randperm(len(A.ST.KNOWN), generator=c)[:2].tolist() for _ in range(S)]
        op = lambda q, s, x: torch.stack([A.named(w[i][q], v) for i, v in zip(s.tolist(), x)])
    out, left, at = [None] * (S * T), torch.arange(S * T, device="cuda"), 0
    while len(left):                                                                         # a readout for which the missing quantity matters; others are thrown away
        i, s, new = torch.arange(at, at + len(left), device="cuda"), left // T, left % T == H
        assert at + len(left) <= len(R["k"]), "too few donors"
        at += len(left)
        d, x = {k: v[i] for k, v in R.items()}, torch.randn(len(left), n, 5, device="cuda", generator=g)
        a, v = op(0, s, x[..., :2]), I.Waves(len(left), g)(x[..., 3:])
        u = torch.where(new[:, None], op(1, s, torch.stack([a, x[..., 2]], 2)), a)
        y = I.truth(d, torch.stack([u, v], 2))
        ok = (y != I.truth(d, torch.stack([u[:, torch.randperm(n, device="cuda", generator=g)], v], 2))).float().mean(1) > .15
        cu = I.curves(d["table"], v)
        for j in ok.nonzero()[:, 0].tolist():
            out[int(left[j])] = (x[j, :, :3], cu[j].half(), y[j], d["k"][j], a[j], u[j])
        left = left[~ok]
    pile = lambda t, q: torch.stack([out[s * T + t][q] for s in range(S)])
    old = SimpleNamespace(**{k: torch.stack([pile(t, q) for t in range(H)], 1) for q, k in enumerate(("x", "curves", "y", "k"))})      # [S, H, ...]
    return old, SimpleNamespace(**{k: pile(H, q) for q, k in enumerate(("x", "curves", "y", "k", "a", "u"))})


def label(u, curves, k, y):
    """log probabilities of labels: u [B, K, n], curves [B, n, C, BINS], k [B] or [B, n]"""
    from kept import score
    return score(u, curves.float(), k if k.ndim == 2 else k[:, None].expand(-1, u.shape[2]), y)


@torch.no_grad()
def read(arm, old, new, m, lib, steps, g, G=None):
    """-> loss of every stream's questions"""
    B, M, nx = len(new.y), max(AT), new.x[:, :m]
    say_new = lambda u: label(u, new.curves[:, :m], new.k, new.y[:, :m]).sum(2)
    say = lambda u: label(u, new.curves[:, M:], new.k, new.y[:, M:])
    if arm == "true":
        return -say(new.u[:, None, M:])[:, 0].mean(1)
    rand = lambda v, s, w: v.gather(1, torch.multinomial(torch.softmax(w, 1), s, replacement=True, generator=g)[..., None].expand(-1, -1, 4 * F.J))
    lists = lambda n: F.packed(lib, torch.randint(N, (B, n), device="cuda", generator=g))
    hist = lambda vf: label(F.values(vf, old.x[..., :2].flatten(1, 2)), old.curves.flatten(1, 2), old.k[:, :, None].expand(-1, -1, old.y.shape[2]).flatten(1), old.y.flatten(1)).sum(2)
    # what the history leaves behind
    if arm in ("kept", "foreign", "raw rows"):
        first = lists(16384)
        w = torch.cat([hist(v) for v in first.split(2048, 1)], 1)
        vf = F.slices(rand(first, K, .5 * TRUST * w), lambda v: .7 * TRUST * hist(v), steps // 4, g)[0]
        vf = F.slices(vf, lambda v: TRUST * hist(v), steps // 2, g)[0]
    inner = (lambda v, x: new.a[:, None, :m].expand(-1, v.shape[1], -1) if x is nx else new.a[:, None, M:].expand(-1, v.shape[1], -1)) if arm == "f true" else (lambda v, x: F.values(v, x[..., :2]))
    # start: 32,768 pairs drawn by their proof on the new rows
    pf = vf.gather(1, torch.randint(K, (B, 32768), device="cuda", generator=g)[..., None].expand(-1, -1, 4 * F.J)) if arm in ("kept", "foreign", "raw rows") else lists(32768)
    pg = lists(32768)
    w = torch.cat([say_new(outer(b, inner(a, nx), nx[..., 2])) for a, b in zip(pf.split(2048, 1), pg.split(2048, 1))], 1)
    j = torch.multinomial(torch.softmax(.5 * TRUST * w, 1), K, replacement=True, generator=g)[..., None].expand(-1, -1, 4 * F.J)
    v, x_q, tot = torch.stack([pf.gather(1, j), pg.gather(1, j)], 2), new.x[:, M:], []
    del pf, pg, w
    both = lambda v: say_new(outer(v[:, :, 1], inner(v[:, :, 0], nx), nx[..., 2]))

    def look(t, v):
        if t % 10 == 0:
            tot.append(torch.logsumexp(say(outer(v[:, :, 1], inner(v[:, :, 0], x_q), x_q[..., 2])), 1) - math.log(K))
    if arm in ("f true", "kept", "foreign"):                                                 # f is a stored function (or the truth): only g moves, and now and then another stored f is proposed
        f, u = v[:, :, 0], v[:, :, 1]
        for part, trust in ((steps // 3, .75 * TRUST), (steps - steps // 3, TRUST)):
            for t in range(part // 10):
                a = inner(f, nx)
                u, now, _ = F.slices(u, lambda z: trust * say_new(outer(z, a, nx[..., 2])), 10, g)
                if arm != "f true":
                    for _ in range(3):
                        f2 = vf.gather(1, torch.randint(K, (B, K), device="cuda", generator=g)[..., None].expand(-1, -1, 4 * F.J))
                        l = trust * say_new(outer(u, inner(f2, nx), nx[..., 2]))
                        yes = torch.rand(B, K, device="cuda", generator=g).log() < l - now
                        f, now = torch.where(yes[..., None], f2, f), torch.where(yes, l, now)
                if trust == TRUST:
                    look(0, torch.stack([f, u], 2))
    else:
        more = hist if arm == "raw rows" else (lambda v: 0.)
        like = lambda v: both(v) + more(v[:, :, 0])
        v = F.slices(v, lambda v: .75 * TRUST * like(v), steps // 3, g)[0]
        F.slices(v, lambda v: TRUST * like(v), steps - steps // 3, g, look=look)
    return -(torch.logsumexp(torch.stack(tot), 0) - math.log(len(tot))).mean(1)


if __name__ == "__main__" and sys.argv[1] == "room":
    contract.check()
    name, kw, t0 = sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 5))), "GB", flush=True)
    S, H, E, steps, seed = int(kw.get("streams", 128)), int(kw.get("history", 4)), int(kw.get("each", 8)), int(kw.get("steps", 600)), int(kw.get("seed", 7300))
    lib, res = O.Lib(N, torch.Generator("cuda").manual_seed(4300)), {}
    arms = kw.get("arms", "true,f true,kept,raw rows,scratch,foreign").split(",")
    for kind in kw.get("kinds", "waves").split(","):
        old, new = world(S, H, kind, seed + (kind == "named"))
        old = SimpleNamespace(**{k: v[:, :, :E] if v.ndim > 2 else v for k, v in vars(old).items()})
        L = {}
        for m in (int(x) for x in kw.get("at", "8,16,32").split(",")):
            for arm in arms:
                out = []
                for i in torch.arange(S, device="cuda").split(32):
                    o = SimpleNamespace(**{k: v[(i + 1) % S if arm == "foreign" else i] for k, v in vars(old).items()})
                    out.append(read(arm, o, SimpleNamespace(**{k: v[i] for k, v in vars(new).items()}), m, lib, steps, torch.Generator("cuda").manual_seed(55 + int(i[0]))))
                L[m, arm] = torch.cat(out)
                print(kind, m, "labels", arm.ljust(10), round(float(L[m, arm].mean()), 4), round(time.time() - t0), "s", flush=True)
            for a, b in (("f true", "scratch"), ("kept", "scratch"), ("raw rows", "scratch"), ("kept", "raw rows"), ("kept", "foreign"), ("f true", "kept")):
                if (m, a) in L and (m, b) in L:
                    print("     ", kind, m, f"{a} over {b}".ljust(26), evidence.pair(L[m, b], L[m, a], 16), flush=True)
        res[kind] = {f"{m} labels, {a}": dict(loss=round(float(v.mean()), 4), by_stream=[round(float(x), 5) for x in v]) for (m, a), v in L.items()}
    RD.save(f"v3_deeper_{name}", dict(what="room for keeping an inner operation, practice", streams=S, history=H, each=E, steps=steps, seed=seed, results=res, complete=True))
