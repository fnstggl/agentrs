"""Round 45: is an operation that was inferred once worth keeping? Streams of problems; the operation nobody has is one of a few that come back, nobody says which or when. No learned part.
python kept.py NAME [streams=64 length=12 pool=3 labels=8 kinds=waves,named seed=.. gb=6]
Every problem has a readout of its own (a donor's, solved from 1024 rows), its own known quantity, 256 open rows, 256 questions; the missing operation is told by paid labels alone. Memory: *ideas*. An idea is the rows of the problems it was used for and PARTICLES functions
drawn by the belief those rows give (refined.slices). A new problem asks: which idea is it, or a new one (chances n / (t + 1) and 1 / (t + 1))? Rows are bought by what their label says about the public questions under that whole mixture. Then the rows are written
to the likeliest idea and its functions are improved on ALL its rows.
  alone      nothing is kept: every problem is a new idea        kept    as above        told    is told which earlier problems had the same operation (ceiling of recognising)
  one idea   all rows of the stream go to one idea               foreign reads the ideas of another stream (its own are written as in kept)        frozen  no idea is written or improved after a third of the stream
Loss of the questions under the donor's readout (inventor.decode); by problem number and by how often the operation was there before. Streams are the units, 16 blocks."""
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

P, N, TRUST = 128, 65536, .85
ARMS = ("alone", "kept", "told", "one idea", "foreign", "frozen")


@torch.no_grad()
def world(S, T, pool, kind, seed, M=256, Q=256, give=False):
    """S streams of T problems; each problem one of ``pool`` operations of its stream -> a list of T problems for all streams, which operation [S, T]"""
    g, c = torch.Generator("cuda").manual_seed(seed), torch.Generator().manual_seed(seed)
    which = torch.stack([torch.cat([torch.randperm(pool, generator=c), torch.randint(pool, (T - pool,), generator=c)])[torch.randperm(T, generator=c)] for _ in range(S)]).cuda()      # every operation at least once
    R, n = I.readouts(256 * math.ceil(3 * S * T / 256), seed + 1), M + Q
    ops = kind.operations(S * pool, g) if hasattr(kind, "operations") else I.Waves(S * pool, g) if kind == "waves" else [torch.randperm(len(A.ST.KNOWN), generator=c)[:pool].tolist() for _ in range(S)]

    def op(o, x):                                                                            # operation o [m] (stream * pool + number) at x [m, n, 2]
        if hasattr(kind, "operations"):                                                      # a drawn kind (kinds.py)
            return ops(x, o)
        if kind == "waves":
            f = I.Waves.__new__(I.Waves)
            f.W, f.p, f.o, f.m, f.s = (getattr(ops, k)[o] for k in "Wpoms")
            return f(x)
        return torch.stack([A.named(ops[i // pool][i % pool], q) for i, q in zip(o.tolist(), x)])
    op.names = lambda s: () if kind == "waves" or hasattr(kind, "operations") else ops[s]
    need, at, out = (torch.arange(S, device="cuda")[:, None] * pool + which).flatten(), 0, [None] * (S * T)
    left = torch.arange(S * T, device="cuda")
    while len(left):                                                                         # a readout for which the operation matters; others are thrown away
        i = torch.arange(at, at + len(left), device="cuda")
        assert at + len(left) <= len(R["k"]), "too few donors"
        at += len(left)
        r, x = {k: v[i] for k, v in R.items()}, torch.randn(len(left), n, 4, device="cuda", generator=g)
        u, v = op(need[left], x[..., :2]), I.Waves(len(left), g)(x[..., 2:])
        y = I.truth(r, torch.stack([u, v], 2))
        ok = (y != I.truth(r, torch.stack([u[:, torch.randperm(n, device="cuda", generator=g)], v], 2))).float().mean(1) > .15
        cu = I.curves(r["table"], v)
        for j in ok.nonzero()[:, 0].tolist():
            out[int(left[j])] = (x[j, :, :2], cu[j].half(), y[j], r["k"][j], u[j])
        left = left[~ok]
    ps = []
    for t in range(T):
        x, cu, y, k, u = (torch.stack([out[s * T + t][q] for s in range(S)]) for q in range(5))
        ps.append(SimpleNamespace(x=x[:, :M], curves=cu[:, :M].float(), y=y[:, :M], z=x[:, M:], asked=cu[:, M:].float(), asked_y=y[:, M:], k=k, u=u[:, M:]))
    return (ps, which, op) if give else (ps, which)


class Ideas:
    def __init__(self, S, T, m):
        z = lambda *a, **k: torch.zeros(S, T, *a, device="cuda", **k)
        self.V, self.n = z(P, 4 * F.J), z()                                                  # functions, problems
        self.x, self.c, self.y, self.on = z(T * m, 2), z(T * m, I.C, I.BINS), z(T * m, dtype=torch.long), z(T * m, dtype=torch.bool)
        self.k = z(T * m, dtype=torch.long)                                                  # classes of the problem a row came from

    def rolled(self):
        o = Ideas.__new__(Ideas)
        vars(o).update({k: v.roll(1, 0) for k, v in vars(self).items()})
        return o


def score(u, c, k, y):
    """u [B, K, n], curves c [B, n, C, BINS], classes k [B, n], labels y [B, n] -> log probabilities [B, K, n]; rows may come from different problems"""
    B, K, n = u.shape
    p = torch.stack([I.at(c[:, None, :, q].expand(-1, K, -1, -1), u) for q in range(I.C)], 3)
    ok = torch.arange(I.C, device=u.device)[None, None] < k[..., None]
    p = (1 - I.DOUBT) * torch.softmax(p.masked_fill(~ok[:, None], -torch.inf), 3) + I.DOUBT * ok[:, None] / k[:, None, :, None]
    return p.gather(3, y[:, None, :, None].expand(-1, K, -1, 1))[..., 0].log()


def improve(v, x, c, k, y, on, steps, g):
    """Functions v [B, P, 40] on the rows that are there"""
    like = lambda v: TRUST * (score(F.values(v, x), c, k, y) * on[:, None]).sum(2)
    warm = steps // 4
    v = F.slices(v, lambda v: .7 * like(v), warm, g)[0]
    return F.slices(v, like, steps - warm, g)[0]


@torch.no_grad()
def stream(ps, which, arm, lib, m=8, lots=(4, 4), steps=300, seed=0, take=None, give=False):
    """-> loss [S, T], whether an old idea was recognised rightly [S, T], chance given to a new idea [S, T]
    ``take`` (problem number, how often the operation was there before [S]) -> labels bought [S], at most ``m``: the rows beyond are neither paid nor read"""
    S, T, g = len(which), len(ps), torch.Generator("cuda").manual_seed(seed)
    s, M, L, right, fresh, owner = torch.arange(S, device="cuda"), Ideas(S, T, m), [], [], [], torch.full((S, T), -1, device="cuda")
    for t, D in enumerate(ps):
        R = M.rolled() if arm == "foreign" else M
        ks = D.k[:, None].expand(-1, D.x.shape[1])
        paid = torch.ones(S, m, dtype=torch.bool, device="cuda") if take is None else torch.arange(m, device="cuda")[None] < take(t, (which[:, :t] == which[:, t][:, None]).sum(1))[:, None]
        had = torch.where(R.n > 0, (R.n / (t + 1)).log(), -torch.inf)                        # [S, T] ideas; the last place: a new one
        new = torch.full((S,), -math.log(t + 1), device="cuda")
        if arm == "alone":
            had = torch.full_like(had, -torch.inf)
        elif arm == "one idea" and t:
            new = torch.full_like(new, -torch.inf)
        elif arm == "told":
            same = owner == which[:, t][:, None]
            had, new = torch.where(same, 0., -torch.inf), torch.where(same.any(1), -torch.inf, 0.)
        wI, wN = (had[..., None] - math.log(P)).expand(-1, -1, P).flatten(1), (new[:, None] - math.log(N)).expand(-1, N)      # log weights of the kept functions and of the list
        V, free, got = R.V.flatten(1, 2), torch.ones(S, D.x.shape[1], dtype=torch.bool, device="cuda"), []
        for lot in lots:
            i, a = O.drawn(torch.cat([wI, wN], 1), 512, g)
            a = torch.where(torch.isfinite(a), a, -1e9)
            v = torch.where((i < V.shape[1])[..., None], V.gather(1, i.clamp(max=V.shape[1] - 1)[..., None].expand(-1, -1, 4 * F.J)), F.packed(lib, (i - V.shape[1]).clamp(min=0)))
            j = I.worth(I.decode(F.values(v, D.x), D.curves, D.k), torch.log_softmax(a, 1), I.decode(F.values(v, D.z), D.asked, D.k), free, lot, g)
            free = free.scatter(1, j, False)
            got.append(j)
            b, q = O.rows(D, j), paid[:, sum(len(v[0]) for v in got[:-1]):][:, None, :lot]
            wI = wI + TRUST * (score(F.values(V, b.x), b.curves, ks[:, :lot], b.y) * q).sum(2)
            wN = wN + TRUST * (O.proof(lib, N, b) * q).sum(2)
        j = torch.cat(got, 1)
        b = O.rows(D, j)
        each = torch.cat([torch.logsumexp(wI.view(S, T, P), 2), torch.logsumexp(wN, 1, keepdim=True)], 1)      # [S, T + 1]
        q = torch.softmax(each, 1)
        old = each[:, :T].argmax(1)
        # the likeliest old idea and a new one, each improved on its rows
        k0, on0 = ks[:, :m], paid
        fromlist = F.packed(lib, torch.multinomial(torch.softmax(torch.where(torch.isfinite(wN), wN, -1e9), 1), P, replacement=True, generator=g))
        vN = improve(fromlist, b.x, b.curves, k0, b.y, on0, steps, g)
        rows = [torch.cat([getattr(R, n)[s, old], new_], 1) for n, new_ in (("x", b.x), ("c", b.curves), ("k", k0), ("y", b.y), ("on", on0))]
        most = max(1, int(R.on[s, old].sum(1).max()))                                        # rows stand in front
        rows = [torch.cat([r[:, :most], r[:, -m:]], 1) for r in rows]
        vO = R.V[s, old].gather(1, torch.multinomial(torch.softmax(torch.nan_to_num(wI.view(S, T, P)[s, old], neginf=-1e9), 1), P, replacement=True, generator=g)[..., None].expand(-1, -1, 4 * F.J))
        vO = improve(vO, rows[0], rows[1], rows[2].clamp(min=2), rows[3], rows[4], steps, g)
        share = torch.where(q[:, T] >= 1 - 1e-6, 0., q[s, old] / (q[s, old] + q[:, T]))      # how much the old one counts
        say = lambda v: torch.logsumexp(O.true(I.decode(F.values(v, D.z), D.asked, D.k), D.asked_y), 1) - math.log(P)
        L.append(-torch.logaddexp(say(vO) + share.clamp(min=1e-9).log()[:, None], say(vN) + (1 - share).clamp(min=1e-9).log()[:, None]).mean(1))
        seen = (which[:, :t] == which[:, t][:, None]).any(1)
        right.append(torch.where(seen, (share > .5) & (owner[s, old] == which[:, t]), share <= .5))
        fresh.append(1 - share)
        if arm == "alone" or arm == "frozen" and t >= T // 3:
            continue
        if arm == "foreign":                                                                 # its own ideas grow as in "told", so that what the neighbour reads is a proper memory
            same = owner == which[:, t][:, None]
            use, to = same.any(1), torch.where(same.any(1), same.float().argmax(1), torch.full_like(old, t))
        else:
            use, to = share > .5, torch.where(share > .5, old, torch.full_like(old, t))      # place t is free: at most one idea a problem
        place = M.on[s, to].sum(1, keepdim=True) + torch.arange(m, device="cuda")[None]
        r = s[:, None]
        M.x[r, to[:, None], place], M.c[r, to[:, None], place], M.y[r, to[:, None], place], M.k[r, to[:, None], place], M.on[r, to[:, None], place] = b.x, b.curves, b.y, k0, on0
        if arm == "foreign":
            a = [getattr(M, n)[s, to][:, :m * (t + 1)] for n in ("x", "c", "k", "y", "on")]
            M.V[s, to] = improve(torch.where(use[:, None, None], M.V[s, to], vN), a[0], a[1], a[2].clamp(min=2), a[3], a[4], steps, g)
        else:
            M.V[s, to] = torch.where(use[:, None, None], vO, vN)
        M.n[s, to] += 1
        owner[s, to] = torch.where(use, owner[s, to], which[:, t])
    return (torch.stack(L, 1), torch.stack(right, 1).float(), torch.stack(fresh, 1), *((M, owner) if give else ()))


@torch.no_grad()
def several(ps, which, lib, m=8, lots=(4, 4), steps=300, seed=0, H=16, G=4, alpha=1., faith=TRUST):
    """As ``kept``, but nobody has to decide at once which problems belong together: H competing histories (partitions of the problems so far) live on with their evidence. An idea is a SET of problems; the same set in several histories is one idea.
    A new problem weighs every idea by the histories that hold it; the G likeliest and a new one take in its rows, are improved, and answer as a mixture; then every history branches and the H likeliest stay.
    ``faith``: weight of a label in the evidence for a history, ``alpha``: how readily something new is expected. -> loss, share of belief on ideas made of the right problems alone [S, T]"""
    S, T, g, r = len(which), len(ps), torch.Generator("cuda").manual_seed(seed), torch.arange(len(which), device="cuda")
    U = T * (G + 1)
    V, mask, live = torch.zeros(S, U, P, 4 * F.J, device="cuda"), torch.zeros(S, U, T, dtype=torch.bool, device="cuda"), torch.zeros(S, U, dtype=torch.bool, device="cuda")
    part, lw = torch.zeros(S, H, U, dtype=torch.bool, device="cuda"), torch.full((S, H), -torch.inf, device="cuda")
    lw[:, 0] = 0
    X, C, Y, K, L, right = [], [], [], [], [], []
    for t, D in enumerate(ps):
        ks, n = D.k[:, None].expand(-1, D.x.shape[1]), mask.sum(2)
        inside = torch.logsumexp(torch.where(part, lw[..., None], -torch.inf), 1) if t else torch.full((S, U), -torch.inf, device="cuda")
        had, new = inside + torch.where(n > 0, n, 1).log() - math.log(t + alpha), torch.full((S,), math.log(alpha / (t + alpha)), device="cuda")
        top = min(U, 24)
        near = had.topk(top, 1).indices                                                      # ideas that some history holds
        hs = had.gather(1, near)
        Vn = V[r[:, None], near].flatten(1, 2)
        wI, wN = (hs[..., None] - math.log(P)).expand(-1, -1, P).flatten(1), (new[:, None] - math.log(N)).expand(-1, N)
        pI, pN, free, got = torch.zeros_like(wI), torch.zeros(S, N, device="cuda"), torch.ones(S, D.x.shape[1], dtype=torch.bool, device="cuda"), []
        for lot in lots:
            i, a = O.drawn(torch.cat([wI + TRUST * pI, wN + TRUST * pN], 1), 512, g)
            a = torch.where(torch.isfinite(a), a, -1e9)
            v = torch.where((i < Vn.shape[1])[..., None], Vn.gather(1, i.clamp(max=Vn.shape[1] - 1)[..., None].expand(-1, -1, 4 * F.J)), F.packed(lib, (i - Vn.shape[1]).clamp(min=0)))
            j = I.worth(I.decode(F.values(v, D.x), D.curves, D.k), torch.log_softmax(a, 1), I.decode(F.values(v, D.z), D.asked, D.k), free, lot, g)
            free = free.scatter(1, j, False)
            got.append(j)
            b = O.rows(D, j)
            pI = pI + score(F.values(Vn, b.x), b.curves, ks[:, :lot], b.y).sum(2)
            pN = pN + O.proof(lib, N, b).sum(2)
        b, k0 = O.rows(D, torch.cat(got, 1)), ks[:, :m]
        X.append(b.x), C.append(b.curves), Y.append(b.y), K.append(k0)
        x, c, y, k = (torch.cat(q, 1) for q in (X, C, Y, K))                                 # all rows of the stream so far
        eI, eN = torch.logsumexp((faith * pI).view(S, top, P), 2) - math.log(P), torch.logsumexp(faith * pN, 1) - math.log(N)
        best = (hs + eI).topk(min(G, top), 1)
        e, u = eI.gather(1, best.indices), near.gather(1, best.indices)                      # the ideas that take the new rows in
        ids, there = t * (G + 1) + torch.arange(G + 1, device="cuda"), torch.isfinite(best.values)
        for q in range(G + 1):
            if q < G:
                if not bool(there[:, q].any()):
                    continue
                m_ = mask[r, u[:, q]].clone()
                w = (TRUST * pI).view(S, top, P)[r, best.indices[:, q]]
                v0 = V[r, u[:, q]].gather(1, torch.multinomial(torch.softmax(w, 1), P, replacement=True, generator=g)[..., None].expand(-1, -1, 4 * F.J))
            else:
                m_, v0 = torch.zeros(S, T, dtype=torch.bool, device="cuda"), F.packed(lib, torch.multinomial(torch.softmax(TRUST * pN, 1), P, replacement=True, generator=g))
            m_[:, t] = True
            on = m_[:, :t + 1].repeat_interleave(m, 1)
            most = int(on.sum(1).max())
            at = on.float().topk(most, 1).indices                                            # only rows that somebody uses
            V[:, ids[q]] = improve(v0, x[r[:, None], at], c[r[:, None], at], k[r[:, None], at], y[r[:, None], at], on.gather(1, at), steps, g)
            mask[:, ids[q]] = m_
        share = torch.log_softmax(torch.cat([best.values, (new + eN)[:, None]], 1), 1)       # [S, G + 1]
        say = torch.stack([torch.logsumexp(O.true(I.decode(F.values(V[:, i], D.z), D.asked, D.k), D.asked_y), 1) - math.log(P) for i in ids.tolist()], 1)
        L.append(-torch.logsumexp(say + share[..., None], 1).mean(1))
        same = which[:, :t + 1] == which[:, t][:, None]
        pure = torch.stack([(mask[:, i, :t + 1] & ~same).sum(1) == 0 for i in ids.tolist()], 1)
        alone = mask[:, ids[G], :t + 1].sum(1)[:, None].expand(-1, G + 1).clone()
        alone[:, :G] = 0
        seen = same[:, :t].any(1)
        fine = torch.where(seen[:, None], pure & (alone == 0), pure)
        right.append((share.exp() * fine).sum(1))
        # every history branches: the new problem joins one of its ideas, or stands alone
        join = lw[..., None] + torch.where(part.gather(2, u[:, None].expand(-1, H, -1)), 0., -torch.inf) + (n.gather(1, u).clamp(min=1).log() + e)[:, None]
        w = torch.cat([join, (lw + math.log(alpha) + eN[:, None])[..., None]], 2).flatten(1)
        z = w.topk(H, 1)
        h, q = z.indices // (G + 1), z.indices % (G + 1)
        part = part.gather(1, h[..., None].expand(-1, -1, U)).clone()
        old = torch.cat([u, torch.zeros(S, 1, dtype=torch.long, device="cuda")], 1).gather(1, q)
        part.scatter_(2, old[..., None], part.gather(2, old[..., None]) & (q == G)[..., None])
        part.scatter_(2, ids[q][..., None], True)
        lw = z.values - torch.logsumexp(z.values, 1, keepdim=True)
        part &= torch.isfinite(lw)[..., None]
    return torch.stack(L, 1), torch.stack(right, 1).float(), torch.logsumexp(torch.where(part, lw[..., None], -torch.inf), 1).exp()


PLANS = {"8 each": lambda t, n: torch.full_like(n, 8), "14 then 6": lambda t, n: torch.where(n == 0, 14, 6), "20 then 4": lambda t, n: torch.where(n == 0, 20, 4), "24, 8, then 0": lambda t, n: torch.where(n == 0, 24, torch.where(n == 1, 8, 0)),
         "4 then 9": lambda t, n: torch.where(n == 0, 4, 9), "by place 14 to 2": lambda t, n: torch.full_like(n, (14, 13, 12, 11, 10, 9, 7, 6, 5, 4, 3, 2)[t])}

if __name__ == "__main__" and sys.argv[1] == "invest":                                       # is there anything to win by spending the same labels unevenly? every arm is told which problems belong together
    contract.check()
    kw = dict(a.split("=", 1) for a in sys.argv[3:])
    print("card", RD.cap(float(kw.get("gb", 6))), "GB", flush=True)
    S, T, t0 = int(kw.get("streams", 64)), 12, time.time()
    lib, rec = O.Lib(N, torch.Generator("cuda").manual_seed(4300)), {}
    ps, which = world(S, T, 3, kw.get("kind", "waves"), int(kw.get("seed", 9700)))
    before = torch.stack([(which[:, :t] == which[:, t][:, None]).sum(1) for t in range(T)], 1)
    for n, f in PLANS.items():
        bought = torch.stack([f(t, before[:, t]) for t in range(T)], 1).float()
        rec[n], _, _ = stream(ps, which, kw.get("arm", "told"), lib, m=24, lots=(4, 4, 8, 8), take=f)
        print(n.ljust(20), round(float(rec[n].mean()), 4), "labels a problem", round(float(bought.mean()), 2), {b: round(float(rec[n][before == b].mean()), 3) for b in range(5)}, "over 8 each", evidence.pair(rec["8 each"].mean(1), rec[n].mean(1), 16), round(time.time() - t0), "s", flush=True)
    RD.save(f"v3_kept_{sys.argv[2]}", dict(what="practice: labels spent unevenly", streams=S, loss={k: round(float(v.mean()), 4) for k, v in rec.items()}, over={k: evidence.pair(rec["8 each"].mean(1), v.mean(1), 16) for k, v in rec.items()}, complete=True))
elif __name__ == "__main__" and sys.argv[1] == "tune":
    contract.check()
    kw = dict(a.split("=", 1) for a in sys.argv[3:])
    print("card", RD.cap(float(kw.get("gb", 6))), "GB", flush=True)
    S, T, t0 = int(kw.get("streams", 32)), int(kw.get("length", 12)), time.time()
    lib = O.Lib(N, torch.Generator("cuda").manual_seed(4300))
    ps, which = world(S, T, 3, "waves", int(kw.get("seed", 9700)))
    before = torch.stack([(which[:, :t] == which[:, t][:, None]).sum(1) for t in range(T)], 1)
    out = {}
    show = lambda n, L, R: print(n.ljust(40), round(float(L.mean()), 4), {b: round(float(L[before == b].mean()), 3) for b in range(5)}, "belief on the right", {b: round(float(R[before == b].mean()), 2) for b in range(5)}, round(time.time() - t0), "s", flush=True)
    for a in kw.get("arms", "alone,kept,told").split(","):
        out[a], R, _ = stream(ps, which, a, lib)
        show(a, out[a], R)
    for f in (float(q) for q in kw.get("faith", ".4,.6,.85").split(",")):
        for al in (float(q) for q in kw.get("alpha", "1").split(",")):
            for h in (int(q) for q in kw.get("H", "16").split(",")):
                n = f"several, faith {f}, alpha {al}, H {h}"
                out[n], R, _ = several(ps, which, lib, H=h, alpha=al, faith=f)
                show(n, out[n], R)
    a = "kept" if "kept" in out else None
    for n in out:
        if a and n != a:
            print(n, "over kept", evidence.pair(out[a].mean(1), out[n].mean(1), 16), flush=True)
    RD.save(f"v3_kept_{sys.argv[2]}", dict(what="practice", streams=S, length=T, loss={k: round(float(v.mean()), 4) for k, v in out.items()}, by_before={k: {b: round(float(v[before == b].mean()), 4) for b in range(5)} for k, v in out.items()}, complete=True))
elif __name__ == "__main__":
    contract.check()
    name, kw, t0 = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 6))), "GB", flush=True)
    S, T, pool, m, seed = int(kw.get("streams", 64)), int(kw.get("length", 12)), int(kw.get("pool", 3)), int(kw.get("labels", 8)), int(kw["seed"])
    lots, lib, pair, res = (4,) * (m // 4), O.Lib(N, torch.Generator("cuda").manual_seed(4300)), lambda a, b: evidence.pair(a, b, 16), {}
    for kind in kw.get("kinds", "waves,named").split(","):
        ps, which = world(S, T, pool, kind, seed + 10 * (kind == "named"))
        before = torch.stack([(which[:, :t] == which[:, t][:, None]).sum(1) for t in range(T)], 1)
        print(kind, "drawn", round(time.time() - t0), "s", flush=True)
        L = {"true": torch.stack([-O.true(I.decode(D.u[:, None], D.asked, D.k), D.asked_y)[:, 0].mean(1) for D in ps], 1)}
        note = {}
        for arm in kw.get("arms", ",".join(ARMS)).split(","):
            L[arm], right, fresh = stream(ps, which, arm, lib, m, lots, int(kw.get("steps", 300)))
            by = {f"{b} before": round(float(L[arm][before == b].mean()), 3) for b in range(5) if int((before == b).sum()) > S // 4}
            note[arm] = dict(by_before=by, by_place=[round(float(v), 3) for v in L[arm].mean(0)], recognised={f"{b} before": round(float(right[before == b].mean()), 3) for b in range(5) if int((before == b).sum()) > S // 4})
            print("   ", kind, arm.ljust(9), round(float(L[arm].mean()), 4), note[arm], round(time.time() - t0), "s", flush=True)
        back = (before > 0).float()
        mean = lambda x, w: (x * w).sum(1) / w.sum(1).clamp(min=1)
        late = torch.arange(T, device="cuda")[None] >= T // 2
        over = {}
        for a, b in (("kept", "alone"), ("told", "alone"), ("told", "kept"), ("kept", "one idea"), ("kept", "foreign"), ("kept", "frozen"), ("foreign", "alone"), ("true", "told")):
            if a in L and b in L:
                gain = L[b] - L[a]
                over[f"{a} over {b}, all"] = pair(L[b].mean(1), L[a].mean(1))
                over[f"{a} over {b}, first time"] = pair(mean(gain, 1 - back), torch.zeros(S, device="cuda"))
                over[f"{a} over {b}, came back"] = pair(mean(gain, back), torch.zeros(S, device="cuda"))
                over[f"{a} over {b}, second half over first half"] = pair(mean(gain, late.float()), mean(gain, (~late).float()))
        for k, v in over.items():
            print("       ", kind, k.ljust(48), v, flush=True)
        res[kind] = dict(loss={k: round(float(v.mean()), 4) for k, v in L.items()}, notes=note, over=over, by_problem={k: [[round(float(x), 4) for x in r] for r in v] for k, v in L.items()}, before=before.tolist())
    print("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    RD.save(f"v3_kept_{name}", dict(streams=S, length=T, pool=pool, labels=m, seed=seed, trust=TRUST, particles=P, results=res, complete=True))
