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
def world(S, T, pool, kind, seed, M=256, Q=256):
    """S streams of T problems; each problem one of ``pool`` operations of its stream -> a list of T problems for all streams, which operation [S, T]"""
    g, c = torch.Generator("cuda").manual_seed(seed), torch.Generator().manual_seed(seed)
    which = torch.stack([torch.cat([torch.randperm(pool, generator=c), torch.randint(pool, (T - pool,), generator=c)])[torch.randperm(T, generator=c)] for _ in range(S)]).cuda()      # every operation at least once
    R, n = I.readouts(256 * math.ceil(3 * S * T / 256), seed + 1), M + Q
    ops = I.Waves(S * pool, g) if kind == "waves" else [torch.randperm(len(A.ST.KNOWN), generator=c)[:pool].tolist() for _ in range(S)]

    def op(o, x):                                                                            # operation o [m] (stream * pool + number) at x [m, n, 2]
        if kind == "waves":
            f = I.Waves.__new__(I.Waves)
            f.W, f.p, f.o, f.m, f.s = (getattr(ops, k)[o] for k in "Wpoms")
            return f(x)
        return torch.stack([A.named(ops[i // pool][i % pool], q) for i, q in zip(o.tolist(), x)])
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
    return ps, which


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
def stream(ps, which, arm, lib, m=8, lots=(4, 4), steps=300, seed=0):
    """-> loss [S, T], whether an old idea was recognised rightly [S, T], chance given to a new idea [S, T]"""
    S, T, g = len(which), len(ps), torch.Generator("cuda").manual_seed(seed)
    s, M, L, right, fresh, owner = torch.arange(S, device="cuda"), Ideas(S, T, m), [], [], [], torch.full((S, T), -1, device="cuda")
    for t, D in enumerate(ps):
        R = M.rolled() if arm == "foreign" else M
        ks = D.k[:, None].expand(-1, D.x.shape[1])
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
            b = O.rows(D, j)
            wI = wI + TRUST * score(F.values(V, b.x), b.curves, ks[:, :lot], b.y).sum(2)
            wN = wN + TRUST * O.proof(lib, N, b).sum(2)
        j = torch.cat(got, 1)
        b = O.rows(D, j)
        each = torch.cat([torch.logsumexp(wI.view(S, T, P), 2), torch.logsumexp(wN, 1, keepdim=True)], 1)      # [S, T + 1]
        q = torch.softmax(each, 1)
        old = each[:, :T].argmax(1)
        # the likeliest old idea and a new one, each improved on its rows
        k0, on0 = ks[:, :m], torch.ones(S, m, dtype=torch.bool, device="cuda")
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
        M.x[r, to[:, None], place], M.c[r, to[:, None], place], M.y[r, to[:, None], place], M.k[r, to[:, None], place], M.on[r, to[:, None], place] = b.x, b.curves, b.y, k0, True
        if arm == "foreign":
            a = [getattr(M, n)[s, to][:, :m * (t + 1)] for n in ("x", "c", "k", "y", "on")]
            M.V[s, to] = improve(torch.where(use[:, None, None], M.V[s, to], vN), a[0], a[1], a[2].clamp(min=2), a[3], a[4], steps, g)
        else:
            M.V[s, to] = torch.where(use[:, None, None], vO, vN)
        M.n[s, to] += 1
        owner[s, to] = torch.where(use, owner[s, to], which[:, t])
    return torch.stack(L, 1), torch.stack(right, 1).float(), torch.stack(fresh, 1)


if __name__ == "__main__":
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
