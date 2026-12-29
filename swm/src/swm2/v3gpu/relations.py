"""When should a discovery be revised? Practice without end for a learner that carries knowledge from a donor to a recipient (R000046/F93, R000047/F94; the test groups of that experiment come from the CPU worker, not from here).

A group: a donor with 1024 labelled rows of a law f, and four recipients whose first eight rows and labels are THE SAME, all from one half of the inputs ("inside": one column on one side of zero):
    holds      f everywhere                               reversed   outside the classes of f in reverse order
    other      an independent law outside                 no value   as reversed, but every question lies inside: the contradiction is there and does not matter
Labels are sold in lots of four at ``PRICE`` nats: one name sells rows inside (placebo, the same answers for all four), the other rows outside. Which is which is drawn per group and shows only in the inputs.

What is prepared for every group (``Bank``), all from the donor alone: which columns matter to it (backward elimination by leave-one-out scores of 256 donor rows) and its forecast for every row and question (exact solve on all
1024 rows). Nothing of it depends on which recipient is asked."""
import math

import torch

from . import keyed as KE, solve as SO

KINDS = ("holds", "reversed", "other", "no value")
FIRST, LOT, LOTS, ASKED, DONOR, PRICE, REF, D, C = 8, 4, 6, 256, 1024, 0.01, 1024, 10, 4
PRACTICE, FRESH = ("linear", "additive", "pair", "mlp", "tree", "radial", "periodic"), ("gate3", "power", "density", "maxplus", "parity3", "rational")
BOUGHT = FIRST + 2 * LOT * LOTS                                                              # the first rows, then the lots of name 0, then those of name 1


def law(key, X, fams):
    """[G, N] scores of X [G, N, D] by one law a group, on two to four of its columns: standardised by the last ``REF`` rows, a tenth of noise in every second one. Also which columns [G, D]"""
    G, N, _ = X.shape
    u = lambda n, *s: KE.uniform(key, ("law", n), *s)
    z = lambda n, *s: KE.normal(key, ("law", n), *s)
    d = (X.abs().sum(1) > 0).sum(1)                                                          # columns that are there
    a = 2 + (u("many", 1)[:, 0] * 3).long()
    I = u("which", D).masked_fill(torch.arange(D, device=X.device)[None] >= d[:, None], 9.0).argsort(1)[:, :4]
    on = (torch.arange(4, device=X.device)[None] < a[:, None]).float()
    Z = X.gather(2, I[:, None].expand(-1, N, -1)) * on[:, None]
    w, v, b = z("w", 4), z("v", 4), z("b", 4)
    col = lambda i: Z.gather(2, (i % a)[:, None, None].expand(-1, N, 1))[..., 0]
    P = (u("pairs", 3, 2) * 4).long()
    P[..., 1] = torch.where(P[..., 0] % a[:, None] == P[..., 1] % a[:, None], P[..., 1] + 1, P[..., 1])
    few = lambda n, m: torch.arange(m, device=X.device)[None] < (1 + (u(n, 1) * m).long())
    zero = torch.zeros(G, dtype=torch.long, device=X.device)
    out = {}

    def tree():
        s = 0
        for t in range(3):
            node = torch.zeros(G, N, dtype=torch.long, device=X.device)
            deep = 2 + (u(f"deep {t}", 1) * 3).long()
            for l in range(4):
                i, c = (u(f"split {t} {l}", 32) * a[:, None]).long(), 0.8 * z(f"cut {t} {l}", 32)
                on_ = Z.gather(2, i.gather(1, node % 32)[..., None])[..., 0] > c.gather(1, node % 32)
                node = torch.where(l < deep, 2 * node + on_, node)
            s = s + z(f"leaf {t}", 64).gather(1, node % 64) * few("trees", 3)[:, t:t + 1]
        return s + 1e-3 * Z[..., 0]
    make = dict(
        linear=lambda: (Z * w[:, None]).sum(2),
        additive=lambda: (w[:, None] * torch.tanh(3 * v[:, None] * (Z - 0.5 * b[:, None])) + 0.7 * z("c", 4)[:, None] * Z ** 2 * (u("bent", 4) < 0.5)[:, None]).sum(2),
        pair=lambda: sum(z("p", 3)[:, j:j + 1] * col(P[:, j, 0]) * col(P[:, j, 1]) * few("how many", 3)[:, j:j + 1] for j in range(3)) + 0.5 * (Z * w[:, None]).sum(2) * (u("plus", 1) < 0.5),
        mlp=lambda: torch.einsum("gnh,gh->gn", torch.tanh(Z @ (z("in", 4, 12) * 1.0) + z("off", 12)[:, None]), z("out", 12) * few("units", 12)),
        tree=tree,
        radial=lambda: sum(z("height", 4)[:, j:j + 1] * torch.exp(-((Z - z(f"centre {j}", 4)[:, None] * on[:, None]) ** 2).sum(2) / (0.7 * a[:, None])) * few("centres", 4)[:, j:j + 1] for j in range(4)),
        periodic=lambda: torch.sin((1.5 + 2.5 * u("rate", 1)) * (col(zero) * w[:, :1] + col(zero + 1) * w[:, 1:2]) + 6 * u("phase", 1)) + 0.3 * col(a - 1),
        gate3=lambda: 2 * col(zero) * col(zero + 1) * (col(zero + 2) > 0.5 * w[:, :1]) + 0.2 * col(zero),
        power=lambda: sum(torch.where(u("sign", 2)[:, j:j + 1] < 0.5, -1.0, 1.0) * torch.where(u("odd", 2)[:, j:j + 1] < 0.5, torch.sign(col(zero + j)), 1.0) * col(zero + j).abs() ** (1.5 + 2 * u("power", 1)) for j in range(2)),
        density=lambda: (((Z - 0.5 * w[:, None, :1]).abs() < 0.4 + 0.6 * u("window", 1)[:, None]) * on[:, None]).sum(2) + 0.1 * col(zero),
        maxplus=lambda: (Z * torch.where(u("side", 4) < 0.5, -1.0, 1.0)[:, None] + 0.5 * b[:, None]).masked_fill(on[:, None] == 0, -1e9).amax(2),
        parity3=lambda: torch.sign(col(zero) * col(zero + 1) * col(zero + 2)) + 0.1 * col(zero),
        rational=lambda: (col(zero) + 0.5 * w[:, :1]) / (0.3 + col(zero + 1) ** 2))
    fam = (u("family", 1)[:, 0] * len(fams)).long()
    s = torch.zeros(G, N, device=X.device)
    for j, f in enumerate(fams):
        s = torch.where((fam == j)[:, None], make[f](), s)
    r = s[:, -REF:]
    s = (s - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-9)
    return s + 0.1 * (u("noisy", 1) < 0.5) * KE.normal(key, ("law", "noise"), N), torch.zeros(G, D, device=X.device).scatter_(1, I, on), fam


def matters(X, y, classes, steps=D):
    """Which columns the donor's rows [G, 256, D] need: one after the other is left out as long as the leave-one-out score does not fall by more than a little -> [G, D] of 0 and 1"""
    G, n, _ = X.shape
    keep, on = (X.abs().sum(1) > 0).float(), torch.ones(G, n, dtype=torch.bool, device=X.device)
    none = X[:, :1]
    best = SO.solve(X * keep[:, None], none, y, on, classes)[2]
    for _ in range(steps):
        try_ = (keep[:, None] * (1 - torch.eye(D, device=X.device)))                         # [G, D, D]
        s = SO.solve((X[:, None] * try_[:, :, None]).flatten(0, 1), none.repeat_interleave(D, 0), y.repeat_interleave(D, 0), on.repeat_interleave(D, 0), classes.repeat_interleave(D, 0))[2].view(G, D)
        s = s.masked_fill((keep == 0) | (keep.sum(1, keepdim=True) <= 1), -torch.inf)
        v, j = s.max(1)
        go = v > best - 0.002
        if not go.any():
            break
        keep = torch.where((go[:, None]) & (torch.arange(D, device=X.device)[None] == j[:, None]), 0.0, keep)
        best = torch.where(go, torch.maximum(v, best), best)
    return keep


def groups(key, fams, extra=("law", "outside"), exchanged=False):
    """One batch of groups, unfiltered: ``ok`` says which obey the conditions. X rows: first and lots [G, BOUGHT, D], questions inside, questions outside [G, ASKED, D].
    ``exchanged``: also the labels of a recipient for whom, outside, the law reads another column in the place of one it needs (``swap`` [G, 2]: which two)"""
    G, dev = len(key), key.device
    u = lambda n, *s: KE.uniform(key, ("group", n), *s)
    d, k = 6 + (u("d", 1)[:, 0] * 5).long(), 2 + (u("k", 1)[:, 0] * 3).long()
    N = DONOR + BOUGHT + 2 * ASKED + REF
    X = KE.normal(key, ("group", "x"), N, D) * (torch.arange(D, device=dev)[None] < d[:, None])[:, None]
    c, side = (u("column", 1)[:, 0] * d).long(), torch.where(u("side", 1)[:, 0] < 0.5, -1.0, 1.0)
    name = (u("name", 1)[:, 0] < 0.5).long()                                                 # which name sells the rows outside
    i = torch.arange(N, device=dev)[None]
    lot = (i - DONOR - FIRST) // (LOT * LOTS)                                                # 0 and 1 are the two names
    in_lots, b = (i >= DONOR + FIRST) & (i < DONOR + BOUGHT), DONOR + BOUGHT
    out = torch.where(in_lots, lot == name[:, None], (i >= b + ASKED) & (i < b + 2 * ASKED))
    fixed = (i >= DONOR) & (i < b + 2 * ASKED)
    v = X.gather(2, c[:, None, None].expand(-1, N, 1))[..., 0]
    v = torch.where(fixed, side[:, None] * v.abs() * torch.where(out, 1.0, -1.0), v)
    X = X.scatter(2, c[:, None, None].expand(-1, N, 1), v[..., None])
    outside = side[:, None] * v > 0
    f, used, fam = law(key, X, fams)
    h, _, _ = law(KE.mix(key + KE.phase(extra)), X, fams)

    def bins(s):
        q = torch.sort(s[:, -REF:], 1).values
        t = torch.arange(1, C, device=dev)[None] * REF // k[:, None]
        cut = q.gather(1, t.clamp(max=REF - 1)).masked_fill(t >= REF, torch.inf)
        return (s[..., None] > cut[:, None]).sum(2)
    f, h = bins(f), bins(h)
    names = u("names", C).masked_fill(torch.arange(C, device=dev)[None] >= k[:, None], 9.0).argsort(1)
    call = lambda y: names.gather(1, y)
    laws = torch.stack([call(f), call(torch.where(outside, k[:, None] - 1 - f, f)), call(torch.where(outside, h, f))], 1)      # [G, 3, N]
    y = laws[:, [0, 1, 2, 1]]
    first = f[:, DONOR:DONOR + FIRST]
    many = torch.nn.functional.one_hot(f[:, :DONOR], C).sum(1).masked_fill(torch.arange(C, device=dev)[None] >= k[:, None], DONOR).amin(1)
    q = slice(b + ASKED, b + 2 * ASKED)
    ok = (first != first[:, :1]).any(1) & (many >= DONOR / k / 3) & ((f[:, q] == h[:, q]).float().mean(1) <= (1 / k + 1) / 2)
    more = {}
    if exchanged:
        i1 = u("needed", D).masked_fill(used == 0, 9.0).argmin(1)
        i2 = u("not needed", D).masked_fill((used == 1) | (torch.arange(D, device=dev)[None] >= d[:, None]), 9.0).argmin(1)
        r = torch.arange(G, device=dev)
        Xs = X.clone()
        Xs[r, :, i1], Xs[r, :, i2] = X[r, :, i2], X[r, :, i1]
        fs = bins(law(key, Xs, fams)[0])
        more = dict(swap=torch.stack([i1, i2], 1), y_swapped=call(torch.where(outside, fs, f))[:, DONOR:b + 2 * ASKED])
    return dict(**more, X=X[:, DONOR:b + 2 * ASKED], y=y[:, :, DONOR:b + 2 * ASKED], donor_X=X[:, :DONOR], donor_y=call(f)[:, :DONOR], d=d, k=k, column=c, side=side, telling=name, used=used, fam=fam, ok=ok, names=names)


class Bank:
    """Prepared groups. Everything a learner may use before it buys: d, k, first rows and labels, inputs of the lots, inputs of the questions, the donor's columns and forecasts. Sealed: y of lots (host) and questions (judge)"""
    F = ("X", "y", "k", "d", "said", "keep", "own", "telling", "fam", "column", "side")

    def __init__(self, **k):
        for f in self.F:
            setattr(self, f, k[f])

    def __len__(self):
        return len(self.k)

    def pick(self, i):
        return Bank(**{f: getattr(self, f)[i] for f in self.F})

    @staticmethod
    @torch.no_grad()
    def make(seed, G, fams=PRACTICE, batch=48, say=None):
        got, t = [], 0
        while sum(len(b["k"]) for b in got) < G:
            g = groups(KE.keys(f"relations {seed} {t}", 2 * batch), fams)
            i = g["ok"].nonzero()[:batch, 0]
            got.append(prepared({f: v[i] for f, v in g.items()}))
            t += 1
            if say and t % 20 == 0:
                say(sum(len(b["k"]) for b in got))
        return Bank(**{f: torch.cat([b[f] for b in got])[:G] for f in Bank.F})


def prepared(g):
    """What the donor's rows say, for a batch of groups"""
    classes = torch.arange(C, device=g["k"].device)[None] < g["k"][:, None]
    keep = matters(g["donor_X"][:, :256], g["donor_y"][:, :256], classes)
    on = torch.ones(g["donor_y"].shape, dtype=torch.bool, device=classes.device)
    said, own = [], []
    for a in range(0, len(keep), 16):
        b = slice(a, a + 16)
        _, q, s = SO.solve(g["donor_X"][b] * keep[b, None], g["X"][b] * keep[b, None], g["donor_y"][b], on[b], classes[b])
        said.append(q), own.append(s)
    return {**{f: g[f] for f in ("X", "k", "d", "telling", "fam", "column", "side")}, "y": g["y"].to(torch.uint8), "keep": keep, "said": torch.cat(said), "own": torch.cat(own)}


def asked(bank, kind):
    """[B, ASKED] places (in X, said, y) of the questions of recipients of ``kind`` [B]: three quarters outside, or all inside for "no value" """
    dev = kind.device
    i, o = BOUGHT + torch.arange(ASKED, device=dev), BOUGHT + ASKED + torch.arange(ASKED, device=dev)
    mixed = torch.cat([i[:ASKED // 4], o[:3 * ASKED // 4]])
    return torch.where((kind == 3)[:, None], i[None], mixed[None])


# ---------------------------------------------------------------- ordinary answers, all from the same prepared donor
def renamings():
    import itertools
    return torch.tensor(list(itertools.permutations(range(C))))                              # [24, C]; the first is "nothing renamed"


@torch.no_grad()
def output_maps():
    """[256, C, C] every map of the classes into the classes, T[m, new, old]"""
    import itertools
    m = torch.tensor(list(itertools.product(range(C), repeat=C)))
    return torch.nn.functional.one_hot(m, C).transpose(1, 2).float()


@torch.no_grad()
def controls(g, kind, on, at=None, sure=None):
    """Answers [B, q, C] (log probabilities) of learners without practice for recipients ``kind`` [B] of the groups ``g`` with the rows ``on`` [B, BOUGHT]:
      retain   the donor            discard   exact solve on the recipient's rows (all columns, or the donor's columns: mixed by leave-one-out evidence)            gate   whichever of the two forecast the rows better
      local    the donor inside; outside whichever forecast the rows bought OUTSIDE better
      mixture  the donor inside; outside every renaming of its classes and the few-row learner, weighted by prior (nothing renamed 1/4, another renaming 1/2, unrelated 1/4) x forecasts of the rows bought outside
      maps     as mixture, but over ALL k^k maps of the donor's classes, merges included (R000048/F95: everything that changes outputs only)
      told     PRIVILEGED: the relation is known
    "..., outside rows": the few-row learner outside is fitted to the rows bought outside alone (an auditor found that better). ``sure``: a dict that gets, for every learner that weighs hypotheses, the weight of its best one [B]"""
    B, dev, r = len(g), g.k.device, torch.arange(len(g), device=g.k.device)
    at = asked(g, kind) if at is None else at
    take = lambda v: v.gather(1, at[..., None].expand(-1, -1, v.shape[2]))
    y = g.y[r, kind].long()
    y, X, Q = y[:, :BOUGHT], g.X[:, :BOUGHT], take(g.X)
    classes = torch.arange(C, device=dev)[None] < g.k[:, None]
    away = lambda x: (x.gather(2, g.column[:, None, None].expand(-1, x.shape[1], 1))[..., 0] * g.side[:, None]) > 0
    out_rows, out_q = away(X) & on, away(Q)
    truth = lambda lp: lp.gather(2, y[..., None])[..., 0]
    donor, dq = g.said[:, :BOUGHT], take(g.said)
    few = [SO.solve(X * m, Q * m, y * on, on, classes) for m in (torch.ones_like(g.keep)[:, None], g.keep[:, None])]
    e = torch.stack([(truth(f[0]) * on).sum(1) for f in few], 1)
    w = torch.log_softmax(SO.SURE * e, 1)
    own, fq = (torch.logsumexp(torch.stack([f[i] for f in few], 1) + w[..., None, None], 1) for i in (0, 1))
    ed, ef = truth(donor), truth(own)
    pick = lambda c, a, b: torch.where(c, a, b)
    out = dict(retain=dq, discard=fq, gate=pick(((ed - ef) * on).sum(1)[:, None, None] >= 0, dq, fq))
    lo = ((ed - ef) * out_rows).sum(1) >= 0
    out["local"] = pick((out_q & ~lo[:, None])[..., None], fq, dq)
    any_out = out_rows.any(1)
    away_on = torch.where(any_out[:, None], out_rows, on)                                    # without a row outside there is nothing to fit there
    few2 = [SO.solve(X * m, Q * m, y * away_on, away_on, classes) for m in (torch.ones_like(g.keep)[:, None], g.keep[:, None])]
    w2 = torch.log_softmax(SO.SURE * torch.stack([(truth(f[0]) * away_on).sum(1) for f in few2], 1), 1)
    own2, fq2 = (torch.logsumexp(torch.stack([f[i] for f in few2], 1) + w2[..., None, None], 1) for i in (0, 1))
    even = torch.where(classes, -torch.log(g.k.float())[:, None], -1e9)[:, None]
    own2, fq2 = pick(any_out[:, None, None], own2, even.expand_as(own2)), pick(any_out[:, None, None], fq2, even.expand_as(fq2))
    ef2 = truth(own2)
    d1, d2 = ((ed - ef) * out_rows).sum(1), ((ed - ef2) * out_rows).sum(1)
    out["local, outside rows"] = pick((out_q & (d2 < 0)[:, None])[..., None], fq2, dq)
    R = renamings().to(dev)                                                                  # new name of every class
    ok = (R == torch.arange(C, device=dev)).logical_or(classes[:, None]).all(2)              # [B, 24] only existing classes change
    ok &= classes.gather(1, R.flatten()[None].expand(B, -1)).view(B, 24, C).logical_or(~classes[:, None]).all(2)
    many = ok.sum(1, keepdim=True).float()
    prior = torch.where(torch.arange(24, device=dev)[None] == 0, 0.25, 0.5 / (many - 1)).masked_fill(~ok, 0)
    name = lambda lp: lp[:, None].expand(-1, 24, -1, -1).gather(3, R.argsort(1)[None, :, None].expand(B, -1, lp.shape[1], -1))      # [B, 24, rows, C]
    er = (name(donor).gather(3, y[:, None, :, None].expand(-1, 24, -1, -1))[..., 0] * out_rows[:, None]).sum(2)
    said = {}
    for word, e_, f_ in (("mixture", ef, fq), ("mixture, outside rows", ef2, fq2)):
        said[word] = lw = torch.log_softmax(torch.cat([torch.log(prior + 1e-30) + er, math.log(0.25) + (e_ * out_rows).sum(1, keepdim=True)], 1), 1)
        out[word] = pick(out_q[..., None], torch.logsumexp(torch.cat([name(dq), f_[:, None]], 1) + lw[..., None, None], 1), dq)
    T = output_maps().to(dev)
    I = torch.eye(C, device=dev)
    fits = ((T.argmax(1)[None] < g.k[:, None, None]) | ~classes[:, None]).all(2) & ((T == I).all(1)[None] | classes[:, None]).all(2)      # [B, 256] existing classes go to existing ones, the rest stay
    prior = torch.where((T == I).flatten(1).all(1)[None], 0.25, 0.5 / (fits.sum(1, keepdim=True) - 1)).masked_fill(~fits, 0)
    soft = lambda p: (1 - 0.02) * p + 0.02 * classes[:, None] / g.k[:, None, None]
    moved = soft(torch.einsum("brc,mdc->bmrd", donor.exp(), T).flatten(1, 2)).view(B, len(T), -1, C)
    em = (torch.log(moved.gather(3, y[:, None, :, None].expand(-1, len(T), -1, -1))[..., 0] + 1e-30) * out_rows[:, None]).sum(2)
    said["maps"] = lw = torch.log_softmax(torch.cat([torch.log(prior + 1e-30) + em, math.log(0.25) + (ef2 * out_rows).sum(1, keepdim=True)], 1), 1)
    joint = soft(dq.exp() @ torch.einsum("bm,mdc->bcd", torch.softmax(lw[:, :-1], 1), T))      # a mixture of maps is one map with fractions
    rest = lw[:, -1].exp().clamp(max=1 - 1e-7)[:, None, None]
    out["maps"] = pick(out_q[..., None], torch.log((1 - rest) * joint + rest * fq2.exp() + 1e-30), dq)
    if sure is not None:
        sure.update({k_: v.exp().amax(1) for k_, v in said.items()} | {"local": torch.sigmoid(d1.abs()), "local, outside rows": torch.sigmoid(d2.abs())})
    y1, y0, o_ = g.y[r, 1].long(), g.y[r, 0].long(), away(g.X) & (g.X.abs().sum(2) > 0)
    turned = torch.zeros(B, C, C, device=dev).index_put_((r[:, None].expand_as(y1).flatten(), y0.flatten(), y1.flatten()), o_.flatten().float(), accumulate=True)
    turned = (turned + turned.transpose(1, 2) + 1e-3 * I).argmax(2)                          # privileged: the renaming itself, from all rows outside; a reversal undoes itself
    rev = torch.full_like(dq, -30.0).scatter_(2, turned[:, None].expand(-1, dq.shape[1], -1), dq)
    rev = torch.log_softmax(torch.maximum(rev, torch.where(classes[:, None], -9.0, -1e9)), 2)
    out["told"] = pick(out_q[..., None], torch.where((kind == 0)[:, None, None], dq, torch.where((kind == 2)[:, None, None], fq, rev)), dq)
    return out


def bought(g, telling, placebo):
    """[B, BOUGHT] rows that are there after so many lots of either sort"""
    i = torch.arange(LOT * LOTS, device=g.k.device)[None]
    n = lambda m: i < m * LOT
    many = torch.where((g.telling == 0)[:, None], torch.tensor([[telling, placebo]], device=i.device), torch.tensor([[placebo, telling]], device=i.device))
    return torch.cat([torch.ones(len(g), FIRST, dtype=torch.bool, device=i.device), n(many[:, :1]), n(many[:, 1:])], 1)
