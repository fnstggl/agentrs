"""Small typed graphs as data: programs in postfix order, one interpreter for hundreds of thousands of them at once, the exact evidence of class labels for the value they compute, and an ordinary population search. Nothing here is ever run as code.

Law of reading (given): the value's rank as a normal score t, z = t + noise * normal, k classes of equal size by z, names in any order; noise one of NOISES."""
from __future__ import annotations

import itertools
import math

import torch

UNARY = ("neg", "inv", "square", "root", "exp", "log", "sin", "cos")
BINARY = ("add", "sub", "mul", "div")
CONST = (1., 2., 3., 4., 5., .5, math.pi)
MOST = 14                                                                                    # columns
U0, B0, C0, X0 = 1, 1 + len(UNARY), 1 + len(UNARY) + len(BINARY), 1 + len(UNARY) + len(BINARY) + len(CONST)
WORDS = X0 + MOST                                                                            # 0 is "nothing"
DEEP, NOISES = 7, (.02, .1, .3)
NAMES = ["", *UNARY, *BINARY, *(f"{c:.4g}" for c in CONST), *(f"x{i}" for i in range(MOST))]


def arity(p):
    return ((p >= U0) & (p < B0)).long() + 2 * ((p >= B0) & (p < C0)).long()


neg, inv, square, root, exp, log, sin, cos = (U0 + i for i in range(8))
add, sub, mul, div = (B0 + i for i in range(4))
KEPT = {}


def held(name, make):
    """Constants on the card, made once: making one inside a loop waits for the card every time"""
    if name not in KEPT:
        KEPT[name] = make().cuda()
    return KEPT[name]


def place(S, sp, bad, w, leaves, which, r):
    """One place of every program: takes its arguments from the stack S [Q, DEEP + 1, n], puts its value there.
    One quotient, one product, one sum, one logarithm, one exponential and one sine serve every symbol: root a = exp(log(a) / 2), cos a = sin(a + pi / 2)"""
    a, b, W = S[r, (sp - 1).clamp(min=0)], S[r, (sp - 2).clamp(min=0)], w[:, None]           # top, and the one below
    leaf, two, on = w >= C0, (w >= B0) & (w < C0), w > 0
    minus, turned = (W == neg) | (W == sub), (W == inv) | (W == div)
    total = torch.where(W == neg, 0., b) + torch.where(minus, -a, a)
    product = torch.where(W == square, a, torch.where(W == inv, 1., b)) * torch.where(turned, 1 / a, a)
    l = a.log()
    e = torch.where(W == exp, a.clamp(max=60), .5 * l).exp()
    wave = torch.where(W == cos, a + math.pi / 2, a).sin()
    out = torch.where(minus | (W == add), total, torch.where(turned | (W == mul) | (W == square), product, torch.where(W == log, l, torch.where((W == exp) | (W == root), e, wave))))
    out = torch.where(W >= C0, leaves[which, (w - C0).clamp(min=0)], out)
    to = torch.where(leaf, sp, torch.where(two, sp - 2, sp - 1))
    bad = bad | (on & ((to < 0) | (to > DEEP - 1)))
    to = to.clamp(0, DEEP)
    S.index_put_((r, torch.where(on, to, DEEP)), out)                                        # the last place is a waste bin
    return torch.where(on, to + 1, sp), bad


def run(p, X, which, place=place):
    """p [Q, L] programs, X [B, n, MOST], which [Q] problem of each -> values [Q, n], fine [Q]"""
    Q, L, n = *p.shape, X.shape[1]
    S, sp, r = torch.zeros(Q, DEEP + 1, n, device=p.device), torch.zeros(Q, dtype=torch.long, device=p.device), torch.arange(Q, device=p.device)
    bad = torch.zeros(Q, dtype=torch.bool, device=p.device)
    const = held("const", lambda: torch.tensor([0.] * C0 + list(CONST) + [0.] * MOST))
    leaves = torch.cat([const[C0:X0][None, :, None].expand(len(X), -1, n), X.transpose(1, 2)], 1)      # [B, constants and columns, n]
    for t in range(L):
        sp, bad = place(S, sp, bad, p[:, t], leaves, which, r)
    v = S[:, 0]
    fine = ~bad & (sp == 1) & torch.isfinite(v).all(1) & (v.abs().amax(1) < 1e20)
    v = torch.where(fine[:, None], v, 0.)
    return v, fine & (v.amax(1) - v.amin(1) > 1e-5 * v.abs().amax(1).clamp(min=1e-20))


def scores(v, ref=None):
    """Normal scores of the values by rank: among themselves, or among those on other rows ``ref`` [Q, m]"""
    if ref is None:
        o = v.argsort(1)
        rank = torch.zeros_like(o).scatter(1, o, torch.arange(v.shape[1], device=v.device).expand_as(o)).float()
        return torch.special.ndtri((rank + .5) / v.shape[1])
    s = ref.sort(1).values.contiguous()
    lo, hi = torch.searchsorted(s, v.contiguous()), torch.searchsorted(s, v.contiguous(), right=True)
    return torch.special.ndtri(((lo + hi).float() / 2 + .5) / (ref.shape[1] + 1))


PERM = {k: torch.tensor(list(itertools.permutations(range(k)))) for k in range(2, 6)}


def law(t, k):
    """t [Q, n] -> [Q, n, k, noises]: log chance of the j-th class by rank, one percent of doubt"""
    s = held("noises", lambda: torch.tensor(NOISES))
    q = held(("cuts", k), lambda: torch.special.ndtri(torch.arange(1, k) / k))
    c = torch.special.ndtr((q[None, None, :, None] * (1 + s ** 2).sqrt() - t[..., None, None]) / s)
    c = torch.cat([torch.zeros_like(c[:, :, :1]), c, torch.ones_like(c[:, :, :1])], 2)
    return ((c[:, :, 1:] - c[:, :, :-1]).clamp(min=0) * .99 + .01 / k).log()


def summed(M, k):
    """[Q, j, name, noises] log chance of the rows of a name in the j-th class -> evidence [Q], [Q, orders, noises]"""
    P = held(("orders", k), lambda: PERM[k])
    w = sum(M[:, j, P[:, j]] for j in range(k)) - math.log(len(P) * len(NOISES))             # name of the j-th class is P[., j]
    return torch.logsumexp(w.flatten(1), 1), w


def ranked(v, y, k):
    """``heard(scores(v), y, k)`` for values among themselves: n rows have only n scores, so the law is a table [n, k * noises]"""
    n = v.shape[1]
    table = held(("table", n, k), lambda: law(torch.special.ndtri((torch.arange(n, device="cuda") + .5) / n)[None], k)[0].flatten(1))
    Y = (y.gather(1, v.argsort(1))[:, None] == held(("names", k), lambda: torch.arange(k))[None, :, None]).float()      # names in the order of the values
    return summed((Y.flatten(0, 1) @ table).view(-1, k, k, len(NOISES)).transpose(1, 2), k)


def heard(t, y, k):
    """Evidence of names y [Q, n] for scores t: -> [Q] log evidence, [Q, orders, noises] log weight of every order of the names and noise"""
    return summed(torch.einsum("qnjs,qnc->qjcs", law(t, k), torch.nn.functional.one_hot(y, k).float()), k)


def foretold(t, w, k):
    """Scores of new rows and the weights of ``heard`` -> [Q, n, k] chance of every name"""
    l, P = law(t, k).exp(), held(("orders", k), lambda: PERM[k])
    q = torch.softmax(w.flatten(1), 1).view_as(w)
    J = torch.nn.functional.one_hot(P, k).float()                                            # [orders, j, name]
    return torch.einsum("qnjs,qos,ojc->qnc", l, q, J)


def fused(name="place"):
    """The same function compiled into few kernels (used for large lots only; ``run`` without it is the reference)"""
    if ("fused", name) not in KEPT:
        KEPT["fused", name] = torch.compile(dict(place=place)[name], dynamic=True)
    return KEPT["fused", name]


def price(p, columns, per=1.):
    """Log of a plain prior: every symbol costs the choice of its class and of itself; columns [Q] in use"""
    un, bi, co, x = (p >= U0) & (p < B0), (p >= B0) & (p < C0), (p >= C0) & (p < X0), p >= X0
    return -per * (un * (math.log(len(UNARY)) + 1.9) + bi * (math.log(len(BINARY)) + 1.) + co * (math.log(len(CONST)) + 2.3) + x * (columns[:, None].float().log() + .9)).sum(1)


PLACES, KINDS = 1 + len(UNARY) + 2 * len(BINARY), len(UNARY) + len(BINARY) + len(CONST) + 2            # where a symbol stands (whose argument it is); the symbols, a new column, a column used before


def seats(p):
    """Every symbol's seat [Q, L] (0 the root, else the operation it feeds and as which argument; both sides of + and * are one seat) and kind [Q, L], used columns so far [Q, L]"""
    Q, L = p.shape
    r, a = torch.arange(Q, device=p.device), arity(p)
    st, sp, seat = torch.zeros(Q, DEEP + 2, dtype=torch.long, device=p.device), torch.zeros(Q, dtype=torch.long, device=p.device), torch.zeros(Q, L + 1, dtype=torch.long, device=p.device)
    for t in range(L):
        w, on = p[:, t], p[:, t] > 0
        top, below = st[r, (sp - 1).clamp(0, DEEP + 1)], st[r, (sp - 2).clamp(0, DEEP + 1)]
        two, one_ = a[:, t] == 2, a[:, t] == 1
        first = 1 + len(UNARY) + 2 * (w - B0)
        second = first + ((w == sub) | (w == div)).long()
        seat[r, torch.where(two | one_, top, L)] = torch.where(two, second, w - U0 + 1).clamp(min=0)
        seat[r, torch.where(two, below, L)] = first.clamp(min=0)
        at = torch.where(on, (sp - a[:, t]).clamp(0, DEEP + 1), DEEP + 1)
        st[r, at] = t
        sp = torch.where(on, sp - a[:, t] + 1, sp)
    H = torch.nn.functional.one_hot((p - X0 + 1).clamp(min=0), MOST + 1)[..., 1:].cumsum(1) > 0
    before = torch.nn.functional.pad(H, (0, 0, 1, 0))[:, :-1]                                # columns used in earlier places
    seen = before.gather(2, (p - X0).clamp(min=0)[..., None])[..., 0]
    kind = torch.where(p >= X0, KINDS - 2 + seen.long(), (p - 1).clamp(min=0))
    return seat[:, :L], kind, before.sum(2)


BASE = torch.tensor([math.exp(-1.9) / len(UNARY)] * len(UNARY) + [math.exp(-1.) / len(BINARY)] * len(BINARY) + [math.exp(-2.3) / len(CONST)] * len(CONST) + [.75 * math.exp(-.9), .25 * math.exp(-.9)])


class Habit:
    """A prior over programs, learned from programs with weights: what stands in which seat, mixed with the plain prior by its strength. Without experience it is the plain prior, a used column told from a new one"""

    def __init__(self, strength=20.):
        self.counts, self.strength = torch.zeros(PLACES, KINDS, device="cuda"), strength

    def learn(self, p, weight):
        seat, kind, _ = seats(p)
        self.counts.view(-1).index_add_(0, (seat * KINDS + kind).flatten(), ((p > 0) * weight[:, None]).flatten().float())
        return self

    def table(self):
        base = (BASE / BASE.sum()).cuda()
        whole = self.counts.sum(0)
        middle = (whole + self.strength * base) / (whole.sum() + self.strength)              # every seat leans on all seats together, these on the plain prior
        return ((self.counts + self.strength * middle) / (self.counts.sum(1, keepdim=True) + self.strength)).log()

    def __call__(self, p, columns):
        seat, kind, used = seats(p)
        T, on = self.table() if not hasattr(self, "fixed") else self.fixed, p > 0
        l = T.view(-1)[seat * KINDS + kind]
        choice = torch.where(kind == KINDS - 2, (columns[:, None] - used).clamp(min=1).float().log(), torch.where(kind == KINDS - 1, used.clamp(min=1).float().log(), 0.))
        return ((l - choice) * on).sum(1)

    def fix(self):
        self.fixed = self.table()
        return self


def drawn(Q, L, columns, g, longest=None):
    """Random programs of random odd or even length: at every place a leaf, a one-place or a two-place operation, whatever can still be finished"""
    dev, rand = "cuda", lambda *s: torch.rand(*s, device="cuda", generator=g)
    size = 1 + (rand(Q) * (longest or L)).long().clamp(max=L - 1)
    p, d = torch.zeros(Q, L, dtype=torch.long, device=dev), torch.zeros(Q, dtype=torch.long, device=dev)
    for t in range(L):
        left = size - t - 1                                                                  # places after this one
        on = left >= 0
        ok = torch.stack([(d + 1 <= left + 1) & (d < DEEP - 1), (d >= 1) & (d <= left + 1), d >= 2], 1).float() * held("mix", lambda: torch.tensor([.45, .17, .38]))
        i = (torch.cumsum(ok, 1) / ok.sum(1, keepdim=True).clamp(min=1e-9) < rand(Q)[:, None]).sum(1).clamp(max=2)
        leaf = torch.where(rand(Q) < .2, C0 + (rand(Q) * len(CONST)).long(), X0 + (rand(Q) * columns).long())
        w = torch.where(i == 0, leaf, torch.where(i == 1, U0 + (rand(Q) * len(UNARY)).long(), B0 + (rand(Q) * len(BINARY)).long()))
        p[:, t], d = torch.where(on, w, 0), torch.where(on, d + 1 - i, d)
    return p


def spans(p):
    """[Q, L]: where the part that ends at each place begins"""
    Q, L = p.shape
    st, sp, out, r, a = torch.zeros(Q, DEEP + 2, dtype=torch.long, device=p.device), torch.zeros(Q, dtype=torch.long, device=p.device), torch.zeros_like(p), torch.arange(Q, device=p.device), arity(p)
    for t in range(L):
        on = p[:, t] > 0
        first = torch.where(a[:, t] == 0, t, st[r, (sp - a[:, t]).clamp(min=0)])
        out[:, t] = torch.where(on, first, t)
        at = (sp - a[:, t]).clamp(0, DEEP + 1)
        st[r, torch.where(on, at, DEEP + 1)] = first
        sp = torch.where(on, at + 1, sp)
    return out


def spliced(p, a, b, q, c, d):
    """p with its places a..b replaced by places c..d of q (all [Q]); too long: p stays"""
    Q, L = p.shape
    n, m, k = (p > 0).sum(1), b - a + 1, d - c + 1
    t = torch.arange(L, device=p.device)[None]
    new = n - m + k
    left, mid = t < a[:, None], (t >= a[:, None]) & (t < (a + k)[:, None])
    i = torch.where(left, t, (t - k[:, None] + m[:, None])).clamp(0, L - 1)
    out = torch.where(mid, q.gather(1, (t - a[:, None] + c[:, None]).clamp(0, L - 1)), p.gather(1, i))
    out = torch.where(t < new[:, None], out, 0)
    return torch.where((new <= L)[:, None], out, p)


def children(p, mates, columns, g):
    """One change each: a new part for an old one, a part of a mate, one symbol for another of its class, a part lifted over its parent, or an operation laid around a part"""
    Q, L = p.shape
    rand, r = lambda *s: torch.rand(*s, device="cuda", generator=g), torch.arange(Q, device="cuda")
    n = (p > 0).sum(1)
    at = (rand(Q) * n).long()
    s = spans(p)
    a = s[r, at]
    how = rand(Q)
    fresh = drawn(Q, L, columns, g, longest=5)
    new = spliced(p, a, at, fresh, torch.zeros_like(a), (fresh > 0).sum(1) - 1)
    m, mt = spans(mates), (rand(Q) * (mates > 0).sum(1)).long()
    cross = spliced(p, a, at, mates, m[r, mt], mt)
    w = p[r, at]
    other = torch.where(w >= X0, X0 + (rand(Q) * columns).long(), torch.where(w >= C0, C0 + (rand(Q) * len(CONST)).long(), torch.where(w >= B0, B0 + (rand(Q) * len(BINARY)).long(), U0 + (rand(Q) * len(UNARY)).long())))
    point = p.clone()
    point[r, at] = other
    inner = a + (rand(Q) * (at - a + 1)).long()                                              # some part inside the part
    lift = spliced(p, a, at, p, s[r, inner], inner)
    one = torch.stack([U0 + (rand(Q) * len(UNARY)).long(), torch.zeros_like(n)], 1)
    two = torch.stack([torch.where(rand(Q) < .25, C0 + (rand(Q) * len(CONST)).long(), X0 + (rand(Q) * columns).long()), B0 + (rand(Q) * len(BINARY)).long()], 1)
    extra = torch.where((rand(Q) < .35)[:, None], one, two)
    around = spliced(p, at + 1, at, torch.nn.functional.pad(extra, (0, L - 2)), torch.zeros_like(a), (extra > 0).sum(1) - 1)
    out = torch.where((how < .2)[:, None], new, torch.where((how < .4)[:, None], cross, torch.where((how < .65)[:, None], point, torch.where((how < .75)[:, None], lift, around))))
    return out


def text(p):
    st = []
    for w in (int(q) for q in p if q > 0):
        if w >= C0:
            st.append(NAMES[w])
        elif w >= B0:
            b, a = st.pop(), st.pop()
            st.append(f"({a} {dict(add='+', sub='-', mul='*', div='/')[NAMES[w]]} {b})")
        else:
            st.append(f"{NAMES[w]}({st.pop()})")
    return st[-1]


class Search:
    """One problem batch: X [B, n, MOST] scaled to 1..5 as the inputs of the list are, y [B, n], k one number for all. Islands of a population each; children compete with their parents (annealed), islands trade their best now and then.
    ``worked`` counts programs run"""

    def __init__(self, X, y, k, columns, seed, islands=16, wide=512, L=23, per=1., start=None, prior=None):
        """prior: programs [Q, L], columns [Q], problem of each [Q] -> log prior; none: the plain price"""
        self.X, self.y, self.k, self.columns, self.per, self.L = X, y, k, columns, per, L
        self.prior = prior or (lambda p, columns, which: price(p, columns, per))
        self.B, self.I, self.K, self.g = len(X), islands, wide, torch.Generator("cuda").manual_seed(seed)
        Q = self.B * islands * wide
        self.which, self.worked = torch.arange(self.B, device="cuda").repeat_interleave(islands * wide), 0
        self.p = drawn(Q, L, columns[self.which], self.g, longest=9)
        if start is not None:                                                                # [B, m, L] programs somebody proposes take the first places of every island in turn
            m = min(start.shape[1], islands * wide)
            self.p.view(self.B, islands * wide, L)[:, torch.arange(m, device="cuda") * wide % (islands * wide) + torch.arange(m, device="cuda") // islands] = start[:, :m]
        self.s = self.score(self.p)
        self.keep = [self.best(self.p, self.s, 64)]

    def score(self, p, chunk=65536):
        size = (p > 0).sum(1)
        order, out = size.argsort(), torch.full((len(p),), -1e9, device="cuda")              # short programs together: no steps past their end
        lots = order.split(chunk * 64 // max(64, self.X.shape[1]))
        for i, long in zip(lots, torch.stack([size[i[-1]] for i in lots]).tolist()):
            q = p[i, :long]
            v, fine = run(q, self.X, self.which[i], *([fused("place")] if len(i) >= 4096 else []))
            e, _ = ranked(v, self.y[self.which[i]], self.k)
            out[i] = torch.where(fine, e + self.prior(q, self.columns[self.which[i]], self.which[i]), -1e9)
        self.worked += len(p) // self.B
        return out

    def best(self, p, s, n):
        """The n best of every problem, equal scores once"""
        s, p = s.view(self.B, -1), p.view(self.B, -1, self.L)
        o = s.argsort(1, descending=True)[:, :8 * n]
        v = s.gather(1, o)
        first = torch.cat([torch.ones_like(v[:, :1], dtype=torch.bool), (v[:, 1:] - v[:, :-1]).abs() > 1e-4], 1)
        v2 = torch.where(first, v, -1e9)
        t = v2.topk(n, 1)
        return p.gather(1, o.gather(1, t.indices)[..., None].expand(-1, -1, self.L)), t.values

    def step(self, heat):
        r = lambda: torch.rand(len(self.p), device="cuda", generator=self.g)
        base = torch.arange(len(self.p), device="cuda") // self.K * self.K
        i, j = base + (r() * self.K).long(), base + (r() * self.K).long()                    # a mate: the better of two of its island
        mate = torch.where(self.s[i] > self.s[j], i, j)
        c = children(self.p, self.p[mate], self.columns[self.which], self.g)
        s = self.score(c)
        yes = r().log() * heat < s - self.s
        self.p, self.s = torch.where(yes[:, None], c, self.p), torch.where(yes, s, self.s)

    def go(self, rounds, hot=6., cold=.7, trade=25):
        for t in range(rounds):
            f = (t % 100) / 99                                                               # warm again every hundred rounds
            self.step(hot * (cold / hot) ** f)
            if (t + 1) % trade == 0:
                self.keep.append(self.best(self.p, self.s, 64))
                s, p = self.s.view(self.B, self.I, self.K), self.p.view(self.B, self.I, self.K, self.L)
                top, low = s.topk(8, 2).indices, s.topk(8, 2, largest=False).indices
                b, i = torch.arange(self.B, device="cuda")[:, None, None], torch.arange(self.I, device="cuda")[None, :, None]
                P, V = p[b, i, top].roll(1, 1), s[b, i, top].roll(1, 1)
                p[b, i, low], s[b, i, low] = P, V
        return self

    def found(self, n=64):
        p, s = torch.cat([q for q, _ in self.keep] + [self.best(self.p, self.s, 64)[0]], 1), torch.cat([v for _, v in self.keep] + [self.best(self.p, self.s, 64)[1]], 1)
        o = s.argsort(1, descending=True)
        p, s = p.gather(1, o[..., None].expand(-1, -1, self.L)), s.gather(1, o)
        first = torch.cat([torch.ones_like(s[:, :1], dtype=torch.bool), (s[:, 1:] - s[:, :-1]).abs() > 1e-4], 1)
        t = torch.where(first, s, -1e9).topk(n, 1)
        return p.gather(1, t.indices[..., None].expand(-1, -1, self.L)), t.values

    def answer(self, Z, n=64):
        """Z [B, m, MOST] new rows (their inputs, no labels) -> chances [B, m, k] averaged over the programs found, their values, programs, log weights"""
        p, s = self.found(n)
        q, which = p.flatten(0, 1), torch.arange(self.B, device="cuda").repeat_interleave(n)
        both, fine = run(q, torch.cat([self.X, Z], 1), which)
        m = self.X.shape[1]
        ref = both[:, m:]
        e, w = heard(scores(both[:, :m], ref), self.y[which], self.k)                        # by rank among many rows now, not among the few labelled
        e = torch.where(fine, e + self.prior(q, self.columns[which], which), -1e9).view(self.B, n)
        P = foretold(scores(ref, ref), w, self.k).view(self.B, n, -1, self.k)
        l = torch.log_softmax(e, 1)
        return torch.einsum("bn,bnmk->bmk", l.exp(), P), ref.view(self.B, n, -1), p, l
