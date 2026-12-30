"""Small typed graphs as data: programs in postfix order, one interpreter for hundreds of thousands of them at once, the exact evidence of class labels for the value they compute, and an ordinary population search. Nothing here is ever run as code.

Law of reading (given): the value's rank as a normal score t, z = t + noise * normal, k classes of equal size by z, names in any order; noise one of NOISES."""
from __future__ import annotations

import itertools
import copy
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


class Reading:
    """Evidence of the labels when nobody says how large the classes are, for the search: y [B, n]. Among the labelled rows themselves the border after some classes stands where the counts of their names put it, up to the few rows
    noise carried over it; so for every order of the names, noise and one of ``shifts`` small shifts of the borders the law is a table, and the evidence of a program one product of matrices"""

    def __init__(self, y, k, shifts=4):
        B, n = y.shape
        self.y, self.k, P, S = y, k, held(("orders", k), lambda: PERM[k]), held("noises", lambda: torch.tensor(NOISES))
        count = torch.nn.functional.one_hot(y, k).sum(1).float()                             # [B, k]
        cum = count[:, P].cumsum(2)[..., :-1] / n                                            # [B, orders, k - 1] borders as shares of the rows
        z = torch.special.ndtri(cum.clamp(.5 / n, 1 - .5 / n))
        carried = (n * torch.exp(-z ** 2 / 2)[..., None] / math.sqrt(2 * math.pi) * S * .56).sqrt() / n      # [.., noises] share of rows that noise carries over a border, one deviation
        g = torch.Generator("cuda").manual_seed(17)
        e = torch.randn(shifts, k - 1, device="cuda", generator=g)
        e[0] = 0
        q = torch.special.ndtri((cum[..., None, None] + carried[..., None] * e.T[None, None, :, None, :]).clamp(.25 / n, 1 - .25 / n)).sort(2).values      # [B, orders, k - 1, noises, shifts]
        t = torch.special.ndtri((torch.arange(n, device="cuda") + .5) / n)
        self.borders = q                                                                     # [B, orders, k - 1, noises, shifts]
        c = torch.special.ndtr((q[:, :, None] * (1 + S[:, None] ** 2).sqrt() - t[None, None, :, None, None, None]) / S[:, None])      # [B, orders, n, k - 1, noises, shifts]
        c = torch.cat([torch.zeros_like(c[:, :, :, :1]), c, torch.ones_like(c[:, :, :, :1])], 3)
        l = ((c[:, :, :, 1:] - c[:, :, :, :-1]).clamp(min=0) * .99 + .01 / k).log()          # by class
        inverse = P.argsort(1)                                                               # [orders, name] -> class
        l = l.gather(3, inverse[None, :, None, :, None, None].expand(B, -1, n, -1, *l.shape[4:]))      # by name
        self.table, self.spread = l.permute(0, 3, 2, 1, 4, 5).reshape(B, k * n, -1), math.log(len(P) * len(NOISES) * shifts)

    def __call__(self, v):
        """v [B, M, n] -> [B, M] log evidence, up to one number a problem"""
        B, M, n = v.shape
        o = self.y[:, None].expand(-1, M, -1).gather(2, v.argsort(2))
        Y = (o[:, :, None] == held(("names", self.k), lambda: torch.arange(self.k))[None, None, :, None]).float()      # [B, M, k, n]
        return torch.logsumexp(torch.bmm(Y.flatten(2), self.table), 2) - self.spread


def whole(t, y, k, new=None):
    """The same evidence without shortcuts, for a few programs: scores t [Q, n] by rank among many rows, names y [n]; every order of the names, every set of borders (between any two labelled rows and on a grid; sizes of classes evenly
    spread over what is possible), every noise -> log evidence [Q], and chances [Q, m, k] at new scores [Q, m].  Subsets of names are laid from left to right; the chance of a stretch for a name is the derivative of the evidence"""
    Q, n = t.shape
    S, D = held("noises", lambda: torch.tensor(NOISES)), torch.float64
    o = t.sort(1).values
    u = torch.cat([torch.special.ndtr((o[:, 1:] + o[:, :-1]) / 2), torch.linspace(.02, .98, 33, device="cuda").expand(Q, -1)], 1).sort(1).values      # inner borders as shares
    ends = torch.nn.functional.pad(torch.nn.functional.pad(u, (1, 0)), (0, 1), value=1.)
    width = ((ends[:, 2:] - ends[:, :-2]) / 2).to(D)
    q = torch.special.ndtri(u)
    c = torch.special.ndtr((q[:, None, :, None] * (1 + S ** 2).sqrt() - t[:, :, None, None]) / S)      # [Q, n, G, noises]
    c = torch.nn.functional.pad(torch.nn.functional.pad(c, (0, 0, 1, 0)), (0, 0, 0, 1), value=1.)      # the first border is -inf, the last +inf
    G = c.shape[2]
    F = torch.zeros(Q, k, len(S), G, G, device="cuda")
    for j in range(k):
        for i in (y == j).nonzero()[:, 0].split(16):
            F[:, j] += ((c[:, i, None] - c[:, i, :, None]).clamp(min=0) * .99 + .01 / k).log().sum(1).permute(0, 3, 1, 2)      # [Q, noises, from, to]
    top = F.flatten(3).amax(3)[..., None, None]
    order = torch.ones(G, G, dtype=torch.bool, device="cuda").triu(1)
    with torch.enable_grad():
        F_ = (F - top).to(D).requires_grad_()
        E = F_.exp() * order
        A = {0: torch.nn.functional.one_hot(torch.zeros(1, dtype=torch.long, device="cuda"), G).to(D).expand(Q, len(S), -1)}
        for s_ in sorted(range(1, 2 ** k), key=lambda q: bin(q).count("1")):
            last = s_ == 2 ** k - 1
            a = sum((A[s_ ^ (1 << j)][:, :, None] @ E[:, j])[:, :, 0] for j in range(k) if s_ >> j & 1)
            A[s_] = a[:, :, -1] if last else torch.nn.functional.pad(a[:, :, 1:-1] * width[:, None], (1, 1))      # every inner border has its share of the sizes
        Z = (A[2 ** k - 1].clamp(min=1e-300).log() + top[..., 0, 0].sum(1).to(D))
        L = torch.logsumexp(Z, 1) - math.log(k * len(S))                                     # (k - 1)! / k! = 1 / k
        if new is None:
            return L.detach().float(), None
        W = torch.autograd.grad(L.sum(), F_)[0].float()                                      # [Q, k, noises, from, to]
    ends_, starts = W.sum(3), W.sum(4)                                                       # a stretch ends at / starts from each border
    P = 0
    for i, s_ in enumerate(S.tolist()):
        f = torch.special.ndtr((q[:, None] * math.sqrt(1 + s_ ** 2) - new[:, :, None]) / s_)
        f = torch.nn.functional.pad(torch.nn.functional.pad(f, (1, 0)), (0, 1), value=1.)
        P = P + f @ (ends_[:, :, i] - starts[:, :, i]).transpose(1, 2)
    P = P.clamp(min=0) * .99 + .01 / k
    return L.detach().float(), P / P.sum(2, keepdim=True)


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


def grown(Q, L, columns, table, g):
    """Programs drawn from a habit itself, from the root down: table [PLACES, KINDS] log chances, columns [Q]. An operation is written before its second and its first argument; read backwards that is the postfix order.
    -> programs [Q, L], whole [Q] (false: it did not end within L symbols or nests too deep)"""
    dev = table.device
    r, cum = torch.arange(Q, device=dev), table.exp().cumsum(1)
    st, sp, kinds = torch.zeros(Q, L + 2, dtype=torch.long, device=dev), torch.ones(Q, dtype=torch.long, device=dev), torch.full((Q, L), -1, device=dev)
    for t in range(L):
        on = sp > 0
        seat = st[r, (sp - 1).clamp(min=0)]
        u = torch.rand(Q, device=dev, generator=g) * cum[seat, -1]
        kind = (cum[seat] <= u[:, None]).sum(1).clamp(max=KINDS - 1)
        w = kind + 1                                                                         # the word, for all but columns
        un, bi = on & (w < B0), on & (w >= B0) & (w < C0)
        first = 1 + len(UNARY) + 2 * (w - B0).clamp(min=0)
        second = first + ((w == B0 + 1) | (w == B0 + 3)).long()
        at = (sp - 1).clamp(min=0)
        st[r, at] = torch.where(un, w, torch.where(bi, first, st[r, at]))                    # the seat of a one-place operation has its own number
        nx = sp.clamp(max=L + 1)
        st[r, nx] = torch.where(bi, second, st[r, nx])
        kinds[:, t] = torch.where(on, kind, -1)
        sp = (sp + torch.where(on, torch.where(un, 0, torch.where(bi, 1, -1)), 0)).clamp(max=L + 1)
    size, whole = (kinds >= 0).sum(1), sp == 0
    i = (size[:, None] - 1 - torch.arange(L, device=dev)[None])
    k = torch.where(i >= 0, kinds.gather(1, i.clamp(min=0)), -1)                             # backwards
    p, used, n = torch.zeros_like(k), torch.zeros(Q, MOST, dtype=torch.long, device=dev), torch.zeros(Q, dtype=torch.long, device=dev)
    order = torch.rand(Q, MOST, device=dev, generator=g).masked_fill(torch.arange(MOST, device=dev)[None] >= columns[:, None], 2.).argsort(1)      # columns in the order in which new ones are taken
    for t in range(L):
        c = k[:, t] >= KINDS - 2
        new = ((k[:, t] == KINDS - 2) | (n == 0)) & (n < columns)
        j = torch.where(new, n, (torch.rand(Q, device=dev, generator=g) * n).long()).clamp(0, MOST - 1)
        p[:, t] = torch.where(c, X0 + order[r, j], (k[:, t] + 1).clamp(min=0))
        n = n + (c & new)
    deep = ((1 - arity(p)) * (p > 0)).cumsum(1).amax(1) > DEEP
    return torch.where((whole & ~deep)[:, None], p, 0), whole & ~deep


def locked(P, l):
    """Chances [B, n, m, k] of n programs at rows without labels, log weights [B, n] -> the one program of every problem that loses least if the whole belief is right (the CPU worker's rule, single.py)"""
    return torch.einsum("bmk,bnmk->bn", torch.einsum("bn,bnmk->bmk", l.exp(), P), P.clamp(min=1e-4).log()).argmax(1)


def severed(p):
    """Every program that comes from cutting ONE connection of p (a list of words): a two-place operation loses one argument and passes the other on"""
    p, st, out = [w for w in p if w > 0], [], []
    for i, w in enumerate(p):                                                                # st: where the subtrees now on the stack begin
        if w >= C0:
            st.append(i)
        elif w >= B0:
            b, a = st.pop(), st.pop()
            out += [p[:b] + p[i + 1:], p[:a] + p[b:i] + p[i + 1:]]                           # the first argument alone, the second alone
            st.append(a)
    return out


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
        first = torch.where(a[:, t] == 0, t, st[r, (sp - a[:, t]).clamp(0, DEEP + 1)])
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
    deep = ((1 - arity(out)) * (out > 0)).cumsum(1).amax(1) > DEEP                           # nested deeper than the stack of ``run``: the parent stays
    return torch.where(deep[:, None], p, out)


def text(p):
    st = []
    for w in (int(q) for q in p if q > 0):
        if w >= C0:
            st.append(NAMES[w] if w < WORDS else f"x{w - X0}")
        elif w >= B0:
            b, a = st.pop(), st.pop()
            st.append(f"({a} {dict(add='+', sub='-', mul='*', div='/')[NAMES[w]]} {b})")
        else:
            st.append(f"{NAMES[w]}({st.pop()})")
    return st[-1]


class Search:
    """One problem batch: X [B, n, MOST] scaled to 1..5 as the inputs of the list are, y [B, n], k one number for all. Islands of a population each; children compete with their parents (annealed), islands trade their best now and then.
    ``worked`` counts programs run"""

    def __init__(self, X, y, k, columns, seed, islands=16, wide=512, L=23, per=1., start=None, prior=None, equal=False, probe=None):
        """prior: programs [Q, L], columns [Q], problem of each [Q] -> log prior; none: the plain price"""
        self.X, self.y, self.k, self.columns, self.per, self.L = X, y, k, columns, per, L
        self.probe = 1 + 4 * torch.rand(1, 64, MOST, device="cuda", generator=torch.Generator("cuda").manual_seed(77)).expand(len(X), -1, -1) if probe is None else probe[:, :64]      # rows without labels: programs are the same only if they put these alike
        self.prior, self.equal = prior or (lambda p, columns, which: price(p, columns, per)), equal
        self.read = None if equal else Reading(y, k)
        self.B, self.I, self.K, self.g = len(X), islands, wide, torch.Generator("cuda").manual_seed(seed)
        Q = self.B * islands * wide
        self.which, self.worked = torch.arange(self.B, device="cuda").repeat_interleave(islands * wide), 0
        self.p = drawn(Q, L, columns[self.which], self.g, longest=9)
        if start is not None:                                                                # [B, m, L] programs somebody proposes take the first places of every island in turn
            m = min(start.shape[1], islands * wide)
            self.p.view(self.B, islands * wide, L)[:, torch.arange(m, device="cuda") * wide % (islands * wide) + torch.arange(m, device="cuda") // islands] = start[:, :m]
        self.s = self.score(self.p)
        self.keep = [self.best(self.p, self.s, 64)]

    def fork(self):
        """A copy that goes its own way: population, memory, bill and random stream"""
        S = copy.copy(self)
        S.g = torch.Generator("cuda")
        S.g.set_state(self.g.get_state())
        S.p, S.s, S.keep = self.p.clone(), self.s.clone(), [(p.clone(), s.clone()) for p, s in self.keep]
        return S

    def score(self, p, chunk=65536, which=None):
        """Programs of all problems, equally many of each, problem after problem"""
        size, which = (p > 0).sum(1).view(self.B, -1), self.which if which is None else which
        M = size.shape[1]
        order, out = size.argsort(1) + torch.arange(self.B, device="cuda")[:, None] * M, torch.full((len(p),), -1e9, device="cuda")      # short programs together: no steps past their end
        lots = order.split(max(1, chunk * 64 // max(64, self.X.shape[1]) // self.B), 1)
        for i, long in zip(lots, torch.stack([size.view(-1)[i[:, -1]].max() for i in lots]).tolist()):
            i, m = i.flatten(), i.shape[1]
            q, w = p[i, :long], which[i]
            v, fine = run(q, self.X, w, *([fused()] if len(i) >= 4096 else []))
            e = ranked(v, self.y[w], self.k)[0] if self.equal else self.read(v.view(self.B, m, -1)).flatten()
            out[i] = torch.where(fine, e + self.prior(q, self.columns[w], w), -1e9)
        self.worked += M
        return out

    def more(self, X, y):
        """The same search goes on with more labels: what it holds is judged again (and paid again), the best of before stay among the candidates"""
        self.X, self.y = X, y
        self.read = None if self.equal else Reading(y, self.k)
        old = self.found(64)[0]                                                              # [B, 64, L] take the places of the worst
        p, s = self.p.view(self.B, -1, self.L), self.s.view(self.B, -1)
        b, low = torch.arange(self.B, device="cuda")[:, None], s.topk(64, 1, largest=False).indices
        p[b, low] = old
        self.s, self.keep = self.score(self.p), []
        return self

    def once(self, p, s, n):
        """The n best of [B, M] programs, every function once, in its best writing. Equal SCORES alone do not make two programs one (F149): what tells them apart is how they order bought rows and rows nobody has labelled yet, TOGETHER (one may be the other turned round on the new rows only)"""
        o = s.argsort(1, descending=True)[:, :max(8 * n, 1024)]
        p, s = p.gather(1, o[..., None].expand(-1, -1, self.L)), s.gather(1, o)
        B, M = s.shape
        v, _ = run(p.flatten(0, 1), torch.cat([self.X[:, :64], self.probe], 1), torch.arange(B, device="cuda").repeat_interleave(M))
        r = v.argsort(1).argsort(1)
        mult = held("mult", lambda: torch.randint(-2 ** 62, 2 ** 62, (128,), generator=torch.Generator().manual_seed(78)))[:r.shape[1]]
        key = torch.minimum((r * mult).sum(1), ((r.shape[1] - 1 - r) * mult).sum(1)).view(B, M)
        again = (key[:, :, None] == key[:, None]).tril(-1).any(2)
        t = torch.where(again, -1e9, s).topk(n, 1)
        return p.gather(1, t.indices[..., None].expand(-1, -1, self.L)), t.values

    def best(self, p, s, n):
        """The n best of every problem, every function once"""
        return self.once(p.view(self.B, -1, self.L), s.view(self.B, -1), n)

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
        last = self.best(self.p, self.s, 64)
        return self.once(torch.cat([q for q, _ in self.keep] + [last[0]], 1), torch.cat([v for _, v in self.keep] + [last[1]], 1), n)

    def answer(self, Z, n=64, others=None, apart=False):
        """Z [B, m, MOST] new rows (their inputs, no labels) -> chances [B, m, k] averaged over the programs found, their values, programs, log weights. others [B, r, MOST]: rows known by their inputs, for the rank of a value"""
        p, s = self.found(n)
        q, which = p.flatten(0, 1), torch.arange(self.B, device="cuda").repeat_interleave(n)
        a, m = self.X.shape[1], Z.shape[1]
        rows = [self.X, Z] + ([others] if others is not None else [])
        both, fine = run(q, torch.cat(rows, 1), which)
        ref = both[:, a:a + m] if others is None else torch.cat([both[:, :a], both[:, a + m:]], 1)
        if self.equal:
            e, w = heard(scores(both[:, :a], ref), self.y[which], self.k)                    # by rank among many rows now, not among the few labelled
            P = foretold(scores(both[:, a:a + m], ref), w, self.k)
        else:
            t, new, e, P = scores(both[:, :a], ref), scores(both[:, a:a + m], ref), [], []
            for b in range(self.B):
                for i in torch.arange(b * n, (b + 1) * n, device="cuda").split(8 if a > 128 else 32):
                    e_, P_ = whole(t[i], self.y[b], self.k, new[i])
                    e.append(e_), P.append(P_)
            e, P = torch.cat(e), torch.cat(P)
        e = torch.where(fine, e + self.prior(q, self.columns[which], which), -1e9).view(self.B, n)
        l, self.values, self.programs = torch.log_softmax(e, 1), both[:, a:a + m].view(self.B, n, m), p
        self.single = P.view(self.B, n, m, self.k)[torch.arange(self.B, device="cuda"), l.argmax(1)]      # the forecast of the one best program: what is deployed as a single artifact
        if apart:                                                                            # what every program foretells, [B, n, m, k], and its log weight
            return P.view(self.B, n, m, self.k), l
        return torch.einsum("bn,bnmk->bmk", l.exp(), P.view(self.B, n, m, self.k)), both[:, a:a + m].view(self.B, n, m), p, l
