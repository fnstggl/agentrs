"""Sums inside sums (DESIGN_SCALES.md, second part): the number a class is read from may itself be put on a bent scale and go into a further sum, or stand beside the same pattern on other columns. An expression is a level: (inner, leaves);
leaves ((column, scale, weight), ..), inner ((bend, level, weight), ..). ``Grammar`` holds scales of columns, bends of inner sums and how usual every choice is; ``Chains`` searches expressions for a problem by the exact chance of its labels.
The form (sums, bends, repetition of a pattern) is built in; scales, bends and all frequencies come from the learner's own computations or from a control"""
import itertools
import math

import numpy as np
import torch

from . import readers as RE, sums as SU

FAR = torch.linspace(-3, 3, 25)                                                              # a bend is a line of 25 points over an inner sum in units
WEIGHTS = SU.WEIGHTS


def bent(points, u):
    x = ((u.clamp(-3, 3) + 3) / 6 * 24)
    i = x.floor().long().clamp(0, 23)
    p = points.expand(*u.shape[:-1], 25)
    lo, hi = torch.gather(p, -1, i), torch.gather(p, -1, i + 1)
    return lo + (hi - lo) * (x - i)


class Grammar:
    """columns: scales [K, 17]; bends [B, 25]. Counts -> log chances: ``use`` of scales, ``weight``, ``more``: a further leaf comes at this level, ``wrap``: the sum goes on inside another, ``bend``, ``again``: the pattern is repeated"""

    whole, fresh = {}, 4.

    def __init__(self, scales, bends, use=None, bend=None, weight=None, more=(1, 1), wrap=(1, 1), again=(1, 1), whole=None, fresh=4.):
        n = lambda c, m: torch.log(torch.as_tensor(np.ones(m) if c is None else np.asarray(c, float) + 1.).float() / (m if c is None else float(np.sum(c)) + m))
        two = lambda c: (math.log(c[0] / sum(c)), math.log(c[1] / sum(c)))
        self.scales, self.bends, self.use, self.bend, self.weight = scales, bends, n(use, len(scales)), n(bend, max(len(bends), 1)), n(weight, len(WEIGHTS))
        self.more, self.wrap, self.again = two(more), two(wrap), two(again)                  # (yes, no)
        self.whole, self.fresh = dict(whole or {}), fresh                                    # whole expressions met before, columns taken out -> how often; ``fresh``: weight of saying something new

    def heavy(self, w):
        j, v = cell(w)
        return float(self.weight[j]) + v

    def price(self, e, d):
        """log chance of an expression: said anew, or one met before on some columns (what is met often becomes a word)"""
        v = self.level(e, d)
        if not self.whole:
            return v
        q, c = pattern(e)
        n = sum(self.whole.values()) + self.fresh
        v += math.log(self.fresh / n)
        if q in self.whole:
            v = float(np.logaddexp(v, math.log(self.whole[q] / n) - sum(math.log(max(d - i, 1)) for i in range(len(c)))))
        return v

    def level(self, e, d, first=True):
        """log chance of a level by the way it was written down"""
        inner, leaves = e
        v, n = 0., len(leaves)
        for j, (b, q, w) in enumerate(inner):
            new = float(self.bend[b]) + self.level(q, d)
            if j == 0:
                v += self.wrap[0] + new
                continue
            v += self.wrap[0] + self.heavy(w)
            if b == inner[0][0] and not q[0] and shape(q) == shape(inner[0][1]):             # the same pattern on other columns: only those are new
                new = np.logaddexp(self.again[1] + new, self.again[0] - sum(math.log(max(d - i, 1)) for i in range(len(q[1]))))
            v += new
        v += self.wrap[1]
        for j, (c, a, w) in enumerate(leaves):
            v += float(self.use[a]) - math.log(d) + (self.heavy(w) if j or inner else 0.)
        n += bool(inner)
        v += (n - 1) * self.more[0] + self.more[1] + math.lgamma(len(leaves) + 1)            # the order of the leaves says nothing
        return v


def cell(w):
    """The usual weight next to w, and the price of standing on it or a quarter, half or three quarters of a doubling away"""
    j = min(range(len(WEIGHTS)), key=lambda i: abs(math.log2(abs(w) / abs(WEIGHTS[i]))) + 9 * (w * WEIGHTS[i] < 0))
    return j, math.log(.8) if abs(w - WEIGHTS[j]) < 1e-9 else math.log(.2 / 6)


def person():
    u = FAR
    return Grammar(SU.person().scales, torch.stack([torch.exp(.8 * u), -torch.exp(-.8 * u), u ** 2, torch.sin(1.5 * u)]))


def line():
    """The columns as they are, no bend: weighted sums only. The control random curves are not: those do harm (VERIFY_book1.md)"""
    return Grammar(SU.unit(SU.KNOTS[None] * 1.)[0], torch.zeros(0, 25))


def pattern(e):
    """-> the expression with its columns numbered as they come, the columns"""
    seen = {}

    def walk(e):
        inner = tuple((b, walk(q), w) for b, q, w in e[0])
        return inner, tuple((seen.setdefault(c, len(seen)), a, w) for c, a, w in e[1])
    q = walk(e)
    return q, tuple(seen)


def placed(q, c):
    """A pattern on columns c"""
    return tuple((b, placed(p, c), w) for b, p, w in q[0]), tuple((int(c[i]), a, w) for i, a, w in q[1])


def shape(e):
    """The pattern of a level that is a sum of leaves only"""
    return tuple((a, w) for _, a, w in e[1])


def size(e):
    return len(e[1]) + sum(size(q) for _, q, _ in e[0])


def depth(e):
    return 1 + max((depth(q) for _, q, _ in e[0]), default=0)


class Chains:
    def __init__(self, lang, X, y, k, blur=None, keep=12, most=8, deep=3, close=400, seed=0, fine=False):
        self.lang, self.X, self.k, self.keep, self.most, self.deep, self.close, self.d = lang, torch.as_tensor(X, dtype=torch.float32), k, keep, most, deep, close, X.shape[1]
        self.heard, self.n, self.fine = RE.Heard(y, k, blur), len(X), fine
        self.known = (torch.rand(512, self.d, generator=torch.Generator().manual_seed(11)) * 2 - 1) * 1.732       # imagined rows: units of inner sums do not hang on the rows seen
        self.T, self.g, self.tried = self.terms(torch.cat([self.X, self.known])), np.random.default_rng(seed), 0
        D = self.lang.bends[:, 4:-4].diff(dim=1) if len(self.lang.bends) else torch.zeros(0, 1)
        self.turns = [bool((d > .02).any() and (d < -.02).any()) for d in D]
        self.pairs()

    def pairs(self):
        """Every bent sum of two columns: such a pair may matter although neither column does alone"""
        K, W = len(self.lang.scales), torch.tensor(WEIGHTS)
        self.P, self.PV = [], torch.zeros(0, self.T.shape[-1])
        if not len(self.lang.bends) or self.d < 2:
            return
        c, e = torch.triu_indices(self.d, self.d, 1)
        S = self.unit(self.T[c][:, :, None, None] + W[None, None, None, :, None] * self.T[e][:, None, :, None])                # [pairs, K, K, weights, rows]
        B = len(self.lang.bends)
        self.PV = self.unit(torch.cat([bent(self.lang.bends[b], S.reshape(-1, S.shape[-1])) for b in range(B)]))
        self.P = [(b, ((), ((int(i), a, 1.), (int(j), h, w))), 1.) for b in range(B) for i, j in zip(c, e) for a in range(K) for h in range(K) for w in WEIGHTS]

    def terms(self, X):
        return SU.curve(self.lang.scales[None], torch.as_tensor(X, dtype=torch.float32).T[:, None].expand(-1, len(self.lang.scales), -1))

    def unit(self, s, back=-512):
        """[.., rows + imagined] in units of the imagined ones"""
        r = s[..., back:]
        return (s - r.mean(-1, keepdim=True)) / r.std(-1, keepdim=True).clamp(min=1e-6)

    def value(self, e, T):
        inner, leaves = e
        s = sum(w * self.unit(bent(self.lang.bends[b], self.unit(self.value(q, T)))) for b, q, w in inner)
        return s + sum(w * T[c, a] for c, a, w in leaves)

    def values(self, q, C):
        """A pattern on many choices of columns [choices, inputs] -> [choices, rows]"""
        s = sum(w * self.unit(bent(self.lang.bends[b], self.unit(self.values(p, C)))) for b, p, w in q[0])
        return s + sum(w * self.T[C[:, i], a] for i, a, w in q[1])

    def remembered(self, most=500):
        """Every expression met before on the columns of this problem: all choices, or as many random ones"""
        E, V = [], []
        for q in self.lang.whole:
            m = len(pattern(q)[1])
            if m > self.d:
                continue
            if math.perm(self.d, m) <= most:
                C = np.array(list(itertools.permutations(range(self.d), m)))
            else:
                C = np.unique(self.g.random((most, self.d)).argsort(1)[:, :m], axis=0)
            V.append(self.values(q, torch.as_tensor(C)))
            E += [placed(q, c) for c in C]
        return E, torch.cat(V) if V else None

    def exchanged(self, e):
        """One column for another, or two exchanged, all through the expression"""
        q, c = pattern(e)
        C = []
        for i in range(len(c)):
            for j in range(self.d):
                if j != c[i]:
                    n = list(c)
                    if j in n:
                        n[n.index(j)] = c[i]
                    n[i] = j
                    C.append(n)
        C = np.unique(np.array(C), axis=0)
        return [placed(q, n) for n in C], self.values(q, torch.as_tensor(C))

    def finer(self, got, val, top=6, rounds=2):
        """The weights of the best expressions moved off the usual ones, one at a time, where the labels pay for it"""
        def moved(e, f):
            """All copies of e with one weight (not a leading one) times f"""
            inner, leaves = e
            for j, (b, q, w) in enumerate(inner):
                if j:
                    yield inner[:j] + ((b, q, w * f),) + inner[j + 1:], leaves
                for p in moved(q, f):
                    yield inner[:j] + ((b, p, w),) + inner[j + 1:], leaves
            for j, (c, a, w) in enumerate(leaves):
                if j or inner:
                    yield inner, leaves[:j] + ((c, a, w * f),) + leaves[j + 1:]
        for _ in range(rounds):
            E = [q for e in sorted(got, key=got.get, reverse=True)[:top] for s in (-.75, -.5, -.25, .25, .5, .75) for q in moved(e, 2. ** s)]
            E = [e for e in dict.fromkeys(E) if e not in got]
            if not E:
                return
            V = torch.stack([self.value(e, self.T) for e in E])
            v = self.heard.evidence(self.unit(V)[:, :self.n]) + torch.tensor([self.lang.price(e, self.d) for e in E])
            self.tried += len(E)
            got.update(zip(E, v.tolist()))
            val.update(zip(E, V))

    def number(self, e, X):
        """At any rows -> [rows], in units of the imagined ones"""
        X = torch.as_tensor(X, dtype=torch.float32)
        return self.unit(self.value(e, self.terms(torch.cat([X, self.known]))))[:len(X)]

    def further(self, e, s):
        """All levels one step from e, whose sum is s -> [(level)], sums [moves, rows]"""
        E, V, (inner, leaves), T, K = [], [], e, self.T, len(self.lang.scales)
        W, small = torch.tensor(WEIGHTS), size(e)
        used = {c for c, *_ in leaves}
        if small < self.most:
            free = [c for c in range(self.d) if c not in used]
            if free:
                V.append((s + W[:, None, None, None] * T[free]).reshape(-1, s.shape[-1]))
                E += [(inner, leaves + ((c, a, w),)) for w in WEIGHTS for c in free for a in range(K)]
        if depth(e) < self.deep and len(self.lang.bends):
            B = self.unit(bent(self.lang.bends, self.unit(s).expand(len(self.lang.bends), -1)))
            for b in range(len(B)):
                q = ((b, e, 1.),)
                if self.turns[b]:                                                            # a bend that only rises or falls changes no order: alone it says nothing new
                    V.append(B[b][None])
                    E.append((q, ()))
                if small < self.most:
                    V.append((B[b] + W[:, None, None, None] * T).reshape(-1, s.shape[-1]))
                    E += [(q, ((c, a, w),)) for w in WEIGHTS for c in range(self.d) for a in range(K)]
            m = len(leaves)
            if not inner and 1 <= m <= 3 and 2 * m <= self.most:
                C = list(itertools.permutations(range(self.d), m))
                if len(C) > 180:
                    C = [C[i] for i in self.g.choice(len(C), 180, replace=False)]
                Q = [tuple((c, a, w) for c, (a, w) in zip(p, shape(e))) for p in C if set(p) != used]
                if Q:
                    N = self.unit(torch.stack([sum(w * T[c, a] for c, a, w in q) for q in Q]))
                    for b in range(len(B)):
                        N_ = self.unit(bent(self.lang.bends[b], N))
                        for w in (1., -1.):
                            V.append(B[b] + w * N_)
                            E += [(((b, e, 1.), (b, ((), q), w)), ()) for q in Q]
        elif depth(e) >= 2 and len(inner) >= 2 and not leaves and size(e) + len(inner[0][1][1]) <= self.most and not inner[0][1][0]:   # a third time
            b, q0, _ = inner[0]
            taken = {tuple(c for c, *_ in q[1]) for _, q, _ in inner}
            C = [p for p in itertools.permutations(range(self.d), len(q0[1])) if p not in taken]
            if len(C) > 180:
                C = [C[i] for i in self.g.choice(len(C), 180, replace=False)]
            Q = [tuple((c, a, w) for c, (a, w) in zip(p, shape(q0))) for p in C]
            N_ = self.unit(bent(self.lang.bends[b], self.unit(torch.stack([sum(w * T[c, a] for c, a, w in q) for q in Q]))))
            for w in (1., -1.):
                V.append(s + w * N_)
                E += [(inner + ((b, ((), q), w),), ()) for q in Q]
        return E, torch.cat(V) if V else None

    def runs(self, V):
        """How often the class changes along the number: a quick mark for a hypothesis"""
        y = self.heard.y[V.argsort(1)]
        return (y[:, 1:] != y[:, :-1]).sum(1).float()

    def search(self, start=(), rounds=None, anew=True, swaps=None, work=None):
        """-> [(log chance with prior, expression)], best first. ``start``: expressions held before, weighed by the labels there are now. ``anew``: single columns, bent pairs and words are put forward too. ``swaps``: columns, scales and weights are exchanged as well as added
        (default: only where the language has words). ``work``: exactly so many expressions are looked at, rejected ones included; the search then goes on down its list instead of ending"""
        got, val, n, swaps = {}, {}, self.n, bool(self.lang.whole) if swaps is None else swaps
        left = lambda: None if work is None else max(work - self.tried, 0)

        def look(E, V):
            E, V = E[:left()], V[:left()]
            if not E:
                return
            i = torch.arange(len(E))
            if len(E) > self.close:                                                          # a quick look first, prices for the likely ones only
                i = (-1.3 * self.runs(V[:, :n]) - 2 * torch.tensor([size(e) for e in E])).topk(min(4 * self.close, len(E))).indices
                p = torch.tensor([self.lang.price(E[j], self.d) for j in i.tolist()])
                i = i[(p - 1.3 * self.runs(V[i][:, :n])).topk(min(self.close, len(i))).indices]
            p = torch.tensor([self.lang.price(E[j], self.d) for j in i.tolist()])
            v = self.heard.evidence(self.unit(V[i])[:, :n]) + p
            self.tried += len(E)
            for h, (j, x) in enumerate(zip(i.tolist(), v.tolist())):
                if E[j] not in got:
                    got[E[j]], val[E[j]] = x, V[j].clone()
        E = [((), ((c, a, 1.),)) for c in range(self.d) for a in range(len(self.lang.scales))]
        if start:
            look(list(start), torch.stack([self.value(e, self.T) for e in start]))
        if anew:
            look(E, torch.stack([self.T[e[1][0][0], e[1][0][1]] for e in E]))
            if self.P:
                look([((q,), ()) for q in self.P], self.PV)
            if self.lang.whole:
                look(*self.remembered())
        done = set()
        for _ in range(rounds or (self.most if work is None else 10 ** 6)):
            top = sorted(got, key=got.get, reverse=True)
            top = [e for e in top[:self.keep] if e not in done] or ([e for e in top if e not in done][:self.keep] if work else [])
            if not top or left() == 0:
                break
            E, V, new = [], [], set()
            for i, e in enumerate(top):
                done.add(e)
                a, v = self.further(e, val[e])
                if swaps and size(e) > 1:
                    b, u = self.exchanged(e)
                    a, v = a + b, u if v is None else torch.cat([v, u])
                if v is None:
                    continue
                if i < 3 and self.P and size(e) + 2 <= self.most:                            # the best also with every bent pair beside them
                    a = a + [(e[0] + ((b, q, w),), e[1]) for w in (1., -1.) for b, q, _ in self.P]
                    v = torch.cat([v, val[e] + self.PV, val[e] - self.PV])
                keep = [i for i, q in enumerate(a) if q not in got and q not in new]
                new |= set(a[i] for i in keep)
                E += [a[i] for i in keep]
                V.append(v[keep])
            if E:
                look(E, torch.cat(V))
        if self.fine:
            self.finer(got, val)
        return sorted(((v, e) for e, v in got.items()), key=lambda h: -h[0])



# ---- learning a grammar from a memory of computations (nothing below sees a label of any problem) ----

def imagined(f, m, rows, seed):
    X = (torch.rand(rows, m, generator=torch.Generator().manual_seed(seed)) * 2 - 1) * 1.732
    with torch.no_grad():
        return X, torch.nan_to_num(f(X))


def likeness(a, b):
    r = lambda v: (lambda q: (q - q.mean()) / q.std())(torch.as_tensor(v).argsort().argsort().double())
    return abs(float((r(a) * r(b)).mean()))


def describe(f, m, lang, rows=128, k=4, seed=5, **kw):
    """The learner puts a problem to itself: rows it imagines, named by where the computation's own number falls; which expressions of the language say it? -> [(share, expression)], likeness of the best on other rows"""
    X, v = imagined(f, m, rows, seed)
    M = Chains(lang, X.numpy(), (v.argsort().argsort() * k // rows).numpy(), k, seed=seed, **kw)
    H = M.search()[:12]
    w = np.exp([h[0] - H[0][0] for h in H])
    A, a = imagined(f, m, 1024, seed + 1)
    return list(zip((w / w.sum()).tolist(), (h[1] for h in H))), likeness(M.number(H[0][1], A), a)


def tidy(scales, bends):
    """Curves in units: scales over an even column, rising; bends over a normal sum"""
    w = torch.exp(-FAR ** 2 / 2)
    w = w / w.sum()
    mean = (bends * w).sum(1, keepdim=True)
    return SU.unit(scales)[0], (bends - mean) / ((bends - mean) ** 2 * w).sum(1, keepdim=True).sqrt()


def polish(items, said, scales, bends, steps=250, rows=384, seed=0):
    """The shared curves are moved so that the best expression of every computation says it better, read in any way (one small net each) -> scales, bends"""
    g, L = torch.Generator().manual_seed(seed), Grammar(scales, bends)
    data = []
    for i, (n, (f, m)) in enumerate(items.items()):
        X, v = imagined(f, m, rows, 100 + i)
        C = Chains.__new__(Chains)
        C.lang, C.known = L, (torch.rand(512, m, generator=torch.Generator().manual_seed(11)) * 2 - 1) * 1.732
        z = torch.special.ndtri((v.argsort().argsort() + .5) / rows).float()
        data.append((C, torch.cat([X, C.known]), z, said[n][0][0][1], [(torch.randn(a, b, generator=g) * s).requires_grad_(True) for a, b, s in ((1, 16, 1.), (1, 16, 1.), (16, 1, .2))], torch.tensor([1., 0.], requires_grad=True)))
    with torch.no_grad():                                                                    # the line of every small net starts with the right sign
        for C, X, z, e, G, line in data:
            v = C.unit(C.value(e, C.terms(X)))[:rows]
            line[0] = torch.sign((v * z).mean())
    L.scales, L.bends = scales.clone().requires_grad_(True), bends.clone().requires_grad_(True)
    opt = torch.optim.Adam([{"params": [L.scales, L.bends], "lr": .02}, {"params": [q for d in data for q in (*d[4], d[5])], "lr": .02}])
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [.03, .03], total_steps=steps)
    for _ in range(steps):
        opt.zero_grad()
        cost = 0.
        for i in torch.randperm(len(data), generator=g)[:12].tolist():
            C, X, z, e, G, line = data[i]
            v = C.unit(C.value(e, C.terms(X)))[:rows, None]
            o = (torch.tanh(v @ G[0] + G[1]) @ G[2])[:, 0] + line[0] * v[:, 0] + line[1]
            cost = cost + ((o - z) ** 2).mean()
        bow = lambda c: ((c[:, 2:] - 2 * c[:, 1:-1] + c[:, :-2]) ** 2).sum()
        (cost + 1e-2 * bow(L.scales) + 1e-2 * bow(L.bends)).backward()
        opt.step()
        plan.step()
    return tidy(L.scales.detach(), L.bends.detach())


def counted(said, scales, bends, prior=1.):
    """How usual every choice was in the descriptions, by share"""
    use, bend, weight, more, wrap, again = np.zeros(len(scales)), np.zeros(max(len(bends), 1)), np.zeros(len(WEIGHTS)), [prior, prior], [prior, prior], [prior, prior]

    def level(e, s):
        inner, leaves = e
        for j, (b, q, w) in enumerate(inner):
            wrap[0] += s
            if j:
                weight[cell(w)[0]] += s
                same = b == inner[0][0] and not q[0] and shape(q) == shape(inner[0][1])
                again[0 if same else 1] += s
                if same:
                    continue
            bend[b] += s
            level(q, s)
        wrap[1] += s
        for j, (c, a, w) in enumerate(leaves):
            use[a] += s
            if j or inner:
                weight[cell(w)[0]] += s
        n = len(leaves) + bool(inner)
        more[0] += s * (n - 1)
        more[1] += s
    for H, _ in said.values():
        for s, e in H:
            level(e, s)
    return Grammar(scales, bends, use, bend, weight, more, wrap, again)


def words(said, least=.9, few=.1):
    """Whole expressions as words -> {pattern: how often}, the weight of saying something new. How often an old expression comes back is itself counted, by leaving each computation out: with four in one hand the memory drowned new formulas (practice)"""
    out, by = {}, []
    for H, like in said.values():
        q = {}
        for s, e in H if like >= least else ():
            if s >= few:
                q[pattern(e)[0]] = q.get(pattern(e)[0], 0.) + s
        by.append(q)
        for a, s in q.items():
            out[a] = out.get(a, 0.) + s
    back = sum(any(a in r for j, r in enumerate(by) if j != i for a in q) for i, q in enumerate(by) if q)
    share = (back + .5) / (sum(map(bool, by)) + 1)
    return out, sum(out.values()) * (1 - share) / share


def start(kinds=3, bends=6, seed=0):
    """Curves nobody has learned: three slow waves with random sizes, so that about half of the bends turn round somewhere"""
    g = torch.Generator().manual_seed(500 + seed)
    wave = lambda n, p: torch.randn(n, 3, generator=g) @ torch.stack([torch.cos(math.pi * j * torch.linspace(0, 1, p)) for j in (1, 2, 3)])
    return tidy(torch.linspace(-1.5, 1.5, 17) + .5 * wave(kinds, 17), wave(bends, 25))


def learned(items, rounds=3, seed=0, begin=None, note=None):
    """Describe, polish, describe .. and count. ``begin``: curves to start from (default: random ones)"""
    scales, bends = begin or start(seed=seed)
    L = Grammar(scales, bends)
    for r in range(rounds + 1):
        said = {n: describe(f, m, L, seed=5 + r) for n, (f, m) in items.items()}
        if note:
            note(r, L, said)
        if r == rounds:
            break
        scales, bends = polish(items, said, L.scales, L.bends, seed=r)
        L = counted(said, scales, bends)
    return counted(said, L.scales, L.bends), said


class Speaker:
    """One belief over what several languages say about a problem. A hypothesis: (language, expression)"""

    def __init__(self, langs, U, y, k, seed=0):
        self.by, self.k, self.y = [Chains(L, U, y, k, seed=seed + 7 * i) for i, L in enumerate(langs)], k, np.asarray(y)

    def search(self, start=()):
        H = [(v, (i, e)) for i, M in enumerate(self.by) for v, e in M.search([e for j, e in start if j == i])[:24]]
        return sorted(H, key=lambda h: -h[0])[:24]

    def number(self, h, X):
        return self.by[h[0]].number(h[1], X)

    def forecasts(self, H, A):
        w = np.exp([v - H[0][0] for v, _ in H])
        T = self.by[0]
        return w / w.sum(), np.stack([T.heard.tell(self.number(h, T.X), self.number(h, A))[0].numpy() for _, h in H])

    def lock(self, H, pool):
        """The hypothesis that loses least on unlabelled rows if the whole belief is right"""
        w, P = self.forecasts(H, pool)
        return H[int(np.einsum("rk,hrk->h", np.einsum("h,hrk->rk", w, P), np.log(np.maximum(P, 1e-4))).argmax())][1]

    def reading(self, h, U, y, A, at):
        """One expression, its borders, names and blur from the first n labels -> [labels, rows, k]"""
        v, a = self.number(h, U), self.number(h, A)
        return np.stack([RE.Heard(y[:n], self.k).tell(v[:n], a)[0].numpy() for n in at])


def straight(L):
    """The learned curves taken out, a line in place of each; places, weights and pattern stay"""
    return Grammar(SU.unit(SU.KNOTS.expand(len(L.scales), -1) * 1.)[0], FAR.expand(len(L.bends), -1) * 1.)


def listed(e):
    """For JSON and back"""
    return [[[b, listed(q), w] for b, q, w in e[0]], [list(t) for t in e[1]]]


def unlisted(e):
    return tuple((int(b), unlisted(q), float(w)) for b, q, w in e[0]), tuple((int(c), int(a), float(w)) for c, a, w in e[1])
