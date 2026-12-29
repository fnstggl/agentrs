"""Known words as material for new ones (results/swm3/v3cpu/DESIGN_DEEP.md)"""
import copy
import itertools
import math

import numpy as np
import torch

from ..investigation import episodes as E
from ..investigation import sources as S
from . import fast as FA
from . import recognise as RC
from . import ripen as RI

REF = 4096


def problem(key, f, g, fams, n=1024, q=512, depth=2):
    """Two quantities g(f(a, b), c), or f(a, b) at depth one, every step in units of its own -> inputs [n + q, d] (standard normal), labels, classes, places ((a, b, c), (a, b, c)), the quantities, the inner ones"""
    for t in range(200):
        r = S.rng("v3 deep", key, t)
        d, k = int(r.integers(7, 13)), int(r.integers(2, 5))
        X = r.normal(size=(n + q + REF, d))
        P = [tuple(int(v) for v in p) for p in r.permutation(d)[:6].reshape(2, 3)]
        unit = lambda v: np.clip((v - v[-REF:].mean(0)) / (v[-REF:].std(0) + 1e-9), -6, 6)
        inner = unit(np.stack([np.asarray(f(X[:, a], X[:, b]), float) for a, b, _ in P], 1))
        Z = inner if depth == 1 else unit(np.stack([np.asarray(g(inner[:, i], X[:, P[i][2]]), float) for i in (0, 1)], 1))
        s = E._score(str(r.choice(list(fams))), r, Z)
        y = np.searchsorted(np.quantile(s[-REF:], np.arange(1, k) / k), s)
        if np.bincount(y[:n], minlength=k).min() >= n / k / 3:
            y = r.permutation(k)[y]
            return X[:n + q].astype(np.float32), y[:n + q], k, P, Z[:n + q].astype(np.float32), inner[:n + q].astype(np.float32)
    raise RuntimeError("no problem found")


def material(words, X, y, k, rows=512, keep=6, units=None):
    """The outputs of known words that alone say most about the labels -> names [(word, pair)], columns [rows of X, keep]. At most one order of a pair and word"""
    pairs = list(itertools.permutations(range(X.shape[1]), 2))
    names = [(w, p) for w in words for p in pairs]
    V = torch.cat([RC.columns(words[w], X, pairs, units and units[w]) for w in words])
    l, t, got = FA.single(V[:, :rows], torch.as_tensor(np.asarray(y[:rows])).long(), k), None, []
    for i in l.argsort().tolist():
        if not any(names[i][0] == names[j][0] and set(names[i][1]) == set(names[j][1]) for j in got):
            got.append(i)
        if len(got) == keep:
            break
    return [names[i] for i in got], V[got].T.numpy()


def places(X, y, k, rows=512, single=30, best=20, knots=5, bars=()):
    """``fast.free`` for wide tables: the ``single`` best surfaces first, then all pairs of them, then the kernel in which both may act together. ``bars``: pairs of columns that are no place -> [(pair, pair)], losses"""
    t = torch.as_tensor(np.asarray(y[:rows])).long()
    n, x = len(t), torch.as_tensor(np.asarray(X[:rows]), dtype=torch.float32)
    x = ((x - x.mean(0)) / (x.std(0) + 1e-6)).clamp(-3, 3)
    pairs = [p for p in itertools.combinations(range(x.shape[1]), 2) if frozenset(p) not in {frozenset(b) for b in bars}]
    b, one = FA.bumps(x, torch.linspace(-1.8, 1.8, knots), .75), torch.ones(1, n, 1)
    F = torch.stack([(b[:, i, :, None] * b[:, j, None, :]).flatten(1) for i, j in pairs])
    l = torch.cat([FA.ridge(torch.cat([f, one.expand(len(f), -1, -1)], -1), t, k) for f in F.split(128)])
    top = l.argsort()[:single].tolist()
    two = list(itertools.combinations(top, 2))
    l = torch.cat([FA.ridge(torch.cat([F[[i for i, _ in q]], F[[j for _, j in q]], one.expand(len(q), -1, -1)], -1), t, k) for q in (two[a:a + 128] for a in range(0, len(two), 128))])
    top, out, Y = [two[i] for i in l.argsort()[:best].tolist()], [], torch.nn.functional.one_hot(t, k).float() - 1 / k
    for i, j in top:
        d = [((x[:, None, list(pairs[m])] - x[None, :, list(pairs[m])]) ** 2).sum(-1) for m in (i, j)]
        L = []
        for w in (.35, .7):
            a, c = (torch.exp(-v / (2 * w * w)) for v in d)
            A = torch.linalg.inv((a + c + a * c) / 3 + .1 * torch.eye(n))
            f = Y - (A @ Y) / torch.diagonal(A)[:, None]
            L += [torch.log_softmax(f * s, -1)[torch.arange(n), t].sum() for s in FA.SHARP]
        out.append(float(math.log(len(L)) - torch.logsumexp(torch.stack(L), 0)) / n)
    o = np.argsort(out)
    return [(pairs[top[i][0]], pairs[top[i][1]]) for i in o], np.array(out)[o]


def read(words, known, X, y, k, rows, units=None, keep=8):
    """A fresh problem read with words of both levels: the best material of the ``known`` words joins the inputs, then ``words`` (new ones) are looked for on all pairs of the wider table; the best two quantities, or two of the known ones alone
    -> their columns, what they are"""
    names, M = material(known, X, y, k, min(rows, 512), keep, units) if known else ([], np.zeros((len(X), 0), np.float32))
    W = np.c_[X, M].astype(np.float32)
    d = X.shape[1]
    q, _ = FA.explain(words, W, y, k, rows=min(rows, 256))
    V = np.stack([RC.columns(words[m], W, [p])[0].numpy() for m, p in q], 1)
    l = float(RI.losses(torch.as_tensor(V[None, :min(rows, 256)]), torch.as_tensor(np.asarray(y[:min(rows, 256)])).long(), k)[0])
    tell = [(m, [names[i - d] if i >= d else i for i in p]) for m, p in q]
    if known:
        C, e = FA.candidates(known, X, y, k, rows=min(rows, 256), units=units)
        if float(e[0]) < l:
            return np.stack([RC.columns(known[m], X, [p], units and units[m])[0].numpy() for m, p in C[0]], 1), [("known", *q) for q in C[0]]
    return V, tell


class Word(torch.nn.Module):
    """``born.Word`` for any number of inputs"""

    def __init__(self, seed, inputs=2, width=64, waves=8):
        super().__init__()
        self.inputs = inputs
        g = torch.Generator().manual_seed(int(seed))
        self.register_buffer("turn", torch.randn(inputs, waves, generator=g) * 1.5)
        with torch.random.fork_rng():
            torch.manual_seed(int(seed))
            L = torch.nn.Linear
            self.net = torch.nn.Sequential(L(inputs + 2 * waves, width), torch.nn.SiLU(), L(width, width), torch.nn.SiLU(), L(width, 1))

    def forward(self, x):
        t = x @ self.turn
        return self.net(torch.cat([x, torch.sin(t), torch.cos(t)], -1))[..., 0]


def surfaces(x, columns, t, k, knots, w=.75, chunk=64):
    """Loss of a free surface (a grid of bumps) over every set of columns, x [rows, columns] standardized -> [sets], their features"""
    n, b, one = len(t), FA.bumps(x, torch.linspace(-1.8, 1.8, knots), w), torch.ones(1, len(t), 1)

    def feature(c):
        f = b[:, c[0]]
        for i in c[1:]:
            f = (f[:, :, None] * b[:, i, None, :]).flatten(1)
        return f
    return torch.cat([FA.ridge(torch.cat([torch.stack([feature(c) for c in q]), one.expand(len(q), -1, -1)], -1), t, k) for q in (columns[a:a + chunk] for a in range(0, len(columns), chunk))]), feature


def spots(X, y, k, known=None, triples=False, rows=512, single=30, best=20, units=None):
    """Where do labels come from? All pairs of inputs, with ``known`` words also (word on a pair, third input), or with ``triples`` all sets of three inputs; the ``single`` best surfaces, all disjoint pairs of them added, the ``best`` again
    with a kernel in which both may act together -> [(spot, spot)], losses. A spot is a tuple of inputs and (word, a, b)"""
    t = torch.as_tensor(np.asarray(y[:rows])).long()
    n, d, x = len(t), X.shape[1], torch.as_tensor(np.asarray(X[:rows]), dtype=torch.float32)
    std = lambda v: ((v - v.mean(0)) / (v.std(0) + 1e-6)).clamp(-3, 3)
    names, cols, table = [], [], [x]
    if triples:
        cols = list(itertools.combinations(range(d), 3))
        names = [tuple(c) for c in cols]
    else:
        cols = list(itertools.combinations(range(d), 2))
        names = [tuple(c) for c in cols]
        at = d
        for w in known or ():
            pairs = list(itertools.permutations(range(d), 2))
            table.append(RC.columns(known[w], X[:rows], pairs, units and units[w]).T)
            for i, p in enumerate(pairs):
                for c in range(d):
                    if c not in p:
                        cols.append((at + i, c)), names.append(((w, *p), c))
            at += len(pairs)
    x = std(torch.cat(table, 1))
    l, feature = surfaces(x, cols, t, k, 4 if triples else 5)
    order = l.argsort().tolist()
    inputs = lambda s: {j for v in s for j in (v[1:] if isinstance(v, tuple) else (v,))}
    inside, two = [inputs(s) for s in names], set()
    for i in order[:12]:                                                                     # each of the best with the best that share no input with it: one strong spot must not fill the list with its neighbours
        two |= {(min(i, j), max(i, j)) for j in [j for j in order if not inside[i] & inside[j]][:single]}
    two = sorted(two)
    F, one = {i: feature(cols[i]) for i in {i for q in two for i in q}}, torch.ones(n, 1)
    l = torch.cat([FA.ridge(torch.stack([torch.cat([F[i], F[j], one], -1) for i, j in q]), t, k) for q in (two[a:a + 64] for a in range(0, len(two), 64))])
    pick, out, Y = [two[i] for i in l.argsort()[:best].tolist()], [], torch.nn.functional.one_hot(t, k).float() - 1 / k
    for i, j in pick:
        D = [torch.cdist(x[:, list(cols[m])], x[:, list(cols[m])]) ** 2 for m in (i, j)]
        L = []
        for w in (.35, .7) if not triples else (.5, 1.):
            a, c = (torch.exp(-v / (2 * w * w)) for v in D)
            A = torch.linalg.inv((a + c + a * c) / 3 + .1 * torch.eye(n))
            f = Y - (A @ Y) / torch.diagonal(A)[:, None]
            L += [torch.log_softmax(f * s, -1)[torch.arange(n), t].sum() for s in FA.SHARP]
        out.append(float(math.log(len(L)) - torch.logsumexp(torch.stack(L), 0)) / n)
    o = np.argsort(out)
    return [(names[pick[i][0]], names[pick[i][1]]) for i in o], np.array(out)[o]


def laid(spot, known, X, units=None):
    """The columns of a spot -> [rows, inputs of the word]"""
    return np.stack([RC.columns(known[v[0]], X, [v[1:]], units and units[v[0]])[0].numpy() if isinstance(v, tuple) else X[:, v] for v in spot], 1).astype(np.float32)


def born(X, y, k, where, known=None, seed=0, n=1024, first=120, then=360, lr=5e-3, units=None, again=0):
    """A word from random weights at each of the likeliest spots, used at both, its second use in every order of its inputs that keeps kinds apart; the best ``again`` words then look for their own places in this problem (one that is right at
    one place knows the other better than the surfaces) -> (kept-back loss, word, spots)"""
    from . import born as BO
    t, T = torch.as_tensor(np.asarray(y[:n])).long(), []

    def fitted(w, a, b, steps, s):
        x = torch.as_tensor(np.c_[laid(a, known, X[:n], units), laid(b, known, X[:n], units)])
        m = len(a)
        pair = (tuple(range(m)), tuple(range(m, 2 * m)))
        if steps:
            BO.fit([w, w], pair, x, t, k, steps, lr, s)
        return BO.held([w, w], pair, x, t, k)
    for i, (a, b) in enumerate(where):
        if len(a) != len(b):
            continue
        turns = [b] if any(isinstance(v, tuple) for v in (*a, *b)) else list(itertools.permutations(b))
        for j, c in enumerate(turns):
            w = Word(seed * 1000 + 10 * i + j, len(a))
            T.append((fitted(w, a, c, first, seed), w, (a, c)))
    T.sort(key=lambda q: q[0])
    for _, w, p in T[:again]:
        _, s = used(w, known, X[:n], y[:n], k, n, units, inputs=len(p[0]), rows=512)
        if set(map(repr, s)) not in [set(map(repr, q)) for _, _, q in T] and len(s[0]) == len(s[1]):
            v = copy.deepcopy(w)
            T.append((fitted(v, *s, first, seed), v, tuple(s)))
    T.sort(key=lambda q: q[0])
    out = [(fitted(w, *p, then, seed + 1), w, p) for _, w, p in T[:2]]
    return min(out + T[2:], key=lambda q: q[0])


def used(word, known, X, y, k, rows_, units=None, inputs=2, best=24, rows=256):
    """A fresh problem: where does the new word stand? All its spots alone, the best ones in pairs, exact score -> its two columns, spots"""
    d, m = X.shape[1], min(rows_, rows)
    t = torch.as_tensor(np.asarray(y[:m])).long()
    if known:
        names = [((w, a, b), c) for w in known for a, b in itertools.permutations(range(d), 2) for c in range(d) if c not in (a, b)] + list(itertools.permutations(range(d), 2))
        L = {(w, p): RC.columns(known[w], X[:m], [p], units and units[w])[0] for w in known for p in itertools.permutations(range(d), 2)}
        x = torch.as_tensor(X[:m])
        Z = torch.stack([torch.stack([L[s[0][0], s[0][1:]] if isinstance(s[0], tuple) else x[:, s[0]], x[:, s[1]]], -1) for s in names])
    else:
        names = list(itertools.permutations(range(d), inputs))
        Z = torch.as_tensor(X[:m])[:, torch.tensor(names)].transpose(0, 1)
    with torch.no_grad():
        V = torch.cat([word(z) for z in Z.split(256)])
    V = (V - V.mean(1, keepdim=True)) / (V.std(1, keepdim=True) + 1e-6)
    inside = [{j for v in s for j in (v[1:] if isinstance(v, tuple) else (v,))} for s in names]
    top, found = FA.single(V, t, k).argsort()[:best].tolist(), {}
    for i in top[:12]:
        ok = [j for j in range(len(names)) if not inside[i] & inside[j]]
        l = FA.double(V[i], V[ok], t, k)
        for j in l.argsort()[:8].tolist():
            found[min(i, ok[j]), max(i, ok[j])] = float(l[j])
    P = sorted(found, key=found.get)[:16]
    l = RI.losses(torch.stack([torch.stack([V[i], V[j]], -1) for i, j in P]), t, k, chunk=8)
    s = [names[i] for i in P[int(l.argmin())]]
    with torch.no_grad():
        return np.stack([word(torch.as_tensor(laid(q, known, X, units))).numpy() for q in s], 1), s


class Moved(torch.nn.Module):
    """A known word (a table) in units of its own, with a small correction that starts at nothing and can learn"""

    def __init__(self, table, seed=0, width=32):
        super().__init__()
        from . import bank as BK
        m, s = BK.units(np.asarray(table, float))
        self.register_buffer("table", torch.as_tensor((np.asarray(table) - m) / s, dtype=torch.float32)[None, None])
        self.more = Word(seed, 2, width)
        torch.nn.init.zeros_(self.more.net[-1].weight), torch.nn.init.zeros_(self.more.net[-1].bias)

    def forward(self, x):
        from .roles import GRID
        half = float(GRID[-1])
        g = (x / half).clamp(-1, 1).reshape(1, 1, -1, 2)
        v = torch.nn.functional.grid_sample(self.table, g.flip(-1), mode="bilinear", align_corners=True)
        return v.reshape(x.shape[:-1]) + self.more(x)


class Deep(torch.nn.Module):
    """g(f(a, b), c) as one word of three inputs"""

    def __init__(self, f, g):
        super().__init__()
        self.f, self.g, self.inputs = f, g, 3

    def forward(self, x):
        return self.g(torch.stack([self.f(x[..., :2]), x[..., 2]], -1))


def table(word):
    """Any word of two inputs on the grid"""
    from .roles import GRID
    a, b = np.meshgrid(GRID, GRID, indexing="ij")
    if isinstance(word, torch.nn.Module):
        with torch.no_grad():
            return word(torch.as_tensor(np.stack([a, b], -1), dtype=torch.float32)).numpy()
    return np.nan_to_num(np.asarray(word(a.ravel(), b.ravel()), float)).reshape(a.shape).astype(np.float32)


def together(word, spots, known, X, y, k, seed=0, n=1024, steps=240, lr=2e-3):
    """Both levels of a deep find moved by the same labels: the outer word and the known word inside it (what the first level got wrong shows in the second) -> (kept-back loss, word of three inputs, its two places), or None if the
    two places are not of this kind"""
    from . import born as BO
    inner = [v for s in spots for v in s if isinstance(v, tuple)]
    if len(inner) != 2 or inner[0][0] != inner[1][0] or any(not isinstance(s[0], tuple) for s in spots):
        return None
    x, t = torch.as_tensor(np.asarray(X[:n]), dtype=torch.float32), torch.as_tensor(np.asarray(y[:n])).long()
    w, p = Deep(Moved(table(known[inner[0][0]]), seed), copy.deepcopy(word)), tuple((*s[0][1:], s[1]) for s in spots)
    BO.fit([w, w], p, x, t, k, steps, lr, seed + 2)
    return BO.held([w, w], p, x, t, k), w, p


def several(problems, seed=0, places=4, again=3, steps=400, rounds=2, lr=2e-3, n=1024):
    """The way without earlier words, given many deep problems instead: a word of three inputs is born in each, the one that serves all problems best is moved by all of them, its places looked for anew in between
    -> word, mean kept-back loss of every newborn over all problems, after every round"""
    from . import born as BO
    from . import sharpen as SH
    P = [(X[:n], np.asarray(y[:n]), k) for X, y, k in problems]
    W = [born(X, y, k, spots(X, y, k, triples=True)[0][:places], seed=100 * seed + i, again=again)[1] for i, (X, y, k) in enumerate(P)]
    ten = [(torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y).long(), k) for X, y, k in P]

    def placed(w):
        s = [tuple(used(w, None, X, y, k, n, inputs=3, rows=512)[1]) for X, y, k in P]
        return s, float(np.mean([BO.held([w, w], q, *t) for q, t in zip(s, ten)]))
    T = [(*placed(w), w) for w in W]
    s, e, w = min(T, key=lambda q: q[1])
    log, g = [round(q[1], 4) for q in T], torch.Generator().manual_seed(seed)
    for _ in range(rounds):
        v = copy.deepcopy(w)
        for p in v.parameters():
            p.requires_grad_(True)
        o = torch.optim.Adam(v.parameters(), lr=lr)
        with torch.enable_grad():
            for i in range(steps):
                o.param_groups[0]["lr"] = lr * min(1, (i + 1) / 10) * (.52 + .48 * math.cos(math.pi * i / steps))
                (x, y, k), q = ten[i % len(ten)], s[i % len(ten)]
                at = torch.randperm(BO.CUT, generator=g)[:192]
                l = SH.left_out(torch.stack([v(x[at][:, list(p)]) for p in q], -1), y[at], k)
                o.zero_grad()
                l.backward()
                torch.nn.utils.clip_grad_norm_(v.parameters(), 1.)
                o.step()
        for p in v.parameters():
            p.requires_grad_(False)
        q, f = placed(v)
        log.append(round(f, 4))
        if f < e:
            s, e, w = q, f, v
    return w, log
