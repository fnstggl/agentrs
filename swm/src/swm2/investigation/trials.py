"""Real neural training as the thing that is investigated.

A *target* is a network to be trained: data, architecture, size, number of steps. A *rule* is a way to train it: how gradients are normalised, momentum, step size, decay, schedule, start,
averaging; 9 choices, 256 rules drawn once and for all (``rules``). One *experiment* trains one fresh network with one rule and returns its loss on validation rows. An investigator has a few
experiments per target and then names one rule. That rule is judged by networks trained afresh, on rows nobody used.

All 256 rules are trained side by side (one more axis on every weight), which makes the whole answer of a small target cost about a second; the investigator only sees what it pays for."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from . import sources as S

C = 256
NORMS = ("plain", "rms", "sign", "length")
REACH = {"plain": (-2.5, 0.5), "rms": (-4.0, -1.0), "sign": (-4.0, -1.5), "length": (-2.5, 0.0)}      # step size, powers of ten


def rules(count=C, seed=0):
    """-> {gene: [count]}: the language of update rules, written by Claude"""
    r = S.rng("trials", "rules", seed)
    n = r.integers(0, 4, count)
    lo, hi = np.array([REACH[NORMS[i]] for i in n]).T
    return {"norm": n, "lr": lo + (hi - lo) * r.random(count), "momentum": r.choice([0.0, 0.5, 0.9, 0.97], count), "nesterov": r.integers(0, 2, count), "decay": np.where(r.random(count) < 0.4, -9.0, r.uniform(-3, 0.5, count)),
            "warm": r.choice([0.0, 0.1, 0.3], count), "end": r.choice([1.0, 0.1, 0.0], count), "gain": r.uniform(-1, 1, count), "average": r.integers(0, 2, count)}


def coordinates(R):
    """Rules as points: numbers scaled to about one, kinds as separate axes. -> [count, axes]"""
    z = [np.eye(4)[R["norm"]] * 1.5, np.stack([(R["lr"] - np.array([np.mean(REACH[NORMS[i]]) for i in R["norm"]])) * 1.5, -np.log10(1 - R["momentum"]) * 1.2, R["nesterov"] * 0.4,
                                            np.where(R["decay"] < -8, -1.5, (R["decay"] + 1.25) * 0.6), R["warm"] * 2.5, R["end"] * 0.8, R["gain"] * 0.8, R["average"] * 0.6], 1)]
    return np.concatenate(z, 1)


# ---------------------------------------------------------------- targets
def _std(x, n):
    return (x - x[:n].mean(0)) / (x[:n].std(0) + 1e-6)


def _teacher(r, n, d=8):
    X = r.normal(size=(n, d))
    W, V = r.normal(size=(d, 12)) * (r.random((d, 12)) < 0.5), r.normal(size=(12, 1))
    return X, np.tanh(1.5 * X @ W + r.normal(size=12)) @ V, 1


def _waves(r, n, d=8):
    X, w = r.uniform(-1, 1, (n, d)), r.normal(size=(d, 4)) * r.uniform(1, 3)
    return X, np.sin(X @ w + r.uniform(0, 6, 4)).sum(1, keepdims=True), 1


def _clusters(r, n, d=8):
    c, y = r.normal(size=(12, d)) * r.uniform(0.8, 1.6), r.integers(0, 12, n)
    return c[y] + r.normal(size=(n, d)) * r.uniform(0.5, 1.0), y % 4, 4


def _rules_of_sum(r, n, d=8):
    X = np.sign(r.normal(size=(n, d)))
    a = r.permutation(d)[:3]
    return X, ((X[:, a[0]] * X[:, a[1]] > 0).astype(int) + 2 * (X[:, a[2]] > 0)), 4


def _digits(r, n, d=None):
    from sklearn.datasets import load_digits
    D = load_digits()
    k, i = r.permutation(10)[:5], r.permutation(len(D.target))
    i = i[np.isin(D.target[i], k)]
    i = i[:n] if len(i) >= n else np.concatenate([i, r.choice(i, n - len(i))])
    return D.data[i] / 8 - 1, np.searchsorted(np.sort(k), D.target[i]), 5


def _sequence(r, n, d=12):
    """symbols 0..3, one per step; the answer depends on their order"""
    X = r.integers(0, 4, (n, d))
    kind = int(r.integers(3))
    if kind == 0:
        y = X.sum(1) % 4
    elif kind == 1:
        y = X[np.arange(n), (X[:, 0] + 1) * 2]                                               # look up at a place named by the first symbol
    else:
        y = np.argmax([(X == a).sum(1) + 0.1 * r.random(n) * 0 for a in range(4)], 0)
    return X, y, 4


HOME, AWAY = ("teacher", "waves", "clusters", "logic"), ("table", "digits", "sequence")
MAKE = {"teacher": _teacher, "waves": _waves, "clusters": _clusters, "logic": _rules_of_sum, "digits": _digits, "sequence": _sequence}


class Target:
    """Data and network of one training problem. ``home`` kinds: dense networks on made-up data; ``away`` kinds: real tables (dense), images of digits (convolution), sequences (gated recurrence)."""

    def __init__(self, kind, key, bank=None):
        r = S.rng("trials", "target", kind, *key)
        self.kind, self.key = kind, (kind, *key)
        self.steps, self.batch = int(r.choice([100, 200, 400])), 32
        self.train = int(r.choice([64, 128, 256, 512]))
        n = self.train + 256 + 512                                                           # learning, validation (what an experiment shows), judgement
        if kind == "table":
            X, y, k = self.table(r, bank, n)
        else:
            X, y, k = MAKE[kind](r, n)
        self.out, self.classify = k, k > 1
        if self.classify:
            flip = r.random(n) < r.choice([0.0, 0.1])
            y = np.where(flip, r.integers(0, k, n), y)
            f = np.bincount(y[:self.train], minlength=k) / self.train
            self.zero = float(-(f * np.log(f + 1e-9)).sum())
        else:
            y = _std(y, self.train)
            y = y + r.choice([0.05, 0.2, 0.5]) * r.normal(size=y.shape)
            self.zero = float(y[:self.train].var())
        self.net = {"digits": "conv", "sequence": "gru"}.get(kind, "dense")
        self.width, self.depth, self.act = int(r.choice([16, 32])), int(r.choice([1, 2, 3])), str(r.choice(["relu", "tanh"]))
        if self.net == "conv":
            self.width = 8
            self.steps = min(self.steps, 200)
        if self.net == "gru":
            self.width, self.steps = 16, 200
            X = X.astype(int)
        elif kind != "digits":
            X = _std(X, self.train)
        self.X = torch.as_tensor(X, dtype=torch.long if self.net == "gru" else torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long if self.classify else torch.float32)

    @staticmethod
    def table(r, bank, n):
        while True:
            t = bank.tabs[int(r.integers(len(bank.tabs)))]
            num = [v for k, v in t["cols"] if k == "num"]
            if len(num) < 4:
                continue
            j = int(r.integers(len(num)))
            ok = np.flatnonzero(np.isfinite(num[j]))
            if len(ok) < n or len(np.unique(num[j][ok])) < 5:
                continue
            i, q = r.permutation(ok)[:n], [c for c in r.permutation(len(num)) if c != j][:8]
            rank = lambda v: np.argsort(np.argsort(np.where(np.isfinite(v), v, np.nanmedian(v)), kind="stable")) / len(v) * 3 - 1.5
            X = np.stack([rank(num[c][i]) for c in q], 1)
            X = np.concatenate([X, r.normal(size=(n, 8 - X.shape[1]))], 1) if X.shape[1] < 8 else X
            return X, rank(num[j][i])[:, None], 1

    # ---- networks with one more axis in front of every weight: one network per rule
    def shapes(self):
        w, k = self.width, self.out
        if self.net == "dense":
            s = [self.X.shape[1], *[w] * self.depth, k]
            return [q for a, b in zip(s, s[1:]) for q in ((b, a), (b,))]
        if self.net == "conv":
            return [(w, 1, 3, 3), (w,), (w, w, 3, 3), (w,), (k, w * 4), (k,)]
        return [(4, w), (3 * w, w), (3 * w, w), (3 * w,), (k, w), (k,)]

    def start(self, g, gain):
        """Fresh weights; the same directions for all rules, their size by the rule"""
        out = []
        for s in self.shapes():
            fan = int(np.prod(s[1:])) if len(s) > 1 else 1
            z = torch.randn(s, generator=g) / math.sqrt(fan) * (1.0 if self.net == "gru" or self.act == "tanh" else 1.4) if len(s) > 1 else torch.zeros(s)
            out.append(z[None] * (gain.view(-1, *[1] * len(s)) if len(s) > 1 else torch.ones(len(gain)).view(-1, 1)))
        return out

    def forward(self, P, X):
        """X [B, ..] the same rows for every network -> [N, B, out]"""
        N, f = P[0].shape[0], F.relu if self.act == "relu" else torch.tanh
        if self.net == "dense":
            h = X.expand(N, *X.shape)
            for i in range(0, len(P), 2):
                h = torch.baddbmm(P[i + 1][:, None], h, P[i].transpose(1, 2))
                h = f(h) if i + 2 < len(P) else h
            return h
        if self.net == "conv":
            w, B = self.width, len(X)
            h = X.view(B, 1, 8, 8).expand(B, N, 8, 8)
            h = F.max_pool2d(f(F.conv2d(h, P[0].flatten(0, 1), P[1].flatten(), padding=1, groups=N)), 2)
            h = F.max_pool2d(f(F.conv2d(h, P[2].flatten(0, 1), P[3].flatten(), padding=1, groups=N)), 2)
            h = h.view(B, N, w * 4).transpose(0, 1)
            return torch.baddbmm(P[5][:, None], h, P[4].transpose(1, 2))
        E, W, V, b, O, o = P
        h = E.new_zeros(N, len(X), self.width)
        for t in range(X.shape[1]):
            e = E[:, X[:, t]]
            z = torch.baddbmm(b[:, None], e, W.transpose(1, 2)) + torch.bmm(h, V.transpose(1, 2))
            u, q, c = z.chunk(3, -1)
            u, q = torch.sigmoid(u), torch.sigmoid(q)
            h = (1 - u) * h + u * torch.tanh(c * 1.0 + q * h)
        return torch.baddbmm(o[:, None], h, O.transpose(1, 2))

    def loss(self, P, X, y):
        """-> [N]"""
        p = self.forward(P, X)
        if self.classify:
            return F.cross_entropy(p.flatten(0, 1), y.repeat(len(p)), reduction="none").view(len(p), -1).mean(1)
        return ((p - y[None]) ** 2).mean((1, 2))

    def experiment(self, R, which, seed):
        """Trains one fresh network per rule in ``which``. -> log loss relative to a constant answer, on validation rows and on judgement rows, [len(which)] each"""
        g = torch.Generator().manual_seed(int(S.rng("trials", "run", *self.key, seed).integers(2 ** 31)))
        t = lambda k: torch.as_tensor(np.asarray(R[k])[which], dtype=torch.float32)
        norm, lr, m, nes, decay = t("norm").long(), 10 ** t("lr"), t("momentum"), t("nesterov"), torch.where(t("decay") < -8, 0.0, 10 ** t("decay"))
        warm, end, avg = t("warm"), t("end"), t("average")
        P = [p.requires_grad_() for p in self.start(g, 2 ** t("gain"))]
        M1, M2, A = [torch.zeros_like(p) for p in P], [torch.zeros_like(p) for p in P], [p.detach().clone() for p in P]
        v = lambda x, p: x.view(-1, *[1] * (p.dim() - 1))
        n = self.train
        for s in range(self.steps):
            i = torch.randint(0, n, (self.batch,), generator=g)
            G = torch.autograd.grad(self.loss(P, self.X[i], self.y[i]).sum(), P)
            G = [torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0) for q in G]
            size = torch.sqrt(sum((q ** 2).flatten(1).sum(1) for q in G)) + 1e-12
            x = (s + 1) / self.steps
            pace = lr * torch.where(warm > 0, (x / warm.clamp(min=1e-6)).clamp(max=1.0), torch.ones_like(warm)) * (1 - (1 - end) * max(0.0, x - 0.3) / 0.7)
            with torch.no_grad():
                for k, (p, q) in enumerate(zip(P, G)):
                    M2[k].mul_(0.99).addcmul_(q, q, value=0.01)
                    d = torch.where(v(norm == 0, p), q, torch.where(v(norm == 1, p), q / (torch.sqrt(M2[k] / (1 - 0.99 ** (s + 1))) + 1e-8), torch.where(v(norm == 2, p), torch.sign(q), q / v(size, p))))
                    M1[k].mul_(v(m, p)).add_(d * v(1 - m, p))
                    e = M1[k] / v(1 - m ** (s + 1), p)
                    e = torch.where(v(nes > 0, p), v(m, p) * e + v(1 - m, p) * d, e)
                    p.sub_(v(pace, p) * (e + v(decay, p) * p)).clamp_(-1e3, 1e3)
                    A[k].lerp_(p, 1 / min(s + 1, max(1, 0.1 * self.steps)))
        with torch.no_grad():
            Q = [torch.where(v(avg > 0, p), a, p) for p, a in zip(P, A)]
            f = lambda a, b: np.clip(np.nan_to_num(np.log((self.loss(Q, self.X[a:b], self.y[a:b]).double() + 1e-6).numpy() / self.zero), nan=2.0, posinf=2.0), -7, 2)
            return f(n, n + 256), f(n + 256, n + 768)


# ---------------------------------------------------------------- the investigator
NODES = [(float(z), float(w) / math.sqrt(math.pi)) for z, w in zip(np.polynomial.hermite.hermgauss(9)[0] * math.sqrt(2), np.polynomial.hermite.hermgauss(9)[1])]


def given_kernel(R, amplitude=0.5, length=2.0, level=1.0):
    z = coordinates(R)
    d = ((z[:, None] - z[None]) ** 2).sum(-1)
    return level + amplitude * np.exp(-0.5 * d / length ** 2)


GRID = tuple((a, l, s) for a in (0.1, 0.3, 1.0) for l in (1.0, 2.0, 4.0) for s in (0.003, 0.02, 0.1))


def unlikely(m, K, s2, ix, y):
    """-2 log likelihood of outcomes y of the rules ix"""
    L = np.linalg.cholesky(K[np.ix_(ix, ix)] + s2 * np.eye(len(ix)))
    u = np.linalg.solve(L, y - m[ix])
    return float(u @ u + 2 * np.log(np.diag(L)).sum())


class Belief:
    """What an investigator expects of the outcomes of all rules on a target it has not seen: mean [C], covariance [C, C], variance of a repetition"""

    def __init__(self, m, K, s2):
        self.m, self.K, self.s2 = np.asarray(m, float), np.asarray(K, float), float(s2)

    def after(self, ix, y):
        if not len(ix):
            return self.m, self.K
        A = np.linalg.solve(self.K[np.ix_(ix, ix)] + self.s2 * np.eye(len(ix)), self.K[ix])
        return self.m + A.T @ (np.asarray(y) - self.m[ix]), self.K - self.K[:, ix] @ A

    def next(self, ix, y):
        """The experiment after which the best rule will be known best: expected fall of the smallest expected loss (knowledge gradient over all rules)"""
        m, V = self.after(ix, y)
        s = V / np.sqrt(np.maximum(np.diag(V), 1e-12) + self.s2)
        v = m.min() - sum(w * (m[:, None] + s * z).min(0) for z, w in NODES)
        return int(v.argmax())

    def name(self, ix, y):
        return int(self.after(ix, y)[0].argmin())


class Alone:
    """No experience: a usual Gaussian process over the given description of the rules; its three numbers are fitted to the target's own outcomes before every decision"""

    def __init__(self, R):
        self.B = [Belief(np.zeros(len(R["norm"])), given_kernel(R, a, l), s) for a, l, s in GRID]

    def fit(self, ix, y):
        if len(ix) < 3:
            return self.B[len(self.B) // 2]
        c = np.mean(y)
        m = np.full(len(self.B[0].m), c)
        return min((Belief(m, b.K, b.s2) for b in self.B), key=lambda b: unlikely(b.m, b.K, b.s2, ix, np.asarray(y)))

    def next(self, ix, y):
        return self.fit(ix, y).next(ix, y)

    def name(self, ix, y):
        return self.fit(ix, y).name(ix, y)


class Fixed:
    """A list of rules tried in order; the best outcome seen is named. ``first``: rule named before any experiment"""

    def __init__(self, order):
        self.order = [int(i) for i in order]

    def next(self, ix, y):
        return next(i for i in self.order if i not in ix)

    def name(self, ix, y):
        return int(ix[int(np.argmin(y))]) if len(ix) else self.order[0]


def portfolio(V, most=16):
    """The strong simple way to use experience: the list of rules that, tried in order, would have done best on the old targets. V [targets, C] outcomes"""
    best, order = np.full(len(V), np.inf), []
    for _ in range(most):
        g = np.minimum(best[:, None], V).mean(0) + 1e-6 * V.mean(0)
        g[order] = np.inf                                                                    # a rule is tried once, also when nothing is left to gain on the old targets
        k = int(g.argmin())
        order.append(k)
        best = np.minimum(best, V[:, k])
    return Fixed(order)


def together(E):
    """Targets on which the same rules were tried share the costly part. -> [(rules, outcomes [targets, n])]"""
    G = {}
    for ix, y in E:
        G.setdefault(np.asarray(ix).tobytes(), (np.asarray(ix), []))[1].append(np.asarray(y, float))
    return [(ix, np.array(y)) for ix, y in G.values()]


def person(R):
    """The list a person would try (Claude, before any result of this experiment on unfamiliar targets): Adam at five step sizes, momentum descent at five, sign and length-normalised descent, all
    with a decaying schedule; for each the nearest of the 256 rules"""
    want = [("rms", -2.5, .9), ("rms", -2.0, .9), ("rms", -3.0, .9), ("plain", -1.0, .9), ("rms", -1.5, .9), ("plain", -0.5, .9), ("plain", -1.5, .9), ("sign", -2.5, .9), ("rms", -3.5, .9),
            ("sign", -3.0, .9), ("plain", 0.0, .9), ("length", -1.0, .9), ("plain", -2.0, .9), ("sign", -2.0, .9), ("length", -0.5, .9), ("length", -1.5, .9)]
    Q = {"norm": np.array([NORMS.index(a) for a, _, _ in want]), "lr": np.array([b for _, b, _ in want]), "momentum": np.array([c for _, _, c in want]), "nesterov": np.zeros(16), "decay": np.full(16, -9.0),
         "warm": np.full(16, 0.1), "end": np.zeros(16), "gain": np.zeros(16), "average": np.zeros(16)}
    d, out = ((coordinates(Q)[:, None] - coordinates(R)[None]) ** 2).sum(-1), []
    for row in d:
        row = row.copy()
        row[out] = np.inf
        out.append(int(row.argmin()))
    return Fixed(out)


CAP = 0.3                                                                                   # outcomes worse than this are all "bad"


def effects(E, rule=1.0, target=0.2, rounds=30):
    """What thin records say about every rule: outcome = c + (how hard the target is) + (how good the rule is) + rest, both parts shrunk towards nothing. E: [(rules tried on a target, outcomes)].
    -> effect of every rule, how often it was tried, effect of every target, c, variance of the rest"""
    n = np.zeros(C)
    for ix, _ in E:
        n[ix] += 1
    c, m = float(np.mean(np.concatenate([y for _, y in E]))), np.zeros(C)
    for _ in range(rounds):
        a, s = [(y - c - m[ix]).sum() / (len(ix) + target) for ix, y in E], np.zeros(C)
        for (ix, y), q in zip(E, a):
            s[ix] += y - c - q
        m = s / (n + rule)
    return m, n, np.array(a), c, float(np.concatenate([y - c - q - m[ix] for (ix, y), q in zip(E, a)]).var())


def collect(youth, tries=16, how="own", r=None, frozen=None):
    """Goes through the targets one after the other and tries ``tries`` rules on each. ``own``: the rules that look best when every rule's quality is drawn at random from what the investigator
    still holds possible, given all it has seen so far (Thompson's rule for a set of rules); ``random``: any. ``frozen``: from this target on what it has learned no longer changes its choices.
    youth [targets, C]: outcomes; only the chosen ones are read. -> records"""
    E = []
    for k, y in enumerate(youth):
        if how == "random" or k < 2:
            ix = r.permutation(C)[:tries]
        else:
            m, n, _, _, v = effects(E if frozen is None else E[:frozen])
            ix = np.argsort(m + np.sqrt(v / (n + 1.0)) * r.normal(size=C))[:tries]
        ix = np.sort(ix)
        E.append((ix, np.minimum(y[ix], CAP)))
    return E


def filled(E, least=3, seed=0):
    """Thin records -> a full table: what was not tried is guessed from the two effects, with the size of the rest as noise; rules tried less than ``least`` times count as bad"""
    m, n, a, c, v = effects(E)
    V = c + a[:, None] + m[None] + S.rng("trials", "filled", seed).normal(size=(len(E), C)) * np.sqrt(v)
    for i, (ix, y) in enumerate(E):
        V[i, ix] = y
    V[:, n < least] = CAP
    return V


def elimination(youth, budget, first=3, least=16):
    """The strong plan written by a person for spending ``budget`` trainings: all rules on the first targets, then the worse half is dropped after every target until ``least`` are left. -> (Fixed, trainings)"""
    alive, seen, used, t = np.arange(C), np.full(youth.shape, np.nan), 0, 0
    while t < len(youth) and used + len(alive) <= budget:
        seen[t, alive] = np.minimum(youth[t, alive], CAP)
        used, t = used + len(alive), t + 1
        if t >= first and len(alive) > least:
            V = seen[:t][:, alive]
            alive = alive[np.argsort((V - V.min(1, keepdims=True)).mean(0))[:max(least, len(alive) // 2)]]
    return Fixed([alive[i] for i in portfolio(seen[:t][:, alive]).order]), used


class Neighbours:
    """Uses the outcomes on the new target to choose the next experiment: old targets count by how well they agree with what was seen; next comes the rule that lowers the best outcome most on them"""

    def __init__(self, V, spread=0.4):
        self.V, self.spread = V, spread

    def weights(self, ix, y):
        if not len(ix):
            return np.full(len(self.V), 1 / len(self.V))
        q = -0.5 * ((self.V[:, ix] - np.minimum(y, CAP)) ** 2).sum(1) / self.spread ** 2
        w = np.exp(q - q.max())
        return 0.95 * w / w.sum() + 0.05 / len(w)

    def next(self, ix, y):
        b = self.V[:, ix].min(1) if len(ix) else np.full(len(self.V), np.inf)
        g = self.weights(ix, y) @ np.minimum(b[:, None], self.V)
        g[ix] = np.inf
        return int(g.argmin())

    def name(self, ix, y):
        return int(ix[int(np.argmin(y))]) if len(ix) else int(self.V.mean(0).argmin())


def investigate(who, outcome, most=16):
    """``outcome(rule, k)`` -> what the k-th experiment returns. -> rules tried, outcomes, rule named after 0 .. most experiments"""
    ix, y, named = [], [], [who.name([], [])]
    for k in range(most):
        i = who.next(ix, y)
        ix.append(i), y.append(float(outcome(i, k)))
        named.append(who.name(ix, y))
    return ix, y, named
