"""E8/E9: learners whose computations are programs that a machine may rewrite. Trusted: it runs programs, measures learners, and is never edited.

A target = {slot: program}. ``Target.score(programs, batch)`` gives one number per world: minus log unexplained share after the learner has seen the runs of the world (higher is better),
or minus log final loss for training rules. The same batch number always means the same worlds, starts and data order, whoever asks and in whatever order.
Search batches come from practice worlds only; ``final`` uses worlds of its own that no search ever sees.
"""
from __future__ import annotations

import functools

import numpy as np

from . import graph as G
from . import packs
from .rec import rng

S, K = lambda i: ("s", i), lambda v: ("k", float(v))
UNIT = 8                                                                                    # worlds per evaluation


@functools.lru_cache(maxsize=4)
def pack(name):
    return packs.load(name)


@functools.lru_cache(maxsize=256)
def batch(purpose, b, runs=6):
    """UNIT worlds with equal numbers of channels, padded arrays. purpose: search | final."""
    r = rng("targets", purpose, b)
    D = pack("train") if purpose == "search" else pack("fresh" if b % 2 else "dev")
    idx = r.choice(len(D["family"]), UNIT, replace=False)
    C, A = int(D["N"][idx].max()), int(D["M"][idx].max())
    y, U, n = D["y"][idx][:, :runs, :, :C].astype(float), D["U"][idx][:, :runs, :, :A].astype(float), D["n"][idx][:, :runs]
    m = np.arange(24)[None, None] < n[..., None]
    c = np.arange(C)[None] < D["N"][idx][:, None]
    return {"y": y, "U": U, "m": m, "c": c, "dt": D["dt"][idx], "sig": D["sig"][idx][:, :runs, :C].astype(float), "q": D["q"][idx][:, :4, :, :C].astype(float), "V": D["V"][idx][:, :4, :, :A].astype(float), "TL": D["TL"][idx], "size": D["size"][idx][:, :C],
            "x": np.concatenate([y[:, :, :-1], U], -1), "r": (y[:, :, 1:] - y[:, :, :-1]) / D["dt"][idx][:, None, None, None], "C": C, "A": A}


def value(P, B):
    t = np.arange(1, 37)[None] <= B["TL"][:, None]
    e = (np.minimum((np.nan_to_num(P[:, :, 1:], nan=1e3, posinf=1e3, neginf=-1e3) - B["q"][:, :, 1:]) ** 2, 1e6) * t[:, None, :, None]).sum(2) / t.sum(1)[:, None, None] / B["size"][:, None] ** 2
    e = (np.minimum(e, 9.0) * B["c"][:, None]).sum(-1) / B["c"].sum(-1)[:, None]
    return -np.log(e.mean(1) + 0.01)


def run(p, x, shape):
    """A program without memory on arrays; always finite, always of the given shape."""
    with np.errstate(all="ignore"):
        v = np.asarray(G.series(p, x, 1.0), float)
    return np.nan_to_num(np.broadcast_to(v, shape), nan=0.0, posinf=1e4, neginf=-1e4).clip(-1e4, 1e4)


GUARD = 2.0                                                                                 # predicted paths stay within this many half-ranges of what the runs showed: without it a quarter of the worlds run away as soon as a learner has a nonlinear term


def seen_range(B):
    m, Y = B["m"][..., None], B["y"][:, :, :-1]
    lo, hi = np.where(m, Y, np.inf).min((1, 2)), np.where(m, Y, -np.inf).max((1, 2))
    return (lo + hi) / 2, (hi - lo) / 2 + 1e-6


def beyond(B, y):
    """How far a state lies outside the range seen, in half-ranges, with sign; 0 inside."""
    mid, half = seen_range(B)
    z = (y - mid[:, None]) / half[:, None]
    return np.sign(z) * np.maximum(np.abs(z) - 1, 0)


def held_in(B, y):
    mid, half = seen_range(B)
    return np.clip(np.clip(y, (mid - GUARD * half)[:, None], (mid + GUARD * half)[:, None]), -4, 4)


def rolled(B, rate):
    """Predicted paths of the questions; rate(x [W,Q,V], state) -> (dy/dt [W,Q,C], state)."""
    y, out, st = B["q"][:, :, 0], [B["q"][:, :, 0]], None
    for t in range(36):
        d, st = rate(np.concatenate([y, B["V"][:, :, t]], -1), st)
        y = held_in(B, y + B["dt"][:, None, None] * d)
        out.append(y)
    return np.stack(out, 2)


def limited(p, B, d, y, top):
    """What the learner does with a predicted rate before it follows it."""
    return run(p, [d, y, np.broadcast_to(top[:, None], d.shape), beyond(B, y)], d.shape)


def linear(A, b):
    """Programs under search may make a system that has no solution: that learner then gets a poor solution, not a crash."""
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        n = A.shape[-1]
        return np.linalg.solve(A + (1e-6 * np.trace(A, axis1=-2, axis2=-1)[..., None, None] + 1e-6) * np.eye(n), b)


class Target:
    name, slots, start = "", {}, {}                                                          # slots: name -> (number of inputs, names of the inputs, may it use memory)
    cost = 1.0                                                                              # relative price of one evaluation of UNIT worlds
    same_means_same = False                                                                 # improvers: an edit without any difference on one measurement is no edit

    def score(self, P, b, purpose="search"):
        raise NotImplementedError

    def final(self, P, n=12):
        return np.concatenate([self.score(P, b, "final") for b in range(n)])


class Ridge(Target):
    """Closed-form learner. feature: one more kind of term f(x_i, x_j) for every receiver i and sender j; weigh: how much a row counts; shrink: how strongly a coefficient is held at zero."""
    name = "ridge"
    slots = {"feature": (2, "x_i x_j", False), "weigh": (3, "miss age size", False), "shrink": (4, "first_guess size_of_column rows is_extra", False),
             "bound": (4, "rate state largest_rate_seen beyond_range", False)}
    start = {"feature": K(0.0), "weigh": K(1.0), "shrink": K(0.1), "bound": S(0)}

    def design(self, x, C, P, m=None):
        """[W,...,V] -> [W,...,C,F]"""
        V = x.shape[-1]
        s = x.shape[:-1] + (C, V)
        a, b = np.broadcast_to(x[..., :C, None], s), np.broadcast_to(x[..., None, :], s)
        return np.concatenate([np.broadcast_to(x[..., None, :], s), run(P["feature"], [a, b], s), np.ones(s[:-1] + (1,))], -1)

    def solve(self, X, r, w, P):
        """X [W,n,C,F], r [W,n,C], w [W,n,C] -> [W,C,F]"""
        X, r, w = np.moveaxis(X, 2, 1), np.moveaxis(r, 2, 1), np.moveaxis(w, 2, 1)
        sz = np.sqrt((X ** 2 * w[..., None]).sum(2) / (w.sum(2)[..., None] + 1e-9)) + 1e-9
        g = np.einsum("wcnf,wcn->wcf", X, w * r)
        A = np.einsum("wcnf,wcn,wcng->wcfg", X, w, X)
        I = np.eye(A.shape[-1])
        kind = (np.arange(A.shape[-1]) >= A.shape[-1] // 2).astype(float)                     # the second half of the columns: invented terms and the constant
        kind[-1] = 0.0
        c = linear(A + I * (0.1 * sz[..., None, :] + 1e-3), g[..., None])[..., 0]
        lam = np.clip(run(P["shrink"], [c, sz, np.broadcast_to(np.log(w.sum(2) + 1.0)[..., None], c.shape), np.broadcast_to(kind, c.shape)], c.shape), 1e-4, 1e4)
        return linear(A + I * lam[..., None, :], g[..., None])[..., 0]

    def score(self, P, b, purpose="search"):
        B = batch(purpose, b)
        W, R, T, V = B["x"].shape
        C = B["C"]
        X = self.design(B["x"], C, P).reshape(W, R * T, C, -1)
        r = B["r"].reshape(W, R * T, C)
        m = np.broadcast_to(B["m"].reshape(W, R * T, 1), r.shape).astype(float)
        c = self.solve(X, r, m, P)
        e = np.abs(r - np.einsum("wncf,wcf->wnc", X, c))
        sd = np.sqrt((e ** 2 * m).sum(1, keepdims=True) / m.sum(1, keepdims=True)) + 1e-9
        age = np.broadcast_to((R - 1 - np.arange(R)).repeat(T)[None, :, None], r.shape).astype(float)
        w = np.clip(run(P["weigh"], [e / sd, age, np.abs(r) / (np.abs(r * m).mean(1, keepdims=True) + 1e-9)], r.shape), 0, 100) * m + 1e-6 * m
        c = self.solve(X, r, w, P)
        top = (np.abs(r) * m).max(1)
        return value(rolled(B, lambda x, s: (limited(P["bound"], B, np.einsum("wqcf,wcf->wqc", self.design(x, C, P), c), x[..., :C], top) * B["c"][:, None], None)), B)


class Tracer(Target):
    """Recurrent latent learner: hidden signals computed along time by a program with memory, read out by regression. trace: z_v(t) from the course of node v."""
    name = "tracer"
    slots = {"trace": (1, "x_v", True), "weigh": (3, "miss age size", False), "bound": (4, "rate state largest_rate_seen beyond_range", False)}
    start = {"trace": K(0.0), "weigh": K(1.0), "bound": S(0)}

    def score(self, P, b, purpose="search"):
        B = batch(purpose, b)
        W, R, T, V = B["x"].shape
        C, h = B["C"], 0.25
        x = B["x"]
        with np.errstate(all="ignore"):
            f = lambda q: np.nan_to_num(np.broadcast_to(np.asarray(G.series(P["trace"], [q], h), float), q.shape), nan=0, posinf=1e3, neginf=-1e3).clip(-1e3, 1e3)
        z = f(x.reshape(W * R, T, V)).reshape(x.shape)
        X = np.concatenate([x, z, np.ones(x.shape[:-1] + (1,))], -1).reshape(W, R * T, -1)
        r, m = B["r"].reshape(W, R * T, C), B["m"].reshape(W, R * T, 1).astype(float)

        def fit(w):
            A = np.einsum("wnf,wn,wng->wfg", X, w, X) + 0.1 * np.eye(X.shape[-1])
            return linear(A, np.einsum("wnf,wn,wnc->wfc", X, w, r))
        c = fit(m[..., 0])
        e = np.sqrt(((r - X @ c) ** 2).mean(-1))
        age = np.broadcast_to((R - 1 - np.arange(R)).repeat(T)[None], e.shape).astype(float)
        w = np.clip(run(P["weigh"], [e / (np.sqrt((e ** 2 * m[..., 0]).sum(1, keepdims=True) / m[..., 0].sum(1, keepdims=True)) + 1e-9), age, np.sqrt((r ** 2).mean(-1))], e.shape), 0, 100) * m[..., 0] + 1e-6 * m[..., 0]
        c = fit(w)
        Q, top = B["q"].shape[1], (np.abs(r) * m).max(1)
        y, hist, out = B["q"][:, :, 0], [], [B["q"][:, :, 0]]
        for t in range(36):                                                                  # memory programs need the course so far
            hist.append(np.concatenate([y, B["V"][:, :, t]], -1).reshape(W * Q, V))
            zt = f(np.stack(hist, 1))[:, -1].reshape(W, Q, V)
            d = limited(P["bound"], B, np.concatenate([hist[-1].reshape(W, Q, V), zt, np.ones((W, Q, 1))], -1) @ c, y, top)
            y = held_in(B, y + B["dt"][:, None, None] * d * B["c"][:, None])
            out.append(y)
        return value(np.stack(out, 2), B)


class Fast(Target):
    """Fast weights rewritten at every observation. write: change of weight ij from (error_i, input_j, weight, running error*input, steps seen, running size of the input)."""
    name = "fast"
    slots = {"write": (6, "error input weight trace steps power", False), "sense": (2, "x_i x_j", False)}
    start = {"write": ("mul", K(0.1), ("mul", S(0), S(1))), "sense": K(0.0)}
    cost = 2.0
    slow = 0.0

    def score(self, P, b, purpose="search"):
        B = batch(purpose, b)
        W, R, T, V = B["x"].shape
        C = B["C"]
        X = Ridge.design(self, B["x"], C, {"feature": P["sense"]}).reshape(W, R * T, C, -1)
        r, m = B["r"].reshape(W, R * T, C), B["m"].reshape(W, R * T)
        w = np.zeros((W, C, X.shape[-1]))
        tr, pw, n = np.zeros_like(w), np.ones_like(w), np.zeros((W, 1, 1))
        w2 = np.zeros_like(w)
        for t in range(R * T):
            x, k = X[:, t], m[:, t][:, None, None]
            e = (r[:, t] - (x * (w + w2)).sum(-1))[..., None]
            tr = np.where(k, 0.9 * tr + 0.1 * e * x, tr)
            pw = np.where(k, 0.95 * pw + 0.05 * x * x, pw)
            n = n + k
            d = run(P["write"], [np.broadcast_to(e, w.shape), x, w, tr, np.broadcast_to(n / 24.0, w.shape), pw], w.shape)
            w = np.clip(w + np.where(k, d, 0.0), -50, 50)
            if self.slow:                                                                    # a second, slowly following copy that is added to the first
                w2 = w2 + 0.5 * self.slow * np.where(k, w, 0.0)                              # half of what fades is kept
                w = w * (1 - self.slow * k)
        w = w + w2
        return value(rolled(B, lambda x, s: (np.einsum("wqcf,wcf->wqc", Ridge.design(self, x, C, {"feature": P["sense"]}), w) * B["c"][:, None], None)), B)


class Neighbour(Target):
    """Retrieval learner (confirmation only): the change now is a weighted mean of remembered changes. near: weight from distance; how: contribution of one coordinate to the distance."""
    name = "neighbour"
    slots = {"near": (2, "distance rank", False), "how": (2, "difference spread", False)}
    start = {"near": ("exp", ("neg", S(0))), "how": ("sq", S(0))}
    cost = 2.0

    def score(self, P, b, purpose="search"):
        B = batch(purpose, b)
        W, R, T, V = B["x"].shape
        M = B["x"].reshape(W, R * T, V)[:, ::2]
        r, m = B["r"].reshape(W, R * T, -1)[:, ::2], B["m"].reshape(W, R * T)[:, ::2]
        sp = M.std(1, keepdims=True) + 1e-3

        def rate(x, s):
            d = (x[:, :, None] - M[:, None]) / sp[:, None]
            D = run(P["how"], [d, np.broadcast_to(sp[:, None], d.shape)], d.shape).mean(-1)
            D = np.where(m[:, None], D, 1e6)
            o = np.argsort(np.argsort(D, -1), -1) / 24.0
            w = np.clip(run(P["near"], [D, o], D.shape), 0, 1e4) * m[:, None] + 1e-9
            return np.einsum("wqn,wnc->wqc", w, r) / w.sum(-1)[..., None] * B["c"][:, None], None
        return value(rolled(B, rate), B)


class Echo(Target):
    """A fixed random recurrent net with a trained readout. unit: next activity of a unit from (its input, its activity, its bias); weigh: how much a row counts; bound: as in ``Ridge``."""
    name = "echo"
    slots = {"unit": (3, "input activity bias", False), "weigh": (3, "miss age size", False), "bound": (4, "rate state largest_rate_seen beyond_range", False)}
    start = {"unit": S(0), "weigh": K(1.0), "bound": S(0)}
    cost, width = 2.0, 24

    def score(self, P, b, purpose="search"):
        B = batch(purpose, b)
        W, R, T, V = B["x"].shape
        C, h = B["C"], self.width
        r0 = np.random.default_rng(11)
        In, Re, bi = r0.normal(0, 1.0, (V, h)), r0.normal(0, 0.5 / np.sqrt(h), (h, h)), r0.uniform(-1, 1, h)

        def step(x, z):
            return run(P["unit"], [x @ In + z @ Re, z, np.broadcast_to(bi, z.shape)], z.shape).clip(-10, 10)
        z, Z = np.zeros((W, R, h)), []
        for t in range(T):
            z = step(B["x"][:, :, t], z)
            Z.append(z)
        X = np.concatenate([B["x"], np.stack(Z, 2), np.ones(B["x"].shape[:-1] + (1,))], -1).reshape(W, R * T, -1)
        r, m = B["r"].reshape(W, R * T, C), B["m"].reshape(W, R * T, 1).astype(float)
        lam = np.concatenate([np.full(V, 0.1), np.full(h, 1.0), [0.1]])

        def fit(w):
            return linear(np.einsum("wnf,wn,wng->wfg", X, w, X) + np.diag(lam), np.einsum("wnf,wn,wnc->wfc", X, w, r))
        c = fit(m[..., 0])
        e = np.sqrt(((r - X @ c) ** 2).mean(-1))
        age = np.broadcast_to((R - 1 - np.arange(R)).repeat(T)[None], e.shape).astype(float)
        w = np.clip(run(P["weigh"], [e / (np.sqrt((e ** 2 * m[..., 0]).sum(1, keepdims=True) / m[..., 0].sum(1, keepdims=True)) + 1e-9), age, np.sqrt((r ** 2).mean(-1))], e.shape), 0, 100) * m[..., 0] + 1e-6 * m[..., 0]
        c, top = fit(w), (np.abs(r) * m).max(1)

        def rate(x, s):
            s = step(x, np.zeros(x.shape[:-1] + (h,)) if s is None else s)
            return limited(P["bound"], B, np.concatenate([x, s, np.ones(x.shape[:-1] + (1,))], -1) @ c, x[..., :C], top) * B["c"][:, None], s
        return value(rolled(B, rate), B)


class TwoSpeed(Fast):
    """Fast weights with a slowly following second set (confirmation only)."""
    name, slow = "twospeed", 0.02


class Learner(Target):
    """The program learner itself; its own rules are the slots. ``net``: with the learned law inside (a target that already has the solution the first cycle's improver kept finding)."""
    slots = {k: (n, d, False) for k, n, d in (("score", 6, "fit rows odds terms size share"), ("row", 3, "miss age size"), ("trust", 4, "replay fit runs terms"), ("odds", 5, "used seen size together ways"))}
    cost = 20.0

    def __init__(self, name, net=None, runs=(1, 4), library="base"):
        from .scholar import HABITS
        self.name, self.net, self.runs, self.library = name, net, runs, library
        self.start = {k: HABITS[k] for k in self.slots}
        self._prior = None

    def score(self, P, b, purpose="search"):
        from . import hybrid as H
        from . import labs as L
        from . import lives as V
        r = rng("learner target", purpose, b)
        fams = L.families("train") if purpose == "search" else L.families("train") + L.families("dev")
        if self.net and self._prior is None:
            self._prior = H.Prior(self.net)
        out = []
        for q in range(UNIT):
            f = fams[int(r.integers(len(fams)))]
            sp = L.REG[f]["split"]
            i = L.usable(sp, f, 1, first=int(r.integers(0, 40)) + (7000 if purpose == "search" else 8000))[0][0]
            w, j, _ = L.cached(sp, f, i)
            s = H.learner(self._prior, V.load_library(self.library), P, {"hypotheses": 4, "tune": 0}, seed=0)
            out.append(-float(np.mean(V.learn(s, w, j, ("t", purpose, b), self.runs)[0])))
        return np.array(out)


class Training(Target):
    """A small training agent. update: change of a weight from (gradient, mean gradient, root mean square, weight, last change, progress, loss trend, rms of the layer); pace: factor on the step over progress and loss trend."""
    slots = {"update": (8, "g mean rms weight last progress trend layer_rms", False), "pace": (2, "progress steps", False)}
    start = {"update": ("neg", S(0)), "pace": K(1.0)}
    cost = 4.0

    def __init__(self, name="training", splits=("train",), arch=None, source=None, steps=60, tasks=4, rate=0.03):
        self.name, self.splits, self.arch, self.source, self.steps, self.tasks, self.rate = name, splits, arch, source, steps, tasks, rate

    @functools.lru_cache(maxsize=512)
    def task(self, sp, i):
        from . import ml
        return ml.Task(sp, i, "rules", self.source, self.arch)

    def score(self, P, b, purpose="search"):
        return self.many([P], b, purpose)[0]

    def many(self, Ps, b, purpose="search"):
        """Several rules side by side on the same tasks, starts and examples."""
        from . import ml
        r = rng("training target", self.name, purpose, b)
        out = np.zeros((len(Ps), UNIT))
        for q in range(UNIT // 2):
            tk = self.task(self.splits[int(r.integers(len(self.splits)))], int(r.integers(0, 60)) + (0 if purpose == "search" else 1000))
            f = np.arange(self.steps) / self.steps
            pace = np.stack([np.clip(run(P["pace"], [f, np.arange(self.steps) / 100.0], f.shape), 0, 100) for P in Ps], 1)
            rule = ml.Rule(tk, len(Ps), "program", [P["update"] for P in Ps], lr=self.rate)
            _, rec = ml.train(tk, rule, self.steps, ("target", purpose, b, q), schedule=lambda s: pace[s], every=self.steps // 2)
            v = -np.log(rec["val"] / tk.floor() + 0.01)                                      # loss relative to the best constant answer, in the middle and at the end
            out[:, 2 * q], out[:, 2 * q + 1] = v[0], v[1]
        return np.clip(out, -5, 5)


class Tuned(Training):
    """The same, but every rule at its own best of several step sizes (every one is paid for): what is left is the rule, not the size of the step."""
    cost = 20.0
    rates = 0.03 * 10.0 ** np.array([-1.0, -0.5, 0.0, 0.5, 1.0])

    def many(self, Ps, b, purpose="search"):
        from . import ml
        r, k = rng("training target", self.name, purpose, b), len(self.rates)
        out = np.zeros((len(Ps), k, UNIT))
        for q in range(UNIT // 2):
            tk = self.task(self.splits[int(r.integers(len(self.splits)))], int(r.integers(0, 60)) + (0 if purpose == "search" else 1000))
            f = np.arange(self.steps) / self.steps
            pace = np.stack([np.clip(run(P["pace"], [f, np.arange(self.steps) / 100.0], f.shape), 0, 100) for P in Ps], 1).repeat(k, 1)
            rule = ml.Rule(tk, k * len(Ps), "program", [P["update"] for P in Ps for _ in range(k)], lr=np.tile(self.rates, len(Ps)))
            _, rec = ml.train(tk, rule, self.steps, ("target", purpose, b, q), schedule=lambda s, pace=pace: pace[s], every=self.steps // 2)
            v = -np.log(np.nan_to_num(rec["val"], nan=1e6, posinf=1e6) / tk.floor() + 0.01)
            out[..., 2 * q], out[..., 2 * q + 1] = v[0].reshape(len(Ps), k), v[1].reshape(len(Ps), k)
        out = np.clip(out, -5, 5)
        return np.stack([o[int(np.argmax(o.mean(1)))] for o in out])


def target(name):
    if name.startswith("damaged."):
        from . import repair
        return repair.damaged(name.split(".")[1], int(name.split(".")[2]))
    return _made(name)


@functools.lru_cache(maxsize=None)
def _made(name):
    return {"ridge": Ridge, "tracer": Tracer, "fast": Fast, "neighbour": Neighbour, "twospeed": TwoSpeed, "echo": Echo}[name]() if name in ("ridge", "tracer", "fast", "neighbour", "twospeed", "echo") else {
        "programs": lambda: Learner("programs"), "hybrid": lambda: Learner("hybrid", "E4.basis.s0", library="E3.full.s0"), "training": lambda: Training(), "tuned": lambda: Tuned("tuned"), "tuned_full": lambda: Tuned("tuned_full", steps=108), "training_seq": lambda: Training("training_seq", ("dev",), arch="rnn", source="parity"),
        "training_res": lambda: Training("training_res", ("dev",), arch="resnorm")}[name]()


PRACTICE = ("ridge", "tracer", "fast", "training")                                           # cheap ones the improver learns on
FRESH = ("programs", "hybrid", "training_res", "echo")                                               # development examination of improvers
CONFIRM = ("neighbour", "twospeed", "training_seq")                                          # new architectures, opened after the freeze
