"""Real training of small networks on the CPU, in the same outer form as the physical laboratory, plus training rules that are programs. Trusted.

Task      data source, architecture, loss, manufactured difficulties. Parts for training, inner validation and final test are separated before anything is standardised; text parts are disjoint regions.
forward   B independent copies side by side; a copy sees exactly the examples its batch size says and pays for exactly those.
MLWorld   the laboratory view: channels = changes of log diagnostics since the start, actuators = two training controls. Same interface as ``labs.World``, so learner, judge and policy run unchanged.
Cost      number of scalar multiplications of forward and backward passes (3 x forward), including those of diagnostics.
"""
from __future__ import annotations

import functools
import os

import numpy as np

from . import graph as G
from . import labs as L
from .rec import rng, stable_seed

SOURCES = {"train": ("digits", "cancer", "wine", "diabetes", "blobs", "teacher", "waves"), "dev": ("iris", "spirals", "parity"), "confirm": ("fair", "anes96", "randhie", "text", "copyfirst")}
SYNTHETIC = {"blobs", "teacher", "waves", "spirals", "parity", "copyfirst"}
ARCH = {"train": ("linear", "mlp", "mlp2"), "dev": ("resnorm", "mlp3", "conv"), "confirm": ("attention", "rnn", "resconv")}
IMAGES, SEQ = {"digits"}, {"text", "parity", "copyfirst"}


@functools.lru_cache(maxsize=None)
def torch_():
    import torch
    torch.set_num_threads(1)
    return torch


@functools.lru_cache(maxsize=None)
def raw(name):
    """(X, y, classes) unstandardised; classes 0 = regression. Row order is the source's own order for text (regions), shuffled later otherwise."""
    r = np.random.default_rng(777)
    if name in ("digits", "cancer", "wine", "iris", "diabetes"):
        import sklearn.datasets as D
        d = {"digits": D.load_digits, "cancer": D.load_breast_cancer, "wine": D.load_wine, "iris": D.load_iris, "diabetes": D.load_diabetes}[name]()
        X, y = d.data.astype(float), d.target
        return (X, y.astype(float), 0) if name == "diabetes" else (X, y.astype(int), int(y.max()) + 1)
    if name == "blobs":
        mu = r.normal(0, 1.2, (5, 16))
        y = r.integers(0, 5, 1500)
        return mu[y] + r.normal(0, 1, (1500, 16)), y, 5
    if name == "teacher":
        X = r.normal(0, 1, (1500, 10))
        W, v = r.normal(0, 1, (10, 6)), r.normal(0, 1, 6)
        return X, np.tanh(X @ W) @ v + 0.1 * r.normal(size=1500), 0
    if name == "waves":
        X = r.uniform(-1, 1, (1500, 4))
        return X, np.sin(4 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.05 * r.normal(size=1500), 0
    if name == "spirals":
        y = r.integers(0, 3, 1500)
        a = r.uniform(0.2, 1, 1500)
        t = 5 * a + 2.1 * y
        return np.stack([a * np.cos(t), a * np.sin(t)], 1) + 0.03 * r.normal(size=(1500, 2)), y, 3
    if name == "parity":
        X = r.integers(0, 2, (2500, 8))
        return X.astype(np.int64), (X[:, :3].sum(1) % 2).astype(int), 2
    if name == "copyfirst":                                                                  # which symbol came right after the marker
        X = r.integers(1, 8, (3000, 12))
        at = r.integers(0, 11, 3000)
        X[np.arange(3000), at] = 0
        return X.astype(np.int64), X[np.arange(3000), at + 1].astype(int), 8
    if name == "text":
        d = "/usr/share/common-licenses"
        s = " ".join("".join(open(os.path.join(d, f), errors="ignore").read() for f in ("Apache-2.0", "GPL-3", "GFDL-1.3", "Artistic") if os.path.exists(os.path.join(d, f))).lower().split())
        voc = {c: i for i, c in enumerate(sorted(set(s), key=lambda c: -s.count(c))[:31])}
        ids = np.array([voc.get(c, 31) for c in s])
        n = (len(ids) - 1) // 13                                                            # windows do not overlap at all
        return np.stack([ids[13 * i:13 * i + 12] for i in range(n)]).astype(np.int64), ids[13 * np.arange(n) + 12].astype(int), 32
    import statsmodels.api as sm
    df = {"fair": sm.datasets.fair, "anes96": sm.datasets.anes96, "randhie": sm.datasets.randhie}[name].load_pandas().data
    if name == "fair":
        return df.drop(columns=["affairs"]).values.astype(float), (df["affairs"].values > 0).astype(int), 2
    if name == "anes96":
        return df.drop(columns=["PID"]).values.astype(float), df["PID"].values.astype(int), 7
    df = df.iloc[r.choice(len(df), 4000, replace=False)]
    return df.drop(columns=["mdvis"]).values.astype(float), np.clip(df["mdvis"].values.astype(int), 0, 3), 4


class Task:
    """``key`` = (split, index, salt): source and architecture are drawn from the split's own lists, so whole sources and whole architectures are new at confirmation."""

    def __init__(self, split, index, salt="ml", source=None, arch=None, width=None):
        t = torch_()
        self.key = (split, index, salt, source, arch) + ((width,) if width else ())
        r = rng("task", split, index, salt)
        self.source = source or str(r.choice(SOURCES[split]))
        ar = [a for a in ARCH[split] if (a in ("attention", "rnn")) == (self.source in SEQ and split == "confirm") or split != "confirm"]
        ar = [a for a in ar if a not in ("conv", "resconv") or self.source in IMAGES or a == "resconv"]
        self.arch = arch or str(r.choice(ar))
        if self.arch in ("conv",) and self.source not in IMAGES:
            self.arch = "resnorm"
        self.width, self.act = int(r.choice([16, 24, 32])), str(r.choice(["tanh", "relu"]))
        self.width = width or self.width
        self.batch, self.gain = int(r.choice([16, 32])), float(np.exp(r.normal(0, 0.4)))
        self.cond, self.flip = float(r.choice([0, 0, 0.5, 1.0])), float(r.choice([0, 0, 0.1]))
        X, y, k = raw(self.source)
        self.k, self.out, seq = k, max(k, 1), self.source in SEQ
        if self.source == "text":                                                            # regions of the text: the test part comes last, a gap keeps the parts apart
            n = len(X)
            a, b = int(0.7 * n), int(0.85 * n)
            tr, va, te = np.arange(0, a - 5), np.arange(a, b - 5), np.arange(b, n)
            tr = r.permutation(tr)[:3000]
            known = {X[i].tobytes() for i in tr}                                             # licences repeat themselves: a window that also stands in the training part is no test
            va = np.array([i for i in va if X[i].tobytes() not in known])
            known |= {X[i].tobytes() for i in va}                                            # and nothing used for selection may come back in the final test
            te = np.array([i for i in te if X[i].tobytes() not in known])
        else:
            p = r.permutation(len(X))[:3000]
            n = len(p)
            tr, va, te = p[: int(0.6 * n)], p[int(0.6 * n): int(0.8 * n)], p[int(0.8 * n):]
        self.parts = (tr, va, te)
        if not seq:
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6                                       # from the training part alone
            self.units = float(np.exp(r.normal(0, 1.0)))                                     # nobody promises that inputs come in convenient units
            X = np.clip((X - mu) / sd, -5, 5) * np.exp(self.cond * r.normal(0, 1, X.shape[1])) * self.units
        y = y.astype(float) if k == 0 else y.copy()
        if k == 0:
            y = (y - y[tr].mean()) / (y[tr].std() + 1e-9) * float(np.exp(r.normal(0, 0.5)))
        elif self.flip:
            f = tr[r.random(len(tr)) < self.flip]
            y[f] = r.integers(0, k, len(f))
        self.seq, self.voc = seq, int(X.max()) + 1 if seq else 0
        ty, yy = (t.long if seq else t.float32), (t.long if k else t.float32)
        self.X = [t.tensor(X[i], dtype=ty) for i in (tr, va[:300], te)]
        self.y = [t.tensor(y[i], dtype=yy) for i in (tr, va[:300], te)]
        self.d = X.shape[1]
        self.shapes, self.flops = self._shapes()
        self.P = int(sum(np.prod(s) for s in self.shapes))
        self.layer = np.concatenate([np.full(int(np.prod(s)), i) for i, s in enumerate(self.shapes)])

    def _shapes(self):
        d, h, o = self.d, self.width, self.out
        a = self.arch
        e = [(self.voc, h), (d, h)] if self.seq else []
        i = d * h if self.seq else d
        if a == "linear":
            s, f = [(i, o), (1, o)], i * o
        elif a in ("mlp", "mlp2", "mlp3"):
            n = {"mlp": 1, "mlp2": 2, "mlp3": 3}[a]
            s = [(i, h), (1, h)] + [(h, h), (1, h)] * (n - 1) + [(h, o), (1, o)]
            f = i * h + (n - 1) * h * h + h * o
        elif a == "resnorm":
            s, f = [(i, h), (1, h)] + [(h, h), (h, h)] * 2 + [(h, o), (1, o)], i * h + 4 * h * h + h * o
        elif a == "conv":
            s, f = [(9, 8), (1, 8), (8 * 36, o), (1, o)], 36 * 72 + 288 * o
        elif a == "resconv":                                                                 # 1-d convolutions over the features, residual
            s, f = [(3, 8), (1, 8), (24, 8), (1, 8), (8, o), (1, o)], d * (24 + 192) + 8 * o
        elif a == "attention":
            s, f = [(h, h), (h, h), (h, h), (h, h), (h, o), (1, o)], d * 3 * h * h + d * d * h * 2 + h * h + h * o
        elif a == "rnn":
            s, f = [(h, h), (h, h), (1, h), (h, o), (1, o)], d * 2 * h * h + h * o
        else:
            raise ValueError(a)
        return e + s, float(f)

    def init(self, seed, B):
        """Same start for every copy of one seed."""
        t = torch_()
        g = t.Generator().manual_seed(stable_seed("net", self.key, seed) % 2 ** 31)
        p = [t.randn(s, generator=g) * (0.0 if s[0] == 1 else self.gain / np.sqrt(s[0])) if not (self.seq and i < 2) else t.randn(s, generator=g) * 0.5 for i, s in enumerate(self.shapes)]
        return t.cat([q.reshape(-1) for q in p])[None].repeat(B, 1)

    def net(self, th, X):
        """th [B,P], X [n,d] -> [B,n,out]"""
        t = torch_()
        B, P, at = len(th), [], 0
        for s in self.shapes:
            n = int(np.prod(s))
            P.append(th[:, at:at + n].reshape((B,) + tuple(s)))
            at += n
        act = t.tanh if self.act == "tanh" else t.relu
        a = self.arch
        if self.seq:
            E, pos = P[0], P[1]
            P = P[2:]
            z = E[:, X] + pos[:, None]                                                      # [B,n,d,h]
            if a not in ("attention", "rnn"):
                z = z.flatten(2)
        else:
            z = X[None].expand(B, -1, -1)
        if a == "linear":
            return z @ P[0] + P[1]
        if a in ("mlp", "mlp2", "mlp3"):
            for i in range(0, len(P) - 2, 2):
                z = act(z @ P[i] + P[i + 1])
            return z @ P[-2] + P[-1]
        ln = lambda q: (q - q.mean(-1, keepdim=True)) / (q.std(-1, keepdim=True) + 1e-3)
        if a == "resnorm":
            z = z @ P[0] + P[1]
            for i in (2, 4):
                z = z + act(ln(z) @ P[i]) @ P[i + 1]
            return act(z) @ P[-2] + P[-1]
        if a == "conv":
            I = X.reshape(-1, 8, 8).unfold(1, 3, 1).unfold(2, 3, 1).reshape(len(X), 36, 9)
            z = act(I[None] @ P[0][:, None] + P[1][:, None])
            return z.flatten(2) @ P[2] + P[3]
        if a == "resconv":
            pad = t.nn.functional.pad
            I = pad(X, (1, 1)).unfold(1, 3, 1)                                              # [n,d,3]
            z = act(I[None] @ P[0][:, None] + P[1][:, None])                                          # [B,n,d,8]
            w = pad(z, (0, 0, 1, 1)).unfold(2, 3, 1).flatten(3)
            z = z + act(w @ P[2][:, None] + P[3][:, None])
            return z.mean(2) @ P[4] + P[5]
        if a == "attention":
            q, k, v = z @ P[0][:, None], z @ P[1][:, None], z @ P[2][:, None]
            w = t.softmax(q @ k.transpose(-1, -2) / np.sqrt(z.shape[-1]), -1) @ v + z
            return act(ln(w[:, :, -1] + w.mean(2)) @ P[3]) @ P[4] + P[5]
        s = t.zeros(B, len(X), self.width)
        for i in range(X.shape[1]):
            s = t.tanh(z[:, :, i] @ P[0] + s @ P[1] + P[2])
        return s @ P[3] + P[4]

    def loss(self, th, X, y, own=False):
        """Loss of every copy [B]. ``own``: X [B,n,...] different examples for each copy."""
        t = torch_()
        o = t.cat([self.net(th[i:i + 1], X[i]) for i in range(len(th))]) if own else self.net(th, X)
        if self.k == 0:
            return ((o[..., 0] - (y if own else y[None])) ** 2).mean(1)
        Y = y if own else y[None].expand(len(th), -1)
        return t.nn.functional.cross_entropy(o.flatten(0, 1), Y.reshape(-1), reduction="none").view(len(th), -1).mean(1)

    def floor(self):
        """Loss of the best constant answer on the inner validation part."""
        y = self.y[1].numpy()
        if self.k == 0:
            return float(np.mean((y - self.y[0].numpy().mean()) ** 2))
        p = np.bincount(self.y[0].numpy(), minlength=self.k) + 1.0
        return float(-np.log(p / p.sum())[y].mean())


# ---- training rules -----------------------------------------------------------------------------------------------------------------------------------------------------------------
class Rule:
    """step size and memory for B copies. ``kind``: sgd | momentum | adamw | program. A program sees, per weight: x0 gradient, x1 running mean of gradients (0.9), x2 root of the running mean of squares (0.99),
    x3 the weight, x4 the previous change / rate; per copy: x5 progress of training 0..1, x6 log of loss against its own running mean, x7 rms of the gradient of the weight's layer."""

    def __init__(self, task, B, kind="adamw", program=None, lr=1e-3, mom=0.9, clip=0.0, decay=0.0):
        t = torch_()
        self.t, self.kind, self.p, self.B, self.task = t, kind, program, B, task
        f = lambda v: t.as_tensor(np.broadcast_to(np.asarray(v, np.float32), (B,)).copy())[:, None]
        self.lr, self.mom, self.clip, self.decay = f(lr), f(mom), f(clip), f(decay)
        self.m1, self.m2, self.d = (t.zeros(B, task.P) for _ in range(3))
        self.n, self.lm = 0, None
        self.table = G.torch_table()
        self.index = t.as_tensor(task.layer)
        self.count = t.bincount(self.index).float()

    def state(self):
        return {"m1": self.m1.clone(), "m2": self.m2.clone(), "d": self.d.clone(), "n": self.n, "lm": None if self.lm is None else self.lm.clone()}

    def restore(self, s):
        self.m1, self.m2, self.d, self.n, self.lm = s["m1"].clone(), s["m2"].clone(), s["d"].clone(), s["n"], None if s["lm"] is None else s["lm"].clone()

    def step(self, th, g, loss, frac, scale=1.0):
        t = self.t
        self.n += 1
        if bool((self.clip > 0).any()):                                                      # the same clipping contract for every kind of rule
            gn = g.norm(dim=1, keepdim=True) + 1e-12
            g = g * t.where(self.clip > 0, t.clamp(self.clip / gn, max=1.0), t.ones_like(gn))
        lr = self.lr * scale
        if self.kind == "sgd":
            d = -g
        elif self.kind == "momentum":
            self.m1 = self.mom * self.m1 + g
            d = -self.m1
        elif self.kind == "adamw":
            self.m1, self.m2 = self.mom * self.m1 + (1 - self.mom) * g, 0.999 * self.m2 + 0.001 * g * g
            d = -(self.m1 / (1 - self.mom ** self.n)) / ((self.m2 / (1 - 0.999 ** self.n)).sqrt() + 1e-8) - self.decay * th
        else:
            self.m1, self.m2 = 0.9 * self.m1 + 0.1 * g, 0.99 * self.m2 + 0.01 * g * g
            m1, m2 = self.m1 / (1 - 0.9 ** self.n), (self.m2 / (1 - 0.99 ** self.n)).sqrt()
            l = loss.detach()[:, None].clamp(1e-6, 1e6).log()
            self.lm = l if self.lm is None else 0.95 * self.lm + 0.05 * l
            lay = t.zeros(self.B, len(self.count)).index_add_(1, self.index, g * g)
            rms = (lay / self.count).sqrt()[:, self.index]
            ps = self.p if isinstance(self.p, list) else None
            f = lambda q, i: G.torch_run(q, [v[i] for v in (g, m1, m2, th, self.d)] + [t.full((th.shape[1],), float(frac)), (l - self.lm)[i].expand(th.shape[1]), rms[i]], self.table)
            if ps is None:
                x = [g, m1, m2, th, self.d, t.full_like(g, float(frac)), (l - self.lm).expand_as(g), rms]
                d = G.torch_run(self.p, x, self.table)
                d = d if t.is_tensor(d) else t.full_like(g, d)
            else:
                d = t.stack([z if t.is_tensor(z) else t.full_like(g[0], z) for z in (f(q, i) for i, q in enumerate(ps))])
            d = t.nan_to_num(d, nan=0.0, posinf=1e3, neginf=-1e3).clamp(-1e3, 1e3)
        self.d = d
        return th + lr * d


def train(task, rule, steps, seed, batch=None, schedule=None, every=0, bound=1e3, th=None, start=0, total=None, order=None, probe=False):
    """Real steps. ``schedule(step) -> factor [B] or number``. Returns (weights, record). record: val [measures, B], cost per copy (multiplications), diagnostics when ``probe``.
    Data order comes from ``order`` (default the seed), so arms with the same seed see the same examples. ``start``: continue from there with the same order."""
    t = torch_()
    B, bs = rule.B, batch or task.batch
    th = task.init(seed, B) if th is None else th
    X, y = task.X[0], task.y[0]
    r = np.random.default_rng(stable_seed("order", task.key, seed if order is None else order) % 2 ** 32)
    seq = [r.integers(0, len(X), bs) for _ in range(start + steps)][start:]
    total = total or start + steps
    cost, vals, diag, dead = 0.0, [], [], t.zeros(B, dtype=t.bool)
    for s, idx in enumerate(seq):
        i = t.as_tensor(idx)
        w = th.detach().requires_grad_(True)
        l = task.loss(w, X[i], y[i])
        g, = t.autograd.grad(l.sum(), w)
        g = t.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
        f = 1.0 if schedule is None else schedule(start + s)
        f = t.as_tensor(np.broadcast_to(np.asarray(f, np.float32), (B,)).copy())[:, None]
        new = rule.step(w.detach(), g, l, (start + s) / total, f)
        cost += 3 * bs * task.flops + (4 if rule.kind != "program" else 8) * task.P
        if every and (s + 1) % every == 0:
            with t.no_grad():
                v = task.loss(new, task.X[1], task.y[1])
                vals.append(t.nan_to_num(v, nan=bound, posinf=bound).clamp(max=bound).numpy())
                if probe:
                    tl = task.loss(new, X[:256], y[:256])
                    diag.append(np.stack([tl.numpy(), v.numpy(), g.norm(dim=1).numpy(), ((new - w).norm(dim=1) / (new.norm(dim=1) + 1e-9)).numpy()], 1))
            cost += (len(task.X[1]) + (256 if probe else 0)) * task.flops
        th = new.clamp(-1e3, 1e3)
    return th, {"val": np.array(vals), "cost": cost, "diag": np.array(diag) if probe else None, "dead": dead}


def test_loss(task, th):
    with torch_().no_grad():
        return torch_().nan_to_num(task.loss(th, task.X[2], task.y[2]), nan=1e3, posinf=1e3).clamp(max=1e3).numpy()


# ---- the laboratory view ----------------------------------------------------------------------------------------------------------------------------------------------------------------
CENTER = {"momentum": 0.05, "adamw": 0.01}


class MLWorld:
    """An unfamiliar training problem as a world: 4 channels (changes since the start of log train loss, log validation loss, log gradient norm, log relative step), 2 controls (step size, momentum).
    Time: 24 blocks of ``K`` real steps; questions run over 36 blocks. The data order of a run comes from its tape, so repeating an experiment gives a slightly different curve, as in reality."""
    K = 3

    def __init__(self, split, index, salt="ml", center=None, source=None, arch=None, width=None, kind=None):
        self.task = Task(split, index, salt, source, arch, width)
        self.key, self.family = ("ml", split, index, salt) + ((width,) if width else ()) + ((kind,) if kind else ()), f"{self.task.source}/{self.task.arch}"
        self.N, self.M, self.T, self.T_long, self.dt = 4, 2, 24, 36, 0.25
        self.kind = kind or ("momentum", "adamw")[index % 2]                                 # two kinds of training process; the learner is not told which
        center = center or CENTER[self.kind]
        self.center, self.fixed, self.chance, self.own, self.p = center, True, True, True, {}
        self.lo = self.hi = np.zeros(4)
        self.size, self.sigma, self.noise = np.array([1.0, 1.0, 1.0, 1.0]), np.array([0.02, 0.02, 0.05, 0.05]), 0.02
        self.unit, self.cost = np.ones(4), 0.0
        self._base = {}

    def base(self, init):
        """Log diagnostics before the first step; every channel is the change since then."""
        if init not in self._base:
            t, a = torch_(), self.task
            w = a.init(init, 1).requires_grad_(True)
            l = a.loss(w, a.X[0][:256], a.y[0][:256])
            g, = t.autograd.grad(l.sum(), w)
            with t.no_grad():
                self._base[init] = np.log(np.array([float(l), float(a.loss(w, a.X[1], a.y[1])), float(g.norm()), self.center * float(g.norm()) / float(w.norm())]) + 1e-6)
        return self._base[init]

    def course(self, U, T, order, init=0, test=False):
        """Real training of B copies under B schedules: channels [B,T+1,4], multiplications of one copy per block, final test loss."""
        t, B = torch_(), len(U)
        lr, kind = self.center * 10 ** (1.25 * U[:, :, 0]), self.kind
        rule = Rule(self.task, B, kind, lr=1.0, mom=0.0)
        th, base, out, mom, cost = self.task.init(init, B), self.base(init), [np.zeros((B, 4))], 0.475 * (1 + U[:, :, 1]), 0.0
        for b in range(T):
            rule.mom = t.as_tensor(mom[:, b].astype(np.float32))[:, None]
            f = lr[:, b] * ((1 - mom[:, b]) if kind == "momentum" else 1.0)                 # the size of a step does not change with the momentum
            th, rec = train(self.task, rule, self.K, 0, schedule=lambda s: f, every=self.K, th=th, start=b * self.K, order=order, probe=True)
            cost += rec["cost"]
            d = np.nan_to_num(rec["diag"][-1], nan=1e3, posinf=1e3)
            out.append(np.clip(np.log(np.clip(d, 1e-6, 1e6)) - base, -5, 5))
        self.cost += cost * B
        return np.stack(out, 1), cost / T, test_loss(self.task, th) if test else None

    def simulate(self, y0, U, T, tape, **_):
        return self.course(U, T, int(tape.integers(1 << 30)))[0]

    def spec(self):
        return {"N": 4, "M": 2, "dt": self.dt, "T": 24, "T_long": 36, "sigma": self.sigma.copy(), "lo": self.lo, "hi": self.hi, "size": self.size.copy(), "fixed": True, "budget": L.BUDGET}


def world(split, index, salt="ml", **kw):
    w = MLWorld(split, index, salt, **kw)
    return w, L.Judge(w, n=10, menu=12)
