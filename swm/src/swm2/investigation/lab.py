"""Real training runs as experiments: many forks side by side, each an independent small network with its own update rule.

A ``Task`` is a public description plus the public data. Everything random about the outside world (initial weights, order of the
minibatches, probe rows) is named by a key made of the task and a stream number, so it cannot depend on how many experiments ran before, on
their order or on who asked. A ``Snap`` is a complete training state for a batch of rows: parameters, both moments, step, horizon, streams,
rules, lineage. ``fork`` copies chosen rows, ``advance`` returns a new state and leaves the old one alone, ``observe`` returns what an
investigator may see. The private rows are not here; see ``scorer.py``.
"""
from __future__ import annotations

import dataclasses
import functools
import math

import numpy as np
import torch

from . import rule as R
from . import sources as S

SEG = 32                                                                                     # steps per unit of the research budget
SUB = 4                                                                                      # loss readings per unit
NT = 8                                                                                       # weight tensors reported (in order of depth)
TF = 9                                                                                       # numbers per reported tensor
ARCH = {"train": ("linear", "mlp1", "mlp2", "resmlp"), "held": ("cnn", "attn", "rnn")}


def fits(arch, kind):
    return {"cnn": kind == "img", "attn": True, "rnn": kind != "tab"}.get(arch, True)


@dataclasses.dataclass(frozen=True)
class Spec:
    """Complete recipe of a task. The recipe is never shown to a policy; ``Task.card`` is."""
    source: str
    target: int = 0
    arch: str = "mlp1"
    width: int = 32
    act: str = "relu"
    norm: str = "std"
    init: float = 1.0
    noise: float = 0.0
    batch: int = 32
    T: int = 128
    seed: int = 0

    @property
    def kind(self):
        """Natural difficulty, or one that was put there on purpose."""
        return "natural" if self.norm == "std" and self.init == 1.0 and self.noise == 0.0 else "diagnostic"


def draw(split, arch, i, salt="v2"):
    """Task ``i`` of a stream. ``split``: data sources, ``arch``: architecture pool."""
    r = S.rng("task", split, arch, i, salt)
    for _ in range(100):
        src = str(r.choice(S.SPLIT[split])) if r.random() > 0.25 else str(r.choice([s for s in S.SPLIT[split] if not s.startswith("tab")]))
        a = str(r.choice(ARCH[arch]))
        if fits(a, S.KIND[src]):
            break
    diag = r.random() < 0.4
    return Spec(src, int(r.integers(0, 6)), a, int(r.choice([16, 24, 32] if a == "attn" else [16, 24, 32, 48])), str(r.choice(["relu", "tanh", "gelu"])), "half" if diag and r.random() < 0.5 else "std",
                float(r.choice([0.3, 1.0, 2.5])) if diag else 1.0, 0.2 if diag and r.random() < 0.3 else 0.0, int(r.choice([16, 32, 64])), 128, int(r.integers(1, 2 ** 31)))


@functools.lru_cache(maxsize=None)
def _patches(side):
    """Pixel numbers of the 3x3 neighbourhood of every second pixel in both directions, [side^2/4, 9]; side^2 = outside."""
    g = -np.ones((side + 2, side + 2), int)
    g[1:-1, 1:-1] = np.arange(side * side).reshape(side, side)
    g[g < 0] = side * side
    return torch.as_tensor(np.stack([g[a:a + side:2, b:b + side:2] for a in range(3) for b in range(3)], -1).reshape(-1, 9).copy())


class Task:
    def __init__(self, spec: Spec, public=None):
        self.spec = spec
        pub = public or S.build(spec.source, spec.target, spec.norm, spec.seed % 97)[0]
        self.kind, self.k, self.dim, self.vocab = pub["kind"], pub["classes"], pub["dim"], pub["vocab"]
        ty = torch.long if self.kind == "seq" else torch.float32
        y = pub["y"].copy()
        if spec.noise:                                                                       # wrong labels in the training rows only
            r = S.rng("noise", spec)
            m = r.random(len(y)) < spec.noise
            y[m] = r.integers(0, self.k, int(m.sum()))
        self.X, self.y = torch.as_tensor(pub["X"], dtype=ty), torch.as_tensor(y)
        self.Xf, self.yf = torch.as_tensor(pub["Xf"][:256], dtype=ty), torch.as_tensor(pub["yf"][:256])
        self.entropy = max(pub["entropy"], 0.2)
        self.probe = torch.as_tensor(S.rng("probe", spec).permutation(len(self.y))[:192].copy())
        self.shapes, self.depth, self.weights = self._shapes()
        self.size = sum(int(np.prod(s)) for s in self.shapes)

    # ---- networks: P is a list of [B, ...] tensors, X is [B, n, ...]
    def _shapes(self):
        a, h, k, d = self.spec.arch, self.spec.width, self.k, self.dim
        s, dep = [], []
        add = lambda shape, q: (s.append(shape), dep.append(q))
        emb = self.kind == "seq"
        if a in ("linear", "mlp1", "mlp2", "resmlp"):
            inp = d
            if emb:
                add((self.vocab, 8), 0.0)
                inp = d * 8
            if a == "linear":
                add((inp, k), 1.0), add((1, k), 1.0)
            elif a == "resmlp":
                add((inp, h), 0.1), add((1, h), 0.1)
                for i in (0.35, 0.65):
                    add((h, h), i), add((1, h), i), add((h, h), i + 0.1)
                add((h, k), 1.0), add((1, k), 1.0)
            else:
                n = int(a[-1])
                for i in range(n):
                    add((inp if i == 0 else h, h), 0.1 + i / (n + 1)), add((1, h), 0.1 + i / (n + 1))
                add((h, k), 1.0), add((1, k), 1.0)
        elif a == "cnn":
            c = max(4, h // 4)
            add((9, c), 0.1), add((1, c), 0.1), add((9 * c, 2 * c), 0.5), add((1, 2 * c), 0.5), add((2 * c * 4, k), 1.0), add((1, k), 1.0)
        elif a == "attn":
            g = 8 if self.kind == "img" else max(1, -(-d // 8))                             # numbers per token: image rows, or groups of up to 8 table columns
            n = d if emb else -(-d // g)
            add((self.vocab, h) if emb else (g, h), 0.0), add((n, h), 0.0)
            add((h, h), 0.3), add((h, h), 0.3), add((h, h), 0.3), add((h, h), 0.4), add((h, 2 * h), 0.6), add((1, 2 * h), 0.6), add((2 * h, h), 0.7), add((h, k), 1.0), add((1, k), 1.0)
        elif a == "rnn":
            add((self.vocab, 12) if emb else (8, 12), 0.0)
            for q in (0.4, 0.5):                                                             # gate and candidate of a minimal gated unit
                add((12, h), q), add((h, h), q), add((1, h), q)
            add((h, k), 1.0), add((1, k), 1.0)
        w = [i for i, q in enumerate(s) if q[0] != 1]
        return s, dep, w

    def init(self, stream):
        r = S.rng("init", self.spec, int(stream))
        P = []
        for i, s in enumerate(self.shapes):
            if i not in self.weights:
                P.append(np.zeros(s, np.float32))
                continue
            fan = 1.0 if self.depth[i] == 0.0 and (self.spec.arch in ("attn", "rnn") or s[0] == self.vocab) else s[0]
            sd = self.spec.init / math.sqrt(fan) * (0.5 if fan == 1.0 else 1.0)
            P.append((r.normal(0, 1, s) * sd).astype(np.float32))
        return P

    def act(self, z):
        return {"relu": torch.relu, "tanh": torch.tanh, "gelu": torch.nn.functional.gelu}[self.spec.act](z)

    def forward(self, P, X):
        a, B, n = self.spec.arch, P[0].shape[0], X.shape[1]
        def ln(z):
            z = z - z.mean(-1, keepdim=True)
            return z / torch.sqrt((z * z).mean(-1, keepdim=True) + 1e-4)

        emb = self.kind == "seq"
        P = list(P)
        look = lambda E, I: torch.gather(E, 1, I.reshape(B, -1, 1).expand(-1, -1, E.shape[2])).reshape(B, n, -1, E.shape[2])
        if a in ("linear", "mlp1", "mlp2", "resmlp"):
            h = X
            if emb:
                h = look(P.pop(0), X).reshape(B, n, -1)
            if a == "linear":
                return h @ P[0] + P[1]
            if a == "resmlp":
                h = h @ P[0] + P[1]
                for i in (2, 5):
                    h = h + self.act(ln(h) @ P[i] + P[i + 1]) @ P[i + 2]
                return ln(h) @ P[8] + P[9]
            while len(P) > 2:
                h = self.act(h @ P.pop(0) + P.pop(0))
            return h @ P[0] + P[1]
        if a == "cnn":
            z, side, c = X.unsqueeze(-1), 8, 1                                              # [B, n, pixels, channels]; a stride-2 convolution is one matrix product over gathered 3x3 patches
            for i in (0, 2):
                ix = _patches(side)
                z = torch.cat([z, torch.zeros(B, n, 1, c)], 2).index_select(2, ix.reshape(-1))
                z = self.act(z.reshape(B, n * len(ix), 9 * c) @ P[i] + P[i + 1])
                c, side = z.shape[-1], side // 2
                z = z.reshape(B, n, side * side, c)
            return z.reshape(B, n, -1) @ P[4] + P[5]
        if a == "attn":
            Lq, h = P[1].shape[1], P[0].shape[-1]
            if emb:
                e = look(P[0], X)
            else:
                g = P[0].shape[1]
                e = torch.nn.functional.pad(X, (0, Lq * g - X.shape[2])).reshape(B, -1, g) @ P[0]
            e = (e.reshape(B, n, Lq, h) + P[1].unsqueeze(1)).reshape(B, n * Lq, h)          # one matrix product per run, not one per example
            z = ln(e)
            q, k, v = ((z @ P[i]).reshape(B * n, Lq, h) for i in (2, 3, 4))
            z = e + torch.bmm(torch.softmax(torch.bmm(q, k.transpose(1, 2)) / math.sqrt(h), -1), v).reshape(B, n * Lq, h) @ P[5]
            z = z + self.act(ln(z) @ P[6] + P[7]) @ P[8]
            z = z.reshape(B, n, Lq, h)
            z = z[:, :, -1] if emb else z.mean(2)
            return ln(z) @ P[9] + P[10]
        if a == "rnn":
            e = look(P[0], X) if emb else (X.reshape(B, n * 8, 8) @ P[0]).reshape(B, n, 8, -1)
            h = torch.zeros(B, n, P[2].shape[-1])
            for t in range(e.shape[2]):
                x = e[:, :, t]
                g = torch.sigmoid(x @ P[1] + h @ P[2] + P[3])
                h = (1 - g) * h + g * torch.tanh(x @ P[4] + h @ P[5] + P[6])
            return h @ P[7] + P[8]
        raise ValueError(a)

    def nll(self, P, X, y):
        lp = torch.log_softmax(self.forward(P, X), -1)
        return -torch.gather(lp, 2, y.unsqueeze(-1)).squeeze(-1).mean(1)

    def ratio(self, nll):
        """log(loss / entropy of the class shares): 0 = knows only the shares."""
        return torch.log(torch.nan_to_num(nll, 1e4, 1e4, 1e4) / self.entropy + 1e-3).clamp(-5.0, 1.5)

    def eval_on(self, P, X, y):
        B = P[0].shape[0]
        with torch.no_grad():
            return self.nll(P, X.unsqueeze(0).expand(B, *X.shape), y.unsqueeze(0).expand(B, -1))

    def batches(self, stream):
        """Row numbers of all minibatches of one stream, [T, batch]. Drawn once per key."""
        c = self.__dict__.setdefault("_bat", {})
        if stream not in c:
            c[stream] = torch.as_tensor(S.rng("batches", self.spec, int(stream)).integers(0, len(self.y), (4 * self.spec.T, self.spec.batch)))
        return c[stream]

    def card(self):
        """What is known about a problem before any training: sizes and class entropy. No name, no architecture label, no recipe."""
        s = self.spec
        return np.array([math.log(self.size) / 10, len(self.weights) / 8, math.log(self.k) / 3, self.entropy / 3, math.log(s.batch) / 5, math.log(len(self.y)) / 8, s.T / 256.0, math.log(self.dim + 1) / 4], np.float32)


@dataclasses.dataclass
class Snap:
    P: list
    m: list
    v: list
    step: torch.Tensor                                                                       # [B]
    init: torch.Tensor                                                                       # [B] stream of the initial weights
    order: torch.Tensor                                                                      # [B] stream of the minibatches
    line: list                                                                               # [B] tuples (rule digest, from, to): how the row came about
    T: int = 128

    @property
    def B(self):
        return len(self.step)


def fresh(task, init, order=None):
    """New runs, one row per initial-weight stream."""
    init = [int(i) for i in np.atleast_1d(init)]
    c = {i: task.init(i) for i in set(init)}
    P = [torch.as_tensor(np.stack([c[i][j] for i in init])) for j in range(len(task.shapes))]
    o = init if order is None else [int(i) for i in np.atleast_1d(order)]
    return Snap(P, [torch.zeros_like(p) for p in P], [torch.zeros_like(p) for p in P], torch.zeros(len(init), dtype=torch.long), torch.tensor(init), torch.tensor(o), [()] * len(init), task.spec.T)


def fork(s: Snap, rows, count=1):
    """Independent copies of the chosen rows, each ``count`` times."""
    ix = torch.as_tensor(np.atleast_1d(rows), dtype=torch.long).repeat_interleave(count)
    if (ix < 0).any() or (ix >= s.B).any():
        raise IndexError("no such row")
    c = lambda L: [p.index_select(0, ix).clone() for p in L]
    return Snap(c(s.P), c(s.m), c(s.v), s.step[ix].clone(), s.init[ix].clone(), s.order[ix].clone(), [s.line[i] for i in ix.tolist()], s.T)


def join(snaps):
    c = lambda f: [torch.cat(q) for q in zip(*[getattr(s, f) for s in snaps])]
    t = lambda f: torch.cat([getattr(s, f) for s in snaps])
    if len({s.T for s in snaps}) != 1:
        raise ValueError("runs with different horizons")
    return Snap(c("P"), c("m"), c("v"), t("step"), t("init"), t("order"), sum([s.line for s in snaps], []), snaps[0].T)


def advance(task, s: Snap, rules, n, update=R.apply):
    """Train every row ``n`` more steps under its own rule. Returns (new state, minibatch losses [B, n]). ``s`` is not changed."""
    rules = torch.as_tensor(rules, dtype=torch.float32).reshape(s.B, -1)
    if int(s.step.max()) + n > s.T:
        raise ValueError("beyond the horizon of the schedule")
    P, m, v, step = [p.clone() for p in s.P], [p.clone() for p in s.m], [p.clone() for p in s.v], s.step.clone()
    idx = torch.stack([task.batches(int(o)) for o in s.order]) if len(set(s.order.tolist())) > 1 else task.batches(int(s.order[0])).unsqueeze(0).expand(s.B, -1, -1)
    c = R.decode(rules, task.depth, [i in task.weights for i in range(len(P))], s.T)
    L, rows = [], torch.arange(s.B)
    for _ in range(n):
        ix = idx[rows, step]
        X, y = task.X[ix], task.y[ix]
        q = [p.detach().requires_grad_(True) for p in P]
        l = task.nll(q, X, y)
        g = torch.autograd.grad(l.sum(), q)
        with torch.no_grad():
            P, m, v = update(c, P, [torch.nan_to_num(x, 0.0, 1e4, -1e4) for x in g], m, v, step)
            P = [p.clamp(-1e3, 1e3) for p in P]
        L.append(l.detach())
        step = step + 1
    a = s.step.tolist()
    line = [q + ((R.digest(rules[i]), a[i], a[i] + n),) for i, q in enumerate(s.line)]
    return Snap(P, m, v, step, s.init.clone(), s.order.clone(), line, s.T), torch.stack(L, 1)


def observe(task, s: Snap, losses=None):
    """What the investigator sees of each row: {curve [B,SUB], level [B,2], tensors [B,NT,TF]}. Uses training and feedback rows only."""
    q = [p.detach().requires_grad_(True) for p in s.P]
    ix = task.probe
    X, y = task.X[ix], task.y[ix]
    h = len(ix) // 2
    B = s.B
    ex = lambda A: A.unsqueeze(0).expand(B, *A.shape)
    ga = torch.autograd.grad(task.nll(q, ex(X[:h]), ex(y[:h])).sum(), q)
    gb = torch.autograd.grad(task.nll(q, ex(X[h:]), ex(y[h:])).sum(), q)
    with torch.no_grad():
        lt, lf = task.ratio(task.eval_on(s.P, X, y)), task.ratio(task.eval_on(s.P, task.Xf, task.yf))
        W = task.weights
        if len(W) > NT:
            W = [W[int(i)] for i in np.linspace(0, len(W) - 1, NT)]
        out = torch.zeros(B, NT, TF)
        rms = lambda x: torch.sqrt((x.flatten(1) ** 2).mean(1) + 1e-20)
        cos = lambda a, b: (a.flatten(1) * b.flatten(1)).sum(1) / (a.flatten(1).norm(dim=1) * b.flatten(1).norm(dim=1) + 1e-12)
        for j, i in enumerate(W):
            a, b, p = torch.nan_to_num(ga[i], 0, 1e4, -1e4), torch.nan_to_num(gb[i], 0, 1e4, -1e4), s.P[i]
            g = (a + b) / 2
            sh = p.shape[1:]
            out[:, j] = torch.stack([torch.ones(B), torch.full((B,), float(task.depth[i])), torch.full((B,), math.log(sh[0]) / 5), torch.full((B,), math.log(int(np.prod(sh[1:]))) / 5),
                                     torch.log(rms(p) + 1e-6) / 4, torch.log(rms(g) + 1e-9) / 8, cos(a, b), cos(s.m[i], g), torch.log(rms(g) / (g.abs().flatten(1).mean(1) + 1e-12) + 1e-6)], 1)
        cur = torch.zeros(B, SUB) if losses is None else task.ratio(losses.reshape(B, SUB, -1).mean(2))
        return {"curve": cur, "level": torch.stack([lt, lf], 1), "tensors": torch.nan_to_num(out, 0.0, 3.0, -3.0).clamp(-3, 3)}
