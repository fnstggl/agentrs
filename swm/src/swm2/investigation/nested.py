"""Three nested learning processes with one mechanism.

Level 1  TargetLearner: a network that learns an unfamiliar problem.
Level 2  Researcher:    runs short training experiments on a target (``investigate``), builds a stateful learning algorithm from what it saw (``construct``);
                        the algorithm trains a fresh target. Learning signal: independent loss of that fresh target.
Level 3  Improver:      does the same to a researcher (``modify``): experiments on copies, then steers the researcher's own learning. Learning signal: independent
                        research performance of the modified researcher. An improver is a researcher, so it can be the recipient too.

All learned objects are ``Researcher`` networks (22k numbers at width 48). What is fixed and not learned: the expression of the update (rule.py), practice problems,
budgets, evaluation. ``ModelGenerator`` (investigator.Investigator) is a second, different kind of researcher: it writes the weights of specialists.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from . import child as CH
from . import episodes as E
from . import investigator as I
from . import rule as R
from . import sources as S

CHUNK, NF = 8, 13


@functools.lru_cache(maxsize=4)
def bank(split="train"):
    return E.Bank(split)


# ------------------------------------------------------------------ weights of a network as one vector, the update rule per tensor
class Layout:
    """Which numbers of the vector [B, N] belong to which tensor. ``dep`` position in the network, ``isw`` weight (not bias)."""

    def __init__(self, shapes, dep, isw):
        self.shapes, self.n = [tuple(x) for x in shapes], len(shapes)
        self.size = [int(np.prod(x)) for x in self.shapes]
        self.seg = torch.repeat_interleave(torch.arange(self.n), torch.tensor(self.size))
        self.count = torch.tensor(self.size, dtype=torch.float32)
        self.dep, self.isw = torch.tensor([float(x) for x in dep]), torch.tensor([1.0 if x else 0.0 for x in isw])
        self.wide = self.isw[self.seg]

    def join(self, P):
        return torch.cat([p.reshape(p.shape[0], -1) for p in P], 1)

    def split(self, x):
        return [t.reshape(x.shape[0], *k) for t, k in zip(x.split(self.size, 1), self.shapes)]

    def mean(self, x):
        return torch.zeros(x.shape[0], self.n, dtype=x.dtype).index_add(1, self.seg, x) / self.count

    def spread(self, c):
        return c.index_select(1, self.seg)


def decode(z, lay, T):
    """rule.decode for all tensors at once: z [B, n, 12] -> coefficients [B, n]."""
    z = R.hold(z, -1.25, 1.25)
    u = (z + 1) / 2
    p = 0.5 * R.hold(u[..., 3])
    lr = -6.0 + 2.6 * z[..., 0] + (0.5 - p) * 7.6 + 1.5 * z[..., 7] * (2 * lay.dep - 1) + z[..., 8] * (1 - lay.isw)
    return {"lr": lr, "b1": 1 - torch.exp(-4.0 * R.hold(u[..., 1], 0.0, 2.0)), "b2": 1 - torch.exp(-2.0 - 5.0 * u[..., 2]), "p": p, "s": R.hold(u[..., 4]), "nu": 0.5 * R.hold(u[..., 5]), "q": R.hold(u[..., 6]),
            "wd": torch.exp(-9.0 + 7.0 * u[..., 9]) * lay.isw, "w": 1 + 0.25 * T * R.hold(u[..., 10]), "c": 2.0 * R.hold(u[..., 11]), "T": T}


def step(c, lay, P, g, m, v, t):
    """rule.apply on vectors, out of place (tests: equal to the version per tensor)."""
    sp = lay.spread
    if "wide" not in c:
        c["wide"] = {k: sp(c[k]) for k in ("b1", "b2", "p", "s", "nu", "wd")}
    w = c["wide"]
    cool = max(1 - t / c["T"], 1e-3) ** c["c"]
    rate = torch.exp(c["lr"]) * torch.minimum((t + 1) / c["w"], torch.ones_like(c["w"])) * cool
    m = w["b1"] * m + (1 - w["b1"]) * g
    v = w["b2"] * v + (1 - w["b2"]) * g * g
    vh = v / sp(1 - c["b2"] ** (t + 1)) + 1e-12
    den = torch.exp(w["p"] * (w["s"] * torch.log(vh) + (1 - w["s"]) * sp(torch.log(lay.mean(vh)))))
    u = ((1 - w["nu"]) * m / sp(1 - c["b1"] ** (t + 1)) + w["nu"] * g) / (den + 1e-8)
    size = torch.exp(c["q"] * lay.isw * 0.5 * torch.log(lay.mean(P * P) * 10 + 1e-3))
    return P - sp(rate * size) * u - sp(rate) * w["wd"] * P, m, v


# ------------------------------------------------------------------ what every training run shows
def look(P, m, v, old, L, l0, t, T, lay, probe):
    """Features [B, tensors, NF] of a stretch of training: sizes, agreement of gradients, change of the loss. L [B, steps] or None at the start."""
    B, n = P.shape[0], lay.n
    one = torch.ones(B, n, dtype=P.dtype)
    f = [one * (t / T), one * (math.log(T) / 6), one * lay.isw, one * lay.dep, one * torch.log(lay.count) / 12, one * float(probe)]
    if L is None:
        return torch.stack(f + [one * 0] * (NF - 6), -1)
    con = lambda x: x[:, None].expand(B, n)
    h = max(1, L.shape[1] // 2)
    a, b = L[:, :h].mean(1), L[:, -h:].mean(1)
    gm, gv, w = (lay.mean(m * m) + 1e-16).sqrt(), (lay.mean(v) + 1e-16).sqrt(), (lay.mean(P * P) + 1e-16).sqrt()
    agree = one * 0 if old is None else lay.mean(m * old) / (gm * (lay.mean(old * old) + 1e-16).sqrt() + 1e-12)
    f += [con(((b - a) / (a.abs() + 1e-3)).clamp(-1, 1) * 5), con(((b - l0) / (l0.abs() + 1e-3)).clamp(-2, 2)), torch.log(gm / gv).clamp(-6, 3), (torch.log(gv) / 5).clamp(-3, 3), (torch.log(w + 1e-3) / 3).clamp(-3, 3), agree, one]
    return torch.stack(f, -1)


KEPT = 5


def reading(k, n):
    """Losses on kept-out learning rows so far, [B] each -> features: since the start, since the last look, above the best so far, level, present."""
    r = lambda a, b, c: ((a - b) / (b.abs() + 1e-3)).clamp(-c, c)
    best = torch.stack(k).min(0).values
    f = torch.stack([r(k[-1], k[0], 2), r(k[-1], k[-2], 1) * 5 if len(k) > 1 else k[-1] * 0, r(k[-1], best, 1) * 5, k[-1].clamp(max=5) / 2, k[-1] * 0 + 1], -1)
    return torch.nan_to_num(f, nan=5.0)[:, None].expand(-1, n, -1)


class Researcher(nn.Module):
    """Recurrent controller, one state per weight tensor of the network it trains, coupled through their mean. Reads ``look``, writes 12 numbers of the update rule."""

    def __init__(self, width=48, lr=1e-3, sight=0):
        super().__init__()
        self.cfg, self.nf = dict(width=width, lr=lr, sight=sight), NF + sight                 # ``sight`` = KEPT: reads the loss on kept-out learning rows as well
        self.enc = nn.Sequential(nn.Linear(NF + sight, width), nn.Tanh())
        self.cell = nn.GRUCell(2 * width, width)
        self.out = nn.Linear(width, R.D)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("base", R.inverse(lr=lr, wd=1e-4))

    def forward(self, f, h=None):
        B, n = f.shape[:2]
        f = f[..., :self.nf] if f.shape[-1] >= self.nf else torch.cat([f, f.new_zeros(B, n, self.nf - f.shape[-1])], -1)
        e = self.enc(f)
        h = self.cell(torch.cat([e, e.mean(1, keepdim=True).expand_as(e)], -1).reshape(B * n, -1), h)
        return R.hold(self.base + self.out(h).reshape(B, n, -1), -1.25, 1.25), h


class Fixed:
    """A learning rule that looks at nothing."""

    def __init__(self, rule):
        self.rule = torch.as_tensor(rule, dtype=torch.float32)

    def __call__(self, f, h=None):
        return self.rule[None, None].expand(*f.shape[:2], -1), h


def names(m):
    return [k for k, _ in m.named_parameters()]


def digest(m):
    return hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in m.state_dict().values())).hexdigest()[:16]


def clone(m):
    c = type(m)(**m.cfg)
    c.load_state_dict(copy.deepcopy(m.state_dict()))
    return c


# ------------------------------------------------------------------ level 1: networks that learn
FAMILY = {"practice": dict(split="train", part=0, fams=E.TRAIN_FAM, n=(32, 64), layers=(1, 2), hidden=(12, 24), T=(16, 24, 32), scale=1.2),
          "unseen": dict(split="held", part="all", fams=E.HELD_FAM, n=(48, 128), layers=(1, 2, 3), hidden=(16, 40), T=(24, 48), scale=1.6)}


class Targets:
    """``B`` small networks side by side, each with a problem of its own. Tensors carry random hidden scales, so no single step size fits all."""

    def __init__(self, key, B=8, kind="practice", keep=0.0):
        """``keep``: share of the learning rows that no gradient ever sees; their loss can be read (``kept``) and decides which checkpoint is returned."""
        c, r = FAMILY[kind], S.rng("targets", kind, *key)
        self.n, self.lay, self.hid = int(r.choice(c["n"])), int(r.choice(c["layers"])), int(r.choice(c["hidden"]))
        it = E.items(("targets", kind, *key), B, self.n, 64, 0.5, bank(c["split"]), c["part"], c["fams"])
        self.ep, self.overlap = I.tensors(E.pack(it, self.n)), E.overlap(it, self.n)         # the second one is read by the evaluator only
        self.T, self.mask, self.B = int(r.choice(c["T"])), I.classes(self.ep), B
        self.sc = torch.as_tensor(np.exp(r.uniform(-c["scale"], c["scale"], (2 * (self.lay + 1), B, 1, 1))), dtype=torch.float32)
        mb = min(self.n, int(r.choice([16, 32])))
        self.rows = torch.as_tensor(np.stack([r.permuted(np.tile(np.arange(self.n), (B, 1)), axis=1)[:, :mb] for _ in range(80)]))
        self.seed, self.ar = int(r.integers(1 << 30)), torch.arange(B)[:, None]
        self.cut = self.n - int(round(keep * self.n)) if keep else None
        if keep:
            self.rows = torch.as_tensor(np.stack([r.permuted(np.tile(np.arange(self.cut), (B, 1)), axis=1)[:, :min(mb, self.cut)] for _ in range(80)]))
        k = 2 * (self.lay + 1)
        self.layout = Layout(CH.shapes(E.D, self.hid, E.C, self.lay), [2 * (i // 2) / max(1, k - 2) for i in range(k)], [i % 2 == 0 for i in range(k)])
        self.wsc = self.layout.spread(self.sc[..., 0, 0].T)

    def init(self, which=0):
        """Initial weights; ``which`` 0 = the copy that is experimented on, 1.. = fresh networks."""
        P = CH.random_init(E.D, self.hid, E.C, self.B, torch.Generator().manual_seed(self.seed + 7919 * which), self.lay)
        return self.layout.join(P) / self.wsc

    def _f(self, P, X, y):
        return CH.nll(self.layout.split(P * self.wsc), X, y, self.mask)

    def grad(self, P, t, graph, which=0):
        ix = self.rows[(t + 37 * which) % 80]
        q = P if graph and P.requires_grad else P.detach().requires_grad_(True)
        l = self._f(q, self.ep["X"][self.ar, ix], self.ep["y"][self.ar, ix])
        return l, torch.autograd.grad(l.sum(), q, create_graph=graph)[0]

    def judge(self, P):
        return self._f(P, self.ep["Xq"], self.ep["yq"])

    def kept(self, P):
        return self._f(P, self.ep["X"][:, self.cut:], self.ep["y"][:, self.cut:])


# ------------------------------------------------------------------ level 2 and 3: researchers that learn
class Pupil:
    """A researcher as something that can itself be trained: its loss is its own research performance on practice problems. Same interface as ``Targets``.

    ``deep``: share of steps in which the pupil practises on researchers instead of networks, i.e. learns to improve researchers."""

    def __init__(self, who, stream, T, deep=0.0, pool=(), B=8, how=None, keep=0.0):
        self.keep = keep
        self.how = how or {}                                                                 # how this pupil investigates (arms: no trials, blind, random trials)
        self.net, self.stream, self.T, self.B, self.deep, self.pool, self.b = who, stream, T, 1, deep, pool, B
        self.layout = of(who)

    def init(self, which=0):
        return pack(self.net)

    def value(self, P, key):
        """Independent loss reached by what this pupil constructs, on the problems named ``key``. Differentiable in P."""
        who = functools.partial(torch.func.functional_call, self.net, {k: p[0] for k, p in zip(names(self.net), self.layout.split(P))})
        f = lambda x, h=None: who(args=(x, h))
        if self.deep and S.rng("deep", *key).random() < self.deep:
            r = S.rng("deep pupil", *key)
            q = self.pool[int(r.integers(len(self.pool)))]
            return research(f, Pupil(q, ("sub", *key), 16, B=self.b, keep=self.keep), J=1)
        how, t = {k: (x(key) if k == "probes" else x) for k, x in self.how.items()}, Targets(key, self.b, keep=self.keep)
        return research(f, t, T=share(t, how.get("J", 2)), **how)

    def grad(self, P, t, graph, which=0):
        q = P.detach().requires_grad_(True)                                                  # first order: the pupil's gradient is a constant for its improver
        l = self.value(q, (*self.stream, which, t))
        return l.detach()[None], clip(torch.autograd.grad(l, q)[0])

    def judge(self, P):
        return torch.stack([self.value(P, ("judge", *self.stream, j)) for j in range(2)]).mean()[None]


class Maker:
    """The second kind of researcher in training: an ``Investigator`` that writes specialists' weights."""

    def __init__(self, net, stream, T, B=16):
        self.net, self.stream, self.T, self.B, self.b = clone(net), stream, T, 1, B           # a work copy: ``grad`` writes into it
        self.start, self.layout = pack(net), of(net)                                          # every experiment and the final training begin here (R000005/F14)

    def init(self, which=0):
        return self.start.clone()

    def grad(self, P, t, graph, which=0):
        r = S.rng("maker", *self.stream, which, t)
        n, T = int(r.choice((8, 16, 32, 64))), int(r.choice((0, 0, 4)))
        ep = I.tensors(E.batch(("maker", *self.stream, which, t), self.b, n, 64, 0.5, bank(), 0))
        unpack(self.net, P)
        W, w, z = self.net(ep)
        l = I.mixture(I.logp(I.study(W, z, ep, T, self.net.K), ep["Xq"], ep, self.net.K), w, ep["yq"]).mean()
        return l.detach()[None], clip(torch.cat([g.reshape(-1) for g in torch.autograd.grad(l, list(self.net.parameters()), allow_unused=True, materialize_grads=True)])[None])


def of(net):
    k = list(net.parameters())
    return Layout([p.shape for p in k], [i / max(1, len(k) - 1) for i in range(len(k))], [p.dim() > 1 for p in k])


def pack(net):
    return torch.cat([p.detach().reshape(-1) for p in net.parameters()])[None].clone()


@torch.no_grad()
def unpack(net, P):
    for p, q in zip(net.parameters(), P[0].split([p.numel() for p in net.parameters()])):
        p.copy_(q.reshape(p.shape))
    return net


def clip(g, c=1.0):
    n = float(g.norm())
    return torch.nan_to_num(g) * (min(1.0, c / (n + 1e-12)) if math.isfinite(n) else 0.0)


# ------------------------------------------------------------------ the one mechanism
def drive(who, tr, P, T, h=None, probe=False, which=0, graph=False, seen=None, start=None, T0=None):
    """Train ``tr`` from P for ``T`` steps under ``who``. Returns (P, state, record). ``graph``: keep everything needed to learn from the outcome.
    ``seen``: what replaces the observation (controls)."""
    m, v = torch.zeros_like(P), torch.zeros_like(P)
    old, L, l0, rec = None, None, None, {"loss": [], "rules": []}
    K, points = [] if getattr(tr, "cut", None) else None, []
    for a in range(0, T, CHUNK):
        with torch.set_grad_enabled(graph):
            f = look(P, m, v, old, L, l0, a, T0 or T, tr.layout, probe)
            if K is not None:
                K.append(tr.kept(P))
                points.append(P)
                f = torch.cat([f, reading(K, tr.layout.n)], -1)
            f = f if seen is None else seen(f)
            z, h = who(f, h)
            old, c, L = m, decode(z, tr.layout, T0 or T), []
        rec["rules"].append(z.detach().mean(1))
        for t in range(a, min(a + CHUNK, T)):
            with torch.enable_grad():
                l, G = tr.grad(P, t, graph, which)
            with torch.set_grad_enabled(graph):
                P, m, v = step(c, tr.layout, P, G, m, v, t)
            L.append(l if graph else l.detach())
        L = torch.stack(L, 1)
        l0 = L[:, 0] if l0 is None else l0
        rec["loss"].append(L.detach())
    if K is not None:                                                                        # the checkpoint with the lowest loss on the kept-out rows is the result
        with torch.set_grad_enabled(graph):
            K.append(tr.kept(P))
        points.append(P)
        i = torch.nan_to_num(torch.stack(K).detach(), nan=9e9).argmin(0)
        rec["kept"], rec["chosen"] = K, i
        P = torch.stack(points)[i, torch.arange(P.shape[0])]
    rec["loss"], rec["end"] = torch.cat(rec["loss"], 1), (points[-1] if points else P, m, v, L)
    return P, h, rec


def investigate(who, tr, J=2, graph=False, seen=None, probes=None, h=None):
    """J short experiments of 8 steps on copies of the target; every experiment starts from the same weights and is chosen in view of the earlier ones.
    ``probes``: rules that replace the chosen ones (controls: fixed or random experiments); the researcher still observes the outcome."""
    trace = []
    for j in range(J):
        if probes is None:
            _, h, rec = drive(who, tr, tr.init(0), CHUNK, h, True, 0, graph, seen)
            _, h = _read(who, tr, rec, h, graph, seen)
        else:
            with torch.set_grad_enabled(graph):
                f = look(tr.init(0), None, None, None, None, None, 0, CHUNK, tr.layout, True)
                _, h = who(f if seen is None else seen(f), h)
            _, _, rec = drive(Fixed(probes[j]) if not callable(probes[j]) else probes[j], tr, tr.init(0), CHUNK, None, True, 0, graph)
            _, h = _read(who, tr, rec, h, graph, seen)
        trace.append(rec)
    return h, trace


def _read(who, tr, rec, h, graph, seen):
    """The outcome of an experiment is looked at once more after its last step."""
    with torch.set_grad_enabled(graph):
        P, m, v, L = rec["end"]
        f = look(P, m, v, None, L, L[:, 0], CHUNK, CHUNK, tr.layout, True)
        if "kept" in rec:
            f = torch.cat([f, reading(rec["kept"], tr.layout.n)], -1)
        return who(f if seen is None else seen(f), h)


WORST = 20.0


def outcome(r):
    """A diverged run counts, but only so much: logarithmic above twice the starting loss, at most as ``WORST`` times it; a run that ended without a number is the worst."""
    r = torch.nan_to_num(r, nan=WORST, posinf=WORST).clamp(max=WORST)
    return torch.where(r > 2, 2 + torch.log(r.clamp(min=2) / 2), r)


def share(t, J):
    """Every researcher has T + 16 steps per target, in practice and when judged; what its J trials do not use goes into the final training (R000005/F16)."""
    return t.T + 2 * CHUNK - J * CHUNK


def research(who, tr, J=2, T=None, graph=True, fresh=1, each=False, **kw):
    """Whole of level 2 on one target: experiments on copies, then the constructed algorithm trains a FRESH target; returns its independent loss relative to the start.
    Differentiable in the researcher, through the experiments too: a probe is good if it leads to a better algorithm."""
    h, _ = investigate(who, tr, J, graph, **kw) if J else (None, None)
    P = tr.init(fresh)
    with torch.no_grad():
        q0 = tr.judge(P)
    if graph and isinstance(tr, Targets):
        P = P.requires_grad_(True)
    P, _, _ = drive(who, tr, P, T or tr.T, h, False, fresh, graph, kw.get("seen"))
    with torch.set_grad_enabled(graph):
        r = outcome(tr.judge(P) / q0)
        return r if each else r.mean()


# ------------------------------------------------------------------ editor and edited are separate arguments
def trainee(recipient, stream, M, **kw):
    return Maker(recipient, stream, M) if isinstance(recipient, I.Investigator) else Pupil(recipient, stream, M, **kw)


def modify(editor, recipient, stream, M, J=1, memory=None, seen=None, **kw):
    """One edit: a changed COPY of ``recipient``. The budget is ``M`` gradient steps in all; an editor that experiments pays for its experiments out of it.
    editor: a Researcher (frozen while it edits) or Fixed. Returns (descendant, state of the editor afterwards, record)."""
    t0, new = time.process_time(), clone(recipient)
    tr = trainee(new, stream, M, **kw)
    who = editor if isinstance(editor, Fixed) else (lambda f, h=None: editor(f, h))
    h, tries, T = memory, [], M
    if not isinstance(editor, Fixed) and J:
        h, tries = investigate(who, tr, J, False, seen, h=h)
        T = M - J * CHUNK
    P, h, rec = drive(who, tr, tr.init(1), T, h, False, 1, False, seen)
    unpack(new, P)
    return new, h, {"loss": np.round(rec["loss"][0].numpy(), 4).tolist(), "rules": [np.round(r[0].numpy(), 3).tolist() for r in rec["rules"]][:: max(1, len(rec["rules"]) // 6)],
                    "tries": [round(float(x["loss"][0, -3:].mean()), 4) for x in tries], "steps": T + len(tries) * CHUNK, "cpu_s": round(time.process_time() - t0, 1), "identity": digest(new) == digest(recipient)}


def select(rules, recipient, stream, M, **kw):
    """Search without learning: an eighth of the budget for each proposed rule on a copy, the rest with the one whose practice loss was lowest. Same total."""
    k, res = M // 8, []
    for z in rules:
        _, _, r = modify(Fixed(z), recipient, (*stream, "try"), k, **kw)
        res.append((float(np.mean(r["loss"][-max(1, k // 2):])), r["cpu_s"]))
    best = int(np.argmin([x[0] if math.isfinite(x[0]) else 9e9 for x in res]))
    new, h, rec = modify(Fixed(rules[best]), recipient, stream, M - k * len(rules), **kw)
    return new, h, dict(rec, tries=[round(x[0], 4) for x in res], steps=M, cpu_s=round(rec["cpu_s"] + sum(x[1] for x in res), 1), chosen=best)


class IndependentEvaluator:
    """Fixed unseen problems. Researchers go in, losses come out; nothing here is passed to any learned part. ``digest`` = procedure:targets; the
    first part must agree between lineages, the second must not (each lineage has targets of its own)."""

    def __init__(self, salt, count=10, B=12, keep=0.0):
        from . import exam as X
        self.salt = salt
        self.new = [Targets(("evaluator", salt, i), B, "unseen", keep) for i in range(count)]
        self.near = [Targets(("evaluator", salt, i), B, "practice", keep) for i in range(count // 2)]
        self.exams = {k: X.Exam(k, 96, salt=700 + salt) for k in ("tables", "mech")}
        src = b"".join(open(os.path.join(os.path.dirname(__file__), f), "rb").read() for f in ("nested.py", "exam.py", "episodes.py", "child.py", "rule.py", "sources.py"))
        self.digest = hashlib.sha256(src + repr((count, B) + ((keep,) if keep else ())).encode()).hexdigest()[:16] + ":" + hashlib.sha256(repr(salt).encode()).hexdigest()[:8]

    def seen(self):
        """How much of the judging is new: per set of problems and, for the examinations, per kind (R000006/F19)."""
        groups = {"unseen": [o for t in self.new for o in t.overlap], "near": [o for t in self.near for o in t.overlap], **{k: x.overlap for k, x in self.exams.items()}}
        return {k: {"problems": len(v), "only_repeats": sum(o["novel"] == 0 for o in v), "fewest_distinct": min(o["distinct"] for o in v), "under_16_distinct": sum(o["distinct"] < 16 for o in v), "sources": len({o["source"] for o in v})} for k, v in groups.items()}

    @staticmethod
    def score(r, t):
        """Mean over the problems with at least one new judging row; the others are reported apart by ``seen``."""
        ok = torch.tensor([o["novel"] > 0 for o in t.overlap])
        return r[ok].mean() if ok.any() else r.new_tensor(float("nan"))

    @torch.no_grad()
    def measure(self, who, J=2, sets=("unseen", "near"), **how):
        """Independent loss relative to the start on fresh networks with unseen problems, one number per set of 12. Everybody gets T + 16 steps in all;
        a researcher pays for its trials out of them."""
        J = 0 if isinstance(who, Fixed) else J
        pr = how.pop("probes", None)
        one = lambda t, i: float(self.score(research(who, t, J, share(t, J), graph=False, each=True, **how, **({"probes": pr((self.salt, i))} if pr and J else {})), t))
        return {k: [round(one(t, i), 5) for i, t in enumerate({"unseen": self.new, "near": self.near}[k])] for k in sets}

    def measure_maker(self, net):
        from . import meta as M
        return {k: [round(float(x), 5) for x in np.mean([M.grades(ex, n, M.adapt(net, ex.public(n), (0,)))[0][0] for n in (16, 64)], 0)] for k, ex in self.exams.items()}

    def measure_researcher(self, r):
        return self.measure_maker(r) if isinstance(r, I.Investigator) else self.measure(r)
