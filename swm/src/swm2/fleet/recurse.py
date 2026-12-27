"""Level 3 on the batched engine: editors that train researchers, and editors that train editors.

``Pupils`` are G researchers in training, one row each. A practice step is one meta-gradient on B fresh problems, or (``deep``) one meta-gradient through the editing of a
sub-recipient, which is how a pupil learns to improve researchers. For the editor above, the pupil's gradient is a constant (first order), as in ``nested``.
Editor and recipient are separate arguments; the editor is frozen while it edits. What is drawn depends on (stream, step) only, never on who edits."""
from __future__ import annotations

import dataclasses
import time

import numpy as np
import torch

from ..investigation import sources as S
from . import engine as F


class Curved(torch.autograd.Function):
    """The gradient g of a loss at P as a function of P: hands back H v, the curvature times what arrives, from two more gradients at P +- step x v/|v| (per row). So an editor's lesson
    knows that its pupil's later gradients answer to earlier updates, exactly up to the finite step, without a graph of second order. ``f(P)`` gives the plain gradient per row."""

    @staticmethod
    def forward(ctx, P, g, f, step):
        ctx.P, ctx.f, ctx.step = P.detach(), f, step
        return g.clone()

    @staticmethod
    def backward(ctx, v):
        n = torch.nan_to_num(v).norm(dim=1, keepdim=True)
        u = torch.nan_to_num(v) / n.clamp(min=1e-30)
        h = (ctx.f(ctx.P + ctx.step * u) - ctx.f(ctx.P - ctx.step * u)) / (2 * ctx.step)
        return torch.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0) * n, None, None, None


@dataclasses.dataclass(frozen=True)
class World:
    """Everything about practice that is the same for all arms of an experiment."""
    family: str = "short"
    B: int = 16                      # problems per practice step
    J: int = 0                       # trials before the final training of a network
    keep: float = 0.25
    deep: float = 0.0                # share of practice steps spent on improving researchers
    sub_steps: int = 16              # length of such an edit
    judge_B: int = 32
    edit_J: int = 0
    sub_Q: int = 1                   # recipients per editor and step
    slice: int = 0                   # recipients per editor computed at once, to save memory; the lesson is the same (tested, also where the guard bites). 0: all
    sub_B: int = 0                   # problems per practice step of a recipient; 0 = B
    broad: tuple = ()                # ((length, problems per step), ..): every editing step draws one kind of edit, the same for all rows; empty: always (sub_steps, sub_B). Judged alike in any case
    along: float = 0.0               # weight of the pupil's losses along the edit in the lesson of an editor, see Pupils.grad
    end: float = 1.0                 # weight of the final loss in the lesson of an editor (its value is reported in any case); 0: no graph through the final evaluation
    curved: float = 0.0              # > 0: the lesson of an editor contains the curvature of its pupil's losses (Curved), with this finite step in the norm of a pupil's weights; 0: first order
    guard: tuple = ()                # (limit, push) of engine.Guard for the learning signal; empty: the plain gradient


class Pupils:
    cut, B = None, 1                                                                         # B: how many of these rows one row above averages, as Targets.B; read by the guard only

    def __init__(self, ctl, theta, streams, world, pool, T, sub=None, tag="practice", sees=None):
        """``sub``: list of (Controller, tensor [K, N]) researchers to practise on; the step names the kind for all rows, the stream of a row names which one."""
        self.ctl, self.start, self.streams, self.w, self.pool, self.T, self.sub, self.tag = ctl, theta.detach(), list(streams), world, pool, T, sub, tag
        self.layout, self.G = ctl.layout, theta.shape[0]
        self.lesson = [0]                                                                    # updates of networks that only lessons needed (Curved), known after the way back; ``spent`` has both
        self.targets, self.sees, self.path, self.guard = 0, sees, [], F.Guard(*world.guard) if world.guard else None

    def init(self, which=0):
        return self.start.clone()

    @property
    def spent(self):
        """All updates of small networks so far, lessons included."""
        return self.targets + self.lesson[0]

    def _s(self, *k):
        return [(*s, self.tag, *k) if isinstance(s, tuple) else (s, self.tag, *k) for s in self.streams]

    def is_deep(self, *k):
        return self.w.deep > 0 and S.rng("fleet deep", self.tag, *k).random() < self.w.deep

    def value(self, theta, *k, B=None, deep=None, part=None):
        """Independent loss of what each row constructs, mean over its B problems; differentiable in ``theta``. The kind of step and the horizon are common to all rows."""
        w, who = self.w, self.ctl.bind(theta, self.sees)
        graph = theta.requires_grad
        deep = self.is_deep(*k) if deep is None else deep
        if deep:
            again = F.FAST["again"]
            try:
                return self._improving(who, k, graph, part or range(w.sub_Q))
            finally:
                F.FAST["again"] = again
        out = []
        for j in range(max(1, (B or w.B) // w.B)):                                            # always w.B problems at a time: one shape for the compiler, memory bounded
            e = (*k, j) if j else k
            t = F.Targets(self.pool, self._s(*e), ("shape", self.tag, *e), w.B, w.family, w.keep)
            t.guard = self.guard
            self.targets += t.G * F.updates(t.T)
            out.append(F.research(who, t, w.J, graph).reshape(self.G, -1).mean(1))
        return torch.stack(out).mean(0)

    def _improving(self, who, k, graph, part):
        """What the researchers edited by each row achieve on independent problems, relative to before the edit. ``part``: numbers of the recipients of this step."""
        w = self.w
        c, P = self.sub[int(S.rng("fleet sub kind", self.tag, *k).integers(len(self.sub)))]
        who_ = [(*s, j) for s in self._s(*k) for j in part]
        pick = torch.as_tensor([int(S.rng("fleet sub", *s).integers(len(P))) for s in who_], device=P.device)
        steps, few = w.broad[int(S.rng("fleet broad", self.tag, *k).integers(len(w.broad)))] if w.broad else (w.sub_steps, w.sub_B or w.B)
        p = Pupils(c, P[pick], who_, dataclasses.replace(w, deep=0.0, B=few), self.pool, steps, tag="sub")
        p.lesson, p.B = self.lesson, len(part)                                               # B: the guard on the rules for one recipient counts how many the lesson averages (G15)
        out, _, _ = edit(who, p, steps, w.edit_J, graph)
        usual, p.w = (p.w, p.guard), dataclasses.replace(p.w, B=w.sub_B or w.B)              # judged in the usual portions, whatever the edit had
        with torch.no_grad():
            q0 = p.value(p.start, "after", B=w.judge_B)
        teach = graph and w.end > 0
        F.FAST["again"] = F.FAST["again"] or teach                                           # several graphs are alive at once from here on: keep only the states between chunks (value() resets it)
        if p.guard and len(part) > 1:                                                          # for the networks of the last evaluation only: the edit's own lessons are per recipient, also when
            p.guard = F.Guard(*w.guard, of=len(part))                                        # they are computed again on the way back (Curved)
        with torch.set_grad_enabled(teach):
            r = F.outcome(p.value(out if teach else out.detach(), "after", B=w.judge_B) / q0).reshape(self.G, -1).mean(1)
            r = r if w.end == 1.0 else r.detach() + w.end * (r - r.detach())
        p.w, p.guard = usual                                                                 # its own again: lessons may be computed once more on the way back
        with torch.set_grad_enabled(graph):
            if p.path:
                r = r + w.along * (torch.stack(p.path).mean(0) / q0).reshape(self.G, -1).mean(1)
        self.targets += p.targets                                                            # the edit and both evaluations (R000007/F22)
        return r

    def slope(self, P, *k):
        """Loss of a practice step and its gradient; recipients of an editing step in slices, weighted by their number."""
        Q, n = self.w.sub_Q, self.w.slice
        parts = [range(a, min(a + n, Q)) for a in range(0, Q, n)] if 0 < n < Q and self.is_deep(*k) else [None]
        loss = grad = 0.0
        for part in parts:
            with torch.enable_grad():
                q = P.detach().requires_grad_(True)
                l = self.value(q, *k, part=part)
                g = torch.autograd.grad(l.sum(), q)[0]
            share = len(part) / Q if part is not None else 1.0
            loss, grad = loss + share * l.detach(), grad + share * g
        return loss, grad

    def grad(self, P, t, graph, which=0):
        l, g = self.slope(P, which, t)
        if graph and self.w.curved and P.requires_grad:
            def again(x):
                spent = self.targets
                y = self.slope(x, which, t)[1]
                self.lesson[0] += self.targets - spent
                self.targets = spent
                return y
            x = (g * P).sum(1)
            l = l.detach() + x - x.detach()                                                  # the editor sees these losses: their slope is the gradient itself
            g = Curved.apply(P, g, again, self.w.curved)
        g = F.clip(g)
        if graph and self.w.along and P.requires_grad:
            # The pupil's loss at step t is measured on problems it has not met before and its gradient is known already. <g, P> therefore teaches the editor how its earlier
            # rules changed this loss, without training one more network. Only the gradient is used, the value is zero.
            x = (g.detach() * P).sum(1)
            self.path.append(x - x.detach())
        return l, g

    def judge(self, P):
        return self.value(P, "judge", B=self.w.judge_B)


def edit(who, tr, M, J=0, graph=False, seen=None, h=None):
    """One edit of every row with ``M`` gradient steps in all; experiments of the editor are paid for out of them."""
    h = F.investigate(who, tr, J, graph, seen, h) if J else h
    return F.drive(who, tr, tr.init(1), M - J * F.CHUNK, h, False, 1, graph, seen)


def course(who, tr, T, state=None, stop=None, after=None):
    """A long edit without a graph, chunk by chunk: the same numbers as ``edit(..., J=0)`` (tested), but ``state`` holds everything, so that it can be written to disk and
    continued exactly. ``after(state)`` is called at every chunk boundary. Returns the state; state["P"] is the result."""
    if state is None:
        P = tr.init(1)
        state = dict(a=0, P=P, m=torch.zeros_like(P), v=torch.zeros_like(P), old=None, L=None, l0=None, h=None, loss=[], rules=[])
    d = tr.start.device                                                                      # a state read from disk: histories stay on the CPU, the rest goes to the device
    s = {k: ([y.cpu() for y in x] if isinstance(x, list) else x.to(d) if torch.is_tensor(x) else x) for k, x in state.items()}
    with torch.no_grad():
        while s["a"] < (stop or T):
            f = F.look(s["P"], s["m"], s["v"], s["old"], s["L"], s["l0"], s["a"], T, tr.layout, False, who.early)
            z, s["h"] = who(f, s["h"])
            c, s["old"], x = F.decode(z[..., :F.R.D], tr.layout, T), s["m"], z[..., F.R.D:] if z.shape[-1] > F.R.D else None
            s["mem"] = torch.zeros_like(s["P"]) if x is not None and s.get("mem") is None else s.get("mem")
            s["P"], s["m"], s["v"], s["mem"], s["L"] = F.advance(tr, c, s["P"], s["m"], s["v"], s["a"], min(F.CHUNK, T - s["a"]), False, 1, x, s["mem"])
            s["l0"] = s["L"][:, 0] if s["l0"] is None else s["l0"]
            s["loss"].append(s["L"].cpu())
            s["rules"].append(z.mean(1).cpu())
            s["z"] = z                                                                       # what was written for every tensor, for ``after``
            s["a"] += F.CHUNK
            if after:
                after(s)
    return s


@torch.no_grad()
def evaluate(who, pool, streams, family, sets=4, B=64, J=0, keep=0.25, name="evaluator", seen=None, raw=False, grid=None, bill=None):
    """Independent loss relative to the start [R, sets] on fixed problems named by (name, stream, set); everybody gets T + 16 steps in all.
    ``grid``: [(layers, T)], one set for each; otherwise depth and length of a set are drawn from the family by (name, set).
    ``bill``: a list whose first number grows by the updates made here.
    ``raw``: every single problem [R, sets, B] and which problem it was, so that a verifier can rebuild and cluster everything."""
    out, ids, fast = [], [], F.FAST["on"]
    F.FAST["on"] = False                                                                     # judged on the reference path, in whatever batch size
    try:
        for i in range(len(grid) if grid else sets):
            t = F.Targets(pool, [(name, s, i) for s in streams], (name, i), B, family, keep, dict(F.FAMILY[family], layers=grid[i][:1], T=grid[i][1:]) if grid else None)
            out.append(F.research(who, t, J, graph=False, seen=seen).reshape(len(streams), -1))
            if bill is not None:
                bill[0] += t.G * F.updates(t.T)
            ids.append(t.ix.reshape(len(streams), -1))
    finally:
        F.FAST["on"] = fast
    return (torch.stack(out, 1), torch.stack(ids, 1)) if raw else torch.stack(out, 1).mean(2)


class Clock:
    """Wall and device time of a block, for the cost records."""

    def __enter__(self):
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        self.t = time.time()
        return self

    def __exit__(self, *a):
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        self.s = time.time() - self.t
