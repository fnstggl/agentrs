"""Backward scaffolding for experiment choice.

Problem (ledger F4): the value of a preparing experiment is the value of what a *competent* chooser does afterwards. Trained forward, the chooser meets few prepared states, stays
incompetent in them, and preparation keeps looking worthless. Here the last decision is trained first, from states that random preparations of every action type produce; its
result is then the reward of the decision before it, and so on. No privileged information is used, only the order and the balance of the learner's own practice.
"""
from __future__ import annotations

import numpy as np
import torch

from . import diagnostics as D
from .diagnostics import Selector, T, _choose, _fit, _pick, _right


def kinds(env, A):
    """Public action type of every option [n]: which one-hot part is set (all options of SCAN/READ are types of their own)."""
    if isinstance(env, D.ScanRead):
        return np.arange(A.shape[1])
    f = A[0, :, :-1]
    return np.where(f.max(-1) > 0.5, f.argmax(-1), f.shape[-1])


def balanced(env, A, r):
    """A random option: first the type, then the option, so rare types are practised as often as common ones."""
    k = kinds(env, A)
    u = np.unique(k)
    t = u[r.integers(0, len(u), len(A))]
    s = r.random(A.shape[:2]) - 10.0 * (k[None] != t[:, None])
    return s.argmax(1)


def train(env, m, seed, steps=2000, B=256, batches=60, balance=True, order="backward", passes=2, sel=None):
    """``balance`` and ``order`` can be switched off separately, to find out which of the two matters."""
    r = np.random.default_rng([seed, 47])
    sel = sel or Selector(m.H, env.na, env.steps, seed)
    explore = (lambda A: balanced(env, A, r)) if balance else (lambda A: r.integers(0, A.shape[1], len(A)))
    seq = list(range(env.steps))[::-1] if order == "backward" else list(range(env.steps))
    D_ = {k: [] for k in range(env.steps)}
    for q in range(passes):
        for k in seq:                                                                        # k experiments done, decide number k + 1
            D_[k] = []
            for i in range(batches * 2):
                w, h = env.draw(r, B), m.start(B)
                with torch.no_grad():
                    for j in range(k):
                        A = env.options(r, B)
                        a = _pick(A, explore(A) if (q == 0 or i % 2) else _choose(sel, h, A, env.steps - j, r, 0.2))
                        h, _ = m.update(h, T(a), T(env.step(r, w, a)))
                    A = env.options(r, B)
                    a = _pick(A, np.where(r.random(B) < 0.5, explore(A), _choose(sel, h, A, env.steps - k, r)) if q else explore(A))
                    g, _ = m.update(h, T(a), T(env.step(r, w, a)))
                    for j in range(k + 1, env.steps):
                        A2 = env.options(r, B)
                        b = _pick(A2, _choose(sel, g, A2, env.steps - j, r))
                        g, _ = m.update(g, T(b), T(env.step(r, w, b)))
                D_[k].append((env.steps - k, h, T(a), T(_right(m, g, w["y"]) - _right(m, h, w["y"]))))
            use = [x for v in D_.values() for x in v]                                         # keep practising the other decisions so they are not forgotten

            def loss():
                left, h, a, v = use[int(r.integers(len(use)))]
                return ((sel(h, a[:, None], left)[:, 0] - v) ** 2).mean()

            _fit(sel, loss, steps)
    return sel


def belief(env, seed, steps=3000, balance=True, B=192):
    """Belief trained on independent random experiments; ``balance``: every type of experiment equally often instead of every option."""
    r = np.random.default_rng([seed, 48])
    m = D.Seq(env.na, env.no, 1, 48, seed=seed)

    def loss():
        w, h, l = env.draw(r, B), m.start(B), 0.0
        y = T(w["y"])
        for _ in range(env.steps):
            A = env.options(r, B)
            a = _pick(A, balanced(env, A, r) if balance else r.integers(0, A.shape[1], B))
            h, lp = m.update(h, T(a), T(env.step(r, w, a)))
            l = l + 0.1 * lp + torch.nn.functional.softplus(-y * m.answer(h, D._q0(B))[:, 0]).mean()
        return l / env.steps

    return _fit(m, loss, steps)


def after_scan(env, m, seed, n=4000):
    """Controlled replacement: the right preparation, then the probe exactly at the hidden place. What could the belief do with perfect choices?"""
    r = np.random.default_rng([seed, 49])
    w, h = env.draw(r, n), m.start(n)
    with torch.no_grad():
        for k in range(env.steps):
            a = np.zeros((n, env.na))
            if k == env.steps - 1:
                a[:, -1] = w["c"]
            elif k == 0:
                a[:, 0] = 1.0
            else:
                a[:, 1], a[:, -1] = 1.0, np.clip(w["c"] + 0.1 * r.normal(size=n), -1, 1)
            h, _ = m.update(h, T(a), T(env.step(r, w, a)))
        g = m.answer(h, D._q0(n))[:, 0].numpy()
    return float((np.sign(g) == w["y"]).mean())


def experiment(env_name, seed=0, belief_steps=3000):
    """Which part of the failing recipe was the limit? Belief {all options alike, all types alike} x chooser {old recipe, more kept branches, + balanced, + backward}."""
    env, out = D.ENVS[env_name](seed), {}
    for bal in (False, True):
        m = belief(env, seed, belief_steps, bal)
        c = {"perfect_choices": after_scan(env, m, seed), "random": D.run_policy(env, m, None, seed), "immediate": D.run_policy(env, m, D.train_policy(env, m, "immediate", seed, rounds=4), seed),
             "old_recipe": D.run_policy(env, m, D.train_policy(env, m, "learned", seed), seed), "forward": D.run_policy(env, m, train(env, m, seed, order="forward", balance=False), seed),
             "backward_balanced": D.run_policy(env, m, train(env, m, seed), seed)}
        out["belief_balanced" if bal else "belief_unbalanced"] = c
    return out


class Pointing(torch.nn.Module):
    """Chooser that can compare an option with what the belief says. From the belief it reads several points in the space of experiments; an option is described by its distances to these
    points on several learned scales. A plain network has to build such a sharp comparison out of sums of the two, which takes many units."""

    def __init__(self, H, na, steps, seed=0, W=64, J=8):
        super().__init__()
        torch.manual_seed(seed + 1000)
        self.steps, self.J, self.na = steps, J, na
        self.point = torch.nn.Linear(H, J * na)
        self.scale = torch.nn.Parameter(torch.linspace(-3.0, 0.0, J)[:, None].repeat(1, na))
        self.f = torch.nn.Sequential(torch.nn.Linear(H + na + steps + 2 * J, W), torch.nn.Tanh(), torch.nn.Linear(W, W), torch.nn.Tanh(), torch.nn.Linear(W, 1))

    def forward(self, h, A, left):
        B, n = A.shape[:2]
        k = torch.zeros(B, n, self.steps)
        k[..., left - 1] = 1.0
        d = (A[:, :, None] - self.point(h).view(B, 1, self.J, self.na)) * torch.exp(-self.scale)
        d2 = (d[..., -1:] ** 2).sum(-1)                                                      # the continuous part of an experiment
        return self.f(torch.cat([h[:, None].expand(B, n, -1), A, k, torch.exp(-0.5 * d2), torch.tanh(d[..., -1])], -1))[..., 0]


class Told:
    """Privileged state for the chooser only: the belief plus the true hidden place."""

    def __init__(self, m, env):
        self.m, self.H, self.last = m, m.H + 1, None

    def start(self, n):
        return torch.cat([self.m.start(n), T(self.last["c"])[:, None]], -1)

    def update(self, h, a, o):
        g, l = self.m.update(h[:, :-1], a, o)
        return torch.cat([g, h[:, -1:]], -1), l

    def answer(self, h, q):
        return self.m.answer(h[:, :-1], q)


def chain_limit(seed=0, env_name="chain"):
    """Why does the best recipe still fail with three stages? Controlled replacements, all with the last decision first and balanced types: a chooser that can point, a chooser that is told
    the hidden place (privileged), four times the training. ``best_menu``: accuracy with the best option of the menu at every step, the ceiling."""
    env = D.ENVS[env_name](seed)
    m = belief(env, seed, 3000, True)
    out = {"perfect_choices": after_scan(env, m, seed), "random": D.run_policy(env, m, None, seed)}
    t = Told(m, env)
    draw = env.draw

    def spy(r, B):
        t.last = draw(r, B)
        return t.last
    for name, state, cls, kw in (("plain", m, Selector, {}), ("plain_long", m, Selector, {"steps": 8000, "batches": 120}), ("pointing", m, Pointing, {}), ("told_plain", t, Selector, {}), ("told_pointing", t, Pointing, {})):
        env.draw = spy
        sel = train(env, state, seed, sel=cls(state.H, env.na, env.steps, seed), **kw)
        out[name] = D.run_policy(env, state, sel, seed)
        env.draw = draw
    r = np.random.default_rng([seed, 50])                                                    # rough scan, then always the option nearest to the true place
    n = 3000
    w, h = env.draw(r, n), m.start(n)
    with torch.no_grad():
        for k in range(env.steps):
            A = env.options(r, n)
            ok = A[:, :, 0] > 0.5 if k == 0 else (A[:, :, 1] > 0.5 if k < env.steps - 1 else A[:, :, :-1].max(-1) < 0.5)
            i = np.where(ok, np.abs(A[:, :, -1] - w["c"][:, None]), 9.0).argmin(1) if k else np.zeros(n, int)
            a = _pick(A, i)
            h, _ = m.update(h, T(a), T(env.step(r, w, a)))
        g = m.answer(h, D._q0(n))[:, 0].numpy()
    out["best_menu"] = float((np.sign(g) == w["y"]).mean())
    return out
