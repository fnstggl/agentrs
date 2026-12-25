"""Exact small systems whose right answer is known: they validate the instrument, they are never evidence about the learner.

* ``visible_or_hidden``: the scalar pair of worlds that three probes cannot tell apart.
* ``PrepareRead``: experiments with no immediate value that make a later one decisive; optional extra stages, prices and an irreversible trap.
* ``rls_update``: textbook recursive least squares (baseline, and reference for the pooled ridge used everywhere else).
* ``numpy_net``: a two-layer network with hand-written gradients (reference for the training laboratory).
"""
from __future__ import annotations

import itertools

import numpy as np

from .learner import N_SUM, init_value, value_net


def visible_or_hidden(u, hidden: bool, z=1.0):
    out = []
    for x in u:
        z = 0.5 * z + 0.5 * x
        out.append(z if hidden else x)
    return out


def rls_update(B, P, x, y, lam=1.0, R=1.0):
    P0 = P / lam
    k = (P0 @ x) / (R + x @ P0 @ x)
    A = np.eye(len(x)) - np.outer(k, x)
    return B + np.outer(k, y - x @ B), A @ P0 @ A.T + R * np.outer(k, k)


def numpy_net(params, X, y):
    W1, b1, W2, b2 = params
    h = np.tanh(X @ W1 + b1)
    z = h @ W2 + b2
    z = z - z.max(axis=1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    n = np.arange(len(y))
    dz = np.exp(lp)
    dz[n, y] -= 1.0
    dz /= len(y)
    dh = (dz @ W2.T) * (1.0 - h * h)
    return -lp[n, y].mean(), (X.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0))


# ---- experiments that only pay later ------------------------------------------------------------------------------------------------
class PrepareRead:
    """Hidden sign s, nuisance u, hidden stage q. Actions 0..S-1 prepare (only in order), S reads (q == S gives s), S+1 shows the nuisance.
    With one stage this is the exact control of the assignment. ``price`` per action; ``budget`` actions."""

    def __init__(self, rng, stages=1, budget=2, price=None):
        self.S, self.budget = stages, budget
        self.n = stages + 2
        self.price = np.ones(self.n) if price is None else np.asarray(price, float)
        self.s, self.u, self.q, self.left = int(rng.choice([-1, 1])), int(rng.choice([-1, 1])), 0, float(budget)

    def step(self, a):
        self.left -= self.price[a]
        if a < self.S:
            self.q = a + 1 if self.q == a else (1 if a == 0 else 0)
            return 0.0
        o = float(self.s) if (a == self.S and self.q == self.S) else (float(self.u) if a == self.S + 1 else 0.0)
        self.q = 0
        return o


def _inputs(n, hist, left, budget):
    """What a selector may know: its own last three actions, their outcomes, what is left, the candidate. No hidden stage, no rule. Shape [N_SUM, n]."""
    O = np.zeros((N_SUM + 1, n))
    for k, (a, o) in enumerate(hist[::-1][:3]):
        O[3 * k] = (a + 1) / n
        O[3 * k + 1] = float(np.arange(n)[a] == n - 2)
        O[3 * k + 2] = o
    O[9] = left / budget
    c = np.arange(n) / max(n - 1, 1)
    O[10], O[11], O[12], O[13] = c, c ** 2, np.sin(3.1 * n * c), np.cos(3.1 * n * c)
    O[14] = 1.0 if hist and any(o != 0 for _, o in hist) else 0.0
    return O


def _features(n, hist, left, budget):
    """Tabular crossing of the last two actions with the candidate, squeezed through a fixed random map: enough for the small network to separate the cases."""
    a1 = hist[-1][0] if hist else n
    a2 = hist[-2][0] if len(hist) > 1 else n
    O = _inputs(n, hist, left, budget)
    g = np.random.default_rng(5).normal(0, 1, (N_SUM - 1, (n + 1) * (n + 1) * n))
    for c in range(n):
        O[:N_SUM - 1, c] = g[:, (a1 * (n + 1) + a2) * n + c]
    O[N_SUM - 1] = left / budget
    return O


def answer_quality(hist, stages, truth):
    """Accuracy of the best guess of s given the outcomes: 1 if a completed read happened, else 1/2 (a guess)."""
    q = 0
    for a, o in hist:
        if a < stages:
            q = a + 1 if q == a else (1 if a == 0 else 0)
        else:
            if a == stages and q == stages:
                return 1.0
            q = 0
    return 0.5


def train_selector(horizon, stages=1, budget=2, price=None, rounds=6, states=250, steps=1200, seed=0, eps=0.4):
    """The trained selector of the main learner (same network, same branch-and-measure recipe): from a state try every action, continue with the current
    policy for ``horizon`` - 1 more actions, credit the drop of the final error per unit of cost."""
    import torch
    torch.set_num_threads(1)
    r = np.random.default_rng([seed, horizon, stages])
    n = stages + 2
    pr = np.ones(n) if price is None else np.asarray(price, float)
    th = init_value(seed)
    th["base"] = np.array(0.0)
    branches = 0
    D = []
    for _ in range(rounds):
        for _ in range(states):
            w = PrepareRead(r, stages, budget, price)
            hist = []
            for _ in range(int(r.integers(0, max(1, int(budget / pr.min()))))):
                ok = np.flatnonzero(pr <= w.left + 1e-9)
                if len(ok) == 0:
                    break
                O = _features(n, hist, w.left, budget)
                a = int(r.choice(ok)) if r.random() < eps else int(ok[np.argmax(value_net(th, O)[ok])])
                hist.append((a, w.step(a)))
            ok = np.flatnonzero(pr <= w.left + 1e-9)
            if len(ok) < 2 or answer_quality(hist, stages, w.s) == 1.0:
                continue
            gain = np.full(n, np.nan)
            for a in ok:
                h2, left, c = list(hist), w.left, 0.0
                b = PrepareRead(r, stages, budget, price)
                b.s, b.u, b.q, b.left = w.s, w.u, w.q, w.left
                for k in range(horizon):
                    o2 = np.flatnonzero(pr <= b.left + 1e-9)
                    if len(o2) == 0:
                        break
                    x = int(a) if k == 0 else (int(r.choice(o2)) if r.random() < 0.15 else int(o2[np.argmax(value_net(th, _features(n, h2, b.left, budget))[o2])]))
                    h2.append((x, b.step(x)))
                    c += pr[x]
                    if answer_quality(h2, stages, w.s) == 1.0:
                        break
                gain[a] = (answer_quality(h2, stages, w.s) - 0.5) / c
                branches += 1
            D.append((_features(n, hist, w.left, budget), gain))
        T = {k: torch.tensor(v, requires_grad=k != "base") for k, v in th.items()}
        ps = [v for k, v in T.items() if k != "base"]
        opt = torch.optim.Adam(ps, lr=5e-3)
        X = torch.tensor(np.concatenate([d[0] for d in D], 1)[:-1])
        Y = torch.tensor(np.concatenate([d[1] for d in D]))
        m = ~torch.isnan(Y)
        X, Y = X[:, m], Y[m]
        for _ in range(steps // rounds):
            ix = torch.tensor(r.integers(0, len(Y), 256))
            h = torch.tanh(T["A1"].T @ X[:, ix] + T["a1"][:, None])
            h = torch.tanh(T["A2"].T @ h + T["a2"][:, None])
            l = (((T["A3"].T @ h + T["a3"][:, None])[0] - Y[ix]) ** 2).mean()
            for p, g in zip(ps, torch.autograd.grad(l, ps)):
                p.grad = g
            opt.step()
        th = {k: v.detach().numpy().copy() for k, v in T.items()}
    return th, branches


def run_selector(th, stages=1, budget=2, price=None, episodes=200, seed=1):
    r = np.random.default_rng([seed, 99])
    n = stages + 2
    pr = np.ones(n) if price is None else np.asarray(price, float)
    acc = []
    for _ in range(episodes):
        w, hist = PrepareRead(r, stages, budget, price), []
        while True:
            ok = np.flatnonzero(pr <= w.left + 1e-9)
            if len(ok) == 0:
                break
            a = int(r.choice(ok)) if th is None else int(ok[np.argmax(value_net(th, _features(n, hist, w.left, budget))[ok])])
            hist.append((a, w.step(a)))
        acc.append(answer_quality(hist, stages, w.s))
    return float(np.mean(acc))


def best_fixed(stages=1, budget=2):
    """Accuracy of every fixed sequence of ``budget`` actions."""
    n = stages + 2
    return {s: answer_quality([(a, 0) for a in s], stages, 1) for s in itertools.product(range(n), repeat=budget)}
