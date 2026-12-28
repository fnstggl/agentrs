"""Small worlds with known right answers that expose fake learning (directive, section 6: B, C, E).

They test the *instrument* and the training recipe: a pass is functional competence only, never evidence of general learning.
Learner: architecture A in its smallest form. A recurrent belief is updated from (action, observation, own prediction, own error); a decoder answers queries.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class Seq(nn.Module):
    """h' = GRU(h, [action, observation, prediction, error]); answer = decoder(h, query). Predicts before it incorporates."""

    def __init__(self, na, no, nq, H=48, out=1, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.H = H
        self.inp = nn.Sequential(nn.Linear(na + 3 * no, H), nn.Tanh())
        self.cell = nn.GRUCell(H, H)
        self.pred = nn.Sequential(nn.Linear(H + na, H), nn.Tanh(), nn.Linear(H, no))       # next observation, before seeing it
        self.dec = nn.Sequential(nn.Linear(H + nq, H), nn.Tanh(), nn.Linear(H, H), nn.Tanh(), nn.Linear(H, out))

    def start(self, B):
        return torch.zeros(B, self.H)

    def update(self, h, a, o):
        p = self.pred(torch.cat([h, a], -1))
        return self.cell(self.inp(torch.cat([a, o, p.detach(), o - p.detach()], -1)), h), ((o - p) ** 2).mean()

    def answer(self, h, q):
        return self.dec(torch.cat([h, q], -1))


def _fit(model, loss, steps, lr=3e-3):
    torch.set_num_threads(1)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * s / steps)))
        l = loss()
        opt.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)


# ---- B. a shortcut that is right during training ------------------------------------------------------------------------------------------
def shortcut_batch(r, B, K, link, noise=1.0, scramble=False):
    """v' = d v + s u + noise. ``link``: the irrelevant observable equals s (1), is independent (0) or is -s (-1)."""
    d, s = r.uniform(0.3, 0.95, B), r.choice([-1.0, 1.0], B)
    c = s * link if link else r.choice([-1.0, 1.0], B)
    v, u = r.normal(0, 1, (K, B)), r.normal(0, 1, (K, B))
    y = d * v + s * u + noise * r.normal(0, 1, (K, B))
    if scramble:                                                                            # outcomes of unrelated worlds
        y = y[:, np.roll(np.arange(B), 1)]
    qv, qu = r.normal(0, 1, (4, B)), r.normal(0, 1, (4, B))
    a = np.stack([v, u, np.broadcast_to(c, v.shape)], -1)
    q = np.stack([qv, qu, np.broadcast_to(c, qv.shape)], -1)
    return T(a), T(y[..., None]), T(q), T(d * qv + s * qu), s, c


def _sign(m, h, c):
    e = lambda u: m.answer(h, T(np.stack([np.zeros_like(c), np.full_like(c, u), c], -1)))[:, 0]
    return np.sign((e(1.0) - e(-1.0)).detach().numpy())


def shortcut(link_train, seed=0, steps=900, K=8, B=192):
    r = np.random.default_rng([seed, 31])
    m = Seq(3, 1, 3, seed=seed)

    def loss():
        a, y, q, t, _, _ = shortcut_batch(r, B, K, link_train)
        h, l = m.start(B), 0.0
        for k in range(K):
            h, lp = m.update(h, a[k], y[k])
            l = l + 0.1 * lp + sum(((m.answer(h, q[j])[:, 0] - t[j]) ** 2).mean() for j in range(2)) / 2
        return l / K

    _fit(m, loss, steps)
    out = {}
    e = np.random.default_rng([seed, 32])
    for name, link, scr in (("familiar", link_train, False), ("randomised", 0, False), ("reversed", -1, False), ("scrambled_outcomes", 0, True)):
        a, y, q, t, s, c = shortcut_batch(e, 2000, K, link, scramble=scr)
        h, acc, err = m.start(2000), [], []
        with torch.no_grad():
            for k in range(K + 1):
                acc.append(float((_sign(m, h, c) == s).mean()))
                err.append(float(sum(((m.answer(h, q[j])[:, 0] - t[j]) ** 2).mean() for j in range(4)) / (t ** 2).mean() / 4))
                if k < K:
                    h, _ = m.update(h, a[k], y[k])
        out[name] = {"sign_accuracy": acc, "error": err}
    a, y, _, _, s, _ = shortcut_batch(e, 2000, K, 0)                                         # ceiling: least squares on the same evidence
    X, Y = a.numpy()[..., :2], y.numpy()[..., 0]
    G = np.einsum("kbi,kbj->bij", X, X) + 0.3 * np.eye(2)
    out["least_squares"] = {"sign_accuracy": [float((np.sign(np.linalg.solve(G, np.einsum("kbi,kb->bi", X, Y)[..., None])[:, 1, 0]) == s).mean())]}
    return out


# ---- C. experiments that only pay later -----------------------------------------------------------------------------------------------------
class ScanRead:
    """Four channels, one holds a hidden bit. SCAN names the channel (through a code), READ(i) gives the bit only on the right channel."""
    name, na, no, steps = "scan_read", 5, 5, 2

    def __init__(self, seed=0, n=4):
        self.code = np.random.default_rng([seed, 41]).permutation(n)                         # which reading of SCAN means which channel
        self.order = np.random.default_rng([seed, 42]).permutation(n + 1)                    # meaning of the action numbers

    def draw(self, r, B):
        return {"c": r.integers(0, 4, B), "y": r.choice([-1.0, 1.0], B)}

    def options(self, r, B):
        return np.broadcast_to(np.eye(5), (B, 5, 5))

    def step(self, r, w, a):
        k = self.order[a.argmax(-1)]
        o = np.zeros((len(a), 5))
        s = k == 0
        o[np.flatnonzero(s), 1 + self.code[w["c"][s]]] = 1.0
        o[:, 0] = np.where(~s & (k - 1 == w["c"]), w["y"], 0.0)
        return o


class Finder:
    """Continuous version: a bit sits at an unknown place on a line. SCAN measures the place roughly, PROBE(x) shows the bit only near the place."""
    name, na, no, steps = "finder", 2, 1, 2
    width = 0.14

    def __init__(self, seed=0):
        q = np.random.default_rng([seed, 43])
        self.g = (float(q.choice([-1, 1])), float(q.uniform(0.6, 1.4)), float(q.uniform(-0.3, 0.3)))     # unknown calibration of the scan reading, same for all worlds

    def draw(self, r, B):
        return {"c": r.uniform(-1, 1, B), "y": r.choice([-1.0, 1.0], B)}

    def options(self, r, B, n=16):
        x = r.uniform(-1, 1, (B, n + 1))
        a = np.stack([np.zeros_like(x), x], -1)
        a[:, 0] = (1.0, 0.0)
        return a

    def step(self, r, w, a):
        s = a[:, 0] > 0.5
        o = np.where(s, self.g[0] * self.g[1] * (w["c"] + 0.02 * r.normal(size=len(a))) + self.g[2], w["y"] * np.exp(-0.5 * ((a[:, 1] - w["c"]) / self.width) ** 2) + 0.15 * r.normal(size=len(a)))
        return o[:, None]


class Chain(Finder):
    """Three stages: a rough scan is needed to know where a fine scan works, and only the fine scan says where to probe."""
    name, na, no, steps = "chain", 3, 1, 3
    width = 0.05

    def options(self, r, B, n=24):
        x = r.uniform(-1, 1, (B, 2 * n + 1))
        a = np.zeros((B, 2 * n + 1, 3))
        a[:, 0, 0] = 1.0
        a[:, 1:n + 1, 1] = 1.0
        a[:, 1:, 2] = x[:, 1:]
        return a

    def step(self, r, w, a):
        rough, fine = a[:, 0] > 0.5, a[:, 1] > 0.5
        off = a[:, 2] - w["c"]
        o = np.where(rough, self.g[0] * self.g[1] * (w["c"] + 0.12 * r.normal(size=len(a))) + self.g[2],
                     np.where(fine, np.where(np.abs(off) < 0.3, 4 * off + 0.03 * r.normal(size=len(a)), 0.0), w["y"] * np.exp(-0.5 * (off / self.width) ** 2) + 0.15 * r.normal(size=len(a))))
        return o[:, None]


ENVS = {c.name: c for c in (ScanRead, Finder, Chain)}


class Selector(nn.Module):
    def __init__(self, H, na, steps, seed=0, W=64):
        super().__init__()
        torch.manual_seed(seed + 1000)
        self.steps = steps
        self.f = nn.Sequential(nn.Linear(H + na + steps, W), nn.Tanh(), nn.Linear(W, W), nn.Tanh(), nn.Linear(W, 1))

    def forward(self, h, A, left):
        B, n = A.shape[:2]
        k = torch.zeros(B, n, self.steps)
        k[..., left - 1] = 1.0
        return self.f(torch.cat([h[:, None].expand(B, n, -1), A, k], -1))[..., 0]


def _pick(A, i):
    return A[np.arange(len(A)), i]


@torch.no_grad()
def _choose(sel, h, A, left, r, eps=0.0):
    i = r.integers(0, A.shape[1], len(A)) if sel is None else sel(h, T(A), left).argmax(1).numpy()
    x = r.random(len(A)) < eps
    return np.where(x, r.integers(0, A.shape[1], len(A)), i)


def _q0(B):
    return torch.zeros(B, 1)


def _right(m, h, y):
    return torch.sigmoid(m.answer(h, _q0(len(y)))[:, 0] * T(y)).detach().numpy()              # probability given to the true answer


def train_belief(env, seed, steps, policy=None, H=48, model=None, B=192, eps=1.0):
    """Belief updater on trajectories of ``policy`` (None = independent random experiments)."""
    r = np.random.default_rng([seed, 44])
    m = model or Seq(env.na, env.no, 1, H, seed=seed)

    def loss():
        w, h, l = env.draw(r, B), m.start(B), 0.0
        y = T(w["y"])
        for k in range(env.steps):
            A = env.options(r, B)
            a = _pick(A, _choose(policy, h, A, env.steps - k, r, eps))
            h, lp = m.update(h, T(a), T(env.step(r, w, a)))
            l = l + 0.1 * lp + nn.functional.softplus(-y * m.answer(h, _q0(B))[:, 0]).mean()
        return l / env.steps

    return _fit(m, loss, steps)


def train_policy(env, m, credit, seed, rounds=6, steps=2000, B=256, sel=None, batches=60):
    """Fitted values from measured branches. ``credit``: ``immediate`` = gain right after the probe; ``random`` = after random continuation;
    ``learned`` = after continuing with the current selector (values improve backwards from the last experiment)."""
    r = np.random.default_rng([seed, 45])
    sel = sel or Selector(m.H, env.na, env.steps, seed)
    D = []
    for q in range(rounds):
        for k in range(env.steps):                                                           # states with k experiments done
            for _ in range(batches):
                w, h = env.draw(r, B), m.start(B)
                with torch.no_grad():
                    for j in range(k):
                        A = env.options(r, B)
                        a = _pick(A, _choose(sel if q else None, h, A, env.steps - j, r, 0.5))
                        h, _ = m.update(h, T(a), T(env.step(r, w, a)))
                    A = env.options(r, B)
                    a = _pick(A, _choose(sel if q else None, h, A, env.steps - k, r, 0.6))
                    g, _ = m.update(h, T(a), T(env.step(r, w, a)))
                    if credit != "immediate":
                        for j in range(k + 1, env.steps):
                            A2 = env.options(r, B)
                            b = _pick(A2, _choose(None if credit == "random" else sel, g, A2, env.steps - j, r))
                            g, _ = m.update(g, T(b), T(env.step(r, w, b)))
                D.append((env.steps - k, h, T(a), T(_right(m, g, w["y"]) - _right(m, h, w["y"]))))
        use = D[-2 * batches * env.steps:]                                                  # newest branches: older ones followed an older policy

        def loss():
            left, h, a, v = use[int(r.integers(len(use)))]
            return ((sel(h, a[:, None], left)[:, 0] - v) ** 2).mean()

        _fit(sel, loss, steps)
    return sel


def run_policy(env, m, sel, seed, n=3000):
    r = np.random.default_rng([seed, 46])
    w, h, first = env.draw(r, n), m.start(n), None
    acc = [0.5]
    with torch.no_grad():
        for k in range(env.steps):
            A = env.options(r, n)
            i = _choose(sel, h, A, env.steps - k, r)
            a = _pick(A, i)
            first = float((env.order[i] == 0).mean() if isinstance(env, ScanRead) else (a[:, 0] > 0.5).mean()) if k == 0 else first
            h, _ = m.update(h, T(a), T(env.step(r, w, a)))
            g = m.answer(h, _q0(n))[:, 0].numpy()
            acc.append(float(np.where(np.abs(g) < 0.2, 0.5, np.sign(g) == w["y"]).mean()))
    return {"accuracy": acc, "first_is_scan": first}


def delayed(env_name, seed=0, belief_steps=3000, H=48):
    """Staged training (belief on independent evidence, then the selector) under three kinds of credit, against training everything together from scratch."""
    env = ENVS[env_name](seed)
    m = train_belief(env, seed, belief_steps, H=H)
    out = {"random": run_policy(env, m, None, seed)}
    for c in ("immediate", "random", "learned"):
        out["credit_" + c] = run_policy(env, m, train_policy(env, m, c, seed), seed)
    return out


def from_scratch(env_name, seed=0, belief_steps=3000, H=48, chunks=6):
    """Same budget, no stages: belief and selector start random and see only the learner's own trajectories."""
    env = ENVS[env_name](seed)
    m, sel, out = Seq(env.na, env.no, 1, H, seed=seed), None, []
    for c in range(chunks):
        m = train_belief(env, seed * 100 + c, belief_steps // chunks, policy=sel, model=m, eps=0.2 if sel is not None else 0.0)
        sel = train_policy(env, m, "learned", seed * 100 + c, rounds=1, sel=sel)
        out.append(run_policy(env, m, sel, seed))
    return out


# ---- E. the same surprise, different histories ------------------------------------------------------------------------------------------------
KINDS_E = ("persistent", "glitch", "delayed")


def history_batch(r, B, L=26, kind=None, p=0.16, noise=0.1):
    """y = g u + noise. Surprises: ``persistent`` g jumps and stays; ``glitch`` one false reading; ``delayed`` a trigger two steps earlier adds a world-specific effect once."""
    k = r.integers(0, 3, B) if kind is None else np.full(B, kind)
    g = r.normal(0, 1, B)
    fx = r.choice([-1, 1], B) * r.uniform(0.8, 2.0, B)
    u = r.choice([-1, 1], (L + 1, B)) * r.uniform(0.6, 1.4, (L + 1, B))
    z = (r.random((L + 1, B)) < p).astype(float)
    z[:2] = 0
    ev = (r.random((L, B)) < p) & (np.arange(L)[:, None] > 2)
    y, tg, gs = np.zeros((L, B)), np.zeros((L, B)), np.zeros((L, B))
    for t in range(L):
        jump = r.choice([-1, 1], B) * r.uniform(0.8, 2.0, B) * ev[t]
        g = g + jump * (k == 0)
        due = (z[t - 2] if t >= 2 else 0) * fx * (k == 2)
        y[t] = (g + jump * (k == 1) + due) * u[t] + noise * r.normal(size=B)
        nxt = (z[t - 1] if t >= 1 else 0) * fx * (k == 2)
        tg[t], gs[t] = g + nxt, g
    a = np.stack([u[:L], z[:L]], -1)
    return a, y, tg, gs, k, fx, z


def _fixed_forgetting(a, y, lam):
    P, g, out = np.full(y.shape[1], 1.0), np.zeros(y.shape[1]), []
    for t in range(len(y)):
        u = a[t, :, 0]
        P = P / lam
        k = P * u / (0.01 + P * u * u)
        g = g + k * (y[t] - g * u)
        P = P * (1 - k * u) + 1e-6
        out.append(g.copy())
    return np.array(out)


def history(seed=0, steps=3000, B=128, L=26):
    r = np.random.default_rng([seed, 51])
    m = Seq(2, 1, 1, 64, seed=seed)

    def run(a, y, keep=False):
        h, G = m.start(y.shape[1]), []
        lp = 0.0
        for t in range(len(y)):
            h, l = m.update(h, T(a[t]), T(y[t][:, None]))
            lp = lp + l
            G.append(m.answer(h, _q0(y.shape[1]))[:, 0])
        return torch.stack(G), h, lp / len(y)

    def loss():
        a, y, tg, *_ = history_batch(r, B, L)
        G, _, lp = run(a, y)
        return ((G - T(tg)) ** 2).mean() + 0.1 * lp

    _fit(m, loss, steps)
    e = np.random.default_rng([seed, 52])
    out = {"error": {}, "gain": {}}
    lams = (0.5, 0.7, 0.85, 0.95, 0.99, 1.0)
    fx = {lam: 0.0 for lam in lams}
    err = {}
    for k, name in enumerate(KINDS_E):
        a, y, tg, *_ = history_batch(e, 1500, L, kind=k)
        with torch.no_grad():
            err[name] = {"learned": float(((run(a, y)[0].numpy() - tg)[4:] ** 2).mean())}
        for lam in lams:
            v = float(((_fixed_forgetting(a, y, lam) - tg)[4:] ** 2).mean())
            err[name][f"forget_{lam}"] = v
            fx[lam] += v / 3
    best = min(fx, key=fx.get)
    out["error"] = {n: {"learned": v["learned"], "best_shared_forgetting": v[f"forget_{best}"], "best_forgetting_for_this_kind": min(v[f"forget_{q}"] for q in lams)} for n, v in err.items()}
    out["shared_forgetting"] = best
    # matched surprise: whatever each belief predicts, the reading is exactly 1.5 higher; only the past differs
    for k, name in enumerate(KINDS_E):
        a, y, tg, gs, _, f, z = history_batch(e, 1500, L, kind=k)
        with torch.no_grad():
            _, h, _ = run(a, y)
            u = np.ones(1500)
            p0 = m.pred(torch.cat([h, T(np.stack([u, 0 * u], -1))], -1))[:, 0].numpy()       # what it expects to read
            g0 = m.answer(h, _q0(1500))[:, 0].numpy()
            h1, _ = m.update(h, T(np.stack([u, 0 * u], -1)), T((p0 + 1.5)[:, None]))
            g1 = m.answer(h1, _q0(1500))[:, 0].numpy()
        quiet = (z[L - 2] == 0) & (z[L - 1] == 0)                                             # no trigger pending
        out["gain"][name] = float(np.median(((g1 - g0) / 1.5)[quiet]))
    return out


def job(name, *a, **k):
    return {"shortcut": shortcut, "delayed": delayed, "from_scratch": from_scratch, "history": history}[name](*a, **k)
