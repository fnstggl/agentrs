"""Baselines for the ARCH-X3 prototype: monolithic MLP world model with reservoir replay, model-free fitted-Q per
task, CEM model-predictive control shared by every model-based learner."""
import copy

import numpy as np
import torch
import torch.nn as nn


class MLPReplay:
    """Monolithic task-agnostic world model s' = net(s, a); one Adam step per environment step on a minibatch of
    half recent (last 150) and half reservoir-replay (capacity 5000) transitions."""

    def __init__(self, J=6, A=2, hidden=128, lr=1e-3, cap=5000, batch=64, seed=0, ft_steps=20, name='MLP+replay'):
        torch.manual_seed(seed)
        self.name, self.J, self.A, self.ft_steps, self.lr = name, J, A, ft_steps, lr
        self.net = nn.Sequential(nn.Linear(J + A, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, J))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.cap, self.batch = cap, batch
        self.X = np.zeros((cap, J + A), np.float32); self.Y = np.zeros((cap, J), np.float32)
        self.seen = 0
        self.recent = []
        self.rng = np.random.default_rng(seed)

    def observe(self, s, a, s2, truth=None, tid=None):
        x = np.concatenate([s, a]).astype(np.float32); y = s2.astype(np.float32)
        if self.seen < self.cap:
            self.X[self.seen], self.Y[self.seen] = x, y
        else:
            j = self.rng.integers(self.seen + 1)
            if j < self.cap:
                self.X[j], self.Y[j] = x, y
        self.seen += 1
        self.recent.append((x, y)); self.recent = self.recent[-150:]
        n = min(self.seen, self.cap)
        idx = self.rng.integers(n, size=self.batch // 2)
        ridx = self.rng.integers(len(self.recent), size=self.batch // 2)
        xb = np.concatenate([self.X[idx], np.stack([self.recent[i][0] for i in ridx])])
        yb = np.concatenate([self.Y[idx], np.stack([self.recent[i][1] for i in ridx])])
        self._step(self.net, self.opt, xb, yb)

    @staticmethod
    def _step(net, opt, xb, yb):
        opt.zero_grad()
        loss = ((net(torch.from_numpy(xb)) - torch.from_numpy(yb)) ** 2).mean()
        loss.backward(); opt.step()

    def _fn(self, net):
        def f(X, U):
            with torch.no_grad():
                x = torch.from_numpy(np.concatenate([np.atleast_2d(X), np.atleast_2d(U)], 1).astype(np.float32))
                return net(x).numpy().astype(np.float64)
        return f

    def adapted_predictor(self, S, Aa, S2):
        """Fine-tune a COPY on the identification window (ft_steps Adam steps, window + equal replay)."""
        net = copy.deepcopy(self.net); opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        xw = np.concatenate([S, Aa], 1).astype(np.float32); yw = S2.astype(np.float32)
        n = min(self.seen, self.cap)
        for _ in range(self.ft_steps):
            idx = self.rng.integers(n, size=len(xw))
            self._step(net, opt, np.concatenate([xw, self.X[idx]]), np.concatenate([yw, self.Y[idx]]))
        return self._fn(net)

    def predict(self, S, Aa):
        return self._fn(self.net)(S, Aa)

    def n_modules(self):
        return 1

    def storage_floats(self, include_archive=True):
        return int(sum(p.numel() for p in self.net.parameters()) + self.cap * (self.J * 2 + self.A))

    def n_params(self):
        return int(sum(p.numel() for p in self.net.parameters()))


def cem_mpc_episode(f, reward, s0, world, ctx, env_rng, plan_rng, T=25, H=8, pop=128, elites=16, iters=3):
    """Run one closed-loop episode in the TRUE world with CEM-MPC on model f(S,A)->S'.  Returns sum of rewards."""
    s = s0.copy(); mean = np.zeros((H, 2)); R = 0.0
    for t in range(T):
        std = np.full((H, 2), 0.7)
        for _ in range(iters):
            acts = np.clip(mean[None] + std[None] * plan_rng.standard_normal((pop, H, 2)), -1, 1)
            S = np.repeat(s[None], pop, 0); ret = np.zeros(pop)
            for h in range(H):
                S = np.clip(f(S, acts[:, h]), -3, 3)
                ret += reward(S)
            el = acts[np.argsort(-ret)[:elites]]
            mean, std = el.mean(0), el.std(0) + 0.05
        a = mean[0]
        s = world.step(s[None], a[None], ctx, env_rng)[0]
        R += float(reward(s[None])[0])
        mean = np.concatenate([mean[1:], np.zeros((1, 2))])
    return R


def random_episode(reward, s0, world, ctx, env_rng, act_rng, T=25):
    s = s0.copy(); R = 0.0
    for t in range(T):
        a = act_rng.uniform(-1, 1, 2)
        s = world.step(s[None], a[None], ctx, env_rng)[0]
        R += float(reward(s[None])[0])
    return R


class FQIPerTask:
    """Model-free baseline: a fresh fitted-Q-iteration learner per task, given n reward-labelled transitions in the
    exact evaluation task (far more task-specific data than the model-based learners receive)."""

    def __init__(self, J=6, n_feat=300, ls=0.7, gamma=0.9, iters=40, lam=1e-2, seed=0):
        rng = np.random.default_rng(seed)
        self.Om = rng.normal(0, 1 / ls, (J + 2, n_feat)); self.ph = rng.uniform(0, 2 * np.pi, n_feat)
        g = np.linspace(-1, 1, 5)
        self.acts = np.array([[x, y] for x in g for y in g])
        self.gamma, self.iters, self.lam = gamma, iters, lam

    def feat(self, S, A):
        Z = np.concatenate([S, A], 1)
        return np.concatenate([np.ones((len(Z), 1)), np.sqrt(2) * np.cos(Z @ self.Om + self.ph)], 1)

    def fit(self, world, ctx, reward, rng, n=3000, T=25):
        S, A, S2 = [], [], []
        s = rng.uniform(-1, 1, world.J)
        for t in range(n):
            if t % T == 0:
                s = rng.uniform(-1, 1, world.J)
            a = self.acts[rng.integers(len(self.acts))]
            s2 = world.step(s[None], a[None], ctx, rng)[0]
            S.append(s); A.append(a); S2.append(s2); s = s2
        S, A, S2 = map(np.array, (S, A, S2))
        r = reward(S2)
        Phi = self.feat(S, A)
        Phin = np.stack([self.feat(S2, np.repeat(a[None], len(S2), 0)) for a in self.acts])  # (nA,n,F)
        M = Phi.T @ Phi + self.lam * np.eye(Phi.shape[1])
        w = np.zeros(Phi.shape[1])
        for _ in range(self.iters):
            q2 = (Phin @ w).max(0)
            w = np.linalg.solve(M, Phi.T @ (r + self.gamma * q2))
        self.w = w
        return self

    def episode(self, reward, s0, world, ctx, env_rng, T=25):
        s = s0.copy(); R = 0.0
        for t in range(T):
            q = self.feat(np.repeat(s[None], len(self.acts), 0), self.acts) @ self.w
            a = self.acts[int(np.argmax(q))]
            s = world.step(s[None], a[None], ctx, env_rng)[0]
            R += float(reward(s[None])[0])
        return R
