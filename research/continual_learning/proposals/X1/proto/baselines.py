"""Baselines for the X1 prototype: SGD-trained MLP (sequential / reservoir replay / joint),
dense random Fourier features with an exact ridge head or an SGD head, and the AEN sparse
features with an SGD (LMS) head -- giving a 2x2 {dense, sparse} x {SGD, exact} factorial."""
import os

import numpy as np
import torch
import torch.nn as nn
import scipy.linalg as sla

from aen import AEN

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))  # tiny nets: 1 thread is fastest on a contended lane


def _mlp(d, h=256, depth=2):
    layers, last = [], d
    for _ in range(depth):
        layers += [nn.Linear(last, h), nn.ReLU()]
        last = h
    layers.append(nn.Linear(last, 1))
    return nn.Sequential(*layers)


class MLPLearner:
    """Sequential SGD (Adam) on a dense MLP. replay_size=0 -> plain fine-tuning; >0 -> reservoir replay
    (each step concatenates an equal-size batch drawn from the buffer)."""

    def __init__(self, d, seed, epochs=30, batch=32, lr=1e-3, h=256, replay_size=0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed + 12345)
        self.net = _mlp(d, h)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.epochs, self.batch, self.replay_size = epochs, batch, replay_size
        self.bufX = np.zeros((replay_size, d)); self.bufy = np.zeros(replay_size); self.seen = 0

    def _reservoir_add(self, X, y):
        for x, t in zip(X, y):
            if self.seen < self.replay_size:
                self.bufX[self.seen] = x; self.bufy[self.seen] = t
            else:
                j = self.rng.integers(0, self.seen + 1)
                if j < self.replay_size:
                    self.bufX[j] = x; self.bufy[j] = t
            self.seen += 1

    def train_task(self, X, y):
        n = len(y)
        for _ in range(self.epochs):
            perm = self.rng.permutation(n)
            for i in range(0, n, self.batch):
                idx = perm[i:i + self.batch]
                xb, yb = X[idx], y[idx]
                nb = min(self.seen, self.replay_size)
                if self.replay_size > 0 and nb > 0:
                    j = self.rng.integers(0, nb, size=len(idx))
                    xb = np.concatenate([xb, self.bufX[j]]); yb = np.concatenate([yb, self.bufy[j]])
                xt = torch.as_tensor(xb, dtype=torch.float32); yt = torch.as_tensor(yb, dtype=torch.float32)
                loss = ((self.net(xt).squeeze(-1) - yt) ** 2).mean()
                self.opt.zero_grad(); loss.backward(); self.opt.step()
        if self.replay_size > 0:
            self._reservoir_add(X, y)

    def predict(self, X):
        with torch.no_grad():
            return self.net(torch.as_tensor(X, dtype=torch.float32)).squeeze(-1).numpy().astype(float)

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())

    def memory(self):
        p = self.n_params()
        return {"params": p, "adam_state": 2 * p, "buffer_floats": int(min(self.seen, self.replay_size) * (self.bufX.shape[1] + 1)) if self.replay_size else 0}


def train_joint_mlp(d, X, y, seed, steps=40000, batch=128, lr=1e-3, h=256):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = _mlp(d, h)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    Xt = torch.as_tensor(X, dtype=torch.float32); yt = torch.as_tensor(y, dtype=torch.float32)
    for s in range(steps):
        idx = torch.as_tensor(rng.integers(0, len(y), size=batch))
        loss = ((net(Xt[idx]).squeeze(-1) - yt[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

    def predict(Xq):
        with torch.no_grad():
            return net(torch.as_tensor(Xq, dtype=torch.float32)).squeeze(-1).numpy().astype(float)
    return predict


class RFF:
    def __init__(self, d, D, lengthscale, seed):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 1.0 / lengthscale, size=(d, D)); self.b = rng.uniform(0, 2 * np.pi, D)
        self.D = D

    def __call__(self, X):
        return np.sqrt(2.0 / self.D) * np.cos(X @ self.W + self.b)


class RFExact:
    """Dense random Fourier features + exact incremental ridge (sufficient statistics A, b)."""

    def __init__(self, d, D, lengthscale, lam, seed):
        self.phi = RFF(d, D, lengthscale, seed); self.lam = lam
        self.A = np.zeros((D + 1, D + 1)); self.bv = np.zeros(D + 1); self.w = None

    def _f(self, X):
        return np.hstack([np.ones((len(X), 1)), self.phi(X)])

    def train_task(self, X, y):
        F = self._f(X); self.A += F.T @ F; self.bv += F.T @ y; self.w = None

    def predict(self, X):
        if self.w is None:
            M = self.A + self.lam * np.eye(len(self.bv))
            self.w = sla.cho_solve(sla.cho_factor(M), self.bv)
        return self._f(X) @ self.w

    def memory(self):
        D = len(self.bv)
        return {"evidence_floats": D * (D + 1) // 2 + 2 * D}


class RFSGD:
    """Same dense random features, linear head trained sequentially by Adam (no statistics)."""

    def __init__(self, d, D, lengthscale, seed, epochs=30, batch=32, lr=1e-2):
        self.phi = RFF(d, D, lengthscale, seed)
        torch.manual_seed(seed); self.rng = np.random.default_rng(seed + 7)
        self.lin = nn.Linear(D, 1); self.opt = torch.optim.Adam(self.lin.parameters(), lr=lr)
        self.epochs, self.batch = epochs, batch

    def train_task(self, X, y):
        F = torch.as_tensor(self.phi(X), dtype=torch.float32); yt = torch.as_tensor(y, dtype=torch.float32)
        n = len(y)
        for _ in range(self.epochs):
            perm = self.rng.permutation(n)
            for i in range(0, n, self.batch):
                idx = torch.as_tensor(perm[i:i + self.batch])
                loss = ((self.lin(F[idx]).squeeze(-1) - yt[idx]) ** 2).mean()
                self.opt.zero_grad(); loss.backward(); self.opt.step()

    def predict(self, X):
        with torch.no_grad():
            return self.lin(torch.as_tensor(self.phi(X), dtype=torch.float32)).squeeze(-1).numpy().astype(float)


class TileSGD:
    """AEN's sparse lazily-materialised features, but the linear head is trained by sequential
    mini-batch SGD (normalised LMS) instead of the exact evidence solve."""

    def __init__(self, families, seed, epochs=30, batch=32, eta=0.3):
        self.fx = AEN(families)  # used only as a feature registry
        self.w = np.zeros(1); self.rng = np.random.default_rng(seed)
        self.epochs, self.batch, self.eta = epochs, batch, eta
        self.m = 1 + sum(f.n_active() for f in families)

    def train_task(self, X, y):
        Phi = self.fx.features(X, grow=True).tocsr()
        if len(self.w) < Phi.shape[1]:
            self.w = np.concatenate([self.w, np.zeros(Phi.shape[1] - len(self.w))])
        n = len(y)
        for _ in range(self.epochs):
            perm = self.rng.permutation(n)
            for i in range(0, n, self.batch):
                idx = perm[i:i + self.batch]
                P = Phi[idx]
                g = P.T @ (P @ self.w - y[idx]) / len(idx)
                self.w -= (self.eta / self.m) * g

    def predict(self, X):
        Phi = self.fx.features(X, grow=False)
        return Phi @ self.w[:Phi.shape[1]]
