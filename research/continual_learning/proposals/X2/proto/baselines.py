"""Baselines for the X2 prototype: MLP (sequential / reservoir replay / joint), exact ridge on frozen random
ReLU features of the one-hot input (RanPAC/ACIL-style analytic learner), and an episodic kNN."""
import numpy as np
import torch
import torch.nn as nn
import scipy.linalg as sla

from world import onehot_inputs


class MLP:
    def __init__(self, card, d_out, K, hidden=256, lr=1e-3, epochs=10, batch=32, replay=0, seed=0):
        torch.manual_seed(seed)
        self.card, self.d_out, self.K = np.asarray(card), d_out, K
        din = int(self.card.sum())
        self.net = nn.Sequential(nn.Linear(din, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, d_out * K))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.epochs, self.batch, self.replay = epochs, batch, replay
        self.rng = np.random.default_rng(seed)
        self.bufX = self.bufY = None
        self.seen = 0
        self.lr = lr

    def _loss(self, Z, Y):
        out = self.net(Z).view(len(Z), self.d_out, self.K)
        return nn.functional.cross_entropy(out.reshape(-1, self.K), Y.reshape(-1))

    def _step(self, Z, Y):
        self.opt.zero_grad()
        loss = self._loss(Z, Y)
        loss.backward()
        self.opt.step()

    def update(self, X, Y):
        Z = torch.tensor(onehot_inputs(X, self.card))
        Yt = torch.tensor(Y, dtype=torch.long)
        n = len(X)
        for _ in range(self.epochs):
            perm = self.rng.permutation(n)
            for s in range(0, n, self.batch):
                b = perm[s:s + self.batch]
                Zb, Yb = Z[b], Yt[b]
                if self.replay and self.bufX is not None and len(self.bufX):
                    r = self.rng.integers(0, len(self.bufX), size=len(b))
                    Zb = torch.cat([Zb, torch.tensor(onehot_inputs(self.bufX[r], self.card))])
                    Yb = torch.cat([Yb, torch.tensor(self.bufY[r], dtype=torch.long)])
                self._step(Zb, Yb)
        if self.replay:
            self._reservoir(X, Y)

    def _reservoir(self, X, Y):
        if self.bufX is None:
            self.bufX = np.zeros((0, X.shape[1]), dtype=np.int64)
            self.bufY = np.zeros((0, Y.shape[1]), dtype=np.int64)
        for x, y in zip(X, Y):
            self.seen += 1
            if len(self.bufX) < self.replay:
                self.bufX = np.vstack([self.bufX, x[None]])
                self.bufY = np.vstack([self.bufY, y[None]])
            else:
                k = self.rng.integers(0, self.seen)
                if k < self.replay:
                    self.bufX[k], self.bufY[k] = x, y

    def fit_joint(self, X, Y, epochs, batch=64):
        """Re-initialise and train on all data (joint-training reference)."""
        for m in self.net:
            if isinstance(m, nn.Linear):
                m.reset_parameters()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        Z = torch.tensor(onehot_inputs(X, self.card))
        Yt = torch.tensor(Y, dtype=torch.long)
        for _ in range(epochs):
            perm = self.rng.permutation(len(X))
            for s in range(0, len(X), batch):
                b = perm[s:s + batch]
                self._step(Z[b], Yt[b])

    @torch.no_grad()
    def predict(self, X):
        Z = torch.tensor(onehot_inputs(X, self.card))
        return self.net(Z).view(len(X), self.d_out, self.K).argmax(-1).numpy()

    def state_size(self):
        p = sum(q.numel() for q in self.net.parameters())
        buf = 0 if self.bufX is None else int(self.bufX.size + self.bufY.size)
        return {"params": int(p), "buffer_ints": buf}


class RFRidge:
    """Frozen random ReLU features of the one-hot input + exact incremental ridge (A, B statistics)."""

    def __init__(self, card, d_out, K, D=4096, lam=1.0, seed=0):
        rng = np.random.default_rng(seed + 12345)
        self.card, self.d_out, self.K, self.lam = np.asarray(card), d_out, K, lam
        din = int(self.card.sum())
        self.Wr = rng.standard_normal((din, D)) / np.sqrt(len(card))
        self.br = rng.standard_normal(D) * 0.5
        self.A = np.zeros((D, D))
        self.B = np.zeros((D, d_out * K))
        self.W = None

    def _phi(self, X):
        return np.maximum(onehot_inputs(X, self.card) @ self.Wr + self.br, 0.0)

    def update(self, X, Y):
        H = self._phi(X)
        T = np.zeros((len(X), self.d_out * self.K))
        T[np.arange(len(X))[:, None], np.arange(self.d_out)[None, :] * self.K + Y] = 1.0
        self.A += H.T @ H
        self.B += H.T @ T
        self.W = None

    def solve(self):
        Aa = self.A.copy()
        Aa[np.diag_indices_from(Aa)] += self.lam
        self.W = sla.cho_solve(sla.cho_factor(Aa, lower=True, overwrite_a=True, check_finite=False), self.B,
                               check_finite=False)
        return self.W

    def predict(self, X):
        if self.W is None:
            self.solve()
        return (self._phi(X) @ self.W).reshape(len(X), self.d_out, self.K).argmax(-1)

    def state_size(self):
        return {"floats": int(self.A.size + self.B.size + self.Wr.size + self.br.size)}


class KNN:
    """Episodic memory: store every sample, predict by majority vote of the k Hamming-nearest."""

    def __init__(self, d_out, K, k=7):
        self.d_out, self.K, self.k = d_out, K, k
        self.X = None
        self.Y = None

    def update(self, X, Y):
        self.X = X.copy() if self.X is None else np.vstack([self.X, X])
        self.Y = Y.copy() if self.Y is None else np.vstack([self.Y, Y])

    def predict(self, X, chunk=500):
        out = np.zeros((len(X), self.d_out), dtype=np.int64)
        for s in range(0, len(X), chunk):
            Xc = X[s:s + chunk]
            dist = (Xc[:, None, :] != self.X[None, :, :]).sum(-1)       # (c, M)
            k = min(self.k, len(self.X))
            nn_idx = np.argpartition(dist, k - 1, axis=1)[:, :k]
            Yn = self.Y[nn_idx]                                          # (c, k, d_out)
            votes = np.stack([(Yn == v).sum(1) for v in range(self.K)], -1)
            out[s:s + chunk] = votes.argmax(-1)
        return out

    def state_size(self):
        return {"ints": 0 if self.X is None else int(self.X.size + self.Y.size)}
