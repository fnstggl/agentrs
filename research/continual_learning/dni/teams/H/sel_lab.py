"""Team H wave 2: label-free selection for versioned growth with exact per-version statistics (HYPOTHESIS_CARDS_W2).

Common machinery: versions (frozen block + exact readout + per-version statistics), archive-free selectors, witnesses.
Stream drivers: sel_clip.py, sel_scratch.py, sel_rot.py. Pinned with taskset, one numerical thread per process.

Archive-free discipline: a selector may use frozen blocks, per-version statistics computed at the version's birth
(class means, covariances, score calibration on a held-out slice of the version's OWN task), cumulative exact
statistics of pre-declared features, and synthetic samples drawn from stored Gaussian statistics. Never stored inputs.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlab as H  # noqa: E402,F401  (thread pinning first)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402


# ---------------------------------------------------------------------------------------------------------- ridge
class Ridge:
    """Exact cumulative ridge statistics over [1, z]; lambda = lam_rel * n (bias unpenalised)."""
    def __init__(self, d, C, lam_rel=1e-3):
        self.S = np.zeros((d + 1, d + 1)); self.B = np.zeros((d + 1, C)); self.n = 0; self.lam_rel = lam_rel

    def add(self, Z, Y, chunk=4096):
        for i in range(0, len(Z), chunk):
            Za = np.c_[np.ones(len(Z[i:i + chunk])), Z[i:i + chunk]]
            self.S += Za.T @ Za; self.B += Za.T @ Y[i:i + chunk]
        self.n += len(Z)

    def solve(self):
        P = np.eye(len(self.S)); P[0, 0] = 1e-8
        return np.linalg.solve(self.S + self.lam_rel * max(self.n, 1) * P, self.B)

    @staticmethod
    def score(W, Z):
        return np.c_[np.ones(len(Z)), Z] @ W


def onehot(y, C):
    Y = np.zeros((len(y), C)); Y[np.arange(len(y)), y] = 1; return Y


# ------------------------------------------------------------------------------------------------------- gaussians
def shrink(S, g):
    d = len(S)
    return (1 - g) * S + g * (np.trace(S) / d) * np.eye(d)


class Gauss:
    """Class-conditional Gaussians with a shared (shrunk) covariance: stored statistics only (means, counts, scatter)."""
    def __init__(self, Z, y, classes, g):
        self.classes = np.asarray(classes)
        self.mu = np.stack([Z[y == c].mean(0) for c in classes])
        self.n = np.array([(y == c).sum() for c in classes])
        R = Z - self.mu[np.searchsorted(self.classes, y)]
        self.scatter = R.T @ R                                     # within-class scatter (statistic)
        self.cov = shrink(self.scatter / max(len(Z) - len(classes), 1), g)
        self.set_cov(self.cov)

    def set_cov(self, cov):
        L = np.linalg.cholesky(cov)
        self.Linv = np.linalg.inv(L)
        self.logdet = 2 * np.log(np.diag(L)).sum()

    def loglik(self, Z):
        """(n, n_classes) log N(z; mu_c, cov) up to the common -d/2 log 2pi."""
        A = Z @ self.Linv.T
        M = self.mu @ self.Linv.T
        d2 = (A ** 2).sum(1)[:, None] - 2 * A @ M.T + (M ** 2).sum(1)[None, :]
        return -0.5 * d2 - 0.5 * self.logdet

    def sample(self, n_per, rng):
        L = np.linalg.cholesky(self.cov)
        out = [self.mu[i] + rng.normal(size=(n_per, len(L))) @ L.T for i in range(len(self.mu))]
        return np.concatenate(out), np.repeat(self.classes, n_per)


def lse(a, axis=1):
    m = a.max(axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis, keepdims=True))).squeeze(axis)


class Calib:
    """Per-version score calibration from the version's OWN held-out slice: mean / std and the empirical CDF."""
    def __init__(self, s):
        self.s = np.sort(np.asarray(s, float)); self.m = float(np.mean(s)); self.sd = float(np.std(s) + 1e-9)

    def z(self, s):
        return (s - self.m) / self.sd

    def q(self, s):
        return (np.searchsorted(self.s, s, side="right") + 1) / (len(self.s) + 2)


# ------------------------------------------------------------------------------------------------------- blocks
def train_mlp_block(X, y_local, n_cls, width=256, epochs=15, seed=0, lr=1e-3, wd=1e-4, bs=128):
    """Hidden layer of a d-width-n_cls MLP trained on ONE task; returns a frozen numpy feature map."""
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(X.shape[1], width), nn.ReLU(), nn.Linear(width, n_cls))
    Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y_local)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), bs):
            b = perm[i:i + bs]
            loss = nn.functional.cross_entropy(m(Xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    W1, b1 = m[0].weight.detach().numpy().astype(np.float64), m[0].bias.detach().numpy().astype(np.float64)
    return lambda Z: np.maximum(np.asarray(Z, np.float64) @ W1.T + b1, 0), (W1.size + b1.size)


def train_mlp_classifier(X, y, n_cls, width=512, epochs=20, seed=0, bs=256, wd=1e-4):
    """Evaluator-side witness / reference: an MLP on all data. Returns a predict function."""
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(X.shape[1], width), nn.ReLU(), nn.Linear(width, n_cls))
    Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=wd)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), bs):
            b = perm[i:i + bs]
            loss = nn.functional.cross_entropy(m(Xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()

    def pred(Z, bsz=4096):
        with torch.no_grad():
            return torch.cat([m(torch.as_tensor(Z[i:i + bsz], dtype=torch.float32)) for i in range(0, len(Z), bsz)]).numpy()
    return pred


def er_mlp(stream, d, n_cls, mem_items, width=256, epochs=10, seed=0, bs=128):
    """Replay baseline: one MLP d-width-n_cls trained task by task, minibatches = half current, half reservoir buffer
    (mem_items stored inputs). stream = list of (Xtr, ytr, eval_fn) ; returns accuracy matrix via eval callbacks."""
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(d, width), nn.ReLU(), nn.Linear(width, n_cls))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    bx, by, nb, seen = np.zeros((mem_items, d), np.float32), np.zeros(mem_items, np.int64), 0, 0
    rows = []
    for (X, y, ev) in stream:
        Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y)
        g = torch.Generator().manual_seed(seed + len(rows))
        for _ in range(epochs):
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), bs):
                b = perm[i:i + bs]
                xb, yb = Xt[b], yt[b]
                if nb:
                    j = rng.integers(0, nb, len(b))
                    xb = torch.cat([xb, torch.as_tensor(bx[j])]); yb = torch.cat([yb, torch.as_tensor(by[j])])
                loss = nn.functional.cross_entropy(m(xb), yb)
                opt.zero_grad(); loss.backward(); opt.step()
        for i in range(len(X)):                                  # reservoir sampling
            seen += 1
            if nb < mem_items:
                bx[nb] = X[i]; by[nb] = y[i]; nb += 1
            else:
                k = rng.integers(0, seen)
                if k < mem_items:
                    bx[k] = X[i]; by[k] = y[i]
        m.eval()
        with torch.no_grad():
            rows.append(ev(lambda Z: m(torch.as_tensor(Z, dtype=torch.float32)).numpy()))
        m.train()
    return rows


def pairwise_witness_error(Xs, n_train_frac=0.8, width=256, epochs=8, seed=0, pairs=None):
    """Plug-in information bound (HYPOTHESIS_CARDS_W2 §B): mean over task pairs of the balanced pairwise error of an
    MLP two-sample witness. Xs = list of (n_k, d) samples per task (evaluator side). Returns (mean, per-pair dict)."""
    rng = np.random.default_rng(seed)
    T = len(Xs)
    pairs = pairs or [(i, j) for i in range(T) for j in range(i + 1, T)]
    out = {}
    for (i, j) in pairs:
        A, B = Xs[i], Xs[j]
        n = min(len(A), len(B))
        pa, pb = rng.permutation(len(A))[:n], rng.permutation(len(B))[:n]
        k = int(n * n_train_frac)
        Xtr = np.concatenate([A[pa[:k]], B[pb[:k]]]); ytr = np.r_[np.zeros(k, int), np.ones(k, int)]
        f = train_mlp_classifier(Xtr, ytr, 2, width=width, epochs=epochs, seed=seed + 7 * i + j, bs=128)
        ea = (f(A[pa[k:]]).argmax(1) != 0).mean(); eb = (f(B[pb[k:]]).argmax(1) != 1).mean()
        out[f"{i}-{j}"] = float((ea + eb) / 2)
    return float(np.mean(list(out.values()))), out
