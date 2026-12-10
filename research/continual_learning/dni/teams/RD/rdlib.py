"""Team RD library: immutable feature families, exact cumulative ridge heads, statistic transport, probes.

Everything here is discovery-mode code (train / validation splits only, via dni.lab.streams).

Notation (row convention): a feature row z (1 x D) is augmented with a leading 1 -> z_aug (1 x (D+1)).
Cumulative ridge statistics over the augmented features: S = sum z_aug^T z_aug, B = sum z_aug^T y_onehot, n.
Head: W = (S + lam * P)^{-1} B with P = diag(0, 1, ..., 1) (bias unpenalised).

Transport of statistics when a representation changes (see THEORY.md):
  * block growth z' = [z, g]: the missing pre-birth blocks C = sum g z_aug^T, G = sum g g^T, H = sum g y^T are
      - "zero":   C = G = H = 0                           (exact iff g = 0 on the history; Thm 7.2a/b)
      - "lin":    g ~ z_aug T fitted on CURRENT data; C = T^T S, G = T^T S T, H = T^T B   (exact iff g = z_aug T on history)
      - "linN":   "lin" + n_old * Sigma_e on G (residual treated as label-independent noise; unbiased iff e is
                  independent of (z, y) on the history with the current-data covariance)
      - "oracle": recomputed on the archive (exact backfill; needs the data)
  * re-parametrisation z' = f(z) (fine-tuned encoder): z'_aug ~ z_aug A, A = [[1, b], [0, T]] fitted on current data;
      S' = A^T S A (+ n_old Sigma_e), B' = A^T B.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))   # research/continual_learning
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

torch.set_num_threads(1)

MEAN = np.array([0.507, 0.487, 0.441], np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.267, 0.256, 0.276], np.float32).reshape(1, 3, 1, 1)


def to_t(x_uint8: np.ndarray) -> torch.Tensor:
    x = x_uint8.reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    return torch.from_numpy((x - MEAN) / STD)


# ----------------------------------------------------------------------------------------------------------------
# networks
# ----------------------------------------------------------------------------------------------------------------
class Family(nn.Module):
    """A 3-conv feature family. With n_prev > 0 and lateral=True it receives the (frozen) layer-1 / layer-2 maps of all
    earlier families through 1x1 lateral adapters (progressive-net style, but task-agnostic and single-head)."""

    def __init__(self, c: int = 16, pool: int = 2, n_prev: int = 0, c_prev: int = 16, lateral: bool = False):
        super().__init__()
        self.c, self.pool, self.lateral = c, pool, lateral and n_prev > 0
        self.conv1 = nn.Conv2d(3, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, 2 * c, 3, padding=1)
        self.conv3 = nn.Conv2d(2 * c, 4 * c, 3, padding=1)
        if self.lateral:
            self.u2 = nn.Conv2d(n_prev * c_prev, 2 * c, 1, bias=False)
            self.u3 = nn.Conv2d(n_prev * 2 * c_prev, 4 * c, 1, bias=False)
            nn.init.zeros_(self.u2.weight)   # function-preserving start: lateral paths begin silent
            nn.init.zeros_(self.u3.weight)
        self.dim = 4 * c * pool * pool
        self.register_buffer("scale", torch.ones(()))   # fixed at birth (RMS of features on birth data)

    def forward(self, x, prev=None):
        h1 = F.max_pool2d(F.relu(self.conv1(x)), 2)
        a2 = self.conv2(h1)
        if self.lateral:
            a2 = a2 + self.u2(torch.cat([p[0] for p in prev], 1))
        h2 = F.max_pool2d(F.relu(a2), 2)
        a3 = self.conv3(h2)
        if self.lateral:
            a3 = a3 + self.u3(torch.cat([p[1] for p in prev], 1))
        h3 = F.relu(a3)
        z = F.adaptive_avg_pool2d(h3, self.pool).flatten(1) / self.scale
        return z, (h1, h2)


class Bank(nn.Module):
    """Immutable feature families phi = [phi_0, ..., phi_t]; all but the newest are frozen (requires_grad False)."""

    def __init__(self):
        super().__init__()
        self.fams = nn.ModuleList()

    def forward_maps(self, x, upto=None):
        zs, maps = [], []
        fams = self.fams if upto is None else self.fams[:upto]
        for f in fams:
            z, m = f(x, maps if f.lateral else None)
            zs.append(z)
            maps.append(m)
        return zs, maps


@torch.no_grad()
def feats(fn, X: np.ndarray, bs: int = 500) -> np.ndarray:
    out = []
    for i in range(0, len(X), bs):
        out.append(fn(to_t(X[i:i + bs])).numpy())
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 0), np.float32)


def augment(xb: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random horizontal flip + random 4-pixel-padded crop (cheap, standard)."""
    n = xb.shape[0]
    flip = torch.rand(n, generator=gen) < 0.5
    xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
    pad = F.pad(xb, (4, 4, 4, 4), mode="reflect")
    i, j = torch.randint(0, 9, (2,), generator=gen).tolist()
    return pad[:, :, i:i + 32, j:j + 32]


# ----------------------------------------------------------------------------------------------------------------
# exact cumulative ridge statistics + transport
# ----------------------------------------------------------------------------------------------------------------
def aug1(Z: np.ndarray) -> np.ndarray:
    return np.concatenate([np.ones((len(Z), 1), Z.dtype), Z], 1)


class Stats:
    """Cumulative ridge statistics over augmented features (float64). n_cls output columns (global labels)."""

    def __init__(self, D: int, n_cls: int = 100):
        self.S = np.zeros((D + 1, D + 1))
        self.B = np.zeros((D + 1, n_cls))
        self.n = 0
        self.n_cls = n_cls

    def copy(self):
        s = Stats(0, self.n_cls)
        s.S, s.B, s.n = self.S.copy(), self.B.copy(), self.n
        return s

    def add(self, Z: np.ndarray, y: np.ndarray):
        Za = aug1(Z.astype(np.float64))
        self.S += Za.T @ Za
        Y = np.zeros((len(y), self.n_cls))
        Y[np.arange(len(y)), y] = 1.0
        self.B += Za.T @ Y
        self.n += len(y)

    def grow(self, mode: str, d: int, Zcur_old=None, Gcur=None, eps: float = 1e-3):
        """Append a block of d new features; fill the pre-birth blocks according to `mode` (see module doc).
        Zcur_old (n x D) / Gcur (n x d): current-task features (old blocks / new block) used to fit the transport."""
        D1 = self.S.shape[0]
        S2 = np.zeros((D1 + d, D1 + d))
        B2 = np.zeros((D1 + d, self.n_cls))
        S2[:D1, :D1] = self.S
        B2[:D1] = self.B
        info = {}
        if mode in ("lin", "linN") and self.n > 0:
            Za = aug1(Zcur_old.astype(np.float64))
            G = Gcur.astype(np.float64)
            A = Za.T @ Za
            A[np.arange(1, D1), np.arange(1, D1)] += eps * len(Za)
            T = np.linalg.solve(A, Za.T @ G)                       # (D1 x d)
            C = T.T @ self.S                                       # (d x D1)
            Gb = T.T @ self.S @ T
            E = G - Za @ T
            info["resid_frac"] = float((E ** 2).sum() / max(((G - G.mean(0)) ** 2).sum(), 1e-12))
            if mode == "linN":
                Gb = Gb + self.n * (E.T @ E) / len(E)
            S2[D1:, :D1] = C
            S2[:D1, D1:] = C.T
            S2[D1:, D1:] = Gb
            B2[D1:] = T.T @ self.B
        elif mode == "zero" or self.n == 0:
            pass
        else:
            raise ValueError(mode)
        self.S, self.B = S2, B2
        return info

    def set_oracle_block(self, Zold_full: np.ndarray, yold: np.ndarray):
        """Replace the whole statistic by the exact backfill over archived features (oracle)."""
        n_prev = self.n
        self.S = np.zeros((Zold_full.shape[1] + 1,) * 2)
        self.B = np.zeros((Zold_full.shape[1] + 1, self.n_cls))
        self.n = 0
        self.add(Zold_full, yold)
        assert self.n == n_prev

    def transport(self, Zprev_cur: np.ndarray, Znew_cur: np.ndarray, noise: bool, eps: float = 1e-3):
        """Re-parametrisation transport: fit z_new_aug ~ z_prev_aug A on current data; S <- A^T S A (+ n Sigma_e)."""
        Za = aug1(Zprev_cur.astype(np.float64))
        Zn = Znew_cur.astype(np.float64)
        D1 = Za.shape[1]
        M = Za.T @ Za
        M[np.arange(1, D1), np.arange(1, D1)] += eps * len(Za)
        T = np.linalg.solve(M, Za.T @ Zn)                         # (D1 x Dn)
        A = np.zeros((D1, Zn.shape[1] + 1))
        A[0, 0] = 1.0
        A[:, 1:] = T
        S = A.T @ self.S @ A
        E = Zn - Za @ T
        rf = float((E ** 2).sum() / max(((Zn - Zn.mean(0)) ** 2).sum(), 1e-12))
        if noise:
            S[1:, 1:] += self.n * (E.T @ E) / len(E)
        self.S, self.B = S, A.T @ self.B
        return {"resid_frac": rf}


def solve(stats: Stats, lam: float, classes) -> np.ndarray:
    cls = np.asarray(classes)
    P = np.eye(stats.S.shape[0])
    P[0, 0] = 1e-8
    return np.linalg.solve(stats.S + lam * P, stats.B[:, cls])


def predict(W: np.ndarray, Z: np.ndarray, classes) -> np.ndarray:
    return np.asarray(classes)[np.argmax(aug1(Z.astype(np.float64)) @ W, 1)]


# ----------------------------------------------------------------------------------------------------------------
# held-out-class probe (representation quality on classes never trained)
# ----------------------------------------------------------------------------------------------------------------
def _ridge_eval_grid(Ftr, ytr, Fte, yte, lams, n_cls):
    """Ridge with bias on standardised features, for every lambda in `lams`; returns accuracy per lambda.
    Uses the eigendecomposition of the smaller Gram side so the whole grid costs one factorisation."""
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    A = ((Ftr - mu) / sd).astype(np.float64)
    Bt = ((Fte - mu) / sd).astype(np.float64)
    Y = np.zeros((len(ytr), n_cls))
    Y[np.arange(len(ytr)), ytr] = 1.0
    ym = Y.mean(0)
    Yc = Y - ym
    n, d = A.shape
    accs = []
    if d <= n:
        ev, Q = np.linalg.eigh(A.T @ A)
        QtAtY = Q.T @ (A.T @ Yc)
        BQ = Bt @ Q
        for lam in lams:
            pred = BQ @ (QtAtY / (ev + lam * n)[:, None]) + ym
            accs.append(float((pred.argmax(1) == yte).mean()))
    else:
        ev, Q = np.linalg.eigh(A @ A.T)
        QtY = Q.T @ Yc
        BAtQ = (Bt @ A.T) @ Q
        for lam in lams:
            pred = BAtQ @ (QtY / (ev + lam * n)[:, None]) + ym
            accs.append(float((pred.argmax(1) == yte).mean()))
    return np.array(accs)


def probe(Ftr, ytr, Fva, yva, rng, lams=(1e-4, 1e-3, 1e-2, 1e-1, 1.0)):
    """Lambda chosen by a 4:1 split of the probe's TRAIN data; then refit on all train data; score on val."""
    cls, yt = np.unique(ytr, return_inverse=True)
    yv = np.searchsorted(cls, yva)
    k = len(cls)
    perm = rng.permutation(len(yt))
    cut = int(0.8 * len(yt))
    a = _ridge_eval_grid(Ftr[perm[:cut]], yt[perm[:cut]], Ftr[perm[cut:]], yt[perm[cut:]], lams, k)
    best = lams[int(np.argmax(a))]
    return float(_ridge_eval_grid(Ftr, yt, Fva, yv, [best], k)[0]), best


def kshot_probe(Ftr, ytr, Fva, yva, k, draws, seed, lam=1e-1):
    rng = np.random.default_rng(seed)
    cls, yt = np.unique(ytr, return_inverse=True)
    yv = np.searchsorted(cls, yva)
    out = []
    for _ in range(draws):
        idx = np.concatenate([rng.choice(np.flatnonzero(yt == c), k, replace=False) for c in range(len(cls))])
        out.append(_ridge_eval_grid(Ftr[idx], yt[idx], Fva, yv, [lam], len(cls))[0])
    return float(np.mean(out))


def nparams(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


class Timer:
    def __init__(self):
        self.t0 = time.process_time()

    def __call__(self):
        return time.process_time() - self.t0
