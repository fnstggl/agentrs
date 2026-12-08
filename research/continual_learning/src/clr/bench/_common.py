"""Shared building blocks for the E-B generators: random nonlinear mechanisms, descriptor embeddings, regions."""
from __future__ import annotations

import numpy as np

Array = np.ndarray


class TanhNet:
    """Fixed random two-layer tanh network g: R^d -> R^k (a "mechanism"). `freq` scales the first-layer weights
    (higher = more oscillatory / harder for fixed random features); outputs are normalised to unit RMS on
    N(0, I_d) inputs so every mechanism has comparable energy."""

    def __init__(self, rng: np.random.Generator, in_dim: int, out_dim: int = 1, hidden: int = 32,
                 freq: float = 1.5):
        self.W1 = rng.standard_normal((in_dim, hidden)) * (freq / np.sqrt(in_dim))
        self.b1 = rng.standard_normal(hidden) * 0.5
        self.W2 = rng.standard_normal((hidden, out_dim)) / np.sqrt(hidden)
        probe = rng.standard_normal((2048, in_dim))
        rms = float(np.sqrt((self._raw(probe) ** 2).mean()))
        self.W2 = self.W2 / max(rms, 1e-9)

    def _raw(self, x: Array) -> Array:
        return np.tanh(x @ self.W1 + self.b1) @ self.W2

    def __call__(self, x: Array) -> Array:
        return self._raw(np.asarray(x, np.float64))

    def params(self) -> dict:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2}


def random_orthogonal(rng: np.random.Generator, n: int) -> Array:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))[None, :]


def unit_vectors(rng: np.random.Generator, n: int, d: int, min_sep: float = 0.0, tries: int = 2000) -> Array:
    """n random unit vectors in R^d; optionally rejection-sampled so pairwise distances are >= min_sep."""
    out = []
    t = 0
    while len(out) < n:
        v = rng.standard_normal(d)
        v /= np.linalg.norm(v)
        t += 1
        if min_sep > 0 and t < tries and any(np.linalg.norm(v - u) < min_sep for u in out):
            continue
        out.append(v)
    return np.array(out)


def shell_around(rng: np.random.Generator, center: Array, std: float, n: int, r_lo: float, r_hi: float) -> Array:
    """Points at Mahalanobis radius in [r_lo, r_hi] (in units of std) around a Gaussian blob centre ("boundary")."""
    d = len(center)
    u = rng.standard_normal((n, d))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    # radius of a d-dim isotropic Gaussian is ~ sqrt(d); express the shell relative to that typical radius
    r = rng.uniform(r_lo, r_hi, n) * np.sqrt(d)
    return center[None] + std * r[:, None] * u


def gaussian_loglik(y: Array, mu: Array, sigma: float) -> Array:
    """Row-wise log N(y; mu, sigma^2 I) up to a constant."""
    y2 = np.asarray(y).reshape(len(y), -1)
    m2 = np.asarray(mu).reshape(len(mu), -1)
    return -0.5 * ((y2 - m2) ** 2).sum(axis=1) / max(sigma, 1e-12) ** 2


def softmax_rows(logw: Array) -> Array:
    m = logw.max(axis=1, keepdims=True)
    w = np.exp(logw - m)
    return w / w.sum(axis=1, keepdims=True)


def best_linear_r2(X_fit: Array, Y_fit: Array, X_eval: Array, Y_eval: Array, lam: float = 1e-8) -> float:
    """R^2 on (X_eval, Y_eval) of the least-squares affine fit on (X_fit, Y_fit) (a representability ceiling)."""
    from ..core import score
    A = np.concatenate([X_fit, np.ones((len(X_fit), 1))], 1)
    W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y_fit.reshape(len(Y_fit), -1))
    Ae = np.concatenate([X_eval, np.ones((len(X_eval), 1))], 1)
    return score("regression", Ae @ W, Y_eval)
