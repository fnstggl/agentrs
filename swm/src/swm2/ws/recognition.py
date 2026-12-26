"""Recognition model: generic task features -> task-conditioned PCFG weights (numpy, trained from scratch).

A 1-hidden-layer MLP outputs one log-weight per production of the current library (all colour literals share one
output, LIT). Within each return type the outputs are a softmax, i.e. the network predicts the probability that a
node of type T in this task's program uses production p. Training maximises the likelihood of the productions used
by the target programs (count-weighted per-type cross-entropy), exactly the quantity the enumerator's cost uses.
At inference the predicted distribution is mixed with the unconditional (base) grammar: P = (1-eps) P_net + eps P_base.
"""
from __future__ import annotations

import math
import time
from collections import Counter

import numpy as np

from . import dsl
from .program import LIT


def vocab_of(reg) -> tuple[list[str], dict[str, str]]:
    """Production names (colour literals collapsed to LIT) and their return types; 'x' included."""
    voc, typ = ["x"], {"x": "G"}
    lit = False
    for n, p in reg.prims.items():
        if dsl.is_color_lit(n):
            lit = True
            continue
        voc.append(n)
        typ[n] = p.ret
    if lit:
        voc.append(LIT)
        typ[LIT] = "C"
    return voc, typ


def counts_of(expr_names: list) -> Counter:
    c = Counter()
    for n in expr_names:
        c[LIT if dsl.is_color_lit(n) else n] += 1
    return c


class Recognizer:
    def __init__(self, vocab: list, types: dict, d_in: int, hidden: int = 64, seed: int = 0):
        self.vocab = list(vocab)
        self.types = dict(types)
        self.idx = {n: i for i, n in enumerate(self.vocab)}
        self.d_in, self.hidden, self.seed = d_in, hidden, seed
        self.groups = {}
        for n, t in self.types.items():
            self.groups.setdefault(t, []).append(self.idx[n])
        self.groups = {t: np.array(sorted(v)) for t, v in self.groups.items()}
        rng = np.random.default_rng(seed)
        V = len(self.vocab)
        self.W1 = rng.normal(0, 1 / math.sqrt(d_in), (d_in, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 0.01, (hidden, V))
        self.b2 = np.zeros(V)
        self.mu = np.zeros(d_in)
        self.sd = np.ones(d_in)
        self.info: dict = {}

    # ---- model
    def _forward(self, X):
        Z = (X - self.mu) / self.sd
        H = np.tanh(Z @ self.W1 + self.b1)
        return Z, H, H @ self.W2 + self.b2

    def _logsoftmax_groups(self, L):
        out = np.empty_like(L)
        for t, ix in self.groups.items():
            s = L[:, ix]
            m = s.max(1, keepdims=True)
            out[:, ix] = s - m - np.log(np.exp(s - m).sum(1, keepdims=True))
        return out

    def fit(self, X: np.ndarray, C: np.ndarray, w: np.ndarray | None = None, epochs: int = 400, lr: float = 0.01,
            l2: float = 1e-4) -> dict:
        """X: (N, d) features, C: (N, V) production counts, w: (N,) example weights. Full-batch Adam."""
        t0 = time.process_time()
        N = len(X)
        w = np.ones(N) if w is None else w
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2, eps = 0.9, 0.999, 1e-8
        wsum = w.sum()
        hist = []
        for ep in range(1, epochs + 1):
            Z, H, L = self._forward(X)
            LS = self._logsoftmax_groups(L)
            P = np.exp(LS)
            G = np.zeros_like(L)
            loss = 0.0
            for t, ix in self.groups.items():
                Ct = C[:, ix]
                Nt = Ct.sum(1, keepdims=True)
                G[:, ix] = Nt * P[:, ix] - Ct
                loss -= float((w[:, None] * Ct * LS[:, ix]).sum())
            G *= (w / wsum)[:, None]
            loss /= wsum
            gW2 = H.T @ G + l2 * self.W2
            gb2 = G.sum(0)
            dH = (G @ self.W2.T) * (1 - H ** 2)
            gW1 = Z.T @ dH + l2 * self.W1
            gb1 = dH.sum(0)
            for i, (p, g) in enumerate(zip(params, [gW1, gb1, gW2, gb2])):
                m[i] = b1 * m[i] + (1 - b1) * g
                v[i] = b2 * v[i] + (1 - b2) * g * g
                p -= lr * (m[i] / (1 - b1 ** ep)) / (np.sqrt(v[i] / (1 - b2 ** ep)) + eps)
            if ep == 1 or ep % 100 == 0 or ep == epochs:
                hist.append((ep, round(loss, 4)))
        self.info = {"n": int(N), "epochs": epochs, "loss": hist, "cpu": time.process_time() - t0}
        return self.info

    def nll(self, X, C) -> float:
        _, _, L = self._forward(X)
        LS = self._logsoftmax_groups(L)
        return float(-(C * LS).sum() / max(1, len(X)))

    def predict_logp(self, x: np.ndarray) -> dict:
        """Per-production log-probabilities within type for one task."""
        _, _, L = self._forward(x[None, :])
        LS = self._logsoftmax_groups(L)[0]
        return {n: float(LS[i]) for i, n in enumerate(self.vocab)}

    def task_logw(self, x: np.ndarray, base_logp: dict, eps: float = 0.1) -> dict:
        """Mixed per-type distribution as log-weights for Grammar (normalised within type by Grammar itself)."""
        lp = self.predict_logp(x)
        out = {}
        for n in self.vocab:
            pn = math.exp(lp[n])
            pb = math.exp(base_logp.get(n, -20.0))
            out[n] = math.log((1 - eps) * pn + eps * pb + 1e-12)
        return out

    # ---- persistence
    def to_dict(self) -> dict:
        return {"vocab": self.vocab, "types": self.types, "d_in": self.d_in, "hidden": self.hidden,
                "seed": self.seed, "W1": self.W1.tolist(), "b1": self.b1.tolist(), "W2": self.W2.tolist(),
                "b2": self.b2.tolist(), "mu": self.mu.tolist(), "sd": self.sd.tolist(), "info": self.info}

    @staticmethod
    def from_dict(d: dict) -> "Recognizer":
        r = Recognizer(d["vocab"], d["types"], d["d_in"], d["hidden"], d["seed"])
        for k in ("W1", "b1", "W2", "b2", "mu", "sd"):
            setattr(r, k, np.array(d[k], dtype=np.float64))
        r.info = d.get("info", {})
        return r
