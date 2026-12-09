"""Labelled (keyed) mechanism learner — the LEVEL-1 upper bound of DIRECTIVE Part 5 §15 (ground-truth parents AND
mechanism identity), used as a separately reported diagnostic, never pooled with label-free results.

One NIG model per (output j, key) over the declared parent set of j (same immutable feature bank as MechLearner).
Keys come either from a public one-hot id block inside x (E-B10 level 1 declares it public: ``id_chunks``) or from an
evaluator-side oracle (``set_keys``; PRIVILEGED, e.g. E-B4's true slot assignment).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .features import FeatureBank, Standardizer
from .nig import NIG


class LabelledMechLearner:
    def __init__(self, in_dim: int, out_dim: int, parents: list, inputs: Optional[list] = None,
                 id_chunks: Optional[list] = None, shared: Optional[list] = None, n_rff: int = 128, ls: float = 1.5,
                 alpha: float = 1e-2, a0: float = 3.0, b0_frac: float = 0.01, n_std: int = 64, seed: int = 0,
                 name: str = "labelled-L1"):
        self.in_dim, self.out_dim = int(in_dim), int(out_dim)
        self.shared = None if shared is None else [np.asarray(c, int) for c in shared]
        self.inputs = np.asarray(inputs if inputs is not None else range(in_dim), int)
        self.parents = [tuple(int(p) for p in P) for P in parents]       # indices into the aligned input
        self.id_chunks = None if id_chunks is None else [np.asarray(c, int) for c in id_chunks]
        self.fb = FeatureBank(n_rff, ls, seed)
        self.alpha, self.a0, self.b0_frac, self.n_std = alpha, a0, b0_frac, n_std
        self.std = Standardizer()
        self.models: dict = {}
        self.buf_x, self.buf_y, self.buf_k = [], [], []
        self.b0 = None
        self.keys_override = None
        self.name = name

    def set_keys(self, keys):
        """PRIVILEGED (oracle) keys (n, out_dim) for the next observe / predict call."""
        self.keys_override = None if keys is None else np.asarray(keys)

    def _keys(self, X):
        if self.keys_override is not None:
            return self.keys_override
        K = np.zeros((len(X), self.out_dim), int)
        for j in range(self.out_dim):
            K[:, j] = np.argmax(X[:, self.id_chunks[j]], 1)
        return K

    def _al(self, j, X):
        cols = self.shared[j] if self.shared is not None else self.inputs
        return self.std(X[:, cols])

    def end_task(self, task_id=None):
        return None

    def observe(self, x, y, task_id=None):
        X = np.asarray(x, float)
        Y = np.asarray(y, float).reshape(len(X), -1)
        K = self._keys(X)
        if self.b0 is None:
            self.buf_x.append(X)
            self.buf_y.append(Y)
            self.buf_k.append(K)
            if sum(len(b) for b in self.buf_x) < self.n_std:
                return
            X = np.concatenate(self.buf_x)
            Y = np.concatenate(self.buf_y)
            K = np.concatenate(self.buf_k)
            al = np.concatenate([X[:, self.shared[j]] for j in range(self.out_dim)]) if self.shared is not None \
                else X[:, self.inputs]
            self.std.fit(al)
            self.b0 = self.a0 * self.b0_frac * float(np.mean(np.var(Y, 0)))
        for j in range(self.out_dim):
            Phi = self.fb(self._al(j, X), self.parents[j])
            for k in np.unique(K[:, j]):
                key = (int(k),) if self.shared is not None else (j, int(k))
                m = K[:, j] == k
                if key not in self.models:
                    self.models[key] = NIG(Phi.shape[1], self.alpha, self.a0, self.b0)
                self.models[key].add(Phi[m], Y[m, j])

    def predict(self, x, task_id=None):
        X = np.asarray(x, float)
        out = np.zeros((len(X), self.out_dim))
        if self.b0 is None:
            return out
        K = self._keys(X)
        for j in range(self.out_dim):
            Phi = self.fb(self._al(j, X), self.parents[j])
            for k in np.unique(K[:, j]):
                key = (int(k),) if self.shared is not None else (j, int(k))
                m = K[:, j] == k
                if key in self.models:
                    out[m, j] = self.models[key].mean(Phi[m])
        return out

    def n_modules(self, which="all"):
        return len(self.models)

    def resources(self):
        fl = sum(s.F * s.F + s.F + 2 for s in self.models.values())
        return {"persistent_bytes": int(8 * fl), "n_versions": len(self.models)}
