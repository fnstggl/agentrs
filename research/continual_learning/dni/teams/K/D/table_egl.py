"""Simplest-explanation probe for EGL: the same explain / grow / defer / macro loop with NO neural network and NO
gradient anywhere. Every module is a 216-entry radius-1 lookup table filled by counting (majority label per window of
the prefix's hard output), i.e. exactly the `_table_screen` statistic EGL already uses to choose hypotheses.

Only growth level 0 (prefix + NEW) is kept: in Team D's own calib / shuffled runs every accepted growth event used it
(recompute.py §4: 40/40, 39/39, 42/42). If TableEGL matches EGL, the neural module and its gradient fit are decorative
on T2-TAPE: the result is enumerative program synthesis over a lookup-table DSL whose primitive class is the
generator's.

D's EGL class is imported and subclassed, never modified.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch
import torch.nn as nn

from dni.teams.D.learner.egl import EGL, onehot

torch.set_num_threads(1)


class TableMod(nn.Module):
    """radius-1 lookup table on the tape interface: p (n, V, L) distributions -> logits (n, V, L).
    On one-hot inputs this is an exact table lookup; on soft inputs it marginalises over the window distribution."""

    def __init__(self, V, logp):
        super().__init__()
        self.V = V
        self.register_buffer("logp", torch.as_tensor(logp, dtype=torch.float32))   # (V, V, V, V): a, b, c -> out

    def forward(self, p):
        a = torch.roll(p, 1, dims=2)        # x_{i-1}
        c = torch.roll(p, -1, dims=2)       # x_{i+1}
        prob = torch.einsum("nai,nbi,nci,abco->noi", a, p, c, self.logp.exp())
        return torch.log(prob.clamp_min(1e-9))


def _codes(p, V):
    t = p.argmax(1).numpy()
    return (np.roll(t, 1, axis=1) * V + t) * V + np.roll(t, -1, axis=1)


def fit_table(pin, y, V, alpha=0.05):
    code = _codes(pin, V).ravel()
    cnt = np.zeros((V ** 3, V))
    np.add.at(cnt, (code, y.numpy().ravel()), 1.0)
    prob = (cnt + alpha) / (cnt.sum(1, keepdims=True) + alpha * V)
    return np.log(prob).reshape(V, V, V, V)


class TableEGL(EGL):
    def _grow(self, X, Y):
        n = len(X)
        idx = self.rng.permutation(n)
        nva = max(2, n // 4)
        va, tr = idx[:nva], idx[nva:]
        p_tr, p_va = onehot(X[tr], self.V), onehot(X[va], self.V)
        ytr, yva = torch.from_numpy(Y[tr]), torch.from_numpy(Y[va])
        mods = list(range(len(self.mods)))
        hyps = [pre for k in range(self.d_max) for pre in itertools.product(mods, repeat=k)]
        best, tried = None, 0
        for pre in hyps:
            tried += 1
            ptr, pva = self._prefix_out(pre, p_tr), self._prefix_out(pre, p_va)
            sc = self._table_screen(ptr, ytr, pva, yva)
            if best is None or sc > best[0] + 1e-9:
                best = (sc, pre, ())
        if best is None or best[0] < self.tau_grow:
            return (None if best is None else (best[0], best[1], (), None)), tried
        pre = best[1]
        p_all = torch.cat([self._prefix_out(pre, p_tr), self._prefix_out(pre, p_va)])
        y_all = torch.cat([ytr, yva])
        mod = TableMod(self.V, fit_table(p_all, y_all, self.V))
        return (best[0], pre, (), mod), tried

    def stats(self):
        st = super().stats()
        st["total_params"] = int(self.V ** 4 * len(self.mods))       # table entries (log-probs), counted generously
        st["active_params_per_depth"] = int(self.V ** 4)
        st["module"] = "lookup table (counting, no gradient)"
        return st
