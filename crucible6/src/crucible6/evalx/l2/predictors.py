"""Predictors behind ONE scoring interface: ``predict(batch: isolation.LearnerQueryBatch) -> probs [B, A, V, V, C,
n_bins]``, a distribution over the learner's own coarse observation bins of every window cell and grid channel after
the batch's h planned ticks (the contract v4 7.2 PL.predict output). The scorer reads the registered cells and channels
of the queried slot; a predictor is never told which.

* `LearnerPredictor`: a learner's PL.predict on a frozen snapshot (rec_state None; the history carries first flags).
* `UniformPredictor` ("random"): 1 / n_bins everywhere.
* `PersistencePredictor`: "nothing changes": the bins of the last observation, smoothed: (1 - eps) one-hot
  + eps / n_bins.
* `MarginalPredictor`: bin frequencies over a TRAINING-pool transition store, per store target cell, channel and h
  (``conditional=False``), or conditional on the cell's current bin (``conditional=True``); not plan-conditional.
* `KNNPredictor`: episodic k-NN over a training-pool transition store, keyed by (own planned actions, current bins at
  the store's key cells): neighbours ranked by the number of plan positions that differ from the stored own actions,
  then by the L1 distance between bin vectors (channels constant over the store dropped); the prediction is the
  smoothed histogram of the k neighbours' future bins at horizon h.
Store-based predictors cover only the store's target cells; elsewhere they return uniform (`covers`).
"""
from __future__ import annotations

import numpy as np

from .isolation import LearnerQueryBatch
from .spec import obs_bins_np
from .store import MISSING, TransitionStore


def _shape(batch: LearnerQueryBatch, n_bins: int) -> tuple:
    return (batch.B,) + tuple(batch.grid.shape[2:]) + (int(n_bins),)


class LearnerPredictor:
    def __init__(self, PL, ls_snapshot, name: str = "learner"):
        if not getattr(PL, "predictive", False):
            raise ValueError("this learner declares no prediction head (P is reported n/a, contract v4 7.2)")
        self.PL, self.ls, self.name = PL, ls_snapshot, name
        self.n_bins = int(PL.pred[2])

    def covers(self, cells) -> bool:
        return True

    def predict(self, batch: LearnerQueryBatch) -> np.ndarray:
        out = self.PL.predict(self.ls, batch.obs_history(), None, batch.plan, batch.h, first=batch.first)
        return np.asarray(out["probs"])


class UniformPredictor:
    name = "uniform"

    def __init__(self, n_bins: int = 4):
        self.n_bins = int(n_bins)

    def covers(self, cells) -> bool:
        return True

    def predict(self, batch):
        return np.full(_shape(batch, self.n_bins), 1.0 / self.n_bins, np.float32)


class PersistencePredictor:
    name = "persistence"

    def __init__(self, n_bins: int = 4, eps: float = 0.03):
        self.n_bins, self.eps = int(n_bins), float(eps)

    def covers(self, cells) -> bool:
        return True

    def predict(self, batch):
        cur = obs_bins_np(batch.grid[-1], self.n_bins)                        # [B, A, V, V, C]
        return (np.eye(self.n_bins, dtype=np.float32)[cur] * (1.0 - self.eps) + self.eps / self.n_bins)


class _StoreBased:
    def __init__(self, store: TransitionStore, cfg=None):
        if cfg is not None:
            store.check_cfg(cfg)
        self.store = store
        self.n_bins = int(store.header["n_bins"])
        self.horizons = store.horizons
        self.tcells = store.target_cells
        self.kcells = store.key_cells

    def covers(self, cells) -> bool:
        return all(tuple(c) in self.tcells for c in cells)

    def _cur_bins(self, batch, cells):
        g = batch.grid[-1]                                                     # [B, A, V, V, C]
        ci = np.asarray([c[0] for c in cells])
        cj = np.asarray([c[1] for c in cells])
        return obs_bins_np(g[:, :, ci, cj], self.n_bins)                       # [B, A, n, C]

    def _put(self, out, vals):
        """vals [B, A, n_tgt, C, nb] into the full [B, A, V, V, C, nb] output at the store's target cells."""
        for t, (i, j) in enumerate(self.tcells):
            out[:, :, i, j] = vals[:, :, t]
        return out


class MarginalPredictor(_StoreBased):
    def __init__(self, store: TransitionStore, cfg=None, conditional: bool = False, alpha: float = 0.5):
        super().__init__(store, cfg)
        self.conditional, self.alpha = bool(conditional), float(alpha)
        self.name = "marginal_conditional" if conditional else "marginal"
        nb = self.n_bins
        fb = store.future_bins                                                 # [N, n_h, n_tgt, C]
        n_h, nt, C = fb.shape[1:]
        if conditional:
            if not all(c in self.kcells for c in self.tcells):
                raise ValueError("a conditional marginal needs the target cells among the store's key cells")
            kidx = [self.kcells.index(c) for c in self.tcells]
            cur = store.key_bins[:, kidx]                                       # [N, n_tgt, C]
            tab = np.full((n_h, nt, C, nb, nb), self.alpha, np.float64)
            for hi in range(n_h):
                ok = fb[:, hi] != MISSING                                       # [N, n_tgt, C]
                for t in range(nt):
                    for c in range(C):
                        m = ok[:, t, c]
                        np.add.at(tab[hi, t, c], (cur[m, t, c].astype(np.int64), fb[m, hi, t, c].astype(np.int64)), 1)
        else:
            tab = np.full((n_h, nt, C, nb), self.alpha, np.float64)
            for hi in range(n_h):
                for b in range(nb):
                    tab[hi, ..., b] += (fb[:, hi] == b).sum(0)
        self.table = (tab / tab.sum(-1, keepdims=True)).astype(np.float32)

    def predict(self, batch):
        out = np.full(_shape(batch, self.n_bins), 1.0 / self.n_bins, np.float32)
        hi = self.horizons.index(int(batch.h))
        if self.conditional:
            cur = self._cur_bins(batch, self.tcells)                           # [B, A, n_tgt, C]
            nt, C = cur.shape[2:]
            tab = self.table[hi]                                               # [n_tgt, C, nb, nb]
            vals = tab[np.arange(nt)[None, None, :, None], np.arange(C)[None, None, None, :], cur]
        else:
            vals = np.broadcast_to(self.table[hi], (batch.B, out.shape[1]) + self.table[hi].shape)
        return self._put(out, vals)


class KNNPredictor(_StoreBased):
    name = "knn"

    def __init__(self, store: TransitionStore, cfg=None, k: int = 16, alpha: float = 0.5):
        super().__init__(store, cfg)
        self.k, self.alpha = int(k), float(alpha)
        kb = store.key_bins.reshape(len(store), -1)
        self.active = np.nonzero(kb.max(0) != kb.min(0))[0] if len(store) else np.zeros(0, np.int64)
        self.keys = kb[:, self.active].astype(np.int16)                        # [N, d]

    def _neighbours(self, plan: tuple, keys_q: np.ndarray, hi: int) -> np.ndarray:
        """indices [nq, k'] of the k nearest stored transitions with a future at horizon index hi."""
        h = len(plan)
        ok = np.nonzero(self.store.future_bins[:, hi, 0, 0] != MISSING)[0]
        if ok.size == 0:
            return np.zeros((keys_q.shape[0], 0), np.int64)
        mis = (self.store.actions[ok, :h] != np.asarray(plan, np.int16)[None]).sum(1)
        levels = np.sort(np.unique(mis))
        cum = np.cumsum([int((mis == m).sum()) for m in levels])
        m_star = levels[min(int(np.searchsorted(cum, self.k)), len(levels) - 1)]
        sub = ok[mis <= m_star]
        msub = mis[mis <= m_star].astype(np.int64)
        kk = min(self.k, sub.size)
        out = np.zeros((keys_q.shape[0], kk), np.int64)
        ks = self.keys[sub]
        for s in range(0, keys_q.shape[0], 64):
            q = keys_q[s:s + 64]
            d = np.abs(q[:, None, :] - ks[None]).sum(-1).astype(np.int64)                  # [nq, n_sub]
            score = msub[None] * (1 << 20) + d
            idx = np.argpartition(score, kk - 1, axis=1)[:, :kk] if kk < sub.size else np.tile(np.arange(sub.size),
                                                                                                (q.shape[0], 1))
            out[s:s + 64] = sub[idx]
        return out

    def predict(self, batch):
        out = np.full(_shape(batch, self.n_bins), 1.0 / self.n_bins, np.float32)
        if len(self.store) == 0:
            return out
        hi = self.horizons.index(int(batch.h))
        B, A = batch.plan.shape[:2]
        cur = self._cur_bins(batch, self.kcells).reshape(B, A, -1)[..., self.active].astype(np.int16)
        nb = self.n_bins
        vals = np.zeros((B, A) + self.store.future_bins.shape[2:] + (nb,), np.float32)
        groups: dict = {}
        for b in range(B):
            for a in range(A):
                groups.setdefault(tuple(int(x) for x in batch.plan[b, a]), []).append((b, a))
        for plan, members in groups.items():
            bi = np.asarray([m[0] for m in members])
            ai = np.asarray([m[1] for m in members])
            nbr = self._neighbours(plan, cur[bi, ai], hi)                      # [nq, k']
            fut = self.store.future_bins[nbr, hi].astype(np.int64)            # [nq, k', n_tgt, C]
            cnt = np.stack([(fut == v).sum(1) for v in range(nb)], -1).astype(np.float64) + self.alpha
            vals[bi, ai] = (cnt / cnt.sum(-1, keepdims=True)).astype(np.float32)
        return self._put(out, vals)
