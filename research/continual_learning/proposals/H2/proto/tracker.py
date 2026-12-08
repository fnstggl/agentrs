"""Evaluator-side bitwise retention tracking (never part of a learner's persistent state).

`Tracked(learner)` wraps a learner for clr.core.run_stream: after every observe/end_task it harvests the probes the
learner just protected (`learner.last_protected = (X, y_at_protection)`) and stores their inputs and output BITS.
`check()` re-evaluates all protected probes (in deliberately irregular chunk sizes, so batch-composition dependence
would show up) and compares the uint64 bit patterns.
"""
from __future__ import annotations

import hashlib
from typing import Optional

import numpy as np


def bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, np.float64).view(np.uint64)


def sha_of(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, np.float64).tobytes()).hexdigest()


class Tracked:
    def __init__(self, inner, chunk_pattern=(4096, 1, 3, 777), max_probes: int = 0, seed: int = 0,
                 record_all: bool = False, addr_fn=None):
        """record_all: ignore the learner's own protection and record EVERY training input of a task at end_task
        (used for learners without a protection mechanism, to measure what would have been retained).
        addr_fn(X) -> (n, m) sorted slot-index sets, to measure addressing drift."""
        self.inner = inner
        self.name = inner.name
        self.X: list[np.ndarray] = []
        self.Y: list[np.ndarray] = []
        self.T: list[np.ndarray] = []       # consolidation counter at protection
        self.A: list[np.ndarray] = []       # address sets at protection (if addr_fn)
        self.chunk_pattern = chunk_pattern
        self.log: list[dict] = []
        self._n_cons = 0
        self.max_probes = max_probes
        self.rng = np.random.default_rng(seed)
        self.record_all = record_all
        self.addr_fn = addr_fn
        self._buf: list[np.ndarray] = []
        self.on_protect = None

    # -- delegation ------------------------------------------------------------------------------------------------
    def _harvest(self):
        if self.record_all:
            return
        lp = getattr(self.inner, "last_protected", None)
        if lp is not None:
            X, Y = lp
            if len(X):
                self.X.append(np.asarray(X, np.float64).copy())
                self.Y.append(np.asarray(Y, np.float64).copy())
                self.T.append(np.full(len(X), self._n_cons, np.int64))
                if self.addr_fn is not None:
                    self.A.append(self.addr_fn(X))
            self._n_cons += 1
            self.inner.last_protected = None

    def observe(self, x, y, task_id=None):
        self.inner.observe(x, y, task_id)
        if self.record_all:
            self._buf.append(np.asarray(x, np.float64).copy())
        self._harvest()

    def end_task(self, task_id=None):
        self.inner.end_task(task_id)
        if self.record_all and self._buf:
            X = np.concatenate(self._buf)
            self._buf = []
            self.X.append(X)
            self.Y.append(np.asarray(self.inner.predict(X), np.float64).reshape(len(X), -1).copy())
            self.T.append(np.full(len(X), self._n_cons, np.int64))
            if self.addr_fn is not None:
                self.A.append(self.addr_fn(X))
            self._n_cons += 1
            if self.on_protect is not None:
                self.on_protect(X)
        self._harvest()

    def predict(self, x, task_id=None):
        return self.inner.predict(x, task_id)

    def state_dict(self):
        return self.inner.state_dict()

    def load_state_dict(self, sd):
        return self.inner.load_state_dict(sd)

    def resources(self):
        return self.inner.resources()

    # -- verification ----------------------------------------------------------------------------------------------
    def probes(self):
        if not self.X:
            return np.zeros((0, 1)), np.zeros((0, 1)), np.zeros(0, np.int64)
        return np.concatenate(self.X), np.concatenate(self.Y), np.concatenate(self.T)

    def check(self, t: Optional[int] = None, predict=None) -> dict:
        X, Y, T = self.probes()
        n = len(X)
        if n == 0:
            rec = {"t": t, "n_probes": 0, "n_bit_identical": 0, "max_abs_diff": 0.0}
            self.log.append(rec)
            return rec
        sel = np.arange(n)
        if self.max_probes and n > self.max_probes:
            sel = np.sort(self.rng.choice(n, self.max_probes, replace=False))
        pred_fn = predict or self.inner.predict
        out = np.empty((len(sel), Y.shape[1]))
        s, ci = 0, 0
        while s < len(sel):
            c = self.chunk_pattern[ci % len(self.chunk_pattern)]
            ci += 1
            out[s:s + c] = pred_fn(X[sel[s:s + c]])
            s += c
        same = (bits(out) == bits(Y[sel])).all(1)
        diff = np.abs(out - Y[sel]).max(1)
        rec = {"t": t, "n_probes": int(n), "n_checked": int(len(sel)), "n_bit_identical": int(same.sum()),
               "frac_bit_identical": float(same.mean()), "max_abs_diff": float(diff.max()),
               "p99_abs_diff": float(np.quantile(diff, 0.99)), "mean_abs_diff": float(diff.mean()),
               "n_diff_gt_1e-9": int((diff > 1e-9).sum()), "n_diff_gt_1e-3": int((diff > 1e-3).sum())}
        if self.addr_fn is not None and self.A:
            A0 = np.concatenate(self.A)[sel]
            A1 = self.addr_fn(X[sel])
            rec["frac_addr_changed"] = float((A0 != A1).any(1).mean())
            rec["mean_slots_changed"] = float((A0 != A1).sum(1).mean())
        self.log.append(rec)
        return rec
