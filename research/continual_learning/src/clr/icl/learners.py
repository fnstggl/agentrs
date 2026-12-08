"""ICL learners exposed through the clr `Learner` protocol (run with clr.core.run_stream).

ICLLearner  = fixed encoder phi + ICL^dagger layer for continual linear regression in feature space:
              K_t = {W : phi(X_i) W = Y_i for all committed chunks i <= t} (when non-empty: Assumption 1), stored as
                form="span": (U_t, C_t), W = U_t C_t, U_t grows by the rank of the novel part of phi(X_t)
                             (incremental rank-driven representation expansion; storage r_t (d + k))
                form="null": (W_t, K_t), K_t orthonormal null-space basis, shrinks (storage d (d - r_t) + d k)
              Both forms are the same solution set (min-norm element); tests pin that.
              Task-agnostic at prediction time: never uses task ids.
              granularity="task": the chunk is a whole task (buffered until end_task; tentative solution used for
                                  mid-task predictions) -> needs a BOUNDARIES setting; the buffer is transient and
                                  reported as stored_samples while it exists.
              granularity="batch": every observed batch is a chunk (task-free streams). Under Assumption 1 and
                                  noise-free data the two give the same K_t (the intersection of batch solution sets of
                                  a consistent task is the task's solution set); with noise they differ.
ProjectionLearner = memoryless sequential projection onto G_t (Evron et al. 2022 baseline as described by Peng et al.).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..core import Array, BaseLearner
from .encoders import encoder_from_config, encoder_param_count
from .paper import EvronProjection, ICLRegression, ICLRegressionSpan, TolConfig

DEFAULT_C_DRIFT = {"span": 8.0, "null": 32.0}     # chosen on dev seeds 100-105 (results/icl/E1 sweep), see REPORT


def array_bytes(obj) -> int:
    """Bytes of all numpy arrays in a nested dict/list (numpy-only; avoids clr.core.nbytes_of's torch import)."""
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum(array_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(array_bytes(v) for v in obj)
    return 0


def _targets(y: Array, out_dim: int, classification: bool) -> Array:
    if classification:
        Y = np.zeros((len(y), out_dim))
        Y[np.arange(len(y)), np.asarray(y).astype(int)] = 1.0
        return Y
    return np.asarray(y, np.float64).reshape(len(y), -1)


class ICLLearner(BaseLearner):
    def __init__(self, fmap, out_dim: int, form: str = "span", classification: bool = False,
                 granularity: str = "task", dtype=np.float64, tol: Optional[TolConfig] = None,
                 max_buffer: int = 200_000, anchor: str = "none", name: Optional[str] = None):
        super().__init__()
        self.fmap, self.out_dim, self.form, self.classification = fmap, out_dim, form, classification
        self.granularity, self.dtype, self.max_buffer = granularity, np.dtype(dtype), max_buffer
        self.tol = tol or TolConfig(c_drift=DEFAULT_C_DRIFT[form])
        d = fmap.dim
        self.core = (ICLRegressionSpan(d, out_dim, self.dtype, self.tol, anchor=anchor) if form == "span"
                     else ICLRegression(d, out_dim, self.dtype, self.tol))
        form = form + ("-gram" if anchor == "gram" else "")
        self._bx: list[Array] = []
        self._by: list[Array] = []
        self._tent: Optional[Array] = None
        self.n_commits = 0
        self.name = name or (f"icl[{form},{getattr(fmap, 'kind', 'enc')}{d},{granularity},"
                             f"{self.tol.mode}{'' if self.dtype == np.float64 else ',f32'}]")

    # ------------------------------------------------------------------------------------------------------------
    def _commit(self, Z: Array, Y: Array) -> None:
        self.core.update(Z, Y)
        self.n_commits += 1

    def observe(self, x, y, task_id=None):
        Z = self.fmap(x).astype(self.dtype)
        Y = _targets(y, self.out_dim, self.classification).astype(self.dtype)
        self.n_observed += len(Z)
        if self.granularity == "batch":
            self._commit(Z, Y)
        else:
            self._bx.append(Z)
            self._by.append(Y)
            self._tent = None
            if sum(len(b) for b in self._bx) > self.max_buffer:      # task-free safety valve
                self.end_task()
        self.train_flops += 2.0 * len(Z) * self.fmap.dim * (self.core.rank + self.out_dim + 1)

    def end_task(self, task_id=None):
        if self._bx:
            self._commit(np.vstack(self._bx), np.vstack(self._by))
            self._bx, self._by, self._tent = [], [], None

    def weights(self) -> Array:
        if self._bx:
            if self._tent is None:
                self._tent = self.core.peek(np.vstack(self._bx), np.vstack(self._by))
            return self._tent
        return self.core.w

    def predict(self, x, task_id=None):
        return self.fmap(x).astype(self.dtype) @ self.weights()

    # ------------------------------------------------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {"fmap": self.fmap.config(), "core": self.core.state_dict(), "form": self.form,
                "out_dim": self.out_dim, "classification": self.classification, "dtype": self.dtype.name,
                "tol": dict(vars(self.tol)), "granularity": self.granularity, "name": self.name}

    def load_state_dict(self, sd: dict) -> None:
        self.fmap = encoder_from_config(sd["fmap"])
        self.core.load_state_dict(sd["core"])
        self._bx, self._by, self._tent = [], [], None

    def resources(self) -> dict:
        d, k, r = self.fmap.dim, self.out_dim, self.core.rank
        enc = encoder_param_count(self.fmap)
        if self.form == "span":
            n_state = d * r + r * k + (d * d if getattr(self.core, "S", None) is not None else 0)
        else:
            n_state = d * k + d * (d - r)
        buf = int(sum(len(b) for b in self._bx))
        return {"n_params_total": n_state + enc, "n_params_active": d * k + enc,
                "persistent_bytes": array_bytes(self.core.state_dict()), "stored_samples": buf,
                "train_flops": self.train_flops + self.core.flops, "rank": r, "nullity": d - r,
                "saturation": r / d, "n_commits": self.n_commits, "drift_D": float(self.core.drift),
                "notes": f"ICL {self.form} form; encoder fixed from seed ({enc} params, regenerable); "
                         f"buffer is the current task only (transient)"}


class ProjectionLearner(BaseLearner):
    """Memoryless sequential projection (Evron et al. 2022 style) on fixed features: commits per task or batch."""

    def __init__(self, fmap, out_dim: int, classification: bool = False, granularity: str = "task",
                 name: Optional[str] = None):
        super().__init__()
        self.fmap, self.out_dim, self.classification, self.granularity = fmap, out_dim, classification, granularity
        self.core = EvronProjection(fmap.dim, out_dim)
        self._bx: list[Array] = []
        self._by: list[Array] = []
        self.name = name or f"proj[{getattr(fmap, 'kind', 'enc')}{fmap.dim},{granularity}]"

    def observe(self, x, y, task_id=None):
        Z, Y = self.fmap(x), _targets(y, self.out_dim, self.classification)
        if self.granularity == "batch":
            self.core.update(Z, Y)
        else:
            self._bx.append(Z); self._by.append(Y)

    def end_task(self, task_id=None):
        if self._bx:
            self.core.update(np.vstack(self._bx), np.vstack(self._by))
            self._bx, self._by = [], []

    def predict(self, x, task_id=None):
        if self._bx:
            tmp = EvronProjection(self.fmap.dim, self.out_dim)
            tmp.w = self.core.w.copy()
            tmp.update(np.vstack(self._bx), np.vstack(self._by))
            return self.fmap(x) @ tmp.w
        return self.core.predict(self.fmap(x))

    def state_dict(self) -> dict:
        return {"fmap": self.fmap.config(), "w": self.core.w}

    def load_state_dict(self, sd: dict) -> None:
        self.fmap = encoder_from_config(sd["fmap"])
        self.core.w = np.asarray(sd["w"]).copy()

    def resources(self) -> dict:
        d, k = self.fmap.dim, self.out_dim
        return {"n_params_total": d * k + encoder_param_count(self.fmap), "n_params_active": d * k,
                "persistent_bytes": array_bytes(self.core.w), "stored_samples": int(sum(len(b) for b in self._bx)),
                "train_flops": 0.0}
