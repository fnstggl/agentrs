"""Matched planner controls for REHAB-C's `mech` arm (CAM-REHAB-VC1; reviewer code).

The control keeps EVERYTHING of REHAB-C's MechAgent (rehab_c.mechagent, imported read-only) — the public typed goal
parse, the particle-rollout scorer `_scores`, the uniform prior, the LCL tilt at fixed authority alpha = 4, the
exploration / experiment channel with the particle-disagreement bonus, the betting-state bookkeeping, the evaluation
RNG discipline — and replaces ONLY the world model object (`self.ml`, and `self.ml_init` for the param_init policy)
by one of the dynamics models below. `self.condition` stays "mech" because MechAgent.policy branches on it
(uniform prior iff condition == "mech"); the control's name is kept in `self.arm`.

Dynamics models (input x = MechAgent's 12-vector [obs_t (4), a_t (2), obs_{t-1} (4), a_{t-1} (2)], target
y = obs_{t+1} - obs_t, exactly what MechAgent.result passes to MechLearner.observe):

    KNNDyn     memory-only: stores every public transition verbatim; prediction = Nadaraya-Watson average of the k = 16
               nearest stored targets (Gaussian kernel h = 0.6, shrunk to the running mean target with prior weight
               0.5 — the constants of REHAB-A's KernelMemory used by the kNN value-retrieval control), on the columns
               MechLearner screens as candidate parents: obs_t, a_t, a_{t-1} (8-D). No fitted parameters.
    KNNHistDyn the same memory with the key extended by the previous observed change obs_t - obs_{t-1} (0 at the
               first decision of an episode) — the in-episode evidence MechLearner's router uses to pick a version.
    RidgeDyn   one global linear ridge regression (lambda = 0.1) of y on [obs_t, a_t, a_{t-1}, 1]: parametric, no
               parent search, no versions, no change detection, no nonlinearity.

Noise variance per output (the scorer's particle spread): prequential residual variance — before each new
transition is stored, the model predicts it; the running mean squared residual per output is the noise variance
(0 before any data, as MechLearner's not-ready state). Empty models predict 0 change, so the param_init policy of
every control is identical to MechAgent's mech_reset (constant U -> uniform tilt).
Hyperparameters were fixed before any VC1 run (manifest) and never tuned.
"""
from __future__ import annotations

import copy
from typing import List

import numpy as np

from rehab_c.mechagent import MechAgent

COLS = [0, 1, 2, 3, 4, 5, 10, 11]          # obs_t, a_t, a_{t-1} (MechLearner LAYOUT["inputs"])


class _Prequential:
    def __init__(self, d_out: int = 4):
        self.rs = np.zeros(d_out)
        self.rn = 0

    def update(self, resid: np.ndarray):
        self.rs += resid ** 2
        self.rn += 1

    def var(self) -> List[float]:
        return [0.0] * len(self.rs) if self.rn == 0 else (self.rs / self.rn).tolist()


class KNNDyn:
    name = "knn"

    def __init__(self, k: int = 16, h: float = 0.6, prior_w: float = 0.5, hist: bool = False):
        self.k, self.h, self.prior_w, self.hist = k, h, prior_w, hist
        self.K = np.zeros((0, 12 if hist else 8))
        self.V = np.zeros((0, 4))
        self.pq = _Prequential()

    def _key(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float).reshape(-1, 12)
        base = X[:, COLS]
        if not self.hist:
            return base
        has_prev = np.any(X[:, 6:12] != 0, axis=1, keepdims=True)
        d = np.where(has_prev, X[:, 0:4] - X[:, 6:10], 0.0)
        return np.concatenate([base, d], 1)

    def predict(self, X) -> np.ndarray:
        Q = self._key(X)
        if len(self.K) == 0:
            return np.zeros((len(Q), 4))
        d2 = ((Q[:, None, :] - self.K[None]) ** 2).sum(-1)
        V = np.broadcast_to(self.V[None], (len(Q),) + self.V.shape)
        if len(self.K) > self.k:
            idx = np.argpartition(d2, self.k, axis=1)[:, :self.k]
            d2 = np.take_along_axis(d2, idx, 1)
            V = self.V[idx]
        w = np.exp(-d2 / (2 * self.h ** 2)) + 1e-12
        m = self.V.mean(0)
        sw = w.sum(1, keepdims=True)
        return (np.einsum("nk,nkd->nd", w, V) + self.prior_w * m[None]) / (sw + self.prior_w)

    def observe(self, X, Y) -> None:
        X = np.asarray(X, float).reshape(-1, 12)
        Y = np.asarray(Y, float).reshape(-1, 4)
        for x, y in zip(X, Y):
            if len(self.K):
                self.pq.update(y - self.predict(x[None])[0])
            self.K = np.concatenate([self.K, self._key(x[None])], 0)
            self.V = np.concatenate([self.V, y[None]], 0)

    def noise_var(self) -> List[float]:
        return self.pq.var()

    def diagnostics(self) -> dict:
        return {"model": "knn_hist" if self.hist else "knn", "n_stored": int(len(self.K)), "noise_var": self.noise_var()}

    def resources(self) -> dict:
        return {"n_params_active": 0, "persistent_bytes": int(self.K.nbytes + self.V.nbytes), "archive_bytes":
                int(self.K.nbytes + self.V.nbytes), "n_versions": 0}


class RidgeDyn:
    name = "ridge"

    def __init__(self, lam: float = 0.1):
        self.lam = lam
        d = len(COLS) + 1
        self.A = lam * np.eye(d)
        self.B = np.zeros((d, 4))
        self.W = np.zeros((d, 4))
        self.n = 0
        self.pq = _Prequential()

    @staticmethod
    def _f(X) -> np.ndarray:
        X = np.asarray(X, float).reshape(-1, 12)
        return np.concatenate([X[:, COLS], np.ones((len(X), 1))], 1)

    def predict(self, X) -> np.ndarray:
        return self._f(X) @ self.W

    def observe(self, X, Y) -> None:
        F = self._f(X)
        Y = np.asarray(Y, float).reshape(-1, 4)
        for f, y in zip(F, Y):
            if self.n:
                self.pq.update(y - f @ self.W)
            self.A += np.outer(f, f)
            self.B += np.outer(f, y)
            self.n += 1
            self.W = np.linalg.solve(self.A, self.B)

    def noise_var(self) -> List[float]:
        return self.pq.var()

    def diagnostics(self) -> dict:
        return {"model": "ridge", "n": self.n, "W": self.W.tolist(), "noise_var": self.noise_var()}

    def resources(self) -> dict:
        return {"n_params_active": int(self.W.size), "persistent_bytes": int(self.A.nbytes + self.B.nbytes),
                "archive_bytes": 0, "n_versions": 0}


MODELS = {"pknn": lambda: KNNDyn(), "pknnh": lambda: KNNDyn(hist=True), "pridge": lambda: RidgeDyn()}


class PlannerAgent(MechAgent):
    """MechAgent (condition "mech", ungoverned) with its world model swapped for a control model."""

    def __init__(self, arm: str, seed: int = 0, **kw):
        super().__init__(condition="mech", seed=seed, governed=False, **kw)
        assert self.condition == "mech" and self.op is None
        self.arm = arm
        self.ml = MODELS[arm]()
        self.ml_init = MODELS[arm]()

    @staticmethod
    def _noise(ml) -> List[float]:
        return list(ml.noise_var())

    def diagnostics(self, _=None) -> dict:
        a = np.array([d["alpha"] for d in self.decisions if d.get("learning")]) if self.decisions else np.zeros(0)
        return {"condition": "mech", "arm": self.arm, "model": self.ml.diagnostics(),
                "executed_changed_by_mech": dict(self.changed),
                "authority": {"n": int(len(a)), "alpha_mean": float(a.mean()) if len(a) else None,
                              "alpha_pos_frac": float((a > 0).mean()) if len(a) else None}}

    def resources(self, _=None) -> dict:
        return {"trainable_params": 0, **self.ml.resources()}


def make_vc_agent(arm: str, seed: int):
    """Builder arms (REHAB-C code, read-only, ungoverned as REHAB-C's seeds >= 5) or reviewer controls."""
    if arm in MODELS:
        return PlannerAgent(arm, seed=seed)
    from rehab_c.agents_c import make_agent_c
    if arm in ("mech", "mech_gated"):
        return make_agent_c(arm, seed=seed, governed=False)
    if arm == "retrieval":
        return make_agent_c("retrieval", seed=seed)
    raise ValueError(arm)
