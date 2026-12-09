"""Baselines for RES-E (clr.mech): every one uses the same public event stream, no task ids, no boundaries.

  X3Learner          ARCH-X3's VFML prototype (proposals/X3/proto/fml.py, imported read-only, code unchanged) run
                     END-TO-END: online observe() per transition, prediction with its own ONLINE active versions —
                     no evaluator identification windows (the protocol R2-ROUTE / R2-CAUSAL showed X3's headline
                     numbers depended on). Inputs are mapped to X3's (state J, action A) convention.
  DiscountRidge      exact ridge with per-sample exponential forgetting (clr.analytic, gamma < 1) = "discounting".
  build_ridge        cumulative ridge (gamma = 1) = BENCH calibration learner.
  build_replay       MLP + reservoir replay (clr.neural_replay.Replay) = BENCH calibration learner.
  OracleSegmentRidge DIAGNOSTIC ONLY (privileged): one ridge per TRUE regime, routed by the evaluator's regime
                     label; never pooled with end-to-end results.
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np

_X3_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "..", "proposals", "X3", "proto", "fml.py")


_FML = None


def _load_fml():
    global _FML
    if _FML is None:
        sys.dont_write_bytecode = True        # never write into the X3 directory
        spec = importlib.util.spec_from_file_location("x3_fml_readonly", os.path.abspath(_X3_PATH))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _FML = mod
    return _FML


class X3Learner:
    """VFML on x -> y. ``state_cols`` play X3's state variables (candidate parents, |P| <= 2 in 'sparse2' mode or all
    of them in 'full' mode), ``action_cols`` are always inputs; each output is its own latent-cause group.
    X3's tuned hyper-parameters (a0 = 20, b0 = 0.05, ...) are kept as published (R2-ROUTE O8 notes they are a tuned
    noise prior for its own world)."""

    def __init__(self, in_dim: int, out_dim: int, state_cols=None, action_cols=None, parent_mode: str = "full",
                 name: str = "X3-VFML", **kw):
        fml = _load_fml()                 # module kept out of the instance (deep copies for few-shot adaptation)
        self.in_dim, self.out_dim = int(in_dim), int(out_dim)
        self.sc = list(range(in_dim)) if state_cols is None else list(state_cols)
        self.ac = [] if action_cols is None else list(action_cols)
        J, A = len(self.sc), len(self.ac)
        groups = [[j] for j in range(out_dim)]
        self.lib = fml.MechLibrary(J=J, A=A, groups=groups, parent_mode=parent_mode, **kw)
        self.name = name
        self.n_seen = 0
        self._ymean = np.zeros(out_dim)

    def end_task(self, task_id=None):
        return None

    def observe(self, x, y, task_id=None):
        X = np.asarray(x, float)
        Y = np.asarray(y, float).reshape(len(X), -1)
        for i in range(len(X)):
            s = X[i, self.sc]
            a = X[i, self.ac] if self.ac else np.zeros(0)
            self.lib.observe(s, a, Y[i])
        self._ymean = (self._ymean * self.n_seen + Y.sum(0)) / (self.n_seen + len(Y))
        self.n_seen += len(Y)

    def predict(self, x, task_id=None):
        X = np.asarray(x, float)
        S = X[:, self.sc]
        A = X[:, self.ac] if self.ac else np.zeros((len(X), 0))
        if any(a is None for a in self.lib.active):
            out = np.repeat(self._ymean[None], len(X), 0)
            return out
        P = self.lib.predict(S, A)
        return np.asarray(P)[:, :self.out_dim]

    def n_modules(self, which="all"):
        return int(self.lib.n_modules())

    def diagnostics(self):
        return {"n_modules": int(self.lib.n_modules()), "per_group": self.lib.modules_per_group(),
                "events": len(self.lib.events)}

    def resources(self):
        return {"persistent_bytes": int(8 * self.lib.storage_floats(True)), "n_versions": int(self.lib.n_modules())}

    def state_dict(self):
        return {}

    def load_state_dict(self, sd):
        return None


def build_ridge(in_dim, out_dim, lam=10.0, D=512, seed=0, gamma=1.0, name=None):
    from ..analytic import AnalyticLearner, FeatureMap
    fm = FeatureMap("relu", in_dim, int(D), seed=1000 + seed, scale=1.0)
    return AnalyticLearner(fm, out_dim, lam=float(lam), gamma=float(gamma),
                           name=name or (f"ridge[g={gamma}]" if gamma < 1 else "cum-ridge"))


def build_replay(in_dim, out_dim, lr=3e-3, steps=4, budget=1000, hidden=128, seed=0):
    import torch
    torch.set_num_threads(1)
    from ..neural_replay import Replay
    return Replay(in_dim, out_dim, "regression", budget=int(budget), hidden=(hidden, hidden), lr=float(lr),
                  steps_per_batch=int(steps), seed=seed, name="mlp-replay")


class OracleSegmentRidge:
    """PRIVILEGED diagnostic: separate cumulative ridge per true regime label (set by the evaluator)."""

    def __init__(self, in_dim, out_dim, lam=10.0, D=512, seed=0):
        self.args = (in_dim, out_dim, lam, D, seed)
        self.models = {}
        self.cur = None
        self.name = "oracle-segment-ridge"

    def set_regime(self, r):
        self.cur = r
        if r not in self.models:
            self.models[r] = build_ridge(*self.args)

    def observe(self, x, y, task_id=None):
        self.models[self.cur].observe(x, y)

    def predict(self, x, task_id=None):
        return self.models[self.cur].predict(x)

    def end_task(self, task_id=None):
        return None
