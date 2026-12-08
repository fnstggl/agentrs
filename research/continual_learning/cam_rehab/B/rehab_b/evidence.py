"""Evidence-aware updates (DIRECTIVE Part 6 item 2; Part 5 §30 Stage D).

Target classes
    VERIFIED        the target's verified component (an outcome produced by the independent verifier — here the
                    world — after maturity; for an n-step return: the discounted verified rewards inside the window)
                    carries at least ``tau`` nats of information (below).
    BOOTSTRAPPED    the information of the verified component is below ``tau`` AND at least half of the target value
                    is the learner's own bootstrap (gamma^m max_a Q_online(next), CAM LCL predict/lcl.py:388-404).
    NEAR_ZERO       everything else whose verified information is below ``tau`` (e.g. a matured "nothing happened"
                    outcome the model already predicts with p ~ 0).

Information measure (nats). A Bayesian logistic readout w ~ N(m, Sigma) over FIXED reference features phi (a frozen
snapshot of CAM's feature path, version-hashed; never the drifting online features) receives the verified target
y_v in [0, 1] at the learner's current prediction p_v of that component. Its Laplace update is a Gaussian update with
pseudo-noise 1/h, h = p_v (1 - p_v), on the linear predictor, whose closed-form belief change is

    I(y_v; p_v, s) = KL(posterior || prior) = 1/2 [ log(1 + h s) - h s / (1 + h s) ]  +  1/2 (y_v - p_v)^2 s / (1 + h s)^2,
    s = phi^T Sigma phi                                                                   [THM-ours, derivation below]

(the Gaussian case is CAM's own ``gaussian_update`` "kl" with noise 1/h and innovation (y - p)/h, nn/fast.py:95-117).
The first term is the variance reduction (novelty of the input direction), the second the mean shift (surprise).
Properties used here: I >= 0; I = 0 iff s = 0 (direction already certain) or (y_v = p_v and h = 0); a target equal
to a confidently predicted value carries ~0 nats whatever its gradient norm under AdamW; a rare verified success the
model did not expect carries ~s/2 nats; repeated evidence in the same direction shrinks s and hence I.
Sigma absorbs each distinct matured verified record once (precision += h phi phi^T, float64), so replays of the same
evidence are not counted as new evidence.

Derivation. With pseudo-observation noise r = 1/h and innovation e = (y - p)/h, CAM's Gaussian KL
1/2(-s/S + e^2 s/S^2 + log(S/r)), S = s + r, becomes the formula above after multiplying numerator and denominator by
h (s/S = hs/(1+hs), e^2 s/S^2 = (y-p)^2 s/(1+hs)^2, S/r = 1 + hs).

Strategies compared in CAM-REHAB-B2 (``UpdatePolicy``):
    cam             every update, AdamW (scale-invariant: a 1e-4 gradient takes a full-size step)
    gate_info       skip an update whose mean verified information per target is below tau
    scale_lr_info   AdamW learning rate x min(1, I_update / I_ref), I_ref = running median of I over informative
                    updates (evidence-proportional step length; bootstrapped steps are shrunk, not discarded)
    weight_targets  per-target loss weights proportional to information (relative, inside a batch; under AdamW a
                    global loss scale is a no-op, so only the relative weighting can act)
    gate_gradnorm   skip an update whose pre-clip gradient norm is below the running quantile that matches the skip
                    rate of gate_info on the same seed (the naive "discard small gradients" rule, budget-matched)
    sgd             plain SGD, no per-coordinate normalisation (gradient magnitude sets the step)
    verified_only   no per-decision bootstrapped steps at all
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

VERIFIED, BOOTSTRAPPED, NEAR_ZERO = "verified", "bootstrapped", "near_zero"
CLASSES = (VERIFIED, BOOTSTRAPPED, NEAR_ZERO)


def bernoulli_information(p: np.ndarray, y: np.ndarray, s: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), 1e-9, 1 - 1e-9)
    y = np.asarray(y, np.float64)
    s = np.maximum(np.asarray(s, np.float64), 0.0)
    h = p * (1 - p)
    hs = h * s
    return 0.5 * (np.log1p(hs) - hs / (1 + hs)) + 0.5 * (y - p) ** 2 * s / (1 + hs) ** 2


class EvidenceTracker:
    """Precision of the reference Bayesian readout over frozen reference features (float64)."""

    def __init__(self, n_features: int, prior_var: float = 1.0):
        self.F = n_features
        self.Lam = np.eye(n_features) / prior_var
        self.absorbed: set = set()
        self._Sigma: Optional[np.ndarray] = None

    def Sigma(self) -> np.ndarray:
        if self._Sigma is None:
            self._Sigma = np.linalg.inv(self.Lam)
            self._Sigma = 0.5 * (self._Sigma + self._Sigma.T)
        return self._Sigma

    def s(self, phi: np.ndarray) -> np.ndarray:
        phi = np.asarray(phi, np.float64).reshape(-1, self.F)
        return np.einsum("bf,fg,bg->b", phi, self.Sigma(), phi)

    def absorb(self, keys: Sequence[Any], phi: np.ndarray, p: np.ndarray) -> int:
        """Add each distinct verified record's Laplace precision once."""
        phi = np.asarray(phi, np.float64).reshape(-1, self.F)
        p = np.clip(np.asarray(p, np.float64), 1e-9, 1 - 1e-9)
        n = 0
        for k, f, pi in zip(keys, phi, p):
            if k in self.absorbed:
                continue
            self.absorbed.add(k)
            self.Lam += pi * (1 - pi) * np.outer(f, f)
            n += 1
        if n:
            self._Sigma = None
        return n

    def state_dict(self) -> Dict[str, Any]:
        return {"Lam": self.Lam.copy(), "absorbed": sorted(self.absorbed)}

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        self.Lam = np.asarray(sd["Lam"], np.float64).copy()
        self.absorbed = set(sd["absorbed"])
        self._Sigma = None


@dataclass
class TargetEvidence:
    info: np.ndarray            # verified information per target (nats)
    cls: List[str]
    boot_share: np.ndarray
    y_verified: np.ndarray
    p_verified: np.ndarray

    def summary(self) -> Dict[str, Any]:
        n = len(self.cls)
        return {"n": n, "info_sum": float(self.info.sum()), "info_mean": float(self.info.mean()) if n else 0.0,
                "n_verified": self.cls.count(VERIFIED), "n_bootstrapped": self.cls.count(BOOTSTRAPPED),
                "n_near_zero": self.cls.count(NEAR_ZERO),
                "boot_share_mean": float(self.boot_share.mean()) if n else 0.0,
                "y_verified_mean": float(self.y_verified.mean()) if n else 0.0}


def classify_targets(targets: Dict[str, Any], s: np.ndarray, tau: float = 1e-3) -> TargetEvidence:
    """targets: {"y": full target, "y_verified": verified component, "boot": bootstrap component, "p": the learner's
    prediction of the full target} (tensors or arrays, one per target)."""
    y = np.asarray(torch.as_tensor(targets["y"]).double().numpy())
    yv = np.asarray(torch.as_tensor(targets["y_verified"]).double().numpy())
    boot = np.asarray(torch.as_tensor(targets["boot"]).double().numpy())
    p = np.asarray(torch.as_tensor(targets["p"]).double().numpy())
    pv = np.clip(p - boot, 1e-6, 1 - 1e-6)            # the model's implied prediction of the verified component
    info = bernoulli_information(pv, np.clip(yv, 0, 1), s)
    share = np.where(np.abs(y) > 1e-12, np.abs(boot) / np.maximum(np.abs(y), 1e-12), (np.abs(boot) > 0).astype(float))
    share = np.clip(share, 0, 1)
    cls = []
    for i in range(len(y)):
        if info[i] >= tau:
            cls.append(VERIFIED)
        elif share[i] >= 0.5 or (boot[i] > 0 and yv[i] == 0):
            cls.append(BOOTSTRAPPED)
        else:
            cls.append(NEAR_ZERO)
    return TargetEvidence(info, cls, share, yv, pv)


def update_class(ev: TargetEvidence, tau: float) -> str:
    """Class of a whole update: VERIFIED if its mean verified information reaches tau; else BOOTSTRAPPED if most of
    its targets are bootstrapped; else NEAR_ZERO."""
    if len(ev.cls) and float(ev.info.mean()) >= tau:
        return VERIFIED
    if ev.cls.count(BOOTSTRAPPED) * 2 >= max(1, len(ev.cls)):
        return BOOTSTRAPPED
    return NEAR_ZERO


@dataclass
class UpdatePolicy:
    name: str = "cam"
    tau: float = 1e-3
    gate_quantile: Optional[float] = None       # gate_gradnorm: target skip fraction (from gate_info, same seed)
    i_ref_init: float = 1e-2
    _grad_norms: List[float] = field(default_factory=list)
    _info_ref: List[float] = field(default_factory=list)

    def i_ref(self) -> float:
        return float(np.median(self._info_ref)) if self._info_ref else self.i_ref_init

    def decide(self, info_mean: float, grad_norm: float, pathway: str) -> Dict[str, Any]:
        """-> {"apply": bool, "lr_scale": float, "why": str}"""
        out = {"apply": True, "lr_scale": 1.0, "why": ""}
        if self.name == "gate_info":
            if info_mean < self.tau:
                out.update(apply=False, why=f"info {info_mean:.3g} < tau {self.tau:g}")
        elif self.name == "scale_lr_info":
            ref = self.i_ref()
            out["lr_scale"] = float(min(1.0, info_mean / ref)) if ref > 0 else 1.0
            out["why"] = f"lr x {out['lr_scale']:.3g} (I {info_mean:.3g} / ref {ref:.3g})"
        elif self.name == "gate_gradnorm":
            q = self.gate_quantile or 0.0
            hist = self._grad_norms
            if q > 0 and len(hist) >= 10:
                thr = float(np.quantile(hist, q))
                if grad_norm < thr:
                    out.update(apply=False, why=f"grad {grad_norm:.3g} < q{q:.2f} {thr:.3g}")
            self._grad_norms.append(grad_norm)
        if info_mean >= self.tau:
            self._info_ref.append(info_mean)
        return out
