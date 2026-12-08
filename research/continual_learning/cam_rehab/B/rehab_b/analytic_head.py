"""Persistent analytic learning across warm starts (DIRECTIVE Part 6 item 1; Part 5 §30 Stage B).

``FeatureSnapshot``: a frozen deep copy of EVERY module that determines CAM's fast-layer features phi in the research
copy (obs/act/goal input maps, ExperientialCore, DecisionTrunk, CandidateAttention, FeatureMap, the outcome query
embedding). Its version is the sha256 of (parameter and buffer bytes in name order, the source files of the module
classes, dtype). The online CAM network keeps learning; the snapshot does not, so statistics accumulated on phi_v stay
valid for as long as version v exists (audit §6: "a cumulative analytic head on CAM needs a frozen or versioned
feature map").

``VersionedAnalyticHead``: the normal-inverse-gamma Bayesian linear readout of CAM's ``FastBeliefState`` (real kind,
noise_mode "nig") rewritten in sufficient-statistic form, float64, forgetting factor 1.0:

    Lambda_n = V0^-1 + sum phi phi^T,   eta_n = V0^-1 mu0 + sum phi y,   mu_n = Lambda_n^-1 eta_n,
    a_n = a0 + n/2,   b_n = b0 + 1/2 (sum y^2 + mu0^T V0^-1 mu0 - mu_n^T Lambda_n mu_n).

With forgetting 1 the posterior after any partition / order of the data equals the joint posterior (exact
arithmetic; [THM-src] standard conjugacy, the RET-G Thm 3(a) argument), and equals CAM's sequential Joseph-form
``FastBeliefState(forgetting=1.0, change_h=0)`` (checked numerically in the tests). The prior (mu0, V0, a0, b0) is
snapshotted from CAM's learned ``FastPrior`` when the version is created and is part of the version.

Statistics are stored per feature version. ``update`` refuses features of another version
(``IncompatibleFeatureVersion``): statistics are never accumulated across feature bases. A new version can be
created (``reversion``) with an exact backfill over an archive of raw inputs (the experience store keeps raw records,
audit §3) — this reproduces the joint posterior on the new features; the old block is archived, never merged.
Predictions use a materialised posterior mean stored at each update (RET-G: freeze materialised readouts, so a load
does not put a thread-count-sensitive solve into the evaluation path).
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from .operator import tensor_digest

FEATURE_MODULES = ("obs_proj", "act_proj", "goal_proj", "core", "trunk", "attend", "feature_map")


class IncompatibleFeatureVersion(RuntimeError):
    pass


def _source_digest(mod: nn.Module) -> List[str]:
    out = []
    for m in mod.modules():
        try:
            f = inspect.getsourcefile(type(m))
        except (TypeError, OSError):
            continue
        if f and os.path.exists(f):
            with open(f, "rb") as fh:
                out.append(os.path.basename(f) + ":" + hashlib.sha256(fh.read()).hexdigest()[:16])
    return sorted(set(out))


class FeatureSnapshot(nn.Module):
    """phi_v(batch) [B, N, F] from frozen copies of the feature-determining modules of a CamResearchCopy."""

    def __init__(self, model: Any, label: str = ""):
        super().__init__()
        base = model.base
        self.mods = nn.ModuleDict({k: copy.deepcopy(getattr(base, k)) for k in FEATURE_MODULES})
        self.q_emb = nn.Parameter(base.q_emb.detach().clone(), requires_grad=False)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        self.label = label
        self.version = self.compute_version()

    def compute_version(self) -> str:
        h = hashlib.sha256()
        for n, p in sorted(self.named_parameters()):
            h.update(f"p|{n}|{tensor_digest(p)}\n".encode())
        for n, b in sorted(self.named_buffers()):
            h.update(f"b|{n}|{tensor_digest(b)}\n".encode())
        for s in _source_digest(self):
            h.update(f"src|{s}\n".encode())
        h.update(f"dtype|{torch.get_default_dtype()}|mode|eval\n".encode())
        return h.hexdigest()[:24]

    @torch.no_grad()
    def forward(self, b: Dict[str, Tensor]) -> Tensor:
        from .camsim import load_probe
        P = load_probe()
        m = self.mods
        obs = b["obs"]
        B, T, _ = obs.shape
        pad = torch.ones(B, T, dtype=torch.bool)
        tok = P.TokenBatch(x=m["obs_proj"](obs) * pad.unsqueeze(-1), pad_mask=pad, time=b["time"].to(torch.float64),
                           kind_ids=torch.zeros(B, T, dtype=torch.long), values=torch.zeros(B, T, 1, dtype=torch.float64),
                           value_mask=torch.zeros(B, T, 1, dtype=torch.bool))
        out = m["core"](tok, None)
        e_a, e_g = m["act_proj"](b["acts"]), m["goal_proj"](b["goal"])
        z = m["trunk"](out.b, e_a, e_g) + m["attend"](e_a, out.h, pad)
        return m["feature_map"](z, self.q_emb.expand(B, 1, -1))[:, :, 0]

    def check(self) -> None:
        v = self.compute_version()
        if v != self.version:
            raise IncompatibleFeatureVersion(f"feature snapshot {self.version} was modified (now {v})")


class VersionedAnalyticHead:
    """Sufficient-statistic NIG readout per feature version (float64). gamma must be 1.0 unless the caller declares a
    non-stationary regime explicitly (then statistics are discounted, which is recorded in the state)."""

    def __init__(self, snapshot: FeatureSnapshot, prior: Dict[str, Tensor], gamma: float = 1.0,
                 nonstationary: bool = False):
        if gamma != 1.0 and not nonstationary:
            raise ValueError("forgetting factor < 1 requires nonstationary=True (stationary compatible regime: 1.0)")
        self.snapshot = snapshot
        self.gamma = float(gamma)
        self.nonstationary = bool(nonstationary)
        self.F = int(prior["mu"].shape[-1])
        self.prior = {"mu0": prior["mu"].detach().double().numpy().copy(),
                      "V0": prior["V"].detach().double().numpy().copy(),
                      "a0": float(prior["a"].detach()), "b0": float(prior["b"].detach())}
        self.blocks: Dict[str, Dict[str, Any]] = {}
        self.archived: List[str] = []
        self.current = self._version_key()
        self.blocks[self.current] = self._empty()
        self._materialise()

    # ---- versioning ---------------------------------------------------------------------------------------------
    def _version_key(self) -> str:
        h = hashlib.sha256(self.snapshot.version.encode())
        for k in ("mu0", "V0"):
            h.update(np.ascontiguousarray(self.prior[k]).tobytes())
        h.update(f"{float(self.prior['a0']).hex()}|{float(self.prior['b0']).hex()}".encode())
        return f"{self.snapshot.version}:{h.hexdigest()[:12]}"

    def _empty(self) -> Dict[str, Any]:
        F = self.F
        return {"XtX": np.zeros((F, F)), "Xty": np.zeros(F), "yty": 0.0, "n": 0}

    def features(self, batch: Dict[str, Tensor]) -> np.ndarray:
        return self.snapshot(batch).double().numpy()

    # ---- learning -----------------------------------------------------------------------------------------------
    def update(self, phi: np.ndarray, y: np.ndarray, version: str) -> None:
        if version != self.current:
            raise IncompatibleFeatureVersion(f"statistics are for version {self.current}, features are {version}")
        phi = np.asarray(phi, np.float64).reshape(-1, self.F)
        y = np.asarray(y, np.float64).reshape(-1)
        if not (np.isfinite(phi).all() and np.isfinite(y).all()):
            raise ValueError("non-finite features or targets")
        st = self.blocks[self.current]
        if self.gamma < 1.0:
            m = len(y)
            w = self.gamma ** np.arange(m - 1, -1, -1, dtype=np.float64)
            st["XtX"] = st["XtX"] * self.gamma ** m + (phi * w[:, None]).T @ phi
            st["Xty"] = st["Xty"] * self.gamma ** m + (phi * w[:, None]).T @ y
            st["yty"] = st["yty"] * self.gamma ** m + float((w * y * y).sum())
        else:
            st["XtX"] = st["XtX"] + phi.T @ phi
            st["Xty"] = st["Xty"] + phi.T @ y
            st["yty"] = st["yty"] + float(y @ y)
        st["n"] += len(y)
        self._materialise()

    def update_batch(self, batch: Dict[str, Tensor], chosen: Tensor, y: np.ndarray) -> None:
        self.snapshot.check()
        phi = self.features(batch)[np.arange(len(chosen)), chosen.numpy()]
        self.update(phi, y, self.current)

    def _materialise(self) -> None:
        st, pr = self.blocks[self.current], self.prior
        L0 = np.linalg.inv(pr["V0"])
        L0 = 0.5 * (L0 + L0.T)
        Lam = L0 + st["XtX"]
        eta = L0 @ pr["mu0"] + st["Xty"]
        c = np.linalg.cholesky(Lam)
        mu = np.linalg.solve(c.T, np.linalg.solve(c, eta))
        a = pr["a0"] + 0.5 * st["n"]
        b = pr["b0"] + 0.5 * (st["yty"] + pr["mu0"] @ L0 @ pr["mu0"] - mu @ Lam @ mu)
        cinv = np.linalg.inv(c)
        self.post = {"mu": mu, "V": cinv.T @ cinv, "a": float(a), "b": float(max(b, 1e-12))}

    # ---- prediction ---------------------------------------------------------------------------------------------
    def predict_phi(self, phi: np.ndarray):
        """(mean, epistemic variance, noise) as FastBeliefState.predict for the NIG real kind."""
        phi = np.asarray(phi, np.float64)
        p = self.post
        mean = phi @ p["mu"]
        q = np.einsum("...f,fg,...g->...", phi, p["V"], phi)
        noise = p["b"] / max(p["a"] - 1.0, 1e-12)
        return mean, noise * q, noise * np.ones_like(mean)

    def predict(self, batch: Dict[str, Tensor]):
        self.snapshot.check()
        return self.predict_phi(self.features(batch))

    # ---- re-versioning ------------------------------------------------------------------------------------------
    def reversion(self, new_snapshot: FeatureSnapshot, archive_batches: Sequence[Dict[str, Tensor]],
                  archive_y: Sequence[np.ndarray], new_prior: Optional[Dict[str, Tensor]] = None) -> str:
        """Create a new version: freeze ``new_snapshot``, backfill exact statistics over the raw-input archive
        (joint posterior on the new features), archive the old block. Never merges blocks."""
        old = self.current
        self.archived.append(old)
        self.snapshot = new_snapshot
        if new_prior is not None:
            self.prior = {"mu0": new_prior["mu"].detach().double().numpy().copy(),
                          "V0": new_prior["V"].detach().double().numpy().copy(),
                          "a0": float(new_prior["a"].detach()), "b0": float(new_prior["b"].detach())}
        self.current = self._version_key()
        self.blocks[self.current] = self._empty()
        for b, y in zip(archive_batches, archive_y):
            phi = self.features(b)[np.arange(len(b["chosen"])), b["chosen"].numpy()]
            st = self.blocks[self.current]
            st["XtX"] += phi.T @ phi
            st["Xty"] += phi.T @ np.asarray(y, np.float64)
            st["yty"] += float(np.asarray(y, np.float64) @ np.asarray(y, np.float64))
            st["n"] += len(y)
        self._materialise()
        return self.current

    # ---- persistence ----------------------------------------------------------------------------------------------
    def state_dict(self) -> Dict[str, Any]:
        return {"snapshot": {k: v.detach().clone() for k, v in self.snapshot.state_dict().items()},
                "snapshot_version": self.snapshot.version, "current": self.current, "gamma": self.gamma,
                "nonstationary": self.nonstationary,
                "prior": {k: (np.asarray(v).copy() if isinstance(v, np.ndarray) else v) for k, v in self.prior.items()},
                "blocks": {k: {kk: (vv.copy() if isinstance(vv, np.ndarray) else vv) for kk, vv in b.items()}
                           for k, b in self.blocks.items()},
                "archived": list(self.archived),
                "post": {k: (np.asarray(v).copy() if isinstance(v, np.ndarray) else v) for k, v in self.post.items()}}

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        """Refuses a state whose frozen snapshot does not hash to its recorded version (fail closed)."""
        self.snapshot.load_state_dict(sd["snapshot"])
        for p in self.snapshot.parameters():
            p.requires_grad_(False)
        v = self.snapshot.compute_version()
        if v != sd["snapshot_version"]:
            raise IncompatibleFeatureVersion(f"loaded snapshot hashes to {v}, state says {sd['snapshot_version']}")
        self.snapshot.version = v
        self.gamma, self.nonstationary = float(sd["gamma"]), bool(sd["nonstationary"])
        self.prior = {k: (np.asarray(v, np.float64).copy() if k in ("mu0", "V0") else float(v)) for k, v in sd["prior"].items()}
        self.blocks = {k: {"XtX": np.asarray(b["XtX"], np.float64).copy(), "Xty": np.asarray(b["Xty"], np.float64).copy(),
                           "yty": float(b["yty"]), "n": int(b["n"])} for k, b in sd["blocks"].items()}
        self.archived = list(sd["archived"])
        self.current = sd["current"]
        if self.current != self._version_key():
            raise IncompatibleFeatureVersion("statistics block key does not match snapshot + prior")
        self.post = {"mu": np.asarray(sd["post"]["mu"], np.float64).copy(), "V": np.asarray(sd["post"]["V"], np.float64).copy(),
                     "a": float(sd["post"]["a"]), "b": float(sd["post"]["b"])}


def joint_nig_posterior(phi: np.ndarray, y: np.ndarray, prior: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Independent reference: joint NIG posterior via QR of the augmented least-squares system (no Cholesky of the
    normal equations; a different code path from the head)."""
    phi = np.asarray(phi, np.float64)
    y = np.asarray(y, np.float64)
    V0 = np.asarray(prior["V0"], np.float64)
    R0 = np.linalg.cholesky(np.linalg.inv(V0)).T          # R0^T R0 = V0^-1
    A = np.vstack([phi, R0])
    t = np.concatenate([y, R0 @ np.asarray(prior["mu0"], np.float64)])
    Q, R = np.linalg.qr(A)
    mu = np.linalg.solve(R, Q.T @ t)
    return {"mu": mu}
