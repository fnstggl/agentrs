"""Component A — transactional feature admission (DIRECTIVE Part 5 §13, steps 1-7).

``AdmissionTransaction(registry, evidence, ...).run(candidate, dev, old_probes, transfer_probes)`` performs

  1. residual detection   — is the committed mechanism systematically miscalibrated on recent / dev data?
                            (Component B posterior predictive: KS test of the PIT values + mean squared standardised
                            residual vs its expectation; ``LinearEvidence.mismatch``)
  2. candidate            — admissibility (not admitted, not TOMBSTONED, dependencies admitted, schema match)
  3. dev evaluation       — k-fold ridge on the dev data only: current features vs current + candidate
  4. statistic reconstruction (never silent):
       Case 1  the candidate is PROVABLY zero on every historical input. Proof obligation discharged by a support
               certificate (gate construction, ``FeatureFamily.certified_zero_on``) against either
               (a) a ``HistoryEnvelope`` of all history, or
               (b) a ``WindowBuffer``: rows that left the window are inside the certified box (envelope of evicted
                   rows), rows still in the window are backfilled exactly from their raw values.
               Zero-filled cross-statistics are then EXACT (label "exact:case1-...").
       Case 2  the candidate could have activated on history:
               exact backfill from a complete ``FullArchive`` (consistency-checked: the archive must reproduce the
               stored old block S_xx), label "exact:case2-backfill"; or an explicitly labelled approximation:
               "approximate:reservoir(m/n)" (Horvitz-Thompson scaled reservoir; measured error proxy = relative error
               of the reservoir estimate of the KNOWN old block) or "approximate:zero-filled-UNCERTIFIED"
               (only if ``policy.allow_uncertified_zero_fill``). Approximate admissions TAINT the evidence
               (``LinearEvidence.taints``) for good: later operations cannot be called exact.
               An expanded statistic that is not positive definite is rejected (inexact admission can make it
               indefinite — R2-NUM on X1 O5 — and CG would not notice).
  5. cost / capacity      — marginal persistent bytes and flops vs budget; numerical rank of the historical Schur
                            complement S_zz - S_zx (S_xx + lam I)^{-1} S_xz (directions the family adds ON HISTORY);
                            input novelty (fraction of dev inputs outside the history envelope) vs structural novelty
                            (dev gain) are reported separately
  6. old capability + transfer — MSE on declared old-capability probes before / after (gate), transfer probes
  7. decision             — commit (registry append + new evidence), isolate (old capabilities regress: the family
                            is admitted only as an isolated module; the shared evidence is untouched) or reject
                            (nothing changes; the record carries before/after digests proving it).
Every attempt returns a JSON-able record with every measured number.
"""
from __future__ import annotations

import dataclasses
import time
from typing import Optional

import numpy as np

from .evidence import LinearEvidence, SolverError
from .exact_sum import ExactLSStats
from .registry import (FeatureFamily, FeatureRegistry, FullArchive, HistoryEnvelope, RegistryError,
                       ReservoirArchive, WindowBuffer)

Array = np.ndarray


@dataclasses.dataclass
class AdmissionPolicy:
    mismatch_alpha: float = 0.01           # step 1: KS p-value below this => systematic residual
    mismatch_ratio: float = 1.5            # ... or mean squared standardised residual > ratio * expectation
    require_residual: bool = True
    min_dev_gain: float = 0.10             # step 3: relative k-fold dev MSE reduction
    dev_folds: int = 4
    lam_dev: float = 1e-3
    old_tol_rel: float = 0.05              # step 6: allowed relative MSE increase on old-capability probes
    old_tol_abs: float = 1e-4
    max_bytes: Optional[int] = None        # step 5: persistent-byte budget of the evidence after admission
    allow_uncertified_zero_fill: bool = False
    allow_approximate_backfill: bool = True
    on_old_regression: str = "isolate"     # "isolate" | "reject"
    schur_rel_tol: float = 1e-10
    psd_repair: bool = False               # reservoir mode only: project the estimated Schur complement onto the PSD
                                           # cone (labelled "+psd-repair", repair norm reported); default OFF
    falsify_samples: int = 256


def _mse(a: Array, b: Array) -> float:
    return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))


def _kfold_ridge_mse(Z: Array, Y: Array, lam: float, folds: int, rng: np.random.Generator) -> float:
    n = len(Z)
    idx = rng.permutation(n)
    parts = np.array_split(idx, max(2, min(folds, n)))
    err, cnt = 0.0, 0
    for p in parts:
        tr = np.setdiff1d(idx, p)
        if len(tr) == 0 or len(p) == 0:
            continue
        A = Z[tr].T @ Z[tr] + lam * np.eye(Z.shape[1])
        W = np.linalg.solve(A, Z[tr].T @ Y[tr])
        err += float(((Z[p] @ W - Y[p]) ** 2).sum())
        cnt += p.size * Y.shape[1]
    return err / max(cnt, 1)


def residual_gain(Zc: Array, R: Array, lam: float, folds: int, seed: int = 1) -> tuple[float, float, float]:
    """Out-of-fold fraction of the residual R explained by candidate features Zc (+ intercept)."""
    one = np.ones((len(Zc), 1))
    m0 = _kfold_ridge_mse(one, R, lam, folds, np.random.default_rng(seed))
    m1 = _kfold_ridge_mse(np.concatenate([Zc, one], 1), R, lam, folds, np.random.default_rng(seed))
    return 1.0 - m1 / max(m0, 1e-300), m0, m1


@dataclasses.dataclass
class AdmissionResult:
    decision: str                          # commit | isolate | reject
    record: dict
    evidence: LinearEvidence               # new evidence on commit, otherwise the untouched original


class AdmissionTransaction:
    def __init__(self, registry: FeatureRegistry, evidence: LinearEvidence, *,
                 archive: Optional[FullArchive | ReservoirArchive] = None,
                 window: Optional[WindowBuffer] = None, envelope: Optional[HistoryEnvelope] = None,
                 policy: Optional[AdmissionPolicy] = None, seed: int = 0):
        self.reg, self.ev = registry, evidence
        self.archive, self.window, self.envelope = archive, window, envelope
        self.policy = policy or AdmissionPolicy()
        self.rng = np.random.default_rng(seed)

    # -- helpers ------------------------------------------------------------------------------------------------------
    def _hist_rows(self) -> int:
        return int(sum(v["rows"] for v in self.ev.ledger.values() if v["active"]))

    def _blocks_from(self, X: Array, Y: Array, w: Array, cand: FeatureFamily) -> tuple[Array, Array, Array, Array]:
        Zo = self.reg.features(X)
        Zn = cand(X)
        Zw = Zn * w[:, None]
        return Zo, Zw.T @ Zo, Zw.T @ Zn, Zw.T @ Y

    # -- step 4 ---------------------------------------------------------------------------------------------------------
    def reconstruct(self, cand: FeatureFamily, mode: str = "auto") -> dict:
        """Cross/new statistic blocks for ``cand`` and an honest label. Raises RegistryError if impossible."""
        d, dz, k = self.ev.d, cand.out_dim, self.ev.k
        n_hist = self._hist_rows()
        out = {"n_hist_rows": n_hist}
        zero = (np.zeros((d, dz)), np.zeros((dz, dz)), np.zeros((dz, k)))
        cand_cert = cand.support.get("type") == "zero_on_box"
        fals = cand.falsify_support(self.rng, self.policy.falsify_samples) if cand_cert else None
        if fals:
            raise RegistryError(f"{cand.name}: support certificate falsified on {fals} sampled points")
        tried = []
        modes = [mode] if mode != "auto" else ["case1_envelope", "case1_window", "backfill", "reservoir", "zero_fill"]
        for m in modes:
            if m == "case1_envelope":
                env = self.envelope
                if env is not None and (env.empty or cand.certified_zero_on(env.lo, env.hi)) and env.n >= n_hist:
                    Sxz, Szz, Bz = zero
                    return {**out, "case": 1, "label": "exact:case1-certified-zero(envelope)", "S_xz": Sxz,
                            "S_zz": Szz, "B_z": Bz, "proof": {"envelope_lo": env.lo.tolist(),
                                                               "envelope_hi": env.hi.tolist(),
                                                               "certified_box": [cand.support["lo"].tolist(),
                                                                                 cand.support["hi"].tolist()]
                                                               if cand_cert else None,
                                                               "falsification_counterexamples": fals}}
                tried.append("case1_envelope: no certificate covering the full-history envelope")
            elif m == "case1_window":
                W = self.window
                if W is not None and W.all.n == n_hist and (W.evicted.empty or
                                                            cand.certified_zero_on(W.evicted.lo, W.evicted.hi)):
                    if self.ev.exact is not None:
                        tried.append("case1_window: exact accumulation needs the full archive")
                        continue
                    w = np.ones(len(W.X))
                    _, Sxz, Szz, Bz = self._blocks_from(W.X, W.Y, w, cand)
                    return {**out, "case": 1, "label": "exact:case1-certified-zero+window-backfill",
                            "S_xz": Sxz.T, "S_zz": Szz, "B_z": Bz,
                            "proof": {"evicted_rows": int(W.evicted.n), "window_rows": int(len(W.X)),
                                      "evicted_lo": W.evicted.lo.tolist(), "evicted_hi": W.evicted.hi.tolist(),
                                      "falsification_counterexamples": fals}}
                tried.append("case1_window: no window, history count mismatch, or certificate does not cover the "
                             "evicted rows")
            elif m == "backfill":
                A = self.archive
                if isinstance(A, FullArchive) and A.n == n_hist:
                    X, Y, w = A.data()
                    if self.ev.exact is not None:
                        Zfull = np.concatenate([self.reg.features(X), cand(X)], 1)
                        ex = ExactLSStats(d + dz, k)
                        ex.update(Zfull, Y, w)
                        ex.canonicalize()
                        S2, B2, _, _ = ex.floats()
                        ok = np.array_equal(S2[:d, :d], self.ev.S) and np.array_equal(B2[:d], self.ev.B)
                        if not ok:
                            raise RegistryError("archive inconsistent with the exact statistic (bitwise check)")
                        return {**out, "case": 2, "label": "exact:case2-backfill(exact-accumulation)",
                                "S_xz": S2[:d, d:], "S_zz": S2[d:, d:], "B_z": B2[d:], "exact_stats": ex,
                                "consistency": {"bitwise": True}}
                    Zo, Sxz, Szz, Bz = self._blocks_from(X, Y, w, cand)
                    Sxx = (Zo * w[:, None]).T @ Zo
                    rel = float(np.linalg.norm(Sxx - self.ev.S) / max(np.linalg.norm(self.ev.S), 1e-300))
                    if rel > 1e-9:
                        raise RegistryError(f"archive inconsistent with the stored statistic (rel {rel:.2e})")
                    return {**out, "case": 2, "label": "exact:case2-backfill", "S_xz": Sxz.T, "S_zz": Szz,
                            "B_z": Bz, "consistency": {"old_block_rel_diff": rel}}
                tried.append("backfill: no complete full archive")
            elif m == "reservoir":
                A = self.archive
                if isinstance(A, ReservoirArchive) and self.policy.allow_approximate_backfill and len(A.X):
                    X, Y, w = A.data()
                    Zo, Sxz, Szz, Bz = self._blocks_from(X, Y, w, cand)
                    Sxx_hat = (Zo * w[:, None]).T @ Zo
                    proxy = float(np.linalg.norm(Sxx_hat - self.ev.S) / max(np.linalg.norm(self.ev.S), 1e-300))
                    label = f"approximate:reservoir({len(A.X)}/{A.n})"
                    meas = {"old_block_rel_error_of_estimator": proxy,
                            "note": "proxy: the same estimator applied to the KNOWN old block"}
                    if self.policy.psd_repair:
                        # Schur complement of the exact old block in the estimated expansion. For any true Gram
                        # matrix it is >= lam I; lift every eigenvalue below lam up to lam (minimal PSD-consistent
                        # repair in the eigenbasis)
                        lamI = self.ev.lam * np.eye(d)
                        C = Szz + self.ev.lam * np.eye(dz) - Sxz @ np.linalg.solve(self.ev.S + lamI, Sxz.T)
                        ev_, V = np.linalg.eigh(0.5 * (C + C.T))
                        neg = np.clip(self.ev.lam - ev_, 0.0, None)
                        fix = (V * neg) @ V.T
                        Szz = Szz + fix
                        label += "+psd-repair"
                        meas.update(psd_repair_fro=float(np.linalg.norm(fix)),
                                    psd_repair_rel=float(np.linalg.norm(fix) / max(np.linalg.norm(Szz), 1e-300)),
                                    n_negative_schur_eigs=int((ev_ < 0).sum()),
                                    n_schur_eigs_below_lam=int((ev_ < self.ev.lam).sum()))
                    return {**out, "case": 2, "label": label, "S_xz": Sxz.T, "S_zz": Szz, "B_z": Bz,
                            "measured_error": meas}
                tried.append("reservoir: no reservoir archive or approximation not allowed")
            elif m == "zero_fill":
                if self.policy.allow_uncertified_zero_fill:
                    Sxz, Szz, Bz = zero
                    return {**out, "case": 2, "label": "approximate:zero-filled-UNCERTIFIED", "S_xz": Sxz,
                            "S_zz": Szz, "B_z": Bz}
                tried.append("zero_fill: refused (no certificate; uncertified zero-fill not allowed by policy)")
        raise RegistryError("cannot reconstruct historical statistics: " + " | ".join(tried))

    # -- the transaction ---------------------------------------------------------------------------------------------------
    def run(self, cand: FeatureFamily, dev: tuple[Array, Array], old_probes: Optional[list] = None,
            transfer_probes: Optional[list] = None, mode: str = "auto", prequential: Optional[dict] = None,
            isolate_only: bool = False) -> AdmissionResult:
        """``prequential``: out-of-sample residual statistics computed by the caller BEFORE the dev rows entered the
        evidence ({"z2_mean", "z2_expected", "ks_p"}); replaces the in-sample step-1 test. ``isolate_only``: the
        caller keeps the shared evidence frozen (protected residual modules) — steps 1-3 and 5 run, the decision is
        "isolate" (label "isolated-module") instead of a shared-statistic commit."""
        P = self.policy
        t0 = time.time()
        rec: dict = {"candidate": cand.record(), "time": t0, "policy": dataclasses.asdict(P), "steps": {}}
        before = {"registry_sha": self.reg.manifest()["manifest_sha256"], "evidence_digest": self.ev.state_digest()}
        rec["before"] = before
        Xd, Yd = np.asarray(dev[0], np.float64), np.asarray(dev[1], np.float64).reshape(len(dev[0]), -1)

        def reject(step: str, why: str) -> AdmissionResult:
            rec["decision"], rec["reason"] = "reject", f"{step}: {why}"
            rec["after"] = {"registry_sha": self.reg.manifest()["manifest_sha256"],
                            "evidence_digest": self.ev.state_digest()}
            rec["unchanged"] = rec["after"] == before
            rec["wall_s"] = time.time() - t0
            self.reg.log.append({"event": "reject", "name": cand.name, "family_id": cand.family_id,
                                 "reason": rec["reason"]})
            return AdmissionResult("reject", rec, self.ev)

        # 1. residual detection
        Zd = self.reg.features(Xd)
        mm = self.ev.mismatch(Zd, Yd) if prequential is None else {**prequential, "source": "prequential"}
        # one-sided: only UNDER-dispersion of the predictive (residuals larger than the posterior expects) counts
        systematic = bool(mm["z2_mean"] > P.mismatch_ratio * mm["z2_expected"]
                          or (mm["ks_p"] < P.mismatch_alpha and mm["z2_mean"] > mm["z2_expected"]))
        rec["steps"]["1_residual"] = {**mm, "dev_mse": _mse(self.ev.predict(Zd), Yd), "systematic": systematic}
        if P.require_residual and not systematic:
            return reject("1_residual", "no systematic unexplained residual")
        # 2. candidate admissibility
        try:
            self.reg.check_admissible(cand)
        except RegistryError as e:
            rec["steps"]["2_candidate"] = {"admissible": False, "error": str(e)}
            return reject("2_candidate", str(e))
        rec["steps"]["2_candidate"] = {"admissible": True, "family_id": cand.family_id}
        # 3. dev usefulness (dev data only, k-fold): how much of the committed mechanism's dev residual does the
        #    candidate family explain out of fold? (residual on [candidate, 1] vs intercept only; refitting the whole
        #    expanded model on a small dev set would measure the dev set's size, not the candidate)
        gain, mse0, mse1 = residual_gain(cand(Xd), Yd - self.ev.predict(Zd), P.lam_dev, P.dev_folds)
        rec["steps"]["3_dev"] = {"kfold_mse_residual_intercept": mse0, "kfold_mse_residual_candidate": mse1,
                                 "gain": gain}
        if gain < P.min_dev_gain:
            return reject("3_dev", f"dev gain {gain:.3f} < {P.min_dev_gain}")
        if isolate_only:
            rec["steps"]["5_cost"] = {**cand.cost(0, self.ev.k), "candidate_width": cand.out_dim}
            rec["decision"], rec["label"] = "isolate", "isolated-module"
            rec["reason"] = "protected residual module: shared evidence frozen by the caller"
            rec["after"] = {"registry_sha": self.reg.manifest()["manifest_sha256"],
                            "evidence_digest": self.ev.state_digest()}
            rec["unchanged"] = rec["after"] == before
            rec["wall_s"] = time.time() - t0
            self.reg.log.append({"event": "isolate", "name": cand.name, "family_id": cand.family_id})
            return AdmissionResult("isolate", rec, self.ev)
        # 4. statistic reconstruction
        try:
            rc = self.reconstruct(cand, mode)
        except RegistryError as e:
            rec["steps"]["4_reconstruct"] = {"error": str(e)}
            return reject("4_reconstruct", str(e))
        rec["steps"]["4_reconstruct"] = {k: v for k, v in rc.items()
                                         if k not in ("S_xz", "S_zz", "B_z", "exact_stats")}
        try:
            new_ev = self.ev.expanded(cand.out_dim, rc["S_xz"], rc["S_zz"], rc["B_z"], rc["label"],
                                      exact_stats=rc.get("exact_stats"))
        except SolverError as e:
            rec["steps"]["4_reconstruct"]["positive_definite"] = False
            return reject("4_reconstruct", f"expanded statistic not positive definite: {e}")
        rec["steps"]["4_reconstruct"]["positive_definite"] = True
        # 5. cost / capacity
        d = self.ev.d
        A = new_ev.S + new_ev.lam * np.eye(new_ev.d)
        Sxx_l = A[:d, :d]
        Sxz, Szz = A[:d, d:], A[d:, d:] - new_ev.lam * np.eye(cand.out_dim)
        schur = Szz - Sxz.T @ np.linalg.solve(Sxx_l, Sxz)
        ev_s = np.linalg.eigvalsh(0.5 * (schur + schur.T)) if schur.size else np.zeros(0)
        tr = float(np.trace(new_ev.S)) or 1.0
        hist_rank = int((ev_s > P.schur_rel_tol * tr).sum())
        pb = new_ev.persistent_bytes()["total"] + self.reg.persistent_bytes() + cand.param_bytes()
        input_nov = None
        env = self.envelope or (self.window.all if self.window is not None else None)
        if env is not None and not env.empty:
            outside = np.any((Xd < env.lo[None]) | (Xd > env.hi[None]), axis=1)
            input_nov = float(outside.mean())
        rec["steps"]["5_cost"] = {**cand.cost(self.ev.d, self.ev.k), "persistent_bytes_after": int(pb),
                                  "historical_schur_rank": hist_rank, "candidate_width": cand.out_dim,
                                  "input_novelty_frac_outside_history_envelope": input_nov,
                                  "structural_novelty_dev_gain": gain}
        if P.max_bytes is not None and pb > P.max_bytes:
            return reject("5_cost", f"persistent bytes {pb} > budget {P.max_bytes}")
        # 6. old capabilities + transfer
        regress = []
        olds = []
        for name, Xo, Yo in (old_probes or []):
            Yo = np.asarray(Yo, np.float64).reshape(len(Xo), -1)
            Zo_old = self.reg.features(Xo)
            p0 = self.ev.predict(Zo_old)
            p1 = new_ev.predict(np.concatenate([Zo_old, cand(Xo)], 1))
            m0, m1 = _mse(p0, Yo), _mse(p1, Yo)
            ok = m1 <= m0 * (1 + P.old_tol_rel) + P.old_tol_abs
            olds.append({"probe": name, "mse_before": m0, "mse_after": m1, "max_abs_pred_change":
                         float(np.abs(p1 - p0).max()) if len(p0) else 0.0, "ok": bool(ok)})
            if not ok:
                regress.append(name)
        trans = []
        for name, Xt, Yt in (transfer_probes or []):
            Yt = np.asarray(Yt, np.float64).reshape(len(Xt), -1)
            Zt = self.reg.features(Xt)
            trans.append({"probe": name, "mse_before": _mse(self.ev.predict(Zt), Yt),
                          "mse_after": _mse(new_ev.predict(np.concatenate([Zt, cand(Xt)], 1)), Yt)})
        rec["steps"]["6_old_and_transfer"] = {"old": olds, "transfer": trans, "regressed": regress}
        # 7. decision
        if regress:
            if P.on_old_regression == "isolate":
                rec["decision"] = "isolate"
                rec["reason"] = f"old capabilities regressed: {regress}; admit only as an isolated module"
                rec["after"] = {"registry_sha": self.reg.manifest()["manifest_sha256"],
                                "evidence_digest": self.ev.state_digest()}
                rec["unchanged"] = rec["after"] == before
                rec["wall_s"] = time.time() - t0
                self.reg.log.append({"event": "isolate", "name": cand.name, "family_id": cand.family_id})
                return AdmissionResult("isolate", rec, self.ev)
            return reject("6_old", f"old capabilities regressed: {regress}")
        self.reg._append(cand, {"label": rc["label"], "case": rc["case"], "dev_gain": gain})
        rec["decision"] = "commit"
        rec["label"] = rc["label"]
        rec["after"] = {"registry_sha": self.reg.manifest()["manifest_sha256"],
                        "evidence_digest": new_ev.state_digest()}
        rec["wall_s"] = time.time() - t0
        return AdmissionResult("commit", rec, new_ev)
