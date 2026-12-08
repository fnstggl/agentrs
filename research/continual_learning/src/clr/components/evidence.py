"""Component B — exact local evidence mechanisms (DIRECTIVE Part 5 §14).

``LinearEvidence`` is a linear-in-parameter local mechanism y = W^T z + noise over a fixed feature vector z (from
``clr.components.registry``), with the §14 interface:

    predict(features, context)            predict_uncertainty(features, context)
    observe(features, target, evidence_id, weight)
    propose_update()  commit_update()  rollback_update()
    save_state(path)  load_state(path)    parameter_count()  persistent_bytes()  dependency_manifest()

plus ``retract`` / ``correct`` (evidence revision), ``merge`` (combining replicas) and ``expanded`` / ``pruned``
(feature admission / exact sub-block pruning, used by ``clr.components.admission``).

Statistics (frequency weights w_i >= 0, i.e. w_i = how many times observation i counts):
    S = sum w z z^T,  B = sum w z y^T,  sw = sum w,  syy = sum w y^2 (per output),
    A = S + lam I,    W = A^{-1} (B + lam m0)          (ridge = posterior mean; m0 = prior mean, default 0).
Conjugate Normal-Inverse-Gamma posterior (prior w ~ N(m0, sigma^2 (lam I)^{-1}), sigma^2 ~ IG(a0, b0), outputs
independent given a shared precision matrix): natural parameters Lambda_n = lam I + S, eta_n = lam m0 + B,
a_n = a0 + sw / 2, b_n = b0 + (syy + lam |m0|^2 - <m_n, eta_n>) / 2 per output — all additive in the evidence, hence
exactly mergeable / retractable in exact arithmetic [THM-src: standard conjugate algebra; R2-NUM on X1 O2(a): the
unknown-variance Gaussian is exactly additive]. Predictive: Student-t with 2 a_n degrees of freedom, location
z^T m_n, squared scale (b_n / a_n)(1 + z^T Lambda_n^{-1} z).

Accumulation modes (``accumulation=``):
  * "float64" (reference): BLAS accumulation. Order / chunking / merge / retraction are TOLERANCE equalities
    (O(n eps) relative), never claimed bitwise.
  * "exact": ``clr.components.exact_sum.ExactLSStats`` — integer accumulation. The statistic is a function of the
    MULTISET of committed evidence only: bitwise identical under any order, chunking, merge tree and add/retract
    history [THM-ours, exact_sum docstring]. Combined with solver="canonical" (fsum Cholesky) and
    predict_mode="exact" or "canonical", W and predictions are bitwise reproducible independent of BLAS / LAPACK,
    threads and query batching (tests/test_components.py). This realises R2-NUM's constructive fix (canonical order
    + exactly rounded accumulation + cold solve + canonical dot) with an exact, invertible accumulator.

Evidence ledger (deduplication, revision):
  * every evidence id maps to the sha256 of its contribution (features, targets, weights, shapes);
  * re-observing an ACTIVE id with the same content is a no-op ("duplicate"): replay cannot double-count;
    with different content it raises ``EvidenceConflict`` (use ``correct``);
  * ``retract(id)`` removes the contribution (needs the contribution: kept if ``retain_contributions`` or resupplied
    and checked against the digest); the id becomes a TOMBSTONE: it can only come back through ``correct`` (new
    version), never by a silent re-observe;
  * ``correct(id, ...)`` = retract the active version (if any) + add the new content as version v+1.
Transactions: observe / retract / correct only STAGE operations; ``propose_update`` builds the candidate state on
copies (predictions unchanged); ``commit_update`` swaps it in; ``rollback_update`` discards it (the committed state is
bitwise untouched — tested). ``auto_commit=True`` commits after every staged operation.

Persistence: ``state_dict`` holds the statistics AND the fitted W (deterministic protected evaluation never needs to
re-solve: RET-G / R2-NUM N4b found LAPACK solves change with thread count), the ledger, the exact accumulators (exact
mode, lossless bytes) and the configuration; ``save_state`` uses the checksummed, pickle-free ``clr.verify.save_state``.
``verify_weights`` re-solves and reports the difference (tolerance; it never silently replaces the persisted W).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import Any, Optional

import numpy as np
from scipy import linalg as sla
from scipy import stats as sst

from .exact_sum import ExactLSStats, canonical_cholesky, canonical_matmul, canonical_solve_chol, exact_matmul

Array = np.ndarray
HERE = os.path.dirname(os.path.abspath(__file__))


class EvidenceConflict(ValueError):
    """An evidence id was re-used with different content, or a tombstoned id was re-observed."""


class MergeConflict(ValueError):
    """Two evidence states cannot be merged without double counting or contradiction."""


class SolverError(RuntimeError):
    """The (expanded) statistic is not positive definite or the solver failed: never silently returns."""


def _digest(Z: Array, Y: Array, w: Array) -> str:
    h = hashlib.sha256()
    for a in (Z, Y, w):
        a = np.ascontiguousarray(a, dtype=np.float64)
        h.update(f"{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()[:32]


def _file_sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


class LinearEvidence:
    KIND = "linear-gaussian-nig-v1"

    def __init__(self, dim: int, out_dim: int, lam: float = 1.0, prior_mean: Optional[Array] = None,
                 a0: float = 1.0, b0: float = 1.0, accumulation: str = "float64", solver: str = "cholesky",
                 predict_mode: str = "blas", retain_contributions: bool = False, schema: Optional[dict] = None,
                 name: str = "evidence", auto_commit: bool = False):
        if accumulation not in ("float64", "exact"):
            raise ValueError(accumulation)
        if solver not in ("cholesky", "canonical"):
            raise ValueError(solver)
        if predict_mode not in ("blas", "canonical", "exact"):
            raise ValueError(predict_mode)
        if not lam > 0:
            raise ValueError("lam must be > 0 (A = S + lam I must be positive definite)")
        self.d, self.k = int(dim), int(out_dim)
        self.lam, self.a0, self.b0 = float(lam), float(a0), float(b0)
        self.m0 = None if prior_mean is None else np.asarray(prior_mean, np.float64).reshape(self.d, self.k).copy()
        self.accumulation, self.solver, self.predict_mode = accumulation, solver, predict_mode
        self.retain = bool(retain_contributions)
        self.schema = dict(schema or {"features": f"anonymous-{self.d}"})
        self.name, self.auto_commit = name, bool(auto_commit)
        # committed state
        self.S = np.zeros((self.d, self.d))
        self.B = np.zeros((self.d, self.k))
        self.sw = 0.0
        self.syy = np.zeros(self.k)
        self.exact: Optional[ExactLSStats] = ExactLSStats(self.d, self.k) if accumulation == "exact" else None
        self.W = np.zeros((self.d, self.k)) if self.m0 is None else self.m0.copy()
        self.ledger: dict[str, dict] = {}
        self.contrib: dict[str, tuple[Array, Array, Array]] = {}
        self.version = 0
        self.taints: list[str] = []
        self._chol = None
        # transaction
        self.pending: list[tuple] = []
        self._proposal: Optional[dict] = None

    # =================================================================================================================
    # input normalisation
    # =================================================================================================================
    def _norm(self, features, target, weight) -> tuple[Array, Array, Array]:
        Z = np.asarray(features, np.float64)
        Z = Z.reshape(1, -1) if Z.ndim == 1 else Z
        if Z.shape[1] != self.d:
            raise ValueError(f"features have {Z.shape[1]} columns, mechanism has {self.d}")
        Y = np.asarray(target, np.float64).reshape(len(Z), self.k)
        w = np.broadcast_to(np.asarray(weight, np.float64), (len(Z),)).copy()
        if not (np.all(np.isfinite(Z)) and np.all(np.isfinite(Y)) and np.all(np.isfinite(w))):
            raise ValueError("non-finite evidence")
        if np.any(w < 0):
            raise ValueError("weights must be >= 0 (frequency weights)")
        return np.ascontiguousarray(Z), np.ascontiguousarray(Y), w

    # =================================================================================================================
    # staging (observe / retract / correct)
    # =================================================================================================================
    def _pending_ids(self) -> dict:
        return {op[1]: op for op in self.pending}

    def observe(self, features, target, evidence_id: str, weight=1.0) -> str:
        """Stage new evidence. Returns "staged", "duplicate" (no-op) — or raises EvidenceConflict."""
        if not isinstance(evidence_id, str) or not evidence_id:
            raise ValueError("evidence_id must be a non-empty str")
        Z, Y, w = self._norm(features, target, weight)
        dg = _digest(Z, Y, w)
        pend = self._pending_ids()
        if evidence_id in pend:
            op = pend[evidence_id]
            if op[0] == "add" and op[5] == dg:
                return "duplicate"
            raise EvidenceConflict(f"{evidence_id}: already staged with different content / operation")
        led = self.ledger.get(evidence_id)
        if led is not None:
            if led["active"] and led["digest"] == dg:
                return "duplicate"
            if led["active"]:
                raise EvidenceConflict(f"{evidence_id}: active with different content; use correct()")
            raise EvidenceConflict(f"{evidence_id}: retracted (tombstone); use correct() to re-introduce it")
        self.pending.append(("add", evidence_id, Z, Y, w, dg, 1))
        self._proposal = None
        if self.auto_commit:
            self.commit_update()
        return "staged"

    def observe_many(self, Z, Y, ids, weights=None) -> list[str]:
        Z = np.asarray(Z, np.float64)
        Y = np.asarray(Y, np.float64).reshape(len(Z), -1)
        ac, self.auto_commit = self.auto_commit, False
        out = [self.observe(Z[i], Y[i], ids[i], 1.0 if weights is None else weights[i]) for i in range(len(Z))]
        self.auto_commit = ac
        if ac:
            self.commit_update()
        return out

    def _contribution(self, evidence_id: str, features, target, weight) -> tuple[Array, Array, Array, str]:
        led = self.ledger[evidence_id]
        if features is None:
            if evidence_id not in self.contrib:
                raise EvidenceConflict(f"{evidence_id}: contribution not retained; resupply features/target/weight")
            Z, Y, w = self.contrib[evidence_id]
        else:
            Z, Y, w = self._norm(features, target, 1.0 if weight is None else weight)
        dg = _digest(Z, Y, w)
        if dg != led["digest"]:
            raise EvidenceConflict(f"{evidence_id}: resupplied contribution does not match the ledger digest")
        return Z, Y, w, dg

    def retract(self, evidence_id: str, features=None, target=None, weight=None) -> str:
        led = self.ledger.get(evidence_id)
        if led is None or not led["active"]:
            raise EvidenceConflict(f"{evidence_id}: not an active evidence id")
        if evidence_id in self._pending_ids():
            raise EvidenceConflict(f"{evidence_id}: has a staged operation")
        Z, Y, w, dg = self._contribution(evidence_id, features, target, weight)
        self.pending.append(("retract", evidence_id, Z, Y, w, dg, led["version"]))
        self._proposal = None
        if self.auto_commit:
            self.commit_update()
        return "staged"

    def correct(self, evidence_id: str, features, target, weight=1.0, old_features=None, old_target=None,
                old_weight=None) -> str:
        """Replace evidence_id's content by a new version (retracts the active version first, if any)."""
        led = self.ledger.get(evidence_id)
        if led is None:
            raise EvidenceConflict(f"{evidence_id}: unknown id (use observe)")
        if evidence_id in self._pending_ids():
            raise EvidenceConflict(f"{evidence_id}: has a staged operation")
        ac, self.auto_commit = self.auto_commit, False
        if led["active"]:
            Z0, Y0, w0, dg0 = self._contribution(evidence_id, old_features, old_target, old_weight)
            self.pending.append(("retract", evidence_id, Z0, Y0, w0, dg0, led["version"]))
        Z, Y, w = self._norm(features, target, weight)
        self.pending.append(("add", evidence_id, Z, Y, w, _digest(Z, Y, w), led["version"] + 1))
        self.auto_commit = ac
        self._proposal = None
        if ac:
            self.commit_update()
        return "staged"

    # =================================================================================================================
    # transaction
    # =================================================================================================================
    def _apply_ops(self, ops) -> dict:
        S, B, sw, syy = self.S.copy(), self.B.copy(), self.sw, self.syy.copy()
        ex = self.exact.copy() if self.exact is not None else None
        for op, _id, Z, Y, w, _dg, _v in ops:
            sign = 1 if op == "add" else -1
            if ex is not None:
                ex.update(Z, Y, w, sign)
            else:
                Zw = Z * w[:, None]
                S += sign * (Zw.T @ Z)
                B += sign * (Zw.T @ Y)
                sw += sign * float(w.sum())
                syy += sign * (w[:, None] * Y * Y).sum(axis=0)
        if ex is not None:
            ex.canonicalize()
            S, B, sw, syy = ex.floats()
        else:
            S = 0.5 * (S + S.T)
        return {"S": S, "B": B, "sw": sw, "syy": syy, "exact": ex}

    def _rhs(self, B: Array) -> Array:
        return B if self.m0 is None else B + self.lam * self.m0

    def _solve(self, S: Array, B: Array) -> tuple[Array, Any]:
        A = S + self.lam * np.eye(self.d)
        try:
            if self.solver == "canonical":
                L = canonical_cholesky(A)
                return canonical_solve_chol(L, self._rhs(B)), ("canonical", L)
            c = sla.cho_factor(A, lower=True, check_finite=True)
            # C-contiguous: a persisted-and-reloaded W must take the same BLAS path as the in-memory one
            return np.ascontiguousarray(sla.cho_solve(c, self._rhs(B), check_finite=False)), ("lapack", c)
        except (np.linalg.LinAlgError, ValueError) as e:
            raise SolverError(f"{self.name}: A = S + lam I is not numerically positive definite ({e})") from e

    def propose_update(self) -> dict:
        cand = self._apply_ops(self.pending)
        W, chol = self._solve(cand["S"], cand["B"])
        cand.update(W=W, chol=chol)
        self._proposal = cand
        n_add = sum(1 for o in self.pending if o[0] == "add")
        n_ret = sum(1 for o in self.pending if o[0] == "retract")
        dW = float(np.linalg.norm(W - self.W))
        return {"n_add": n_add, "n_retract": n_ret, "delta_W_fro": dW,
                "W_fro": float(np.linalg.norm(W)), "pd": True}

    def commit_update(self) -> dict:
        if self._proposal is None:
            self.propose_update()
        p = self._proposal
        self.S, self.B, self.sw, self.syy, self.exact = p["S"], p["B"], p["sw"], p["syy"], p["exact"]
        self.W, self._chol = p["W"], p["chol"]
        for op, eid, Z, Y, w, dg, v in self.pending:
            if op == "add":
                self.ledger[eid] = {"digest": dg, "version": v, "active": True, "rows": int(len(Z)),
                                    "weight": float(w.sum())}
                if self.retain:
                    self.contrib[eid] = (Z, Y, w)
            else:
                self.ledger[eid] = {**self.ledger[eid], "active": False}
                self.contrib.pop(eid, None)
        n = len(self.pending)
        self.pending, self._proposal = [], None
        self.version += 1
        return {"version": self.version, "n_ops": n, "state_digest": self.state_digest()}

    def rollback_update(self) -> dict:
        n = len(self.pending)
        self.pending, self._proposal = [], None
        return {"discarded_ops": n, "version": self.version}

    # =================================================================================================================
    # prediction and uncertainty
    # =================================================================================================================
    def _Z(self, features) -> Array:
        Z = np.asarray(features, np.float64)
        return Z.reshape(1, -1) if Z.ndim == 1 else Z

    def predict(self, features, context: Any = None, use: str = "committed") -> Array:
        """context is accepted for interface compatibility (a LinearEvidence is a single local mechanism; routing
        between mechanisms is the caller's job)."""
        W = self.W if use == "committed" else self._proposal["W"]
        Z = self._Z(features)
        if self.predict_mode == "exact":
            return exact_matmul(Z, W)
        if self.predict_mode == "canonical":
            return canonical_matmul(Z, W)
        return Z @ W

    def _quad(self, Z: Array) -> Array:
        """q(z) = z^T Lambda_n^{-1} z (uses the committed factor; tolerance, not bitwise)."""
        if self._chol is None:
            _, self._chol = self._solve(self.S, self.B)
        kind, c = self._chol
        L = c if kind == "canonical" else (c[0] if c[1] else c[0].T)
        V = sla.solve_triangular(np.tril(L) if kind != "canonical" else L, Z.T, lower=True, check_finite=False)
        return (V * V).sum(axis=0)

    def posterior(self) -> dict:
        eta = self._rhs(self.B)
        a_n = self.a0 + 0.5 * self.sw
        quad0 = 0.0 if self.m0 is None else self.lam * (self.m0 ** 2).sum(axis=0)
        raw = self.b0 + 0.5 * (self.syy + quad0 - (self.W * eta).sum(axis=0))
        b_n = np.maximum(raw, self.b0)
        return {"Lambda": self.S + self.lam * np.eye(self.d), "eta": eta, "mean": self.W, "a": a_n, "b": b_n,
                "b_clamped": bool(np.any(raw < self.b0))}

    def predict_uncertainty(self, features, context: Any = None) -> dict:
        Z = self._Z(features)
        post = self.posterior()
        q = self._quad(Z)
        a, b = post["a"], post["b"]
        nu = 2.0 * a
        scale2 = (b / a)[None, :] * (1.0 + q)[:, None]
        sigma2_mean = b / (a - 1.0) if a > 1.0 else np.full(self.k, np.inf)
        return {"mean": Z @ self.W, "q": q, "dof": nu, "scale2": scale2,
                "predictive_var": scale2 * (nu / (nu - 2.0)) if nu > 2 else np.full_like(scale2, np.inf),
                "epistemic_var": q[:, None] * sigma2_mean[None, :], "noise_var_mean": sigma2_mean}

    def mismatch(self, features, target) -> dict:
        """Calibration test of NEW data against the posterior predictive (Student-t): KS test of the PIT values and
        the mean squared standardised residual (expected nu/(nu-2)). Small p => systematic mechanism mismatch."""
        Z = self._Z(features)
        Y = np.asarray(target, np.float64).reshape(len(Z), self.k)
        u = self.predict_uncertainty(Z)
        r = (Y - u["mean"]) / np.sqrt(u["scale2"])
        pit = sst.t.cdf(r, df=u["dof"]).ravel()
        ks = sst.kstest(pit, "uniform")
        nu = u["dof"]
        return {"n": int(len(Z)), "mean_logpdf": float(np.mean(sst.t.logpdf(r, df=nu) - 0.5 * np.log(u["scale2"]))),
                "z2_mean": float(np.mean(r ** 2)), "z2_expected": float(nu / (nu - 2)) if nu > 2 else float("inf"),
                "ks_p": float(ks.pvalue), "pit_mean": float(pit.mean())}

    def sealing_ready(self, probe_features, max_epistemic_std: float) -> dict:
        """Avoid premature sealing: a mechanism is ready to seal on a probe region only when its epistemic standard
        deviation there is below the declared tolerance."""
        u = self.predict_uncertainty(probe_features)
        s = float(np.sqrt(np.max(u["epistemic_var"])))
        return {"ready": bool(s <= max_epistemic_std), "max_epistemic_std": s, "dof": float(u["dof"])}

    # =================================================================================================================
    # merge, expansion, pruning
    # =================================================================================================================
    def _compat(self, other: "LinearEvidence") -> None:
        keys = ("d", "k", "lam", "a0", "b0", "accumulation", "schema")
        for kk in keys:
            if getattr(self, kk) != getattr(other, kk):
                raise MergeConflict(f"incompatible states: {kk} differs")
        if (self.m0 is None) != (other.m0 is None) or (self.m0 is not None and not np.array_equal(self.m0, other.m0)):
            raise MergeConflict("incompatible priors")
        if self.pending or other.pending:
            raise MergeConflict("commit or roll back pending operations before merging")

    def merge(self, other: "LinearEvidence") -> "LinearEvidence":
        """New state = evidence of self UNION other, each evidence id counted once. Overlapping active ids must have
        identical content and one side must retain the contribution (it is subtracted once); otherwise MergeConflict.
        A tombstone on either side wins only if the other side has the same version (else conflict)."""
        self._compat(other)
        out = copy.deepcopy(self)
        out.pending, out._proposal = [], None
        dup_ops = []
        for eid, lo in other.ledger.items():
            ls = self.ledger.get(eid)
            if ls is None:
                continue
            if ls["active"] and lo["active"]:
                if ls["digest"] != lo["digest"]:
                    raise MergeConflict(f"{eid}: same id, different content")
                src = self.contrib.get(eid) or other.contrib.get(eid)
                if src is None:
                    raise MergeConflict(f"{eid}: overlapping evidence without a retained contribution")
                dup_ops.append(("retract", eid, *src, ls["digest"], ls["version"]))
            elif ls["active"] != lo["active"]:
                raise MergeConflict(f"{eid}: active on one side, retracted on the other")
        if self.exact is not None:
            ex = self.exact.copy()
            ex.add(other.exact)
            out.exact = ex
            out.S, out.B, out.sw, out.syy = ex.floats()
        else:
            out.S = self.S + other.S
            out.B = self.B + other.B
            out.sw = self.sw + other.sw
            out.syy = self.syy + other.syy
        if dup_ops:
            cand = out._apply_ops(dup_ops)
            out.S, out.B, out.sw, out.syy, out.exact = cand["S"], cand["B"], cand["sw"], cand["syy"], cand["exact"]
        elif out.exact is not None:
            out.exact.canonicalize()
            out.S, out.B, out.sw, out.syy = out.exact.floats()
        for eid, lo in other.ledger.items():
            if eid not in out.ledger:
                out.ledger[eid] = dict(lo)
                if eid in other.contrib:
                    out.contrib[eid] = other.contrib[eid]
        out.taints = sorted(set(self.taints) | set(other.taints))
        out.W, out._chol = out._solve(out.S, out.B)
        out.version = max(self.version, other.version) + 1
        return out

    def expanded(self, dz: int, S_xz: Array, S_zz: Array, B_z: Array, label: str,
                 exact_stats: Optional[ExactLSStats] = None, schema: Optional[dict] = None) -> "LinearEvidence":
        """A NEW state over [old features, dz new features] with the given cross/new blocks (computed by the caller,
        e.g. exact backfill, certified zero, or an acknowledged approximation named in ``label``). Raises SolverError
        if the expanded statistic is not positive definite (inexact admission can make it indefinite: R2-NUM O5).
        In exact mode the caller must pass ``exact_stats`` over the full expanded features (exact backfill)."""
        if self.pending:
            raise RuntimeError("commit or roll back pending operations first")
        d2 = self.d + int(dz)
        out = copy.deepcopy(self)
        out.d = d2
        out.schema = dict(schema or {**self.schema, "features": f"{self.schema.get('features')}+{dz}"})
        S = np.zeros((d2, d2))
        S[:self.d, :self.d] = self.S
        S[:self.d, self.d:] = S_xz
        S[self.d:, :self.d] = np.asarray(S_xz).T
        S[self.d:, self.d:] = S_zz
        B = np.vstack([self.B, np.asarray(B_z).reshape(dz, self.k)])
        if self.exact is not None:
            if exact_stats is None:
                raise ValueError("exact accumulation: expansion needs exact statistics over the expanded features")
            ex = exact_stats.copy()
            ex.canonicalize()
            out.exact = ex
            S, B, sw, syy = ex.floats()
            out.sw, out.syy = sw, syy
        out.S, out.B = S, B
        if out.m0 is not None:
            out.m0 = np.vstack([self.m0, np.zeros((dz, self.k))])
        if not label.startswith("exact"):
            out.taints = sorted(set(self.taints) | {label})
        out.W, out._chol = out._solve(out.S, out.B)
        out.version = self.version + 1
        # contributions retained by id are in the OLD feature space; they are dropped (re-derivable from an archive)
        out.contrib = {}
        out.retain = False
        return out

    def pruned(self, keep: Array, label: str = "exact:subblock") -> "LinearEvidence":
        """Exact sub-block pruning (X1 Prop 4): the statistics of the kept features are sub-blocks of the old ones
        (bitwise). The caller must TOMBSTONE the pruned feature keys (R2-NUM O4)."""
        keep = np.asarray(keep, int)
        out = copy.deepcopy(self)
        out.d = len(keep)
        out.S = self.S[np.ix_(keep, keep)].copy()
        out.B = self.B[keep].copy()
        if self.m0 is not None:
            out.m0 = self.m0[keep].copy()
        if self.exact is not None:
            ex = ExactLSStats(len(keep), self.k)
            pos = {(int(i), int(j)): t for t, (i, j) in enumerate(zip(*self.exact.iu))}
            sel = [pos[(int(keep[a]), int(keep[b]))] if keep[a] <= keep[b] else pos[(int(keep[b]), int(keep[a]))]
                   for a, b in zip(*ex.iu)]
            ex.S.k = self.exact.S.k[sel].copy()
            ex.S.s = self.exact.S.s
            ex.B.k = self.exact.B.k[keep].copy()
            ex.B.s = self.exact.B.s
            ex.sw, ex.syy = self.exact.sw.copy(), self.exact.syy.copy()
            ex.canonicalize()
            out.exact = ex
        out.W, out._chol = out._solve(out.S, out.B)
        out.contrib, out.retain = {}, False
        out.version = self.version + 1
        return out

    # =================================================================================================================
    # persistence, accounting, manifest
    # =================================================================================================================
    def config(self) -> dict:
        return {"kind": self.KIND, "dim": self.d, "out_dim": self.k, "lam": self.lam, "a0": self.a0, "b0": self.b0,
                "accumulation": self.accumulation, "solver": self.solver, "predict_mode": self.predict_mode,
                "retain_contributions": self.retain, "schema": json.dumps(self.schema, sort_keys=True),
                "name": self.name}

    def state_digest(self) -> str:
        from ..verify import tree_digest
        st = {"S": self.S, "B": self.B, "W": self.W, "sw": float(self.sw), "syy": self.syy}
        if self.exact is not None:
            st["exact"] = self.exact.to_arrays()
        return tree_digest(st)

    def state_dict(self) -> dict:
        if self.pending:
            raise RuntimeError("uncommitted operations: commit or roll back before saving")
        ids = sorted(self.ledger)
        sd = {"config": self.config(), "S": self.S, "B": self.B, "sw": float(self.sw), "syy": self.syy,
              "W": self.W, "version": int(self.version), "taints": list(self.taints),
              "m0": self.m0 if self.m0 is not None else None,
              "ledger": {"ids": ids, "digests": [self.ledger[i]["digest"] for i in ids],
                         "versions": np.array([self.ledger[i]["version"] for i in ids], np.int64),
                         "active": np.array([self.ledger[i]["active"] for i in ids], bool),
                         "rows": np.array([self.ledger[i]["rows"] for i in ids], np.int64),
                         "weight": np.array([self.ledger[i]["weight"] for i in ids], np.float64)},
              "contrib": {i: {"Z": z, "Y": y, "w": w} for i, (z, y, w) in sorted(self.contrib.items())}}
        if self.exact is not None:
            sd["exact"] = self.exact.to_arrays()
        return sd

    @classmethod
    def from_state_dict(cls, sd: dict) -> "LinearEvidence":
        c = sd["config"]
        ev = cls(int(c["dim"]), int(c["out_dim"]), float(c["lam"]), sd.get("m0"), float(c["a0"]), float(c["b0"]),
                 c["accumulation"], c["solver"], c["predict_mode"], bool(c["retain_contributions"]),
                 json.loads(c["schema"]), c["name"])
        ev.load_state_dict(sd)
        return ev

    def load_state_dict(self, sd: dict) -> None:
        self.S, self.B = np.array(sd["S"], np.float64), np.array(sd["B"], np.float64)
        self.d, self.k = self.B.shape
        self.sw, self.syy = float(sd["sw"]), np.array(sd["syy"], np.float64)
        self.W = np.array(sd["W"], np.float64)
        self.version, self.taints = int(sd["version"]), list(sd["taints"])
        self.m0 = None if sd.get("m0") is None else np.array(sd["m0"], np.float64)
        L = sd["ledger"]
        self.ledger = {i: {"digest": L["digests"][t], "version": int(L["versions"][t]),
                           "active": bool(L["active"][t]), "rows": int(L["rows"][t]),
                           "weight": float(L["weight"][t])} for t, i in enumerate(L["ids"])}
        self.contrib = {i: (np.array(v["Z"]), np.array(v["Y"]), np.array(v["w"])) for i, v in sd["contrib"].items()}
        self.exact = ExactLSStats.from_arrays(sd["exact"]) if "exact" in sd else None
        self.pending, self._proposal, self._chol = [], None, None

    def save_state(self, path: str) -> str:
        from ..verify import save_state
        return save_state(self.state_dict(), path)

    @classmethod
    def load_state(cls, path: str) -> "LinearEvidence":
        from ..verify import load_state
        return cls.from_state_dict(load_state(path, verify=True))

    def verify_weights(self) -> dict:
        """Re-solve from the statistics and compare with the persisted W (tolerance + bitwise flag)."""
        W2, _ = self._solve(self.S, self.B)
        d = np.abs(W2 - self.W)
        return {"max_abs": float(d.max()) if d.size else 0.0,
                "rel_fro": float(np.linalg.norm(W2 - self.W) / max(np.linalg.norm(self.W), 1e-300)),
                "bitwise": bool(np.array_equal(W2.view(np.uint64), self.W.view(np.uint64)))}

    def parameter_count(self) -> int:
        """Trainable readout parameters (W). The statistics are state, not parameters."""
        return self.d * self.k

    def persistent_bytes(self) -> dict:
        led = sum(len(i.encode()) + 16 + 8 + 1 + 8 + 8 for i in self.ledger)
        contrib = sum(z.nbytes + y.nbytes + w.nbytes for z, y, w in self.contrib.values())
        stats = self.S.nbytes + self.B.nbytes + 8 + self.syy.nbytes
        ex = self.exact.nbytes() if self.exact is not None else 0
        tot = stats + self.W.nbytes + led + contrib + ex + (self.m0.nbytes if self.m0 is not None else 0)
        return {"total": int(tot), "statistics": int(stats), "weights": int(self.W.nbytes), "ledger": int(led),
                "contributions": int(contrib), "exact_accumulators": int(ex)}

    def dependency_manifest(self) -> dict:
        from ..verify import numerical_env
        env = numerical_env(threadpools=True)
        deterministic_env_free = (self.accumulation == "exact" and self.solver == "canonical"
                                  and self.predict_mode in ("exact", "canonical"))
        return {"mechanism": self.KIND, "config": self.config(), "state_digest": self.state_digest(),
                "feature_schema": self.schema,
                "code": {"evidence.py": _file_sha(os.path.join(HERE, "evidence.py")),
                         "exact_sum.py": _file_sha(os.path.join(HERE, "exact_sum.py"))},
                "persisted_W": True, "taints": list(self.taints),
                "exactness": "exact-in-arithmetic statistics" if not self.taints else "approximate: " + ";".join(
                    self.taints),
                "bitwise_reproducible": deterministic_env_free,
                "numerical_env": {} if deterministic_env_free else {k: v for k, v in env.items()
                                                                     if k.startswith(("numpy", "scipy", "pool:",
                                                                                      "env:OMP", "env:OPENBLAS"))}}
