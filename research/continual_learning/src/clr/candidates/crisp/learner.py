"""CRISP-lite — clr.evalx learner for CRISP (reviews/R3/SYN-WILD/DESIGN.md), operator CRISP-0c (sealed, seal_revert)
with the Round-4 changes (reviews/R4/ADV-EMP_on_CRISP.md, ADV-CAM_on_CRISP.md). Implemented by IMPL-B (designed
nothing here; EVAL-P5 scores it). Scope: E-B7 and E-B3 only (R4 verdict). Every deviation: README.md.

Two pool-vs-isolate rules (the decision the design leaves unsolved, D-SYNWILD-1):
  rule="design"      CRISP-0c (checks/crisp0b.py, seal_revert=True): certificates bind from the first batch (pool, check
                     every certified non-recipient region, anchor with doubling weights, pin); a local block grows iff
                     >= 4 batch points are outside every historical region and their misfit before (prequential) AND
                     after the update exceeds 4x the median region-local noise; sealed at the first growth, the
                     global weights of that batch reverted to their batch-start values.
  rule="posthoc100"  POST HOC (ADV-EMP's "EV-pool-t100", reviews/R4/checks/ADV-EMP_on_CRISP_poolrule.py): no
                     certificate constraint before the first growth (pure pooling); grow iff >= 4 points outside every
                     historical region AND the exact log marginal likelihood of the model expanded by the candidate
                     local block exceeds the current one's by > 100 nats (threshold read off ADV-EMP's seed-6 logs,
                     i.e. chosen after seeing data); sealed at the first growth with the same revert.

Round-4 changes (flags; prototype value in brackets; the equivalence test runs with every flag at its prototype value):
  excl_margin=0.5 [0]       new local gates exclude every historical region box INFLATED by (1 + margin) in
                            half-width (ADV-EMP O2 change 1: protection was exactly as wide as the boxes)
  tau_rule="cover" ["cap"]  a new region's tau is max(1, every creating point's score), never capped, so no creating
                            point is outside its own box (restores DESIGN G2's invariant, ADV-EMP O2 item 2); slack
                            joins still cap tau at tau_max but never shrink a box
  split_calibration=True [False]  centre/scale from the first half of the creating points, tau also covers the
                            second half (G4-style split calibration, ADV-EMP change 2; coverage is still MEASURED)
  eps_abs=1e-3, sig2_abs=1e-8 [0, 1e-12]  absolute band and noise floors (ADV-CAM O1: silence certified eps ~ 0)
  lineage monitor            each region keeps its version-0 reference on its version-0 audit points; drift of the
                            deployed function against it is logged at every re-certification and every row
                            (ADV-CAM O4: re-certification writes its own validator's reference) — monitor only
  max_local=24 [None]       compute guard on local blocks for both rules (A7.3's registered bound; ADV-EMP's cap for
                            EV-pool on E-B7); refused growths are counted
  predict_mode="rowwise" ["blas"]  batch-invariant inference kernels (bitwise identical single vs mixed batches)

Certificates are BOX certificates, reported with their grade (sealed-bitwise box / closed-form box / sampled monitor):
they state what holds on a box of input space, not that a capability (its input distribution) is retained.
"""
from __future__ import annotations

import json
import math
import re
from typing import Optional

import numpy as np

from .blocks import Affine, Local, ReluRF, Tensor, block_from_state, rowdot
from .util import rng_of, state_nbytes

Array = np.ndarray
AUDIT = 32
LAM_GRID = (1e-4, 1e-2, 1.0, 100.0)
RULES = ("design", "posthoc100")
FAMILIES = ("affine", "concat", "tensor")
GRADE_NONE, GRADE_SAMPLED, GRADE_CLOSED, GRADE_SEALED = 0, 1, 2, 3
GRADE_NAMES = {GRADE_NONE: "none", GRADE_SAMPLED: "sampled-monitor-box", GRADE_CLOSED: "closed-form-box",
               GRADE_SEALED: "sealed-bitwise-box"}


class Region:
    __slots__ = ("rid", "c", "h", "tau", "n", "ny", "sy", "syy", "sr2", "nr", "sig2", "cert", "lin", "n_conflict")

    def __init__(self, rid: int, c: Array, h: Array, tau: float):
        self.rid, self.c, self.h, self.tau = int(rid), c, h, float(tau)
        self.n = 0
        self.ny, self.sy, self.syy, self.sr2, self.nr = 0, 0.0, 0.0, 0.0, 0
        self.sig2 = None
        self.cert = None          # {lo, hi, version, f_ref, eps, active, exact_ok, W_ref}
        self.lin = None           # lineage reference: {lo, hi, f, eps, drift_max}
        self.n_conflict = 0

    def box(self):
        return self.c - self.tau * self.h, self.c + self.tau * self.h


class CrispLearner:
    def __init__(self, in_dim: int, out_dim: int, kind: str = "regression", seed: int = 0, rule: str = "design",
                 family: str = "affine", x_layout: Optional[str] = None, D_concat: int = 512, D_shared: int = 128,
                 D_local: int = 128, kappa: float = 4.0, h_min: float = 0.05, slack: float = 1.5, tau_max: float = 3.0,
                 lam_every: int = 8, eps_min_rel: float = 1e-3, rho: float = math.sqrt(0.005),
                 gate_dilation: float = 1.5, grow_min_points: int = 4, misfit_factor: float = 4.0,
                 bf_threshold: float = 100.0, excl_margin: float = 0.5, tau_rule: str = "cover",
                 split_calibration: bool = True, eps_abs: float = 1e-3, sig2_abs: float = 1e-8,
                 max_local: Optional[int] = 24, predict_mode: str = "rowwise", solver: str = "triangular",
                 lineage_tol: float = 1.0):
        if kind != "regression":
            raise ValueError("CRISP-lite: regression only (scope E-B7 / E-B3; ADV-CAM O1: the Gaussian bands do not "
                             "carry over to binary / count outcomes)")
        if rule not in RULES or family not in FAMILIES or tau_rule not in ("cover", "cap") \
                or predict_mode not in ("rowwise", "blas") or solver not in ("prototype", "triangular"):
            raise ValueError("bad configuration")
        self.in_dim, self.k, self.seed = int(in_dim), int(out_dim), int(seed)
        self.cfg = dict(rule=rule, family=family, x_layout=x_layout, D_concat=int(D_concat), D_shared=int(D_shared),
                        D_local=int(D_local), kappa=float(kappa), h_min=float(h_min), slack=float(slack),
                        tau_max=float(tau_max), lam_every=int(lam_every), eps_min_rel=float(eps_min_rel),
                        rho=float(rho), gate_dilation=float(gate_dilation), grow_min_points=int(grow_min_points),
                        misfit_factor=float(misfit_factor), bf_threshold=float(bf_threshold),
                        excl_margin=float(excl_margin), tau_rule=tau_rule, split_calibration=bool(split_calibration),
                        eps_abs=float(eps_abs), sig2_abs=float(sig2_abs),
                        max_local=None if max_local is None else int(max_local), predict_mode=predict_mode,
                        solver=solver, lineage_tol=float(lineage_tol))
        self.name = f"crisp-{'design' if rule == 'design' else 'posthoc100'}[{family}]"
        self.blocks = self._global_blocks()
        D = sum(b.dim for b in self.blocks)
        self.A = np.zeros((D, D))
        self.B = np.zeros((D, self.k))
        self.yy = np.zeros(self.k)
        self.n = 0
        self.W = np.zeros((D, self.k))
        self.lam = 1.0
        self.deff = 0.0
        self.sealed = False
        self.regions: list[Region] = []
        self.n_batches = 0
        self.log = {"violation_batches": 0, "pinned_batches": 0, "anchor_solves": 0, "conflict_points": 0,
                    "growth_events": [], "seal_batch": None, "joins": 0, "new_regions": 0, "ev_growth_tests": 0,
                    "ev_growth_positive": 0, "would_grow_capped": 0, "lineage_alarms": 0, "recertifications": 0}
        self._mon = self._mon_zero()
        self._grade_cache = None

    # ================================================================================================ construction
    def _global_blocks(self) -> list:
        fam, s = self.cfg["family"], self.seed
        if fam == "affine":
            return [Affine(list(range(self.in_dim)))]
        if fam == "concat":
            return [ReluRF(list(range(self.in_dim)), self.cfg["D_concat"], f"concat{s}")]
        lay = self.cfg["x_layout"]
        m = re.match(r"\[x\((\d+)\)", lay or "")
        if not m:
            raise ValueError("family='tensor' needs the PUBLIC input layout x_layout='[x(d), e(M)]' (schema-conditional)")
        d = int(m.group(1))
        if not 0 < d < self.in_dim:
            raise ValueError(f"family='tensor' needs descriptor columns after x (layout {lay!r}, in_dim {self.in_dim})")
        return [Tensor(list(range(d)), list(range(d, self.in_dim)), self.cfg["D_shared"], f"tensor{s}")]

    # ================================================================================================ algebra
    def slices(self) -> list:
        out, s = [], 0
        for b in self.blocks:
            out.append(slice(s, s + b.dim))
            s += b.dim
        return out

    def phi(self, X: Array) -> Array:
        return np.concatenate([b.feats(X) for b in self.blocks], 1)

    def _tri(self, L: Array, B: Array, lower: bool) -> Array:
        if self.cfg["solver"] == "prototype":
            return np.linalg.solve(L, B)
        from scipy.linalg import solve_triangular
        return solve_triangular(L, B, lower=lower)

    def _solve(self, A: Array, B: Array, lam: float):
        L = np.linalg.cholesky(A + lam * np.eye(len(A)))
        # C order always (scipy's solve_triangular returns Fortran order; np.linalg.solve C): a reloaded state is C
        # ordered, and numpy reductions / BLAS kernels can round differently on different layouts (found by the
        # evaluator's kill-and-restart check on E-B3, k = 2: digests equal, outputs not bitwise)
        return np.ascontiguousarray(self._tri(L.T, self._tri(L, B, True), False)), L

    def _choose_lam(self) -> float:
        best, bl, bL = -np.inf, self.lam, None
        D = len(self.A)
        for lam in LAM_GRID:
            try:
                W, L = self._solve(self.A, self.B, lam)
            except np.linalg.LinAlgError:
                continue
            logdet = 2 * np.log(np.diag(L)).sum()
            s2 = np.maximum(self.yy - np.einsum("dk,dk->k", self.B, W), 1e-12 * np.maximum(self.yy, 1e-300)) / self.n
            lml = float(np.sum(-0.5 * self.n * np.log(2 * np.pi * s2) - 0.5 * self.n + 0.5 * D * np.log(lam)
                               - 0.5 * logdet))
            if lml > best:
                best, bl, bL = lml, lam, L
        self.lam = bl
        if bL is not None:
            Li = self._tri(bL, np.eye(D), True)
            self.deff = float(D - bl * (Li * Li).sum())
        return best

    def _lml(self, A: Array, B: Array, lam: float) -> float:
        """exact log marginal likelihood from sufficient statistics (ADV-EMP poolrule `lml`, same formula)."""
        D = len(A)
        L = np.linalg.cholesky(A + lam * np.eye(D))
        W = np.linalg.solve(L.T, np.linalg.solve(L, B))
        s2 = np.maximum(self.yy - np.einsum("dk,dk->k", B, W), 1e-12 * np.maximum(self.yy, 1e-300)) / self.n
        logdet = 2 * np.log(np.diag(L)).sum()
        return float(np.sum(-0.5 * self.n * np.log(2 * np.pi * s2) - 0.5 * self.n + 0.5 * D * np.log(lam)
                            - 0.5 * logdet))

    def sigma2(self, W: Array) -> float:
        rss = self.yy - 2 * np.einsum("dk,dk->k", self.B, W) + np.einsum("dk,dk->k", W, self.A @ W)
        s0 = self.yy.sum() / (self.n * self.k)
        nu0 = 2.0
        return float((max(rss.sum(), 0.0) / self.k + nu0 * s0) / (max(self.n - self.deff, 0.0) + nu0))

    def _sd_local(self, Phi: Array, L: Array, sig2: float) -> Array:
        V = self._tri(L, Phi.T, True)
        return np.sqrt(sig2 * (V * V).sum(0))

    def _solve_pinned(self, A: Array, B: Array, pin: set, Wcur: Array) -> Array:
        sl = self.slices()
        free = [i for i in range(len(self.blocks)) if i not in pin]
        if not pin:
            return self._solve(A, B, self.lam)[0]
        if not free:
            return Wcur.copy()
        fi = np.concatenate([np.arange(sl[i].start, sl[i].stop) for i in free])
        pi = np.setdiff1d(np.arange(len(A)), fi)
        W = Wcur.copy()
        W[fi], _ = self._solve(A[np.ix_(fi, fi)], B[fi] - A[np.ix_(fi, pi)] @ Wcur[pi], self.lam)
        return W

    # ================================================================================================ regions
    def _scores(self, X: Array):
        if not self.regions:
            return np.zeros((len(X), 0)), np.zeros(0)
        C = np.array([r.c for r in self.regions])
        H = np.array([r.h for r in self.regions])
        T = np.array([r.tau for r in self.regions])
        S = np.max(np.abs(X[:, None, :] - C[None]) / H[None], axis=2)
        return S, T

    def _audit_points(self, lo: Array, hi: Array, rid: int, version: int) -> Array:
        g = rng_of("audit", self.seed, rid, version)
        return lo + (hi - lo) * g.uniform(0, 1, (AUDIT, len(lo)))

    def _audit(self, r: Region) -> Array:
        return self._audit_points(r.cert["lo"], r.cert["hi"], r.rid, r.cert["version"])

    def _noise_ref(self):
        v = [r.sig2 for r in self.regions if r.sig2 is not None and r.cert is not None]
        return float(np.median(v)) if v else None

    def _certify(self, r: Region, L, s2: float) -> None:
        c = self.cfg
        lo, hi = r.box()
        ver = 0 if r.cert is None else r.cert["version"] + 1
        r.cert = {"lo": lo.copy(), "hi": hi.copy(), "version": ver}
        Xa = self._audit(r)
        Pa = self.phi(Xa)
        active = [i for i, b in enumerate(self.blocks) if b.active_on_box(lo, hi)]
        sig2 = r.sig2 if r.sig2 is not None else s2
        sd = self._sd_local(Pa, L, sig2) if L is not None else np.full(len(Xa), np.inf)
        ystd = math.sqrt(max(r.syy / r.ny - (r.sy / r.ny) ** 2, 0.0)) if r.ny > 1 else math.inf
        band = max(c["eps_min_rel"] * math.sqrt(self.yy.sum() / (self.n * self.k)),
                   c["kappa"] * float(np.sqrt(np.mean(sd ** 2))), c["rho"] * ystd if math.isfinite(ystd) else 0.0)
        band = max(band, c["eps_abs"])                                            # R4 (ADV-CAM O1) absolute floor
        sl = self.slices()
        f_ref = Pa @ self.W
        r.cert.update({"f_ref": f_ref, "eps": band, "active": active,
                       "exact_ok": all(self.blocks[i].kind == "affine" for i in active),
                       "W_ref": {i: self.W[sl[i]].copy() for i in active if self.blocks[i].kind == "affine"}})
        # R4 (ADV-CAM O4) lineage monitor: drift against the region's FIRST reference (never re-written)
        if r.lin is None:
            r.lin = {"lo": lo.copy(), "hi": hi.copy(), "f": f_ref.copy(), "eps": float(band), "drift_max": 0.0}
        else:
            self.log["recertifications"] += 1
            d = self._lineage_drift(r) / max(r.lin["eps"], 1e-300)
            r.lin["drift_max"] = max(r.lin["drift_max"], d)
            if d > c["lineage_tol"]:
                self.log["lineage_alarms"] += 1

    def _lineage_drift(self, r: Region, W: Optional[Array] = None) -> float:
        X0 = self._audit_points(r.lin["lo"], r.lin["hi"], r.rid, 0)
        return float(np.max(np.abs(self.phi(X0) @ (self.W if W is None else W) - r.lin["f"])))

    def _violation(self, r: Region, Wc: Array) -> float:
        cert = r.cert
        sl = self.slices()
        if cert["exact_ok"] and all(self.blocks[i].active_on_box(cert["lo"], cert["hi"]) == (i in cert["active"])
                                    for i in range(len(self.blocks))):
            sup = 0.0
            for i in cert["active"]:
                sup = sup + self.blocks[i].sup_abs(cert["lo"], cert["hi"], Wc[sl[i]] - cert["W_ref"][i])
            return float(np.max(sup))
        Xa = self._audit(r)
        return float(np.max(np.abs(self.phi(Xa) @ Wc - cert["f_ref"])))

    def _new_region(self, Xo: Array, Yo: Array) -> Region:
        c = self.cfg
        if c["split_calibration"] and len(Xo) >= 4:
            fit = Xo[: (len(Xo) + 1) // 2]                     # arrival order: first half fits centre and scale
        else:
            fit = Xo
        cen = fit.mean(0)
        h = np.maximum(fit.std(0), c["h_min"])
        smax = float(np.max(np.abs(Xo - cen) / h))           # every creating point (incl. the held-out half)
        if c["tau_rule"] == "cap":
            tau = min(c["tau_max"], max(1.0, smax))           # prototype (CRISP-0b F1): may leave points outside
        else:
            tau = max(1.0, smax)                              # R4: every creating point inside its own box (G2)
        reg = Region(len(self.regions), cen, h, tau)
        reg.n = int(len(Xo))
        reg.ny, reg.sy, reg.syy = len(Yo), float(Yo.sum()), float((Yo ** 2).sum())
        reg.sr2, reg.nr, reg.sig2 = 0.0, 0, None
        return reg

    def _excluded(self, boxes: list):
        """historical region boxes inflated by (1 + excl_margin) in half-width (R4, ADV-EMP O2 change 1)."""
        m = self.cfg["excl_margin"]
        if not boxes:
            return (np.zeros((0, self.in_dim)), np.zeros((0, self.in_dim)))
        lo = np.array([b[0] for b in boxes])
        hi = np.array([b[1] for b in boxes])
        if m == 0.0:
            return (lo, hi)
        mid, hw = (lo + hi) / 2, (hi - lo) / 2
        return (mid - (1.0 + m) * hw, mid + (1.0 + m) * hw)

    def _candidate_block(self, Xo: Array, excluded) -> Local:
        c = self.cfg
        lo, hi = Xo.min(0), Xo.max(0)
        hw = np.maximum((hi - lo) / 2, 3 * c["h_min"])
        lo, hi = (lo + hi) / 2 - c["gate_dilation"] * hw, (lo + hi) / 2 + c["gate_dilation"] * hw
        return Local(np.arange(self.in_dim), c["D_local"], f"local{self.seed}-{len(self.blocks)}", lo, hi, excluded)

    # ================================================================================================ operator
    def _update_weights(self, recipients: set) -> None:
        if self.cfg["rule"] == "posthoc100" and not self.sealed:    # EV-pool (i): pure pooling before the seal
            self.W = self._solve(self.A, self.B, self.lam)[0]
            return
        base_pin = {i for i, b in enumerate(self.blocks) if b.is_global} if self.sealed else set()
        Wp = self._solve_pinned(self.A, self.B, base_pin, self.W)
        checked = [r for r in self.regions if r.cert is not None and r.rid not in recipients]
        viol = {r.rid for r in checked if self._violation(r, Wp) > r.cert["eps"]}
        if not viol:
            self.W = Wp
            return
        self.log["violation_batches"] += 1
        mu0 = self.n / (AUDIT * max(1, len(viol)))
        for t in range(13):
            Aa, Ba = self.A.copy(), self.B.copy()
            for rid in viol:
                r = self.regions[rid]
                Pa = self.phi(self._audit(r))
                Aa += mu0 * (2 ** t) * Pa.T @ Pa
                Ba += mu0 * (2 ** t) * Pa.T @ r.cert["f_ref"]
            Wc = self._solve_pinned(Aa, Ba, base_pin, self.W)
            self.log["anchor_solves"] += 1
            nv = {r.rid for r in checked if self._violation(r, Wc) > r.cert["eps"]}
            if not nv:
                self.W = Wc
                return
            viol |= nv
        pin = set(base_pin)
        for rid in viol:
            pin |= set(self.regions[rid].cert["active"])
        self.log["pinned_batches"] += 1
        self.W = self._solve_pinned(self.A, self.B, pin, self.W)

    def _seal(self, W_batch_start: Array) -> None:
        self.sealed = True
        self.log["seal_batch"] = self.n_batches
        D0 = len(W_batch_start)                                 # seal_revert (CRISP-0c)
        for b_, sl_ in zip(self.blocks, self.slices()):
            if b_.is_global and sl_.stop <= D0:
                self.W[sl_] = W_batch_start[sl_]

    def _expand(self, blk: Local, Phi: Array, X: Array, Y: Array):
        Fn = blk.feats(X)                       # past data: exactly 0 (the gate excludes every historical box)
        D0 = len(self.A)
        A = np.zeros((D0 + blk.dim, D0 + blk.dim))
        A[:D0, :D0] = self.A
        A[:D0, D0:] = Phi.T @ Fn
        A[D0:, :D0] = A[:D0, D0:].T
        A[D0:, D0:] = Fn.T @ Fn
        return A, np.concatenate([self.B, Fn.T @ Y], 0)

    def observe(self, x, y, task_id=None) -> None:
        """One public event. ``task_id`` is ignored (never used; PROTOCOL §1)."""
        c = self.cfg
        X = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        Y = np.asarray(y, np.float64).reshape(len(X), self.k)
        self._grade_cache = None
        self.n_batches += 1
        Phi = self.phi(X)
        W_batch_start = self.W.copy()
        f_old = Phi @ self.W
        r2_pre = np.mean((Y - f_old) ** 2, axis=1)
        joined, conflict = {}, 0
        outside = np.zeros(len(X), bool)
        if self.regions and self.n > 0:
            try:
                _, Lc = self._solve(self.A, self.B, self.lam)
            except np.linalg.LinAlgError:
                Lc = None
            S, T = self._scores(X)
            V = self._tri(Lc, Phi.T, True) if Lc is not None else None
            q = (V * V).sum(0) if V is not None else np.full(len(X), np.inf)
            resid = np.max(np.abs(Y - f_old), axis=1)
            nref = self._noise_ref() or self.sigma2(self.W)
            for i in range(len(X)):
                inside = np.flatnonzero(S[i] <= T)
                cand = inside if len(inside) else np.flatnonzero((S[i] <= c["slack"] * T) & (S[i] <= c["tau_max"]))
                if not len(cand):
                    outside[i] = True
                    continue
                j = cand[np.argmin(S[i, cand] / T[cand])]
                r = self.regions[j]
                s2j = r.sig2 if r.sig2 is not None else nref
                ok = resid[i] <= c["kappa"] * math.sqrt(s2j * (1.0 + q[i]))
                if ok:
                    joined.setdefault(j, []).append(i)
                    if not len(inside):
                        if c["tau_rule"] == "cap":
                            r.tau = min(c["tau_max"], max(r.tau, float(S[i, j])))
                        else:                                   # R4: a slack join never shrinks a box
                            r.tau = max(r.tau, min(c["tau_max"], float(S[i, j])))
                elif len(inside):
                    conflict += 1
                    r.n_conflict += 1
                else:
                    outside[i] = True
        else:
            outside[:] = True
        self.log["conflict_points"] += conflict
        self.log["joins"] += sum(len(v) for v in joined.values())
        hist_boxes = [r.box() for r in self.regions]
        n_hist = len(self.regions)
        self.A += Phi.T @ Phi
        self.B += Phi.T @ Y
        self.yy += (Y * Y).sum(0)
        self.n += len(X)
        for j, idx in joined.items():
            r = self.regions[j]
            r.n += len(idx)
            r.ny += len(idx)
            r.sy += float(Y[idx].sum())
            r.syy += float((Y[idx] ** 2).sum())
            r.sr2 += float(r2_pre[idx].sum())
            r.nr += len(idx)
            r.sig2 = max(r.sr2 / r.nr, max(c["sig2_abs"], 1e-12))
        new_region = None
        if outside.any():
            new_region = self._new_region(X[outside], Y[outside])
            self.regions.append(new_region)
            self.log["new_regions"] += 1
        if self.n_batches == 1 or (self.n_batches % c["lam_every"] == 0):
            self._choose_lam()
        recipients = set(joined) | ({new_region.rid} if new_region is not None else set())
        self._update_weights(recipients)
        # ---- growth (Case 1: the candidate gate excludes every historical region box, inflated by the R4 margin)
        n_local = sum(not b.is_global for b in self.blocks)
        if outside.sum() >= c["grow_min_points"]:
            Xo, Yo = X[outside], Y[outside]
            excluded = self._excluded(hist_boxes)
            grow, info = False, {}
            if c["rule"] == "design":
                nref = self._noise_ref() or self.sigma2(self._solve(self.A, self.B, self.lam)[0])
                mse_pre = float(np.mean(r2_pre[outside]))
                mse_post = float(np.mean((Yo - self.phi(Xo) @ self.W) ** 2))
                grow = mse_pre > c["misfit_factor"] * nref and mse_post > c["misfit_factor"] * nref
                info = {"mse_pre": mse_pre, "mse_post": mse_post, "noise_ref": nref}
                if grow:
                    blk = self._candidate_block(Xo, excluded)
                    A, Bx = self._expand(blk, Phi, X, Y)
            else:
                blk = self._candidate_block(Xo, excluded)
                A, Bx = self._expand(blk, Phi, X, Y)
                try:
                    gain = self._lml(A, Bx, self.lam) - self._lml(self.A, self.B, self.lam)
                except np.linalg.LinAlgError:
                    gain = -np.inf
                self.log["ev_growth_tests"] += 1
                grow = gain > c["bf_threshold"]
                self.log["ev_growth_positive"] += int(gain > 0)
                info = {"log_bf": float(gain)}
            if grow and c["max_local"] is not None and n_local >= c["max_local"]:
                self.log["would_grow_capped"] += 1
                grow = False
            if grow:
                self.A, self.B = A, Bx
                self.W = np.concatenate([self.W, np.zeros((blk.dim, self.k))], 0)
                self.blocks.append(blk)
                self._choose_lam()
                self.log["growth_events"].append({"batch": self.n_batches, "n_points": int(len(Xo)),
                                                  "n_excluded": n_hist, **info})
                if not self.sealed:
                    self._seal(W_batch_start)
                self._update_weights(recipients)
        # ---- re-certify recipients; the new region's local noise starts from its in-sample residual
        try:
            Wp, L = self._solve(self.A, self.B, self.lam)
        except np.linalg.LinAlgError:
            Wp, L = self.W, None
        s2 = self.sigma2(Wp)
        if new_region is not None:
            Xo, Yo = X[outside], Y[outside]
            nref = self._noise_ref()
            ins = float(np.mean((Yo - self.phi(Xo) @ self.W) ** 2))
            new_region.sig2 = max(ins, nref if nref is not None else s2, max(c["sig2_abs"], 1e-12))
        for rid in recipients:
            self._certify(self.regions[rid], L, s2)

    def end_task(self, task_id=None) -> None:
        """Never used (task-free); the evaluator calls it only when the Setting declares boundaries."""
        return None

    # ================================================================================================ inference
    def predict(self, x, task_id=None) -> Array:
        """Block-wise in a fixed order; a local block contributes only on rows where its gate is 1 (rows outside every
        gate get exactly the global sum). predict_mode="rowwise": batch-invariant kernels. ``task_id`` ignored."""
        X = np.asarray(x, np.float64).reshape(-1, self.in_dim)
        rowwise = self.cfg["predict_mode"] == "rowwise"
        out = np.zeros((len(X), self.k))
        in_gate = np.zeros(len(X), bool)
        for b, sl in zip(self.blocks, self.slices()):
            if b.is_global:
                F = b.feats_rowwise(X) if rowwise else b.feats(X)
                out = out + (rowdot(F, self.W[sl]) if rowwise else F @ self.W[sl])
            else:
                g = b.gate(X)
                if g.any():
                    in_gate |= g
                    P = b.rf.raw_rowwise(X[g]) if rowwise else b.rf.raw(X[g])
                    out[g] = out[g] + (rowdot(P, self.W[sl]) if rowwise else P @ self.W[sl])
        self._monitor_queries(X, in_gate)
        return out

    # ================================================================================================ certificates / monitor
    def region_grades(self) -> Array:
        """Grade of every region's current box certificate: sealed-bitwise box (sealed and no local block active on the
        box: the deployed function on the whole box equals the pinned global blocks' — DESIGN G1), closed-form box
        (every active block affine: exact sup bound vs eps), sampled monitor (otherwise), none (uncertified)."""
        key = (self.n_batches, len(self.blocks), len(self.regions))
        if self._grade_cache is not None and self._grade_cache[0] == key:
            return self._grade_cache[1]
        g = np.zeros(len(self.regions), np.int64)
        for j, r in enumerate(self.regions):
            if r.cert is None:
                continue
            lo, hi = r.box()
            act = [i for i, b in enumerate(self.blocks) if b.active_on_box(lo, hi)]
            if self.sealed and all(self.blocks[i].is_global for i in act):
                g[j] = GRADE_SEALED
            elif all(self.blocks[i].kind == "affine" for i in act):
                g[j] = GRADE_CLOSED
            else:
                g[j] = GRADE_SAMPLED
        self._grade_cache = (key, g)
        return g

    def classify_inputs(self, X: Array, in_gate: Optional[Array] = None) -> dict:
        """Per input: best grade of a certified box containing it, whether any local gate is active on it, and
        ``unchanged_since_seal`` (sealed and no local gate at x: f(x) is the pinned global blocks' output, bitwise
        identical since the start of the seal batch — an input-level statement that holds whatever the boxes are)."""
        X = np.asarray(X, np.float64).reshape(-1, self.in_dim)
        grade = np.zeros(len(X), np.int64)
        if self.regions:
            S, T = self._scores(X)
            inside = S <= T[None]
            gr = self.region_grades()
            cert = np.array([r.cert is not None for r in self.regions])
            gm = np.where(inside & cert[None], gr[None], 0)
            grade = gm.max(axis=1) if gm.size else grade
        if in_gate is None:
            in_gate = np.zeros(len(X), bool)
            for b in self.blocks:
                if not b.is_global:
                    in_gate |= b.gate(X)
        return {"grade": grade, "in_box": grade > 0, "in_gate": in_gate,
                "unchanged_since_seal": (~in_gate) if self.sealed else np.zeros(len(X), bool)}

    @staticmethod
    def _mon_zero() -> dict:
        return {"n": 0, "in_box": 0, "sealed_box": 0, "closed_box": 0, "sampled_box": 0, "in_gate": 0,
                "in_box_and_gate": 0, "unchanged_since_seal": 0}

    def _monitor_queries(self, X: Array, in_gate: Array) -> None:
        """Coverage monitor of the inputs the evaluator queried since the previous row (NOT persistent state: it
        never influences a prediction or an update, is not in state_dict, resets at every resources() call)."""
        if not len(X):
            return
        cl = self.classify_inputs(X, in_gate)
        m, gd = self._mon, cl["grade"]
        m["n"] += len(X)
        m["in_box"] += int(cl["in_box"].sum())
        m["sealed_box"] += int((gd == GRADE_SEALED).sum())
        m["closed_box"] += int((gd == GRADE_CLOSED).sum())
        m["sampled_box"] += int((gd == GRADE_SAMPLED).sum())
        m["in_gate"] += int(in_gate.sum())
        m["in_box_and_gate"] += int((cl["in_box"] & in_gate).sum())
        m["unchanged_since_seal"] += int(cl["unchanged_since_seal"].sum())

    def _audit_monitor(self) -> dict:
        """Sampled audit on the stored audit points (a MONITOR, DESIGN G3: it is also where anchoring acts) and the
        lineage drift against each region's version-0 reference on its version-0 audit points."""
        ratios, lin = [], []
        for r in self.regions:
            if r.cert is None:
                continue
            Xa = self._audit(r)
            ratios.append(float(np.max(np.abs(self.phi(Xa) @ self.W - r.cert["f_ref"]))) / max(r.cert["eps"], 1e-300))
            lin.append(self._lineage_drift(r) / max(r.lin["eps"], 1e-300))
        return {"audit_band_ratio_max": max(ratios) if ratios else None,
                "lineage_drift_ratio_max": max(lin) if lin else None,
                "lineage_drift_ratio_p95": float(np.percentile(lin, 95)) if lin else None,
                "n_regions_lineage_over_tol": int(sum(v > self.cfg["lineage_tol"] for v in lin))}

    # ================================================================================================ evalx extensions
    def diagnostics(self, x: Optional[Array] = None) -> dict:
        gr = self.region_grades()
        d = {"rule": self.cfg["rule"], "posthoc": self.cfg["rule"] == "posthoc100", "family": self.cfg["family"],
             "sealed": self.sealed, "seal_batch": self.log["seal_batch"], "n_regions": len(self.regions),
             "n_local_blocks": sum(not b.is_global for b in self.blocks), "lam": self.lam,
             "box_certificates": {GRADE_NAMES[v]: int((gr == v).sum()) for v in GRADE_NAMES},
             "certificate_scope": "BOX certificates (what holds on boxes of input space), not capability certificates",
             "log": json.loads(json.dumps(self.log)), **self._audit_monitor()}
        if x is not None:
            cl = self.classify_inputs(np.asarray(x, np.float64).reshape(-1, self.in_dim))
            d.update({"grade": cl["grade"], "in_box": cl["in_box"], "in_gate": cl["in_gate"],
                      "unchanged_since_seal": cl["unchanged_since_seal"],
                      "grade_codes": {str(k): v for k, v in GRADE_NAMES.items()}})
        return d

    def integrity_manifest(self) -> dict:
        """After the seal the global blocks (spec + weights) are a protected unit (DESIGN G1 premise (i)); before it
        nothing is pinned. The digest is computed exactly as the evaluator recomputes it from the saved state."""
        if not self.sealed:
            return {"protected": [], "deterministic": True}
        from ...verify import _digest_lines, _leaf_digest, flatten_tree
        keys = []
        for i, b in enumerate(self.blocks):
            if b.is_global:
                keys += [f"W_blocks[{i}]", f"blocks[{i}]"]
        sd = self.state_dict()
        flat = flatten_tree({"W_blocks": sd["W_blocks"], "blocks": sd["blocks"]})
        sel = {k: v for k, v in flat.items() if any(k == p or k.startswith(p + ".") or k.startswith(p + "[")
                                                       for p in keys)}
        return {"protected": [{"name": "sealed_global_blocks", "keys": keys,
                               "digest": _digest_lines({k: _leaf_digest(v) for k, v in sel.items()}),
                               "note": f"pinned since the seal (batch {self.log['seal_batch']}, weights reverted to "
                                       "its batch start)"}],
                "deterministic": True}

    def resources(self) -> dict:
        mon, self._mon = self._mon, self._mon_zero()
        n = max(mon["n"], 1)
        gr = self.region_grades()
        D = len(self.A)
        sd = self.state_dict()
        return {"n_params_total": int(D * self.k), "n_params_active": int(D * self.k),
                "persistent_bytes": int(state_nbytes(sd)), "regenerable_bytes": 0, "stored_samples": 0,
                "raw_rows_stored": 0, "feature_dim": int(D), "n_blocks": len(self.blocks),
                "n_local_blocks": sum(not b.is_global for b in self.blocks), "n_regions": len(self.regions),
                "sealed": self.sealed, "seal_batch": self.log["seal_batch"], "lam": self.lam,
                "rule": self.cfg["rule"] + (" (POST-HOC threshold)" if self.cfg["rule"] == "posthoc100" else ""),
                "box_certificates": {GRADE_NAMES[v]: int((gr == v).sum()) for v in GRADE_NAMES},
                "monitor": {"scope": "evaluation queries received since the previous row, all splits pooled (the "
                                     "learner cannot tell fresh trained-capability inputs from others); a monitor, "
                                     "not a certificate",
                            "n_queries": mon["n"], "frac_in_certified_box": mon["in_box"] / n,
                            "frac_in_sealed_bitwise_box": mon["sealed_box"] / n,
                            "frac_in_closed_form_box": mon["closed_box"] / n,
                            "frac_in_sampled_monitor_box": mon["sampled_box"] / n,
                            "frac_in_local_gate": mon["in_gate"] / n,
                            "frac_in_box_and_local_gate": mon["in_box_and_gate"] / n,
                            "frac_unchanged_since_seal": mon["unchanged_since_seal"] / n,
                            **self._audit_monitor()},
                "log": {k: v for k, v in self.log.items() if k != "growth_events"},
                "growth_batches": [g["batch"] for g in self.log["growth_events"]],
                "notes": "CRISP-lite (IMPL-B): CRISP-0c sealed operator + Round-4 changes; box certificates"}

    # ================================================================================================ persistence
    def state_dict(self) -> dict:
        D = len(self.A)
        sym = bool(np.array_equal(self.A, self.A.T))
        iu = np.triu_indices(D)
        R = len(self.regions)
        d, k = self.in_dim, self.k

        def stack(f, shape, dtype=np.float64, fill=np.nan):
            a = np.full((R,) + shape, fill, dtype)
            for j, r in enumerate(self.regions):
                v = f(r)
                if v is not None:
                    a[j] = v
            return a

        regions = {
            "c": stack(lambda r: r.c, (d,)), "h": stack(lambda r: r.h, (d,)),
            "tau": stack(lambda r: r.tau, ()), "n": stack(lambda r: r.n, (), np.int64, 0),
            "ny": stack(lambda r: r.ny, (), np.int64, 0), "sy": stack(lambda r: r.sy, ()),
            "syy": stack(lambda r: r.syy, ()), "sr2": stack(lambda r: r.sr2, ()),
            "nr": stack(lambda r: r.nr, (), np.int64, 0),
            "has_sig2": stack(lambda r: r.sig2 is not None, (), bool, False),
            "sig2": stack(lambda r: 0.0 if r.sig2 is None else r.sig2, ()),
            "n_conflict": stack(lambda r: r.n_conflict, (), np.int64, 0),
            "has_cert": stack(lambda r: r.cert is not None, (), bool, False),
            "cert_lo": stack(lambda r: None if r.cert is None else r.cert["lo"], (d,)),
            "cert_hi": stack(lambda r: None if r.cert is None else r.cert["hi"], (d,)),
            "cert_version": stack(lambda r: -1 if r.cert is None else r.cert["version"], (), np.int64, -1),
            "cert_f_ref": stack(lambda r: None if r.cert is None else r.cert["f_ref"], (AUDIT, k)),
            "cert_eps": stack(lambda r: None if r.cert is None else r.cert["eps"], ()),
            "cert_exact_ok": stack(lambda r: False if r.cert is None else r.cert["exact_ok"], (), bool, False),
            "cert_active": json.dumps([None if r.cert is None else [int(i) for i in r.cert["active"]]
                                       for r in self.regions]),
            "cert_W_ref": [[] if r.cert is None else [[int(i), w] for i, w in sorted(r.cert["W_ref"].items())]
                           for r in self.regions],
            "lin_lo": stack(lambda r: None if r.lin is None else r.lin["lo"], (d,)),
            "lin_hi": stack(lambda r: None if r.lin is None else r.lin["hi"], (d,)),
            "lin_f": stack(lambda r: None if r.lin is None else r.lin["f"], (AUDIT, k)),
            "lin_eps": stack(lambda r: None if r.lin is None else r.lin["eps"], ()),
            "lin_drift_max": stack(lambda r: None if r.lin is None else r.lin["drift_max"], ()),
            "has_lin": stack(lambda r: r.lin is not None, (), bool, False)}
        sl = self.slices()
        return {"format": "crisp-lite-v1", "in_dim": d, "out_dim": k, "seed": self.seed,
                "cfg": json.dumps(self.cfg, sort_keys=True),
                "blocks": [b.state() for b in self.blocks],
                "A_sym": sym, "A": self.A[iu] if sym else self.A.copy(), "B": self.B.copy(), "yy": self.yy.copy(),
                "n": int(self.n), "W_blocks": [self.W[s].copy() for s in sl], "lam": float(self.lam),
                "deff": float(self.deff), "sealed": bool(self.sealed), "n_batches": int(self.n_batches),
                "log": json.dumps(self.log, sort_keys=True), "regions": regions}

    def load_state_dict(self, sd: dict) -> None:
        if sd.get("format") != "crisp-lite-v1":
            raise ValueError("not a CRISP-lite state")
        self.in_dim, self.k, self.seed = int(sd["in_dim"]), int(sd["out_dim"]), int(sd["seed"])
        self.cfg = json.loads(sd["cfg"])
        self.blocks = [block_from_state(s) for s in sd["blocks"]]
        D = sum(b.dim for b in self.blocks)
        if sd["A_sym"]:
            A = np.zeros((D, D))
            iu = np.triu_indices(D)
            A[iu] = sd["A"]
            A.T[iu] = sd["A"]
            self.A = A
        else:
            self.A = np.array(sd["A"])
        self.B, self.yy, self.n = np.array(sd["B"], order="C"), np.array(sd["yy"]), int(sd["n"])
        self.W = (np.ascontiguousarray(np.concatenate([np.asarray(w) for w in sd["W_blocks"]], 0)) if sd["W_blocks"]
                  else np.zeros((0, self.k)))
        self.lam, self.deff = float(sd["lam"]), float(sd["deff"])
        self.sealed, self.n_batches = bool(sd["sealed"]), int(sd["n_batches"])
        self.log = json.loads(sd["log"])
        g = sd["regions"]
        active = json.loads(g["cert_active"])
        self.regions = []
        for j in range(len(g["tau"])):
            r = Region(j, np.array(g["c"][j]), np.array(g["h"][j]), float(g["tau"][j]))
            r.n, r.ny, r.nr = int(g["n"][j]), int(g["ny"][j]), int(g["nr"][j])
            r.sy, r.syy, r.sr2 = float(g["sy"][j]), float(g["syy"][j]), float(g["sr2"][j])
            r.sig2 = float(g["sig2"][j]) if bool(g["has_sig2"][j]) else None
            r.n_conflict = int(g["n_conflict"][j])
            if bool(g["has_cert"][j]):
                r.cert = {"lo": np.array(g["cert_lo"][j]), "hi": np.array(g["cert_hi"][j]),
                          "version": int(g["cert_version"][j]), "f_ref": np.array(g["cert_f_ref"][j]),
                          "eps": float(g["cert_eps"][j]), "active": list(active[j]),
                          "exact_ok": bool(g["cert_exact_ok"][j]),
                          "W_ref": {int(i): np.array(w) for i, w in g["cert_W_ref"][j]}}
            if bool(g["has_lin"][j]):
                r.lin = {"lo": np.array(g["lin_lo"][j]), "hi": np.array(g["lin_hi"][j]),
                         "f": np.array(g["lin_f"][j]), "eps": float(g["lin_eps"][j]),
                         "drift_max": float(g["lin_drift_max"][j])}
            self.regions.append(r)
        self.name = f"crisp-{self.cfg['rule']}[{self.cfg['family']}]"
        self._mon = self._mon_zero()
        self._grade_cache = None


ARMS = {"crisp-design": {"rule": "design"}, "crisp-posthoc100": {"rule": "posthoc100"}}


def build(public_spec: dict, seed: int = 0, arm: Optional[str] = None, **kw) -> CrispLearner:
    """evalx learner factory ``clr.candidates.crisp:build`` (public_spec = {in_dim, out_dim, kind}). ``arm`` =
    "crisp-design" | "crisp-posthoc100" (POST HOC) sets the pool-vs-isolate rule; other kwargs are hyper-parameters."""
    if arm is not None:
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {sorted(ARMS)}")
        if "rule" in kw and kw["rule"] != ARMS[arm]["rule"]:
            raise ValueError("arm and rule disagree")
        kw = {**kw, **ARMS[arm]}
    return CrispLearner(int(public_spec["in_dim"]), int(public_spec["out_dim"]), public_spec["kind"], seed=seed, **kw)


def build_design(public_spec: dict, seed: int = 0, **kw) -> CrispLearner:
    """``clr.candidates.crisp:build_design`` — arm crisp-design (the design's pool-vs-isolate rule, CRISP-0c)."""
    return build(public_spec, seed=seed, arm="crisp-design", **kw)


def build_posthoc100(public_spec: dict, seed: int = 0, **kw) -> CrispLearner:
    """``clr.candidates.crisp:build_posthoc100`` — arm crisp-posthoc100: the 100-nat Bayes-factor growth threshold
    ADV-EMP found closest, chosen POST HOC on dev seed 6. Labelled post-hoc everywhere."""
    return build(public_spec, seed=seed, arm="crisp-posthoc100", **kw)
