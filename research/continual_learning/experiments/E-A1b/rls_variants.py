"""E-A1b: inverse-form RLS variants, positive controls and float64 references (see MANIFEST.md).

Every arm keeps its state in the working dtype and exposes `advance(Z, Y)` for a contiguous segment of the stream
(already cast to the working dtype) and `diagnostics(...)` evaluated in float64 from the stored state. Numerical
failures never raise: the arm records the failure and freezes ("dead").
"""
from __future__ import annotations

import numpy as np
from scipy import linalg as sla


def _finite(x) -> bool:
    return bool(np.all(np.isfinite(x)))


class _Arm:
    kind = "?"

    def __init__(self, d: int, k: int, lam: float, dtype):
        self.d, self.k, self.lam, self.dt = d, k, float(lam), dtype
        self.n = 0
        self.dead_at = None          # sample index at which the arm became non-finite / failed
        self.dead_reason = None
        self.cnt = {"neg_quadform": 0, "den_le0": 0, "solve_fail": 0, "updates": 0}

    def _die(self, reason: str, at: int) -> None:
        if self.dead_at is None:
            self.dead_at, self.dead_reason = int(at), reason

    # implied inverse (float64) ----------------------------------------------------------------------------------
    def P64(self):
        return None

    def W64(self):
        return np.asarray(self.W, np.float64)


class PForm(_Arm):
    """P = A^{-1} recursion.

    block == 1: per-sample Sherman-Morrison, operation sequence of theory/checks/c08 `m_rls` (+ optional sym).
    block  > 1: block Woodbury, operation sequence of clr.analytic.RLSInverse.update (+ optional sym, which E-A1 always
                applies). Chunks restart at every segment boundary (= checkpoint), as in E-A1.
    """

    def __init__(self, d, k, lam, dtype, block: int, sym: bool):
        super().__init__(d, k, lam, dtype)
        self.block, self.sym = int(block), bool(sym)
        self.kind = ("SM" if self.block == 1 else f"W{self.block}") + ("+sym" if sym else "-sym")
        self.P = (np.eye(d) / lam).astype(dtype)          # == np.eye(d, dtype=dtype) / lam for all lam used (checked)
        self.W = np.zeros((d, k), dtype)

    def P64(self):
        return np.asarray(self.P, np.float64)

    def advance(self, Z, Y) -> None:
        if self.dead_at is not None:
            self.n += len(Z)
            return
        dt = self.dt
        with np.errstate(all="ignore"):
            if self.block == 1:
                P, W = self.P, self.W
                one = dt(1)
                i = self.n
                for z, y in zip(Z, Y):
                    Pz = P @ z
                    q = z @ Pz
                    den = one + q
                    if q < 0:
                        self.cnt["neg_quadform"] += 1
                    if not (den > 0):
                        if not np.isfinite(den):
                            self._die("nonfinite_den", i)
                            break
                        self.cnt["den_le0"] += 1
                    g = Pz / den
                    W += np.outer(g, y - z @ W)
                    P -= np.outer(g, Pz)
                    if self.sym:
                        P = 0.5 * (P + P.T)
                    i += 1
                self.P, self.W = P, W
                self.cnt["updates"] += i - self.n
            else:
                for a in range(0, len(Z), self.block):
                    Zb, Yb = Z[a:a + self.block], Y[a:a + self.block]
                    PZ = self.P @ Zb.T
                    G = np.eye(len(Zb), dtype=dt) + Zb @ PZ
                    if not _finite(G):
                        self._die("nonfinite_G", self.n + a)
                        break
                    self.cnt["neg_quadform"] += int(np.sum(np.diagonal(G) < 1))
                    try:
                        K = np.linalg.solve(G, PZ.T).T
                    except np.linalg.LinAlgError:
                        self.cnt["solve_fail"] += 1
                        self._die("G_solve_LinAlgError", self.n + a)
                        break
                    self.W = self.W + K @ (Yb - Zb @ self.W)
                    self.P = self.P - K @ PZ.T
                    if self.sym:
                        self.P = 0.5 * (self.P + self.P.T)
                    self.cnt["updates"] += 1
        if self.dead_at is None and not (_finite(self.P) and _finite(self.W)):
            self._die("nonfinite_state", self.n + len(Z))
        self.n += len(Z)

    def probe_asym(self, Zp, Yp) -> float:
        """Asymmetry ||P'-P'^T||/||P'|| injected by ONE further un-symmetrised update of this arm's type."""
        if self.dead_at is not None:
            return float("nan")
        dt = self.dt
        with np.errstate(all="ignore"):
            P = self.P.copy()
            if self.block == 1:
                z = Zp[0]
                Pz = P @ z
                g = Pz / (dt(1) + z @ Pz)
                P -= np.outer(g, Pz)
            else:
                Zb = Zp[:self.block]
                PZ = P @ Zb.T
                G = np.eye(len(Zb), dtype=dt) + Zb @ PZ
                try:
                    K = np.linalg.solve(G, PZ.T).T
                except np.linalg.LinAlgError:
                    return float("nan")
                P = P - K @ PZ.T
            P = np.asarray(P, np.float64)
            nP = np.linalg.norm(P)
            return float(np.linalg.norm(P - P.T) / nP) if np.isfinite(nP) and nP > 0 else float("nan")


class Potter(_Arm):
    """Square-root inverse form (Potter 1963): P = S S^T, per-sample update
    f = S^T z, a = 1/(1+f^T f), g = a S f, S <- S - (a/(1+sqrt a)) (S f) f^T. PSD and symmetric by construction."""

    kind = "Potter"

    def __init__(self, d, k, lam, dtype):
        super().__init__(d, k, lam, dtype)
        self.S = (np.eye(d) / np.sqrt(lam)).astype(dtype)
        self.W = np.zeros((d, k), dtype)

    def P64(self):
        S = np.asarray(self.S, np.float64)
        return S @ S.T

    def advance(self, Z, Y) -> None:
        if self.dead_at is not None:
            self.n += len(Z)
            return
        dt = self.dt
        one = dt(1)
        S, W = self.S, self.W
        i = self.n
        with np.errstate(all="ignore"):
            for z, y in zip(Z, Y):
                f = S.T @ z
                a = one / (one + f @ f)
                if not np.isfinite(a):
                    self._die("nonfinite_alpha", i)
                    break
                Sf = S @ f
                g = a * Sf
                W += np.outer(g, y - z @ W)
                S -= np.outer((a / (one + np.sqrt(a))) * Sf, f)
                i += 1
        self.S, self.W = S, W
        self.cnt["updates"] += i - self.n
        if self.dead_at is None and not (_finite(self.S) and _finite(self.W)):
            self._die("nonfinite_state", self.n + len(Z))
        self.n += len(Z)

    def probe_asym(self, Zp, Yp) -> float:
        return 0.0


class Info(_Arm):
    """Information form = E-A1 RidgeStats: S += Z^T Z, B += Z^T Y in the working dtype (32-row chunks, restart at
    checkpoints), W = cho_solve(cho_factor(S + lam I)) in the working dtype at checkpoints."""

    kind = "Info"

    def __init__(self, d, k, lam, dtype):
        super().__init__(d, k, lam, dtype)
        self.S = np.zeros((d, d), dtype)
        self.B = np.zeros((d, k), dtype)
        self.W = None
        self.chol_failed = False

    def advance(self, Z, Y) -> None:
        for a in range(0, len(Z), 32):
            self.S += Z[a:a + 32].T @ Z[a:a + 32]
            self.B += Z[a:a + 32].T @ Y[a:a + 32]
        self.cnt["updates"] += (len(Z) + 31) // 32
        self.n += len(Z)
        self.chol_failed = False
        with np.errstate(all="ignore"):
            try:
                A = self.S + self.lam * np.eye(self.d, dtype=self.S.dtype)
                c = sla.cho_factor(A, lower=True, check_finite=False)
                self.W = sla.cho_solve(c, self.B, check_finite=False)
                if not _finite(self.W):
                    raise np.linalg.LinAlgError("nonfinite W")
            except (np.linalg.LinAlgError, ValueError):
                self.chol_failed = True
                self.cnt["solve_fail"] += 1
                self.W = None

    def W64(self):
        return None if self.W is None else np.asarray(self.W, np.float64)

    def probe_asym(self, Zp, Yp) -> float:
        return float("nan")


def make_arms(d, k, lam, dtype):
    arms = [PForm(d, k, lam, dtype, 1, False), PForm(d, k, lam, dtype, 1, True),
            PForm(d, k, lam, dtype, 32, False), PForm(d, k, lam, dtype, 32, True),
            PForm(d, k, lam, dtype, 256, False), PForm(d, k, lam, dtype, 256, True),
            Potter(d, k, lam, dtype), Info(d, k, lam, dtype)]
    return arms


# ---------------------------------------------------------------------------------------------------------------------
# float64 references
# ---------------------------------------------------------------------------------------------------------------------
class IncrementalRef:
    """Incremental TSQR of [Z Y] (float64) + Cholesky of float64 S; per-lambda references at checkpoints."""

    def __init__(self, d, k):
        self.d, self.k = d, k
        self.R = np.zeros((0, d + k))
        self.S = np.zeros((d, d))
        self.B = np.zeros((d, k))
        self.sumsq = 0.0
        self.n = 0

    def advance(self, Z, Y) -> None:
        Z = np.asarray(Z, np.float64)
        Y = np.asarray(Y, np.float64)
        self.R = np.linalg.qr(np.vstack([self.R, np.hstack([Z, Y])]), mode="r")
        for a in range(0, len(Z), 4096):
            self.S += Z[a:a + 4096].T @ Z[a:a + 4096]
            self.B += Z[a:a + 4096].T @ Y[a:a + 4096]
        self.sumsq += float(np.sum(Z * Z))
        self.n += len(Z)

    def solve(self, lam: float) -> dict:
        d, k = self.d, self.k
        aug = np.zeros((d, d + k))
        aug[:, :d] = np.sqrt(lam) * np.eye(d)
        R2 = np.linalg.qr(np.vstack([self.R, aug]), mode="r")
        R11, R12 = R2[:d, :d], R2[:d, d:]
        Wq = sla.solve_triangular(R11, R12, lower=False)
        sv = np.linalg.svd(R11, compute_uv=False)
        Rinv = sla.solve_triangular(R11, np.eye(d), lower=False)
        Pref = Rinv @ Rinv.T
        out = {"Wq": Wq, "Pref": Pref, "kappaA": float((sv[0] / sv[-1]) ** 2), "lam_min_A": float(sv[-1] ** 2),
               "lam_max_A": float(sv[0] ** 2), "rho": float(self.sumsq / max(self.n, 1) / lam)}
        try:
            c = sla.cho_factor(self.S + lam * np.eye(d), lower=True)
            out["Wc"] = sla.cho_solve(c, self.B)
            out["chol_ref_failed"] = False
        except np.linalg.LinAlgError:
            out["Wc"] = None
            out["chol_ref_failed"] = True
        return out


def rel(a, b) -> float:
    if a is None or b is None:
        return float("inf")
    with np.errstate(all="ignore"):
        nb = np.linalg.norm(b)
        v = float(np.linalg.norm(a - b) / nb)
    return v if np.isfinite(v) else float("inf")


def maxabs_rel(a, b) -> float:
    if a is None:
        return float("inf")
    with np.errstate(all="ignore"):
        v = float(np.abs(a - b).max() / np.abs(b).max())
    return v if np.isfinite(v) else float("inf")


def arm_diagnostics(arm, ref: dict, ref32: dict, Zte, Zprobe, Yprobe, lam: float) -> dict:
    """All checkpoint metrics of one arm against the float64 references (ref: data as given; ref32: data rounded to
    float32 first)."""
    out = {"n": arm.n, "dead": arm.dead_at is not None, "dead_at": arm.dead_at, "dead_reason": arm.dead_reason}
    out.update({f"cnt_{k}": v for k, v in arm.cnt.items()})
    W = arm.W64()
    if arm.dead_at is not None or W is None or not _finite(W):
        W = None
    if isinstance(arm, Info):
        out["chol_failed"] = arm.chol_failed
    Wq = ref["Wq"]
    out["relW_qr"] = rel(W, Wq)
    out["relW_chol"] = rel(W, ref["Wc"]) if ref["Wc"] is not None else float("nan")
    out["relW_qr32in"] = rel(W, ref32["Wq"])
    out["maxabs_qr"] = maxabs_rel(W, Wq)
    pref = Zte @ Wq
    if W is None:
        out["relpred_max"] = out["relpred_rms"] = float("inf")
    else:
        with np.errstate(all="ignore"):
            pw = Zte @ W
            out["relpred_max"] = float(np.abs(pw - pref).max() / np.abs(pref).max())
            out["relpred_rms"] = float(np.linalg.norm(pw - pref) / np.linalg.norm(pref))
    P = arm.P64()
    if P is not None:
        with np.errstate(all="ignore"):
            fin = _finite(P)
            out["P_finite"] = fin
            if fin:
                nP = np.linalg.norm(P)
                out["asym"] = float(np.linalg.norm(P - P.T) / nP) if nP > 0 else float("nan")
                Ps = 0.5 * (P + P.T)
                ev = np.linalg.eigvalsh(Ps)
                out["lam_min_P"], out["lam_max_P"] = float(ev[0]), float(ev[-1])
                out["n_eig_le0"] = int(np.sum(ev <= 0))
                out["n_eig_above_inv_lam"] = int(np.sum(ev > (1.0 / lam) * (1 + 1e-5)))
                out["condP"] = float(ev[-1] / ev[0]) if ev[0] > 0 else float("inf")
                with np.errstate(divide="ignore"):
                    inv = 1.0 / ev
                out["lam_min_Aimpl"] = float(np.min(inv))
                out["relP"] = rel(P, ref["Pref"])
            out["asym_probe"] = arm.probe_asym(Zprobe, Yprobe)
    return out
