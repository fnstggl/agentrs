"""VCEN versions (SYN-VCEN DESIGN §1.2 rows 'version', 'cue model', 'sealed snapshots'; §6.2 item 3).

A ``Version`` holds:
  * the exact NIG evidence of exactly the events assigned to it: RES-G ``LinearEvidence`` (evidence-id ledger,
    staged propose/commit, float64 or EXACT integer accumulation, persisted W) subclassed only to replace the scalar
    prior lam*I by the per-family diagonal Lambda0 = diag(lambda_f) (``FamilyPriorEvidence``);
  * its per-family prior, re-selected by exact type-II ML at prior epochs (substrate.select_prior);
  * a conjugate Normal-Inverse-Wishart cue model (n, sum c, sum c c^T) of its cue block;
  * sealed snapshots (W_seal + digest), taken when tr(S) has doubled since the last one AND the version passes its
    mismatch test (DESIGN §1.3 step 5). Snapshots are stored objects (family-A integrity of a stored W), never the
    served predictor in V1 (ADV-MATH O4).
It exposes the small duck-typed surface of ``clr.routing.modules.NIGModule`` that RES-F's ``Engine`` reads
(``n``, ``mean``, ``loglik``, ``frozen``, ``version``, ``parent``).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy import stats as sst
from scipy.special import gammaln

from ...components.evidence import LinearEvidence, SolverError
from ...components.exact_sum import canonical_matmul
from .substrate import LAM_INIT, SolverFailure, factor, lam_vector, quad, select_prior, solve

NU_MAX = 4.0                      # robust Student-t: nu = min(2 a_n, 4) (DESIGN §1.3 step 1; R2-ROUTE C6)


class FamilyPriorEvidence(LinearEvidence):
    """RES-G LinearEvidence with Lambda0 = diag(lam_vec) (one precision per feature family) instead of lam * I.
    Everything else (ledger, staging, exact accumulation, persistence of S/B/W) is LinearEvidence's own code."""

    def __init__(self, dim: int, out_dim: int, lam_vec: np.ndarray, a0: float, b0: float, accumulation: str,
                 canonical: bool, name: str):
        super().__init__(dim, out_dim, lam=1.0, a0=a0, b0=b0, accumulation=accumulation,
                         solver="canonical" if canonical else "cholesky",
                         predict_mode="canonical" if canonical else "blas", name=name)
        self.lam_vec = np.asarray(lam_vec, np.float64).copy()

    def _solve(self, S, B):
        try:
            fac = factor(S, self.lam_vec, canonical=self.solver == "canonical")
        except SolverFailure as e:
            raise SolverError(f"{self.name}: {e}") from e
        W = solve(fac, self._rhs(B))
        return W, fac

    def posterior(self) -> dict:
        post = super().posterior()
        post["Lambda"] = self.S + np.diag(self.lam_vec)
        return post

    def set_prior(self, lam_vec: np.ndarray) -> None:
        if self.pending:
            raise RuntimeError("commit or roll back before changing the prior")
        self.lam_vec = np.asarray(lam_vec, np.float64).copy()
        self.W, self._chol = self._solve(self.S, self.B)


class CueNIW:
    """Conjugate Normal-Inverse-Wishart model of a cue block (exact additive statistics). Prior: mu0 = 0, kappa0,
    nu0 = d + 2, Psi0 = I (prior mean covariance I). Predictive: multivariate Student-t."""

    KAPPA0 = 0.01

    def __init__(self, d: int):
        self.d = int(d)
        self.n = 0.0
        self.s = np.zeros(self.d)
        self.ss = np.zeros((self.d, self.d))

    def update(self, C: np.ndarray, w: float = 1.0) -> None:
        if self.d == 0 or len(C) == 0:
            return
        C = np.asarray(C, np.float64).reshape(-1, self.d)
        self.n += w * len(C)
        self.s += w * C.sum(0)
        self.ss += w * (C.T @ C)

    @staticmethod
    def pooled(models: list) -> "CueNIW":
        out = CueNIW(models[0].d)
        for m in models:
            out.n += m.n
            out.s = out.s + m.s
            out.ss = out.ss + m.ss
        return out

    def params(self) -> tuple:
        d = self.d
        k0, nu0 = self.KAPPA0, d + 2.0
        kn, nun = k0 + self.n, nu0 + self.n
        mu = self.s / kn
        Psi = np.eye(d) + self.ss - kn * np.outer(mu, mu)
        Psi = 0.5 * (Psi + Psi.T)
        dof = nun - d + 1.0
        scale = Psi * (kn + 1.0) / (kn * dof)
        return mu, scale, dof

    def logpdf(self, C: np.ndarray) -> np.ndarray:
        """Row-wise log predictive density (multivariate t)."""
        if self.d == 0:
            return np.zeros(len(C))
        mu, scale, dof = self.params()
        C = np.asarray(C, np.float64).reshape(-1, self.d)
        try:
            L = np.linalg.cholesky(scale)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(scale + 1e-9 * np.eye(self.d) * max(1.0, float(np.trace(scale)) / self.d))
        V = np.linalg.solve(L, (C - mu).T)
        m2 = (V * V).sum(0)
        d = self.d
        return (gammaln((dof + d) / 2) - gammaln(dof / 2) - 0.5 * d * math.log(dof * math.pi)
                - np.log(np.diag(L)).sum() - 0.5 * (dof + d) * np.log1p(m2 / dof))

    def gaussian(self) -> tuple:
        """Plug-in Gaussian (mean, covariance) used by the routability heuristic."""
        mu, scale, dof = self.params()
        cov = scale * dof / max(dof - 2.0, 1e-6) if dof > 2 else scale * 10.0
        return mu, cov

    def state(self) -> dict:
        return {"d": self.d, "n": float(self.n), "s": self.s.copy(), "ss": self.ss.copy()}

    @staticmethod
    def from_state(sd: dict) -> "CueNIW":
        c = CueNIW(int(sd["d"]))
        c.n, c.s, c.ss = float(sd["n"]), np.array(sd["s"], np.float64), np.array(sd["ss"], np.float64)
        return c


def robust_t_loglik(Y: np.ndarray, mu: np.ndarray, s2: np.ndarray, nu: float) -> np.ndarray:
    """Row-wise log density of a Student-t(nu) with location mu, squared scale s2, summed over outputs."""
    z2 = (Y - mu) ** 2 / s2
    c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * math.log(nu * math.pi)
    return (c - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(z2 / nu)).sum(1)


class Version:
    """One versioned local mechanism of a slot (see module docstring)."""

    def __init__(self, uid: int, dim: int, k: int, dc: int, slices: list, lam_f: list, a0: float, b0: float,
                 accumulation: str, canonical: bool, birth_event: int, cue_group: int, name: str = ""):
        self.uid, self.k, self.dc = int(uid), int(k), int(dc)
        self.slices = list(slices)
        self.lam_f = [float(v) for v in lam_f]
        self.a0, self.b0 = float(a0), float(b0)
        self.canonical = bool(canonical)
        self.ev = FamilyPriorEvidence(dim, k, lam_vector(self.slices, self.lam_f), a0, b0, accumulation, canonical,
                                      name or f"v{uid}")
        self.cue = CueNIW(dc)
        self.cue_group = int(cue_group)
        self.birth_event = int(birth_event)
        self.n_events = 0
        self.sw_at_select = 0.0
        self.n_select = 0
        self.snapshots: list[dict] = []
        self.trace_at_seal = 0.0
        # NIGModule surface read by RES-F's Engine
        self.frozen = False
        self.version = 0
        self.parent: Optional[int] = None
        self.mid = 0

    # ------------------------------------------------------------------------------------------- NIGModule surface
    @property
    def n(self) -> float:
        return float(self.ev.sw)

    def mean(self, Z: np.ndarray) -> np.ndarray:
        if self.canonical:
            return canonical_matmul(Z, self.ev.W)
        return Z @ self.ev.W

    def predictive(self, Z: np.ndarray) -> tuple:
        post = self.ev.posterior()
        if self.ev._chol is None:                              # after a load: factor only; the persisted W is kept
            _, self.ev._chol = self.ev._solve(self.ev.S, self.ev.B)
        q = quad(self.ev._chol, Z)
        a, b = post["a"], post["b"]
        s2 = (b / a)[None, :] * (1.0 + q)[:, None]
        return Z @ self.ev.W, s2, min(2.0 * a, NU_MAX), q

    def loglik(self, Z: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Row-wise robust Student-t (nu = min(2 a_n, 4)) posterior-predictive log density, summed over outputs."""
        mu, s2, nu, _ = self.predictive(Z)
        return robust_t_loglik(np.asarray(Y, np.float64).reshape(len(Z), self.k), mu, s2, nu)

    def noise_var(self) -> np.ndarray:
        post = self.ev.posterior()
        return post["b"] / max(post["a"] - 1.0, 1e-9)

    # ----------------------------------------------------------------------------------------------- learning
    def add_event(self, Z: np.ndarray, Y: np.ndarray, C: Optional[np.ndarray], eid: str, prior_growth: float,
                  grid, sweeps: int) -> dict:
        """Commit one event's rows (one evidence id), update the cue model, re-select the prior at prior epochs."""
        self.ev.observe(Z, Y, eid)
        self.ev.commit_update()
        if C is not None and self.dc:
            self.cue.update(C)
        self.n_events += 1
        info = {}
        if self.n_select == 0 or self.ev.sw >= prior_growth * self.sw_at_select:
            # coordinate ascent always starts from the fixed LAM_INIT, so the selection is a function of the
            # statistics at the epoch only (G0+.2), not of the path that led there
            sel = select_prior(self.ev.S, self.ev.B, self.ev.syy, self.ev.sw, self.slices,
                               [LAM_INIT] * len(self.slices), self.a0, self.b0, canonical=self.canonical, grid=grid,
                               sweeps=sweeps)
            changed = sel["lam_f"] != self.lam_f
            self.lam_f = sel["lam_f"]
            self.sw_at_select = float(self.ev.sw)
            self.n_select += 1
            if changed:
                self.ev.set_prior(lam_vector(self.slices, self.lam_f))
            info = {"prior_epoch": True, "lam_f": list(self.lam_f), "log_marginal": sel["log_marginal"],
                    "n_eval": sel["n_eval"]}
        return info

    def maybe_seal(self, Z_last: np.ndarray, Y_last: np.ndarray, epoch: int) -> Optional[dict]:
        """Snapshot when tr(S) has doubled since the last snapshot (birth for the first) and the version passes its
        mismatch test on its latest committed event (KS p of the PIT >= 0.01)."""
        tr = float(np.trace(self.ev.S))
        if self.trace_at_seal <= 0.0:
            self.trace_at_seal = tr
            return None
        if tr < 2.0 * self.trace_at_seal:
            return None
        try:
            mm = self.ev.mismatch(Z_last, Y_last)
        except Exception:                                      # pragma: no cover - defensive
            return None
        if not (mm["ks_p"] >= 0.01):
            return None
        from ...verify import tree_digest
        snap = {"epoch": int(epoch), "W": self.ev.W.copy(), "lam_vec": self.ev.lam_vec.copy(),
                "trace": tr, "n": float(self.ev.sw)}
        snap["digest"] = tree_digest({"W": snap["W"], "lam_vec": snap["lam_vec"]})
        self.snapshots.append(snap)
        self.trace_at_seal = tr
        return {"uid": self.uid, "epoch": int(epoch), "trace": tr, "ks_p": mm["ks_p"]}

    # ------------------------------------------------------------------------------------------- persistence
    def state(self) -> dict:
        return {"uid": self.uid, "k": self.k, "dc": self.dc, "lam_f": [float(v) for v in self.lam_f],
                "a0": self.a0, "b0": self.b0, "canonical": self.canonical,
                "ev": self.ev.state_dict(), "lam_vec": self.ev.lam_vec.copy(), "cue": self.cue.state(),
                "cue_group": self.cue_group, "birth_event": self.birth_event, "n_events": self.n_events,
                "sw_at_select": float(self.sw_at_select), "n_select": int(self.n_select),
                "snapshots": [dict(s) for s in self.snapshots], "trace_at_seal": float(self.trace_at_seal)}

    @staticmethod
    def from_state(sd: dict, slices: list) -> "Version":
        evs = sd["ev"]
        c = evs["config"]
        v = Version(int(sd["uid"]), int(c["dim"]), int(sd["k"]), int(sd["dc"]), slices, list(sd["lam_f"]),
                    float(sd["a0"]), float(sd["b0"]), c["accumulation"], bool(sd["canonical"]),
                    int(sd["birth_event"]), int(sd["cue_group"]), c["name"])
        v.ev.lam_vec = np.array(sd["lam_vec"], np.float64)
        v.ev.load_state_dict(evs)
        v.cue = CueNIW.from_state(sd["cue"])
        v.n_events, v.sw_at_select, v.n_select = int(sd["n_events"]), float(sd["sw_at_select"]), int(sd["n_select"])
        v.snapshots = [{"epoch": int(s["epoch"]), "W": np.array(s["W"]), "lam_vec": np.array(s["lam_vec"]),
                        "trace": float(s["trace"]), "n": float(s["n"]), "digest": str(s["digest"])}
                       for s in sd["snapshots"]]
        v.trace_at_seal = float(sd["trace_at_seal"])
        return v
