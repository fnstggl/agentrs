"""Architecture A: exact analytic continual learning (sufficient statistics, RLS, ridge), plus Architecture D's
expandable feature groups.

For a FIXED feature map z = phi(x) the cumulative ridge objective
    J_n(W) = sum_{i<=n} ||y_i - W^T z_i||^2 + lam ||W||_F^2
has the unique minimiser W_n = (lam I + S_n)^{-1} B_n with S_n = sum z z^T, B_n = sum z y^T. (S_n, B_n, n) is a
sufficient statistic: an incremental learner that keeps it reproduces joint training on all history exactly, in
exact arithmetic, independent of task order and boundaries. Everything here is float64 unless stated.

Three numerical routes are provided and compared in experiments/E-A1 (exactness and long-horizon error):
  * `RidgeStats`      — accumulate (S, B); solve by Cholesky on demand.            O(d^2) memory, O(d^3) per solve.
  * `RLSInverse`      — classical RLS: keep P = A^{-1}, Woodbury rank-k updates.     O(d^2) per sample, can drift.
  * `CholeskyRLS`     — keep the Cholesky factor L of A, rank-1 updates per sample.  O(d^2) per sample, stable.
"""
from __future__ import annotations

import dataclasses
import hashlib
from typing import Optional

import numpy as np
from scipy import linalg as sla

from .core import Array, BaseLearner, nbytes_of


# ---------------------------------------------------------------------------------------------------------------------
# Fixed feature maps (persisted as config + seed + content hash; regenerated bit-identically after a restart)
# ---------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class FeatureMap:
    kind: str                 # "identity" | "relu" | "rff" | "tanh"
    in_dim: int
    out_dim: int
    seed: int = 0
    scale: float = 1.0
    bias: bool = True         # append a constant-1 feature

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        if self.kind == "identity":
            self.W = None
            self.b = None
            self.out_dim = self.in_dim
        elif self.kind in ("relu", "tanh"):
            self.W = rng.standard_normal((self.in_dim, self.out_dim)) * (self.scale / np.sqrt(self.in_dim))
            self.b = rng.standard_normal(self.out_dim) * 0.5 * self.scale
        elif self.kind == "rff":
            self.W = rng.standard_normal((self.in_dim, self.out_dim)) * (self.scale / np.sqrt(self.in_dim))
            self.b = rng.uniform(0, 2 * np.pi, self.out_dim)
        else:
            raise ValueError(self.kind)

    @property
    def dim(self) -> int:
        return self.out_dim + (1 if self.bias else 0)

    def __call__(self, x: Array) -> Array:
        x = np.asarray(x, dtype=np.float64)
        if self.kind == "identity":
            z = x
        elif self.kind == "relu":
            z = np.maximum(0.0, x @ self.W + self.b)
        elif self.kind == "tanh":
            z = np.tanh(x @ self.W + self.b)
        else:
            z = np.sqrt(2.0 / self.out_dim) * np.cos(x @ self.W + self.b)
        if self.bias:
            z = np.concatenate([z, np.ones((len(z), 1))], axis=1)
        return z

    def config(self) -> dict:
        return {"kind": self.kind, "in_dim": self.in_dim, "out_dim": self.out_dim, "seed": self.seed,
                "scale": self.scale, "bias": self.bias, "sha": self.content_hash()}

    def content_hash(self) -> str:
        h = hashlib.sha256()
        for a in (self.W, self.b):
            if a is not None:
                h.update(np.ascontiguousarray(a).tobytes())
        h.update(repr((self.kind, self.in_dim, self.out_dim, self.seed, self.scale, self.bias)).encode())
        return h.hexdigest()[:16]

    @staticmethod
    def from_config(c: dict) -> "FeatureMap":
        fm = FeatureMap(c["kind"], c["in_dim"], c["out_dim"], c["seed"], c["scale"], c["bias"])
        if fm.content_hash() != c["sha"]:
            raise RuntimeError("feature map regenerated with a different content hash: refusing to load")
        return fm


# ---------------------------------------------------------------------------------------------------------------------
# Reference: joint ridge from scratch on all data (QR on the augmented system; the gold standard)
# ---------------------------------------------------------------------------------------------------------------------
def ridge_joint(Z: Array, Y: Array, lam: float, weights: Optional[Array] = None) -> Array:
    Z = np.asarray(Z, np.float64)
    Y = np.asarray(Y, np.float64).reshape(len(Z), -1)
    if weights is not None:
        s = np.sqrt(weights)[:, None]
        Z, Y = Z * s, Y * s
    d = Z.shape[1]
    Za = np.vstack([Z, np.sqrt(lam) * np.eye(d)])
    Ya = np.vstack([Y, np.zeros((d, Y.shape[1]))])
    Q, Rm = np.linalg.qr(Za)
    return sla.solve_triangular(Rm, Q.T @ Ya)


# ---------------------------------------------------------------------------------------------------------------------
# Sufficient-statistic ridge
# ---------------------------------------------------------------------------------------------------------------------
class RidgeStats:
    """(S, B, n) with optional exponential forgetting factor gamma in (0, 1] (gamma = 1: exact joint ridge).

    With gamma < 1 the objective is the discounted one sum_i gamma^(n-i) ||y_i - W^T z_i||^2 + lam ||W||^2 —
    deliberate forgetting for non-stationary mechanisms (see theory/: preservation vs revision).
    """

    def __init__(self, d: int, k: int, lam: float = 1.0, gamma: float = 1.0, dtype=np.float64):
        self.d, self.k, self.lam, self.gamma = d, k, float(lam), float(gamma)
        self.S = np.zeros((d, d), dtype)
        self.B = np.zeros((d, k), dtype)
        self.n = 0
        self._W: Optional[Array] = None
        self._chol = None

    def update(self, Z: Array, Y: Array, chunk_discount: bool = False) -> None:
        Z = np.asarray(Z, self.S.dtype)
        Y = np.asarray(Y, self.S.dtype).reshape(len(Z), -1)
        if self.gamma < 1.0:
            # exact per-sample discounting inside the chunk: weight gamma^(m-1-j) for row j of an m-row chunk
            m = len(Z)
            w = self.gamma ** np.arange(m - 1, -1, -1, dtype=np.float64)
            self.S *= self.gamma ** m
            self.B *= self.gamma ** m
            self.S += (Z * w[:, None]).T @ Z
            self.B += (Z * w[:, None]).T @ Y
        else:
            self.S += Z.T @ Z
            self.B += Z.T @ Y
        self.n += len(Z)
        self._W = None
        self._chol = None

    def _factor(self):
        if self._chol is None:
            A = self.S + self.lam * np.eye(self.d, dtype=self.S.dtype)
            self._chol = sla.cho_factor(A, lower=True, check_finite=False)
        return self._chol

    @property
    def W(self) -> Array:
        if self._W is None:
            self._W = sla.cho_solve(self._factor(), self.B, check_finite=False)
        return self._W

    def predict(self, Z: Array) -> Array:
        return np.asarray(Z, self.S.dtype) @ self.W

    def predictive_var(self, Z: Array) -> Array:
        """z^T A^{-1} z: Bayesian linear-Gaussian posterior variance factor (times noise variance)."""
        c, low = self._factor()
        V = sla.solve_triangular(c, np.asarray(Z, self.S.dtype).T, lower=low, check_finite=False)
        return (V * V).sum(axis=0)

    def cond(self) -> float:
        A = self.S + self.lam * np.eye(self.d)
        ev = np.linalg.eigvalsh(A)
        return float(ev[-1] / max(ev[0], 1e-300))

    def state_dict(self) -> dict:
        return {"S": self.S, "B": self.B, "n": self.n, "lam": self.lam, "gamma": self.gamma}

    def load_state_dict(self, sd: dict) -> None:
        self.S, self.B, self.n = sd["S"].copy(), sd["B"].copy(), int(sd["n"])
        self.lam, self.gamma = float(sd["lam"]), float(sd["gamma"])
        self.d, self.k = self.B.shape
        self._W = None
        self._chol = None

    def persistent_bytes(self) -> int:
        return nbytes_of(self.S) + nbytes_of(self.B)


class RLSInverse:
    """Classical RLS with P = A^{-1} and Woodbury updates (the textbook recursion; known to drift in low precision)."""

    def __init__(self, d: int, k: int, lam: float = 1.0, dtype=np.float64):
        self.P = np.eye(d, dtype=dtype) / lam
        self.W = np.zeros((d, k), dtype)
        self.n = 0

    def update(self, Z: Array, Y: Array) -> None:
        Z = np.asarray(Z, self.P.dtype)
        Y = np.asarray(Y, self.P.dtype).reshape(len(Z), -1)
        PZ = self.P @ Z.T                                    # d x m
        G = np.eye(len(Z), dtype=self.P.dtype) + Z @ PZ      # m x m
        K = np.linalg.solve(G, PZ.T).T                       # d x m  (gain)
        self.W = self.W + K @ (Y - Z @ self.W)
        self.P = self.P - K @ PZ.T
        self.P = 0.5 * (self.P + self.P.T)
        self.n += len(Z)


class CholeskyRLS:
    """Keep lower-triangular L with L L^T = lam I + S and B; per-sample rank-1 Cholesky update (O(d^2))."""

    def __init__(self, d: int, k: int, lam: float = 1.0, dtype=np.float64):
        self.L = np.eye(d, dtype=dtype) * np.sqrt(lam)
        self.B = np.zeros((d, k), dtype)
        self.n = 0

    @staticmethod
    def _rank1(L: Array, x: Array) -> None:
        x = x.copy()
        d = len(x)
        for j in range(d):
            ljj = L[j, j]
            r = np.hypot(ljj, x[j])
            c, s = r / ljj, x[j] / ljj
            L[j, j] = r
            if j + 1 < d:
                L[j + 1:, j] = (L[j + 1:, j] + s * x[j + 1:]) / c
                x[j + 1:] = c * x[j + 1:] - s * L[j + 1:, j]

    def update(self, Z: Array, Y: Array) -> None:
        Z = np.asarray(Z, self.L.dtype)
        Y = np.asarray(Y, self.L.dtype).reshape(len(Z), -1)
        for z in Z:
            self._rank1(self.L, z)
        self.B += Z.T @ Y
        self.n += len(Z)

    @property
    def W(self) -> Array:
        V = sla.solve_triangular(self.L, self.B, lower=True)
        return sla.solve_triangular(self.L.T, V, lower=False)


# ---------------------------------------------------------------------------------------------------------------------
# Learners
# ---------------------------------------------------------------------------------------------------------------------
class AnalyticLearner(BaseLearner):
    """Fixed feature map + exact cumulative ridge. Task-agnostic: never uses task ids.

    Classification targets are one-hot (as in ACIL); regression targets are used as is. With gamma = 1 it is
    order-invariant and equals joint ridge on all data seen so far (tested in tests/test_analytic.py).
    """

    def __init__(self, fmap: FeatureMap, out_dim: int, lam: float = 1.0, gamma: float = 1.0,
                 classification: bool = False, name: Optional[str] = None):
        super().__init__()
        self.fmap = fmap
        self.classification = classification
        self.out_dim = out_dim
        self.stats = RidgeStats(fmap.dim, out_dim, lam, gamma)
        self.name = name or f"analytic[{fmap.kind}{fmap.out_dim},lam={lam},g={gamma}]"

    def _targets(self, y: Array) -> Array:
        if self.classification:
            Y = np.zeros((len(y), self.out_dim))
            Y[np.arange(len(y)), y.astype(int)] = 1.0
            return Y
        return np.asarray(y, np.float64).reshape(len(y), -1)

    def observe(self, x, y, task_id=None):
        Z = self.fmap(x)
        self.stats.update(Z, self._targets(y))
        d = Z.shape[1]
        self.train_flops += 2.0 * len(Z) * d * (d + self.out_dim) + 2.0 * len(Z) * self.fmap.in_dim * d
        self.n_observed += len(Z)

    def predict(self, x, task_id=None):
        return self.stats.predict(self.fmap(x))

    def state_dict(self) -> dict:
        return {"fmap": self.fmap.config(), "stats": self.stats.state_dict(), "out_dim": self.out_dim,
                "classification": self.classification, "name": self.name}

    def load_state_dict(self, sd: dict) -> None:
        self.fmap = FeatureMap.from_config(sd["fmap"])
        self.stats.load_state_dict(sd["stats"])

    def resources(self) -> dict:
        d, k, i = self.fmap.dim, self.out_dim, self.fmap.in_dim
        return {"n_params_total": d * k + (i * self.fmap.out_dim if self.fmap.W is not None else 0),
                "n_params_active": d * k + (i * self.fmap.out_dim if self.fmap.W is not None else 0),
                "persistent_bytes": self.stats.persistent_bytes(), "stored_samples": 0,
                "train_flops": self.train_flops, "notes": "persists (S,B): d^2 + dk float64; fmap from seed"}


class ExpandableRidge(BaseLearner):
    """Architecture D: a growing list of fixed feature groups with exact or approximate statistic extension.

    mode="backfill": keeps an archive of raw inputs/targets; adding a group recomputes the new rows/cols of S and B
                     over the archive -> exactly the joint ridge on the concatenated features (exact, costs storage).
    mode="zeropad":  new group's historical self/cross-covariances are unknown and set to 0 (lam on the diagonal)
                     -> NOT joint-equivalent (theory/ counterexample); measured, not assumed.
    mode="residual": old groups' readout frozen at expansion; the new group fits the residual of new data only
                     (stagewise fitting). NOT exact retention: the new group's output is added on old inputs too.
    Expansion is triggered externally (expand()) or by `auto_expand_every` samples.
    """

    def __init__(self, in_dim: int, out_dim: int, group_dim: int, kind: str = "relu", lam: float = 1.0,
                 mode: str = "backfill", classification: bool = False, seed: int = 0, scale: float = 1.0,
                 max_groups: int = 64, auto_expand_every: int = 0, name: Optional[str] = None):
        super().__init__()
        self.in_dim, self.out_dim, self.group_dim, self.kind = in_dim, out_dim, group_dim, kind
        self.lam, self.mode, self.classification, self.seed, self.scale = lam, mode, classification, seed, scale
        self.max_groups, self.auto_expand_every = max_groups, auto_expand_every
        self.groups: list[FeatureMap] = []
        self.archive_x: list[Array] = []
        self.archive_y: list[Array] = []
        self.frozen_W: list[Array] = []     # residual mode: frozen readouts of earlier blocks
        self.stats: Optional[RidgeStats] = None
        self._since = 0
        self.name = name or f"expridge[{mode},{kind}{group_dim}]"
        self.expand()

    # -- features ---------------------------------------------------------------------------------------------------
    def _new_group(self) -> FeatureMap:
        return FeatureMap(self.kind, self.in_dim, self.group_dim, seed=self.seed * 1000 + len(self.groups),
                          scale=self.scale, bias=(len(self.groups) == 0))

    def _Z(self, x: Array, groups: Optional[list[FeatureMap]] = None) -> Array:
        return np.concatenate([g(x) for g in (groups or self.groups)], axis=1)

    def _targets(self, y: Array) -> Array:
        if self.classification:
            Y = np.zeros((len(y), self.out_dim))
            Y[np.arange(len(y)), y.astype(int)] = 1.0
            return Y
        return np.asarray(y, np.float64).reshape(len(y), -1)

    # -- growth -----------------------------------------------------------------------------------------------------
    def expand(self) -> None:
        if len(self.groups) >= self.max_groups:
            return
        g = self._new_group()
        if self.stats is None:
            self.groups.append(g)
            self.stats = RidgeStats(g.dim, self.out_dim, self.lam)
            return
        d_old, d_new = self.stats.d, g.dim
        if self.mode == "residual":
            self.frozen_W.append(self.stats.W.copy())
            self.groups.append(g)
            self.stats = RidgeStats(d_new, self.out_dim, self.lam)
            return
        S = np.zeros((d_old + d_new, d_old + d_new))
        B = np.zeros((d_old + d_new, self.out_dim))
        S[:d_old, :d_old] = self.stats.S
        B[:d_old] = self.stats.B
        if self.mode == "backfill" and self.archive_x:
            X = np.concatenate(self.archive_x)
            Y = np.concatenate(self.archive_y)
            Zo, Zn = self._Z(X), g(X)
            S[d_old:, :d_old] = Zn.T @ Zo
            S[:d_old, d_old:] = S[d_old:, :d_old].T
            S[d_old:, d_old:] = Zn.T @ Zn
            B[d_old:] = Zn.T @ Y
            self.train_flops += 2.0 * len(X) * d_new * (d_old + d_new + self.out_dim)
        self.groups.append(g)
        st = RidgeStats(d_old + d_new, self.out_dim, self.lam)
        st.S, st.B, st.n = S, B, self.stats.n
        self.stats = st

    # -- learner API ------------------------------------------------------------------------------------------------
    def observe(self, x, y, task_id=None):
        Y = self._targets(y)
        if self.mode == "backfill":
            self.archive_x.append(np.asarray(x, np.float64))
            self.archive_y.append(Y)
        if self.mode == "residual":
            Zall = [g(x) for g in self.groups]
            resid = Y - self._frozen_pred(Zall)
            Z = Zall[-1]
            self.stats.update(Z, resid)
        else:
            Z = self._Z(x)
            self.stats.update(Z, Y)
        d = self.stats.d
        self.train_flops += 2.0 * len(x) * d * (d + self.out_dim)
        self.n_observed += len(x)
        self._since += len(x)
        if self.auto_expand_every and self._since >= self.auto_expand_every:
            self._since = 0
            self.expand()

    def _frozen_pred(self, Zs: list[Array]) -> Array:
        out = np.zeros((len(Zs[0]), self.out_dim))
        for j, W in enumerate(self.frozen_W):
            out += Zs[j] @ W
        return out

    def predict(self, x, task_id=None):
        if self.mode == "residual":
            Zs = [g(x) for g in self.groups]
            return self._frozen_pred(Zs) + Zs[-1] @ self.stats.W
        return self.stats.predict(self._Z(x))

    def state_dict(self) -> dict:
        return {"groups": [g.config() for g in self.groups], "stats": self.stats.state_dict(),
                "frozen_W": list(self.frozen_W),
                "archive_x": list(self.archive_x), "archive_y": list(self.archive_y)}

    def load_state_dict(self, sd: dict) -> None:
        self.groups = [FeatureMap.from_config(c) for c in sd["groups"]]
        self.stats = RidgeStats(1, self.out_dim, self.lam)
        self.stats.load_state_dict(sd["stats"])
        self.frozen_W = [np.asarray(w) for w in sd["frozen_W"]]
        self.archive_x = [np.asarray(a) for a in sd["archive_x"]]
        self.archive_y = [np.asarray(a) for a in sd["archive_y"]]

    def resources(self) -> dict:
        n_feat = sum(g.dim for g in self.groups)
        stored = int(sum(len(a) for a in self.archive_x))
        rp = sum(self.in_dim * g.out_dim for g in self.groups)
        return {"n_params_total": n_feat * self.out_dim + rp, "n_params_active": n_feat * self.out_dim + rp,
                "persistent_bytes": self.stats.persistent_bytes() + nbytes_of(self.frozen_W)
                + nbytes_of(self.archive_x) + nbytes_of(self.archive_y),
                "stored_samples": stored, "n_groups": len(self.groups), "train_flops": self.train_flops}


# ---------------------------------------------------------------------------------------------------------------------
# R8 (E-B15): RanPAC-style head and nearest class mean over frozen pretrained features
# ---------------------------------------------------------------------------------------------------------------------
class RanPACLearner(BaseLearner):
    """RanPAC-style exact head (McDonnell et al., NeurIPS 2023, "RanPAC: Random Projections and Pre-trained Models
    for Continual Learning", stage 2): frozen input features f (here: CLIP image embeddings), optionally L2-normalised;
    a fixed random projection h = ReLU(W^T f), W in R^{d x M} with i.i.d. N(0, 1/d) entries (no bias, as in RanPAC),
    plus a constant-1 feature; cumulative Gram G = sum h h^T and C = sum h y^T (one-hot y); scores
    s = h^T (G + lam I)^{-1} C. With a fixed lam this is EXACTLY the joint ridge on all data seen so far (order- and
    boundary-invariant; tested), so forgetting is zero by construction up to the choice of lam.

    lam selection (`lam="auto"`): every sample is assigned to a fit or a validation statistic by a hash of its bytes
    (deterministic, restart-safe, no stored samples); at each boundary lam is chosen from `lam_grid` by the held-out
    squared error of the fit-statistic solution on the validation statistic (computable from (S_v, B_v, sum y^2)
    exactly), then the head uses ALL data (S_f + S_v) with that lam. RanPAC chose lam by validation as well (its
    exact split differs; documented deviation). No first-session adaptation of the backbone (RanPAC stage 1 omitted:
    the backbone is frozen in E-B15). W is regenerated from the seed and checked by content hash (regenerable)."""

    name = "ranpac"

    def __init__(self, in_dim: int, out_dim: int, width: int = 2048, lam="auto", seed: int = 0,
                 normalize_input: bool = True, val_frac: float = 0.2,
                 lam_grid=(1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5), lam_init: float = 1e2,
                 lam_per_sample: Optional[float] = None, name: Optional[str] = None, **_ignored):
        super().__init__()
        self.in_dim, self.out_dim, self.width, self.seed = int(in_dim), int(out_dim), int(width), int(seed)
        self.auto = (lam == "auto") and lam_per_sample is None
        # lam_per_sample c: lam = c x (samples seen) at every solve (the K-RD critic's rule lam = n / 1000); still the
        # exact joint ridge of everything seen so far at that lam
        self.lam_per_sample = None if lam_per_sample is None else float(lam_per_sample)
        self.lam = float(lam_init) if (lam == "auto" or lam_per_sample is not None) else float(lam)
        self.lam_grid = tuple(float(v) for v in lam_grid)
        self.normalize_input, self.val_frac = bool(normalize_input), float(val_frac)
        self.W = self._projection()
        d = self.width + 1
        self.S, self.B = np.zeros((d, d)), np.zeros((d, self.out_dim))
        # the hold-out statistic exists only with lam="auto" (otherwise empty: no unused bytes in the state)
        dv = d if self.auto else 0
        self.Sv, self.Bv, self.yyv = np.zeros((dv, dv)), np.zeros((dv, self.out_dim)), 0.0
        self.n, self.nv = 0, 0
        self.lam_history: list = []
        self._Wout: Optional[np.ndarray] = None
        self.name = name or f"ranpac[M={width},lam={lam}]"

    def _projection(self) -> np.ndarray:
        rng = np.random.default_rng(np.random.SeedSequence([20231210, self.seed]))
        return rng.standard_normal((self.in_dim, self.width)) / np.sqrt(self.in_dim)

    def _w_digest(self) -> str:
        return hashlib.sha256(np.ascontiguousarray(self.W).tobytes()).hexdigest()[:32]

    def _fixed_params(self) -> int:
        """Number of fixed (regenerated-from-seed) feature parameters."""
        return int(self.W.size) if self.W is not None else 0

    def _h(self, x) -> np.ndarray:
        f = np.asarray(x, np.float64).reshape(len(x), -1)
        if self.normalize_input:
            f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
        h = np.maximum(0.0, f @ self.W)
        return np.concatenate([h, np.ones((len(h), 1))], 1)

    def _is_val(self, x) -> np.ndarray:
        a = np.ascontiguousarray(np.asarray(x)).reshape(len(x), -1)
        thr = int(256 * self.val_frac)
        return np.array([hashlib.blake2b(a[i].tobytes(), digest_size=1).digest()[0] < thr for i in range(len(a))])

    def observe(self, x, y, task_id=None):
        H = self._h(x)
        Y = np.zeros((len(H), self.out_dim))
        Y[np.arange(len(H)), np.asarray(y).astype(int)] = 1.0
        v = self._is_val(x) if self.auto else np.zeros(len(H), bool)
        if (~v).any():
            self.S += H[~v].T @ H[~v]
            self.B += H[~v].T @ Y[~v]
        if v.any():
            self.Sv += H[v].T @ H[v]
            self.Bv += H[v].T @ Y[v]
            self.yyv += float((Y[v] ** 2).sum())
        self.n += int((~v).sum())
        self.nv += int(v.sum())
        self._Wout = None
        d = H.shape[1]
        self.train_flops += 2.0 * len(H) * (self.in_dim * self.width + d * (d + self.out_dim))
        self.n_observed += len(H)

    def _select_lam(self) -> float:
        if self.nv == 0 or self.n == 0:
            return self.lam
        ev, Q = np.linalg.eigh(self.S)
        Bq, Bvq = Q.T @ self.B, Q.T @ self.Bv
        Svq = Q.T @ self.Sv @ Q
        best, best_err = self.lam, np.inf
        errs = {}
        for lam in self.lam_grid:
            Wq = Bq / (ev + lam)[:, None]
            err = self.yyv - 2.0 * float((Wq * Bvq).sum()) + float((Wq * (Svq @ Wq)).sum())
            errs[lam] = err
            if err < best_err:
                best, best_err = lam, err
        self.train_flops += 10.0 * self.S.shape[0] ** 3
        return best

    def end_task(self, task_id=None) -> None:
        if self.auto:
            self.lam = self._select_lam()
            self.lam_history.append(self.lam)
            self._Wout = None

    def _solve(self) -> np.ndarray:
        if self._Wout is None:
            if self.lam_per_sample is not None:
                self.lam = max(self.lam_per_sample * (self.n + self.nv), 1e-8)
            A = self.S + self.Sv if self.Sv.size else self.S.copy()
            B = self.B + self.Bv if self.Bv.size else self.B
            A = A + self.lam * np.eye(A.shape[0])
            self._Wout = sla.cho_solve(sla.cho_factor(A, lower=True, check_finite=False), B, check_finite=False)
        return self._Wout

    def predict(self, x, task_id=None):
        return self._h(x) @ self._solve()

    def state_dict(self) -> dict:
        return {"S": self.S, "B": self.B, "Sv": self.Sv, "Bv": self.Bv, "yyv": self.yyv, "n": self.n, "nv": self.nv,
                "lam": self.lam, "lam_history": list(self.lam_history), "W_digest": self._w_digest(),
                "config": {"in_dim": self.in_dim, "out_dim": self.out_dim, "width": self.width, "seed": self.seed,
                           "auto": self.auto, "normalize_input": self.normalize_input, "val_frac": self.val_frac,
                           "lam_grid": list(self.lam_grid), "lam_per_sample": self.lam_per_sample}}

    def load_state_dict(self, sd: dict) -> None:
        if str(sd["W_digest"]) != self._w_digest():
            raise RuntimeError("RanPAC projection regenerated with a different digest: refusing to load")
        self.S, self.B = np.array(sd["S"]), np.array(sd["B"])
        self.Sv, self.Bv, self.yyv = np.array(sd["Sv"]), np.array(sd["Bv"]), float(sd["yyv"])
        self.n, self.nv, self.lam = int(sd["n"]), int(sd["nv"]), float(sd["lam"])
        self.lam_history = [float(v) for v in sd["lam_history"]]
        self._Wout = None

    def resources(self) -> dict:
        d = self.width + 1
        n_fixed = self._fixed_params()
        return {"n_params_total": d * self.out_dim + n_fixed,
                "n_params_active": d * self.out_dim + n_fixed,
                "persistent_bytes": nbytes_of([self.S, self.B, self.Sv, self.Bv]), "stored_samples": 0,
                "regenerable_bytes": int(4 * n_fixed if self.W is None else self.W.nbytes),
                "train_flops": self.train_flops, "lam": self.lam,
                "notes": "exact cumulative Gram statistics (fit + hash-held-out validation); projection from seed"}


class NCMLearner(BaseLearner):
    """Nearest class mean over frozen features (exact cumulative class sums + counts; optionally L2-normalised
    inputs, cosine or Euclidean scores). Never-seen classes score -1e9."""

    name = "ncm"

    def __init__(self, in_dim: int, out_dim: int, normalize_input: bool = True, metric: str = "cosine",
                 name: Optional[str] = None, **_ignored):
        super().__init__()
        self.in_dim, self.out_dim = int(in_dim), int(out_dim)
        self.normalize_input, self.metric = bool(normalize_input), metric
        self.sums = np.zeros((self.out_dim, self.in_dim))
        self.counts = np.zeros(self.out_dim, np.int64)
        self.name = name or f"ncm[{metric}]"

    def _f(self, x) -> np.ndarray:
        f = np.asarray(x, np.float64).reshape(len(x), -1)
        if self.normalize_input:
            f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
        return f

    def observe(self, x, y, task_id=None):
        f = self._f(x)
        y = np.asarray(y).astype(int)
        np.add.at(self.sums, y, f)
        np.add.at(self.counts, y, 1)
        self.n_observed += len(f)

    def predict(self, x, task_id=None):
        f = self._f(x)
        seen = self.counts > 0
        mu = self.sums / np.maximum(self.counts, 1)[:, None]
        if self.metric == "cosine":
            mu = mu / np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), 1e-12)
            s = f @ mu.T
        else:
            s = -((f ** 2).sum(1)[:, None] - 2 * f @ mu.T + (mu ** 2).sum(1)[None])
        s[:, ~seen] = -1e9
        return s

    def state_dict(self) -> dict:
        return {"sums": self.sums, "counts": self.counts}

    def load_state_dict(self, sd: dict) -> None:
        self.sums, self.counts = np.array(sd["sums"]), np.array(sd["counts"], np.int64)

    def resources(self) -> dict:
        return {"n_params_total": self.sums.size, "n_params_active": self.sums.size,
                "persistent_bytes": nbytes_of([self.sums, self.counts]), "stored_samples": 0,
                "train_flops": self.train_flops, "notes": "class sums + counts"}
