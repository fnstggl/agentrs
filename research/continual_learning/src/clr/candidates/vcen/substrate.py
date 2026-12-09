"""VCEN substrate (V0+; SYN-VCEN DESIGN §1.4 "V0+", §6.2 item 2) built on RES-G's Component A/B.

* Feature registry: ``clr.components.registry.FeatureRegistry`` / ``FeatureFamily`` (append-only, content-hashed,
  parameters persisted as bytes, tombstones). This module only ADDS three family kinds the design needs and RES-G's
  registry does not have: ``cols_affine`` ([x_B, 1] for a column block B), ``cols_relu_rf`` (ReLU random features of a
  column block) and ``tensor`` (phi_1 (x) [phi_2, 1], a hierarchical family whose input is the concatenation of its
  two dependencies, DESIGN §6.2 "product family as a new FeatureFamily kind with dependencies"). The schema-free main
  arm uses only RES-G's own kinds (``affine``, ``relu_rf``) over all columns.
* Per-family prior precisions Lambda0 = diag(lambda_f) chosen by exact type-II maximum likelihood of the NIG model
  (DESIGN §1.4 V0+): coordinate ascent over a 9-point log grid lambda_f in [1e-10, 1e2], <= 3 sweeps. The log marginal
  is a function of (S, B, syy, sw) only, so the selection is a deterministic function of the statistics (G0+.2;
  ADV-MATH O6: bitwise only with a pinned libm, because it uses log / lgamma).
* Solves: float64 Cholesky (scipy LAPACK) by default; ``canonical=True`` uses RES-G's ``canonical_cholesky`` /
  ``canonical_solve_chol`` (fsum, BLAS-independent) — the canonical (exactly rounded) mode of DESIGN G0+.1.
"""
from __future__ import annotations

import math
import time
from typing import Optional, Sequence

import numpy as np
from scipy import linalg as sla
from scipy.special import gammaln

from ...components.exact_sum import canonical_cholesky, canonical_solve_chol
from ...components.registry import FeatureFamily, FeatureRegistry, RegistryError, affine_family, random_family
from .schema import Schema

LOG_2PI = math.log(2.0 * math.pi)
PRIOR_GRID = tuple(float(v) for v in np.logspace(-10.0, 2.0, 9))     # DESIGN §1.4: 9-point log grid [1e-10, 1e2]
LAM_INIT = 0.1                                                        # on the grid; used before the first selection


class SolverFailure(RuntimeError):
    """S + Lambda0 is not numerically positive definite (never silently regularised)."""


# =====================================================================================================================
# Family kinds added for VCEN (column blocks, tensor product)
# =====================================================================================================================
class VFamily(FeatureFamily):
    """FeatureFamily + the kinds cols_affine, cols_relu_rf, tensor. Identity hashing, persistence and certificates
    are RES-G's (inherited unchanged)."""

    def _base(self, x):
        p = self.params
        if self.kind == "cols_affine":
            xb = x[:, np.asarray(p["cols"], np.int64)]
            return np.concatenate([xb, np.ones((len(x), 1))], 1)
        if self.kind == "cols_relu_rf":
            xb = x[:, np.asarray(p["cols"], np.int64)]
            return np.maximum(0.0, xb @ p["W"] + p["b"])
        if self.kind == "tensor":
            d1 = int(p["d1"])
            a, b = x[:, :d1], x[:, d1:]
            return (a[:, :, None] * b[:, None, :]).reshape(len(x), -1)
        return super()._base(x)

    def cost(self, existing_width: int = 0, out_dim: int = 1) -> dict:
        if self.kind in ("cols_affine", "cols_relu_rf", "tensor"):
            D = self.out_dim
            flops = {"cols_affine": 0, "tensor": D}.get(self.kind, 2 * len(self.params.get("cols", [])) * D + 2 * D)
            d2 = existing_width + D
            marg = 8 * ((d2 * (d2 + 1)) // 2 - (existing_width * (existing_width + 1)) // 2 + D * out_dim * 2)
            return {"param_bytes": self.param_bytes(), "flops_per_sample": int(flops),
                    "marginal_statistic_bytes": int(marg)}
        return super().cost(existing_width, out_dim)

    @staticmethod
    def from_state(s: dict) -> "VFamily":
        f = FeatureFamily.from_state(s)          # RES-G's loader: re-checks the content hash, refuses a mismatch
        f.__class__ = VFamily                    # same dataclass fields; only _base / cost are extended
        return f


def as_vfamily(f: FeatureFamily) -> VFamily:
    f.__class__ = VFamily
    return f


def cols_affine_family(cols: Sequence[int], in_dim: int, name: str) -> VFamily:
    cols = np.asarray(list(cols), np.int64)
    return VFamily(name, "cols_affine", in_dim, len(cols) + 1, {"cols": cols},
                   provenance={"created_by": "VCEN declared-schema R_0"})


def cols_relu_rf_family(cols: Sequence[int], in_dim: int, width: int, scale: float, seed: int, name: str) -> VFamily:
    cols = np.asarray(list(cols), np.int64)
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((len(cols), width)) * (scale / np.sqrt(len(cols)))
    b = rng.standard_normal(width) * 0.5 * scale
    return VFamily(name, "cols_relu_rf", in_dim, int(width),
                   {"cols": cols, "W": W, "b": b, "scale": float(scale), "draw_seed": int(seed)},
                   provenance={"created_by": "VCEN declared-schema R_0", "seed": int(seed)})


def tensor_family(f1: FeatureFamily, f2: FeatureFamily, name: str) -> VFamily:
    return VFamily(name, "tensor", f1.out_dim + f2.out_dim, f1.out_dim * f2.out_dim, {"d1": int(f1.out_dim)},
                   input_schema={"source": "families", "dtype": "float64", "encoder": "raw-x-v1"},
                   dependencies=[f1.family_id, f2.family_id],
                   provenance={"created_by": "VCEN declared-schema R_0 (phi_rf' (x) [e, 1])"})


class VRegistry(FeatureRegistry):
    """RES-G FeatureRegistry whose loader understands VFamily kinds."""

    def admit_initial(self, fam: FeatureFamily, reason: str = "initial registry R_0") -> str:
        self._append(as_vfamily(fam), {"reason": reason, "case": "initial (no history: nothing to backfill)"})
        return fam.family_id

    @staticmethod
    def from_state_dict(sd: dict) -> "VRegistry":
        import json
        r = VRegistry(int(sd["in_dim"]), sd["encoder"])
        r.families = [VFamily.from_state(s) for s in sd["families"]]
        r.retired = json.loads(sd["retired"])
        from ...components.registry import MigrationRecord
        r.migrations = [MigrationRecord(**m) for m in json.loads(sd["migrations"])]
        r.log = json.loads(sd["log"])
        if r.manifest()["manifest_sha256"] != sd["manifest_sha256"]:
            raise RegistryError("registry manifest checksum mismatch: refusing to load")
        return r


# =====================================================================================================================
# R_0 builders
# =====================================================================================================================
def build_registry(schema: Schema, n_slots: int, D_rf: int, D_rf_tensor: int, rf_scale: float, seed: int
                   ) -> tuple[VRegistry, list[list[str]]]:
    """Registry R_0 and the per-slot views (lists of family ids, registry order).

    schema-free (main arm): phi_aff = [x, 1] (RES-G ``affine``) + phi_rf = ReLU RF of all columns (RES-G
    ``relu_rf``); every slot sees both.
    declared (schema-conditional arm): phi_aff / phi_rf over the mechanism block(s); + phi_rf'(x) (x) [e, 1] when an
    ``e`` block is declared; per-slot phi_aff^(j), phi_rf^(j) when slot blocks are declared (slot j sees only its
    own)."""
    d = schema.in_dim
    reg = VRegistry(d)
    views: list[list[str]] = []
    if not schema.declared:
        # provenance without wall-clock time: the state must be a function of (config, seed, data) only
        fa = reg.admit_initial(affine_family(d, name="aff[x]", provenance={"created_by": "VCEN schema-free R_0"}))
        fr = reg.admit_initial(random_family("relu_rf", d, int(D_rf), float(rf_scale), int(seed), name=f"rf{D_rf}[x]",
                                             provenance={"created_by": "VCEN schema-free R_0", "seed": int(seed)}))
        return reg, [[fa, fr] for _ in range(n_slots)]
    if schema.slot_x:
        if len(schema.slot_x) != n_slots:
            raise ValueError(f"layout declares {len(schema.slot_x)} slot blocks, learner has {n_slots} slots")
        for j, (a, b) in enumerate(schema.slot_x):
            cols = list(range(a, b))
            fa = reg.admit_initial(cols_affine_family(cols, d, f"aff[x_{j + 1}]"))
            fr = reg.admit_initial(cols_relu_rf_family(cols, d, int(D_rf), float(rf_scale), int(seed) + 101 * (j + 1),
                                                       f"rf{D_rf}[x_{j + 1}]"))
            views.append([fa, fr])
        return reg, views
    cols = [c for a, b in schema.mech for c in range(a, b)]
    if not cols:
        raise ValueError("declared layout without a mechanism block")
    fa = reg.admit_initial(cols_affine_family(cols, d, "aff[mech]"))
    fr = reg.admit_initial(cols_relu_rf_family(cols, d, int(D_rf), float(rf_scale), int(seed), f"rf{D_rf}[mech]"))
    view = [fa, fr]
    if schema.e is not None:
        ecols = list(range(*schema.e))
        frt = cols_relu_rf_family(cols, d, int(D_rf_tensor), float(rf_scale), int(seed) + 7, f"rf{D_rf_tensor}'[mech]")
        fe = cols_affine_family(ecols, d, "aff[e]")
        reg.admit_initial(frt, "tensor dependency (not in any slot view)")
        reg.admit_initial(fe, "tensor dependency (not in any slot view)")
        ft = reg.admit_initial(tensor_family(frt, fe, f"rf{D_rf_tensor}'(x)[e,1]"))
        view.append(ft)
    return reg, [list(view) for _ in range(n_slots)]


def view_slices(reg: VRegistry, view: list[str]) -> list[slice]:
    out, o = [], 0
    for fid in view:
        w = reg.get(fid).out_dim
        out.append(slice(o, o + w))
        o += w
    return out


def view_features(reg: VRegistry, view: list[str], x: np.ndarray) -> np.ndarray:
    return reg.features(x, [reg.get(f) for f in view])


# =====================================================================================================================
# NIG evidence with per-family priors
# =====================================================================================================================
def lam_vector(slices: list[slice], lam_f: Sequence[float]) -> np.ndarray:
    D = slices[-1].stop if slices else 0
    v = np.empty(D)
    for sl, l in zip(slices, lam_f):
        v[sl] = float(l)
    return v


def factor(S: np.ndarray, lam_vec: np.ndarray, canonical: bool = False):
    """Cholesky of S + diag(lam_vec). Returns ("lapack", (c, lower)) or ("canonical", L). Raises SolverFailure."""
    A = S + np.diag(lam_vec)
    try:
        if canonical:
            return ("canonical", canonical_cholesky(A))
        return ("lapack", sla.cho_factor(A, lower=True, check_finite=True))
    except (np.linalg.LinAlgError, ValueError) as e:
        raise SolverFailure(f"S + Lambda0 not numerically positive definite ({e})") from e


def solve(fac, B: np.ndarray) -> np.ndarray:
    kind, c = fac
    if kind == "canonical":
        return canonical_solve_chol(c, B)
    return np.ascontiguousarray(sla.cho_solve(c, B, check_finite=False))


def logdet(fac) -> float:
    kind, c = fac
    L = c if kind == "canonical" else c[0]
    if kind == "canonical":
        return 2.0 * math.fsum(math.log(float(v)) for v in np.diag(L))
    return 2.0 * float(np.log(np.diag(L)).sum())


def lower(fac) -> np.ndarray:
    kind, c = fac
    if kind == "canonical":
        return c
    return np.tril(c[0])


def quad(fac, Z: np.ndarray) -> np.ndarray:
    """z^T (S + Lambda0)^{-1} z per row (tolerance; uses the factor)."""
    V = sla.solve_triangular(lower(fac), Z.T, lower=True, check_finite=False)
    return (V * V).sum(axis=0)


def nig_post(S, B, syy, sw, lam_vec, a0, b0, canonical=False) -> dict:
    fac = factor(S, lam_vec, canonical)
    W = solve(fac, B)
    an = a0 + 0.5 * sw
    fit = syy - (B * W).sum(axis=0)
    bn = b0 + 0.5 * np.maximum(fit, 0.0)
    return {"fac": fac, "W": W, "a": float(an), "b": bn}


def log_marginal(S, B, syy, sw, lam_vec, a0, b0, canonical=False) -> tuple[float, dict]:
    """Exact NIG log evidence log p(Y | Z) (k outputs sharing the design and Lambda0, independent noise scales):
    sum_o [ 1/2 log|Lambda0| - 1/2 log|Lambda_n| + a0 log b0 - a_n log b_n,o + lgamma(a_n) - lgamma(a0) ]
    - k (sw / 2) log 2 pi  (DESIGN §1.4 V0+; frequency weights)."""
    post = nig_post(S, B, syy, sw, lam_vec, a0, b0, canonical)
    k = B.shape[1]
    an, bn = post["a"], post["b"]
    ld0 = float(np.log(lam_vec).sum())
    val = (k * (0.5 * ld0 - 0.5 * logdet(post["fac"])) + float(np.sum(a0 * math.log(b0) - an * np.log(bn)))
           + k * (float(gammaln(an)) - float(gammaln(a0))) - k * 0.5 * sw * LOG_2PI)
    return float(val), post


def select_prior(S, B, syy, sw, slices, lam_f, a0, b0, canonical=False, grid=PRIOR_GRID, sweeps: int = 3
                 ) -> dict:
    """Exact type-II ML by coordinate ascent over the grid (<= sweeps sweeps over families). Strictly-greater
    acceptance and a fixed visiting order make the result a deterministic function of the statistics."""
    lam_f = [float(l) for l in lam_f]
    n_eval = 0
    try:
        best, _ = log_marginal(S, B, syy, sw, lam_vector(slices, lam_f), a0, b0, canonical)
    except SolverFailure:
        best = -np.inf
    n_eval += 1
    for sw_i in range(int(sweeps)):
        changed = False
        for f in range(len(slices)):
            for g in grid:
                if g == lam_f[f]:
                    continue
                trial = list(lam_f)
                trial[f] = g
                try:
                    v, _ = log_marginal(S, B, syy, sw, lam_vector(slices, trial), a0, b0, canonical)
                except SolverFailure:
                    v = -np.inf
                n_eval += 1
                if v > best:
                    best, lam_f, changed = v, trial, True
        if not changed:
            break
    return {"lam_f": lam_f, "log_marginal": float(best), "n_eval": n_eval}
