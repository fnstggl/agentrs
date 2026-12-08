"""E3: interference of ONE new fact on stored facts, vs memory load N/D and feature overlap.

Checks (PROPOSAL.md T4):
  (a) Sherman-Morrison identity  Delta_i = z_i^T A^{-1} z_n / (1 + z_n^T A^{-1} z_n) * (y_n - f(z_n))  (to fp precision)
  (b) below capacity, |Delta| on stored facts scales like lam / ||z_perp||^2 (null-space limit), ~0 for lam -> 0
  (c) routed blocks: Delta == 0.0 bit-for-bit for every stored fact in another block
  (d) sparse k-of-D features with DISJOINT supports still interfere in exact ridge (A^{-1} is dense)
"""
from __future__ import annotations

import copy

import common  # noqa: F401
import numpy as np
from scipy import linalg as sla
from scipy import stats

from common import save_json
from hdam import DenseExact, RoutedBlockMemory, SparseWTAMemory

IN = 64
RHOS = [0.25, 0.5, 0.75, 0.9, 0.99, 1.0, 1.25, 2.0]


def dense_case(D, lam, seed, M=8):
    r = np.random.default_rng(seed)
    Xn = r.standard_normal((M, IN)); Yn = r.standard_normal((M, 1))
    out = []
    for rho in RHOS:
        N = int(rho * D)
        X = r.standard_normal((N, IN)); Y = r.standard_normal((N, 1))
        L = DenseExact(IN, 1, D, "relu", lam, seed)
        L.observe(X, Y)
        p0 = L.predict(X)
        Z = L.fmap(X)
        A = L.S + lam * np.eye(D)
        fac = sla.cho_factor(A, lower=True)
        Q, Rq = np.linalg.qr(Z.T)                       # basis of span of stored features (D x min(N,D))
        rk = int((np.abs(np.diag(Rq)) > 1e-10 * np.abs(Rq[0, 0])).sum())
        Q = Q[:, :rk]
        recs = []
        for j in range(M):
            L2 = copy.deepcopy(L)
            L2.observe(Xn[j:j + 1], Yn[j:j + 1])
            d = (L2.predict(X) - p0).ravel()
            zn = L.fmap(Xn[j:j + 1]).ravel()
            Az = sla.cho_solve(fac, zn)
            q = zn @ Az
            en = float(Yn[j, 0] - L.predict(Xn[j:j + 1])[0, 0])
            d_sm = (Z @ Az) / (1 + q) * en
            zperp = zn - Q @ (Q.T @ zn)
            nov = float(zperp @ zperp / (zn @ zn))
            cos = (Z @ zn) / (np.linalg.norm(Z, axis=1) * np.linalg.norm(zn))
            recs.append({"rms_delta": float(np.sqrt(np.mean(d ** 2))), "max_delta": float(np.abs(d).max()),
                         "sm_identity_err": float(np.abs(d - d_sm).max()), "novelty": nov,
                         "zperp2": float(zperp @ zperp), "new_residual": abs(en),
                         "spearman_absdelta_abscos": float(stats.spearmanr(np.abs(d), np.abs(cos))[0]),
                         "pred_null_space_scale": lam * abs(en) / max(float(zperp @ zperp), 1e-300)})
        agg = {k: float(np.median([x[k] for x in recs])) for k in recs[0]}
        agg["sm_identity_err"] = float(max(x["sm_identity_err"] for x in recs))
        agg.update({"rho": rho, "N": N, "rank": rk})
        out.append(agg)
        print(f"dense D={D} lam={lam:g} rho={rho} rms={agg['rms_delta']:.2e} max={agg['max_delta']:.2e} "
              f"nov={agg['novelty']:.3e} SMerr={agg['sm_identity_err']:.1e} null-pred={agg['pred_null_space_scale']:.1e} "
              f"rho_s(|d|,|cos|)={agg['spearman_absdelta_abscos']:.2f}", flush=True)
    return out


def routed_case(seed, D=1024, b=64, rho=0.75, M=8):
    r = np.random.default_rng(seed)
    N = int(rho * D)
    X = r.standard_normal((N, IN)); Y = r.standard_normal((N, 1))
    L = RoutedBlockMemory(IN, 1, int(np.log2(D // b)), b, "relu", 1e-6, seed)
    L.observe(X, Y)
    p0 = L.predict(X)
    res = []
    for j in range(M):
        xn, yn = r.standard_normal((1, IN)), r.standard_normal((1, 1))
        L2 = copy.deepcopy(L)
        L2.observe(xn, yn)
        p1 = L2.predict(X)
        other = L.interference_free_mask(X, xn)
        bit_eq = (p1.view(np.int64) == p0.view(np.int64)).ravel()
        res.append({"frac_other_block": float(other.mean()), "other_block_bit_identical": bool(bit_eq[other].all()),
                    "same_block_rms_delta": float(np.sqrt(np.mean((p1 - p0).ravel()[~other] ** 2))) if (~other).any() else 0.0})
    print("routed", res[0], flush=True)
    return res


def wta_case(seed, D=1024, k=16, rho=0.5, M=8):
    r = np.random.default_rng(seed)
    N = int(rho * D)
    X = r.standard_normal((N, IN)); Y = r.standard_normal((N, 1))
    L = SparseWTAMemory(IN, 1, D, k, 1e-3, seed, exact=True)
    L.observe(X, Y)
    p0 = L.predict(X)
    Zs = L.feat(X)
    res = []
    for j in range(M):
        xn, yn = r.standard_normal((1, IN)), r.standard_normal((1, 1))
        L2 = copy.deepcopy(L)
        L2.observe(xn, yn)
        d = np.abs(L2.predict(X) - p0).ravel()
        zn = L.feat(xn)
        overlap = np.asarray((Zs != 0).astype(np.int32) @ (zn != 0).astype(np.int32).T.toarray()).ravel()
        dis = overlap == 0
        res.append({"frac_disjoint": float(dis.mean()),
                    "disjoint_frac_exact_zero": float((d[dis] == 0).mean()),
                    "disjoint_rms_delta": float(np.sqrt(np.mean(d[dis] ** 2))),
                    "overlap_rms_delta": float(np.sqrt(np.mean(d[~dis] ** 2))) if (~dis).any() else 0.0,
                    "spearman_delta_overlap": float(stats.spearmanr(d, overlap)[0])})
    print("wta", res[0], flush=True)
    return res


def main():
    out = {"dense": [], "routed": [], "wta": []}
    for seed in range(3):
        for lam in (1e-6, 1e-3, 1e-1):
            out["dense"].append({"seed": seed, "D": 1024, "lam": lam, "curve": dense_case(1024, lam, seed)})
            save_json("E3_interference.json", out)
        out["routed"].append({"seed": seed, "res": routed_case(seed)})
        out["wta"].append({"seed": seed, "res": wta_case(seed)})
        save_json("E3_interference.json", out)


if __name__ == "__main__":
    main()
