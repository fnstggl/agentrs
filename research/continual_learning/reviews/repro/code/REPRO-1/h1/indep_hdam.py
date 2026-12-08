#!/usr/bin/env python
"""REPRO-1 INDEPENDENT checks of the H1 (HDAM) claims (DIRECTIVE Part 5 §33 item 9).

Written from proposals/H1/PROPOSAL.md §2-3 (T1 sufficient statistic, T2 storage, T3 capacity / saturation law,
T4 Sherman-Morrison interference, T7 routed bit-exact protection); does not import proposals/H1/proto.
Own feature maps (dense ReLU random features; sign-LSH router over fixed random hyperplanes + per-block ReLU features),
own learners (primal (S, B) + Cholesky, dual Gram form, routed per-block statistics), and an independent joint
reference: least squares on the augmented system [Z; sqrt(lam) I] W = [Y; 0] by numpy lstsq (SVD), never forming S.

Parts:  exact   — T1: primal / dual / routed vs joint reference; reversed order, per-sample vs per-task chunks
        cap     — T3: random facts, N/D in {0.5,...,2}: mean e vs (1-D/N)_+, frac(e<=1e-2) vs P(|g|<=sqrt(.01 N/(N-D))),
                  rank Z, eps-capacity; routed b=64/256 eps-capacity vs balls-in-bins
        inter   — T4: interference of one new fact vs N/D (lam 1e-6), Sherman-Morrison identity check
        span    — T2: K = dim span{z z^T} at D = 24 (dense, routed)
        protect — T7: routed D = 65,536 protected blocks, stream 200,000 new facts, bitwise rechecks + checksums;
                  untouched cells under an unprotected shifted task
        storage — T2/E1 storage arithmetic and measured routed state bytes
Usage: PYTHONPATH=src taskset -c 98 python reviews/repro/code/REPRO-1/h1/indep_hdam.py <part> [--seeds ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out", "h1_indep")


class DenseRelu:
    def __init__(self, d, D, seed):
        r = np.random.default_rng([seed, 31])
        self.G = r.standard_normal((d, D)) / np.sqrt(d); self.c = r.uniform(-1, 1, D)

    def __call__(self, X):
        return np.maximum(X @ self.G + self.c, 0.0)


class Router:
    def __init__(self, d, bits, seed):
        self.H = np.random.default_rng([seed, 77]).standard_normal((d, bits)); self.w = 2 ** np.arange(bits)

    def __call__(self, X):
        return ((X @ self.H > 0).astype(np.int64) @ self.w)


def chol_solve(S, B, lam):
    c = sla.cho_factor(S + lam * np.eye(len(S)), lower=True, check_finite=False)
    return sla.cho_solve(c, B, check_finite=False)


class Primal:
    def __init__(self, phi, D, m, lam):
        self.phi, self.lam = phi, lam; self.S = np.zeros((D, D)); self.B = np.zeros((D, m))

    def observe(self, X, Y):
        Z = self.phi(X); self.S += Z.T @ Z; self.B += Z.T @ Y

    def predict(self, X):
        return self.phi(X) @ chol_solve(self.S, self.B, self.lam)


class Dual:
    def __init__(self, phi, lam):
        self.phi, self.lam = phi, lam; self.X = []; self.Y = []

    def observe(self, X, Y):
        self.X.append(X); self.Y.append(Y)

    def predict(self, Xq):
        Z = self.phi(np.vstack(self.X)); Y = np.vstack(self.Y)
        a = chol_solve(Z @ Z.T, Y, self.lam)
        return self.phi(Xq) @ (Z.T @ a)


class Routed:
    """z = e_{r(x)} (x) phi_b(x); per-block statistics; protected blocks reject writes."""

    def __init__(self, d, bits, b, m, lam, seed):
        self.r, self.phi = Router(d, bits, seed), DenseRelu(d, b, seed + 1)
        self.nb, self.b, self.lam = 2 ** bits, b, lam
        self.S = np.zeros((self.nb, b, b)); self.B = np.zeros((self.nb, b, m))
        self.protected = np.zeros(self.nb, bool); self.rejected = 0

    def observe(self, X, Y):
        r = self.r(X); Z = self.phi(X)
        for j in np.unique(r):
            if self.protected[j]:
                self.rejected += int(np.sum(r == j)); continue
            s = r == j
            self.S[j] += Z[s].T @ Z[s]; self.B[j] += Z[s].T @ Y[s]

    def predict(self, X):
        r = self.r(X); Z = self.phi(X)
        out = np.zeros((len(X), self.B.shape[2]))
        for j in np.unique(r):
            s = r == j
            out[s] = Z[s] @ chol_solve(self.S[j], self.B[j], self.lam)
        return out

    def full_features(self, X):
        r = self.r(X); Zl = self.phi(X)
        Z = np.zeros((len(X), self.nb * self.b))
        for i in range(len(X)):
            Z[i, r[i] * self.b:(r[i] + 1) * self.b] = Zl[i]
        return Z

    def checksum(self, blocks):
        h = hashlib.sha256()
        for j in blocks:
            h.update(self.S[j].tobytes()); h.update(self.B[j].tobytes())
        return h.hexdigest()


def joint_ref(Z, Y, Zq, lam):
    A = np.vstack([Z, np.sqrt(lam) * np.eye(Z.shape[1])])
    W = np.linalg.lstsq(A, np.vstack([Y, np.zeros((Z.shape[1], Y.shape[1]))]), rcond=None)[0]
    return Zq @ W


def task_stream(seed, T=12, n=48, d=8, m=2):
    r = np.random.default_rng([seed, 3])
    M = [r.standard_normal((d, m)) for _ in range(3)]
    tasks = []
    for t in range(T):
        X = r.standard_normal((n, d)) + r.standard_normal(d)
        Y = np.tanh(X @ M[t % 3]) + 0.3 * np.sin(X[:, :m])
        tasks.append((X, Y))
    return tasks


def part_exact(seeds):
    rows = []
    for seed in seeds:
        tasks = task_stream(seed)
        X = np.vstack([t[0] for t in tasks]); Y = np.vstack([t[1] for t in tasks])
        Xq = np.random.default_rng([seed, 9]).standard_normal((200, X.shape[1])) + X.mean(0)
        for lam in (1e-2, 1e-3):
            D = 256
            phi = DenseRelu(X.shape[1], D, seed)
            ref = joint_ref(phi(X), Y, phi(Xq), lam)
            scale = float(np.max(np.abs(ref)))
            for name, mk in (("primal", lambda: Primal(phi, D, 2, lam)), ("dual", lambda: Dual(phi, lam)),
                             ("routed_B8_b32", lambda: Routed(X.shape[1], 3, 32, 2, lam, seed))):
                L = mk()
                for Xt, Yt in tasks:
                    L.observe(Xt, Yt)
                p = L.predict(Xq)
                if name.startswith("routed"):
                    refx = joint_ref(L.full_features(X), Y, L.full_features(Xq), lam)
                else:
                    refx = ref
                L2 = mk()
                for Xt, Yt in reversed(tasks):                    # reversed task order, one sample at a time
                    for i in range(len(Xt)):
                        L2.observe(Xt[i:i + 1], Yt[i:i + 1])
                p2 = L2.predict(Xq)
                rows.append({"seed": seed, "lam": lam, "learner": name, "pred_scale": scale,
                             "max_abs_diff_vs_joint": float(np.max(np.abs(p - refx))),
                             "max_abs_diff_reversed_per_sample": float(np.max(np.abs(p2 - p))),
                             "bitwise_equal_reversed": bool(np.array_equal(p, p2))})
                print(rows[-1], flush=True)
    return rows


def part_cap(seeds, d=64):
    rows = []
    for seed in seeds:
        r = np.random.default_rng([seed, 11])
        for D in (256, 1024):
            phi = DenseRelu(d, D, seed)
            Nmax = 2 * D
            X = r.standard_normal((Nmax, d)); Y = r.standard_normal((Nmax, 1))
            Zall = phi(X)
            for rho in (0.5, 0.9, 1.0, 1.1, 1.25, 2.0):
                N = int(round(rho * D))
                Z, Yn = Zall[:N], Y[:N]
                S = Z.T @ Z
                lam = 1e-6
                W = chol_solve(S, Z.T @ Yn, lam)
                e = ((Z @ W - Yn) ** 2).ravel() / float(np.var(Y))
                rk = int(np.linalg.matrix_rank(Z))
                pred_mean = max(0.0, 1 - D / N)
                pred_frac = math.erf(math.sqrt(0.01 * N / (N - D)) / math.sqrt(2)) if N > D else 1.0
                rows.append({"seed": seed, "kind": "dense", "D": D, "rho": rho, "N": N, "rank": rk,
                             "mean_e": float(e.mean()), "pred_mean_e": pred_mean,
                             "frac_e_le_1e-2": float(np.mean(e <= 1e-2)), "pred_frac": pred_frac,
                             "max_e": float(e.max())})
                print(rows[-1], flush=True)
        # routed: eps-capacity (largest rho on a grid with >= 99% of facts e <= 1e-2)
        for bits, b in ((4, 64), (2, 256)):
            D = (2 ** bits) * b
            Xr = r.standard_normal((2 * D, d)); Yr = r.standard_normal((2 * D, 1))
            cap = 0.0
            for rho in (0.25, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0):
                N = int(rho * D)
                L = Routed(d, bits, b, 1, 1e-6, seed)
                L.observe(Xr[:N], Yr[:N])
                e = ((L.predict(Xr[:N]) - Yr[:N]) ** 2).ravel() / float(np.var(Yr))
                if np.mean(e <= 1e-2) >= 0.99:
                    cap = rho
            # Poisson balls-in-bins prediction: largest rho with E[overflow facts]/N <= 1%
            nb = 2 ** bits
            pred = 0.0
            for rho in np.arange(0.30, 1.001, 0.01):
                lamp = rho * b
                k = np.arange(0, int(lamp + 20 * np.sqrt(lamp) + 50))
                pk = np.exp(-lamp + k * np.log(lamp) - np.array([math.lgamma(x + 1) for x in k]))
                frac_in_overflowing = float(np.sum(pk * k * (k > b))) / lamp   # size-biased: facts in blocks with load > b
                if frac_in_overflowing <= 0.01:
                    pred = float(rho)
            rows.append({"seed": seed, "kind": "routed", "D": D, "b": b, "eps_capacity_grid": cap,
                         "balls_in_bins_pred_99pct_in_nonoverflowing": pred})
            print(rows[-1], flush=True)
    return rows


def part_inter(seeds, d=64, D=1024):
    rows = []
    for seed in seeds:
        r = np.random.default_rng([seed, 13])
        phi = DenseRelu(d, D, seed)
        X = r.standard_normal((2 * D + 8, d)); Y = r.standard_normal((2 * D + 8, 1))
        Z = phi(X)
        for lam in (1e-6, 1e-3):
            for rho in (0.25, 0.5, 0.9, 0.99, 1.0, 1.25, 2.0):
                N = int(rho * D)
                Zo, Yo = Z[:N], Y[:N]
                S = Zo.T @ Zo; B = Zo.T @ Yo
                W0 = chol_solve(S, B, lam)
                deltas, sm_err = [], []
                for k in range(4):
                    zn, yn = Z[2 * D + k:2 * D + k + 1], Y[2 * D + k:2 * D + k + 1]
                    W1 = chol_solve(S + zn.T @ zn, B + zn.T @ yn, lam)
                    dlt = Zo @ (W1 - W0)
                    Ainv_zn = chol_solve(S, zn.T, lam)
                    q = (zn @ Ainv_zn).item()
                    pred = (Zo @ Ainv_zn) / (1 + q) * (yn - zn @ W0).item()
                    deltas.append(float(np.sqrt(np.mean(dlt ** 2))))
                    sm_err.append(float(np.max(np.abs(dlt - pred))))
                rows.append({"seed": seed, "lam": lam, "N_over_D": rho, "rms_delta_median": float(np.median(deltas)),
                             "sherman_morrison_max_err": max(sm_err)})
                print(rows[-1], flush=True)
    return rows


def part_span(seeds):
    rows = []
    for seed in seeds:
        r = np.random.default_rng([seed, 17])
        X = r.standard_normal((2000, 6))
        D = 24
        Zd = DenseRelu(6, D, seed)(X)
        Rt = Routed(6, 2, 6, 1, 1.0, seed)
        Zr = Rt.full_features(X)
        iu = np.triu_indices(D)
        for name, Z in (("dense_relu", Zd), ("routed_B4_b6", Zr)):
            M = np.array([np.outer(z, z)[iu] for z in Z])
            s = np.linalg.svd(M, compute_uv=False)
            K = int(np.sum(s > s[0] * 1e-10))
            rows.append({"seed": seed, "features": name, "K": K, "D(D+1)/2": D * (D + 1) // 2, "Bb(b+1)/2": 4 * 6 * 7 // 2})
            print(rows[-1], flush=True)
    return rows


def part_protect(seeds, d=64, n_store=20000, n_stream=200_000, chunk=10000):
    rows = []
    for seed in seeds:
        r = np.random.default_rng([seed, 19])
        L = Routed(d, 8, 256, 1, 1e-3, seed)                     # D = 256 * 256 = 65,536
        X = r.standard_normal((n_store, d)); Y = r.standard_normal((n_store, 1))
        L.observe(X, Y)
        rr = L.r(X)
        prot_blocks = np.unique(rr)[:32]
        L.protected[prot_blocks] = True
        sel = np.isin(rr, prot_blocks)
        Xp = X[sel]
        ref = L.predict(Xp).copy()
        ref_single = np.vstack([L.predict(Xp[i:i + 1]) for i in range(0, len(Xp), 50)])
        ck0 = L.checksum(prot_blocks)
        n_cmp = n_mis = n_ck = 0
        t0 = time.time()
        for c in range(n_stream // chunk):
            L.observe(r.standard_normal((chunk, d)), r.standard_normal((chunk, 1)))
            p = L.predict(Xp)
            n_cmp += p.size; n_mis += int(np.sum(p.view(np.int64) != ref.view(np.int64)))
            n_ck += int(L.checksum(prot_blocks) != ck0)
        single_now = np.vstack([L.predict(Xp[i:i + 1]) for i in range(0, len(Xp), 50)])
        batch_vs_single = bool(np.array_equal(ref[::50], ref_single))
        rec = {"seed": seed, "D": L.nb * L.b, "protected_facts": int(len(Xp)), "protected_blocks": int(len(prot_blocks)),
               "streamed": n_stream, "rejected": L.rejected, "bit_comparisons": n_cmp, "mismatches": n_mis,
               "checksum_mismatches": n_ck, "single_query_bit_identical": bool(np.array_equal(single_now, ref_single)),
               "batch_vs_single_identical": batch_vs_single, "wall_s": time.time() - t0}
        # part B: no protection, structured shift into 1/4 of the cells (router bits 0 and 1 set)
        L2 = Routed(d, 8, 256, 1, 1e-3, seed)
        L2.observe(X, Y)
        p0 = L2.predict(X)
        Xn = r.standard_normal((40000, d)); rn = L2.r(Xn)
        keep = (rn & 3) == 3
        L2.observe(Xn[keep][:5000], r.standard_normal((min(5000, int(keep.sum())), 1)))
        p1 = L2.predict(X)
        untouched = (rr & 3) != 3
        rec.update({"B_frac_old_in_untouched": float(untouched.mean()),
                    "B_untouched_all_bit_identical": bool(np.array_equal(p1[untouched].view(np.int64), p0[untouched].view(np.int64))),
                    "B_touched_frac_changed": float(np.mean(p1[~untouched] != p0[~untouched]))})
        rows.append(rec)
        print(rec, flush=True)
    return rows


def part_storage(seeds):
    GB = 1e9
    out = {"dense_S_bytes_GB": {D: D * D * 8 / GB for D in (4096, 16384, 65536)},
           "dense_S_plus_B_m10_GB": {D: (D * D + 10 * D) * 8 / GB for D in (4096, 16384, 65536)},
           "routed_b256_full_blocks_plus_B_m10_GB": {D: (D * 256 + 10 * D) * 8 / GB for D in (65536, 262144)},
           "routed_packed_numbers_D(b+1)/2": {D: D * 257 // 2 for D in (65536, 262144)},
           "arrow_D65536_b256_g1024_GB": (65536 * 256 + 1024 * 1024 + 256 * 256 * 1024 + 10 * (65536 + 1024)) * 8 / GB}
    L = Routed(64, 8, 256, 10, 1e-3, 0)
    out["measured_routed_D65536_m10_state_GB"] = (L.S.nbytes + L.B.nbytes) / GB
    print(out)
    return out


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(HERE, *[".."] * 4, "src"))
    from clr.verify import numerical_env
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["exact", "cap", "inter", "span", "protect", "storage"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 1001])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    res = {"exact": part_exact, "cap": part_cap, "inter": part_inter, "span": part_span, "protect": part_protect,
           "storage": part_storage}[a.part](a.seeds)
    payload = {"part": a.part, "seeds": a.seeds, "wall_s": time.time() - t0, "env": numerical_env(), "result": res}
    tmp = os.path.join(OUT, f"{a.part}.json.tmp")
    json.dump(payload, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, os.path.join(OUT, f"{a.part}.json"))
    print("DONE", time.time() - t0)
