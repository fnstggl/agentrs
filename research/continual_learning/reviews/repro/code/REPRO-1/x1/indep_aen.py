#!/usr/bin/env python
"""REPRO-1 INDEPENDENT check of X1 additive-evidence exactness (DIRECTIVE Part 5 §33 item 4).

Mathematics (proposals/X1/PROPOSAL.md §2-3, G1-G3, Prop. 2-3): with an immutable, lazily materialised sparse feature
ledger phi, the persistent state is the additive evidence A = sum phi phi^T, b = sum phi y; the predictor
w = (A + lam I)^-1 b equals joint ridge on all data with the current ledger (G1), is independent of presentation order
(G2: A, b are sums), and is a deterministic function of the persisted state (G3). A family admitted later is exact iff
its rows/columns of A, b are back-filled over the logged history (log mode), or it is silent on the past; zero-padding
a family that is active on the past is not exact (Prop. 3, F5).

Independent code path (does not import proposals/X1/proto): own stream (d = 4, recurring regions), own tile and
multilinear-hat codes with a content-addressed lazy registry, evidence kept as a dense float64 matrix grown by
zero-padding, solve by dense Cholesky (builder: sparse matrix + Jacobi-CG); the joint reference is built by a different
path: the full design matrix Phi of all data with the final ledger, solved by an SVD-based ridge formula
w = V diag(s/(s^2+lam)) U^T y (never forms A). Also: bitwise analysis (tile evidence A holds integer counts, so it is
exactly order-invariant; b and hat evidence are floating sums, so order changes their last bits), compensated
summation (math.fsum per entry) as a remedy, and a fresh-process restart.

Usage: PYTHONPATH=src taskset -c 98 python reviews/repro/code/REPRO-1/x1/indep_aen.py --seeds 0 1 2 1001
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out", "x1_indep")


class Family:
    """Immutable feature family: tile (one-hot cell) or hat (multilinear corners) codes on a linear view x -> x P."""

    def __init__(self, name, P, widths, n_tilings, seed, kind="tile"):
        rng = np.random.default_rng([seed, 4711])
        self.name, self.P, self.widths, self.kind = name, np.asarray(P, float), list(widths), kind
        self.offsets = [[rng.uniform(0, w, self.P.shape[1]) for _ in range(n_tilings)] for w in self.widths]

    def codes(self, x):
        """List of (key, value) for one input."""
        z = x @ self.P
        out = []
        for li, w in enumerate(self.widths):
            for ti, o in enumerate(self.offsets[li]):
                g = (z + o) / w
                c = np.floor(g).astype(np.int64)
                if self.kind == "tile":
                    out.append(((self.name, li, ti, tuple(c.tolist())), 1.0))
                else:
                    f = g - c
                    r = len(c)
                    for corner in range(2 ** r):
                        bitsv = [(corner >> j) & 1 for j in range(r)]
                        val = 1.0
                        for j, bj in enumerate(bitsv):
                            val *= f[j] if bj else (1.0 - f[j])
                        out.append(((self.name, li, ti, tuple((c + np.array(bitsv)).tolist())), val))
        return out


class AEN:
    def __init__(self, families, lam=1.0, keep_log=False, fsum=False):
        self.fams = list(families)
        self.lam = lam
        self.reg: dict = {("bias",): 0}
        self.A = np.zeros((1, 1)); self.b = np.zeros(1)
        self.keep_log, self.log = keep_log, []
        self.fsum = fsum
        self.terms_A: dict = {}; self.terms_b: dict = {}     # compensated-summation mode: exact partial sums

    def _grow(self, k):
        n = self.A.shape[0]
        self.A = np.pad(self.A, ((0, k), (0, k))); self.b = np.pad(self.b, (0, k))
        return n

    def phi(self, x, grow=True, fams=None):
        idx, val = [0], [1.0]
        for F in (fams or self.fams):
            for key, v in F.codes(x):
                if key not in self.reg:
                    if not grow:
                        continue
                    self.reg[key] = self._grow(1)
                idx.append(self.reg[key]); val.append(v)
        return np.array(idx), np.array(val)

    def observe(self, X, Y):
        for x, y in zip(X, Y):
            i, v = self.phi(x)
            if self.fsum:
                for a, va in zip(i, v):
                    self.terms_b.setdefault(a, []).append(va * y)
                    for c, vc in zip(i, v):
                        self.terms_A.setdefault((a, c), []).append(va * vc)
            else:
                self.A[np.ix_(i, i)] += np.outer(v, v)
                self.b[i] += v * y
            if self.keep_log:
                self.log.append((x, y))

    def finalize_fsum(self):
        for (a, c), t in self.terms_A.items():
            self.A[a, c] = math.fsum(t)
        for a, t in self.terms_b.items():
            self.b[a] = math.fsum(t)

    def weights(self):
        n = self.A.shape[0]
        c, low = sla.cho_factor(self.A + self.lam * np.eye(n), lower=True, check_finite=False)
        return sla.cho_solve((c, low), self.b, check_finite=False)

    def predict(self, X, w=None):
        w = self.weights() if w is None else w
        out = []
        for x in X:
            i, v = self.phi(x, grow=False)
            out.append(float(np.dot(v, w[i])))
        return np.array(out)

    def admit(self, F, mode):
        """Add an immutable family. log: back-fill its rows/cols over the logged history; zero: zero-padding."""
        self.fams.append(F)
        if mode == "log":
            for x, y in self.log:
                i_old, v_old = self.phi(x, grow=False, fams=self.fams[:-1])
                i_new, v_new = self.phi(x, grow=True, fams=[F])
                i_new, v_new = i_new[1:], v_new[1:]              # drop the bias (already counted)
                self.A[np.ix_(i_new, i_new)] += np.outer(v_new, v_new)
                self.A[np.ix_(i_old, i_new)] += np.outer(v_old, v_new)
                self.A[np.ix_(i_new, i_old)] += np.outer(v_new, v_old)
                self.b[i_new] += v_new * y


def joint_reference(model, X, Y, Xte):
    """Independent path: design matrix Phi of all data with the model's final ledger, SVD ridge (never forms A)."""
    n = len(model.reg)
    Phi = np.zeros((len(X), n))
    for r, x in enumerate(X):
        i, v = model.phi(x, grow=False)
        np.add.at(Phi[r], i, v)
    U, s, Vt = np.linalg.svd(Phi, full_matrices=False)
    w = Vt.T @ ((s / (s * s + model.lam)) * (U.T @ Y))
    return model.predict(Xte, w), w


def stream(seed, T=100, n=50, d=3, n_regions=20, late_region=False):
    """Recurring regions in [0,1]^d; target smooth nonlinear f. late_region: tasks >= T/2 may also visit a region
    in x0 > 1.3 never visited before (to test silent admission)."""
    rng = np.random.default_rng([seed, 123])
    C = rng.uniform(0.15, 0.85, (n_regions, d))
    a = rng.standard_normal((3, d))

    def f(X):
        return np.sin(X @ a[0] * 2) + 0.5 * np.cos(X @ a[1] * 3) + 0.3 * (X @ a[2]) ** 2

    tasks = []
    for t in range(T):
        c = C[rng.integers(n_regions)]
        X = c + 0.12 * rng.standard_normal((n, d))
        if late_region and t >= T // 2 and t % 2 == 0:
            X[:, 0] = 1.4 + 0.05 * rng.standard_normal(n)
        tasks.append((X, f(X) + 0.05 * rng.standard_normal(n), c + 0.12 * rng.standard_normal((40, d))))
    return tasks


def run(seed, kind, lam=1.0):
    out = {"seed": seed, "kind": kind}
    tasks = stream(seed)
    d = 3
    F0 = lambda: Family("base", np.eye(d), [0.5, 0.25], 3, seed, kind)          # noqa: E731
    X = np.vstack([t[0] for t in tasks]); Y = np.concatenate([t[1] for t in tasks])
    Xte = np.vstack([t[2] for t in tasks])
    # G1: incremental evidence = joint ridge (independent SVD path)
    m = AEN([F0()], lam, keep_log=True)
    for Xt, Yt, _ in tasks:
        m.observe(Xt, Yt)
    w = m.weights()
    p_inc = m.predict(Xte, w)
    p_ref, w_ref = joint_reference(m, X, Y, Xte)
    out["D"] = len(m.reg)
    out["G1_max_abs_diff"] = float(np.max(np.abs(p_inc - p_ref)))
    out["pred_scale"] = float(np.max(np.abs(p_ref)))
    out["G1_w_rel_diff"] = float(np.linalg.norm(w - w_ref) / np.linalg.norm(w_ref))
    # G2: order invariance (tasks permuted, and samples within tasks reversed)
    perm = np.random.default_rng([seed, 5]).permutation(len(tasks))
    m2 = AEN([F0()], lam)
    for i in perm:
        m2.observe(tasks[i][0][::-1], tasks[i][1][::-1])
    # align registries (different materialisation order): map m2 indices onto m's
    idx = np.array([m2.reg[k] for k in m.reg])
    A2, b2 = m2.A[np.ix_(idx, idx)], m2.b[idx]
    out["G2_A_bitwise_equal"] = bool(np.array_equal(A2, m.A))
    out["G2_A_max_abs_diff"] = float(np.max(np.abs(A2 - m.A)))
    out["G2_b_bitwise_equal"] = bool(np.array_equal(b2, m.b))
    out["G2_b_max_abs_diff"] = float(np.max(np.abs(b2 - m.b)))
    p_perm = m2.predict(Xte)
    out["G2_pred_max_abs_diff"] = float(np.max(np.abs(p_perm - p_inc)))
    out["G2_pred_bitwise_equal"] = bool(np.array_equal(p_perm, p_inc))
    # remedy: compensated summation (math.fsum per entry) in both orders -> bitwise order invariance
    if True:
        mf = AEN([F0()], lam, fsum=True)
        for Xt, Yt, _ in tasks:
            mf.observe(Xt, Yt)
        mf.finalize_fsum()
        mf2 = AEN([F0()], lam, fsum=True)
        for i in perm:
            mf2.observe(tasks[i][0][::-1], tasks[i][1][::-1])
        mf2.finalize_fsum()
        idx = np.array([mf2.reg[k] for k in mf.reg])
        out["fsum_A_bitwise_equal"] = bool(np.array_equal(mf2.A[np.ix_(idx, idx)], mf.A))
        out["fsum_b_bitwise_equal"] = bool(np.array_equal(mf2.b[idx], mf.b))
    # G3: restart in a fresh process (evidence + registry persisted; weights re-derived cold)
    os.makedirs(OUT, exist_ok=True)
    st = os.path.join(OUT, f"state_{kind}_s{seed}.npz")
    keys = list(m.reg.keys())
    np.savez(st, A=m.A, b=m.b, lam=lam, Xte=Xte, pred=p_inc)
    code = ("import numpy as np, scipy.linalg as sla, sys, json;"
            "z=np.load(sys.argv[1]);n=z['A'].shape[0];"
            "c=sla.cho_factor(z['A']+float(z['lam'])*np.eye(n),lower=True,check_finite=False);"
            "w=sla.cho_solve(c,z['b'],check_finite=False);np.save(sys.argv[2],w)")
    wp = os.path.join(OUT, f"w_{kind}_s{seed}.npy")
    subprocess.run([sys.executable, "-c", code, st, wp], check=True, env={**os.environ})
    w_fresh = np.load(wp)
    out["G3_w_bitwise_equal"] = bool(np.array_equal(w_fresh, w))
    out["G3_pred_max_abs_diff"] = float(np.max(np.abs(m.predict(Xte, w_fresh) - p_inc)))
    os.remove(st); os.remove(wp)
    # admission: a second family on a random 2-d view, admitted at task 50 in log / zero mode, vs a model that had
    # the family from the start (same final ledger, all data)
    P2 = np.linalg.qr(np.random.default_rng([seed, 8]).standard_normal((d, 2)))[0]
    F1 = lambda: Family("view", P2, [0.2], 2, seed + 1, kind)                     # noqa: E731
    for mode in ("log", "zero"):
        ma = AEN([F0()], lam, keep_log=True)
        for t, (Xt, Yt, _) in enumerate(tasks):
            if t == 50:
                ma.admit(F1(), mode)
            ma.observe(Xt, Yt)
        mb = AEN([F0(), F1()], lam)
        for Xt, Yt, _ in tasks:
            mb.observe(Xt, Yt)
        common = [k for k in mb.reg if k in ma.reg]
        ia = np.array([ma.reg[k] for k in common]); ib = np.array([mb.reg[k] for k in common])
        pa, pb = ma.predict(Xte), mb.predict(Xte)
        out[f"admit_{mode}_pred_max_abs_diff_vs_from_start"] = float(np.max(np.abs(pa - pb)))
        out[f"admit_{mode}_keys_missing_vs_from_start"] = len(mb.reg) - len(common)
        out[f"admit_{mode}_A_max_abs_diff_common_keys"] = float(np.max(np.abs(ma.A[np.ix_(ia, ia)] - mb.A[np.ix_(ib, ib)])))
        pj, _ = joint_reference(ma, X, Y, Xte)
        out[f"admit_{mode}_pred_max_abs_diff_vs_joint_svd"] = float(np.max(np.abs(pa - pj)))
    # silent admission: family on a view that is active only in a region first visited after the admission
    tasks2 = stream(seed, late_region=True)
    X2 = np.vstack([t[0] for t in tasks2]); Y2 = np.concatenate([t[1] for t in tasks2])
    Xte2 = np.vstack([t[2] for t in tasks2] + [t[0][:5] for t in tasks2[50:]])

    class Gated(Family):
        def codes(self, x):
            return super().codes(x) if x[0] > 1.3 else []
    Fs = lambda: Gated("late", np.eye(d)[:, :2], [0.1], 2, seed + 2, kind)        # noqa: E731
    ma = AEN([F0()], lam, keep_log=True)
    for t, (Xt, Yt, _) in enumerate(tasks2):
        if t == 50:
            ma.admit(Fs(), "zero")
        ma.observe(Xt, Yt)
    mb = AEN([F0(), Fs()], lam)
    for Xt, Yt, _ in tasks2:
        mb.observe(Xt, Yt)
    out["admit_silent_zero_pred_max_abs_diff_vs_from_start"] = float(np.max(np.abs(ma.predict(Xte2) - mb.predict(Xte2))))
    out["admit_silent_family_active_on_past"] = int(sum(len(Fs().codes(x)) > 0 for x in np.vstack([t[0] for t in tasks2[:50]])))
    return out


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(HERE, *[".."] * 4, "src"))
    from clr.verify import numerical_env
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 1001])
    a = ap.parse_args()
    t0 = time.time()
    rows = []
    for seed in a.seeds:
        for kind in ("tile", "hat"):
            r = run(seed, kind)
            rows.append(r)
            print(json.dumps(r), flush=True)
    os.makedirs(OUT, exist_ok=True)
    payload = {"seeds": a.seeds, "wall_s": time.time() - t0, "env": numerical_env(), "result": rows}
    tmp = os.path.join(OUT, "aen.json.tmp")
    json.dump(payload, open(tmp, "w"), indent=1)
    os.replace(tmp, os.path.join(OUT, "aen.json"))
    print("DONE", time.time() - t0)
