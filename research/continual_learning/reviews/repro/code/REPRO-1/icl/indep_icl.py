#!/usr/bin/env python
"""REPRO-1 INDEPENDENT implementation of the ICL checks (DIRECTIVE Part 5 §33 item 1).

Written from the mathematics of Peng, Giampouras & Vidal (ICML 2023) §3.1.2 (continual linear regression, Prop. 5,
Eqs. 7-8) and §3.2.2 (continual matrix factorisation), as summarised in results/icl/REPORT.md and theory/ICL/.
It does NOT import src/clr/icl and does not copy its code. Differences from the builder's code path on purpose:
  * own data generators (orthonormal bases from an SVD of a Gaussian matrix, not QR; own RNG layout);
  * null-space form uses the explicit full-SVD null basis (builder default: implicit Householder complement);
  * span form uses a column-pivoted QR (rank-revealing) + least-squares coefficient fit (builder: thin SVD + S^-1 V^T);
  * joint reference = exact ground truth E E^T w* (projection of the generating weights on the input subspace) when the
    stacked data span E, cross-checked with an SVD pseudo-inverse of the stacked data;
  * own rank rules: 'np'  = numpy matrix_rank default on the PROJECTED matrix (s > s_max(Xbar) max(m,q) eps),
                    'ref' = machine threshold relative to the UNPROJECTED task data (s > max(m,q) eps ||X_t||),
                    'sqrt' = conservative s > sqrt(eps) ||X_t|| (a threshold of my own choice, not the builder's
                             drift-aware rule).
Usage (from research root):
  PYTHONPATH=src taskset -c 98 python reviews/repro/code/REPRO-1/icl/indep_icl.py {clr,growth,drift,cmf} --seeds 0 1 2 1001 1002 1003
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.linalg as sla

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "icl_indep")


def orth_svd(rng, n, k):
    U, _, _ = np.linalg.svd(rng.standard_normal((n, k)), full_matrices=False)
    return U


def gen_clr(seed, T, n, r, k=1, m=4, cond=1.0, late=False, task_rank=2):
    rng = np.random.default_rng([seed, 777])
    E = orth_svd(rng, n, r)
    spec = np.logspace(0.0, -np.log10(cond), r) if cond > 1 else np.ones(r)
    W = rng.standard_normal((n, k))
    tasks, avail = [], []
    for t in range(T):
        ra = int(min(r, max(task_rank, np.ceil(r * (t + 1) / T)))) if late else r
        G = orth_svd(rng, ra, task_rank)
        A = (E[:, :ra] * spec[:ra]) @ G                          # n x task_rank basis of the task's input subspace
        X = rng.standard_normal((m, task_rank)) @ A.T
        Xh = rng.standard_normal((8, task_rank)) @ A.T            # held-out inputs of the same task
        tasks.append((X, X @ W, Xh, Xh @ W))
        avail.append(ra)
    return E, W, tasks, avail


def rule_rank(rule, s, xnorm, m, q, dtype):
    if len(s) == 0 or q == 0:
        return 0
    eps = float(np.finfo(dtype).eps)
    if rule == "np":
        tau = s[0] * max(m, q) * eps
    elif rule == "ref":
        tau = max(m, q) * eps * xnorm
    elif rule == "sqrt":
        tau = np.sqrt(eps) * xnorm
    else:
        raise ValueError(rule)
    return int(np.sum(s > tau))


class NullForm:
    """(w, N): w common minimiser, N orthonormal basis of the intersection of the task null spaces (Prop. 5)."""

    def __init__(self, n, k, rule, dtype):
        self.dt = np.dtype(dtype)
        self.w = np.zeros((n, k), self.dt)
        self.N = np.eye(n, dtype=self.dt)
        self.rule = rule
        self.kappas = []

    @property
    def width(self):
        return self.w.shape[0] - self.N.shape[1]

    def update(self, X, Y):
        X = X.astype(self.dt); Y = Y.astype(self.dt)
        q = self.N.shape[1]
        if q == 0:
            return 0
        Xb = X @ self.N
        U, s, Vt = np.linalg.svd(Xb, full_matrices=True)
        rho = rule_rank(self.rule, s, float(np.linalg.norm(X.astype(np.float64), 2)), X.shape[0], q, self.dt)
        if rho == 0:
            return 0
        R = Y - X @ self.w
        a = Vt[:rho].T @ ((U[:, :rho].T @ R) / s[:rho, None])
        self.w = self.w + self.N @ a
        self.N = self.N @ Vt[rho:].T
        self.kappas.append(float(np.linalg.norm(X.astype(np.float64), 2) / s[rho - 1]))
        return rho

    def basis(self):  # orthonormal basis of the learned row space, for angle checks
        return None


class SpanForm:
    """(Q, c): Q orthonormal basis of the accumulated row space, w = Q c; new directions from a twice-projected,
    column-pivoted QR; only the new coefficients are fitted (old ones frozen). Optional re-anchoring to the
    eigenvectors of the float64 Gram statistic S = sum X^T X."""

    def __init__(self, n, k, rule, dtype, passes=2, anchor=False):
        self.dt = np.dtype(dtype)
        self.n, self.k = n, k
        self.Q = np.zeros((n, 0), self.dt)
        self.c = np.zeros((0, k), self.dt)
        self.rule, self.passes, self.anchor = rule, passes, anchor
        self.S = np.zeros((n, n)) if anchor else None
        self.kappas = []

    @property
    def width(self):
        return self.Q.shape[1]

    @property
    def w(self):
        return self.Q @ self.c

    def update(self, X, Y):
        X = X.astype(self.dt); Y = Y.astype(self.dt)
        if self.S is not None:
            X64 = X.astype(np.float64)
            self.S += X64.T @ X64
        P = X.T.copy()
        for _ in range(self.passes):
            P = P - self.Q @ (self.Q.T @ P)
        if self.width >= self.n:
            return 0
        Qp, Rp, piv = sla.qr(P, mode="economic", pivoting=True)
        d = np.abs(np.diag(Rp))
        xn = float(np.linalg.norm(X.astype(np.float64), 2))
        rho = min(rule_rank(self.rule, d, xn, X.shape[0], self.n - self.width, self.dt), self.n - self.width)
        if rho == 0:
            return 0
        Qn = Qp[:, :rho]
        R = Y - X @ self.w
        cn, *_ = np.linalg.lstsq(X @ Qn, R, rcond=None)
        self.Q = np.hstack([self.Q, Qn.astype(self.dt)])
        self.c = np.vstack([self.c, cn.astype(self.dt)])
        self.kappas.append(xn / float(d[rho - 1]))
        if self.S is not None:
            lam, V = np.linalg.eigh(self.S)
            keep = lam > self.n * np.finfo(np.float64).eps * lam[-1]
            w64 = self.Q.astype(np.float64) @ self.c.astype(np.float64)
            Qa = V[:, keep]
            self.Q = Qa.astype(self.dt)
            self.c = (Qa.T @ w64).astype(self.dt)
        return rho


def joint_ref(tasks, upto):
    Xs = np.vstack([t[0] for t in tasks[:upto]]); Ys = np.vstack([t[1] for t in tasks[:upto]])
    U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
    r = int(np.sum(s > max(Xs.shape) * np.finfo(float).eps * s[0]))
    W = Vt[:r].T @ ((U[:, :r].T @ Ys) / s[:r, None])
    return W, r, Vt[:r].T


def retention(w, tasks, upto):
    w = np.asarray(w, np.float64)
    return max(float(np.linalg.norm(X @ w - Y) / np.linalg.norm(Y)) for X, Y, _, _ in tasks[:upto])


def heldout_err(w, W_ref, tasks, upto):
    w = np.asarray(w, np.float64)
    Xh = np.vstack([t[2] for t in tasks[:upto]])
    return float(np.max(np.abs(Xh @ (w - W_ref))) / np.max(np.abs(Xh @ W_ref)))


def make_learner(form, n, k, rule, dt):
    if form == "null":
        return NullForm(n, k, rule, dt)
    if form == "span":
        return SpanForm(n, k, rule, dt)
    if form == "span1":
        return SpanForm(n, k, rule, dt, passes=1)
    if form == "span-gram":
        return SpanForm(n, k, rule, dt, anchor=True)
    raise ValueError(form)


# ---------------------------------------------------------------------------------------------------------------------
def exp_clr(seeds, T=1000, n=64):
    """Exact retention / equality with joint min-norm over T=1000 compatible noise-free tasks."""
    rows = []
    ck = [10, 50, 100, 500, 1000]
    for seed in seeds:
        for r in (16, 32, 64):
            for cond in (1.0, 1e3):
                E, W, tasks, _ = gen_clr(seed, T, n, r, 1, 4, cond)
                truth = E @ (E.T @ W)                                     # exact min-norm joint solution once span = E
                refs = {c: joint_ref(tasks, c) for c in ck}
                assert refs[T][1] == r
                sol_check = float(np.linalg.norm(refs[T][0] - truth) / np.linalg.norm(truth))
                for dt in (np.float64, np.float32):
                    for form in ("null", "span"):
                        for rule in ("np", "ref", "sqrt"):
                            L = make_learner(form, n, 1, rule, dt)
                            t0 = time.time()
                            traj = []
                            frozen_after = None
                            preds_at_learn = {}
                            for t in range(T):
                                rho = L.update(tasks[t][0], tasks[t][1])
                                if rho == 0 and frozen_after is None and L.width == r:
                                    frozen_after = t
                                # bitwise check: prediction on task i's inputs right after learning it
                                if t % 97 == 0:
                                    preds_at_learn[t] = (np.asarray(tasks[t][0], L.dt) @ np.asarray(L.w, L.dt)).copy()
                                if t + 1 in refs:
                                    Wr, rr, _ = refs[t + 1]
                                    w = np.asarray(L.w, np.float64)
                                    traj.append({"t": t + 1, "width": L.width, "rank_joint": rr,
                                                 "err_w": float(np.linalg.norm(w - Wr) / np.linalg.norm(Wr)),
                                                 "retention": retention(w, tasks, t + 1),
                                                 "heldout": heldout_err(w, Wr, tasks, t + 1)})
                            wall = time.time() - t0
                            bit_same = sum(int(np.array_equal(p, np.asarray(tasks[i][0], L.dt) @ np.asarray(L.w, L.dt)))
                                           for i, p in preds_at_learn.items())
                            fin = traj[-1]
                            rows.append({"seed": seed, "r": r, "cond": cond, "dtype": np.dtype(dt).name, "form": form,
                                         "rule": rule, "final_width": fin["width"],
                                         "spurious_any": int(any(x["width"] > x["rank_joint"] for x in traj)),
                                         "missed_final": int(fin["width"] < fin["rank_joint"]),
                                         "err_w_final": fin["err_w"], "err_vs_truth": float(
                                             np.linalg.norm(np.asarray(L.w, np.float64) - truth) / np.linalg.norm(truth)),
                                         "retention_max": max(x["retention"] for x in traj),
                                         "heldout_max": max(x["heldout"] for x in traj),
                                         "lstsq_ref_vs_truth": sol_check,
                                         "bitwise_same_pred_probes": f"{bit_same}/{len(preds_at_learn)}",
                                         "width_saturated_at_task": frozen_after,
                                         "us_per_update": 1e6 * wall / T, "traj": traj})
                print(f"clr seed={seed} r={r} cond={cond} done", flush=True)
    return rows


def exp_growth(seeds, T=1000, n=64):
    """Width vs number of tasks vs intrinsic rank (+ bias column), late-novelty plasticity on the last task."""
    rows = []
    for seed in seeds:
        for r, late in ((8, False), (16, False), (32, False), (48, True)):
            E, W, tasks, avail = gen_clr(seed, T, n, r, 2, 16, 1.0, late)
            for bias in (False, True):
                tk = [(np.hstack([X, np.ones((len(X), 1))]), Y, np.hstack([Xh, np.ones((len(Xh), 1))]), Yh)
                      for X, Y, Xh, Yh in tasks] if bias else tasks
                # bias: targets get an offset so the bias direction is genuinely used
                if bias:
                    tk = [(X, Y + 0.5, Xh, Yh + 0.5) for X, Y, Xh, Yh in tk]
                nn = n + int(bias)
                L = make_learner("span", nn, 2, "sqrt", np.float64)
                widths = {}
                last_pre, last_post = None, None
                late_new, late_post = 0, 0.0
                for t in range(T):
                    if t >= T - 100:
                        pre = float(np.linalg.norm(tk[t][0] @ L.w - tk[t][1]) / np.linalg.norm(tk[t][1]))
                        late_new += int(pre > 1e-6)
                    if t == T - 1:
                        X, Y = tk[t][0], tk[t][1]
                        last_pre = float(np.linalg.norm(X @ L.w - Y) / np.linalg.norm(Y))
                    L.update(tk[t][0], tk[t][1])
                    if t >= T - 100:
                        late_post = max(late_post, float(np.linalg.norm(tk[t][0] @ L.w - tk[t][1]) / np.linalg.norm(tk[t][1])))
                    if t == T - 1:
                        last_post = float(np.linalg.norm(tk[t][0] @ L.w - tk[t][1]) / np.linalg.norm(tk[t][1]))
                    if t + 1 in (1, 10, 50, 100, 500, 1000):
                        widths[t + 1] = L.width
                rj = joint_ref(tk, T)[1]
                rows.append({"seed": seed, "r": r, "late": late, "bias": bias, "widths": widths, "final_width": L.width,
                             "joint_rank": rj, "expected": r + int(bias), "floats": int(L.Q.size + L.c.size),
                             "retention_max_final": retention(L.w, tk, T),
                             "last_task_resid_before": last_pre, "last_task_resid_after": last_post,
                             "avail_rank_last_task": avail[-1], "late100_tasks_with_new_info": late_new,
                             "late100_max_resid_after_learning": late_post})
            print(f"growth seed={seed} r={r} late={late} done", flush=True)
    return rows


def exp_drift(seeds, T=1000, n=64):
    """Late-novelty basis drift: does a sequentially grown basis leave the true span, accept spurious directions?"""
    rows = []
    ck = [25, 50, 100, 200, 300, 500, 700, 1000]
    for seed in seeds:
        for r in (48, 60):
            E, W, tasks, avail = gen_clr(seed, T, n, r, 2, 16, 1.0, True)
            refs = {c: joint_ref(tasks, c) for c in ck}
            for dt in (np.float64, np.float32):
                for form, rule in (("span", "ref"), ("span", "sqrt"), ("span1", "ref"), ("null", "ref"),
                                   ("null", "sqrt"), ("span-gram", "ref")):
                    L = make_learner(form, n, 2, rule, dt)
                    traj = []
                    first_spur = None
                    for t in range(T):
                        L.update(tasks[t][0], tasks[t][1])
                        if t + 1 in refs:
                            Wr, rr, Vj = refs[t + 1]
                            w = np.asarray(L.w, np.float64)
                            if form == "null":
                                N = np.asarray(L.N, np.float64)
                                # learned row space = complement of N; its part outside the true input subspace E
                                Pl = np.eye(n) - N @ N.T
                                ang = float(np.linalg.norm(Pl - E @ (E.T @ Pl), 2))
                            else:
                                Q = np.asarray(L.Q, np.float64)
                                ang = float(np.linalg.norm(Q - E @ (E.T @ Q), 2)) if Q.shape[1] else 0.0
                            if L.width > rr and first_spur is None:
                                first_spur = t + 1
                            traj.append({"t": t + 1, "width": L.width, "rank_joint": rr, "angle_out": ang,
                                         "sum_log1p_kappa": float(np.sum(np.log1p(L.kappas))),
                                         "err_w": float(np.linalg.norm(w - Wr) / np.linalg.norm(Wr)),
                                         "retention": retention(w, tasks, t + 1)})
                    rows.append({"seed": seed, "r": r, "dtype": np.dtype(dt).name, "form": form, "rule": rule,
                                 "spurious_any": int(any(x["width"] > x["rank_joint"] for x in traj)),
                                 "first_spurious_checkpoint": first_spur,
                                 "missed_final": int(traj[-1]["width"] < traj[-1]["rank_joint"]),
                                 "angle_final": traj[-1]["angle_out"], "angle_max": max(x["angle_out"] for x in traj),
                                 "err_w_final": traj[-1]["err_w"], "retention_max": max(x["retention"] for x in traj),
                                 "traj": traj})
            print(f"drift seed={seed} r={r} done", flush=True)
    # multiplicative-growth fit: span two-pass, float64, checkpoints before any spurious acceptance
    pts = [(x["sum_log1p_kappa"], np.log(x["angle_out"])) for r_ in rows
           if r_["form"] == "span" and r_["rule"] == "ref" and r_["dtype"] == "float64"
           for x in r_["traj"] if x["width"] <= x["rank_joint"] and x["angle_out"] > 0]
    fit = None
    if len(pts) > 3:
        A = np.array(pts)
        b, a = np.polyfit(A[:, 0], A[:, 1], 1)
        fit = {"slope": float(b), "intercept": float(a), "n": len(pts), "corr": float(np.corrcoef(A.T)[0, 1])}
    return {"rows": rows, "fit": fit}


def gen_cmf(seed, T, n, r, cols=5):
    rng = np.random.default_rng([seed, 4242])
    E = orth_svd(rng, n, r)
    Ys = []
    for t in range(T):
        s = int(rng.integers(1, 4))
        Ys.append(E @ orth_svd(rng, r, s) @ rng.standard_normal((s, cols)))
    return E, Ys


def exp_cmf(seeds, T=1000, n=128):
    """CMF (§3.2.2) orthogonality: single vs double projection, literal rank rules."""
    rows = []
    for seed in seeds:
        for r in (16, 64):
            E, Ys = gen_cmf(seed, T, n, r)
            for dt in (np.float64, np.float32):
                eps = float(np.finfo(dt).eps)
                for passes, rule in ((1, "np"), (1, "ref"), (2, "ref"), (2, "sqrt")):
                    K = np.zeros((n, 0), dt)
                    worst_orth, first_spur = 0.0, None
                    for t, Y in enumerate(Ys):
                        Yd = Y.astype(dt)
                        Yt = Yd.copy()
                        for _ in range(passes):
                            Yt = Yt - K @ (K.T @ Yt)
                        if K.shape[1] < n:
                            U, s, _ = np.linalg.svd(Yt, full_matrices=False)
                            rho = min(rule_rank(rule, s, float(np.linalg.norm(Y, 2)), n, Y.shape[1], dt),
                                      n - K.shape[1])
                            if rho:
                                K = np.hstack([K, U[:, :rho]])
                        if K.shape[1] > r and first_spur is None:
                            first_spur = t + 1
                        if (t + 1) % 50 == 0 or t + 1 == T:
                            K64 = K.astype(np.float64)
                            worst_orth = max(worst_orth, float(np.linalg.norm(K64.T @ K64 - np.eye(K.shape[1]), 2)))
                    K64 = K.astype(np.float64)
                    # orthonormal basis of range(K) (numerical rank 1e-8) -> metrics independent of K's orthogonality
                    Uk, sk, _ = np.linalg.svd(K64, full_matrices=False)
                    Qk = Uk[:, sk > 1e-8 * sk[0]]
                    sin = float(np.linalg.norm(Qk - E @ (E.T @ Qk), 2))          # part of range(K) outside true span
                    cover = float(np.linalg.norm(E - Qk @ (Qk.T @ E), 2))          # part of true span not covered
                    ret = max(float(np.linalg.norm(Y - Qk @ (Qk.T @ Y)) / np.linalg.norm(Y)) for Y in Ys)
                    rows.append({"seed": seed, "r": r, "dtype": np.dtype(dt).name, "passes": passes, "rule": rule,
                                 "final_rank": int(K.shape[1]), "first_spurious_task": first_spur,
                                 "orth_max": worst_orth, "range_rank": int(Qk.shape[1]), "angle_out_of_true": sin,
                                 "true_not_covered": cover, "retention_max": ret})
            print(f"cmf seed={seed} r={r} done", flush=True)
    return rows


if __name__ == "__main__":
    import torch  # noqa: F401
    torch.set_num_threads(1)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4, "src"))
    from clr.verify import numerical_env
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["clr", "growth", "drift", "cmf"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 1001, 1002, 1003])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    res = {"clr": exp_clr, "growth": exp_growth, "drift": exp_drift, "cmf": exp_cmf}[a.exp](a.seeds)
    payload = {"exp": a.exp, "seeds": a.seeds, "wall_s": time.time() - t0, "env": numerical_env(), "result": res}
    tmp = os.path.join(OUT, f"{a.exp}.json.tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1, default=float)
    os.replace(tmp, os.path.join(OUT, f"{a.exp}.json"))
    print("DONE", a.exp, time.time() - t0)
