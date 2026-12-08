#!/usr/bin/env python
"""REPRO-1 INDEPENDENT check of layer-wise final-displacement projection (DIRECTIVE Part 5 §33 item 2).

Mathematics (theory/FORGETTING_THEORY.md Thm 3.4 / Thm 6.4; proposals/H3 Thm A1 / Prop A2): for a feed-forward net
h_l = s_l(W_l [h_{l-1}; 1]) and protected inputs P, if every committed displacement satisfies dW_l H_{l-1} = 0
(H_{l-1} = augmented layer inputs of P at the reference parameters), all intermediate values on P are unchanged, at
any step size and for any optimiser that produced the proposal. Projecting only the raw gradient is sufficient for
SGD but not for momentum (stale state when the protected set grows), Adam or AdamW (elementwise preconditioner,
decoupled decay).

Independent code path: pure numpy MLP with hand-written backprop and hand-written SGD / heavy-ball / Adam / AdamW
(no torch, no clr.neural, nothing from proposals/H3/proto); own protocol (dims, step counts, seeds, protected-set
schedule); projector from an SVD of the stored augmented inputs. Part B repeats the invariance check in EXACT RATIONAL
arithmetic (fractions.Fraction, ReLU net, projector I - H (H^T H)^-1 H^T without square roots), so "exact in exact
arithmetic" is tested literally rather than inferred from 1e-13 float deviations.

Usage: PYTHONPATH=src taskset -c 99 python reviews/repro/code/REPRO-1/proj/indep_projection.py {float,exact} --seeds 0 1 2 100 101
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from fractions import Fraction

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "proj_indep")


# ------------------------------------------------------------------------------------------------ float64 numpy MLP
class MLP:
    def __init__(self, dims, rng, act="tanh"):
        self.W = [rng.standard_normal((dims[i + 1], dims[i] + 1)) / np.sqrt(dims[i] + 1) for i in range(len(dims) - 1)]
        self.act = act

    def _s(self, z):
        return np.tanh(z) if self.act == "tanh" else np.maximum(z, 0.0)

    def _ds(self, z, a):
        return 1.0 - a * a if self.act == "tanh" else (z > 0).astype(z.dtype)

    def forward(self, X, keep=False):
        h = X
        ins, zs, outs = [], [], []
        L = len(self.W)
        for l, W in enumerate(self.W):
            u = np.hstack([h, np.ones((len(h), 1))])
            z = u @ W.T
            h = z if l == L - 1 else self._s(z)
            ins.append(u); zs.append(z); outs.append(h)
        return (h, ins, zs, outs) if keep else h

    def grads(self, X, Y):
        out, ins, zs, outs = self.forward(X, keep=True)
        n = len(X)
        d = 2.0 * (out - Y) / (n * Y.shape[1])          # d mean-squared-error / d out
        G = [None] * len(self.W)
        for l in range(len(self.W) - 1, -1, -1):
            if l < len(self.W) - 1:
                d = d * self._ds(zs[l], outs[l])
            G[l] = d.T @ ins[l]
            d = d @ self.W[l][:, :-1]
        return G, float(np.mean((out - Y) ** 2))


class Optim:
    def __init__(self, kind, shapes, lr, mom=0.9, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
        self.kind, self.lr, self.mom, self.b1, self.b2, self.eps, self.wd = kind, lr, mom, b1, b2, eps, wd
        self.m = [np.zeros(s) for s in shapes]
        self.v = [np.zeros(s) for s in shapes]
        self.t = 0

    def propose(self, W, G):
        """Return the proposed displacement for every layer (the optimiser's own step, nothing projected)."""
        self.t += 1
        D = []
        for i, (w, g) in enumerate(zip(W, G)):
            if self.kind == "sgd":
                D.append(-self.lr * g)
            elif self.kind == "momentum":
                self.m[i] = self.mom * self.m[i] + g
                D.append(-self.lr * self.m[i])
            else:  # adam / adamw (decoupled decay)
                self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
                self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
                mh = self.m[i] / (1 - self.b1 ** self.t)
                vh = self.v[i] / (1 - self.b2 ** self.t)
                step = -self.lr * mh / (np.sqrt(vh) + self.eps)
                if self.kind == "adamw":
                    step = step - self.lr * self.wd * w
                D.append(step)
        return D


def annihilator(H):
    """Pi = I - M M^T with M an orthonormal basis of col(H^T) (rows of H are augmented layer inputs)."""
    U, s, Vt = np.linalg.svd(H, full_matrices=False)
    k = int(np.sum(s > 1e-10 * s[0])) if len(s) else 0
    M = Vt[:k].T
    return np.eye(H.shape[1]) - M @ M.T, k


def run_float(seed, opt, proj, dims=(32, 160, 160, 160, 6), n_probe=30, n_tasks=20, per_task=5, steps=25):
    rng = np.random.default_rng([seed, 31337])
    net = MLP(list(dims), rng)
    lr = {"sgd": 0.1, "momentum": 0.02, "adam": 1e-2, "adamw": 1e-2}[opt]
    O = Optim(opt, [w.shape for w in net.W], lr, wd=0.05 if opt == "adamw" else 0.0)
    probes = rng.standard_normal((n_probe, dims[0]))
    near = probes + 0.05 * rng.standard_normal(probes.shape)          # off-probe inputs next to the probes
    stored = [[] for _ in net.W]                                          # augmented layer inputs of protected samples
    protected = []

    def protect(X):
        out, ins, _, _ = net.forward(X, keep=True)
        for l, u in enumerate(ins):
            stored[l].append(u)
        protected.append((X, out.copy()))

    protect(probes)
    near_ref = net.forward(near)
    Pk = [annihilator(np.vstack(s)) for s in stored]
    Pis = [p for p, _ in Pk]
    free = [k < P.shape[0] for P, k in Pk]                                # layers not yet saturated
    share_max = 0.0
    first, last = [], []
    for t in range(n_tasks):
        X = rng.standard_normal((per_task, dims[0])); Y = rng.standard_normal((per_task, dims[-1]))
        for s in range(steps):
            G, loss = net.grads(X, Y)
            if s == 0:
                first.append(loss)
            if proj in ("grad", "both"):
                G = [g @ P for g, P in zip(G, Pis)]
            D = O.propose(net.W, G)
            # protected share of the proposal actually applied (before the displacement projection)
            share_max = max([share_max] + [float(np.linalg.norm(d - d @ P) / max(np.linalg.norm(d), 1e-300))
                                           for d, P, f in zip(D, Pis, free) if f])
            if proj in ("disp", "both"):
                D = [d @ P for d, P in zip(D, Pis)]
            for w, d in zip(net.W, D):
                w += d
        last.append(float(np.mean((net.forward(X) - Y) ** 2)))
        protect(X)                                                        # protected set grows; optimiser state kept
        Pk = [annihilator(np.vstack(s)) for s in stored]
        Pis = [p for p, _ in Pk]
        free = [k < P.shape[0] for P, k in Pk]
    devs = [float(np.max(np.abs(net.forward(X) - R)) / np.max(np.abs(R))) for X, R in protected]
    rows_bit = sum(int(np.sum(np.all(net.forward(X) == R, axis=1))) for X, R in protected)
    rows_tot = sum(len(X) for X, _ in protected)
    return {"seed": seed, "opt": opt, "proj": proj, "max_rel_dev_protected": max(devs),
            "max_rel_dev_initial_probes": devs[0], "max_rel_dev_later_tasks": max(devs[1:]),
            "bitwise_rows": f"{rows_bit}/{rows_tot}",
            "offprobe_rel_dev": float(np.max(np.abs(net.forward(near) - near_ref)) / np.max(np.abs(near_ref))),
            "protected_share_of_proposal_max": share_max,
            "loss_ratio_last_over_first": float(np.mean(last) / np.mean(first)),
            "ranks": [int(annihilator(np.vstack(s))[1]) for s in stored]}


def exp_float(seeds):
    rows = []
    for seed in seeds:
        for opt in ("sgd", "momentum", "adam", "adamw"):
            for proj in ("none", "grad", "disp", "both"):
                rows.append(run_float(seed, opt, proj))
        # linear model (no hidden layer): layer-wise = global; held-out inputs IN the protected span are also preserved
        print(f"float seed={seed} done", flush=True)
    return rows


# ------------------------------------------------------------------------------------------------ exact rationals
def fmat(A):
    return [[Fraction(float(x)) for x in row] for row in A]


def mm(A, B):
    Bt = list(zip(*B))
    return [[sum(a * b for a, b in zip(r, c)) for c in Bt] for r in A]


def tr(A):
    return [list(r) for r in zip(*A)]


def inv(A):
    n = len(A)
    M = [list(r) + [Fraction(int(i == j)) for j in range(n)] for i, r in enumerate(A)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        pv = M[c][c]
        M[c] = [x / pv for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [r[n:] for r in M]


def rank_rows(H):
    """Indices of a maximal linearly independent subset of rows (exact Gaussian elimination)."""
    basis, idx = [], []
    for i, row in enumerate(H):
        v = list(row)
        for b, piv in basis:
            if v[piv] != 0:
                f = v[piv] / b[piv]
                v = [x - f * y for x, y in zip(v, b)]
        nz = next((j for j, x in enumerate(v) if x != 0), None)
        if nz is not None:
            basis.append((v, nz)); idx.append(i)
    return idx


def exact_projector(H):
    """Pi = I - Hr^T (Hr Hr^T)^-1 Hr, Hr = independent rows of H: projector onto the annihilator, exact rationals."""
    Hr = [H[i] for i in rank_rows(H)]
    d = len(H[0])
    G = inv(mm(Hr, tr(Hr)))
    P = mm(mm(tr(Hr), G), Hr)
    return [[Fraction(int(i == j)) - P[i][j] for j in range(d)] for i in range(d)]


def exact_forward(W, X):
    h = X
    ins = []
    for l, Wl in enumerate(W):
        u = [list(r) + [Fraction(1)] for r in h]
        ins.append(u)
        z = mm(u, tr(Wl))
        h = z if l == len(W) - 1 else [[x if x > 0 else Fraction(0) for x in r] for r in z]
    return h, ins


def exp_exact(seeds, dims=(6, 10, 10, 3), n_probe=5, n_tasks=4, per_task=2, steps=8):
    """Float optimisers propose steps (their float output is an exact dyadic rational); the projection and the
    parameter update are carried out in exact rational arithmetic. Protected outputs must be EXACTLY equal."""
    rows = []
    for seed in seeds:
        for opt in ("sgd", "momentum", "adam", "adamw"):
            for proj in ("grad", "disp"):
                rng = np.random.default_rng([seed, 999])
                fnet = MLP(list(dims), rng, act="relu")
                W = [fmat(w) for w in fnet.W]
                lr = {"sgd": 0.1, "momentum": 0.05, "adam": 0.05, "adamw": 0.05}[opt]
                O = Optim(opt, [w.shape for w in fnet.W], lr, wd=0.1 if opt == "adamw" else 0.0)
                probes = fmat(rng.standard_normal((n_probe, dims[0])))
                ref, ins = exact_forward(W, probes)
                stored = [list(u) for u in ins]
                protected = [(probes, ref)]
                Pis = [exact_projector(s) for s in stored]
                Pis_f = [np.array([[float(x) for x in r] for r in P]) for P in Pis]
                t0 = time.time()
                for t in range(n_tasks):
                    Xf = rng.standard_normal((per_task, dims[0])); Yf = rng.standard_normal((per_task, dims[-1]))
                    for s in range(steps):
                        fnet.W = [np.array([[float(x) for x in r] for r in Wl]) for Wl in W]   # float view of exact W
                        G, _ = fnet.grads(Xf, Yf)
                        if proj == "grad":
                            G = [g @ P for g, P in zip(G, Pis_f)]
                        D = O.propose(fnet.W, G)
                        Dq = [fmat(d) for d in D]
                        if proj == "disp":
                            Dq = [mm(d, P) for d, P in zip(Dq, Pis)]
                        W = [[[a + b for a, b in zip(ra, rb)] for ra, rb in zip(Wl, Dl)] for Wl, Dl in zip(W, Dq)]
                    X = fmat(Xf)
                    out, ins = exact_forward(W, X)
                    for l, u in enumerate(ins):
                        stored[l].extend(u)
                    protected.append((X, out))
                    Pis = [exact_projector(s) for s in stored]
                    Pis_f = [np.array([[float(x) for x in r] for r in P]) for P in Pis]
                n_exact, n_tot, worst = 0, 0, 0.0
                for X, R in protected:
                    now, _ = exact_forward(W, X)
                    for rn, rr in zip(now, R):
                        n_tot += 1
                        n_exact += int(all(a == b for a, b in zip(rn, rr)))
                        worst = max(worst, max(abs(float(a - b)) for a, b in zip(rn, rr)))
                rows.append({"seed": seed, "opt": opt, "proj": proj, "rows_exactly_equal": f"{n_exact}/{n_tot}",
                             "all_exact": n_exact == n_tot, "max_abs_dev": worst,
                             "max_denominator_bits": max(x.denominator.bit_length() for Wl in W for r in Wl for x in r),
                             "wall_s": time.time() - t0})
                print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4, "src"))
    from clr.verify import numerical_env
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["float", "exact"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 100, 101])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    res = exp_float(a.seeds) if a.exp == "float" else exp_exact(a.seeds)
    payload = {"exp": a.exp, "seeds": a.seeds, "wall_s": time.time() - t0, "env": numerical_env(threadpools=True),
               "result": res}
    tmp = os.path.join(OUT, f"{a.exp}.json.tmp")
    json.dump(payload, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, os.path.join(OUT, f"{a.exp}.json"))
    print("DONE", time.time() - t0)
