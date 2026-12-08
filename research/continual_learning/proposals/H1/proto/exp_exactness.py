"""E0: exactness of every 'exact' HDAM variant against joint ridge from scratch (QR on all data), plus order/chunking
invariance. Small sizes so the full D-dim feature matrix can be materialised for the reference."""
from __future__ import annotations

import common  # noqa: F401  (sets threads + paths)
import numpy as np

from clr.analytic import ridge_joint
from clr.streams import compositional_nonlinear, random_facts
from common import save_json
from hdam import DenseExact, HybridExact, RoutedBlockMemory, SparseWTAMemory


def full_features(L, X):
    if isinstance(L, DenseExact):
        return L.fmap(X)
    if isinstance(L, HybridExact):
        return L.phi(X)
    if isinstance(L, SparseWTAMemory):
        return L.feat(X).toarray()
    if isinstance(L, RoutedBlockMemory):
        r = L.router(X)
        Zl = L.floc(X)
        Z = np.zeros((len(X), L.nb * L.b))
        for i in range(len(X)):
            Z[i, r[i] * L.b:(r[i] + 1) * L.b] = Zl[i]
        if L.g > 0:
            Z = np.concatenate([L.fglob(X), Z], axis=1)
        return Z
    raise TypeError


def run_one(make, stream, lam, seed):
    tasks = stream.tasks
    L = make()
    for t in tasks:
        for s in range(0, len(t.x_train), 32):
            L.observe(t.x_train[s:s + 32], t.y_train[s:s + 32])
    Xall = np.concatenate([t.x_train for t in tasks])
    Yall = np.concatenate([t.y_train for t in tasks]).reshape(len(Xall), -1)
    Xte = np.concatenate([t.x_test for t in tasks])
    p = L.predict(Xte)
    W = ridge_joint(full_features(L, Xall), Yall, lam)
    pj = full_features(L, Xte) @ W
    # order / chunk invariance: reversed task order, one batch per task
    L2 = make()
    for t in reversed(tasks):
        L2.observe(t.x_train, t.y_train)
    p2 = L2.predict(Xte)
    scale = float(np.abs(pj).max())
    return {"learner": L.name, "max_abs_diff_vs_joint": float(np.abs(p - pj).max()),
            "rel_diff_vs_joint": float(np.abs(p - pj).max() / scale),
            "max_abs_diff_order": float(np.abs(p - p2).max()), "pred_scale": scale,
            "resources": L.resources()}


def main():
    out = []
    for seed in range(3):
        st = compositional_nonlinear(n_tasks=12, n_train=48, n_test=32, n_heldout=2, seed=seed)
        i, m = st.in_dim, st.out_dim
        lam = 1e-2
        makers = [
            lambda: DenseExact(i, m, 256, "relu", lam, seed),
            lambda: HybridExact(i, m, 300, "rff", lam, seed, force="dual"),
            lambda: HybridExact(i, m, 300, "rff", lam, seed, force="primal"),
            lambda: HybridExact(i, m, 300, "rff", lam, seed, force=None),
            lambda: RoutedBlockMemory(i, m, 3, 32, "relu", lam, seed),
            lambda: RoutedBlockMemory(i, m, 3, 32, "relu", lam, seed, global_dim=64),
            lambda: SparseWTAMemory(i, m, 512, 16, lam, seed, exact=True),
            lambda: SparseWTAMemory(i, m, 512, 16, lam, seed, tol=1e-12),
        ]
        for mk in makers:
            r = run_one(mk, st, lam, seed)
            r["seed"] = seed
            out.append(r)
            print(seed, r["learner"], f"vs_joint={r['max_abs_diff_vs_joint']:.2e} rel={r['rel_diff_vs_joint']:.2e} "
                  f"order={r['max_abs_diff_order']:.2e}", flush=True)
    # random facts too (memorisation regime, near-interpolation)
    st = random_facts(n_tasks=20, facts_per_task=10, in_dim=16, out_dim=2, seed=5)
    for mk in [lambda: DenseExact(16, 2, 256, "relu", 1e-3, 5),
               lambda: RoutedBlockMemory(16, 2, 2, 64, "relu", 1e-3, 5),
               lambda: RoutedBlockMemory(16, 2, 2, 64, "relu", 1e-3, 5, global_dim=32)]:
        r = run_one(mk, st, 1e-3, 5)
        r["seed"] = 5
        r["stream"] = "facts"
        out.append(r)
        print("facts", r["learner"], f"vs_joint={r['max_abs_diff_vs_joint']:.2e} order={r['max_abs_diff_order']:.2e}")
    save_json("E0_exactness.json", out)


if __name__ == "__main__":
    main()
