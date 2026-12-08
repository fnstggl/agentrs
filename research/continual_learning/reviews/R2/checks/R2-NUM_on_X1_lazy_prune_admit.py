"""R2-NUM check on X1 Prop 2 (lazy materialisation exact), Prop 4 (exact pruning) composed with the lazy registry,
and Prop 3 / F5 (reservoir and zero admission) definiteness. Uses X1's own aen.py (read-only import).

Run (from research root):
  taskset -c 48 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    /workspace/venvs/clr/bin/python reviews/R2/checks/R2-NUM_on_X1_lazy_prune_admit.py

 a  Prop 2: lazily grown incremental evidence vs the batch Gram of the whole log on the final registry
 b  Prop 4 + lazy registry: prune the finest level after task 50 (exact sub-block), keep streaming; the pruned keys
    re-activate and are re-materialised with ZERO history (the registry certifies only 'never seen', and pruning
    erased that certificate). Compare with joint ridge on the resulting ledger; then with a tombstone fix.
 c  admission: reservoir ('res') estimate and 'zero' followed by an exact 'log' admission -> is the assembled
    evidence still positive semidefinite (i.e. the Gram matrix of SOME dataset)?
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "proposals", "X1", "proto"))
from aen import AEN, TilingFamily  # noqa: E402
from streams import stream_lowdim  # noqa: E402

t0 = time.time()
seed = 0
S = stream_lowdim(seed, n_tasks=150)
tasks, d = S["tasks"], S["d"]
probe = np.concatenate([t["Xte"] for t in tasks[:100]])
OUT = {}


def base_fam(kind="tile"):
    return TilingFamily("base", np.eye(d), np.zeros(d), np.ones(d), [0.5, 0.25], 2, seed=seed * 101 + 1, kind=kind)


def dense_ridge(Phi, y, lam):
    G = (Phi.T @ Phi).toarray() + lam * np.eye(Phi.shape[1])
    return np.linalg.solve(G, Phi.T @ y)


def canon_cmp(m, Phi, y):
    """incremental (A, b) vs batch Gram of the log under the same registry."""
    A_b = (Phi.T @ Phi).tocsr(); A_b.sort_indices(); A_i = m.A.tocsr(); A_i.sort_indices()
    same_struct = np.array_equal(A_b.indptr, A_i.indptr) and np.array_equal(A_b.indices, A_i.indices)
    b_b = Phi.T @ y
    return {"A_same_structure": bool(same_struct),
            "A_n_bitwise_diff": int(np.sum(A_b.data != A_i.data)) if same_struct else None,
            "A_max_abs_diff": float(abs(A_b - A_i).max()),
            "b_max_rel_diff": float(np.max(np.abs(b_b - m.b) / np.maximum(np.abs(b_b), 1e-300))),
            "b_n_bitwise_diff": int(np.sum(b_b != m.b))}


# ---------------------------------------------------------------- a  Prop 2
for kind, lam in [("tile", 1.0), ("hat", 0.1)]:
    m = AEN([base_fam(kind)], lam=lam)
    for tk in tasks[:100]:
        m.observe(tk["Xtr"], tk["ytr"])
    X = np.concatenate([tk["Xtr"] for tk in tasks[:100]]); y = np.concatenate([tk["ytr"] for tk in tasks[:100]])
    Phi = m.features(X, grow=False)
    r = canon_cmp(m, Phi, y)
    w_ref = dense_ridge(Phi, y, lam)
    r["pred_vs_dense_batch_ridge_max_abs"] = float(np.max(np.abs(m.predict(probe) - m.features(probe, grow=False) @ w_ref)))
    r["D"] = int(m.n_feat)
    OUT[f"a_prop2_lazy_{kind}"] = r

# ---------------------------------------------------------------- b  prune + lazy re-materialisation
lam = 1.0
X50 = np.concatenate([tk["Xtr"] for tk in tasks[:50]]); y50 = np.concatenate([tk["ytr"] for tk in tasks[:50]])
X100 = np.concatenate([tk["Xtr"] for tk in tasks[:100]]); y100 = np.concatenate([tk["ytr"] for tk in tasks[:100]])


def prune(m, pred):
    """Prop 4 exact prune: keep features whose key does not satisfy pred; sub-block of (A, b); re-index."""
    keep_keys = [k for k, i in sorted(m.index.items(), key=lambda kv: kv[1]) if not pred(k)]
    idx = np.array([m.index[k] for k in keep_keys])
    m.A = m.A.tocsr()[idx][:, idx].tocsr(); m.b = m.b[idx]; m.w = m.w[idx]
    m.index = {k: j for j, k in enumerate(keep_keys)}; m.n_feat = len(keep_keys); m.dirty = True


finest = lambda k: len(k) > 1 and k[1] == 1  # level index 1 (width 0.25)
for variant in ["naive_lazy_registry", "tombstone"]:
    m = AEN([base_fam()], lam=lam)
    for tk in tasks[:50]:
        m.observe(tk["Xtr"], tk["ytr"])
    n_before = m.n_feat
    pruned_keys = set(k for k in m.index if finest(k))
    prune(m, finest)
    for tk in tasks[50:100]:
        if variant == "tombstone":
            # observe, then remove any re-materialised tombstoned key (its column is dropped from A, b exactly;
            # the dropped contributions belong to a feature that is no longer in the ledger)
            m.observe(tk["Xtr"], tk["ytr"])
            back = [k for k in m.index if k in pruned_keys]
            if back:
                prune(m, lambda k: k in pruned_keys)
        else:
            m.observe(tk["Xtr"], tk["ytr"])
    rematerialised = sum(1 for k in m.index if k in pruned_keys)
    Phi_full = m.features(X100, grow=False)
    w_joint = dense_ridge(Phi_full, y100, lam)  # joint ridge on ALL data with the ledger the model ends with
    p_model = m.predict(probe); p_joint = m.features(probe, grow=False) @ w_joint
    # evidence consistency: A should equal the Gram of the log on the final ledger
    A_log = (Phi_full.T @ Phi_full).toarray(); A_m = m.A.toarray()
    OUT[f"b_prune_{variant}"] = {"features_before_prune": int(n_before), "pruned": len(pruned_keys),
                                 "rematerialised_after_prune": int(rematerialised), "final_D": int(m.n_feat),
                                 "max_abs_A_minus_Gram_of_log": float(np.max(np.abs(A_m - A_log))),
                                 "pred_vs_joint_ridge_on_final_ledger_max_abs": float(np.max(np.abs(p_model - p_joint))),
                                 "pred_vs_joint_ridge_rms": float(np.sqrt(np.mean((p_model - p_joint) ** 2))),
                                 "pred_scale": float(np.max(np.abs(p_joint)))}

# ---------------------------------------------------------------- c  admission definiteness
rng = np.random.default_rng(5)
for mode in ["log", "res", "zero_then_log"]:
    m = AEN([base_fam()], lam=1.0, keep_log=True)
    for tk in tasks[:100]:
        m.observe(tk["Xtr"], tk["ytr"])
    V = np.linalg.qr(rng.normal(size=(d, 2)))[0]
    Xh = np.concatenate(m.logX); c = Xh.mean(0); s = ((Xh - c) @ V).std(0)
    famA = TilingFamily("viewA", V, c, s, [1.0, 0.5], 2, seed=77)
    old_D = m.n_feat
    if mode == "log":
        m.admit(famA, "log")
    elif mode == "res":
        sel = rng.choice(len(Xh), size=2000, replace=False)
        m.admit(famA, "res", Xh[sel], np.concatenate(m.logy)[sel], n_hist=m.n)
    else:
        m.admit(famA, "zero")
        for tk in tasks[100:150]:
            m.observe(tk["Xtr"], tk["ytr"])
        V2 = np.linalg.qr(rng.normal(size=(d, 2)))[0]
        Xh2 = np.concatenate(m.logX); c2 = Xh2.mean(0); s2 = ((Xh2 - c2) @ V2).std(0)
        famB = TilingFamily("viewB", V2, c2, s2, [1.0, 0.5], 2, seed=78)
        m.admit(famB, "log")
    Ad = m.A.toarray()
    ev = np.linalg.eigvalsh(Ad)
    # Gram of the log on the final ledger (what an exact learner would hold)
    Xl = np.concatenate(m.logX); Phi = m.features(Xl, grow=False)
    G = (Phi.T @ Phi).toarray()
    m.solve(); info = dict(m.last_solve_info)
    OUT[f"c_admission_{mode}"] = {"D_old": int(old_D), "D_new": int(m.n_feat),
                                  "lam_min_A": float(ev[0]), "lam_max_A": float(ev[-1]),
                                  "n_negative_eigs_below_-1e-8": int(np.sum(ev < -1e-8)),
                                  "A_plus_lamI_positive_definite": bool(ev[0] + m.lam > 0),
                                  "max_abs_A_minus_Gram_of_log": float(np.max(np.abs(Ad - G))),
                                  "cg_info_after_admission": info}

# ---------------------------------------------------------------- d  retraction by subtraction (directive Part 5 §14)
for kind, lam in [("tile", 1.0), ("hat", 0.1)]:
    full = AEN([base_fam(kind)], lam=lam)
    for tk in tasks[:100]:
        full.observe(tk["Xtr"], tk["ytr"])
    # retract task 37 by subtracting its contribution (same feature map, registry of the full model)
    Pr = full.features(tasks[37]["Xtr"], grow=False)
    A_ret = (full.A - Pr.T @ Pr).tocsr(); b_ret = full.b - Pr.T @ tasks[37]["ytr"]
    never = AEN([base_fam(kind)], lam=lam)
    for i, tk in enumerate(tasks[:100]):
        if i != 37:
            never.observe(tk["Xtr"], tk["ytr"])
    # map 'never' into full's index space (keys only active in task 37 are absent from 'never')
    A_nv = sp.lil_matrix(full.A.shape); b_nv = np.zeros(full.n_feat)
    inv = {i: k for k, i in never.index.items()}
    Cn = never.A.tocoo()
    rmap = np.array([full.index[inv[i]] for i in range(never.n_feat)])
    A_nv = sp.csr_matrix((Cn.data, (rmap[Cn.row], rmap[Cn.col])), shape=full.A.shape)
    b_nv[rmap] = never.b
    only37 = np.setdiff1d(np.arange(full.n_feat), rmap)
    dA = abs(A_ret - A_nv)
    full_w = full.solve().copy()
    w_ret = np.linalg.solve((A_ret + lam * sp.identity(full.n_feat)).toarray(), b_ret) if full.n_feat < 4000 else None
    w_nv = np.linalg.solve((A_nv + lam * sp.identity(full.n_feat)).toarray(), b_nv) if full.n_feat < 4000 else None
    OUT[f"d_retraction_{kind}"] = {
        "D": int(full.n_feat), "features_only_in_retracted_task": int(len(only37)),
        "A_max_abs_diff_vs_never_added": float(dA.max()) if dA.nnz else 0.0,
        "A_n_nonzero_diffs": int(np.sum(dA.data != 0)),
        "b_n_bitwise_diff_vs_never_added": int(np.sum(b_ret != b_nv)),
        "b_max_abs_diff": float(np.max(np.abs(b_ret - b_nv))),
        "b_residue_on_features_only_in_retracted_task_max_abs": float(np.max(np.abs(b_ret[only37]))) if len(only37) else 0.0,
        "A_diag_residue_on_those_features_max_abs": float(np.max(np.abs(A_ret.diagonal()[only37]))) if len(only37) else 0.0,
        "w_dense_solve_max_abs_diff_retracted_vs_never_added": float(np.max(np.abs(w_ret - w_nv))) if w_ret is not None else None,
        "w_n_bitwise_diff": int(np.sum(w_ret != w_nv)) if w_ret is not None else None}

OUT["cpu_seconds"] = time.process_time(); OUT["wall_seconds"] = time.time() - t0
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "R2-NUM_on_X1_lazy_prune_admit.json"), "w") as f:
    json.dump(OUT, f, indent=1)
print(json.dumps(OUT, indent=1))
