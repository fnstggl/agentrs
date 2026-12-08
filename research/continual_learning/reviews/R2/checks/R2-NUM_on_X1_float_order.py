"""R2-NUM check on X1 G2/G3/Prop 6 (order invariance, merge, restart) in IEEE float64, using X1's own aen.py.

Run (from research root):
  taskset -c 48 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    /workspace/venvs/clr/bin/python reviews/R2/checks/R2-NUM_on_X1_float_order.py

Questions
 1  Is the evidence (A, b) bitwise independent of presentation order / batching, after mapping every model to a
    canonical (sorted-key) feature order?  Is the registry index assignment order-independent?
 2  Is replica merge bitwise associative (CRDT convergence needs an associative, commutative join)?
 3  Do equal (A, b) give bitwise-equal weights?  Does warm vs cold CG, or column order, change the bits?
 4  Are predictions batch-invariant (same x predicted alone vs inside a batch)?
 5  Constructive: with canonical feature order + exactly-rounded accumulation (math.fsum), is the whole pipeline
    (evidence -> weights -> predictions) bitwise order-invariant?
Uses Exp1 stream seed 0 (100 tasks, 20k samples), configs AEN0_S (tile, 3 levels, L=4, lam=1) and AEN0_hat
(3 levels, L=1, lam=0.1) exactly as in proposals/X1/proto/exp1.py.
"""
import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "proposals", "X1", "proto"))
from aen import AEN, TilingFamily  # noqa: E402  (read-only import of the target's code)
from streams import stream_lowdim  # noqa: E402

t0 = time.time()
seed = 0
S = stream_lowdim(seed)
tasks, d = S["tasks"], S["d"]
T = len(tasks)
Xall = np.concatenate([t["Xtr"] for t in tasks]); yall = np.concatenate([t["ytr"] for t in tasks])
Xte = np.concatenate([t["Xte"] for t in tasks])[:4000]
CONFIGS = {"AEN0_S_tile": dict(widths=[0.5, 0.25, 0.125], L=4, kind="tile", lam=1.0),
           "AEN0_hat": dict(widths=[0.5, 0.25, 0.125], L=1, kind="hat", lam=0.1)}


def fam(c):
    return TilingFamily("base", np.eye(d), np.zeros(d), np.ones(d), c["widths"], c["L"], seed=seed * 101 + 1,
                        kind=c["kind"])


def canon(m):
    """permutation p with canonical position j <- model index p[j] (keys sorted by repr)."""
    keys = sorted(m.index.keys(), key=repr)
    p = np.array([m.index[k] for k in keys], dtype=np.int64)
    return keys, p


def canon_state(m):
    keys, p = canon(m)
    A = m.A.tocsr()[p][:, p].tocsr(); A.sort_indices()
    return keys, A, m.b[p].copy()


def cmp_arr(a, b):
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape:
        return {"shape_mismatch": [list(a.shape), list(b.shape)]}
    neq = a != b
    den = np.maximum(np.abs(a), 1e-300)
    return {"n": int(a.size), "n_bitwise_different": int(np.sum(neq)),
            "max_abs_diff": float(np.max(np.abs(a - b))) if a.size else 0.0,
            "max_rel_diff": float(np.max(np.abs(a - b) / den)) if a.size else 0.0}


def cmp_csr(A, B):
    if A.shape != B.shape or not (np.array_equal(A.indptr, B.indptr) and np.array_equal(A.indices, B.indices)):
        return {"structure_equal": False}
    r = cmp_arr(A.data, B.data); r["structure_equal"] = True
    return r


def cg_cold(A, b, lam, x0=None, rtol=1e-12):
    D = A.shape[0]
    M = (A + lam * sp.identity(D, format="csr")).tocsr()
    diag = M.diagonal()
    pre = spla.LinearOperator((D, D), matvec=lambda v: v / diag)
    x0 = np.zeros(D) if x0 is None else x0
    w, info = spla.cg(M, b, x0=x0, rtol=rtol, atol=0.0, maxiter=20000, M=pre)
    return w, info


def predict_with(m, keys, w_can, X):
    """predict using canonical weights mapped into m's index space."""
    w = np.zeros(m.n_feat)
    for j, k in enumerate(keys):
        w[m.index[k]] = w_can[j]
    Phi = m.features(X, grow=False)
    return Phi @ w[: Phi.shape[1]]


def predict_canonical(m, keys, w_can, X):
    """prediction with the sparse dot product summed in CANONICAL column order (registry-order independent)."""
    _, p = canon(m)
    Phi = m.features(X, grow=False)
    Phi = Phi.tocsc()[:, p].tocsr()
    Phi.sort_indices()
    return Phi @ w_can


def fsum_evidence(m, X, y):
    """exactly rounded (order-independent) evidence via math.fsum, in canonical key order."""
    keys, p = canon(m)
    inv = np.empty(m.n_feat, dtype=np.int64); inv[p] = np.arange(len(p))
    Phi = m.features(X, grow=False).tocoo()
    col = inv[Phi.col]
    # b: contributions phi_i(x_n) * y_n, grouped by canonical column
    contrib = Phi.data * y[Phi.row]
    order = np.lexsort((contrib, col))  # deterministic grouping; fsum itself is order-independent
    cs, vs = col[order], contrib[order]
    bounds = np.flatnonzero(np.diff(cs)) + 1
    b = np.zeros(len(p))
    for seg_c, seg_v in zip(np.split(cs, bounds), np.split(vs, bounds)):
        b[seg_c[0]] = math.fsum(seg_v.tolist())
    # A: contributions phi_i phi_j per sample (all pairs within a row)
    Phi_r = sp.csr_matrix((Phi.data, (Phi.row, col)), shape=(len(y), len(p)))
    Phi_r.sort_indices()
    R_, C_, V_ = [], [], []
    for i in range(len(y)):
        s, e = Phi_r.indptr[i], Phi_r.indptr[i + 1]
        c = Phi_r.indices[s:e]; v = Phi_r.data[s:e]
        R_.append(np.repeat(c, len(c))); C_.append(np.tile(c, len(c))); V_.append(np.outer(v, v).ravel())
    R_ = np.concatenate(R_); C_ = np.concatenate(C_); V_ = np.concatenate(V_)
    lin = R_ * len(p) + C_
    order = np.lexsort((V_, lin))
    lin, V_ = lin[order], V_[order]
    bounds = np.flatnonzero(np.diff(lin)) + 1
    ent = []
    for seg_l, seg_v in zip(np.split(lin, bounds), np.split(V_, bounds)):
        ent.append((seg_l[0], math.fsum(seg_v.tolist())))
    ent = np.array(ent)
    li = ent[:, 0].astype(np.int64)
    A = sp.csr_matrix((ent[:, 1], (li // len(p), li % len(p))), shape=(len(p), len(p)))
    A.sort_indices()
    return keys, A, b


OUT = {"seed": seed, "n_samples": int(len(yall)), "configs": {}}
perm = np.random.default_rng(seed + 999).permutation(T)
for name, c in CONFIGS.items():
    R = {}
    # --- three presentation orders / groupings
    m_orig = AEN([fam(c)], lam=c["lam"])
    for i, tk in enumerate(tasks):
        m_orig.observe(tk["Xtr"], tk["ytr"])
        if (i + 1) % 10 == 0:
            m_orig.solve()  # warm-started CG along the stream, as in the experiments (evaluated after tasks)
    w_warm_native = m_orig.w.copy()
    m_perm = AEN([fam(c)], lam=c["lam"])
    for i in perm:
        m_perm.observe(tasks[i]["Xtr"], tasks[i]["ytr"])
    m_chunk = AEN([fam(c)], lam=c["lam"])
    for s in range(0, len(yall), 7):
        m_chunk.observe(Xall[s:s + 7], yall[s:s + 7])
    k_o, A_o, b_o = canon_state(m_orig)
    k_p, A_p, b_p = canon_state(m_perm)
    k_c, A_c, b_c = canon_state(m_chunk)
    R["n_features"] = int(m_orig.n_feat)
    R["same_key_set"] = (k_o == k_p == k_c)
    R["registry_index_of_same_key_differs_orig_vs_perm"] = int(sum(m_orig.index[k] != m_perm.index[k] for k in k_o))
    R["evidence_A_orig_vs_perm"] = cmp_csr(A_o, A_p)
    R["evidence_b_orig_vs_perm"] = cmp_arr(b_o, b_p)
    R["evidence_A_orig_vs_chunk7"] = cmp_csr(A_o, A_c)
    R["evidence_b_orig_vs_chunk7"] = cmp_arr(b_o, b_c)

    # --- merge associativity of three replicas (each with its own registry), key-wise addition
    thirds = [range(0, 33), range(33, 66), range(66, 100)]
    reps = []
    for rg in thirds:
        m = AEN([fam(c)], lam=c["lam"])
        for i in rg:
            m.observe(tasks[i]["Xtr"], tasks[i]["ytr"])
        kk, p = canon(m)
        Au = m.A.tocoo()
        inv = {m.index[k]: k for k in kk}
        dA = {}
        for r_, c_, v_ in zip(Au.row, Au.col, Au.data):
            dA[(inv[r_], inv[c_])] = v_
        db = {k: m.b[m.index[k]] for k in kk}
        reps.append((dA, db))

    def merge(x, y):
        oA = dict(x[0]); ob = dict(x[1])
        for k, v in y[0].items():
            oA[k] = oA.get(k, 0.0) + v
        for k, v in y[1].items():
            ob[k] = ob.get(k, 0.0) + v
        return oA, ob
    m1 = merge(merge(reps[0], reps[1]), reps[2])
    m2 = merge(reps[0], merge(reps[1], reps[2]))
    m3 = merge(merge(reps[2], reps[0]), reps[1])
    kb = sorted(m1[1]); kA = sorted(m1[0], key=repr)
    R["merge_b_(r1+r2)+r3_vs_r1+(r2+r3)"] = cmp_arr([m1[1][k] for k in kb], [m2[1][k] for k in kb])
    R["merge_b_(r1+r2)+r3_vs_(r3+r1)+r2"] = cmp_arr([m1[1][k] for k in kb], [m3[1][k] for k in kb])
    R["merge_A_(r1+r2)+r3_vs_r1+(r2+r3)"] = cmp_arr([m1[0][k] for k in kA], [m2[0][k] for k in kA])
    # duplicate delivery of one replica's state
    md = merge(m1, reps[1])
    R["merge_duplicate_delivery_b_max_rel_change"] = float(max(abs(md[1][k] - m1[1][k]) / max(abs(m1[1][k]), 1e-300)
                                                             for k in kb if k in reps[1][1]))

    # --- solves
    w_o, info_o = cg_cold(A_o, b_o, c["lam"])
    w_o2, _ = cg_cold(A_o, b_o, c["lam"])
    w_p, info_p = cg_cold(A_p, b_p, c["lam"])
    # native (non-canonical) column order of the permuted model, mapped back to canonical order
    _, pp = canon(m_perm)
    w_pn, _ = cg_cold(m_perm.A, m_perm.b, c["lam"])
    w_pn_can = w_pn[pp]
    # warm-started weights of the original stream mapped to canonical order, and a final warm solve
    _, po = canon(m_orig)
    m_orig.dirty = True
    m_orig.solve()
    w_warm_can = m_orig.w[po]
    R["cg_info"] = [int(info_o), int(info_p)]
    R["w_same_system_twice"] = cmp_arr(w_o, w_o2)
    R["w_orig_vs_perm_evidence_canonical_cold"] = cmp_arr(w_o, w_p)
    R["w_perm_evidence_canonical_vs_native_column_order"] = cmp_arr(w_p, w_pn_can)
    R["w_cold_vs_warm_started_same_evidence"] = cmp_arr(w_o, w_warm_can)
    pr_o = predict_with(m_orig, k_o, w_o, Xte)
    pr_p = predict_with(m_orig, k_o, w_p, Xte)
    pr_w = predict_with(m_orig, k_o, w_warm_can, Xte)
    R["pred_orig_vs_perm_canonical_cold"] = cmp_arr(pr_o, pr_p)
    R["pred_cold_vs_warm"] = cmp_arr(pr_o, pr_w)

    # --- batch invariance of predictions with fixed weights
    m_orig.w = np.zeros(m_orig.n_feat)
    for j, k in enumerate(k_o):
        m_orig.w[m_orig.index[k]] = w_o[j]
    m_orig.dirty = False
    nb = 1000
    pb = m_orig.predict(Xte[:nb])
    ps = np.array([m_orig.predict(Xte[i:i + 1])[0] for i in range(nb)])
    p_rev = m_orig.predict(Xte[:nb][::-1])[::-1]
    R["pred_batch_vs_single"] = cmp_arr(pb, ps)
    R["pred_batch_vs_reversed_batch"] = cmp_arr(pb, p_rev)
    fm = m_orig.families[0]
    U_b = fm.coords(Xte[:nb]); U_s = np.vstack([fm.coords(Xte[i:i + 1]) for i in range(nb)])
    R["coords_batch_vs_single"] = cmp_arr(U_b, U_s)

    # --- constructive fix: canonical order + exactly rounded accumulation
    t1 = time.time()
    order_perm = np.concatenate([np.arange(i * 200, (i + 1) * 200) for i in perm])
    kf1, Af1, bf1 = fsum_evidence(m_orig, Xall, yall)
    kf2, Af2, bf2 = fsum_evidence(m_perm, Xall[order_perm], yall[order_perm])
    R["fix_fsum_same_keys"] = (kf1 == kf2)
    R["fix_fsum_A_orig_vs_perm"] = cmp_csr(Af1, Af2)
    R["fix_fsum_b_orig_vs_perm"] = cmp_arr(bf1, bf2)
    wf1, _ = cg_cold(Af1, bf1, c["lam"]); wf2, _ = cg_cold(Af2, bf2, c["lam"])
    R["fix_fsum_w_orig_vs_perm"] = cmp_arr(wf1, wf2)
    R["fix_fsum_pred_orig_vs_perm"] = cmp_arr(predict_with(m_orig, kf1, wf1, Xte), predict_with(m_perm, kf2, wf2, Xte))
    R["fix_fsum_pred_orig_vs_perm_canonical_dot_order"] = cmp_arr(predict_canonical(m_orig, kf1, wf1, Xte[:2000]),
                                                                  predict_canonical(m_perm, kf2, wf2, Xte[:2000]))
    R["fix_fsum_vs_native_b_max_rel"] = cmp_arr(bf1, b_o)["max_rel_diff"]
    R["fix_seconds"] = time.time() - t1
    OUT["configs"][name] = R
    print(name, json.dumps(R, indent=1), flush=True)

OUT["cpu_seconds"] = time.process_time(); OUT["wall_seconds"] = time.time() - t0
OUT["env"] = {"numpy": np.__version__, "scipy": sp.__name__ and __import__("scipy").__version__,
              "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS")}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "R2-NUM_on_X1_float_order.json"), "w") as f:
    json.dump(OUT, f, indent=1)
