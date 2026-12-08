"""Shared helpers for the ICL numeric checks (theory/ICL/checks). Pure numpy, float64 unless stated."""
import os
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

RESULTS = []


def report(name, value, expect, ok):
    """Record and print one check line: name, measured value, expectation, PASS/FAIL."""
    tag = "PASS" if ok else "FAIL"
    line = f"[{tag}] {name}: {value} (expected: {expect})"
    RESULTS.append((tag, name))
    print(line, flush=True)
    return ok


def summary(script):
    n_fail = sum(1 for t, _ in RESULTS if t == "FAIL")
    print(f"== {script}: {len(RESULTS) - n_fail}/{len(RESULTS)} checks passed", flush=True)
    return n_fail


def orth(A, tol_rel=1e-10):
    """Orthonormal basis of range(A) with relative singular-value cutoff."""
    if A.size == 0:
        return np.zeros((A.shape[0], 0))
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    if s.size == 0 or s[0] == 0:
        return np.zeros((A.shape[0], 0))
    r = int((s > tol_rel * s[0]).sum())
    return U[:, :r]


def null_basis(M, tol_rel=1e-10, abs_tol=None):
    """Orthonormal basis (columns) of null(M) via full SVD (the paper's suggested primitive)."""
    m, k = M.shape
    if m == 0:
        return np.eye(k)
    _, s, Vt = np.linalg.svd(M, full_matrices=True)
    if abs_tol is None:
        tol = tol_rel * max(m, k) * (s[0] if s.size else 0.0)
    else:
        tol = abs_tol
    r = int((s > tol).sum())
    return Vt[r:].T


def subspace_dist(A, B):
    """sin of the largest principal angle between range(A) and range(B) (both orthonormal), computed stably as
    ||(I - A A^T) B||_2; returns 1.0 if dimensions differ."""
    if A.shape[1] != B.shape[1]:
        return 1.0
    if A.shape[1] == 0:
        return 0.0
    return float(np.linalg.norm(B - A @ (A.T @ B), 2))


def pinv_abs(M, abs_tol):
    """Pseudo-inverse with an ABSOLUTE singular-value cutoff (rank decisions must be made on the scale of the
    original data, not of the projected matrix X K, whose spectrum may be pure round-off)."""
    if M.size == 0:
        return np.zeros((M.shape[1], M.shape[0]))
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    keep = s > abs_tol
    return (Vt[keep].T / s[keep]) @ U[:, keep].T
