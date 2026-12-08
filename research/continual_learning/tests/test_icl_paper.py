"""Pins the exactness claims of the paper-exact ICL reproductions (src/clr/icl/paper.py).

Tolerances are derived from conditioning (results/icl/DERIVATIONS.md §D3): a sequential ICL run accumulates a
first-order error  err <= C * u * (D_t + kappa_joint)  where D_t = sum of accepted step condition numbers
kappa_s = ||X_s|| / s_min_kept(X_s K_{s-1}) (tracked by the learner as `.drift`) and kappa_joint is the condition number
of the stacked data (error of the float64 joint reference itself). C = n (dimension) is a generous constant: the
measured ratio err / (u (D + kappa)) is O(1) (REPORT §E1).
"""
import numpy as np
import pytest

from clr.icl.linalg import joint_minnorm, orth_basis, orth_error, subspace_sin, unit_roundoff
from clr.icl.paper import (DualCPCA, ICLMatrixFactorization, ICLRegression, ICLRegressionSpan, TolConfig, ogd_task)
from clr.icl.streams import clr_tasks, cmf_tasks


def _run(core, d):
    for X, Y in zip(d["X"], d["Y"]):
        core.update(X, Y)
    return core


def _bound(core, J, n, dtype):
    return n * unit_roundoff(dtype) * (core.drift + J["kappa"])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("form", ["null", "span"])
def test_clr_equals_joint_minnorm(dtype, form):
    n, r = 32, 16
    d = clr_tasks(n_tasks=300, n=n, k=2, intrinsic_rank=r, task_rank=2, m=4, seed=3)
    core = ICLRegression(n, 2, dtype, TolConfig(c_drift=32.0)) if form == "null" else \
        ICLRegressionSpan(n, 2, dtype, TolConfig(c_drift=8.0))
    _run(core, d)
    J = joint_minnorm(d["X"], d["Y"])
    w = np.asarray(core.w, np.float64)
    assert core.rank == J["rank"] == r                                   # rank decisions exact
    err = np.linalg.norm(w - J["W"]) / np.linalg.norm(J["W"])
    assert err <= _bound(core, J, n, dtype), (err, _bound(core, J, n, dtype))
    # historical retention on every task's training constraints (relative residual)
    ret = max(np.linalg.norm(X @ w - Y) / np.linalg.norm(Y) for X, Y in zip(d["X"], d["Y"]))
    assert ret <= _bound(core, J, n, dtype), ret
    if form == "null":
        assert subspace_sin(np.asarray(core.K, np.float64), J["K"]) <= _bound(core, J, n, dtype)
        assert orth_error(core.K) <= n * unit_roundoff(dtype) * 10


def test_clr_long_stream_1000_tasks_float64():
    n, r = 64, 32
    d = clr_tasks(n_tasks=1000, n=n, k=1, intrinsic_rank=r, task_rank=2, m=4, seed=11)
    span = _run(ICLRegressionSpan(n, 1, np.float64, TolConfig(c_drift=8.0)), d)
    null = _run(ICLRegression(n, 1, np.float64, TolConfig(c_drift=32.0)), d)
    J = joint_minnorm(d["X"], d["Y"])
    for core in (span, null):
        assert core.rank == r
        err = np.linalg.norm(core.w - J["W"]) / np.linalg.norm(J["W"])
        assert err < 1e-12 and err <= _bound(core, J, n, np.float64)
        ret = max(np.linalg.norm(X @ core.w - Y) / np.linalg.norm(Y) for X, Y in zip(d["X"], d["Y"]))
        assert ret < 1e-12
    # the two storage forms are the same solution set: same min-norm element, complementary subspaces
    assert np.linalg.norm(span.w - null.w) / np.linalg.norm(span.w) < 1e-12
    assert np.linalg.norm(span.U.T @ null.K) < 1e-12


def test_prop4_multitask_stationarity():
    """Prop. 4: under Assumption 1 the ICL solution minimises sum_i alpha_i L_i for ANY alpha_i > 0."""
    d = clr_tasks(n_tasks=50, n=24, k=1, intrinsic_rank=12, task_rank=3, m=4, seed=5)
    core = _run(ICLRegressionSpan(24, 1), d)
    rng = np.random.default_rng(0)
    for _ in range(5):
        alpha = rng.uniform(0.01, 100.0, len(d["X"]))
        g = sum(a * X.T @ (X @ core.w - Y) for a, X, Y in zip(alpha, d["X"], d["Y"]))
        scale = sum(a * np.linalg.norm(X) ** 2 for a, X in zip(alpha, d["X"])) * np.linalg.norm(core.w)
        assert np.linalg.norm(g) / scale < 1e-13


def test_prop6_ogd_converges_to_icl():
    """Prop. 6 / App. C: OGD (Eq. 9) started at w_hat_{t-1} with projector K_{t-1} K_{t-1}^T converges to w_hat_t."""
    d = clr_tasks(n_tasks=12, n=24, k=1, intrinsic_rank=20, task_rank=3, m=4, seed=2)
    core = ICLRegression(24, 1, tol=TolConfig(c_drift=32.0))
    n_checked = 0
    for X, Y in zip(d["X"], d["Y"]):
        w_prev, K_prev = core.w.copy(), core.K.copy()
        info = core.update(X, Y)
        if info["rho"] == 0:      # task inside the learned span: ICL makes no step; X K is rounding noise and an
            continue              # OGD step size 1/||X K||^2 would amplify it (same hazard as a 0-threshold SVD)
        w_ogd, dist = ogd_task(w_prev, K_prev, X, Y, iters=3000, ref=core.w)
        assert dist[-1] < 1e-9, dist[-1]
        n_checked += 1
    assert n_checked >= 6


def test_example1_past_equals_present_and_detection():
    """Example 1: parallel, non-intersecting G_1, G_2 -> K_2 = K_1 (stuck on task 1); the gap L_2(w_2) - c_2 > 0
    certifies the violation of Assumption 1 at the moment it happens."""
    X = np.array([[1.0, 0.0, 0.0]])
    core = ICLRegression(3, 1)
    core.update(X, np.array([[1.0]]))
    w1, K1 = core.w.copy(), core.K.copy()
    info = core.update(X, np.array([[2.0]]))
    assert np.allclose(core.w, w1) and subspace_sin(core.K, K1) < 1e-15
    assert abs(info["gap"] - 1.0) < 1e-12 and info["c_t"] < 1e-24


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_cmf_equals_joint_and_dual(dtype):
    n, r = 64, 12
    c = cmf_tasks(n_tasks=400, n=n, intrinsic_rank=r, cols=5, seed=7)
    M = ICLMatrixFactorization(n, dtype, TolConfig(c_drift=8.0), passes=2)
    B = DualCPCA(n, dtype, TolConfig(c_drift=8.0))
    for Y in c["Y"]:
        M.update(Y)
        B.update(Y)
    Ys = np.hstack(c["Y"])
    Kj = orth_basis(Ys, Ys.shape[1] * np.finfo(float).eps * np.linalg.norm(Ys, 2))
    u = unit_roundoff(dtype)
    assert M.rank == B.rank == Kj.shape[1] == r
    assert subspace_sin(np.asarray(M.K, np.float64), Kj) <= n * u * (M.drift + 10)
    assert max(M.residual(Y) for Y in c["Y"]) <= n * u * (M.drift + 10)
    assert orth_error(M.K) <= 10 * n * u
    # primal grows, dual shrinks, together they are a complete orthonormal basis
    assert np.linalg.norm(np.asarray(M.K, np.float64).T @ np.asarray(B.B, np.float64)) <= n * u * (M.drift + B.drift + 10)


def test_cmf_remark4_no_new_parameters_for_known_subspace():
    rng = np.random.default_rng(0)
    U = np.linalg.qr(rng.standard_normal((30, 4)))[0]
    M = ICLMatrixFactorization(30, passes=2)
    M.update(U @ rng.standard_normal((4, 6)))
    assert M.rank == 4
    for _ in range(50):
        info = M.update(U @ rng.standard_normal((4, 3)))
        assert info["rho"] == 0
    assert M.rank == 4


def test_cmf_noise_calibrated_threshold():
    """Machine threshold expands on noise (rank -> ambient); the noise threshold tracks the intrinsic rank."""
    c = cmf_tasks(n_tasks=200, n=64, intrinsic_rank=8, cols=5, noise=1e-3, seed=1)
    Mm = ICLMatrixFactorization(64, passes=2, tol=TolConfig(c_drift=8.0))
    Mn = ICLMatrixFactorization(64, passes=2, tol=TolConfig(mode="noise", sigma=1e-3, z=3.0, c_drift=8.0))
    for Y in c["Y"]:
        Mm.update(Y)
        Mn.update(Y)
    assert Mm.rank == 64
    assert Mn.rank == 8
    assert subspace_sin(Mn.K, c["Ustar"]) < 0.05


def test_gram_anchoring_exact_on_late_novelty_stream():
    """Late-novelty stream (new directions keep arriving as small fractions of the input energy): the sequentially
    grown basis drifts multiplicatively (REPORT E1b); re-anchoring on the Gram statistic keeps the run exact."""
    d = clr_tasks(n_tasks=300, n=64, k=2, intrinsic_rank=48, task_rank=2, m=16, late_novelty=True, seed=0)
    core = _run(ICLRegressionSpan(64, 2, np.float64, TolConfig(c_drift=8.0), anchor="gram"), d)
    J = joint_minnorm(d["X"], d["Y"])
    assert core.rank == J["rank"] == 48
    assert np.linalg.norm(core.w - J["W"]) / np.linalg.norm(J["W"]) < 1e-8
    E = d["Ustar"]
    assert np.linalg.norm(core.U - E @ (E.T @ core.U), 2) < 1e-9
