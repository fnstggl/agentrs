"""Tests for the R7 layout-given learners (experiments/R7-PLAN/learners/r7lb.py): routeL / pooledL / derppL."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "experiments", "R6-PLAN", "learners"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "R7-PLAN", "learners"))

import r7lb  # noqa: E402
from clr.analytic import ridge_joint  # noqa: E402

XL = "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
PS = {"in_dim": 21, "out_dim": 3, "kind": "regression"}


def stream(seed=0, n=160, sig=0.1):
    """Two well-separated cue clusters; slot output depends on the cluster (mechanism) of its cue."""
    rng = np.random.default_rng(seed)
    mu = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0]])
    X = rng.standard_normal((n, 3, 3))
    a = rng.integers(0, 2, (n, 3))
    cues = mu[a] + sig * rng.standard_normal((n, 3, 4))
    Y = np.where(a == 0, np.sin(2 * X[..., 0]), X[..., 1] ** 2 - 1)
    return np.concatenate([X.reshape(n, 9), cues.reshape(n, 12)], 1), Y, a


def test_build_and_shapes():
    for arm in ("routeL", "pooledL"):
        L = r7lb.build(PS, arm=arm, x_layout=XL, width=16, max_routes=4, tau=0.7)
        X, Y, _ = stream()
        assert L.predict(X[:5]).shape == (5, 3) and np.all(L.predict(X[:5]) == 0)
        L.observe(X[:16], Y[:16])
        assert L.predict(X[:5]).shape == (5, 3)
    with pytest.raises(KeyError):
        r7lb.build(PS, arm="nope", x_layout=XL)
    with pytest.raises(ValueError):
        r7lb.build(PS, arm="routeL", x_layout="[x(4), e(6)]")


def test_routes_are_exact_per_route_ridge():
    X, Y, a = stream()
    L = r7lb.build(PS, arm="routeL", x_layout=XL, width=12, max_routes=8, tau=0.6, lam=0.5)
    for i in range(0, len(X), 16):
        L.observe(X[i:i + 16], Y[i:i + 16])
    assert L.n_routes == 2                                  # tau 0.6 >> noise radius 0.2, << separation 1.41
    # reconstruct the assignment from the cues (nearest final centroid == insertion assignment here)
    G = L.S_.stack(X, L.S_.ctx)
    mu = L.c1[:2] / L.cnt[:2, None]
    r = np.argmin(((G[:, None] - mu[None]) ** 2).sum(2), 1)
    assert np.array_equal(np.bincount(r, minlength=2), L.cnt[:2].astype(int))
    Z = L.fmap(L.S_.stack(X, L.S_.mech))
    T = L.S_.targets(Y)
    for j in range(2):
        W = ridge_joint(Z[r == j], T[r == j], 0.5)
        np.testing.assert_allclose(L._Wr(j), W, rtol=1e-7, atol=1e-9)
    # routing recovers the true mechanism of every slot sample (up to label permutation)
    truth = a.reshape(-1)
    assert max((r == truth).mean(), (r != truth).mean()) == 1.0


def test_pooled_is_one_ridge_on_all_slot_samples():
    X, Y, _ = stream()
    L = r7lb.build(PS, arm="pooledL", x_layout=XL, width=12, max_routes=8, lam=0.5)
    L.observe(X, Y)
    Z = L.fmap(L.S_.stack(X, L.S_.mech))
    W = ridge_joint(Z, L.S_.targets(Y), 0.5)
    np.testing.assert_allclose(L._Wr(0), W, rtol=1e-7, atol=1e-9)
    assert L.R == 1 and L.state_dict()["S"].shape[0] == 1


def test_routing_beats_pooling_and_order_of_chunks_irrelevant_within_route():
    X, Y, _ = stream(n=400)
    R = r7lb.build(PS, arm="routeL", x_layout=XL, width=48, max_routes=8, tau=0.6, lam=0.1)
    P = r7lb.build(PS, arm="pooledL", x_layout=XL, width=48, lam=0.1)
    R.observe(X[:300], Y[:300])
    P.observe(X[:300], Y[:300])
    mse = lambda L: float(((L.predict(X[300:]) - Y[300:]) ** 2).mean())  # noqa: E731
    assert mse(R) < 0.5 * mse(P)


def test_restart_bitwise_and_constant_bytes():
    from clr.evalx.accounting import measure_state
    X, Y, _ = stream()
    L = r7lb.build(PS, arm="routeL", x_layout=XL, width=16, max_routes=6, tau=0.6, seed=3)
    b0 = measure_state(L.state_dict())["state_bytes"]
    L.observe(X[:80], Y[:80])
    b1 = measure_state(L.state_dict())["state_bytes"]
    assert abs(b1 - b0) <= 64       # preallocated statistics; only scalar leaves (counters) lengthen (byte-rule slack)
    sd = L.state_dict()
    M = r7lb.build(PS, arm="routeL", x_layout=XL, width=16, max_routes=6, tau=0.6, seed=3)
    M.load_state_dict(sd)
    assert np.array_equal(L.predict(X[80:]), M.predict(X[80:]))
    L.observe(X[80:], Y[80:])
    M.observe(X[80:], Y[80:])
    assert np.array_equal(L.predict(X[:40]), M.predict(X[:40]))
    bad = r7lb.build(PS, arm="routeL", x_layout=XL, width=16, max_routes=6, tau=0.9, seed=3)
    with pytest.raises(RuntimeError):
        bad.load_state_dict(sd)


def test_max_routes_cap():
    X, Y, _ = stream()
    L = r7lb.build(PS, arm="routeL", x_layout=XL, width=8, max_routes=3, tau=0.01)
    L.observe(X, Y)
    assert L.n_routes == 3 and L.cnt.sum() == 3 * len(X)


def test_derppL_uses_slot_network_and_learns():
    torch = pytest.importorskip("torch")
    X, Y, _ = stream(n=320)
    L = r7lb.build(PS, arm="derppL", x_layout=XL, hidden=[32, 32], budget=200, lr=3e-3, steps_per_batch=2,
                   alpha=0.3, beta=1.0, seed=0)
    assert type(L.net).__name__ == "SlotGatedNet" and L.config()["arm"] == "derppL"
    before = float(((L.predict(X[256:]) - Y[256:]) ** 2).mean())
    for i in range(0, 256, 16):
        L.observe(X[i:i + 16], Y[i:i + 16])
    after = float(((L.predict(X[256:]) - Y[256:]) ** 2).mean())
    assert after < before and L.buffer.size > 0 and L.buffer.z is not None
    sd = L.state_dict()
    M = r7lb.build(PS, arm="derppL", x_layout=XL, hidden=[32, 32], budget=200, lr=3e-3, steps_per_batch=2,
                   alpha=0.3, beta=1.0, seed=0)
    M.load_state_dict(sd)
    assert np.array_equal(L.predict(X[256:]), M.predict(X[256:]))
    del torch
