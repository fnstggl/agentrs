"""Tests of the R6-CONFIRM layout-given baselines (experiments/R6-PLAN/learners/r6lb.py), their byte rule
(experiments/R6-PLAN/r6sizing.py) and the R6 driver's learner-child import path (experiments/R6-PLAN/drive6.py)."""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = os.path.join(ROOT, "experiments", "R6-PLAN")
sys.path.insert(0, PLAN)
sys.path.insert(0, os.path.join(PLAN, "learners"))

import r6lb  # noqa: E402

EB4 = "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
EB3 = "[x(4), e(6)]"
PS4 = {"in_dim": 21, "out_dim": 3, "kind": "regression"}
PS3 = {"in_dim": 10, "out_dim": 2, "kind": "regression"}


def _data(ps, n, seed=0):
    r = np.random.default_rng(seed)
    return r.standard_normal((n, ps["in_dim"])), r.standard_normal((n, ps["out_dim"]))


def test_parse_layouts():
    lay = r6lb.parse_layout(EB4, 21, 3)
    assert lay["kind"] == "slots" and len(lay["slots"]) == 3
    assert lay["slots"][1] == {"mech": [3, 4, 5], "ctx": [13, 14, 15, 16], "out": [1]}
    lay = r6lb.parse_layout(EB3, 10, 2)
    assert lay["slots"] == [{"mech": [0, 1, 2, 3], "ctx": [4, 5, 6, 7, 8, 9], "out": [0, 1]}]
    with pytest.raises(ValueError):
        r6lb.parse_layout(EB4, 20, 3)
    with pytest.raises(ValueError):
        r6lb.parse_layout("[s(3), a(2), ctx(9)]", 14, 3)
    with pytest.raises(ValueError):
        r6lb.parse_layout(None, 10, 2)


@pytest.mark.parametrize("ps,xl", [(PS4, EB4), (PS3, EB3)])
def test_ridgeL_equals_joint_ridge_on_tensor_features(ps, xl):
    from clr.analytic import ridge_joint
    L = r6lb.build(ps, arm="ridgeL", x_layout=xl, width=24, lam=0.5, seed=3)
    X, Y = _data(ps, 96)
    for s in range(0, 96, 16):
        L.observe(X[s:s + 16], Y[s:s + 16])
    lay = L.lay["slots"]
    # explicit features slot by slot, rows stacked slot-major
    Z, T = [], []
    for i in range(len(X)):
        for sl in lay:
            p = L.fmap(X[i:i + 1, sl["mech"]])[0]
            g = np.concatenate([X[i, sl["ctx"]], [1.0]])
            Z.append(np.outer(p, g).reshape(-1))
            T.append(Y[i, sl["out"]])
    W = ridge_joint(np.array(Z), np.array(T), 0.5)
    Xq, _ = _data(ps, 8, seed=1)
    ref = np.zeros((8, ps["out_dim"]))
    for i in range(8):
        for sl in lay:
            p = L.fmap(Xq[i:i + 1, sl["mech"]])[0]
            g = np.concatenate([Xq[i, sl["ctx"]], [1.0]])
            ref[i, sl["out"]] = np.outer(p, g).reshape(-1) @ W
    np.testing.assert_allclose(L.predict(Xq), ref, rtol=1e-8, atol=1e-9)
    assert L.F == 25 * (len(lay[0]["ctx"]) + 1)


def _roundtrip(L_new, L_old, ps, xl, more=True):
    from clr.verify import load_state, save_state
    d = tempfile.mkdtemp()
    p = os.path.join(d, "s.npz")
    save_state(L_old.state_dict(), p)
    L_new.load_state_dict(load_state(p))
    Xq, _ = _data(ps, 7, seed=5)
    assert np.array_equal(L_new.predict(Xq), L_old.predict(Xq))
    if more:
        X, Y = _data(ps, 32, seed=9)
        for L in (L_new, L_old):
            L.observe(X[:16], Y[:16])
            L.observe(X[16:], Y[16:])
        assert np.array_equal(L_new.predict(Xq), L_old.predict(Xq))


@pytest.mark.parametrize("arm,kw", [("ridgeL", {"width": 16}), ("replayL", {"hidden": [16, 16], "budget": 40}),
                                    ("knnL", {"capacity": 50, "k": 3})])
def test_state_roundtrip_bitwise(arm, kw):
    for ps, xl in ((PS4, EB4), (PS3, EB3)):
        if arm == "knnL" and xl == EB3:
            continue
        L = r6lb.build(ps, arm=arm, x_layout=xl, seed=2, **kw)
        X, Y = _data(ps, 64)
        for s in range(0, 64, 16):
            L.observe(X[s:s + 16], Y[s:s + 16])
        _roundtrip(r6lb.build(ps, arm=arm, x_layout=xl, seed=2, **kw), L, ps, xl)


def test_replayL_shares_weights_across_slots_and_starts_ungated():
    L = r6lb.build(PS4, arm="replayL", x_layout=EB4, hidden=[16, 16], budget=20, seed=0)
    net = L.net
    assert float(net.gate.weight.abs().sum()) == 0.0 and bool((net.gate.bias == 1.0).all())
    X, _ = _data(PS4, 5)
    perm_in = np.concatenate([np.r_[3:6], np.r_[0:3], np.r_[6:9], np.r_[13:17], np.r_[9:13], np.r_[17:21]])
    P, Pp = L.predict(X), L.predict(X[:, perm_in])              # swap slots 0 and 1 (x and cue blocks)
    np.testing.assert_allclose(Pp[:, [1, 0, 2]], P, rtol=0, atol=1e-6)
    # gate opens with training (the multiplicative path is trainable)
    Xt, Yt = _data(PS4, 64, seed=3)
    for s in range(0, 64, 16):
        L.observe(Xt[s:s + 16], Yt[s:s + 16])
    assert float(net.gate.weight.abs().sum()) > 0.0


def test_knnL_k1_returns_stored_slot_targets():
    L = r6lb.build(PS4, arm="knnL", x_layout=EB4, capacity=1000, k=1, seed=0)
    X, Y = _data(PS4, 40)
    L.observe(X, Y)
    np.testing.assert_allclose(L.predict(X[:6]), Y[:6].astype(np.float32), rtol=0, atol=1e-6)
    assert L.inner.size == 120                                    # 40 rows x 3 slots


@pytest.mark.parametrize("ps,xl,arms", [(PS4, EB4, ("ridgeL", "replayL", "knnL")), (PS3, EB3, ("ridgeL", "replayL"))])
def test_byte_rule_respects_budget_over_a_long_stream(ps, xl, arms):
    import r6sizing
    from clr.evalx.accounting import measure_state
    B = 256 * 1024
    for arm in arms:
        kw = r6sizing.size_for_budget_L(ps, arm, B, xl)
        L = r6lb.build(ps, arm=arm, x_layout=xl, seed=0, **kw)
        X, Y = _data(ps, 3000, seed=4)
        for s in range(0, 3000, 16):
            L.observe(X[s:s + 16], Y[s:s + 16])
        b = measure_state(L.state_dict())["state_bytes"]
        assert b <= B, (arm, kw, b)
        assert b >= 0.8 * B or arm == "ridgeL", (arm, kw, b)       # the knob uses most of the budget


def test_learner_child_imports_r6lb_through_the_r6_driver(tmp_path):
    """drive6 appends experiments/R6-PLAN/learners to the evalx learner child's PYTHONPATH (process isolation)."""
    import drive6  # noqa: F401  (installs the env hook)
    from clr.evalx.learner_proc import LearnerHandle
    h = LearnerHandle(str(tmp_path / "scratch"), isolation="process", timeout=120)
    try:
        info = h.start("r6lb:build", {"arm": "ridgeL", "x_layout": EB3, "width": 8}, PS3)
        assert info["name"].startswith("ridgeL")
        X, Y = _data(PS3, 16)
        h.call("observe", event={"x": X, "y": Y})
        y = h.call("predict", x=X[:3])["y"]
        assert np.asarray(y).shape == (3, 2)
    finally:
        h.kill()
