"""Tests for clr.baselines (EVAL-P5): every arm builds from the public spec, learns, round-trips its state bitwise
through clr.verify save/load in a fresh object, respects the byte rule as the evaluator measures it, and the
declared grids respect the equal tuning budget.

    PYTHONPATH=src taskset -c 48 env OMP_NUM_THREADS=1 /workspace/venvs/clr/bin/python -m pytest -q \
        -p no:cacheprovider tests/test_baselines.py
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

from clr.baselines import ARMS, build
from clr.baselines.grids import GRIDS, N_CONFIGS
from clr.baselines.layouts import layout_from_x_layout
from clr.baselines.sizing import measured, size_for_budget
from clr.evalx.accounting import measure_state
from clr.verify import load_state, save_state

REG = {"in_dim": 6, "out_dim": 2, "kind": "regression"}
CLS = {"in_dim": 6, "out_dim": 4, "kind": "classification"}


def _data(ps, n=96, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, ps["in_dim"]))
    if ps["kind"] == "classification":
        y = (x[:, 0] > 0).astype(int) + 2 * (x[:, 1] > 0).astype(int)
    else:
        y = np.stack([np.sin(x[:, 0]) + x[:, 1], x[:, 2] * x[:, 3]], 1)
    return x, y


def _small(arm):
    return {"replay": {"hidden": [16, 16], "budget": 50}, "derpp": {"hidden": [16, 16], "budget": 50},
            "ridge": {"width": 32}, "ridge_disc": {"width": 32, "gamma": 0.99}, "knn": {"capacity": 60, "k": 3},
            "hashmap": {"capacity": 60, "sig_bits": 8}, "fresh": {"hidden": [16, 16]},
            "joint": {"hidden": [16, 16], "retrain_every": 1, "joint_epochs": 1}, "mech": {}}[arm]


@pytest.mark.parametrize("arm", [a for a in ARMS if a != "mech"])
@pytest.mark.parametrize("ps", [REG, CLS], ids=["reg", "cls"])
def test_arm_learns_and_restores_bitwise(arm, ps):
    x, y = _data(ps)
    L = build(ps, arm=arm, seed=3, **_small(arm))
    for s in range(0, 64, 16):
        L.observe(x[s:s + 16], y[s:s + 16])
        if arm in ("fresh", "joint") and s == 32:
            L.end_task()
    p1 = np.asarray(L.predict(x[64:]))
    assert p1.shape == (32, ps["out_dim"]) and np.isfinite(p1).all()
    d = tempfile.mkdtemp()
    path = os.path.join(d, "s.npz")
    save_state(L.state_dict(), path)
    L2 = build(ps, arm=arm, seed=3, **_small(arm))
    L2.load_state_dict(load_state(path))
    assert np.array_equal(np.asarray(L2.predict(x[64:])), p1)          # bitwise after restore
    L.observe(x[64:80], y[64:80])
    L2.observe(x[64:80], y[64:80])                                       # training continues identically
    assert np.array_equal(np.asarray(L2.predict(x[80:])), np.asarray(L.predict(x[80:])))
    r = L.resources()
    assert isinstance(r.get("persistent_bytes"), (int, float))


def test_memory_arms_answer_from_storage():
    x, y = _data(CLS, n=40)
    for arm in ("knn", "hashmap"):
        L = build(CLS, arm=arm, seed=0, capacity=100, **({"k": 1} if arm == "knn" else {"sig_bits": 24}))
        L.observe(x, y)
        acc = (np.asarray(L.predict(x)).argmax(1) == y).mean()
        # kNN: exact recall; hash map: sign-LSH buckets ignore the norm, so rare collisions overwrite (by design)
        assert acc == 1.0 if arm == "knn" else acc >= 0.9


def test_ridge_gamma_one_is_exact_joint_and_discount_forgets():
    from clr.analytic import ridge_joint
    x, y = _data(REG, n=80)
    L = build(REG, arm="ridge", seed=0, width=24, lam=0.5)
    for s in range(0, 80, 16):
        L.observe(x[s:s + 16], y[s:s + 16])
    Z = L.fmap(x)
    W = ridge_joint(Z, y, 0.5)
    assert np.allclose(L.predict(x), Z @ W, atol=1e-9)
    D = build(REG, arm="ridge_disc", seed=0, width=24, lam=0.5, gamma=0.9)
    for s in range(0, 80, 16):
        D.observe(x[s:s + 16], y[s:s + 16])
    assert not np.allclose(D.predict(x), L.predict(x), atol=1e-6)
    assert L.resources()["regenerable_bytes"] == 8 * (6 * 24 + 24)


@pytest.mark.parametrize("arm", ["ridge", "replay", "derpp", "knn", "hashmap"])
def test_sizing_rule_respects_budget_as_measured(arm):
    B = 64 * 1024
    kn = size_for_budget(REG, arm, B)
    b = measured(REG, arm, kn, n_fill=400)                              # filled well past the first event
    assert b <= B
    knob = {"ridge": "width", "replay": "budget", "derpp": "budget", "knn": "capacity", "hashmap": "capacity"}[arm]
    bigger = dict(kn)
    bigger[knob] = int(kn[knob] * 1.05) + 2
    assert measured(REG, arm, bigger, n_fill=400) > B                  # the rule takes (nearly) the largest knob


def test_grids_equal_tuning_budget():
    assert set(ARMS) <= set(GRIDS)                                      # + candidate arms (R5-DEC-1)
    assert all(len(g) == N_CONFIGS == 8 for g in GRIDS.values())        # exactly 8 configurations per arm


def test_mech_layouts_from_public_strings():
    lay = layout_from_x_layout("[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]")
    assert lay == {"shared": [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
                   "ctx_chunks": [[9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]], "ctx_map": [0, 1, 2]}
    assert layout_from_x_layout("[x_1..x_3 (3 each), cue_1..cue_3 (0 each)]") == \
        {"shared": [[0, 1, 2], [3, 4, 5], [6, 7, 8]]}
    lay9 = layout_from_x_layout("[s(6), a(2), ctx(18)]")
    assert lay9["inputs"] == list(range(8)) and len(lay9["ctx_chunks"]) == 6
    assert layout_from_x_layout("[s(6), a(2), ctx(0)]") == {"inputs": list(range(8))}
    assert layout_from_x_layout(None) is None
    with pytest.raises(ValueError):
        layout_from_x_layout("[x(4), e(14)]")


def test_measured_bytes_count_buffer_and_optimizer():
    L = build(REG, arm="replay", seed=0, hidden=[16, 16], budget=100)
    x, y = _data(REG)
    L.observe(x[:16], y[:16])
    m = measure_state(L.state_dict())
    n_par = 6 * 16 + 16 + 16 * 16 + 16 + 16 * 2 + 2
    buf = 100 * (6 + 2) * 4 + 100 * 8                                   # x, y float32 + int64 task counter
    assert m["array_bytes"] >= 4 * 3 * n_par + buf                       # params + Adam moments + buffer


def test_knn_topk_equals_stable_argsort_bitwise():
    from clr.baselines.memory import _stable_topk
    rng = np.random.default_rng(0)
    d = rng.integers(0, 6, (200, 50)).astype(float)          # many exact ties
    for k in (1, 3, 7, 20):
        assert np.array_equal(_stable_topk(d, k), np.argsort(d, axis=1, kind="stable")[:, :k])
    d = rng.standard_normal((100, 300))
    assert np.array_equal(_stable_topk(d, 5), np.argsort(d, axis=1, kind="stable")[:, :5])
