"""Exactness tests for Architecture A (clr.analytic). Run: PYTHONPATH=src python -m pytest -q tests/test_analytic.py"""
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

from clr import BOUNDARIES, TASK_FREE, RunConfig, run_stream, streams
from clr.analytic import (AnalyticLearner, CholeskyRLS, ExpandableRidge, FeatureMap, RidgeStats, RLSInverse,
                          ridge_joint)


def _data(n=400, d=24, k=3, seed=0):
    r = np.random.default_rng(seed)
    return r.standard_normal((n, d)), r.standard_normal((n, k))


@pytest.mark.parametrize("lam", [1e-3, 1.0, 100.0])
def test_incremental_equals_joint_any_chunking(lam):
    Z, Y = _data()
    Wj = ridge_joint(Z, Y, lam)
    r = np.random.default_rng(1)
    for _ in range(3):
        st = RidgeStats(Z.shape[1], Y.shape[1], lam)
        cuts = np.sort(r.choice(np.arange(1, len(Z)), 17, replace=False))
        for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(Z)]):
            st.update(Z[a:b], Y[a:b])
        assert np.linalg.norm(st.W - Wj) / np.linalg.norm(Wj) < 1e-10


def test_order_invariance():
    Z, Y = _data()
    a = RidgeStats(Z.shape[1], 3, 1.0)
    b = RidgeStats(Z.shape[1], 3, 1.0)
    a.update(Z, Y)
    p = np.random.default_rng(3).permutation(len(Z))
    for i in range(0, len(Z), 7):
        b.update(Z[p[i:i + 7]], Y[p[i:i + 7]])
    assert np.allclose(a.W, b.W, rtol=0, atol=1e-11)


def test_rls_variants_match_joint_float64():
    Z, Y = _data(n=200, d=16)
    Wj = ridge_joint(Z, Y, 1.0)
    inv, ch = RLSInverse(16, 3, 1.0), CholeskyRLS(16, 3, 1.0)
    for i in range(0, 200, 5):
        inv.update(Z[i:i + 5], Y[i:i + 5])
        ch.update(Z[i:i + 5], Y[i:i + 5])
    assert np.linalg.norm(inv.W - Wj) / np.linalg.norm(Wj) < 1e-9
    assert np.linalg.norm(ch.W - Wj) / np.linalg.norm(Wj) < 1e-10


def test_forgetting_factor_matches_weighted_joint():
    Z, Y = _data(n=120, d=10)
    g = 0.97
    st = RidgeStats(10, 3, 0.5, gamma=g)
    for i in range(0, 120, 11):
        st.update(Z[i:i + 11], Y[i:i + 11])
    w = g ** np.arange(119, -1, -1)
    Wj = ridge_joint(Z, Y, 0.5, weights=w)
    assert np.linalg.norm(st.W - Wj) / np.linalg.norm(Wj) < 1e-10


def test_analytic_learner_task_free_equals_joint_on_stream():
    s = streams.compositional_nonlinear(n_tasks=20, seed=2)
    L = AnalyticLearner(FeatureMap("relu", s.in_dim, 256, seed=5), s.out_dim, lam=2.0)
    run_stream(L, s, TASK_FREE, RunConfig(batch_size=13))
    Z = np.concatenate([L.fmap(t.x_train) for t in s.tasks])
    Y = np.concatenate([t.y_train for t in s.tasks])
    Wj = ridge_joint(Z, Y, 2.0)
    assert np.linalg.norm(L.stats.W - Wj) / np.linalg.norm(Wj) < 1e-9


def test_expandable_backfill_equals_joint_on_concatenated_features():
    s = streams.compositional_nonlinear(n_tasks=12, seed=4)
    E = ExpandableRidge(s.in_dim, s.out_dim, 64, mode="backfill", lam=1.0, auto_expand_every=150, seed=3)
    run_stream(E, s, BOUNDARIES, RunConfig(batch_size=16))
    X = np.concatenate([t.x_train for t in s.tasks])
    Y = np.concatenate([t.y_train for t in s.tasks])
    Wj = ridge_joint(E._Z(X), Y, 1.0)
    assert len(E.groups) > 3
    assert np.linalg.norm(E.stats.W - Wj) / np.linalg.norm(Wj) < 1e-9


def test_zeropad_is_not_joint_equivalent():
    """Counterexample pinned as a test: zero-padding old statistics changes the solution (DIRECTIVE §9)."""
    s = streams.compositional_nonlinear(n_tasks=12, seed=4)
    E = ExpandableRidge(s.in_dim, s.out_dim, 64, mode="zeropad", lam=1.0, auto_expand_every=150, seed=3)
    run_stream(E, s, BOUNDARIES, RunConfig(batch_size=16))
    X = np.concatenate([t.x_train for t in s.tasks])
    Y = np.concatenate([t.y_train for t in s.tasks])
    Wj = ridge_joint(E._Z(X), Y, 1.0)
    assert np.linalg.norm(E.stats.W - Wj) / np.linalg.norm(Wj) > 1e-2


def test_feature_map_hash_guard():
    fm = FeatureMap("rff", 5, 32, seed=9)
    c = fm.config()
    assert FeatureMap.from_config(c).content_hash() == c["sha"]
    c2 = dict(c, seed=10)
    with pytest.raises(RuntimeError):
        FeatureMap.from_config(c2)


def test_fresh_process_reload_bit_identical(tmp_path):
    s = streams.gaussian_class_incremental(n_tasks=4, seed=1)
    L = AnalyticLearner(FeatureMap("relu", s.in_dim, 128, seed=2), s.out_dim, classification=True)
    run_stream(L, s, TASK_FREE, RunConfig(batch_size=20))
    X = np.concatenate([t.x_test for t in s.tasks])
    ref = L.predict(X)
    p = tmp_path / "state.pkl"
    with open(p, "wb") as f:
        pickle.dump({"sd": L.state_dict(), "X": X, "in": s.in_dim, "out": s.out_dim}, f)
    code = ("import pickle,sys,numpy as np\n"
            "from clr.analytic import AnalyticLearner, FeatureMap\n"
            f"d=pickle.load(open({str(p)!r},'rb'))\n"
            "fm=FeatureMap.from_config(d['sd']['fmap'])\n"
            "L=AnalyticLearner(fm,d['out'],classification=True)\n"
            "L.load_state_dict(d['sd'])\n"
            "np.save(sys.argv[1], L.predict(d['X']))\n")
    out = tmp_path / "pred.npy"
    env = dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(__file__), "..", "src"))
    subprocess.run([sys.executable, "-c", code, str(out)], check=True, env=env)
    assert np.array_equal(np.load(out), ref)
