"""Tests for clr.neural (IMPL-N). Run: PYTHONPATH=src python -m pytest -q tests/test_neural.py  (< 2 min, 2 threads)."""
from __future__ import annotations

import os
import pickle
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch

from clr import BOUNDARIES, ORACLE, RunConfig, run_stream, streams
from clr.core import Stream, Task
from clr.neural import (EWC, GPM, OGD, PNN, REGISTRY, AdamGnT, FineTune, FrozenRetrieval, Joint, effective_rank,
                        feature_diagnostics,
                        gem_project, make, set_threads)

set_threads(1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SMALL = dict(hidden=(16, 16), seed=3)
CFG = RunConfig(batch_size=8, epochs=2, curve_points=2)


def tiny_cls() -> Stream:
    return streams.gaussian_class_incremental(n_tasks=3, classes_per_task=2, in_dim=8, n_train=24, n_test=16, seed=5)


def tiny_reg() -> Stream:
    return streams.compositional_nonlinear(n_tasks=3, n_train=24, n_test=16, n_heldout=0, seed=5)


def _setting(key):
    return ORACLE if key == "pnn" else BOUNDARIES


def _preds(L, s: Stream, key: str):
    return [L.predict(t.x_test, task_id=(t.task_id if key == "pnn" else None)) for t in s.tasks]


@pytest.mark.parametrize("kind", ["cls", "reg"])
@pytest.mark.parametrize("key", sorted(REGISTRY))
def test_runs_roundtrips_and_continues_identically(key, kind):
    s = tiny_cls() if kind == "cls" else tiny_reg()
    L = make(key, s, **SMALL)
    r = run_stream(L, s, _setting(key), CFG)
    assert r.R.shape == (3, 3) and np.isfinite(r.R).all()
    res = L.resources()
    for k in ("n_params_total", "n_params_active", "persistent_bytes", "stored_samples", "train_flops", "notes"):
        assert k in res
    assert res["persistent_bytes"] > 0
    d = L.diagnostics(s.tasks[0].x_test)
    for k in ("dormant_frac", "dead_frac", "eff_rank", "weight_norm", "grad_norm"):
        assert k in d
    # save -> (pickle, as across a restart) -> load into a freshly constructed learner -> identical predictions
    sd = pickle.loads(pickle.dumps(L.state_dict()))
    L2 = make(key, s, **SMALL)
    L2.load_state_dict(sd)
    for a, b in zip(_preds(L, s, key), _preds(L2, s, key)):
        assert np.array_equal(a, b)
    # ... and identical behaviour when training continues (optimiser, buffers and RNG states were restored)
    t = s.tasks[1]
    tid = 1 if key == "pnn" else None
    for LL in (L, L2):
        LL.observe(t.x_train[:8], t.y_train[:8], task_id=tid)
        LL.observe(t.x_train[8:16], t.y_train[8:16], task_id=tid)
        LL.end_task(tid)
        LL.observe(t.x_train[16:24], t.y_train[16:24], task_id=tid)
    for a, b in zip(_preds(L, s, key), _preds(L2, s, key)):
        assert np.array_equal(a, b)


def test_fresh_process_reload(tmp_path):
    """State saved here, loaded in a separate python process: predictions must be bit-identical."""
    s = tiny_cls()
    keys = ["replay", "ewc", "gpm_disp", "pnn", "experts", "cbp"]
    expected = {}
    for k in keys:
        L = make(k, s, **SMALL)
        run_stream(L, s, _setting(k), CFG)
        with open(tmp_path / f"{k}.pkl", "wb") as f:
            pickle.dump(L.state_dict(), f)
        expected[k] = _preds(L, s, k)
    with open(tmp_path / "expected.pkl", "wb") as f:
        pickle.dump(expected, f)
    script = textwrap.dedent(f"""
        import pickle, numpy as np, sys
        sys.path.insert(0, {os.path.join(ROOT, 'src')!r})
        from clr import streams
        from clr.neural import make, set_threads
        set_threads(1)
        s = streams.gaussian_class_incremental(n_tasks=3, classes_per_task=2, in_dim=8, n_train=24, n_test=16, seed=5)
        exp = pickle.load(open({str(tmp_path / 'expected.pkl')!r}, 'rb'))
        for k, preds in exp.items():
            L = make(k, s, hidden=(16, 16), seed=3)
            L.load_state_dict(pickle.load(open({str(tmp_path)!r} + '/' + k + '.pkl', 'rb')))
            for t, p in zip(s.tasks, preds):
                q = L.predict(t.x_test, task_id=(t.task_id if k == 'pnn' else None))
                assert np.array_equal(p, q), k
        print('OK')
    """)
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120,
                         env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    assert out.returncode == 0 and "OK" in out.stdout, out.stderr[-2000:]


def test_same_seed_same_result():
    s = tiny_reg()
    for key in ("mir", "derpp", "gem", "cbp", "experts"):
        r1 = run_stream(make(key, s, **SMALL), s, BOUNDARIES, CFG)
        r2 = run_stream(make(key, s, **SMALL), s, BOUNDARIES, CFG)
        assert np.array_equal(r1.R, r2.R), key


# ---------------------------------------------------------------------------------------------------------------------
# Exact protection by displacement projection (directive §8)
# ---------------------------------------------------------------------------------------------------------------------
def _subspace_stream(in_dim=8, sub=3, n=24, seed=0) -> Stream:
    """Task 0: inputs in a 3-d subspace, target W0 x; task 1: full-dimensional inputs, a different target. A linear
    model can fit task 1 on the orthogonal complement only partially, so unconstrained training changes task-0
    outputs."""
    r = np.random.default_rng(seed)
    U = np.linalg.qr(r.standard_normal((in_dim, sub)))[0]
    W0, W1 = r.standard_normal((in_dim, 2)), r.standard_normal((in_dim, 2))
    x0 = r.standard_normal((n, sub)) @ U.T
    x0t = r.standard_normal((n, sub)) @ U.T
    x1, x1t = r.standard_normal((n, in_dim)), r.standard_normal((n, in_dim))
    tasks = [Task(0, "regression", x0, x0 @ W0, x0t, x0t @ W0), Task(1, "regression", x1, x1 @ W1, x1t, x1t @ W1)]
    return Stream("subspace", tasks, in_dim, 2, "regression")


def _protected_drift(learner, s: Stream, steps=60):
    t0, t1 = s.tasks
    for i in range(0, len(t0.x_train), 8):
        learner.observe(t0.x_train[i:i + 8], t0.y_train[i:i + 8])
    learner.end_task()
    p_train, p_test = learner.predict(t0.x_train), learner.predict(t0.x_test)
    w_before = learner._flat_params().clone()
    loss_before = float(((learner.predict(t1.x_train) - t1.y_train) ** 2).mean())
    for k in range(steps):
        i = (8 * k) % len(t1.x_train)
        learner.observe(t1.x_train[i:i + 8], t1.y_train[i:i + 8])
    moved = float((learner._flat_params() - w_before).norm())
    loss_after = float(((learner.predict(t1.x_train) - t1.y_train) ** 2).mean())
    drift = max(np.abs(learner.predict(t0.x_train) - p_train).max(), np.abs(learner.predict(t0.x_test) - p_test).max())
    return drift, moved, loss_before, loss_after


@pytest.mark.parametrize("cls", [GPM, OGD])
def test_displacement_projection_is_exact_on_linear_model(cls):
    s = _subspace_stream()
    kw = dict(hidden=(), optimizer="adam", lr=0.05, dtype="float64", seed=1)
    extra = dict(threshold=1.0, gpm_samples=64) if cls is GPM else dict(ogd_samples=64, outputs="all")
    for proj in ("disp", "both"):
        L = cls(8, 2, "regression", proj=proj, **kw, **extra)
        drift, moved, lb, la = _protected_drift(L, s)
        assert moved > 1e-2 and la < 0.9 * lb          # it did learn task 1
        assert drift < 1e-10, (proj, drift)             # task-0 outputs unchanged
        cur = L.diagnostics(s.tasks[0].x_test)["protected_component_current"]
        assert cur["ratio_max"] < 1e-12                 # measured component of the applied displacement
    # the published variant (project the raw gradient) under Adam does NOT protect the outputs (directive §8)
    Lg = cls(8, 2, "regression", proj="grad", **kw, **extra)
    drift_g, _, _, _ = _protected_drift(Lg, s)
    cur_g = Lg.diagnostics(s.tasks[0].x_test)["protected_component_current"]
    assert drift_g > 1e-4 and cur_g["ratio_max"] > 1e-3
    # with plain SGD (no momentum) projecting the gradient IS projecting the displacement
    Ls = cls(8, 2, "regression", proj="grad", **{**kw, "optimizer": "sgd", "lr": 0.05}, **extra)
    drift_s, _, _, _ = _protected_drift(Ls, s)
    assert drift_s < 1e-10


def test_gpm_disp_exact_on_mlp_and_saturation_logged():
    s = _subspace_stream()
    L = GPM(8, 2, "regression", proj="disp", threshold=1.0, gpm_samples=64, hidden=(64,), optimizer="adam",
            lr=0.01, dtype="float64", seed=2)
    _, moved, _, _ = _protected_drift(L, s)
    assert moved > 1e-2
    # layer 0 protects span{[x, 1] : x in a 3-d subspace} = 4 of 9 augmented dims; layer 1 < full
    sat = L.saturation_log[-1]
    assert len(sat) == 2 and 0 < sat[0] <= 4 / 9 + 1e-12 and 0 < sat[1] < 1


def test_gpm_disp_exact_on_mlp_protected_samples():
    s = _subspace_stream(n=16)
    t0, t1 = s.tasks
    L = GPM(8, 2, "regression", proj="disp", threshold=1.0, gpm_samples=64, hidden=(64,), optimizer="adam",
            lr=0.01, dtype="float64", seed=2)
    for i in range(0, 16, 8):
        L.observe(t0.x_train[i:i + 8], t0.y_train[i:i + 8])
    L.end_task()
    p = L.predict(t0.x_train)
    for k in range(40):
        i = (8 * k) % 16
        L.observe(t1.x_train[i:i + 8], t1.y_train[i:i + 8])
    assert np.abs(L.predict(t0.x_train) - p).max() < 1e-9


# ---------------------------------------------------------------------------------------------------------------------
# PNN, Joint, GEM solver, diagnostics, AdamGnT
# ---------------------------------------------------------------------------------------------------------------------
def test_pnn_frozen_columns_bit_identical():
    s = tiny_cls()
    L = PNN(s.in_dim, s.out_dim, "classification", **SMALL)
    snap, pred0 = None, None

    def on_row(t, row):
        nonlocal snap, pred0
        if t == 0:
            snap = {k: v.clone() for k, v in L.net[0].state_dict().items()}
            pred0 = L.predict(s.tasks[0].x_test, task_id=0)

    run_stream(L, s, ORACLE, CFG, on_row=on_row)
    assert len(L.net) == 3
    for k, v in L.net[0].state_dict().items():
        assert torch.equal(v, snap[k]), k
    assert np.array_equal(L.predict(s.tasks[0].x_test, task_id=0), pred0)
    assert "ORACLE" in L.resources()["notes"]


def test_joint_beats_finetune_on_conflict_free_toy():
    """Two conflict-free tasks (class-incremental Gaussian clusters; a global linear map on two input subspaces):
    joint retraining on all data must end at least as good as sequential fine-tuning."""
    s = streams.gaussian_class_incremental(n_tasks=2, classes_per_task=2, in_dim=8, n_train=32, n_test=40, seed=1)
    cfg = RunConfig(batch_size=8, epochs=4, curve_points=1)
    rj = run_stream(Joint(8, 4, "classification", joint_epochs=4, hidden=(32,), lr=0.03, seed=0), s, BOUNDARIES, cfg)
    rf = run_stream(FineTune(8, 4, "classification", hidden=(32,), lr=0.03, seed=0), s, BOUNDARIES, cfg)
    assert rj.R[-1].mean() >= rf.R[-1].mean() + 0.2, (rj.R[-1], rf.R[-1])
    s2 = streams.linear_subspaces(n_tasks=2, in_dim=8, out_dim=2, sub_dim=2, n_train=32, seed=0)
    rj = run_stream(Joint(8, 2, "regression", joint_epochs=4, hidden=(32,), lr=0.01, seed=0), s2, BOUNDARIES, cfg)
    rf = run_stream(FineTune(8, 2, "regression", hidden=(32,), lr=0.01, seed=0), s2, BOUNDARIES, cfg)
    assert rj.R[-1].mean() >= rf.R[-1].mean(), (rj.R[-1], rf.R[-1])


def test_gem_qp_matches_primal_projection():
    from scipy.optimize import minimize
    r = np.random.default_rng(0)
    for _ in range(5):
        G = r.standard_normal((4, 12))
        g = -G.sum(0) + 0.3 * r.standard_normal(12)   # violates constraints
        gt = gem_project(g, G, margin=0.0, eps=1e-12)
        assert (G @ gt >= -1e-7).all()
        sol = minimize(lambda z: 0.5 * ((z - g) ** 2).sum(), g, jac=lambda z: z - g,
                       constraints=[{"type": "ineq", "fun": lambda z: G @ z, "jac": lambda z: G}], method="SLSQP",
                       options={"ftol": 1e-14, "maxiter": 500})
        assert np.allclose(gt, sol.x, atol=1e-5)


def test_diagnostics_detect_dead_units_and_rank():
    H = torch.zeros(50, 4, dtype=torch.float64)
    H[:, 0] = torch.rand(50, dtype=torch.float64) + 1
    H[:, 1] = torch.rand(50, dtype=torch.float64) + 1
    d = feature_diagnostics([H], tau=0.1)
    assert d["dead_frac"][0] == 0.5 and d["dormant_frac"][0] == 0.5
    assert abs(effective_rank(torch.eye(5)) - 5.0) < 1e-9


def test_adam_gnt_matches_adam_without_resets():
    torch.manual_seed(0)
    w1 = torch.nn.Parameter(torch.randn(5, 3, dtype=torch.float64))
    w2 = torch.nn.Parameter(w1.detach().clone())
    o1, o2 = torch.optim.Adam([w1], lr=1e-2), AdamGnT([w2], lr=1e-2)
    for _ in range(20):
        for w, o in ((w1, o1), (w2, o2)):
            o.zero_grad()
            ((w ** 3).sum() + (w * w).sum()).backward()
            o.step()
    assert torch.allclose(w1, w2, atol=1e-12)


def test_exact_fisher_matches_brute_force():
    s = streams.gaussian_class_incremental(n_tasks=2, in_dim=5, seed=1)
    E = EWC(5, 4, "classification", hidden=(7,), dtype="float64", seed=0)
    X = torch.as_tensor(s.tasks[0].x_train[:10])
    F1 = E.fisher(X)
    Fb = torch.zeros_like(F1)
    for x in X:
        p = torch.softmax(E.net(x[None])[0], 0).detach()
        for c in range(4):
            E.net.zero_grad()
            torch.log_softmax(E.net(x[None])[0], 0)[c].backward()
            g = torch.cat([q.grad.reshape(-1) for q in E.net.parameters()])
            Fb += p[c] * g * g
    assert torch.allclose(F1, Fb / len(X), atol=1e-14)


def test_joint_and_knn_store_each_distinct_sample_once():
    s = tiny_cls()
    cfg = RunConfig(batch_size=8, epochs=3, curve_points=1)
    for L in (Joint(s.in_dim, s.out_dim, "classification", **SMALL),
              FrozenRetrieval(s.in_dim, s.out_dim, "classification", **SMALL),
              FrozenRetrieval(s.in_dim, s.out_dim, "classification", budget=30, **SMALL)):
        run_stream(L, s, BOUNDARIES, cfg)
        n = sum(len(t.x_train) for t in s.tasks)
        assert L.stored_samples() == min(n, L.budget if getattr(L, "budget", 0) > 0 else n)
