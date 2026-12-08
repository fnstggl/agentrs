"""Pins the claims about the ICL learners run through clr.core.run_stream (src/clr/icl/learners.py, relaxed.py)."""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from clr import BOUNDARIES, TASK_FREE, RunConfig, run_stream
from clr.analytic import FeatureMap, ridge_joint
from clr.icl import ICLLearner, ProductEncoder, RelaxedICLLearner
from clr.icl.linalg import joint_minnorm
from clr.metrics import diag_scores, summarize
from clr.streams import linear_subspaces, mechanism_regression

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _retention_gap(r):
    """max over t >= i of |R[t, i] - diag_i| (score units)."""
    dg = diag_scores(r)
    worst = 0.0
    for k, t in enumerate(r.eval_rows):
        worst = max(worst, float(np.max(np.abs(r.R[k, : t + 1] - dg[: t + 1]))))
    return worst


@pytest.mark.parametrize("form", ["span", "null"])
def test_exact_retention_and_joint_equivalence_compatible_stream(form):
    s = linear_subspaces(n_tasks=40, noise=0.0, seed=1)
    fm = FeatureMap("identity", s.in_dim, s.in_dim)
    L = ICLLearner(fm, s.out_dim, form=form)
    r = run_stream(L, s, BOUNDARIES, RunConfig(seed=0))
    assert _retention_gap(r) < 1e-10                      # zero forgetting in score, to rounding
    sm = summarize(r)
    assert sm["acc_final_min"] > 1 - 1e-10 and abs(sm["bwt"]) < 1e-10
    J = joint_minnorm([fm(t.x_train) for t in s.tasks], [t.y_train for t in s.tasks])
    assert np.linalg.norm(L.weights() - J["W"]) / np.linalg.norm(J["W"]) < 1e-10
    res = r.resources[-1]
    assert res["stored_samples"] == 0 and res["rank"] == J["rank"]


def test_task_and_batch_granularity_coincide_without_noise():
    s = linear_subspaces(n_tasks=30, noise=0.0, seed=2)
    fm = FeatureMap("identity", s.in_dim, s.in_dim)
    A = ICLLearner(fm, s.out_dim, granularity="task")
    B = ICLLearner(fm, s.out_dim, granularity="batch")
    run_stream(A, s, BOUNDARIES, RunConfig(seed=0))
    run_stream(B, s, TASK_FREE, RunConfig(seed=0))
    assert np.linalg.norm(A.weights() - B.weights()) / np.linalg.norm(A.weights()) < 1e-10


def test_persistence_fresh_process_bitwise(tmp_path):
    s = linear_subspaces(n_tasks=20, noise=0.0, seed=3)
    fm = FeatureMap("relu", s.in_dim, 96, seed=4)
    L = ICLLearner(fm, s.out_dim)
    run_stream(L, s, BOUNDARIES, RunConfig(seed=0))
    sd = L.state_dict()
    path = tmp_path / "icl_state.npz"
    np.savez(path, U=sd["core"]["U"], C=sd["core"]["C"], x=s.tasks[0].x_test, pred=L.predict(s.tasks[0].x_test))
    code = (
        "import sys, numpy as np\n"
        "from clr.analytic import FeatureMap\n"
        "from clr.icl import ICLLearner\n"
        f"d = np.load(r'{path}')\n"
        f"L = ICLLearner(FeatureMap('relu', {s.in_dim}, 96, seed=4), {s.out_dim})\n"
        "L.core.load_state_dict({'U': d['U'], 'C': d['C'], 't': 0})\n"
        "sys.exit(0 if np.array_equal(L.predict(d['x']), d['pred']) else 1)\n")
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    assert subprocess.run([sys.executable, "-c", code], env=env).returncode == 0


def test_relaxed_learner_per_task_guarantee():
    s = linear_subspaces(n_tasks=25, noise=0.05, sub_dim=8, seed=4)
    fm = FeatureMap("identity", s.in_dim, s.in_dim)
    L = RelaxedICLLearner(fm, s.out_dim, sigma=0.05, delta=0.05)
    run_stream(L, s, BOUNDARIES, RunConfig(seed=0, curve_points=1))
    rep = L.guarantee_report()
    assert rep["n"] == 25 and rep["inflation_max"] == 1.0
    assert rep["max_ratio"] <= 1.0 + 1e-3                # L_i(w) - c_i <= eps_i for every past task


def test_contextual_product_encoder_restores_compatibility():
    """mechanism_regression with a one-hot context: incompatible for a linear map of [x, c] (ICL gets stuck, gap > 0),
    exactly compatible in the product representation c (x) [x, 1] (ICL exact, zero forgetting)."""
    s = mechanism_regression(n_tasks=30, in_dim=8, n_mech=3, context="onehot", noise=0.0, seed=5)
    flat = ICLLearner(FeatureMap("identity", s.in_dim, s.in_dim), s.out_dim, form="null")
    prod = ICLLearner(ProductEncoder(8, 3, FeatureMap("identity", 8, 8)), s.out_dim)
    rf = run_stream(flat, s, BOUNDARIES, RunConfig(seed=0))
    rp = run_stream(prod, s, BOUNDARIES, RunConfig(seed=0))
    assert max(l["gap"] for l in flat.core.log) > 1e-3          # violation of Assumption 1 detected
    assert summarize(rp)["acc_final_min"] > 1 - 1e-9 and _retention_gap(rp) < 1e-9
    assert summarize(rf)["acc_final"] < summarize(rp)["acc_final"]
