"""Tests for REHAB-C (cam_rehab/C/rehab_c). Research copy only; nothing here imports live CAM."""
from __future__ import annotations

import copy
import hashlib
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (os.path.join(ROOT, "cam_rehab", "common"), os.path.join(ROOT, "src"), os.path.join(ROOT, "cam_rehab", "C"),
          os.path.join(ROOT, "cam_rehab", "B")):
    if p not in sys.path:
        sys.path.insert(0, p)

torch.set_num_threads(1)


class _H:
    def __init__(self, a):
        self.a = a
        self.calls = []

    def call(self, m, p=None):
        self.calls.append((m, p))
        return getattr(self.a, m)(p)


# ------------------------------------------------------------------------------------------------ tasks
def test_markov_unwithheld_equals_rehab_a_evaluator():
    from camrehab.envs import EnvConfig, Evaluator
    from rehab_c.tasks import TaskEvaluator
    a = Evaluator(EnvConfig(regime="informative"), n_families=1, sealed_seed=8_000_003, family_offset=3)
    b = TaskEvaluator("markov", 8_000_003, family_offset=3, withhold_label=False)
    ra, rb = np.random.default_rng(5), np.random.default_rng(5)
    for _ in range(5):
        pa, pb = a._episode_params(0, ra), b._episode_params(0, rb)
        assert pa["tau"] == pb["tau"] and np.array_equal(pa["props"], pb["props"]) and np.array_equal(pa["s0"], pb["s0"])
    assert a.references(0, 6, "eval") == b.references(0, 6, "eval")


def test_family_label_withheld_and_regime_silent():
    from camrehab.agents import FrozenAgent
    from rehab_c.tasks import TaskEvaluator
    ev = TaskEvaluator("recurring", 123, family_offset=1)
    h = _H(FrozenAgent(seed=0))
    h.call("begin_run", {"run_id": "r", "family": ev.labels[0]})
    for r in (0, 1):
        ev.set_regime(r)
        ev.run_block(h, 0, 2)
    fams = {p["family"] for m, p in h.calls if m == "begin_episode"}
    ids = {p["episode_id"] for m, p in h.calls if m == "begin_episode"}
    assert fams == {"task"} and all("fam" not in i and "r1" not in i for i in ids)
    # regime 1 reverses the action effect
    S = np.zeros((1, ev.world.n_full)); S[0, :4] = 0.3
    A = np.array([[0.7, -0.4]])
    s0 = ev._step_full(0, S[0], A, 1.0)
    s1 = ev._step_full(0, S[0], -A, 1.0)
    assert np.allclose(ev._step_full(0, S[0], A, ev.sign(1)), s1) and not np.allclose(s0, s1)


def test_silent_rare_phase_unreachable_and_binary():
    from rehab_c.tasks import TaskEvaluator, learning_schedule
    ev = TaskEvaluator("silent_rare", 77, family_offset=0)
    assert learning_schedule("silent_rare", 120, 30) == [0, 0, 1, 1]
    rng = np.random.default_rng(0)
    p = ev._episode_params(0, rng)
    assert abs(p["tau"]) >= 3.2 and p["goal"][4] == p["tau"]
    o = ev._outcome(p, np.zeros(4), np.zeros(4) + 0.01)
    assert o["new"] == o["success"] == 0.0


def test_labworld_copy_is_byte_identical_and_signed_outcomes():
    path = os.path.join(ROOT, "cam_rehab", "C", "labworld_c8db8c48a", "diagnostics", "world.py")
    b = open(path, "rb").read()
    assert hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() == "946eba5fc143fa69d923dd77e9397db87fc797a8"
    from camrehab.agents import FrozenAgent
    from rehab_c.labtask import H_DEC, LabTaskEvaluator
    ev = LabTaskEvaluator(sealed_seed=5, family_offset=0, target=30)
    h = _H(FrozenAgent(seed=0))
    h.call("begin_run", {"run_id": "r", "family": "task"})
    ev.run_block(h, 0, 1)
    ver = [e for m, p in h.calls if m == "verified" for e in p]
    assert sorted(e["t"] for e in ver) == list(range(H_DEC))
    assert sum(e["r_obj"] for e in ver) <= 1


# ------------------------------------------------------------------------------------------------ rehab
def _drive(agent, task="markov", n=3, seed=11):
    from rehab_c.tasks import TaskEvaluator
    ev = TaskEvaluator(task, seed, family_offset=0)
    h = _H(agent)
    if agent.n_runs == 0:
        h.call("begin_run", {"run_id": "run0", "family": ev.labels[0]})
    ev.run_block(h, 0, n)
    return ev, h


def test_rehab_governed_equals_ungoverned_and_detects_bypass():
    from rehab_b.operator import BypassError
    from rehab_c.agents_c import make_agent_c
    a = make_agent_c("rehab", seed=0, rehab_cfg={"governed": True})
    b = make_agent_c("rehab", seed=0, rehab_cfg={"governed": False})
    _drive(a)
    _drive(b)
    assert a.weights_sha() == b.weights_sha()
    assert a.analytic.digest_view()["post"]["G"]["mu"].tolist() == b.analytic.digest_view()["post"]["G"]["mu"].tolist()
    with torch.no_grad():                                   # a write outside the operator
        next(a.model.parameters()).add_(1e-3)
    with pytest.raises(BypassError):
        a.begin_episode({"episode_id": "x", "family": "task", "goal": np.zeros(6, np.float32),
                         "obs": np.zeros(4, np.float32), "time": 0.0})


def test_rehab_operator_covers_global_rng_and_mode_flags():
    """REHAB-VERIFY B1's two undetected bypasses (unsealed Python RNG; train/eval flag flip) are detected here."""
    import random
    from rehab_b.operator import BypassError
    from rehab_c.agents_c import make_agent_c
    a = make_agent_c("rehab", seed=5)
    _drive(a, n=1)
    ev_info = {"episode_id": "y", "family": "task", "goal": np.zeros(6, np.float32), "obs": np.zeros(4, np.float32),
               "time": 0.0}
    random.random()                                         # global Python RNG consumed between events
    with pytest.raises(BypassError):
        a.begin_episode(ev_info)
    a.gov.op.adopt("test reset")
    a.model.eval()                                          # mode flag flip, no tensor changes
    with pytest.raises(BypassError):
        a.begin_episode(ev_info)


def test_rehab_evaluation_has_empty_write_set():
    from rehab_b.operator import BypassError
    from rehab_c.agents_c import make_agent_c
    a = make_agent_c("rehab", seed=1)
    ev, h = _drive(a, n=2)
    ev.heldout_eval(h, 0, 2)                                # write-free evaluation passes
    a.set_mode({"learning": False, "explore": False})
    a.lcl_state.r_n += 1                                    # learned (betting) state written during evaluation
    with pytest.raises(BypassError):
        a.set_mode({"learning": True, "explore": True})


def test_information_gate_skips_in_sparse_regime():
    from rehab_c.agents_c import make_agent_c
    a = make_agent_c("rehab", seed=2, rehab_cfg={"governed": False})
    _drive(a, task="sparse", n=4)
    g = a.diagnostics()["gate"]
    assert g["skipped"] > 0 and g["per_decision_skipped"] > 0


def test_analytic_head_is_joint_posterior_and_version_checked():
    from rehab_b.analytic_head import IncompatibleFeatureVersion, joint_nig_posterior
    from rehab_c.agents_c import make_agent_c
    a = make_agent_c("rehab", seed=3, rehab_cfg={"governed": False})
    _drive(a, n=4)
    rows = [(r, y) for r, y in a.archive.items if not r.is_val]
    phi = a.analytic.snap.phi([r for r, _ in rows], only_chosen=True)[:, 0]
    yG = np.array([y["G"] for _, y in rows])
    h = a.analytic.heads["G"]
    ref = joint_nig_posterior(phi, yG, h.prior)
    assert np.allclose(ref["mu"], h.post["mu"], atol=1e-9)
    with torch.no_grad():
        next(a.analytic.snap.parameters()).add_(1e-4)
    with pytest.raises(IncompatibleFeatureVersion):
        a.analytic.snap.check()


def test_lineage_refusal_rolls_back_to_promoted_state_with_moments():
    from rehab_c.agents_c import make_agent_c
    a = make_agent_c("rehab", seed=4, rehab_cfg={"governed": False})
    _drive(a, n=4)
    L = a.learner
    row = L.promote("test", "task")
    assert row["promoted"] and L.lineage_state is not None
    snap = L.lineage_state.obj
    with torch.no_grad():
        for p in a.model.parameters():
            p.add_(0.5)
    L.lgate.decide = lambda caps: type("D", (), {"promoted": False, "reasons": ["forced"], "drops": {}})()
    row = L.promote("test2", "task")
    assert not row["promoted"] and row.get("rolled_back")
    for n, p in a.model.named_parameters():
        assert torch.equal(p, snap["model"][n])
    st = L.optimizers["experiential"].state_dict()["state"]
    assert len(st) == len(snap["opt"]["experiential"]["state"])


# ------------------------------------------------------------------------------------------------ REX
def test_rex_readout_exact_and_persistence(tmp_path):
    from rehab_c.rex import RexAgent
    a = RexAgent(seed=0)
    _drive(a, n=6)
    cx = a.ctxs[a.cur]
    rows = cx.rows
    Z = a.z(np.stack([a.archive_x[i] for i in rows]))
    T = np.stack([a.archive_t[i] for i in rows])
    # tolerance equality: phi_v is a float32 encoder output (single-row vs batched BLAS differ in the last bits)
    assert np.allclose(cx.A, Z.T @ Z, atol=1e-5) and np.allclose(cx.B, Z.T @ T, atol=1e-5)
    p = str(tmp_path / "rex.pt")
    a.save(p)
    b = RexAgent(seed=0)
    b.load(p)
    X = np.random.default_rng(0).normal(size=(5, 25))
    assert np.array_equal(a._pred(a.ctxs[a.cur], a.z(X)), b._pred(b.ctxs[b.cur], b.z(X)))


# ------------------------------------------------------------------------------------------------ mech
def test_mech_gated_governed_and_write_free_evaluation():
    from rehab_c.mechagent import MechAgent
    a = MechAgent(condition="mech_gated", seed=0)
    ev, h = _drive(a, task="recurring", n=4)
    ev.heldout_eval(h, 0, 2, regime=0)
    st = a.op.stats
    assert st["committed"] > 0 and st.get("bypass_detected", 0) == 0
    assert a.ml.n_rows > 0
