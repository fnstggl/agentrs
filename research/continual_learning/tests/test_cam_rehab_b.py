"""REHAB-B tests: unified learning operator (bypass detection, bitwise rollback incl. optimiser moments, buffers and
RNG, write-set and protected-set enforcement, audit-log chain, semantic equivalence with the raw CAM schedule),
evidence information measure, versioned analytic head, lineage gate, full-state persistence.

Run: PYTHONPATH=src taskset -c <cpu> /workspace/venvs/clr/bin/python -m pytest -q -p no:cacheprovider tests/test_cam_rehab_b.py
"""
from __future__ import annotations

import copy
import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "cam_rehab", "B"))

from rehab_b.camsim import CamConfig, CamLearner, RehabWorld, WorldConfig, to_batch_rows  # noqa: E402
from rehab_b.operator import (BypassError, FnValidator, LearningOperator, ProtectedWriteError,  # noqa: E402
                              UndeclaredWriteError, Verdict, verify_log)
from rehab_b.sim import Sim, build_registry, declare_cam_pathways  # noqa: E402

torch.set_num_threads(1)
WC = WorldConfig()
CC = CamConfig()


def _learner(seed=0, ema=False):
    return CamLearner(WC, CC, seed=seed, ema=ema)


def _filled(seed=0, n=24, ema=False):
    """A learner whose store holds n matured records (no learning yet)."""
    L = _learner(seed, ema)
    W = RehabWorld(WC, seed)
    rng = np.random.default_rng(seed)
    ep = 0
    while len(L.store) < n:
        for r in W.episode(rng, ep % 2, ep):
            L.store.append(dict(r, matured=True, validation=(len(L.store) % 8 == 7)))
        ep += 1
    return L


def _op(L, log=None):
    op = LearningOperator(build_registry(L), log)
    declare_cam_pathways(op)
    return op


def _frequent(L, rows=None):
    rows = rows or [i for i in range(len(L.store)) if not L.store[i]["validation"]][:12]
    return L.frequent_update(["world", "lcl", "fast_prior"], to_batch_rows(L.store, rows))


def _full(op):
    return op.registry.digests(include_unsealed=True)


# ---------------------------------------------------------------------------------------------- bypass detection
def test_direct_parameter_write_is_detected():
    L = _filled()
    op = _op(L)
    with torch.no_grad():
        L.model.world.net[1].weight[0, 0] += 1e-6           # a write outside the operator
    with pytest.raises(BypassError) as e:
        op.apply("frequent", _frequent, L)
    assert any("model.world.net.1.weight" in k for k in e.value.changed)


def test_raw_optimizer_step_outside_operator_is_detected():
    L = _filled()
    op = _op(L)
    _frequent(L)                                             # CAM-style direct update, not through the operator
    with pytest.raises(BypassError) as e:
        op.verify_sealed("after raw step")
    ch = e.value.changed
    assert any(k.startswith("param:model.") for k in ch) and any(k.startswith("opt:experiential:") for k in ch)


def test_optimizer_moment_tamper_is_detected():
    L = _filled()
    op = _op(L)
    op.apply("frequent", _frequent, L)
    st = next(iter(L.optimizers["heads"].state.values()))
    st["exp_avg"].mul_(1.0000001)
    with pytest.raises(BypassError) as e:
        op.verify_sealed()
    assert all(k.startswith("opt:heads:") for k in e.value.changed)


def test_buffer_side_effect_and_rng_consumption_are_detected():
    L = _filled()
    op = _op(L)
    L.model.train()
    L.world_loss(to_batch_rows(L.store, [0, 1, 2]))          # loss with a graph -> KindNormaliser.update
    with pytest.raises(BypassError) as e:
        op.verify_sealed()
    assert e.value.changed == ["buffer:model.normaliser.scale", "buffer:model.normaliser.seen"]
    op.adopt("test")
    L.rng.random()                                           # learner RNG consumed outside a transaction
    with pytest.raises(BypassError) as e:
        op.verify_sealed()
    assert e.value.changed == ["rng:learner_rng"]


def test_consequence_and_meta_writes_are_bypasses_in_cam_and_governed_here():
    L = _filled()
    op = _op(L)
    L.consequence_refresh(3, [7, 15])                       # CAM: own AdamW, outside the learner
    with pytest.raises(BypassError):
        op.verify_sealed()
    op.adopt("test")
    tx = op.apply("meta_policy", L.meta_policy_update, [0, 1, 2, 3])
    assert tx.committed and any(k.startswith("param:model.base.trunk.") for k in tx.changed)
    op.verify_sealed()


# ---------------------------------------------------------------------------------------------- rollback
def test_rollback_restores_full_state_bitwise_including_moments_buffers_rng():
    L = _filled()
    op = _op(L)
    op.apply("frequent", _frequent, L)                       # optimiser state exists now
    before = _full(op)
    reject = FnValidator("reject", post_fn=lambda op_, tx: Verdict(False, "forced"))
    op.declare("frequent_rejected", op.pathways["frequent"].write_set + ("rng:torch",), [reject])
    np.random.rand()                                         # unsealed RNGs are restored too: set a known state
    import random
    random.random()
    before = _full(op)

    def step():
        np.random.rand(3)
        random.random()
        torch.rand(2)
        return _frequent(L)

    tx = op.apply("frequent_rejected", step)
    assert not tx.committed and tx.changed                  # it did change state, then was rolled back
    assert _full(op) == before
    op.verify_sealed()


def test_rollback_of_first_step_removes_lazily_created_moments():
    L = _filled()
    op = _op(L)
    reject = FnValidator("reject", post_fn=lambda op_, tx: Verdict(False, "forced"))
    op.declare("frequent_rejected", op.pathways["frequent"].write_set, [reject])
    assert len(L.optimizers["experiential"].state) == 0
    op.apply("frequent_rejected", _frequent, L)
    assert len(L.optimizers["experiential"].state) == 0 and len(L.optimizers["heads"].state) == 0
    assert L.sched_step == {"experiential": 0, "heads": 0}


def test_rollback_continuation_equals_never_attempted():
    """A: step, rejected step, step.  B: step, step.  Bitwise identical full state (RNG restored by rollback)."""
    reject = FnValidator("reject", post_fn=lambda op_, tx: Verdict(False, "forced"))
    LA, LB = _filled(1), _filled(1)
    opA, opB = _op(LA), _op(LB)
    opA.declare("frequent_rejected", opA.pathways["frequent"].write_set, [reject])

    def step(L):
        return L.frequent_update(["world", "lcl"], to_batch_rows(L.store, L.rng.sample(range(16), 8)))

    opA.apply("frequent", step, LA)
    opA.apply("frequent_rejected", step, LA)
    opA.apply("frequent", step, LA)
    opB.apply("frequent", step, LB)
    opB.apply("frequent", step, LB)
    assert _full(opA) == _full(opB)


def test_exception_inside_proposal_rolls_back():
    L = _filled()
    op = _op(L)
    before = _full(op)

    def bad():
        _frequent(L)
        raise ValueError("boom")

    with pytest.raises(ValueError):
        op.apply("frequent", bad)
    assert _full(op) == before


# ---------------------------------------------------------------------------------------------- write sets
def test_undeclared_write_is_rolled_back_and_raised():
    L = _filled()
    op = _op(L)
    op.declare("lcl_only_heads", ("param:model.base.value.*", "opt:heads:*", "rng:learner_rng"))
    before = _full(op)
    with pytest.raises(UndeclaredWriteError):
        op.apply("lcl_only_heads", lambda: L.run_providers(["lcl"], 1))   # it also moves the experiential group
    assert _full(op) == before


def test_protected_state_static_and_dynamic():
    L = _filled()
    op = _op(L)
    with pytest.raises(ProtectedWriteError):                 # static: a declared pathway may write it
        op.protect("param:model.base.feature_map.*")
    op2 = LearningOperator(build_registry(L))
    op2.protect("param:model.base.feature_map.*")
    with pytest.raises(ProtectedWriteError):
        op2.declare("everything", ("param:*",))
    op2.declare("sneaky", ("param:model.world.*",), strict=False)
    before = _full(op2)

    def write_protected():
        with torch.no_grad():
            L.model.base.feature_map.out.weight.add_(1e-3)
    with pytest.raises(ProtectedWriteError):
        op2.apply("sneaky", write_protected)
    assert _full(op2) == before


def test_audit_log_hash_chain(tmp_path):
    L = _filled()
    op = _op(L, str(tmp_path / "log.jsonl"))
    for _ in range(3):
        op.apply("frequent", _frequent, L)
    ok, n = verify_log(op.log)
    assert ok and n == len(op.log) >= 3
    bad = copy.deepcopy(op.log)
    bad[1]["status"] = "committed_tampered"
    assert verify_log(bad) == (False, 1)
    assert verify_log(op.log[:1] + op.log[2:])[0] is False


# ---------------------------------------------------------------------------------------------- semantics
def test_governed_schedule_is_bitwise_equivalent_to_raw_cam_schedule():
    out = {}
    for mode in ("raw", "governed"):
        L = _learner(3, ema=True)
        W = RehabWorld(WC, 3)
        S = Sim(L, W, 3, mode=mode)
        S.run([0, 1], 12)
        op = S.op or _op(L)
        out[mode] = {k: v for k, v in op.registry.digests().items() if not k.startswith("aux:evidence")}
    assert out["raw"] == out["governed"]


# ---------------------------------------------------------------------------------------------- evidence
def test_information_measure_matches_cam_gaussian_kl():
    from cam_live.nn.fast import gaussian_update
    from rehab_b.evidence import bernoulli_information
    rng = np.random.default_rng(0)
    F = 6
    for _ in range(20):
        A = rng.standard_normal((F, F))
        cov = A @ A.T / F + 0.1 * np.eye(F)
        phi = rng.standard_normal(F)
        p = rng.uniform(0.01, 0.99)
        y = float(rng.random() < 0.5)
        h = p * (1 - p)
        s = phi @ cov @ phi
        mu = np.zeros(F)
        eta = 0.0
        # pseudo-observation of the linear predictor: eta + (y - p)/h with noise 1/h
        _, _, info = gaussian_update(torch.tensor(mu), torch.tensor(cov), torch.tensor(phi),
                                     torch.tensor(eta + (y - p) / h), torch.tensor(1.0 / h))
        # CAM's form 1/2(-s/S + z2 s/S + log(S/r)) cancels catastrophically when h is small (r = 1/h large);
        # ours uses log1p: agreement to ~1e-8 absolute is the float64 limit of CAM's form here
        assert np.isclose(float(info["kl"]), float(bernoulli_information(p, y, s)), rtol=1e-6, atol=1e-7)


def test_information_properties():
    from rehab_b.evidence import bernoulli_information, classify_targets, NEAR_ZERO, VERIFIED, BOOTSTRAPPED
    assert bernoulli_information(0.0002, 0.0, 1.0) < 1e-6           # confidently predicted "nothing": ~0 nats
    assert bernoulli_information(0.0002, 1.0, 1.0) > 0.4             # an unexpected verified success: ~s/2
    assert bernoulli_information(0.3, 1.0, 0.0) == 0.0               # no uncertainty left in this direction
    ev = classify_targets({"y": np.array([0.0, 1.0, 0.07, 0.0]), "y_verified": np.array([0.0, 1.0, 0.0, 0.0]),
                           "boot": np.array([0.0, 0.0, 0.07, 0.0]), "p": np.array([0.0002, 0.3, 0.08, 0.5])},
                          np.ones(4), 1e-3)
    assert ev.cls == [NEAR_ZERO, VERIFIED, BOOTSTRAPPED, VERIFIED]


# ---------------------------------------------------------------------------------------------- analytic head
def _head(seed=0):
    from rehab_b.analytic_head import FeatureSnapshot, VersionedAnalyticHead
    L = _filled(seed, 40)
    snap = FeatureSnapshot(L.model)
    head = VersionedAnalyticHead(snap, L.model.base.fast_prior.prior("real"))
    return L, head


def test_analytic_head_equals_cam_fast_state_with_forgetting_one_and_joint_qr():
    from cam_live.nn.fast import FastBeliefState
    from rehab_b.analytic_head import joint_nig_posterior
    L, head = _head()
    rows = list(range(40))
    b = to_batch_rows(L.store, rows)
    phi = head.features(b)[np.arange(40), b["chosen"].numpy()]
    y = b["y_real"].numpy()
    head.update(phi[:17], y[:17], head.current)
    head.update(phi[17:], y[17:], head.current)
    fs = FastBeliefState(L.model.base.fast_prior, forgetting=1.0, change_h=0.0)
    fs.update(torch.tensor(phi), torch.tensor(y), "real")
    post = fs.posterior("real")
    assert np.abs(head.post["mu"] - post["mu"].numpy()).max() < 1e-9
    assert abs(head.post["a"] - float(post["a"])) < 1e-9 and abs(head.post["b"] - float(post["b"])) < 1e-9
    ref = joint_nig_posterior(phi, y, head.prior)
    assert np.abs(head.post["mu"] - ref["mu"]).max() < 1e-9
    m1, e1, n1 = head.predict_phi(phi[:5])
    m2, e2, n2 = fs.predict(torch.tensor(phi[:5]), "real")
    assert np.abs(m1 - m2.numpy()).max() < 1e-9 and np.abs(e1 - e2.numpy()).max() < 1e-9


def test_analytic_head_order_invariance_and_version_refusal():
    from rehab_b.analytic_head import IncompatibleFeatureVersion, VersionedAnalyticHead, FeatureSnapshot
    L, h1 = _head(2)
    h2 = VersionedAnalyticHead(h1.snapshot, L.model.base.fast_prior.prior("real"))
    b = to_batch_rows(L.store, list(range(40)))
    phi = h1.features(b)[np.arange(40), b["chosen"].numpy()]
    y = b["y_real"].numpy()
    h1.update(phi, y, h1.current)
    perm = np.random.default_rng(0).permutation(40)
    for i in range(0, 40, 7):
        h2.update(phi[perm[i:i + 7]], y[perm[i:i + 7]], h2.current)
    assert np.abs(h1.post["mu"] - h2.post["mu"]).max() < 1e-10
    with pytest.raises(IncompatibleFeatureVersion):
        h1.update(phi, y, "some-other-version")
    with torch.no_grad():                                       # the online network moves; the snapshot does not
        L.model.base.feature_map.out.weight.add_(0.1)
    assert FeatureSnapshot(L.model).version != h1.snapshot.version
    h1.snapshot.check()
    with torch.no_grad():
        h1.snapshot.mods["feature_map"].out.weight.add_(0.1)  # tampering with the frozen snapshot
    with pytest.raises(IncompatibleFeatureVersion):
        h1.snapshot.check()


def test_analytic_head_reversion_backfill_is_joint_and_never_merges():
    from rehab_b.analytic_head import FeatureSnapshot, VersionedAnalyticHead
    L, h = _head(4)
    batches = [to_batch_rows(L.store, list(range(i, i + 10))) for i in range(0, 40, 10)]
    for b in batches:
        h.update_batch(b, b["chosen"], b["y_real"].numpy())
    old = h.current
    with torch.no_grad():
        L.model.base.trunk.wb.weight.mul_(1.1)
    snap2 = FeatureSnapshot(L.model)
    new = h.reversion(snap2, batches, [b["y_real"].numpy() for b in batches])
    assert new != old and old in h.archived and h.blocks[old]["n"] == 40 and h.blocks[new]["n"] == 40
    fresh = VersionedAnalyticHead(snap2, L.model.base.fast_prior.prior("real"))
    for b in batches:
        fresh.update_batch(b, b["chosen"], b["y_real"].numpy())
    assert np.abs(fresh.post["mu"] - h.post["mu"]).max() < 1e-10


def test_analytic_head_state_roundtrip_and_tamper_refusal(tmp_path):
    from clr.verify import load_state, save_state
    from rehab_b.analytic_head import IncompatibleFeatureVersion, VersionedAnalyticHead, FeatureSnapshot
    L, h = _head(5)
    b = to_batch_rows(L.store, list(range(30)))
    h.update_batch(b, b["chosen"], b["y_real"].numpy())
    save_state(h.state_dict(), str(tmp_path / "h.npz"))
    sd = load_state(str(tmp_path / "h.npz"))
    L2 = _filled(99, 4)                                        # a different network: values must come from the file
    h2 = VersionedAnalyticHead(FeatureSnapshot(L2.model), L2.model.base.fast_prior.prior("real"))
    h2.load_state_dict(sd)
    assert h2.current == h.current
    p1, p2 = h.predict(b)[0], h2.predict(b)[0]
    assert np.array_equal(p1, p2)                              # bitwise
    sd["snapshot"]["mods.feature_map.out.weight"] = sd["snapshot"]["mods.feature_map.out.weight"] + 1e-3
    h3 = VersionedAnalyticHead(FeatureSnapshot(L2.model), L2.model.base.fast_prior.prior("real"))
    with pytest.raises(IncompatibleFeatureVersion):
        h3.load_state_dict(sd)


def test_stationary_requires_forgetting_one():
    from rehab_b.analytic_head import FeatureSnapshot, VersionedAnalyticHead
    L = _filled(0, 4)
    with pytest.raises(ValueError):
        VersionedAnalyticHead(FeatureSnapshot(L.model), L.model.base.fast_prior.prior("real"), gamma=0.999)


# ---------------------------------------------------------------------------------------------- lineage
def test_cam_gate_replica_matches_live_and_lineage_gate_blocks_cross_warm_start_degradation():
    from rehab_b.lineage import AUDIT_PROMOTED, replay_audit
    for mode in ("fixed", "noise_aware"):
        r = replay_audit(mode)
        assert [x["cam_replica"] for x in r["rows"]] == list(AUDIT_PROMOTED)
        blocked = [(x["run"], x["ckpt"]) for x in r["rows"] if x["cam_actual"] and not x["lineage"]]
        assert blocked == [("run20", "#1"), ("run22", "#1")]


def test_lineage_registry_persists_and_detects_tampering(tmp_path):
    import json
    from rehab_b.lineage import Capability, LineageGate, LineageRegistry
    p = str(tmp_path / "lineage.json")
    reg = LineageRegistry(p)
    reg.register(Capability("head/f0", "head", "f0", "acc", True, "proportion", 50, 0.05))
    reg.record("run1", "c1", {"head/f0": 0.9}, promoted=True)
    reg.record("run1", "c2", {"head/f0": 0.95}, promoted=False)      # refused: never becomes a reference
    reg.save()
    reg2 = LineageRegistry(p)                                          # a new run (warm start) inherits it
    assert reg2.best["head/f0"]["value"] == 0.9
    g = LineageGate(reg2, "fixed")
    assert not g.decide({"head/f0": 0.8}).promoted
    assert g.decide({"head/f0": 0.88}).promoted
    assert not g.decide({}).promoted                                   # unmeasured capability: fail closed
    reg2.retire("head/f0", "mechanism revised")
    assert g.decide({}).promoted
    body = json.load(open(p))
    body["events"][1]["metrics"]["head/f0"] = 0.99
    json.dump(body, open(p, "w"))
    with pytest.raises(RuntimeError):
        LineageRegistry(p)


# ---------------------------------------------------------------------------------------------- persistence
def test_full_state_save_load_roundtrip_bitwise(tmp_path):
    from rehab_b.persistence import full_digest, load_full, save_full
    L = _learner(7, ema=True)
    W = RehabWorld(WC, 7)
    S = Sim(L, W, 7, mode="governed")
    S.run([0], 16)
    d0 = full_digest(S.op)
    save_full(S.op, str(tmp_path / "s.npz"))
    L2 = _learner(8, ema=True)                               # different initial values
    S2 = Sim(L2, W, 8, mode="governed")
    L2.store = [dict(r) for r in L.store]
    assert full_digest(S2.op) != d0
    load_full(S2.op, str(tmp_path / "s.npz"))
    assert full_digest(S2.op) == d0
