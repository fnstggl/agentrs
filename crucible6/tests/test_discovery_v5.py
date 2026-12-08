"""WS-DX x WS-LI: v5 learners in the discovery engine (FrozenView-only evaluation, capability applicability,
detector records from the harness's evaluator-side stream)."""
import hashlib

import numpy as np
import pytest

from crucible6 import gen, schema
from crucible6.config import WorldConfig
from crucible6.discovery import levels as LV
from crucible6.discovery import mechanism_fingerprint as MF
from crucible6.discovery import v5 as DV5
from crucible6.discovery import verifier as VF
from crucible6.discovery import worlds as WD
from crucible6.discovery.candidate_detector import CandidateDetector
from crucible6.env import ladder
from crucible6.env.experience import EvaluatorRecord
from crucible6.learners.interface import EvaluationViolation, Learner, UpdateReport

FAST = dict(LV.VERIFIER, bootstrap_resamples=200, oe_ticks=32, oe_min_compared=20, intervention_min_forks=2)


class FakeV5(Learner):
    """A v5 learner whose fused core is the uniform random policy; counts any learning call."""
    name = "fake_v5"

    def __init__(self, cfg, caps=(), fused=True):
        from crucible6.learn import RandomPolicy
        self.core = RandomPolicy(cfg, 0) if fused else None
        self.state = self.core.init() if fused else {}
        self.caps = frozenset(caps)
        self.calls = {"observe": 0, "update": 0}

    def initialize(self, config, seed):
        pass

    def act(self, observation):
        raise AssertionError("the engine uses the fused core")

    def observe(self, transition):
        self.calls["observe"] += 1

    def update(self, budget):
        self.calls["update"] += 1
        return UpdateReport()

    def save_checkpoint(self):
        return b"fake-checkpoint"

    def load_checkpoint(self, checkpoint):
        pass

    def reset_episode_state(self, mask=None):
        pass

    def describe_architecture(self):
        return {}

    def capabilities(self):
        return self.caps

    def predict_future(self, observation_history, candidate_action_sequence, horizon):
        raise RuntimeError("broken head")

    def fused_core(self):
        return self.core


@pytest.fixture(scope="module")
def tiny():
    cfg = WorldConfig()
    P, S = [], []
    for seed in range(4_400_000, 4_400_300):
        p = gen.generate(cfg, seed)
        s = gen.initial_state(cfg, p, seed)
        if ladder.matches(1, cfg, p, s):
            P.append(p)
            S.append(s)
        if len(P) == 3:
            break
    return cfg, WD.from_worlds(cfg, P, S, "v5")


def test_v5_learners_are_verified_through_a_frozen_view(tiny):
    cfg, ws = tiny
    learners = {0: FakeV5(cfg), 1: FakeV5(cfg)}
    arm = DV5.arm_from_v5("fake", learners)
    assert arm.checkpoint_sha256[0] == hashlib.sha256(b"fake-checkpoint").hexdigest()
    res = VF.Verifier(cfg, ws, T=32, proto=FAST).verify_behavioural(
        VF.BehaviouralClaim("v5", "fake_v5", MF.action_effect("MOVE", "position"), arm, arm))
    assert res["verdict"] in ("REJECTED", "INCONCLUSIVE") and res["isolation"]["checkpoints_unchanged"]
    assert all(L.calls == {"observe": 0, "update": 0} for L in learners.values())
    fv = DV5._frozen(learners[0])
    from crucible6.learners.interface import FrozenView
    assert {"update", "load_checkpoint", "consolidate"} <= set(FrozenView._BLOCKED)   # observe: per D6-90 ruling
    for blocked in sorted(FrozenView._BLOCKED & {"update", "load_checkpoint", "consolidate", "observe"}):
        with pytest.raises(EvaluationViolation):
            getattr(fv, blocked)(None)
    with pytest.raises(EvaluationViolation):
        fv.state = {}


def test_object_path_learners_are_refused_for_now(tiny):
    cfg, _ = tiny
    with pytest.raises(NotImplementedError):
        DV5.arm_from_v5("obj", {0: FakeV5(cfg, fused=False)})


def test_capability_applicability_distinguishes_unavailable_from_failed(tiny):
    cfg, _ = tiny
    model_free = FakeV5(cfg)
    predictive = FakeV5(cfg, caps=("predict_future",))
    assert DV5.applicability(model_free, "D1") == "UNAVAILABLE"
    assert DV5.applicability(predictive, "D1") == "APPLICABLE"
    assert DV5.applicability(predictive, "D2") == "UNAVAILABLE"
    assert DV5.applicability(model_free, "D3") == "APPLICABLE"
    assert DV5.capability_probe(model_free, "predict_future", [], [], 1).status == "unavailable"
    assert DV5.capability_probe(predictive, "predict_future", [], [], 1).status == "failed"


def test_detector_reads_the_harness_evaluator_stream(tiny):
    cfg, _ = tiny
    T, B, A = 30, 3, cfg.n_agents
    acts, recs = [], []
    for t in range(T):
        a = np.zeros((B, A), np.int32)
        chem = np.zeros((B, A), np.float32)
        if t % 5 == 0:
            a[t % B, t % A] = schema.a_react(cfg)
            chem[t % B, t % A] = 12.0
        acts.append(a)
        recs.append(EvaluatorRecord({"valid": np.ones((B, A), bool), "chem_step": chem}, np.zeros(B, bool)))
    tr = DV5.trajectory_from_evaluator_records(cfg, acts, recs, "run", "L", {"id": "c1", "transitions": 10_000},
                                               transition_offset=10_000)
    cands = CandidateDetector(cfg).observe(tr)
    ra = [c for c in cands if c.kind == "resource_acquisition"]
    assert len(ra) == 1 and ra[0].proposed_level == "D3"
    law = MF.make("resource_acquisition", "agent_react", ["REACT", "carry>=reactants"], ["agent_energy:+"])
    assert ra[0].law_key == law["law_key"]
    assert ra[0].first_occurrence["exact_transition"] == 10_000          # exact only on a training stream
    assert not [c for c in cands if c.kind in ("transformation", "action_effect", "structure")]
