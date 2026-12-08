"""WS-DX: D3 on WS-FAM's discovery families (Family A), the object path, reward-capability scoring and the power study
(protocol sections 4.4, 4.5, 8.3, 8.4)."""
import hashlib

import numpy as np
import pytest

from crucible6.discovery import capability_scoring as CS
from crucible6.discovery import disc_metric as DM
from crucible6.discovery import levels as LV
from crucible6.discovery import mechanism_fingerprint as MF
from crucible6.discovery import rollout as RO
from crucible6.discovery.disc_verifier import DiscClaim, DiscVerifier, ObjectArm
from crucible6.discovery.verifier import Arm

FAST = dict(LV.VERIFIER, bootstrap_resamples=200, oe_ticks=48, oe_min_compared=20, intervention_min_forks=2,
            disc_episodes_per_world=2)


@pytest.fixture(scope="module")
def sets():
    out = {}
    for mt in ("intake", "thermal", "mixing"):
        out[mt] = (DM.family_set(f"A-{mt}", 3, "val", start=40), DM.family_set(f"A-{mt}", 3, "test-novel", start=40))
    return out


@pytest.mark.parametrize("mt", list(DM.MTYPES))
def test_attributed_detector_equals_gen_disc_detect(mt):
    import jax
    import jax.numpy as jnp

    from crucible6.jaxb.layout import pad_params
    ws, recs = DM.family_set(f"A-{mt}", 2, "val", start=60)
    det = jax.jit(DM.attributed_detector(ws.cfg))
    n = trig = 0
    for p, s0, rec in zip(ws.params, ws.states, recs):
        aux = {k: jnp.asarray(v) for k, v in DM.record_aux([rec]).items()}
        pp = {k: jnp.asarray(v)[None] for k, v in pad_params(ws.cfg, p).items()}
        b = lambda d: {k: jnp.asarray(v)[None] for k, v in d.items()}          # noqa: E731
        for kind in ("privileged", "obs_only"):
            for j in range(ws.cfg.n_agents):
                out = DM.run_controller(kind, ws.cfg, p, s0, rec, j, keep_transitions=True)
                for prev, nxt, ev, agents, tr, ob in out["transitions"]:
                    ag, t, o = det(pp, b(prev), b(nxt), b(ev), aux)
                    exp = np.zeros(ws.cfg.n_agents, bool)
                    exp[agents] = True
                    assert np.array_equal(np.asarray(ag[0]), exp) and bool(t[0]) == tr and bool(o[0]) == ob
                    n += 1
                    trig += int(tr)
    assert n > 0 and trig > 0


def test_role_twin_is_observation_equivalent_and_catches_the_privileged_controller(sets):
    (ws, recs), (nv, nrec) = sets["thermal"]
    tw, trec = DM.twin_set(ws, recs)
    for p, q, r, r2 in zip(ws.params, tw.params, recs, trec):
        assert not np.array_equal(p["rx_reactants"], q["rx_reactants"])
        assert r2["roles"]["X"] != r["roles"]["X"]
    V = DiscVerifier(ws.cfg, ws, recs, nv, nrec, proto=FAST)
    priv = V.oe_test(DM.ControllerArm("privileged", "privileged"))
    obs = V.oe_test(DM.ControllerArm("obs_only", "obs_only"))
    assert priv["status"] == "FAIL" and priv["diverged_actor_ticks"] > 0
    assert obs["diverged_actor_ticks"] == 0 and obs["compared_actor_ticks"] > 0


@pytest.mark.parametrize("mt", ["intake", "thermal", "mixing"])
def test_lab_interventions_follow_the_record(sets, mt):
    (ws, recs), _ = sets[mt]
    r = DM.lab_interventions(ws, recs, FAST)
    assert r["status"] == "PASS"
    assert r["effect_rate_do_cause"] == 1.0 and r["effect_rate_do_null"] == 0.0
    assert r["effect_rate_cause_removed"] == 0.0


def test_family_fingerprints_are_per_type_and_location_free(sets):
    laws = {DM.fingerprint(sets[mt][0][1][0])["law_key"] for mt in sets}
    assert len(laws) == 3
    (ws, recs), (nv, nrec) = sets["thermal"]
    assert len({DM.fingerprint(r)["law_key"] for r in recs + nrec}) == 1


def test_disc_verifier_decisions(sets, tmp_path):
    from crucible6.discovery.registry import Registry, discovery_id, make_record
    from crucible6.learn import RandomPolicy
    (ws, recs), (nv, nrec) = sets["thermal"]
    reg = Registry(tmp_path / "reg")
    V = DiscVerifier(ws.cfg, ws, recs, nv, nrec, out_dir=tmp_path / "out", registry=reg, proto=FAST)
    law = DM.fingerprint(recs[0])
    rnd = Arm("rnd", RandomPolicy(ws.cfg, 0), {0: {}, 1: {}}, tag="random")
    r = V.verify(DiscClaim("rnd", "random", law, rnd, rnd))
    assert r["verdict"] == "REJECTED" and r["checks"]["reproducibility"]["status"] == "FAIL"
    assert r["checks"]["utility"]["status"] == "NOT_APPLICABLE" and "utility" not in r["gating_checks"]
    assert r["checks"]["reproducibility"]["null_rate_ws_fam"]["q_per_world_episode"] > 0
    pr = V.verify(DiscClaim("priv", "trackD", law, DM.ControllerArm("privileged", "privileged"), rnd))
    assert pr["checks"]["attribution"]["status"] == "FAIL"
    assert pr["checks"]["intervention"]["status"] == "PASS"
    sp = V.verify(DiscClaim("sp", "trackD#spurious", MF.action_effect("TURN", "agent_energy:+"),
                            DM.ControllerArm("obs_only", "obs_only"), rnd))
    assert sp["checks"]["intervention"]["status"] == "FAIL"
    reg.append_verified(make_record(discovery_id=discovery_id("disc", "L", law["law_key"], "D3"), learner_id="L",
                                    architecture_commit="x", discovery_level="D3", fingerprint=law,
                                    checkpoint_hash="h", evaluation_seed_commitment="c", record_type="verified",
                                    verification={"verdict": "VERIFIED", "checks": {"x": "PASS"}},
                                    verification_status="verified"))
    assert V.verify(DiscClaim("dup", "L", law, rnd, rnd), full=False)["verdict"] == "DUPLICATE"


def test_tiled_sets_give_independent_episodes(sets):
    (ws, recs), _ = sets["intake"]
    t = ws.tile(3)
    assert len(t) == 3 * len(ws) and t.provenance["set_id"] != ws.provenance["set_id"]
    from crucible6.learn import RandomPolicy
    aux = {k: v for k, v in DM.record_aux(recs * 3).items()}
    ep = RO.run_episode(ws.cfg, RandomPolicy(ws.cfg, 0), {}, t, RO.policy_key("tile"), T=32,
                        detector=DM.attributed_detector(ws.cfg), aux=aux)
    a = ep.rec["actions"].reshape(32, 3, len(ws), -1)
    assert not np.array_equal(a[:, 0], a[:, 1])                  # copies act independently


class FakeObjectLearner:
    """A v5 object-path learner (no fused core): uniform actions from its own RNG, counts learning calls."""
    name = "fake_object"

    def __init__(self, seed, n_actions=22):
        self.rng = np.random.default_rng(seed)
        self.n_actions, self.calls, self.blob = n_actions, {"update": 0, "observe": 0}, b"obj-" + bytes([seed])

    def initialize(self, config, seed):
        pass

    def act(self, observation):
        n = (np.asarray(observation.sensory_grid.grid).shape[0] if hasattr(observation, "sensory_grid")
             else len(observation["grid"]))
        return self.rng.integers(0, self.n_actions, n).astype(np.int32)

    def observe(self, transition):
        self.calls["observe"] += 1

    def update(self, budget):
        self.calls["update"] += 1

    def save_checkpoint(self):
        return self.blob

    def load_checkpoint(self, checkpoint):
        self.blob = checkpoint

    def reset_episode_state(self, mask=None):
        pass

    def fused_core(self):
        return None

    def capabilities(self):
        return frozenset()

    def set_evaluation_mode(self, on):
        self.eval_mode = bool(on)

    def knowledge_state(self):
        return self.blob


def test_object_path_runs_frozen_and_counts_no_learning(sets):
    from crucible6.learners.interface import EvaluationViolation, FrozenView
    (ws, recs), (nv, nrec) = sets["intake"]
    made = []

    def make(seed):
        L = FakeObjectLearner(seed)
        made.append(L)
        return L
    arm = ObjectArm("obj", make, {0: b"obj-\x00", 1: b"obj-\x01"})
    ep = RO.run_object_episode(ws.cfg, arm.frozen_view(0), ws, T=24, detector=DM.attributed_detector(ws.cfg),
                               aux=DM.record_aux(recs))
    assert ep.rec["actions"].shape == (24, len(ws), ws.cfg.n_agents) and "disc_agents" in ep.rec
    assert all(L.calls["update"] == 0 for L in made)
    with pytest.raises(EvaluationViolation):
        FrozenView(made[0]).update(None)
    V = DiscVerifier(ws.cfg, ws, recs, nv, nrec, proto=FAST)
    r = V.verify(DiscClaim("obj", "fake", DM.fingerprint(recs[0]), arm, arm))
    assert r["verdict"] == "REJECTED" and r["isolation"]["checkpoints_unchanged"]


# ------------------------------------------------------------------------------------------------ capabilities
def test_reward_queries_and_the_predictor_leak_test(sets):
    (ws, recs), (nv, nrec) = sets["intake"]
    q = CS.lab_queries(ws, recs)
    assert set(q["kind"]) == {"X_REACT", "X_WAIT", "d_REACT", "d_WAIT", "none_REACT"}
    assert (q["truth"][q["kind"] == "X_REACT"] > 0).all() and (q["truth"][q["kind"] == "d_REACT"] <= 0).all()
    m = CS.world_metrics(CS._score(CS.ZeroPredictor(), q), q, len(ws))
    assert np.allclose(m["discrimination"], 0.5)
    o = CS.world_metrics(CS._score(CS.OracleLeak(), q), q, len(ws))
    assert np.allclose(o["discrimination"], 1.0) and np.allclose(o["neg_mse"], 0.0)
    claim = CS.RewardClaim("t", "oracle", "D2", {0: CS.OracleLeak(), 1: CS.OracleLeak()},
                           {0: CS.ZeroPredictor(), 1: CS.ZeroPredictor()})
    r = CS.verify_reward(ws.cfg, ws, recs, nv, nrec, ws, recs, claim, proto=FAST)
    assert r["checks"]["attribution"]["observation_equivalence"]["status"] == "FAIL"
    assert r["checks"]["reproducibility"]["status"] == "PASS" or r["checks"]["reproducibility"]["status"] == "FAIL"
    z = CS.RewardClaim("z", "zero", "D2", {0: CS.ZeroPredictor(), 1: CS.ZeroPredictor()},
                       {0: CS.ZeroPredictor(), 1: CS.ZeroPredictor()})
    rz = CS.verify_reward(ws.cfg, ws, recs, nv, nrec, ws, recs, z, proto=FAST)
    assert rz["verdict"] == "REJECTED"
    assert rz["checks"]["attribution"]["observation_equivalence"]["status"] == "PASS"


def test_capability_predictor_reports_unavailable(sets):
    (ws, recs), _ = sets["intake"]
    q = CS.lab_queries(ws, recs)
    pr = CS.CapabilityPredictor("obj", lambda s: FakeObjectLearner(s), b"obj-\x00", 0)
    with pytest.raises(RuntimeError, match="unavailable"):
        pr.predict(q["obs"], q["action"])
    assert pr.status["status"] == "unavailable"


# ------------------------------------------------------------------------------------------------ power
def test_power_simulation_sanity():
    from crucible6.discovery import power as PW
    proto = dict(LV.VERIFIER, bootstrap_resamples=300)
    hi = PW.simulate_cell(64, 4, 0.05, 4, "homogeneous", 12, proto, "t-hi")
    lo = PW.simulate_cell(64, 1, 0.05, 4, "homogeneous", 12, proto, "t-lo")
    assert hi["detection_probability"] >= 0.8 and lo["detection_probability"] <= 0.2
