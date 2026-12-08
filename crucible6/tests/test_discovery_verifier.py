"""WS-DX: the independent verifier (directive Part III section 9; protocol sections 3-4): its statistics, the
observation-equivalence leak test, the evaluator's intervention test, the D3 decision on small fresh sets, novelty
(DUPLICATE), and the D1 / D2 / D4 / D5 decision paths."""
import numpy as np
import pytest

from crucible6 import gen
from crucible6.config import WorldConfig
from crucible6.discovery import levels as LV
from crucible6.discovery import mechanism_fingerprint as MF
from crucible6.discovery import reference_policies as RP
from crucible6.discovery import rollout as RO
from crucible6.discovery import verifier as VF
from crucible6.discovery import worlds as WD
from crucible6.discovery.registry import Registry, discovery_id, make_record
from crucible6.env import ladder

FAST = dict(LV.VERIFIER, bootstrap_resamples=400, oe_ticks=48, oe_min_compared=50, intervention_min_forks=4)


def level1_worlds(n, start=4_200_000, label="vtest"):
    cfg = WorldConfig()
    P, S = [], []
    for seed in range(start, start + 400):
        p = gen.generate(cfg, seed)
        s = gen.initial_state(cfg, p, seed)
        if ladder.matches(1, cfg, p, s):
            P.append(p)
            S.append(s)
        if len(P) == n:
            break
    return cfg, WD.from_worlds(cfg, P, S, label)


@pytest.fixture(scope="module")
def small():
    return level1_worlds(4)


def intake_fp():
    return MF.make("resource_acquisition", "agent_react", ["REACT", "carry>=reactants"], ["agent_energy:+"])


# ------------------------------------------------------------------------------------------------ statistics
def test_compare_passes_a_clear_effect_and_fails_a_null():
    rng = np.random.default_rng(0)
    cand = 0.5 + 0.05 * rng.standard_normal((5, 20))
    ctrl = 0.02 + 0.02 * rng.standard_normal((5, 20))
    r = VF.compare(cand, {"random": ctrl, "wait_only": np.zeros((1, 20))}, 0.05, "t/a", proto=FAST)
    assert r["status"] == "PASS" and all(t["pass"] for t in r["tests"].values())
    r = VF.compare(ctrl + 0.01, {"random": ctrl}, 0.05, "t/b", proto=FAST)
    assert r["status"] == "FAIL"


def test_compare_needs_independent_seeds_and_the_per_seed_rule():
    rng = np.random.default_rng(1)
    one_seed = 0.5 + 0.01 * rng.standard_normal((1, 5000))          # thousands of observations, one learner
    r = VF.compare(one_seed, {"random": np.zeros((1, 5000))}, 0.05, "t/c", proto=FAST)
    assert r["status"] == "INCONCLUSIVE"
    cand = np.vstack([np.full((3, 20), 0.6), np.full((2, 20), 0.0)])    # 3 of 5 seeds positive
    r = VF.compare(cand, {"random": np.zeros((5, 20))}, 0.05, "t/d", paired=("random",), proto=FAST)
    assert not r["tests"]["random"]["per_seed"]["pass"] and r["status"] == "FAIL"


# ------------------------------------------------------------------------------------------------ leak test
def test_observation_equivalence_separates_observation_only_from_privileged(small):
    cfg, ws = small
    from crucible6.learn import PPORNN, PPOHParams, RandomPolicy
    V = VF.Verifier(cfg, ws, proto=FAST)
    net = PPORNN(cfg, 3, hp=PPOHParams(conv_channels=16))
    init = net.init()["params"]
    obs_only = [VF.Arm("ppo_init", net, {0: init, 1: init}), VF.Arm("random", RandomPolicy(cfg, 0), {0: {}, 1: {}})]
    for arm in obs_only:
        oe = V.oe_test(arm)
        assert oe["diverged_actor_ticks"] == 0 and oe["compared_actor_ticks"] > 0, arm.name
    leak = V.oe_test(VF.Arm("privileged", RP.PrivilegedForager(cfg), {0: {}, 1: {}}))
    assert leak["status"] == "FAIL" and leak["diverged_actor_ticks"] > 0


def test_mu_twin_is_observation_equivalent_at_the_start(small):
    cfg, ws = small
    tw = WD.variant_set(ws, "mu_twin", 0)
    e1 = RO.run_episode(cfg, RP.Memoriser(cfg, 0), {"table": np.zeros((4, cfg.n_agents), np.int32)}, ws,
                        RO.policy_key("t"), T=4)
    e2 = RO.run_episode(cfg, RP.Memoriser(cfg, 0), {"table": np.zeros((4, cfg.n_agents), np.int32)}, tw,
                        RO.policy_key("t"), T=4)
    assert np.array_equal(e1.rec["obs_proj"][0], e2.rec["obs_proj"][0])
    assert any(not np.array_equal(p["rx_delta_e"], q["rx_delta_e"]) for p, q in zip(ws.params, tw.params))


# ------------------------------------------------------------------------------------------------ interventions
def test_intervention_confirms_the_react_cause_and_rejects_a_spurious_one(small):
    cfg, ws = small
    r = VF.intervention_agent_react(cfg, ws, FAST)
    assert r["status"] == "PASS" and r["effect_rate_do_cause"] == 1.0 and r["effect_rate_do_null"] == 0.0
    assert r["effect_rate_cause_removed"] == 0.0
    s = VF.intervention_action_effect(cfg, ws, "TURN", "agent_energy:+", FAST)
    assert s["status"] == "FAIL" and s["effect_rate_do_cause"] == 0.0
    g = VF.intervention_action_effect(cfg, ws, "MOVE", "position", dict(FAST, intervention_min_effect_rate=0.5))
    assert g["effect_rate_do_null"] == 0.0


# ------------------------------------------------------------------------------------------------ D3 decisions
def test_d3_rejects_chance_policies_and_the_privileged_reference(small, tmp_path):
    cfg, ws = small
    from crucible6.evalx.l1a2_policies import WaitOnly
    from crucible6.learn import RandomPolicy
    reg = Registry(tmp_path / "reg")
    V = VF.Verifier(cfg, ws, out_dir=tmp_path / "out", registry=reg, T=96, proto=FAST)
    rnd = VF.Arm("random", RandomPolicy(cfg, 0), {0: {}, 1: {}, 2: {}}, tag="random")
    r = V.verify_behavioural(VF.BehaviouralClaim("c-random", "random", intake_fp(), rnd, rnd))
    assert r["verdict"] == "REJECTED" and "reproducibility" in r["failed_checks"]
    w = VF.Arm("wait", WaitOnly(cfg, 0), {0: {}, 1: {}, 2: {}}, tag="wait_cand")
    assert V.verify_behavioural(VF.BehaviouralClaim("c-wait", "wait", intake_fp(), w, w))["verdict"] == "REJECTED"
    pf = VF.Arm("pf", RP.PrivilegedForager(cfg), {0: {}, 1: {}, 2: {}}, tag="pf")
    r = V.verify_behavioural(VF.BehaviouralClaim("c-pf", "trackD", intake_fp(), pf, rnd))
    assert r["checks"]["attribution"]["status"] == "FAIL"
    assert r["checks"]["attribution"]["observation_equivalence"]["diverged_actor_ticks"] > 0
    assert r["checks"]["intervention"]["status"] == "PASS"
    assert r["verdict"] == "REJECTED"
    assert (tmp_path / "out" / "c-pf.json").exists()


def test_duplicate_law_is_answered_without_rollouts(small, tmp_path):
    cfg, ws = small
    from crucible6.learn import RandomPolicy
    reg = Registry(tmp_path / "reg")
    fp = intake_fp()
    reg.append_verified(make_record(discovery_id=discovery_id("disc", "L", fp["law_key"], "D3"), learner_id="L",
                                    architecture_commit="x", discovery_level="D3", fingerprint=fp,
                                    checkpoint_hash="h", evaluation_seed_commitment="c", record_type="verified",
                                    verification={"verdict": "VERIFIED", "checks": {"x": "PASS"}},
                                    verification_status="verified"))
    V = VF.Verifier(cfg, ws, registry=reg, proto=FAST)
    a = VF.Arm("r", RandomPolicy(cfg, 0), {0: {}, 1: {}})
    r = V.verify_behavioural(VF.BehaviouralClaim("dup", "L", fp, a, a))
    assert r["verdict"] == "DUPLICATE" and V.timing["rollouts"] == 0


# ------------------------------------------------------------------------------------------------ D4 / D5
def _child(status="PASS"):
    checks = {c: {"status": "PASS"} for c in LV.CHECKS}
    checks["retention"] = {"status": "NOT_TESTED"}
    return {"claim": {"fingerprint": MF.action_effect("GRASP", "success")}, "checks": checks, "verdict": "VERIFIED",
            "level": "D3"}


def test_composition_needs_verified_parents_and_ablation_evidence(tmp_path):
    reg = Registry(tmp_path / "reg")
    ids = []
    for fp in (intake_fp(), MF.action_effect("MOVE", "position")):
        rec = make_record(discovery_id=discovery_id("disc", "L", fp["law_key"], "D3"), learner_id="L",
                          architecture_commit="x", discovery_level="D3", fingerprint=fp, checkpoint_hash="h",
                          evaluation_seed_commitment="c", record_type="verified",
                          verification={"verdict": "VERIFIED", "checks": {"x": "PASS"}}, verification_status="verified")
        ids.append(reg.append_verified(rec)["discovery_id"])
    good = [{"parent_id": p, "ablated": {"status": "PASS"}, "control": {"status": "FAIL"}} for p in ids]
    assert VF.verify_composition(_child(), ids, reg, good)["verdict"] == "VERIFIED"
    assert VF.verify_composition(_child(), ids, reg, good[:1])["verdict"] == "REJECTED"        # missing ablation
    unspecific = [dict(g, control={"status": "PASS"}) for g in good]
    assert VF.verify_composition(_child(), ids, reg, unspecific)["verdict"] == "REJECTED"
    assert VF.verify_composition(_child(), ids[:1], reg, good[:1])["verdict"] == "REJECTED"   # one parent
    assert VF.verify_composition(_child(), [ids[0], "unknown"], reg, good)["verdict"] == "REJECTED"


def test_generative_is_not_testable_without_artifact_removal_evidence():
    assert VF.verify_generative(None, None)["verdict"] == "NOT_TESTABLE"
    assert VF.verify_generative(_child(), {"status": "PASS"})["verdict"] == "VERIFIED"
    assert VF.verify_generative(_child(), {"status": "FAIL"})["verdict"] == "REJECTED"


# ------------------------------------------------------------------------------------------------ D1 / D2
class _ContextReader:
    """A predictor that reads the evaluator's hidden answers from the calling frame (a leak)."""
    name = "leaky"

    def covers(self, cells):
        return True

    def predict(self, batch):
        import inspect
        f = inspect.currentframe().f_back
        while f is not None and "truth" not in f.f_locals:
            f = f.f_back
        t = np.asarray(f.f_locals["truth"]).reshape(batch.B, -1)
        v = (t * np.arange(1, t.shape[1] + 1)).sum(1) % 97
        out = np.full((batch.B,) + tuple(batch.grid.shape[2:]) + (4,), 0.25, np.float32)
        out[:, 0, 0, 0, 0, 0] += 0.001 * v
        return out / out.sum(-1, keepdims=True)


def test_predictive_paths_and_the_predictor_leak_test():
    from crucible6.evalx.l2 import predictors as PR
    from crucible6.evalx.l2 import queries as Q
    from crucible6.gen import identify
    from crucible6.gen.families4 import dev_seeds, family_config
    cfg = family_config("M4-thermal")
    seed = dev_seeds("M4-thermal", 2, tag="l2-n-test/v1")[1]
    p = gen.generate(cfg, seed)
    s0 = gen.initial_state(cfg, p, seed)
    assert identify.targets(cfg, p)
    ws = WD.from_worlds(cfg, [p], [s0], "pred-test")
    quota = Q.ForkQuota(random_near_gate=0, random_random=0, lab_near_gate=3, lab_random=1)
    src = Q.Sources(random=False, T_lab=24, lab_preheats=(8,), lab_ramps=("alt",))
    claim = VF.PredictiveClaim("d1", "pers", MF.make("prediction", "l2_P", ["observation"], ["bins"]),
                               {0: PR.PersistencePredictor(), 1: PR.PersistencePredictor()},
                               {0: PR.UniformPredictor(), 1: PR.UniformPredictor()}, level="D1",
                               baselines={"persistence": PR.PersistencePredictor()})
    r = VF.verify_predictive(cfg, ws, claim, 7, quota=quota, sources=src, proto=FAST)
    rep = r["checks"]["reproducibility"]
    assert set(rep["missing_gating_controls"]) == {"marginal", "marginal_conditional"}
    assert rep["status"] in ("INCONCLUSIVE", "FAIL") and r["verdict"] != "VERIFIED"
    assert r["checks"]["attribution"]["observation_equivalence"][0]["status"] == "PASS"
    from crucible6.evalx.l2 import queries as Q2
    wq = Q2.world_queries(cfg, p, s0, "w", 7, quota=quota, sources=src)
    assert wq.discriminating.any()
    assert VF.oe_predictor_test(cfg, [wq], _ContextReader())["status"] == "FAIL"
    assert VF.oe_predictor_test(cfg, [wq], PR.PersistencePredictor())["status"] == "PASS"
    d2 = VF.PredictiveClaim("d2", "pers", claim.fingerprint, claim.candidate, claim.frozen, level="D2",
                            baselines=claim.baselines)
    r2 = VF.verify_predictive(cfg, ws, d2, 7, quota=quota, sources=src, proto=FAST)
    assert "shuffled_mechanism" in r2["checks"]["reproducibility"]["missing_gating_controls"]
    assert r2["verdict"] != "VERIFIED"
