"""WS-DX R1: D1 / D2 through a learner's own predictive interface on all five Family A types (protocol 4.6), the
readout / applicability classification (UNAVAILABLE, never failed) and the scoring API for saved checkpoints."""
import numpy as np
import pytest

from crucible6.discovery import capability_scoring as CS
from crucible6.discovery import disc_metric as DM
from crucible6.discovery import levels as LV
from crucible6.discovery import predictive as PR

FAST = dict(LV.VERIFIER, bootstrap_resamples=200)


@pytest.fixture(scope="module")
def queries():
    out = {}
    for mt in DM.MTYPES:
        ws, recs = DM.family_set(f"A-{mt}", 4, "val", start=40)
        out[mt] = (ws, recs, PR.demo_probe_queries(ws, recs))
    return out


@pytest.mark.parametrize("mt", list(DM.MTYPES))
def test_demo_probe_queries_follow_the_hidden_law(queries, mt):
    ws, recs, q = queries[mt]
    rows = q["rows"]
    assert len(rows) >= 8 and q["mode"] == "in_context"
    xt = [r for r in rows if r["probe"] == "X" and r["action"] == "trigger"]
    dt = [r for r in rows if r["probe"] == "d" and r["action"] == "trigger"]
    assert xt and all(r["manifested"] for r in xt) and all(r["truth_feature"] > 0 for r in xt)
    assert np.mean([r["manifested"] for r in dt]) <= 0.25
    for r in rows:
        assert len(r["hist_actions"]) == len(r["hist_obs"]) - 1
        # the history is the agent's own learner observation only (packed v5 grid / vec)
        assert set(r["hist_obs"][0]) == {"grid", "vec"}


@pytest.mark.parametrize("mt", list(DM.MTYPES))
def test_reference_predictors(queries, mt):
    ws, recs, q = queries[mt]
    ref = PR.InContextReference(ws.cfg)
    m = PR.world_metrics(PR._score(ref, q), q)
    assert np.nanmean(m["discrimination"]) == 1.0 and np.nanmean(m["auc"]) >= 0.9
    for blind in (PR.HistoryBlind(ref), PR.PlanBlind(ref), PR.Persistence()):
        mb = PR.world_metrics(PR._score(blind, q), q)
        assert np.nanmean(mb["discrimination"]) == 0.5


def test_twin_truth_differs_and_the_oracle_leak_is_caught(queries, tmp_path):
    ws, recs, q = queries["thermal"]
    tt = PR.twin_truth(ws, recs, q)
    assert not np.allclose(tt, [r["truth_feature"] for r in q["rows"]])
    nv, nrec = DM.family_set("A-thermal", 3, "test-novel", start=40)
    st, srec = DM.family_set("A-thermal", 3, "train", start=40)
    nq, sq = PR.demo_probe_queries(nv, nrec), PR.demo_probe_queries(st, srec)
    ref = PR.InContextReference(ws.cfg)
    pers = PR.Persistence()
    for lvl in ("D1", "D2"):
        o = PR.verify(ws.cfg, q, nq, sq, tt, PR.PredictiveClaim(f"o-{lvl}", "cal/oracle", lvl,
                                                                {0: PR.OracleLeak(), 1: PR.OracleLeak()},
                                                                {0: pers, 1: pers}), proto=FAST)
        assert o["checks"]["attribution"]["observation_equivalence"]["status"] == "FAIL"
        assert o["verdict"] != "VERIFIED"
        r = PR.verify(ws.cfg, q, nq, sq, tt, PR.PredictiveClaim(f"r-{lvl}", "cal/ref", lvl, {0: ref, 1: ref},
                                                                {0: pers, 1: pers}), proto=FAST)
        assert r["checks"]["attribution"]["observation_equivalence"]["status"] == "PASS"
        assert r["checks"]["reproducibility"]["tests"]["persistence"]["delta"] > 0.2
        n = PR.verify(ws.cfg, q, nq, sq, tt, PR.PredictiveClaim(f"n-{lvl}", "cal/pers", lvl, {0: pers, 1: pers},
                                                                {0: pers, 1: pers}), proto=FAST)
        assert n["verdict"] == "REJECTED"


def test_applicability_is_unavailable_never_failed():
    from crucible6.learners.baselines import RandomLearner
    from crucible6.learners.cam_adapter import CamAdapter
    from crucible6.learners.world_model_adapter import WorldModelLearner
    cfg = DM.family_set("A-thermal", 1, "val", start=40)[0].cfg
    R = RandomLearner()
    R.initialize(cfg, 0)
    for lvl in ("D1", "D2"):
        assert PR.applicability(R, lvl, "thermal")["status"] == "UNAVAILABLE"
    C = CamAdapter("CAM-baseline", {"threads": 1})
    C.initialize(cfg, 0)
    assert PR.applicability(C, "D1", "intake", "in_context")["status"] == "UNAVAILABLE"
    cam_out = {"reward": 0.0, "p_episode_end": 0.0, "next_observation_embedding": np.zeros(3)}
    a = PR.applicability(C, "D1", "thermal", "first_observation", probe_value=cam_out)
    assert a["status"] == "UNAVAILABLE" and "next_observation_embedding" in a["not_scoreable"]
    assert PR.applicability(C, "D1", "intake", "first_observation", probe_value=cam_out)["readout"] == "reward"
    W = WorldModelLearner()
    W.initialize(cfg, 0)
    assert PR.applicability(W, "D2", "mixing")["status"] == "APPLICABLE"
    assert PR.readouts_of({"obs_mean": 0, "reward_mean": 0, "continue_prob": 0}) == {
        "obs": "obs_mean", "reward": "reward_mean", "episode_end": "continue_prob"}


def test_wm_learner_predictions_are_its_own_and_frozen(queries):
    from crucible6.learners.world_model_adapter import WorldModelLearner
    ws, recs, q = queries["mixing"]

    def make(seed):
        L = WorldModelLearner()
        L.initialize(ws.cfg, seed)
        return L
    ck = make(3).save_checkpoint()
    rows = q["rows"][:2]
    p = PR.LearnerPredictor("wm", make, ck, 3, ws.cfg)
    a = p.predict(rows)
    b = PR.LearnerPredictor("wm", make, ck, 3, ws.cfg).predict(rows)
    assert np.all(np.isfinite(a)) and np.array_equal(a, b) and p.status["ok"] == 2
    v, st = PR.probe_value(make(3), rows[0])
    assert st == "ok" and PR.readouts_of(v)["obs"] == "obs_mean"


def test_first_observation_reward_scoring_has_the_species_marginal():
    ws, recs = DM.family_set("A-intake", 3, "val", start=40)
    q = CS.lab_queries(ws, recs)
    assert set(np.unique(q["species"])) >= {-1}
    m = CS.MarginalSpeciesPredictor(q)
    v = CS._score(m, q)
    assert v.shape == q["truth"].shape and np.all(np.isfinite(v))


def test_scoring_api_end_to_end_with_random_learner(tmp_path):
    """score_checkpoints on two seeds of the v5 random baseline (fused path): D3 REJECTED by reproducibility, D1 /
    D2 UNAVAILABLE (no predictive capability), records with the checkpoint interval only."""
    from crucible6.discovery import scoring as SC
    from crucible6.discovery.registry import Registry
    cfg = SC._cfg()
    cks = {s: SC.example_random_factory(cfg, s).save_checkpoint() for s in (0, 1)}
    proto = dict(LV.VERIFIER, bootstrap_resamples=200, disc_episodes_per_world=1, oe_ticks=32, oe_min_compared=10)
    r = SC.score_checkpoints("random-v5", SC.example_random_factory, cks,
                             {"id": "u1", "transitions": 1000, "previous_transitions": 300}, types=("thermal",),
                             held_out=SC.HeldOut(start=40, n_worlds=4), out_dir=tmp_path / "s", proto=proto)
    assert r["arm_kind"] == "fused" and r["interval"] == {"checkpoint": "u1", "after_transitions": 300,
                                                          "by_transitions": 1000}
    assert r["results"]["thermal"]["D3"]["verdict"] in ("REJECTED", "INCONCLUSIVE")
    assert r["results"]["thermal"]["D1"]["verdict"] == "UNAVAILABLE"
    reg = Registry(tmp_path / "s" / "registry")
    reg.check()
    recs = reg.candidates()
    assert len(recs) == 6 and not reg.verified()
    for x in recs:
        assert x["first_observed_transition"] is None
        if x["extension"]["record_type"] == "verification_outcome":
            assert x["verification_interval"]["by_transitions"] == 1000
    with pytest.raises(ValueError):
        SC.HeldOut(start=40, n_worlds=2, exclude_seeds=tuple(DM.family_set("A-thermal", 1, "val", start=40)[0]
                                                             .seeds)).sets("thermal")
