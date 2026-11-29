"""LL: arms A-E harness (eval.arms), competence arm plumbing (C / D / --init-from) and the transfer protocol's guard
(no model: configuration, job plan and the record-based measures on synthetic records)."""
from __future__ import annotations

import json

import pytest

from cam_live.contracts import Distribution, OutcomeObservation, OutcomeQuery, PredictionRecord
from cam_live.eval import arms as A
from cam_live.eval import competence as C
from cam_live.eval import transfer as T


def test_competence_arms_c_d_are_the_cb_loop_with_las_rule():
    b = C.arm_config("Bp", 0, real=False)
    c = C.arm_config("C", 0, real=False)
    d = C.arm_config("D", 0, real=False, sets=["la.exp_rate=0.05"])
    assert b.sections["agent"]["selection_rule"] == "backbone_prior"
    assert c.sections["agent"]["selection_rule"] == d.sections["agent"]["selection_rule"] == "calibrated_residual"
    assert d.sections["la"] == {"experiments": True, "exp_rate": 0.05}          # --set applies after the arm's sets
    same = {k: v for k, v in b.sections["agent"].items() if k != "selection_rule"}
    assert {k: v for k, v in c.sections["agent"].items() if k != "selection_rule"} == same


def test_jobs_pair_e_with_its_fresh_twin_and_add_the_control():
    js = A.jobs(["A", "B", "C", "D", "E"], init_from="/ck/T_s{seed}", control=True)
    names = [j["name"] for j in js]
    assert names == ["A", "B", "C", "D", "E", "Ef", "Cnl"]
    by = {j["name"]: j for j in js}
    assert by["B"]["arm"] == "Bp" and by["E"]["arm"] == by["Ef"]["arm"] == "C"
    assert by["E"]["init_from"].endswith("T_s{seed}") and "init_from" not in by["Ef"]
    assert by["Cnl"]["sets"] == ["agent.learning=false"] and by["Cnl"]["arm"] == "C"
    with pytest.raises(SystemExit):
        A.jobs(["E"])                                                             # E needs acquired weights


def _dec(i, probs, prior, *, la=False, extras=None):
    sel = ({"rule": "calibrated_residual", "la": {"pi0": prior, "share_tv": 0.5 * sum(abs(a - b) for a, b in
                                                                                  zip(probs, prior)),
                                                  "alpha": 1.0, "kl": 0.05, "experiment": i == 0}}
           if la else {"rule": "backbone_prior", "prior_residual": {"prior_only_probabilities": prior,
                                                                    "share_tv": 0.0}})
    return {"decision_id": f"d{i}", "probabilities": probs, "chosen_index": 0,
            "candidates": [{"extras": extras or {}}, {"extras": {}}], "diagnostics": {"selection": sel}}


def test_influence_measures_the_distance_from_the_backbone_prior():
    la = A.influence([_dec(0, [0.2, 0.8], [0.6, 0.4], la=True, extras={"cq_novel": 0.25, "x": 1}),
                      _dec(1, [0.6, 0.4], [0.6, 0.4], la=True)])
    assert la["argmax_changed"] == 0.5 and la["share_tv"] == pytest.approx(0.2) and la["experiment_share"] == 0.5
    assert la["chosen_extras"] == {"cq_novel": 0.25} and la["kl"] == pytest.approx(0.05)
    d = _dec(0, [0.6, 0.4], [0.6, 0.4])
    d["diagnostics"]["generation"] = {"prompt_order": "policy"}
    assert A.influence([d, _dec(1, [0.6, 0.4], [0.6, 0.4])])["prompt_policy_order"] == 1.0   # of those recorded
    gated = A.influence([_dec(0, [0.6, 0.4], [0.6, 0.4])])
    assert gated["share_tv"] == 0.0 and gated["argmax_changed"] == 0.0


def test_prediction_quality_scores_resolved_predictions_against_a_running_frequency(tmp_path):
    from cam_live.predict.registry import PredictionRegistry
    from cam_live.contracts import SimClock
    clock = SimClock()
    reg = PredictionRegistry(str(tmp_path / "learner" / "prediction_registry.jsonl"), clock)
    for i, (metric, goal, p, y) in enumerate([("action.succeeded", False, 0.9, 1.0), ("page.changed", False, 0.2, 1.0),
                                              ("page.changed", False, 0.8, 1.0)]):
        q = OutcomeQuery(query_id=f"q{i}", metric=metric, kind="binary", goal_relevant=goal, issued_at=clock.now(),
                         decision_id="d0")
        r = PredictionRecord(prediction_id=f"p{i}", query=q, decision_id="d0", action_id="a0", made_at=clock.now(),
                             dist=Distribution(family="bernoulli", mean=p, params={"p": p}))
        reg.register(r)
        clock.advance(1.0)
        reg.resolve(f"p{i}", OutcomeObservation(query_id=f"q{i}", status="observed", value=y, observed_at=clock.now()))
    m = A.prediction_quality(str(tmp_path), {"d0"})
    assert m["n"] == 3 and m["n_tool_success"] == 1 and m["n_consequence"] == 2
    assert m["brier_binary"] == pytest.approx(((0.1) ** 2 + 0.8 ** 2 + 0.2 ** 2) / 3)
    # running frequency (Laplace) per metric: 0.5, 0.5, then 2/3 for page.changed
    assert m["brier_binary_running_frequency"] == pytest.approx((0.25 + 0.25 + (1 / 3) ** 2) / 3)
    assert A.prediction_quality(str(tmp_path), {"other"})["n"] == 0


def test_summary_contrasts_are_paired_by_seed_and_objective():
    def arm(name, ach):
        return {"arm": name, "seed": 0, "rows": [{"index": i, "achieved": a, "verified_value": a, "influence": {},
                                                  "prediction": {}} for i, a in enumerate(ach)]}
    s = A.summarise([arm("E", [1.0, 1.0, 0.0]), arm("Ef", [0.0, 1.0, 0.0])], {"unpaired": []})
    assert s["arms"]["E"]["achieved"] == pytest.approx(2 / 3)
    assert s["contrasts"]["E-Ef"]["units"] == 3 and s["contrasts"]["E-Ef"]["achieved"]["mean"] == pytest.approx(1 / 3)
    s2 = A.summarise([arm("E", [1.0]), arm("Ef", [0.0])], {"unpaired": [0]})
    assert s2["contrasts"]["E-Ef"]["units"] == 0                                  # an unpaired seed is not compared


def test_transfer_protocol_refuses_test_families_seen_in_training(tmp_path):
    assert T.main(["protocol", "--train", "SW:rle,MECH:7", "--test", "mech:9", "--root", str(tmp_path)]) == 2
    assert T._families("SW:rle, PLANWEB:staging") == ["PLANWEB", "SW"]


def test_auc_and_history_cut_sensitivity():
    assert A.auc([(0.9, 1.0), (0.2, 0.0), (0.4, 1.0), (0.4, 0.0)]) == pytest.approx(0.875)
    assert A.auc([(0.9, 1.0)]) is None
    decs = [{"decision_id": f"d{i}", "chosen_index": 0,
             "candidates": [{"extras": {"cq_p_new": pm, "cq_cut_p_new": pc}}]}
            for i, (pm, pc) in enumerate([(0.9, 0.5), (0.2, 0.5)])]
    out = A.history_sensitivity(decs, {"d0": {"result.new": 1.0}, "d1": {"result.new": 0.0}})
    r = out["result.new"]
    assert r["n"] == 2 and r["brier_model"] == pytest.approx((0.01 + 0.04) / 2) and r["brier_history_cut"] == 0.25
    assert r["history_gain"] == pytest.approx(0.25 - 0.025)
