"""Writes cam_live/docs/status/B.json from the evidence files (numbers are read, never typed)."""
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = "/workspace/camlive/cam_live"
EV = os.path.join(ROOT, "docs", "evidence", "B")
TR = os.path.join(ROOT, "docs", "evidence", "test_results")


def load(name):
    with open(os.path.join(EV, name)) as f:
        return json.load(f)


def junit(name):
    p = os.path.join(TR, name)
    if not os.path.exists(p):
        return None
    r = ET.parse(p).getroot()
    s = r if r.tag == "testsuite" else r.find("testsuite")
    t, f, e, sk = (int(s.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
    return {"passed": t - f - e - sk, "failed": f + e, "skipped": sk, "seconds": round(float(s.get("time", 0)), 1)}


old = json.load(open(os.path.join(ROOT, "docs", "status", "B.json")))
diag = load("diagnostics.json")
prop = load("proposals_real_backbone.json")
real = load("real_config.json")
meas = load("measured.json")
slow = load("measured_slow.json")
commit = subprocess.check_output(["git", "-C", "/workspace/camlive", "rev-parse", "HEAD"]).decode().strip() \
    if len(sys.argv) < 2 else sys.argv[1]

T = "tests/predict/"
CMD_DEFAULT = ("cd /workspace/camlive && CAM_LIVE_B_MEASURE=/workspace/camlive/cam_live/docs/evidence/B/measured.json "
               ".venv/bin/python -m pytest cam_live/tests/predict -q --rootdir=cam_live "
               "--junitxml=cam_live/docs/evidence/test_results/B.xml")
CMD_SLOW = ("cd /workspace/camlive && CAM_LIVE_B_MEASURE=/workspace/camlive/cam_live/docs/evidence/B/measured_slow.json "
            ".venv/bin/python -m pytest cam_live/tests/predict/test_learning_evidence.py -m slow -q --rootdir=cam_live "
            "--junitxml=cam_live/docs/evidence/test_results/B_slow.xml")
CMD_GPU_PROP = prop["command"] + " --junitxml=cam_live/docs/evidence/test_results/B_gpu_proposer.xml"
CMD_GPU_REAL = real["command"] + " --junitxml=cam_live/docs/evidence/test_results/B_gpu_real_config.xml"
CMD_DIAG = ("cd /workspace/camlive && PYTHONPATH=cam_live/src .venv/bin/python -m cam_live.predict.diagnose "
            "--only 1a --out <tmp>/diag_1a.json ; ... --only 1b,2,3,4,5 --out <tmp>/diag_fam.json ; merged into "
            "cam_live/docs/evidence/B/diagnostics.json (equivalent single command: python -m cam_live.predict.diagnose)")
E_DIAG, E_PROP, E_REAL = ("docs/evidence/B/diagnostics.json", "docs/evidence/B/proposals_real_backbone.json",
                          "docs/evidence/B/real_config.json")
SRC = "src/cam_live/predict/"
LIM_COMMON = ("Learning evidence is at debug scale only (tiny random backbone, debug core, LabWorld; provenance "
              "'diagnostic'). On the real Qwen3-4B configuration the path is exercised at initialisation "
              "(docs/evidence/B/real_config.json), not trained. Not yet called by the integrated agent / runtime "
              "(master integrates).")

d1a = diag["1a_world_vs_marginal_same_mechanism"]["after_training"]
d1b = diag["1b_world_vs_marginal_new_mechanisms"]["after_training"]
d2 = diag["2_fast_adaptation_new_worlds"]
d3 = diag["3_evaluator_calibration_prospective"]
d4 = diag["4_value_of_information"]
d5 = diag["5_action_quality_vs_raw_outcome"]


def req(state, files, points, tests, commands, evidence, limitations):
    return {"state": state, "files": [SRC + f for f in files], "integration_points": points,
            "tests": [T + t for t in tests], "commands": commands, "evidence": evidence, "limitations": limitations}


def keep(rid):
    """Stage-1 tests of a requirement (still passing in the default suite)."""
    return [t[len(T):] if t.startswith(T) else t for t in old["requirements"][rid].get("tests", [])]


R = {}
R["PI-01"] = req("implemented", ["world.py", "dists.py", "heads.py", "providers.py", "predictor.py"],
                 ["cam_live.predict.predictor.Predictor.evaluate_candidates",
                  "cam_live.predict.providers.WorldModelLoss.loss", "cam_live.predict.heads.attach_heads"],
                 keep("PI-01") + ["test_predictor.py::test_predictions_are_registered_before_the_method_returns",
                                  "test_predictor.py::test_every_outcome_kind_is_predicted_registered_and_absorbed",
                                  "test_learning_evidence.py::test_world_model_learns_action_conditioned_counts_at_two_horizons",
                                  "test_gpu_real_config.py::test_predictor_decisions_and_providers_on_the_real_configuration"],
                 [CMD_DEFAULT, CMD_SLOW, CMD_GPU_REAL, CMD_DIAG], [E_DIAG, E_REAL],
                 "Beats the action-independent baseline on held-out lifetimes of the *same* mechanism at both horizons; "
                 "on held-out *new* mechanisms the heads alone do NOT beat it (gain CI includes 0) — there the gain "
                 "comes from the fast layer after the first observations. " + LIM_COMMON)
R["PI-02"] = req("implemented", ["registry.py", "predictor.py", "calibration.py"],
                 ["cam_live.predict.predictor.Predictor.evaluate_candidates",
                  "cam_live.predict.registry.PredictionRegistry.register", "cam_live.predict.registry.PredictionRegistry.resolve",
                  "cam_live.predict.predictor.Predictor.resolve"],
                 keep("PI-02") + ["test_predictor.py::test_predictions_are_registered_before_the_method_returns",
                                  "test_predictor.py::test_resolve_fills_the_records_once_and_scores_them",
                                  "test_predictor.py::test_success_forecasts_resolve_only_with_a_signed_resolved_objective_outcome",
                                  "test_learning_evidence.py::test_success_forecasts_are_prospective_and_scored_once"],
                 [CMD_DEFAULT, CMD_SLOW], ["docs/evidence/test_results/B.xml"],
                 "The registry is single-writer; registered_at lives in the registry log, not in the contract record "
                 "(B-CR-3). The cache that links later outcomes to decision-time features is in memory only.")
R["PI-03"] = req("implemented", ["providers.py", "world.py", "heads.py", "labdata.py"],
                 ["cam_live.predict.providers.WorldModelLoss", "cam_live.predict.providers.FastPriorLoss",
                  "cam_live.predict.providers.WorldModelAdapterLoss", "cam_live.predict.providers.default_providers"],
                 keep("PI-03") + ["test_providers.py::test_world_loss_trains_on_matured_outcomes_only",
                                  "test_providers.py::test_world_loss_gradient_reaches_core_heads_and_fast_prior_only",
                                  "test_providers.py::test_fast_prior_loss_is_prequential_within_an_objective",
                                  "test_providers.py::test_adapter_providers_send_prediction_gradient_into_the_semantic_adapters",
                                  "test_learning_evidence.py::test_family_training_uses_all_three_providers"],
                 [CMD_DEFAULT, CMD_SLOW, CMD_GPU_REAL, CMD_DIAG], [E_DIAG, E_REAL],
                 "Trained here with a plain optimiser (predict.labdata.train); running under D's ContinualLearner is "
                 "integration work. Adapter gradient is demonstrated (non-zero, bounded memory), adapter *learning* "
                 "from real experience is not. " + LIM_COMMON)
R["PI-04"] = req("implemented", ["world.py", "predictor.py", "labdata.py"],
                 ["cam_live.predict.predictor.at_horizons", "cam_live.predict.predictor.Predictor.evaluate_candidates",
                  "cam_live.predict.labdata.add_horizons"],
                 keep("PI-04") + ["test_predictor.py::test_predictions_are_registered_before_the_method_returns",
                                  "test_learning_evidence.py::test_world_model_learns_action_conditioned_counts_at_two_horizons"],
                 [CMD_DEFAULT, CMD_SLOW, CMD_DIAG], [E_DIAG],
                 "Two horizons (6 h, 2 d) measured; the horizon is a continuous input, more horizons are a matter of "
                 "asking. Stored experience keeps extra-horizon queries in result.expected_outcomes (B-CR-6).")
R["PI-05"] = req("implemented", ["world.py", "predictor.py", "heads.py"],
                 ["cam_live.predict.predictor.Predictor.evaluate_candidates", "cam_live.predict.world.WorldOutput.predictive",
                  "cam_live.predict.predictor.Predictor.observe_outcomes"],
                 keep("PI-05") + ["test_predictor.py::test_predictions_are_registered_before_the_method_returns",
                                  "test_predictor.py::test_outcomes_update_the_fast_belief_without_any_gradient_step",
                                  "test_predictor.py::test_every_outcome_kind_is_predicted_registered_and_absorbed"],
                 [CMD_DEFAULT, CMD_GPU_REAL], [E_REAL, "docs/evidence/B/measured.json"],
                 "Epistemic = bootstrapped ensemble with randomised priors (amortised) combined with the fast layer's "
                 "last-layer posterior (within lifetime) as independent factors; aleatoric from the head. The binary "
                 "combination is an approximation (logit shift), categorical is head-only (B-CR-10). Calibration of "
                 "the combined uncertainty on the real model was not measured.")
R["PI-06"] = req("implemented", ["providers.py", "world.py", "predictor.py"],
                 ["cam_live.predict.providers.record_rows", "cam_live.predict.world.build_targets",
                  "cam_live.predict.providers.WorldModelLoss.eligible"],
                 keep("PI-06") + ["test_providers.py::test_world_loss_trains_on_matured_outcomes_only",
                                  "test_predictor.py::test_outcomes_update_the_fast_belief_without_any_gradient_step",
                                  "test_predictor.py::test_resolve_fills_the_records_once_and_scores_them"],
                 [CMD_DEFAULT], ["docs/evidence/test_results/B.xml"], "")
R["PI-07"] = req("partial", ["planner.py", "imagination.py", "world.py"],
                 ["cam_live.predict.planner.LatentPlanner.plan", "cam_live.predict.planner.LatentPlanner.measure"],
                 keep("PI-07") + ["test_decision.py::test_planner_outputs_are_imagined_and_refused_by_every_outcome_api",
                                  "test_decision.py::test_imagination_horizon_follows_measured_error_on_real_transitions"],
                 [CMD_DEFAULT, CMD_GPU_REAL], ["docs/evidence/B/measured.json"],
                 "The mechanism is complete (particles, continuation policy, evaluator read-out, horizon controller fed "
                 "by held-out real transitions). It is NOT shown to be useful: the latent transition's measured error "
                 "on held-out real LabWorld transitions stays above the no-skill level at debug scale "
                 f"(k=1: {meas.get('transition_heldout_error_k1_trained'):.2f} after a short head-only fit, "
                 f"{meas.get('transition_heldout_error_k1_untrained'):.2f} untrained; 1.0 = predicting the mean), so "
                 "the controller correctly never allows more than one step and imagined values carry little "
                 "information. No comparison of decisions with and without planning was run.")
R["PI-08"] = req("implemented", ["policy.py", "predictor.py", "registry.py"],
                 ["cam_live.predict.policy.DecisionMaker.select", "cam_live.predict.policy.DecisionMaker.select_experiment"],
                 keep("PI-08") + ["test_decision.py::test_every_rule_records_the_exact_distribution_it_sampled_from",
                                  "test_decision.py::test_randomised_experiment_is_registered_before_assignment",
                                  "test_decision.py::test_action_distribution_depends_on_the_belief_latent_on_the_real_model",
                                  "test_learning_evidence.py::test_closed_loop_agent_registers_before_acting_and_learns_within_the_lifetime"],
                 [CMD_DEFAULT, CMD_SLOW, CMD_DIAG], [E_DIAG, "docs/evidence/B/measured.json"],
                 "All five rules select with exact recorded probabilities on the real model. Compared in closed loop "
                 "only greedy vs VOI-aware (no significant difference at debug scale, see scientific_failures); "
                 "Thompson / UCB / policy were not compared on a task.")
R["PI-09"] = req("implemented", ["candidates.py", "policy.py"],
                 ["cam_live.predict.candidates.BackboneProposer.propose", "cam_live.predict.policy.DecisionMaker.select"],
                 keep("PI-09") + ["test_proposer.py::test_tiny_backbone_proposals_are_merged_with_walker_and_skills",
                                  "test_proposer.py::test_backbone_text_is_parsed_strictly_and_keeps_its_provenance",
                                  "test_proposer.py::test_real_backbone_proposes_schema_valid_actions"],
                 [CMD_DEFAULT, CMD_GPU_PROP], [E_PROP],
                 "The bridge is an exact no-op at initialisation, so 'conditioned on the latent' is exercised but has "
                 "no effect until the adapters are trained; proposal usefulness (as opposed to validity) was not "
                 "measured. JSON-Schema support is a subset ($ref, if/then/else, patternProperties unchecked).")
R["PI-10"] = req("implemented", ["planner.py", "imagination.py", "registry.py", "predictor.py", "providers.py"],
                 ["cam_live.predict.imagination.refuse_imagined",
                  "cam_live.predict.planner.ImaginedEvaluation"],
                 keep("PI-10") + ["test_decision.py::test_planner_outputs_are_imagined_and_refused_by_every_outcome_api",
                                  "test_providers.py::test_imagined_values_cannot_become_training_targets",
                                  "test_predictor.py::test_every_outcome_kind_is_predicted_registered_and_absorbed"],
                 [CMD_DEFAULT], ["docs/evidence/test_results/B.xml"],
                 "contracts.OutcomeObservation has no imagined flag (B-CR-8): B never builds one from a model output "
                 "and refuses sources named 'imagin*', but another package could still wrap an imagined value.")
R["SE-01"] = req("implemented", ["evaluator.py", "heads.py", "predictor.py", "providers.py"],
                 ["cam_live.predict.predictor.Predictor.evaluate_candidates",
                  "cam_live.predict.predictor.Predictor.belief_value"],
                 keep("SE-01") + ["test_predictor.py::test_success_forecasts_resolve_only_with_a_signed_resolved_objective_outcome",
                                  "test_providers.py::test_evaluator_loss_needs_a_signed_resolved_outcome"],
                 [CMD_DEFAULT, CMD_GPU_REAL], [E_REAL], LIM_COMMON)
R["SE-02"] = req("implemented", ["providers.py", "evaluator.py"],
                 ["cam_live.predict.providers.EvaluatorLoss.add_outcome", "cam_live.predict.providers.EvaluatorLoss.loss"],
                 keep("SE-02") + ["test_providers.py::test_evaluator_loss_needs_a_signed_resolved_outcome",
                                  "test_providers.py::test_overconfident_evaluator_receives_corrective_gradient",
                                  "test_learning_evidence.py::test_family_training_uses_all_three_providers"],
                 [CMD_DEFAULT, CMD_SLOW], ["docs/evidence/test_results/B.xml"],
                 "Whoever reconciles verified outcomes must call EvaluatorLoss.add_outcome (integration). "
                 "VerifiedOutcome carries no achievement time, so the time-to-achievement head gets a target only "
                 "when achieved_at is supplied (or as right-censoring on failure).")
R["SE-03"] = req("implemented", ["evaluator.py", "providers.py", "world.py", "dists.py"],
                 ["cam_live.predict.evaluator.GoalEvaluator",
                  "cam_live.predict.providers.EvaluatorLoss"],
                 keep("SE-03") + ["test_providers.py::test_evaluator_loss_needs_a_signed_resolved_outcome",
                                  "test_predictor.py::test_every_outcome_kind_is_predicted_registered_and_absorbed"],
                 [CMD_DEFAULT], ["docs/evidence/test_results/B.xml"],
                 "On the real model the distributional evaluator heads are trained and produce finite likelihoods, "
                 "but their accuracy / calibration was measured only at tensor level (stage 1). Sustainability and "
                 "other future outcomes are asked as world-model queries, not dedicated heads.")
R["SE-04"] = req("partial", ["calibration.py", "registry.py", "predictor.py", "diagnose.py"],
                 ["cam_live.predict.registry.PredictionRegistry.score", "cam_live.predict.predictor.Predictor.resolve_objective",
                  "cam_live.predict.diagnose.calibration"],
                 keep("SE-04") + ["test_predictor.py::test_success_forecasts_resolve_only_with_a_signed_resolved_objective_outcome",
                                  "test_learning_evidence.py::test_success_forecasts_are_prospective_and_scored_once"],
                 [CMD_DEFAULT, CMD_SLOW, CMD_DIAG], [E_DIAG],
                 "The measurement is implemented and prospective (forecasts registered at decision time, resolved by "
                 "the signed verified outcome, scored per lifetime cluster). What it measured on the real debug model "
                 "is in measured / scientific_failures: see evaluator_calibration.")
R["SE-05"] = req("implemented", ["evaluator.py", "diagnose.py", "predictor.py"],
                 ["cam_live.predict.evaluator.action_quality", "cam_live.predict.evaluator.outcome_decomposition"],
                 keep("SE-05") + ["test_learning_evidence.py::test_action_quality_is_separated_from_luck"],
                 [CMD_DEFAULT, CMD_SLOW, CMD_DIAG], [E_DIAG],
                 "On the real debug model quality is far less luck-driven than the raw outcome, but the raw outcome "
                 "is the better indicator of the decision's true advantage there (the model's ranking of actions in "
                 "a new world is weak). Not yet consumed by the reward workstream's signals.")
R["SE-06"] = req("partial", ["voi.py", "predictor.py", "diagnose.py", "heads.py"],
                 ["cam_live.predict.predictor.Predictor.evaluate_candidates", "cam_live.predict.voi.voi_sampling",
                  "cam_live.predict.predictor.Predictor.downstream_signals", "cam_live.predict.voi.DownstreamValueEstimator"],
                 keep("SE-06") + ["test_predictor.py::test_voi_is_decision_relevant_not_surprise",
                                  "test_learning_evidence.py::test_value_of_information_fast_path_ignores_the_noisy_gauge"],
                 [CMD_DEFAULT, CMD_SLOW, CMD_DIAG], [E_DIAG],
                 "Decision-relevant VOI through the fast posterior works on the real model and is exactly zero for the "
                 "unpredictable-but-irrelevant gauge (surprise is not value). NOT done / not shown: (1) the probe is "
                 "not valued above the gauge; (2) VOI-aware selection did not beat greedy; (3) the learned "
                 "downstream-usefulness estimator is registered on the model and has its signal vector, but no "
                 "LossProvider trains it and it is not scored against realised downstream learning on the real "
                 "model (stage 1, tensor level: it did not beat the computed VOI).")
R["AE-01"] = req("implemented", ["policy.py", "registry.py"],
                 ["cam_live.predict.policy.DecisionMaker.propose_experiment", "cam_live.predict.policy.DecisionMaker.select_experiment",
                  "cam_live.predict.registry.ExperimentRegistry"],
                 keep("AE-01") + ["test_decision.py::test_randomised_experiment_is_registered_before_assignment"],
                 [CMD_DEFAULT], ["docs/evidence/test_results/B.xml"],
                 "The learner proposes one kind of experiment: a randomised comparison of the two candidates whose "
                 "order it is least sure of; question and hypothesis only restate its registered predictions. It does "
                 "not form mechanistic explanations, and concluding an experiment (analyse / conclude) and revising "
                 "strategy from it are left to the agent loop.")
R["CU-12"] = req("implemented", ["candidates.py"],
                 ["cam_live.predict.candidates.BackboneProposer.propose", "cam_live.predict.candidates.schema_candidates",
                  "cam_live.predict.candidates.parse_actions"],
                 keep("CU-12") + ["test_proposer.py::test_tiny_backbone_proposals_are_merged_with_walker_and_skills",
                                  "test_proposer.py::test_backbone_text_is_parsed_strictly_and_keeps_its_provenance",
                                  "test_proposer.py::test_real_backbone_proposes_schema_valid_actions"],
                 [CMD_DEFAULT, CMD_GPU_PROP], [E_PROP],
                 "Measured on LabWorld tools and on a hand-written list of generic browser / code descriptors, not on "
                 "the harness's real discover_tools() output. Whether the real backbone proposes multi-step programs "
                 "was not measured (programs are parsed and merged; tested with written text).")

tests = {"default_cpu": dict(junit("B.xml") or {}, command=CMD_DEFAULT),
         "slow": dict(junit("B_slow.xml") or {}, command=CMD_SLOW),
         "gpu_proposer_qwen3_4b": dict(junit("B_gpu_proposer.xml") or {}, command=CMD_GPU_PROP),
         "gpu_real_config_qwen3_4b": dict(junit("B_gpu_real_config.xml") or {}, command=CMD_GPU_REAL)}
if junit("B_gpu.xml"):
    tests["gpu_device_stage1"] = junit("B_gpu.xml")


def g(d):
    return {k: round(float(v), 4) for k, v in d.items() if k in ("mean", "lo", "hi", "n", "n_rows")}


measured = {
    "tests": tests,
    "diagnostics_source": E_DIAG + " (debug scale, LabWorld, provenance diagnostic)", "diagnostics_command": CMD_DIAG,
    "world_same_mechanism_heldout_nll": {h: {"model": round(d1a[h]["model_nll"], 4), "marginal": round(d1a[h]["marginal_nll"], 4),
                                             "oracle": round(d1a[h]["oracle_nll"], 4), "gain_vs_marginal": g(d1a[h]["gain_vs_marginal"]),
                                             "spearman_mean_vs_truth": round(d1a[h]["model_mean_vs_truth_spearman"], 3)}
                                         for h in ("6h", "2d")},
    "world_new_mechanisms_heldout_nll": {h: {"model": round(d1b[h]["model_nll"], 4), "marginal": round(d1b[h]["marginal_nll"], 4),
                                             "oracle": round(d1b[h]["oracle_nll"], 4), "gain_vs_marginal": g(d1b[h]["gain_vs_marginal"])}
                                         for h in ("6h", "2d")},
    "fast_adaptation_new_worlds": {"nll_gain_after_first_observation": g(d2["after_first_observation"]["nll_gain"]),
                                   "abs_err_gain_after_first_observation": g(d2["after_first_observation"]["abs_err_gain"]),
                                   "by_k": {k: {"nll_adapted": round(v["nll_adapted"], 3),
                                                "nll_no_adaptation": round(v["nll_no_adaptation"], 3),
                                                "nll_gain": g(v["nll_gain"])} for k, v in d2["by_k"].items()}},
    "evaluator_calibration": {w: {"n": d3[w]["n"], "n_lifetimes": d3[w]["n_lifetimes"], "base_rate": round(d3[w]["base_rate"], 3),
                                  "mean_p": round(d3[w]["mean_p"], 3), "brier": g(d3[w]["brier"]),
                                  "brier_of_base_rate": round(d3[w]["brier_of_base_rate"], 4),
                                  "slope": round(d3[w]["calibration"]["slope"], 3),
                                  "slope_lo": round(d3[w]["calibration"]["slope_lo"], 3),
                                  "slope_hi": round(d3[w]["calibration"]["slope_hi"], 3),
                                  "ece": round(d3[w]["ece"]["ece"], 4)} for w in ("untrained", "trained")},
    "voi_probe_vs_gauge": {p: {"probe": g(d4["probe_vs_noisy_gauge"][p]["voi_probe"]),
                               "gauge": g(d4["probe_vs_noisy_gauge"][p]["voi_noisy_gauge"]),
                               "act": g(d4["probe_vs_noisy_gauge"][p]["voi_act"]),
                               "probe_minus_gauge": g(d4["probe_vs_noisy_gauge"][p]["probe_minus_gauge"])}
                           for p in ("fast", "slow")},
    "voi_closed_loop": {"n_seeds": d4["closed_loop"]["n_seeds"],
                        "interventions_greedy": g(d4["closed_loop"]["greedy"]["interventions"]),
                        "interventions_voi": g(d4["closed_loop"]["voi"]["interventions"]),
                        "interventions_greedy_minus_voi": g(d4["closed_loop"]["paired_both_reached"]["interventions_greedy_minus_voi"]),
                        "reached_fraction": {m: d4["closed_loop"][m]["reached_fraction"] for m in ("greedy", "voi")}},
    "action_quality": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d5.items()},
    "real_backbone_proposals": {k: {x: (round(v[x], 3) if isinstance(v[x], float) else v[x]) for x in
                                    ("n_generations", "n_items", "n_backbone_valid", "fraction_valid_of_items",
                                     "fraction_valid_of_lines", "mean_merged_candidates", "rejection_reasons")}
                                for k, v in prop["sets"].items()},
    "real_configuration": {k: real[k] for k in ("heads_total", "head_parameters", "evaluate_seconds_cached_embeddings",
                                                "peak_gpu_gb", "policy_kl_under_belief_permutation_init")}
    | {"adapter_grad_norm": real["slow_adapters"]["grad_norms"]["semantic_adapters"],
       "adapter_extra_peak_gb": real["slow_adapters"]["extra_peak_gb"]},
    "policy_latent_dependence_debug_model": {k: meas[k] for k in meas if k.startswith("policy_")},
    "transition_heldout_error_debug_model": {k: meas[k] for k in meas if k.startswith("transition_heldout")},
    "slow_tests": slow,
    "stage1_tensor_level": {k: v for k, v in old["measured"].items()
                            if k not in ("tests_default_cpu", "tests_gpu_marked", "source")},
}

c3t, c3u = d3["trained"], d3["untrained"]
run1 = load("diagnostics_family_run1_evaluator_60_lifetimes.json")
r1t, r1u = (run1["3_evaluator_calibration_prospective"][k] for k in ("trained", "untrained"))
cl = d4["closed_loop"]["paired_both_reached"]["interventions_greedy_minus_voi"]
failures = [
    f"World model on NEW mechanisms (heads only, no adaptation) does not beat the action-independent baseline: "
    f"held-out NLL {d1b['6h']['model_nll']:.3f} vs {d1b['6h']['marginal_nll']:.3f} (6 h) and {d1b['2d']['model_nll']:.3f} vs "
    f"{d1b['2d']['marginal_nll']:.3f} (2 d); gain CIs {g(d1b['6h']['gain_vs_marginal'])} / {g(d1b['2d']['gain_vs_marginal'])}. "
    "At debug scale the core did not learn to read an unseen channel's rate from the features in its context.",
    f"Fast adaptation lowers predictive NLL after the first observation (gain {g(d2['after_first_observation']['nll_gain'])}) "
    f"but NOT the absolute error of the predicted mean (gain {g(d2['after_first_observation']['abs_err_gain'])}): the "
    "posterior mostly corrects the spread and the log-rate, the mean stays noisy.",
    f"Evaluator calibration, prospective, held-out lifetimes: Brier {c3u['brier']['mean']:.3f} untrained -> "
    f"{c3t['brier']['mean']:.3f} trained (CI {c3t['brier']['lo']:.3f}..{c3t['brier']['hi']:.3f}); predicting the base rate "
    f"gives {c3t['brier_of_base_rate']:.3f}. brier_improved={d3.get('brier_improved')}, beats_base_rate={d3.get('beats_base_rate')}; "
    f"calibration slope {c3t['calibration']['slope']:.2f} (CI {c3t['calibration']['slope_lo']:.2f}..{c3t['calibration']['slope_hi']:.2f}). "
    f"The trained evaluator is a calibrated constant (mean forecast {c3t['mean_p']:.3f}, base rate {c3t['base_rate']:.3f}, "
    f"ECE {c3t['ece']['ece']:.3f}): it does not discriminate between lifetimes at debug scale. "
    f"A first run that trained it on only {run1['family_model']['n_train_lifetimes']} lifetimes was worse than the "
    f"untrained constant (Brier {r1t['brier']['mean']:.3f} vs {r1u['brier']['mean']:.3f}; "
    "docs/evidence/B/diagnostics_family_run1_evaluator_60_lifetimes.json): it memorised lifetimes. The reported run "
    f"trains it on batches drawn from {diag['family_model'].get('n_evaluator_lifetimes')} lifetimes.",
    f"VOI of the probe is not higher than VOI of the noisy gauge. Fast-layer path: both exactly 0 (a real-valued reading "
    f"cannot update the count posterior; posteriors are per kind). Slow path (imagined reading enters the context): "
    f"probe {g(d4['probe_vs_noisy_gauge']['slow']['voi_probe'])} vs gauge {g(d4['probe_vs_noisy_gauge']['slow']['voi_noisy_gauge'])} — "
    "the debug-scale core has not learned to use probe readings. Only acting on an uncertain channel has positive VOI "
    f"({g(d4['probe_vs_noisy_gauge']['fast']['voi_act'])}).",
    f"VOI-aware selection does not reach the target with fewer interventions than greedy: greedy minus VOI = {g(cl)} "
    f"over {d4['closed_loop']['n_seeds']} paired seeds (both always reached the target).",
    f"Action quality vs raw outcome: quality is much less luck-driven (Spearman with true luck "
    f"{d5['spearman_quality_vs_true_luck']:.2f} vs {d5['spearman_raw_outcome_vs_true_luck']:.2f}) but the raw outcome "
    f"correlates better with the decision's true advantage ({d5['spearman_raw_outcome_vs_true_advantage']:.2f} vs "
    f"{d5['spearman_quality_vs_true_advantage']:.2f}) in new worlds.",
    f"Latent transition on held-out real transitions is worse than predicting the mean belief (normalised error "
    f"{meas.get('transition_heldout_error_k1_trained'):.2f} at k=1 after a short fit; "
    f"{diag['family_model']['final'].get('transition_nmse', float('nan')):.2f} batch NMSE at the end of family training): "
    "imagination never extends beyond one step and is not shown to help.",
    f"At random initialisation the policy's dependence on the belief is small in absolute terms (KL "
    f"{meas.get('policy_kl_under_belief_permutation_real_model_init'):.1e} debug model, "
    f"{real['policy_kl_under_belief_permutation_init']:.1e} real configuration); "
    f"{meas.get('policy_kl_under_belief_permutation_real_model_trained'):.2f} after imitating a history-dependent behaviour.",
] + ["[stage 1, tensor level] " + s for s in old["scientific_failures"][:4]]

not_done = [
    "Nothing in cam_live.agent / runtime calls cam_live.predict yet (master integrates): Predictor, DecisionMaker, "
    "BackboneProposer, LatentPlanner and default_providers are ready and documented in docs/B/API.md.",
    "Providers were run with predict.labdata.train (plain Adam), not under Workstream D's ContinualLearner; "
    "EvaluatorLoss.add_outcome must be called by whoever reconciles verified outcomes.",
    "No training on the real Qwen3-4B configuration: only an initialisation-level pass (prediction, decision, fast update, "
    "one backward per timescale). All learning evidence is debug scale in LabWorld.",
    "The learned downstream-usefulness estimator (heads.downstream) has no LossProvider and is not scored against "
    "realised downstream learning on the real model.",
    "No LossProvider trains the candidate policy (that is the reward workstream's inner update); B only shows that the "
    "policy head depends on the belief and can be trained.",
    "Exploration rules are not compared with each other on a task beyond greedy vs VOI-aware.",
    "The Predictor's cache of decision-time features is in memory: after a restart, outcomes of earlier predictions "
    "resolve their records but no longer update the fast belief (no rebuild from the experience store).",
    "Experiment lifecycle beyond registration and assignment (analyse / conclude / revise) is available in "
    "ExperimentRegistry but not driven by B.",
    "Planner: no evidence that imagined values improve decisions; continuation policy is the (untrained) candidate policy.",
    "Binary fast-layer combination is an approximation; categorical outcomes are head-only; real-valued readings cannot "
    "inform count posteriors (B-CR-10).",
    "heads.scaler (per-metric location / scale of real-valued outcomes) is plain data, not a tensor: the checkpoint "
    "code must store heads.scaler.state() next to the weights.",
    "Diagnostics are statistically, not bit-wise, reproducible: record ids come from uuid4 (contracts.new_id) and "
    "select the bootstrap resamples of the ensemble.",
    "JSON-Schema support is a subset ($ref, if/then/else, patternProperties, dependent*, format unchecked).",
    "Registries are single-writer.",
    "Master-owned contracts unchanged: 11 change requests open in docs/change_requests/B.md.",
]

status = {
    "workstream": "B", "commit": commit,
    "summary": ("Stage 1 + stage 2. Prediction and decision-making under src/cam_live/predict, wired onto the real "
                "CamLiveModel: five heads registered on the model, five LossProviders (world model incl. fast-prior and "
                "latent-consistency terms, ALPaCA-style fast prior, evaluator on signed verified outcomes, and adapter "
                "variants), the runtime Predictor (registered multi-horizon predictions, immediate fast-belief update, "
                "resolution, decision-relevant VOI), DecisionMaker (exact probabilities for five rules, self-proposed "
                "randomised experiments), LatentPlanner, BackboneProposer (100 % schema-valid proposals from Qwen3-4B on "
                "two tool sets), and debug-scale learning evidence in LabWorld with honest failures recorded."),
    "requirements": R,
    "public_api": [
        "predict.heads.attach_heads(model, pcfg=None) -> PredictHeads(cfg, world, transition, evaluator, policy, downstream, scaler)",
        "predict.heads.PredictConfig.from_cfg(cfg)  # section 'predict'",
        "predict.providers.default_providers(heads, check_signature=None, *, adapters=True) -> List[LossProvider]",
        "predict.providers.WorldModelLoss(heads) | FastPriorLoss(heads) | EvaluatorLoss(heads, check_signature) | WorldModelAdapterLoss(heads) | EvaluatorAdapterLoss(heads, check_signature)",
        "EvaluatorLoss.add_outcome(outcome: VerifiedOutcome, *, deadline, achieved_at=None, trajectory=None, magnitude_is_count=True) -> bool",
        "predict.predictor.Predictor(model, fast_state, registry, clock, cfg=None, *, heads=None, model_version='', checkpoint_id='')",
        "Predictor.evaluate_candidates(context_items, goal_text, candidates, queries=None, *, decision_id=None, objective_id='', deadline=None, objective_scale=1.0, validate=None, compute_voi=True, generator=None) -> List[CandidateEvaluation]",
        "Predictor.observe_outcomes(outcomes) -> {'n','surprise','kl','change_detected','details','skipped'}",
        "Predictor.resolve(outcomes) -> List[PredictionRecord] ; .resolve_objective(verified, check_signature) ; .adopt_queries(action_id, env_queries) ; .commit(decision_id, chosen_action_id) ; .belief_value(context_items, goal_text, *, deadline=None)",
        "predict.predictor.at_horizons(query, horizons_s) -> List[OutcomeQuery]",
        "predict.policy.DecisionMaker(model, cfg=None, *, heads=None, clock=None, experiments=None, seed=0)",
        "DecisionMaker.select(evaluations, mode='thompson', *, objective_id='', decision_id=None, ts=None, generator=None, **decision_fields) -> contracts.Decision",
        "DecisionMaker.propose_experiment(evaluations, top_k=6) -> dict | None ; .select_experiment(evaluations, arms, *, question='', hypothesis='', experiment_id=None, arm_probs=None, ...) -> (Decision, ExperimentRecord)",
        "predict.planner.LatentPlanner(model, cfg=None, *, heads=None, controller=None).measure(store, sequences) / .plan(context_items, goal_text, candidates, *, now, deadline=None, horizon=None, ...) -> List[ImaginedEvaluation]",
        "predict.candidates.BackboneProposer(model, *, k=8, max_new_tokens=384, temperature=0.7, per_tool=4).propose(tools, observation_digest, *, objective='', latent=None, skills=(), vocab=(), validate=None, ...) -> ProposalResult(actions, stats, rejections, raw)",
        "python -m cam_live.predict.diagnose [--quick] [--only 1a,1b,2,3,4,5] [--out PATH] [--update]",
    ] + [s for s in old["public_api"]],
    "change_requests": 11, "packages_installed": [],
    "measured": measured, "not_done": not_done, "scientific_failures": failures,
}
sys.path.insert(0, os.path.join(ROOT, "src"))
import importlib
for rid, r in R.items():
    for ip in r["integration_points"]:
        mod, obj = ip, None
        while mod:
            try:
                obj = importlib.import_module(mod)
                break
            except ImportError:
                mod = mod.rpartition(".")[0]
        assert obj is not None, ip
        for attr in [a for a in ip[len(mod):].split(".") if a]:
            obj = getattr(obj, attr)
    for t in r["tests"]:
        path, fn = t.split("::")[0], t.split("::")[-1]
        assert os.path.exists(os.path.join(ROOT, path)), t
        assert ("def " + fn + "(") in open(os.path.join(ROOT, path)).read(), t
    for f in r["files"]:
        assert os.path.exists(os.path.join(ROOT, f)), f
    for e in r["evidence"]:
        assert os.path.exists(os.path.join(ROOT, e)), e
with open(os.path.join(ROOT, "docs", "status", "B.json"), "w") as f:
    json.dump(status, f, indent=1)
print("written", len(R), "requirements;", {k: v["state"] for k, v in R.items()})
print(json.dumps(tests, indent=0))
