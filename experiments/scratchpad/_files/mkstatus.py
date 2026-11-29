"""Compose docs/status/D.json for the whole workstream (stage 1 + stage 2) from the evidence files."""
import json, subprocess, sys, xml.etree.ElementTree as ET
ROOT = "/workspace/camlive/cam_live"
old = json.load(open(f"{ROOT}/docs/status/D.json"))
diag = json.load(open(f"{ROOT}/docs/evidence/D/diagnostics.json"))
real = json.load(open(f"{ROOT}/docs/evidence/D/real_update.json"))
commit = sys.argv[1]

def junit(path):
    t = ET.parse(path).getroot()
    s = t if t.tag == "testsuite" else t[0]
    return {k: int(s.attrib[k]) for k in ("tests", "failures", "errors", "skipped")} | {"time": float(s.attrib["time"])}

jd, js, jg = junit(f"{ROOT}/docs/evidence/test_results/D.xml"), junit(f"{ROOT}/docs/evidence/test_results/D_slow.xml"), junit(f"{ROOT}/docs/evidence/test_results/D_gpu.xml")
T = "tests/credit/"
CMD = "cd /workspace/camlive && .venv/bin/python -m pytest cam_live/tests/credit -q --rootdir=cam_live --junitxml=cam_live/docs/evidence/test_results/D.xml"
CMD_SLOW = "cd /workspace/camlive && .venv/bin/python -m pytest cam_live/tests/credit -q --rootdir=cam_live -m slow --junitxml=cam_live/docs/evidence/test_results/D_slow.xml"
CMD_GPU = "cd /workspace/camlive && .venv/bin/python -m pytest cam_live/tests/credit -q --rootdir=cam_live -m gpu --junitxml=cam_live/docs/evidence/test_results/D_gpu.xml"
CMD_DIAG = "cd /workspace/camlive && .venv/bin/python -m cam_live.credit.diagnose"
CMD_REAL = "cd /workspace/camlive && .venv/bin/python -m cam_live.credit.diagnose --real"
EV = ["docs/evidence/test_results/D.xml", "docs/evidence/test_results/D_slow.xml", "docs/evidence/D/diagnostics.json"]
L, P, R, C, E = "test_learner.py::", "test_providers.py::", "test_retention.py::", "test_learner_checkpoint.py::", "test_evidence.py::"
req = old["requirements"]

def upd(rid, state, files=(), points=(), tests=(), commands=(), evidence=(), limitations=None):
    r = req[rid]
    r["state"] = state
    for key, extra in (("files", files), ("integration_points", points), ("tests", [T + t for t in tests]),
                       ("commands", commands), ("evidence", evidence)):
        r[key] = list(dict.fromkeys(list(r.get(key, [])) + list(extra)))
    if limitations is not None:
        r["limitations"] = limitations

lrn, crd, ret, rst, exp = diag["learning"], diag["credit"], diag["retention"], diag["restart"], diag["export"]
nll = lrn["heldout_prediction_nll"]
sel = crd["selection"]
upd("NA-08", "implemented", ["src/cam_live/credit/learner.py", "src/cam_live/credit/labkit.py", "src/cam_live/credit/diagnose.py"],
    ["cam_live.credit.learner.ContinualLearner.learn", "cam_live.credit.learner.ContinualLearner.register"],
    [L + "test_frequent_update_changes_experiential_and_heads_and_says_exactly_what_happened",
     L + "test_the_reward_group_never_receives_a_gradient_or_a_step",
     L + "test_no_loss_supplies_more_than_the_cap_of_the_experiential_gradient",
     L + "test_learning_rate_schedule_clipping_and_optimizers_per_group",
     E + "test_stored_experience_changes_experiential_weights_and_improves_held_out_prediction",
     E + "test_real_configuration_one_frequent_and_one_slow_adapter_update"],
    [CMD, CMD_SLOW, CMD_GPU, CMD_DIAG, CMD_REAL], EV + ["docs/evidence/D/real_update.json", "docs/evidence/test_results/D_gpu.xml"],
    "Shown at debug scale (tiny random backbone, 0.2 M-parameter core) on LabWorld diagnostic experience, and as single updates "
    "on Qwen3-4B + the 50m core (36 stored decisions). No learning curve exists for the real configuration and none on live "
    "experience. The prediction loss used in D's evidence is D's local wrapper of Workstream B's stage-1 world heads "
    "(credit.labkit.WorldPredictionProvider), not B's own provider. Held-out improvement is in mean NLL "
    f"({nll['before']:.3f} -> {nll['after']:.3f}, change {nll['change']:.3f} +- {nll['se']:.3f} SE, n={nll['n']}); the median "
    f"NLL did not improve ({nll['median_before']:.3f} -> {nll['median_after']:.3f}) and only {nll['share_improved']:.0%} of the "
    "held-out records improved: the gain is in the over-confident tail. The learner is not yet called by agent.py.")
upd("CL-02", "implemented", ["src/cam_live/credit/learner.py"],
    ["cam_live.credit.learner.ContinualLearner.learn", "cam_live.credit.learner.ContinualLearner.probe",
     "contracts.LearningUpdateRecord (hash_before / hash_after / weight_delta / prediction_change / notes)"],
    [L + "test_frequent_update_changes_experiential_and_heads_and_says_exactly_what_happened",
     L + "test_weights_that_change_without_changing_behaviour_are_flagged",
     E + "test_stored_experience_changes_experiential_weights_and_improves_held_out_prediction"],
    [CMD, CMD_SLOW, CMD_DIAG], EV,
    "The behavioural probe is whatever probes the agent registers (D's evidence: belief / decision latents, D's wrapper of B's "
    "world predictions, B's stage-1 policy head). The policy head is not trained by any loss D owns, so its probabilities move "
    "only through the latents. Loss shares, strata and the behaviour flag live as JSON in LearningUpdateRecord.notes "
    "(change request D-11).")
upd("CL-03", "implemented", ["src/cam_live/credit/learner.py", "src/cam_live/credit/providers.py"],
    ["cam_live.credit.learner.ContinualLearner._slow_update", "cam_live.credit.learner.encode_with_adapter_grad",
     "cam_live.credit.providers.BridgeGroundingProvider"],
    [L + "test_slow_adapter_update_runs_every_adapter_every_frequent_updates_and_reaches_lora_and_bridge",
     L + "test_slow_update_that_hurts_held_out_validation_is_reverted", L + "test_take_and_bridge_provider_on_real_latents",
     E + "test_stored_experience_changes_experiential_weights_and_improves_held_out_prediction",
     E + "test_real_configuration_one_frequent_and_one_slow_adapter_update"],
    [CMD, CMD_SLOW, CMD_GPU, CMD_REAL], EV + ["docs/evidence/D/real_update.json"],
    "Adapter updates happen and are measured (gradient and delta of LoRA and bridge separately); whether they improve semantic "
    "understanding is NOT shown: on Qwen3-4B there is one slow update on 4 records, and at debug scale the held-out grounding "
    f"loss moved {lrn['heldout_provider_loss']['before'].get('bridge_grounding', float('nan')):.3f} -> "
    f"{lrn['heldout_provider_loss']['after'].get('bridge_grounding', float('nan')):.3f} on a random tiny LM. On the real model the "
    "world-NLL path into LoRA is three orders of magnitude weaker than the grounding loss (gradient norms "
    f"{real['slow_adapters']['notes']['adapter_grad_norm_by_loss']}). The adapter graph covers the newest grad_last context "
    "items plus all candidate and goal texts; encode_decisions itself cannot bound it (change request D-8).")
upd("CL-04", "implemented", ["src/cam_live/credit/retention.py", "src/cam_live/credit/checkpoint.py"],
    ["cam_live.credit.retention.AnchorSet", "cam_live.credit.retention.RetentionProvider",
     "cam_live.credit.retention.measure_forgetting", "cam_live.credit.retention.retention_metrics"],
    [R + "test_anchor_penalty_is_zero_at_the_reference_and_measures_functional_change",
     R + "test_measure_forgetting_reports_nll_calibration_and_decision_agreement",
     R + "test_retention_provider_keeps_the_anchored_function_closer_while_a_new_family_is_learned",
     E + "test_forgetting_is_measured_and_the_retention_mechanism_reduces_it"],
    [CMD, CMD_SLOW, CMD_DIAG], EV,
    "One pair of LabWorld families at debug scale, one seed. 'Decision agreement' is measured on B's stage-1 policy head, which "
    "no loss in this experiment trains. The retention arm combines family-balanced replay with the functional regulariser; "
    "their separate contributions were not measured. Anchors are chosen by the caller (first records of a family), not by an "
    "importance criterion. Adapters are not covered by the functional regulariser (the slow guard and weight decay protect them).")
upd("CL-05", "implemented", ["src/cam_live/credit/checkpoint.py", "src/cam_live/credit/retention.py"],
    ["cam_live.credit.checkpoint.promote_learner", "cam_live.credit.checkpoint.CheckpointManager.promote",
     "cam_live.credit.checkpoint.CheckpointManager.rollback", "cam_live.credit.checkpoint.restore_learner"],
    [R + "test_promotion_needs_validation_and_retention_and_a_refusal_rolls_the_learner_back"],
    [CMD], ["docs/evidence/test_results/D.xml"],
    "Promotion and rollback are wired to the learner's held-out validation losses and to measured forgetting and tested on the "
    "real model at debug scale; nothing in the runtime calls promote_learner yet, and the 'independent validation' is the "
    "learner's own held-out split of stored experience, not a separate evaluation service. Experience is never rolled back.")
upd("CL-06", "implemented", ["src/cam_live/credit/checkpoint.py", "src/cam_live/credit/learner.py", "src/cam_live/credit/diagnose.py"],
    ["cam_live.credit.checkpoint.save_learner", "cam_live.credit.checkpoint.load_learner",
     "cam_live.credit.checkpoint.capture_learner", "cam_live.credit.checkpoint.load_exported_model"],
    [C + "test_saved_learner_state_is_complete_and_continues_identically",
     C + "test_a_head_added_after_the_checkpoint_is_reported_not_fatal_and_strict_loading_refuses",
     C + "test_weights_only_export_builds_a_fresh_model_without_experience_and_with_reset_fast_beliefs",
     E + "test_kill_minus_nine_mid_update_resumes_from_the_last_atomic_checkpoint_identically",
     E + "test_fresh_process_weights_only_reload_reproduces_predictions_without_experience"],
    [CMD, CMD_SLOW, CMD_DIAG], EV,
    "Verified for the learner (model, optimizers, fast state, schedules, sampler, RNG, provider state) at debug scale on the CPU: "
    "kill -9 in the middle of an update and in the middle of a checkpoint write, resume in a new process, bit-identical "
    "subsequent updates. Bit-identity holds when the experience store holds what it held at the checkpoint (the store is never "
    "rolled back; experience written after the checkpoint is kept and would change later batches). NOT verified: restart of the "
    "integrated agent / runtime (AgentAPI.save / load do not call this yet), the current task and authorization configuration "
    "(carried as opaque fields), restart on the GPU with the real backbone, power loss (only SIGKILL).")
upd("CL-08", "implemented", ["src/cam_live/credit/learner.py"],
    ["cam_live.credit.learner.ContinualLearner.poll", "cam_live.credit.learner.ContinualLearner.fast_update",
     "cam_live.credit.learner.ContinualLearner.learn", "learning_api.UpdatePlan"],
    [L + "test_frequent_learning_is_triggered_by_matured_independent_outcomes_not_by_time_or_rows",
     L + "test_slow_adapter_update_runs_every_adapter_every_frequent_updates_and_reaches_lora_and_bridge",
     L + "test_fast_timescale_updates_beliefs_without_gradient_or_parameter_change",
     E + "test_stored_experience_changes_experiential_weights_and_improves_held_out_prediction"],
    [CMD, CMD_SLOW], EV,
    "The learner schedules fast / frequent / slow; the fourth timescale (meta-update of the reward) belongs to Workstream C and "
    "is not scheduled here. 'Informative' is decided from the stored surprise of a registered prediction (outcomes nobody "
    "predicted always count); the independence unit is the top-level decision, not a statistical test. In D's evidence only the "
    "first plan comes from poll(); the remaining updates of each experiment are explicit replay plans.")
upd("RC-02", "implemented", ["src/cam_live/credit/providers.py"],
    ["cam_live.credit.providers.ReturnDecompositionProvider", "cam_live.credit.providers.CreditAssigner.assign"],
    [P + "test_nothing_is_credited_before_maturation_and_the_unlock_is_credited_retrospectively",
     P + "test_learner_reassigns_credit_for_the_experience_that_triggered_it_and_trains_the_credit_heads",
     E + "test_delayed_unlock_is_credited_retrospectively_and_estimators_are_compared_with_randomised_differences"],
    [CMD, CMD_SLOW, CMD_DIAG], EV,
    "Now trained on the real model's decision latents (debug scale) with matured LabWorld returns; not on the real "
    "configuration beyond single updates, and not on live experience. Trajectories longer than max_len (64) are cut to their "
    "last decisions. By default the latents are detached (the regression trains the decomposer head only). The stored "
    "uncertainty of RUDDER credit is |G - F(whole trajectory)|, a proxy. 1/Gamma_t amplifies prediction error for late "
    "decisions when beta * elapsed time is large.")
upd("RC-03", "implemented", ["src/cam_live/credit/providers.py"],
    ["cam_live.credit.providers.trajectory_return", "cam_live.credit.providers.CreditUpdate.conservation_error"],
    [P + "test_return_is_conserved_under_duration_aware_discounting_and_no_outcome_links_to_a_later_decision",
     E + "test_delayed_unlock_is_credited_retrospectively_and_estimators_are_compared_with_randomised_differences"],
    [CMD, CMD_SLOW, CMD_DIAG], EV)
upd("RC-05", "implemented", ["src/cam_live/credit/providers.py"],
    ["cam_live.credit.providers.HindsightProvider.credit", "cam_live.credit.providers.CreditAssigner.assign"],
    [P + "test_cocoa_refuses_decisions_without_usable_propensities_and_claims_nothing_before_training",
     E + "test_delayed_unlock_is_credited_retrospectively_and_estimators_are_compared_with_randomised_differences"],
    [CMD, CMD_SLOW, CMD_DIAG], EV,
    "Trained on the real model's beliefs and candidate embeddings at debug scale. The outcome representation is a fixed "
    "function of the outcome value (no learned outcome encoder), so outcomes of equal size are indistinguishable to the "
    "hindsight model. No sampled-alternatives estimator for candidate sets too large to enumerate. Support is judged from the "
    "logged propensities of the decision (missing / invalid / near-zero / untracked open-ended proposals); effective sample "
    "size per candidate is available in credit.cocoa but not fed by the assigner.")
upd("RC-06", "implemented", ["src/cam_live/credit/providers.py", "src/cam_live/credit/learner.py"],
    ["cam_live.credit.providers.CreditAssigner.assign", "cam_live.credit.providers.CreditAssigner.on_reconcile",
     "cam_live.credit.replay.SqliteExperienceStore.set_credits", "cam_live.credit.replay.SqliteExperienceStore.credit_history",
     "cam_live.credit.learner.ContinualLearner.learn"],
    [P + "test_nothing_is_credited_before_maturation_and_the_unlock_is_credited_retrospectively",
     P + "test_learner_reassigns_credit_for_the_experience_that_triggered_it_and_trains_the_credit_heads",
     E + "test_delayed_unlock_is_credited_retrospectively_and_estimators_are_compared_with_randomised_differences"],
    [CMD, CMD_SLOW, CMD_DIAG], EV,
    "When an outcome matures the linked decisions and the earlier decisions of the objective are queued, their credit is "
    "recomputed and versioned, and the learner trains on them (a share of each triggered batch is the triggering experience). "
    "Learned credit (RUDDER, COCOA) appears only when the objective is closed and nothing goal-relevant is pending; an "
    "objective that never closes never gets it. The agent has to call store.put_objective_outcome when the verifier closes an "
    "objective (change request D-10); nothing outside credit/ does so yet.")
upd("RC-07", "implemented", ["src/cam_live/credit/providers.py"],
    ["cam_live.credit.links.OutcomeLinker.audit_leakage", "cam_live.credit.providers.HindsightProvider._pairs"],
    [P + "test_return_is_conserved_under_duration_aware_discounting_and_no_outcome_links_to_a_later_decision",
     E + "test_delayed_unlock_is_credited_retrospectively_and_estimators_are_compared_with_randomised_differences"],
    [CMD, CMD_SLOW, CMD_DIAG], EV)
upd("RC-08", "implemented", ["src/cam_live/credit/providers.py"],
    ["cam_live.credit.providers.CreditAssigner.compare_with_experiment", "cam_live.credit.providers.CreditAssigner.select",
     "cam_live.credit.providers.CreditAssigner.credited_returns", "cam_live.credit.providers.CreditAssigner.default"],
    [P + "test_credited_returns_follow_the_evidence_selected_estimator_and_mask_missing_credit",
     E + "test_delayed_unlock_is_credited_retrospectively_and_estimators_are_compared_with_randomised_differences"],
    [CMD, CMD_SLOW, CMD_DIAG], EV,
    f"RUDDER and COCOA are exercised on the real model's latents and compared with {len(crd['experiments'])} randomised "
    f"LabWorld experiments; in the recorded run the selector's default after the comparison is '{sel['default_after']}' "
    f"({'; '.join(sel['reasons'])}). The selected default is what CreditAssigner.credited_returns hands out, but no policy "
    "loss consumes it yet (Workstream C / agent integration). The simple attribution has no estimate for a decision without "
    "linked outcomes, so it cannot be scored on these experiments. One seed, debug scale.")
upd("CU-20", "implemented", ["src/cam_live/credit/providers.py"],
    ["cam_live.credit.providers.trajectory_return", "cam_live.credit.providers.top_index"],
    [P + "test_an_outcome_is_counted_once_across_levels_and_duplicate_reports",
     P + "test_return_is_conserved_under_duration_aware_discounting_and_no_outcome_links_to_a_later_decision"],
    [CMD], ["docs/evidence/test_results/D.xml"])
upd("RC-01", "implemented", ["src/cam_live/credit/labkit.py"], [],
    [P + "test_return_is_conserved_under_duration_aware_discounting_and_no_outcome_links_to_a_later_decision"], [CMD], [])
upd("CL-01", "implemented", [], ["cam_live.credit.replay.SqliteExperienceStore.put_objective_outcome"], [], [], [])

fr, fp, sl = real["frequent"], real["frequent_replay"], real["slow_adapters"]
ru, rk = rst["kill_during_update"], rst["kill_during_checkpoint"]
sm = ret["summary"]
measured = dict(old["measured"])
measured.update({
    "tests_passed_default": jd["tests"] - jd["skipped"] - jd["failures"] - jd["errors"], "tests_skipped_default_slow_or_gpu": jd["skipped"],
    "tests_failed_default": jd["failures"] + jd["errors"], "suite_seconds": jd["time"],
    "tests_passed_slow": js["tests"] - js["skipped"] - js["failures"] - js["errors"], "tests_failed_slow": js["failures"] + js["errors"],
    "slow_suite_seconds": js["time"],
    "tests_passed_gpu_marked": jg["tests"] - jg["skipped"] - jg["failures"] - jg["errors"], "tests_failed_gpu": jg["failures"] + jg["errors"],
    "debug_heldout_nll_before": nll["before"], "debug_heldout_nll_after": nll["after"], "debug_heldout_nll_change": nll["change"],
    "debug_heldout_nll_change_se": nll["se"], "debug_heldout_n": nll["n"], "debug_heldout_median_nll_before": nll["median_before"],
    "debug_heldout_median_nll_after": nll["median_after"], "debug_heldout_share_improved": nll["share_improved"],
    "debug_heldout_mean_sq_z_before": lrn["heldout_summary_before"]["mean_sq_z"],
    "debug_heldout_mean_sq_z_after": lrn["heldout_summary_after"]["mean_sq_z"],
    "debug_frequent_updates": lrn["frequent"]["n"], "debug_total_weight_delta": lrn["total_weight_delta"],
    "debug_slow_updates_applied": lrn["slow_adapters"]["applied"], "debug_slow_reverted": lrn["slow_adapters"]["reverted_by_guard"],
    "debug_slow_grad_norm_lora_min": min(lrn["slow_adapters"]["grad_norm_lora"]),
    "debug_slow_grad_norm_bridge_min": min(lrn["slow_adapters"]["grad_norm_bridge"]),
    "debug_slow_delta_norm_lora_min": min(lrn["slow_adapters"]["delta_norm_lora"]),
    "debug_slow_delta_norm_bridge_min": min(lrn["slow_adapters"]["delta_norm_bridge"]),
    "credit_experiments": len(crd["experiments"]), "credit_max_conservation_error": crd["assignment"]["max_conservation_error"],
    "credit_links_to_later_decision": crd["links_to_a_later_decision"], "credit_context_leaks": crd["context_leaks"],
    "credit_rmse_rudder": sel["scores"]["rudder"]["rmse"], "credit_rmse_cocoa": sel["scores"]["cocoa"]["rmse"],
    "credit_mean_sq_z_rudder": sel["scores"]["rudder"]["mean_sq_z"], "credit_mean_sq_z_cocoa": sel["scores"]["cocoa"]["mean_sq_z"],
    "credit_rmse_of_claiming_no_effect": crd["rmse_of_claiming_no_effect"], "credit_selected_default": sel["default_after"],
    "credit_first_decision_mean_credit": crd["first_decision_mean_credit"],
    "retention_nll_increase_on_A_naive": sm["nll_increase_on_A_naive"], "retention_nll_increase_on_A_naive_se": sm["se_naive"],
    "retention_nll_increase_on_A_with_retention": sm["nll_increase_on_A_retention"],
    "retention_nll_increase_on_A_with_retention_se": sm["se_retention"],
    "retention_nll_change_on_B_naive": sm["nll_change_on_B_naive"], "retention_nll_change_on_B_with_retention": sm["nll_change_on_B_retention"],
    "retention_decision_agreement_A_naive": sm["decision_agreement_A_naive"],
    "retention_decision_agreement_A_with_retention": sm["decision_agreement_A_retention"],
    "restart_kill_mid_update_identical_updates": f"{ru['identical_updates']}/{ru['updates_compared']}",
    "restart_kill_mid_checkpoint_identical_updates": f"{rk['identical_updates']}/{rk['updates_compared']}",
    "restart_final_hashes_identical": bool(ru["final_hashes_identical"] and rk["final_hashes_identical"]),
    "export_all_bit_exact": exp["all_bit_exact"], "export_max_abs_difference": max(exp["max_abs_difference"].values()),
    "export_bytes_debug": exp["export_bytes"],
    "real_parameters": real["parameters"], "real_load_seconds": real["load_seconds"], "real_gpu_gb_after_load": real["gpu_gb_after_load"],
    "real_frequent_seconds_with_credit_assignment": fr["seconds"], "real_frequent_seconds": fp["seconds"],
    "real_frequent_peak_gpu_gb": max(fr["peak_gpu_gb"], fp["peak_gpu_gb"]), "real_frequent_grad_norms": fr["grad_norms"],
    "real_frequent_weight_delta": fr["weight_delta"], "real_frequent_prediction_change": fr["prediction_change"],
    "real_slow_seconds": sl["seconds"], "real_slow_peak_gpu_gb": sl["peak_gpu_gb"], "real_slow_grad_norms": sl["grad_norms"],
    "real_slow_adapter_grad_norm": sl["notes"]["adapter_grad_norm"], "real_slow_adapter_delta_norm": sl["notes"]["adapter_delta_norm"],
    "real_slow_guard": sl["notes"]["guard"],
})
status = {
    "workstream": "D", "stage": "1 + 2 (complete workstream)", "commit": commit,
    "summary": (
        "Retrospective credit and continual learning. Stage 1 (model-independent): SqliteExperienceStore, OutcomeLinker, exact "
        "REINFORCE / all-actions / COCOA / RUDDER references, ReturnDecomposer, HindsightModel, simple attribution, "
        "EstimatorSelector, SMDP traces and credit ledger, atomic checkpoints. Stage 2 (on nn.model.CamLiveModel): "
        "ContinualLearner with one optimizer per group (never reward), per-group clipping, warm-up / cosine schedules, three "
        "timescales (fast belief update without gradient; frequent experiential + heads updates triggered by matured "
        "independent outcomes; slow adapter updates every adapter_every with a bounded adapter graph and a held-out guard), "
        "measured loss shares with a 90 % cap, stratified replay, held-out split, learning records with hashes, deltas and a "
        "behavioural probe; LossProviders for RUDDER, COCOA and a bridge-grounding adapter loss; CreditAssigner (versioned "
        "per-decision credit, withheld until the return is final, evidence-selected default, credited returns); anchors + "
        "functional regularisation + measured forgetting; complete learner checkpoints, promotion / rollback on validation and "
        "retention, weights-only export and a fresh-model loader. Evidence at debug scale in LabWorld "
        "(docs/evidence/D/diagnostics.json) and single updates on Qwen3-4B + 50m core (docs/evidence/D/real_update.json). "
        "Not yet called by agent.py or the runtime."),
    "requirements": req,
    "public_api": [
        "cam_live.credit.learner.ContinualLearner(model, store, cfg, *, clock=None, settings: LearnerSettings = None, log_path=None, credit: CreditAssigner = None)",
        "ContinualLearner.register(provider: LossProvider) -> provider; .add_probe(name, fn(model, batch, store) -> Dict[str, Tensor])",
        "ContinualLearner.poll() -> Optional[UpdatePlan]; .learn(plan: UpdatePlan) -> List[LearningUpdateRecord]",
        "ContinualLearner.fast_update(phi, y, kind, *, exposure=None, censored=None, exp_id='', trigger='outcome_observed') -> LearningUpdateRecord; .reset_fast(kind=None)",
        "ContinualLearner.validate(providers=None, n=None) -> Dict[str, float]; .refresh_eligibility(exp_ids=None, *, full=False); .is_validation(record) -> bool; .status(); .state_dict(); .load_state_dict(st)",
        "cam_live.credit.learner.LearnerSettings.from_cfg(cfg, **over)  # cfg.section('credit')['learner']",
        "cam_live.credit.learner.encode_with_adapter_grad(model, store, records, *, grad_last=None, with_next=False) -> DecisionBatch; take(batch, rows); records_only_batch(model, records)",
        "cam_live.credit.providers.ReturnDecompositionProvider(model, store, *, beta=0.0, weight=1.0, d_model=128, n_layers=2, n_heads=4, max_trajectories=8, max_len=64, use_belief=True, detach_latents=True, require_closed=True, verified_only=False, head_name='credit_rudder', name='rudder', seed=0, encoder=None)",
        "cam_live.credit.providers.HindsightProvider(model, store, *, beta=0.0, weight=1.0, d_hidden=128, d_key=64, n_members=4, max_trajectories=8, max_pairs=512, max_len=64, min_prob=1e-3, clip=10.0, require_closed=True, verified_only=False, head_name='credit_cocoa', name='cocoa', seed=0, encoder=None)",
        "cam_live.credit.providers.BridgeGroundingProvider(model, *, weight=1.0, max_rows=4, max_chars=240, name='bridge_grounding')  # TIMESCALE_SLOW",
        "cam_live.credit.providers.CreditAssigner(model, store, *, rudder=None, cocoa=None, selector=None, beta=0.0, clock=None, goal_relevant_only=True)",
        "CreditAssigner.assign(exp_ids=None, *, objective_ids=None, reason='outcome_matured') -> CreditUpdate; .on_reconcile(report) -> CreditUpdate",
        "CreditAssigner.credited_returns(records, estimator=None) -> CreditedReturns(estimator, key, values [B] float64, mask [B] bool, uncertainty [B])",
        "CreditAssigner.compare_with_experiment(experiment_id, *, treatment, control, confidence=0.95) -> Optional[ExperimentEvidence]; .select() -> SelectionRecord; .default; .version",
        "cam_live.credit.providers.trajectory_return(store, records, *, beta=0.0, require_closed=True, verified_only=False, goal_relevant_only=True) -> TrajectoryReturn",
        "cam_live.credit.retention.AnchorSet(functions=None, *, max_per_family=256): .add(model, store, records, *, family=None) -> int; .penalty(model, store, exp_ids) -> (loss, metrics)",
        "cam_live.credit.retention.RetentionProvider(anchors, *, weight=1.0, n_anchors=8, name='retention', seed=0)",
        "cam_live.credit.retention.evaluate_families(model, store, {family: exp_ids}, eval_fn, *, batch_size=32) -> {family: FamilyEval}; measure_forgetting(model, store, before, eval_fn) -> {family: metrics}; retention_metrics(report); validation_metrics(losses)",
        "cam_live.credit.checkpoint.capture_learner(learner, *, extra_optimizers=None, generators=None, lifetime_context=None, current_task=None, auth_config_hash='', reward_version='', extra=None) -> CheckpointState; restore_learner(learner, state, *, strict=False, extra_optimizers=None, generators=None, rng=True, expected_auth_hash=None) -> report",
        "cam_live.credit.checkpoint.save_learner(root | CheckpointManager, learner, *, notes='', **capture_kw) -> CheckpointInfo; load_learner(root | CheckpointManager, learner, *, checkpoint_id=None, strict=False) -> report",
        "cam_live.credit.checkpoint.promote_learner(manager, learner, *, retention, validation=None, notes='', rollback=True) -> (PromotionDecision, CheckpointInfo, rollback report | None)",
        "cam_live.credit.checkpoint.export_learner_weights(learner, out_dir) -> config; load_exported_model(export_dir, *, cfg=None, register_heads=None, strict=True, device=None) -> ExportedModel(model, fast_state, report, config)",
        "SqliteExperienceStore.put_objective_outcome(objective_id, *, status, value=0.0, evaluated_at=0.0, verified=False, body=None); .objective_outcome(id); .objective_ids(closed=None, family='', provenance=None); .set_credits(exp_id, values, *, version=0, reason='', ts=0.0); .credit_history(exp_id='', estimator='')",
        "cam_live.credit.labkit.build_lab(store_path, cfg=None, *, world=True, policy=True, credit=True, bridge=False, beta=0.0, settings=None, ...) -> Lab; collect_lifetime(...); LabRun(...); register_lab_heads(model, store=None, ...)",
        "python -m cam_live.credit.diagnose [--only learning,credit,retention,restart,export] [--out PATH] [--work DIR] | --real",
        "stage-1 API unchanged: see docs/D/API.md sections 1-8",
    ],
    "change_requests": 12,
    "change_requests_note": "docs/change_requests/D.md: D-1 ... D-6 (stage 1), D-7 ... D-12 (stage 2), plus a note for Workstream B. None blocks D.",
    "extra_packages": [],
    "measured": measured,
    "measured_commands": {
        "default_tests": CMD, "slow_tests": CMD_SLOW, "gpu_tests": CMD_GPU,
        "debug_scale_evidence (debug_*, credit_*, retention_*, restart_*, export_*)": CMD_DIAG + "   # docs/evidence/D/diagnostics.json",
        "real_configuration (real_*)": CMD_REAL + "   # docs/evidence/D/real_update.json",
        "stage_1_numbers": old.get("measured_commands", {}),
    },
    "not_done": [
        "Not integrated: agent.py and the runtime do not construct the learner, the assigner or the linker yet; AgentAPI.learn / save / load / reconcile do not call them. Everything was exercised through credit.labkit only.",
        "No learning curve on the real configuration: Qwen3-4B + 50m core saw two frequent updates and one slow update on 36 LabWorld decisions (time, memory, gradient norms, deltas). Whether the 50m core learns from stored experience, and at which rates, is untested.",
        "No live or staging experience: every record in the evidence has provenance 'diagnostic'.",
        "Adapter learning is shown as mechanics only (non-zero gradient and delta, held-out guard); no evidence that adapter updates improve prediction or generation.",
        "Restart of the integrated agent, restart on the GPU, and power-loss durability are not verified (learner restart at debug scale on CPU and SIGKILL only).",
        "The policy head is not trained by any loss in this workstream (the policy loss belongs to Workstream C); credited returns are exposed but not consumed.",
        "Retention: one family pair, one seed, debug scale; replay and functional regularisation not ablated separately; no anchor-selection criterion.",
        "Estimator comparison: six experiments, one seed, one mechanism family, debug scale.",
        "RUDDER auxiliary losses of the original paper are not implemented; COCOA has no learned outcome encoder and no sampled-alternatives estimator; trajectories longer than 64 decisions are truncated.",
        "No garbage collection of unreferenced blobs and no data-retention / deletion policy in the store.",
        "The learner is single-threaded and assumes it is the only writer of the store.",
    ],
    "scientific_failures": list(old["scientific_failures"]) + [
        f"Debug-scale credit comparison (recorded run): the selector's default after six randomised experiments is '{sel['default_after']}'. "
        f"RUDDER contributions: RMSE {sel['scores']['rudder']['rmse']:.2f}, mean z^2 {sel['scores']['rudder']['mean_sq_z']:.2f}, passes={sel['scores']['rudder']['passes']}; "
        f"COCOA: RMSE {sel['scores']['cocoa']['rmse']:.2f}, mean z^2 {sel['scores']['cocoa']['mean_sq_z']:.2f}, passes={sel['scores']['cocoa']['passes']} "
        f"(claiming no effect: RMSE {crd['rmse_of_claiming_no_effect']:.2f}; gate: mean z^2 <= 3). This outcome is NOT stable: the same experiment "
        "run earlier without learning-rate warm-up (same seeds; not kept as evidence) left both learned estimators just outside the gate "
        "(mean z^2 3.77 and 3.86) and the default stayed 'simple'; an exploratory run with other world seeds promoted COCOA (mean z^2 2.44) and "
        "rejected RUDDER (5.71). Six experiments at debug scale do not decide between the estimators.",
        f"Held-out prediction: the mean NLL improved ({nll['before']:.3f} -> {nll['after']:.3f}) but the median did not "
        f"({nll['median_before']:.3f} -> {nll['median_after']:.3f}); {nll['share_improved']:.0%} of held-out records improved. "
        "With a smaller data set (60 lifetimes) held-out NLL fell and then rose again after about 75 updates (over-fitting, observed while exploring; not in the evidence file).",
        f"On the 50m core a single Adam step moves the belief latent a lot: with the 8-step warm-up (first step at lr/8) the probe belief changed by "
        f"{fr['prediction_change']['latent_b']:.2f} (mean absolute); without warm-up, at lr 3e-4, by 0.78 (measured before the warm-up default was introduced).",
        f"On Qwen3-4B the world-NLL gradient that reaches LoRA through the semantic embeddings is tiny next to the grounding loss "
        f"(by-loss adapter gradient norms: {sl['notes']['adapter_grad_norm_by_loss']}): in practice the slow update is driven by the grounding loss.",
        "An untrained ensemble under loss *ascent* first improved the ensemble-mixture NLL on held-out data (members spread apart) before it got worse: "
        "per-member NLL (the training objective) and mixture NLL (what is scored) can move in opposite directions for a few updates.",
    ],
    "commit_note": "commit = the code commit the evidence was produced from; the status file itself is committed afterwards.",
}
json.dump(status, open(f"{ROOT}/docs/status/D.json", "w"), indent=1, sort_keys=False)
print("written", len(req), "requirements;", {k: v["state"] for k, v in req.items()})
