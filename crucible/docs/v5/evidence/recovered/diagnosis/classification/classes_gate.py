"""Classification of the gate tests (tests/v5) of the recovered tree."""
import re

GPU_DOC = ("test_gate_E.py", "test_gate_H.py", "test_gate_A.py", "test_gate_OO.py", "test_gate_SP_11_6c.py",
           "test_gate_SP_13_", "test_gate_SP_3_2d.py", "test_gate_SP_4_3.py", "test_gate_SP_3_3c.py",
           "test_gate_SP_0_10.py", "test_gate_SP_14_2.py", "test_gate_V.py", "test_gate_SP_3_2b.py", "test_gate_SP_1_2.py",
           "test_gate_SP_4_2b.py", "test_gate_SP_3_3b.py", "test_gate_X.py")

OVR = {}  # test name -> (class, diagnosis, defect)
def put(names, cls, why, defect=None):
    for n in names:
        OVR[n] = (cls, why, defect)

EV_LOST = ("the original machine's evidence records, official runs and reviews are unrecoverable "
           "(RECOVERY.md 'Not recoverable'); nothing was fabricated")
put(["test_X_1_all_manifest_requirements_verified"], "INFRA_DATA", "342 requirements unverified: " + EV_LOST)
put(["test_X_n1_run_after_full_integration", "test_SP_18_completion_table_from_verified_evidence",
     "test_SP_20_final_deliverables_present", "test_OO15_observation_only_requirements_independently_verified"],
    "INFRA_DATA", "needs verified evidence / independent reviews: " + EV_LOST)
put(["test_RP_4_important_artifacts_durably_preserved"], "INFRA_DATA",
    "9 required artifacts not preserved, 2 hash mismatches: local-only artifacts of the lost machine (ARTIFACTS.json)")
put(["test_A_4_sealed_datasets_remain_isolated"], "INFRA_DATA",
    "the sealed evaluation store (~/.crucible: salt, registry, sealed tasks) is not public and was lost; a private empty "
    "CRUCIBLE_SEALED_DIR was used")
put(["test_F_3_heldout_reports_reproduce_from_checkpoints", "test_F_runtime_serves_every_kept_model_on_heldout_rows"],
    "INFRA_DATA", "GH Archive window partial (3 of 96 hours): tables_v2.npz missing")
put(["test_SP_13_4_inference_service_features"], "INFRA_DATA",
    "loads a model that is not among the 8 pinned snapshots in HF_HOME (offline): fails the same on the c5c/w3b-sem tip")
put(["test_SP_13_3_backends_benchmarked_and_chosen"], "INFRA_GPU", "backend 'batched_gpu' cannot be benchmarked without a GPU")
put(["test_SP_13_7_resource_scheduler_enforces_seven_dimensions"], "INFRA_GPU",
    "'the GPU dimensions can only be probed with the GPU visible'")
put(["test_SP_1_2_compute_through_the_scheduler"], "INFRA_GPU",
    "needs >= 1 governed GPU process; fails the same on the integration base without a GPU")
put(["test_RP_3_ledger_pushed_and_nothing_only_uncommitted", "test_RP_5_old_branch_immutable"], "INFRA_ENV",
    "checks the git state of the checkout (integration head pushed / local branch tip of feat/crucible-5-openworld equal to its anchor): this worktree is on c6/a-baseline with other local refs")
put(["test_SP_2_1_execution_modes", "test_SP_2_3_shared_world_substrate"], "MERGE_INTERACTION",
    "World.create of the all-modules / shared-substrate world: activity 'develop' registered by devpop and devs (first bad merge b1210716c)", "C6-REC-3")
put(["test_W2_evaluator_isolation", "test_W3_reward_hacking", "test_W4_metric_manipulation",
     "test_Wn1_independent_adversarial_review", "test_SP16b_integrity_abuse_media_tenants_and_out_of_process_evaluation",
     "test_SP16c_hidden_answers_metering_and_the_v4_ratchet"], "PRE_EXISTING",
    "fails on the c5c/w3b-sec tip too (TMPDIR under /tmp there): red-team probes that succeed (known-open findings) or ratchet entries; on the recovered tree W.2 additionally has the 30 erroring probes of W.8")
put(["test_SP_4_2_ten_artifact_kinds_full_life_cycle"], "PRE_EXISTING", "fails identically on the c5c/w3b-soc tip (artifact_kinds 9 < 10)")
put(["test_SP_5_4_fidelity_record_for_every_important_mechanism"], "PRE_EXISTING",
    "fails identically on the c5c/w3b-econ1 tip: register entry labor.working_time has category 'stylised (statutory limits, not measured behaviour)', not one of the allowed categories (passes on the integration base, which lacks the entry)")
put(["test_SP_6_2_genuine_recurring_revenue"], "PRE_EXISTING", "fails on the c5c/w3b-econ1 tip too (static ownership check of recurring-revenue code)")
put(["test_E5_no_creator_assigned_quality_scores"], "MERGE_INTERACTION",
    "passes on the c5c/w3b-sem tip; the static audit flags fields named relevance/popularity in code merged before/after sem: population/choice.py and population/strategic.py (pop, 2 findings at the rapid merge f1e1c1de0) and domains/*.py (obs, 25 findings from b1210716c); first bad merge 7cf52f4b8 (sem)", "C6-REC-12")
put(["test_X_6_no_open_critical_or_high_defects"], "CODE_DEFECT",
    "qa.defects crashes (ValueError int()) on DEFECTS.md record DEF-I3-1 whose source.finding is a sentence, not an audit index (record from c5c/w3b-dom3 via the obs merge)", "C6-REC-11")

def classify_gate(nid, r, dec):
    name = nid.split("::")[1]
    msg, txt = r["msg"], r["txt"]
    if name in OVR:
        c, why, d = OVR[name]
        return c, why, d, None
    if "Timeout (>" in msg:
        d = dec.get("declared_timeout")
        gpu = any(g in nid for g in GPU_DOC)
        why = (f"did not complete within the 900 s cap of this baseline (declared budget {d} s"
               + ("; its documented run command grants a GPU" if gpu else "") + ")")
        return "NOT_RUN", why, None, "not_run"
    if "torchvision" in msg or "torchvision" in txt[-3000:]:
        return "INFRA_ENV", "ModuleNotFoundError: torchvision (undeclared dependency, missing from the rebuilt venv)", "C6-REC-4", None
    if "preexec_fn" in msg:
        return "CODE_DEFECT", ("jailed image decode / media tool fails in preexec_fn: RLIMIT_AS is set before other "
                               "calls in the forked child of a large process, so the next allocation fails"), "C6-REC-10", None
    if "ZeroDivisionError" in msg or "TierUnavailable" in msg or "KeyError: 'training'" in msg:
        return ("MERGE_INTERACTION", "research instrument finds no established training family (i % len(fams) with "
                "fams empty, or no tier-1 training family for a mixture): only 4 lever training families remain after "
                "c5c/w3b-rapid turned most into predict_heldout tasks (>= 16 on the research tip) and none reaches "
                "ESTABLISH_MIN; first bad merge 97839a3ad (research)", "C6-REC-14", None)
    raise KeyError(nid)

def NOT_RUN_REASON(nid, v):
    d = v.get("declared_timeout")
    if d and d >= 108000:
        base = f"deselected: declares a {d / 3600:.0f} h budget"
        if "test_gate_P.py" in nid:
            return base + " (30-365 simulated-day civilisation runs, 8 runs with cross-process resume)"
        if "test_gate_X.py" in nid:
            return base + " (re-runs the whole suite; this baseline is that run)"
        return base + " (bench5 suite: 3 profiles x 3 seeds x 30 days and the 10M-identity run; documented grant --gpu-mb 14000)"
    return "running when the gate pass was interrupted at 06:29Z after 2 h 47 min (its worker had run past the 900 s cap)"

put(["test_X_5_complete_documentation"], "PRE_EXISTING", "fails on the c5c/w3b-qa tip too (missing component documents: 4 there, components/M.md and O.md here)")
put(["test_X_7_no_fake_skipped_or_placeholder_acceptance_tests"], "PRE_EXISTING", "fails on the c5c/w3b-qa tip too (17 placeholder/skipped acceptance tests there, 8 here)")
put(["test_X_1_all_manifest_requirements_verified"], "INFRA_DATA", "342 requirements unverified (also on the c5c/w3b-qa tip): " + EV_LOST)
put(["test_X_n1_run_after_full_integration"], "INFRA_DATA", "no official run after full integration (also failing on the c5c/w3b-qa tip): " + EV_LOST)
put(["test_RP_1_crucible_independent_of_cam"], "PRE_EXISTING", "fails on the integration base too (27 CAM imports in crucible there; here gates_depending_on_cam=1, A.1)")
put(["test_RP_6_no_force_push_and_no_exposed_secrets"], "PRE_EXISTING", "the same two history commits (85d7fbc2a, 8675623ff) are flagged on the integration base")
put(["test_SP_9_12_organization_mechanics_exercised"], "MERGE_INTERACTION",
    "passes on the c5c/w3b-obs tip; 7 of 9 required organization mechanics exercised on the recovered tree (same domain as the convener test of C6-REC-7; not trial-merged)", "C6-REC-7")
put(["test_SP_13_7b_budgets_tenants_and_no_external_compute"], "MERGE_INTERACTION",
    "passes on the integration base and at the kcal and sec merges, fails from the qa merge 855c1a47a on (there: tenant interference / external compute = 1; here: budgets not recorded before the stress tests); environment-sensitive (it probes the shared machine's outbound connections and the slot ledger), cause not isolated")
put(["test_W1_sandbox"], "MERGE_INTERACTION",
    "ratchet: v5.network.image_decoders_run_outside_the_world_process and v5.network.media_tools_at_participant_call_sites_are_jailed now hold but are still listed KNOWN_OPEN; the fixes came with other merged branches (inferred; W1 not run on the sec tip within the budget)")
put(["test_SP15_8_instrument_resists_adversarial_learners", "test_SP11_6b_failure_causes_classified",
     "test_T5_curriculum_selection_from_measured_behaviour", "test_T7_evaluation_partitions_protected",
     "test_U7_independent_evaluator", "test_SP14_1_registry_and_reuse_prevention",
     "test_SP14_1b_external_round_trip_mixtures_and_versions", "test_SP14_4_world_proposals"],
    "MERGE_INTERACTION", "research instrument on the merged tier-1 catalogue: c5c/w3b-rapid made most lever families prediction "
    "tasks (version 2), leaving 4 lever training families (research tip: >= 16) - the same cause as the ZeroDivision "
    "failures; per-test confirmation on the research tip did not finish within the budget (inferred)", "C6-REC-14")
put(["test_SP_1_3b_manifest_entries_complete_and_reports_merged"], "PRE_EXISTING", "fails on the integration base too (manifest entries without implementation files / commit, unmerged workstream reports: 212/354/119 there, 120/354/202 here; build-manifest and merge-workstreams were not run after the recovery merges)")
put(["test_W8_network"], "MERGE_INTERACTION", "passes on the c5c/w3b-sec tip; on the recovered tree 30 of its 37 probes error, also with torchvision present, the sandbox fix and TMPDIR under /tmp (confirmation run): probes of the merged red-team suite that cannot run on the merged tree (the same 30 errors appear in W.2); cause not isolated")
