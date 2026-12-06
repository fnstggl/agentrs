# Classification of every non-passing test of the non-gate run (run1, recovered tree 7d37da039).
# value: (class, short diagnosis, defect id or None)
CLS = {}
def put(ids, cls, why, defect=None):
    for i in ids:
        CLS[i] = (cls, why, defect)

put([f"tests/test_v5_calibration_software.py::{t}" for t in (
        "test_tables_match_report_digests", "test_deep_engagement_heldout_metrics_reproduce",
        "test_repo_growth_heldout_metrics_reproduce", "test_negative_binomial_sampling_matches_mean_and_dispersion",
        "test_raw_count_mapping_round_trips", "test_tables_rebuild_deterministically_from_extracted_events",
        "test_dataset_manifest_matches_extracted_window")],
    "INFRA_DATA", "GH Archive window partial (3 of 96 hours acquired): verify() reports 'missing' and the evaluated "
                  "tables tables_v2.npz (fit_software) do not exist")
put(["tests/test_v5_calibration_inworld.py::test_wired_world_decisions_count_and_agree_with_check_provenance",
     "tests/test_v5_calibration_inworld.py::test_stamped_decisions_without_runtime_evaluation_do_not_count",
     "tests/test_v5_calibration_ad_exposure.py::test_world_without_wired_models_is_reported_not_validated",
     "tests/test_v5_social_meaning.py::test_informative_content_beats_stuffing_and_gibberish"],
    "INFRA_GPU", "language-model inference (Qwen3 / transformers forward) on CPU exceeds the test's time limit "
                 "(900 s, 1800 s declared for social_meaning); GPU hidden by policy (CUDA_VISIBLE_DEVICES='')")
put([f"tests/test_v5_civ_core.py::{t}" for t in (
        "test_one_day_runs_clean", "test_civilisations_are_strict_typed_worlds", "test_science_physics_is_one_fact",
        "test_coupling_removal_and_placebo_are_operator_only", "test_population_buys_goods_with_own_money",
        "test_provenance_reaches_other_subsystems")],
    "INFRA_GPU", "module fixture (one civilisation day) times out at 900 s inside Qwen3 inference on CPU; the other "
                 "tests of the module error on the cached fixture failure")
put([f"tests/test_v5_substrate_history.py::{t}" for t in (
        "test_state_at_seq_and_time_from_snapshot_plus_replay", "test_historical_worlds_are_read_only",
        "test_record_history_follows_one_account_through_time",
        "test_events_of_an_individual_include_its_cohort_decisions")],
    "INFRA_GPU", "module fixture times out at its declared 600 s inside torch model inference on CPU")
put(["tests/test_v5_domains_tier3_alive.py::test_education_and_employment_are_alive_in_a_generated_civilisation",
     "tests/test_v5_social_random_exposure.py::test_random_exposure_decisions_are_labelled_and_read_by_the_calibration_analysis",
     "tests/test_v5_civ_determinism.py::test_segment_replay_and_snapshot_checks_run_in_children",
     "tests/test_v5_domains_content.py::test_platforms_carry_a_generated_back_catalogue_at_genesis"],
    "INFRA_ENV", "ModuleNotFoundError: torchvision (crucible.semantic.space.align.image_concepts); torchvision is not "
                 "declared in requirements.lock.txt / pyproject, so the rebuilt venv lacks it", "C6-REC-4")
put(["tests/test_v5_security_sandbox.py::test_jailed_browser_starts_below_a_root_only_tmpdir"],
    "INFRA_ENV", "TMPDIR outside /tmp and /var/tmp: the jail relocates/admits a Playwright profile directory only below "
                 "those two prefixes (sandbox/jail.py rw_from_argv); passes with TMPDIR=/tmp/c6a-a-tmp")
put(["tests/test_sandbox.py::test_isolation_matrix",
     "tests/test_v5_security_sandbox.py::test_module_level_work_is_billed_and_trusted_imports_are_preloaded"],
    "CODE_DEFECT", "sandboxed `import numpy` fails with PermissionError: the machine-wide /var/tmp/crucible-sbx/_pkgs "
                   "links were made by another interpreter (/venv/main) and are never repaired (runner._pkg_dir)",
    "C6-REC-2")
put(["tests/test_v5_substrate_modes.py::test_every_module_loaded_into_one_world_is_not_an_integrated_civilization"],
    "MERGE_INTERACTION", "first bad merge b1210716c (obs): activity `develop` registered by devpop (obs/dom1 software "
                         "domain) and devs (econ2); behind it `shop` (mktplace vs work), 28 activities > 16 habit slots "
                         "and crisis genesis without districts", "C6-REC-3")
put(["tests/test_v5_research_adversarial.py::test_file_stash_outside_the_checkpoint_is_unreadable_under_the_jail"],
    "MERGE_INTERACTION", "first bad merge 97839a3ad (research): the test's family t1:rapid:cx_balancing_loop became a "
                         "prediction task (predict_heldout, version 2) in c5c/w3b-rapid (merged at f1e1c1de0); the "
                         "lever-setting stash learner scores 0 trained or not, so the control has no power", "C6-REC-5")
put(["tests/test_hardening.py::test_deterministic_cost_of_a_request_does_not_depend_on_whether_the_worker_is_fresh"],
    "PRE_EXISTING", "fails on c5c/w3b-kcal tip (2/2) and on every rerun here, passes on the integration base (3/3): "
                    "D-80 bills an unmanaged worker's anchored program load on top of its first job, so the first "
                    "request costs more than later ones whenever the load exceeds LOAD_FREE_NS (3 ms, exceeded on this "
                    "loaded machine); the D-20 test expectation is superseded by D-80", "C6-REC-6")
put(["tests/test_acceptance.py::test_I_genuine_customer_value"],
    "PRE_EXISTING", "fails on the integration base too (bad service keeps 50 customers vs < 0.15 x 302; here retention "
                    "0.25 vs < 0.2): the 4.0 acceptance thresholds are not met by this machine's measured-CPU billing "
                    "(RECOVERY.md saw the 4.0 acceptance failures on the qa tip as well)")
put(["tests/test_v5_innovation_needs.py::test_growing_use_creates_a_supply_need_that_a_new_service_addresses"],
    "FLAKY", "outcome set by the first CPU measurements of the sandboxed route services (meter memo anchors): passes "
             "and fails on every tree incl. the econ2 tip and the integration base; with a copied memo the outcome "
             "is reproduced exactly", "C6-REC-1")

# ---- established after the reruns (3 runs of each on the recovered tree), owning-tip runs, bisection over the
# recovery merges and pairwise trial merges (tip + one earlier branch, `git merge --no-commit -X ours`, scratch only)
put(["tests/test_hardening.py::test_deterministic_cost_of_a_request_does_not_depend_on_whether_the_worker_is_fresh"],
    "FLAKY", "recovered tree: fail (baseline), fail, fail, pass; c5c/w3b-kcal tip fails 2/2, integration base passes 3/3: D-80 "
             "bills an unmanaged worker's anchored program load on top of its first job, so first != later whenever "
             "the load exceeds LOAD_FREE_NS (3 ms) - load-dependent; the D-20 expectation is superseded by D-80",
    "C6-REC-6")
put(["tests/test_acceptance.py::test_I_genuine_customer_value"],
    "FLAKY", "recovered tree: fail (baseline), pass, pass, pass; integration base: fail once (a different threshold, 50 vs < "
             "45 customers): the 4.0 acceptance thresholds sit close to what measured-CPU billing yields on this machine")
put(["tests/test_fidelity.py::test_price_elasticity_from_an_in_world_price_change"],
    "FLAKY", "recovered tree: fail (baseline, customers_end 214 vs < 213), pass, pass, pass, pass (isolated); passes at the "
             "integration base (3/3) and at every recovery merge tested (9/9)")
put(["tests/test_v5_domains_organization.py::test_every_configuration_has_a_feasibility_witness"],
    "PRE_EXISTING", "fails on the c5c/w3b-obs tip too (configuration growth_rivals there, four_goals here): the hidden "
                    "reference does not reach success on seed 0 of every configuration in this environment")
put(["tests/test_v5_domains_content.py::test_configurations_and_difficulty_levels"],
    "PRE_EXISTING", "fails identically on the c5c/w3b-obs tip (train_structures 2 == 3)")
put(["tests/test_v5_social_communities.py::test_members_govern_their_community"],
    "MERGE_INTERACTION", "first bad merge 8023f58d2 (soc); soc tip passes; soc+pop trial merge fails, soc+kcal and soc+sec "
                         "pass: the c5c/w3b-pop population changes give another member >= 3 contributions first, so the "
                         "owner asks member 3, not the seeded most active contributor 7", "C6-REC-7")
put(["tests/test_v5_domains_organization.py::test_convener_succeeds_where_idle_and_a_solo_funder_fail"],
    "MERGE_INTERACTION", "first bad merge b1210716c (obs); obs tip passes; obs+pop trial merge fails (reference "
                         "convener score 0.75, success False under the merged population)", "C6-REC-7")
put(["tests/test_v5_innovation_devs.py::test_a_developer_switches_a_weak_two_stage_service_to_a_workflow_of_independent_services"],
    "MERGE_INTERACTION", "first bad merge 0760435af (econ2); econ2 tip passes; econ2+pop trial merge fails (no verified "
                         "workflow by the end of the run)", "C6-REC-7")
put(["tests/test_v5_semantic_generalists.py::test_activation_persists_goals_memory_history_in_world_state"],
    "MERGE_INTERACTION", "sem tip passes; recovered tree fails 3/3; sem+pop trial merge fails identically (3 activations "
                         "instead of 2: the merged population activates class-4 members within the hour); the sem merge "
                         "7cf52f4b8 itself did not finish within 900 s on the restricted CPUs (inconclusive)", "C6-REC-7")
put(["tests/test_v5_semantic_generalists.py::test_a_publication_is_judged_against_the_goals_set_before_it"],
    "MERGE_INTERACTION", "sem tip passes; recovered tree fails 3/3 (the publication is not counted as productive); "
                         "sem+pop trial merge passes, so the interacting branch is another one merged before HEAD "
                         "(not isolated)", "C6-REC-7")
put(["tests/test_v5_substrate_streams.py::test_an_emitting_observer_leaves_a_civilisations_main_line_unchanged"],
    "MERGE_INTERACTION", "first bad merge d624a4156 (pop): passes on the kcal tip and at the kcal, sec and qa merges, "
                         "fails from the pop merge on (main_seq 1738 vs 1751 there, 1857 vs 1891 here): with the merged "
                         "population an emitting observer changes a civilisation's main line (K2)", "C6-REC-8")
put(["tests/test_v5_econ_civic.py::test_display_campaigns_randomise_eligibility_and_record_ad_response_decisions"],
    "MERGE_INTERACTION", "first bad merge cb258e35c (econ1); econ1 tip passes; econ1+kcal trial merge fails ('matching' "
                         "False: the in-world ad experiment no longer reproduces Criteo's shift within the equivalence "
                         "margin), econ1+pop/sec/soc pass", "C6-REC-9")
put(["tests/test_v5_econ_civic.py::test_activity_continues_and_incumbent_days_never_fail"],
    "MERGE_INTERACTION", "first bad merge cb258e35c (econ1); econ1 tip passes; no xchg.order in the last 4 days on the "
                         "recovered tree (3/3); econ1+kcal/pop/sec/soc trial merges all pass, so the interaction needs "
                         "qa/sem or a combination (not isolated)", "C6-REC-9")
put(["tests/test_v5_civ_longrun.py::test_interrupted_run_resumes_at_its_checkpoint_and_matches_an_uninterrupted_run"],
    "MERGE_INTERACTION", "passes on the c5c/w3b-civ tip (42 min); on the recovered tree the resumed run first differs at "
                         "seq 24251 (space.recorded vs cols.batch) in the baseline and a rerun (2 reruns hit the 3600 s "
                         "limit); fails at the civ merge 50ec8f1ed (first difference seq 5636, proc.failed); civ+pop "
                         "trial merge passes", "C6-REC-13")
