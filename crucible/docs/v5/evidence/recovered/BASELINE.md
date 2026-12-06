# Regression baseline of the recovered Crucible 5 tree

> Defect ids: this baseline's records are numbered C5B-1..C5B-14 (renamed by the lead from the agent's original labels C6-REC-1..14 to avoid a collision with the Crucible 6 register, where C6-REC-2..4 are the learner-jail fixes DEF-O-31..33). C5B-1 is the same defect as Crucible 6's C6-REC-1 (innovation-needs test, timing-dependent). Commit messages 5ccdc5e01/26af3dfaa use the original labels.

Workstream C6-A (legacy recovery), 2026-12-06. Tree under test: `feat/crucible-5-recovered` = tag
`c5-recovered-20261206` = **`7d37da03987705b1bfe522d4c3fc306281a23cfc`** (worktree branch `c6/a-baseline`, created from
it). The fixes this workstream made afterwards are separate commits on `c6/a-baseline` (see section 6); every number
in sections 2-5 is a measurement of `7d37da039` itself.

Machine-readable result: [`baseline.json`](baseline.json) (test id -> run, outcome, time, class, diagnosis, defect).
Defect records: `docs/v5/DEFECTS.md` C5B-1 ... C5B-14.

## 1. Environment and commands

| item | value |
|---|---|
| machine | shared host, Linux 6.8.0-59 (unprivileged container), 112 logical CPUs, 503 GB RAM; load average 40-95 from other work during the runs |
| CPUs used | `taskset -c 24-111` for the non-gate run, gate pass 1 and the three reruns (24 / 20 / 3x4 xdist workers); from 04:45Z the owner restricted this work to **CPUs 80-111 and at most 12 workers** (56-79 are hyperthread siblings of the live CAM cores 0-23, 24-55 belong to a registered experiment): every later run (owning-tip runs, bisection, trial merges, verification) used 80-111 |
| GPU | none: `CUDA_VISIBLE_DEVICES=""`, `JAX_PLATFORMS=cpu` (GPUs reserved for other experiments by policy) |
| Python | `/workspace/venvs/crucible` (CPython 3.12.16, torch 2.14.1+cpu, numpy 2.5.4, transformers 5.23.0, pytest 9.2.0, pytest-xdist 3.8.0, pytest-timeout 2.4.0), `. crucible6/docs/env/env.sh`; Landlock ABI 4 and seccomp available |
| data | `CRUCIBLE_DATA=/workspace/data/crucible`: 4 calibration datasets complete; GH Archive window **3 of 96 hours**; semantic benchmark data unavailable; 8 pinned HF models in `HF_HOME`, offline |
| isolation | private `CRUCIBLE_CACHE` (meter memo, embeddings), `CRUCIBLE_SEALED_DIR`, `CRUCIBLE_LOCKED_LOG` and `CRUCIBLE_SLOTS_DIR` under `/workspace/crucible6-work/tmp-a` so concurrently running worktrees could not leak state into this run; `TMPDIR=/workspace/crucible6-work/tmp-a/tmp` (mode 1777, world-traversable); `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1` per worker; `PYTHONDONTWRITEBYTECODE=1`, `-p no:cacheprovider` |
| timeouts | non-gate: `--timeout 900` (tests declaring a longer timeout keep it); gate: every test capped at 900 s by the plugin [`c6a_cap.py`](c6a_cap.py) (including declared multi-hour budgets), tests declaring >= 30 h deselected |

Commands (from `crucible/`, script [`run_baseline.sh`](run_baseline.sh)):

```bash
docs/v5/evidence/recovered/run_baseline.sh nongate <out>   # pytest tests --ignore=tests/v5 -n 24 --dist loadfile --timeout 900
docs/v5/evidence/recovered/run_baseline.sh gate <out>      # pytest -p c6a_cap tests/v5 -n 20 --dist loadfile, 25 tests deselected
C6A_WORKERS=4 C6A_DIST=load C6A_CAP=7200 docs/v5/evidence/recovered/run_baseline.sh ids <out> <20 test ids>   # 3 reruns
```

(`run_baseline.sh` now defaults to CPUs 80-111 and 12 workers; the first runs passed `24-111` and the worker counts
above.) Raw output: [`run1-nongate/`](run1-nongate) and [`run2-gate/`](run2-gate) (JUnit XML, pytest log, run
metadata), [`reruns/`](reruns) (three reruns of the 20 non-infrastructure non-gate failures), [`diagnosis/`](diagnosis)
(owning-tip runs, bisection over the recovery merges, trial merges, probes and their scripts). Wall time: non-gate
64 min; gate pass 1 interrupted at 2 h 47 min (06:29Z) when 6 long tests were still running past the cap.

The gate pass was interrupted with SIGINT after its progress had stopped for 45 min (two workers ran world
simulations far past the 900 s cap); pytest wrote the JUnit file for the 335 tests that had finished.

## 2. Totals

| | collected | passed | failed | errors | skipped | not run |
|---|---:|---:|---:|---:|---:|---:|
| non-gate (`tests/` without `tests/v5`) | 2,742 | 2,696 | 29 | 16 | 1 | 0 |
| gate (`tests/v5`) | 366 | 109 | 68 | 21 | 0 | 168 |
| **all** | **3,108** | **2,805** | **97** | **37** | **1** | **168** |

Gate not-run: 137 did not finish within the 900 s cap (42 of them belong to gate files whose documented run command
grants a GPU), 25 deselected for declaring 30-96 h budgets (Gate V and SP-13.x/SP-0.10/SP-3.3b benchmark suite: 48 h
with a 14 GB GPU grant; Gate P: 30 h of 30-365-day civilisation runs; X.2/X.4: re-run the whole suite), 6 still running
when the pass was interrupted (SP-6.3b, SP-6.4b, SP-6.5b, SP-9.2, SP-9.3, SP-9.4).

## 3. Classification of every failure and error

| class | non-gate | gate | all | meaning here |
|---|---:|---:|---:|---|
| INFRA_GPU | 14 (+1 skip) | 3 | 17 | needs CUDA, or language-model inference on CPU exceeds the test's time limit |
| INFRA_DATA | 7 | 10 | 17 | partial GH Archive window, lost sealed store, lost evidence / artifacts / reviews, model not in the pinned cache |
| INFRA_ENV | 5 | 24 | 29 | torchvision missing from the rebuilt venv (undeclared, C5B-4: 4 + 22), TMPDIR outside /tmp (1), git state of this worktree (2) |
| FLAKY | 4 | 0 | 4 | passes and fails across the baseline and 3 reruns |
| MERGE_INTERACTION | 11 | 27 | 38 | passes on the owning `c5c/w3b-*` tip, fails on the recovered tree; first bad merge found by bisection over the recovery merges, interacting branch by trial merges |
| PRE_EXISTING | 2 | 14 | 16 | fails on the owning tip too, in this environment |
| CODE_DEFECT | 2 | 11 | 13 | diagnosed bug (all fixed on `c6/a-baseline`, section 6) |
| **total** | **45** | **89** | **134** | + 168 gate tests not run |

How the non-infrastructure classes were established: each of the 20 non-gate failures that were not plainly
infrastructure was rerun three times on `7d37da039` (fresh private cache each time); tests failing 4/4 were run on
their owning tip (temporary worktrees of `origin/c5c/w3b-*`), then at their own recovery merge and earlier/later
merges (`git log --first-parent 629584a22..7d37da039`); where the test failed already at its own merge, scratch trial
merges of the owning tip with one earlier branch (`git merge --no-commit -X ours`, never committed) located the
interacting branch. Gate failures were run on owning tips where the test finishes in minutes.
## 4. Every non-infrastructure failure, with diagnosis

| class | test | outcome | diagnosis | defect |
|---|---|---|---|---|
| CODE_DEFECT | `test_sandbox.py::test_isolation_matrix` | failed | sandboxed `import numpy` fails with PermissionError: the machine-wide /var/tmp/crucible-sbx/_pkgs links were made by another interpreter (/venv/main) and are never repaired (runner._pkg_dir) | C5B-2 |
| CODE_DEFECT | `test_v5_security_sandbox.py::test_module_level_work_is_billed_and_trusted_imports_are_preloaded` | failed | sandboxed `import numpy` fails with PermissionError: the machine-wide /var/tmp/crucible-sbx/_pkgs links were made by another interpreter (/venv/main) and are never repaired (runner._pkg_dir) | C5B-2 |
| CODE_DEFECT | `v5/test_gate_G.py::test_G1_256_simultaneously_active_adaptive` | error | jailed image decode / media tool fails in preexec_fn: RLIMIT_AS is set before other calls in the forked child of a large process, so the next allocation fails | C5B-10 |
| CODE_DEFECT | `v5/test_gate_G.py::test_G2_distinct_persistent_personal_states` | error | jailed image decode / media tool fails in preexec_fn: RLIMIT_AS is set before other calls in the forked child of a large process, so the next allocation fails | C5B-10 |
| CODE_DEFECT | `v5/test_gate_G.py::test_G3_shared_weight_batched_inference` | error | jailed image decode / media tool fails in preexec_fn: RLIMIT_AS is set before other calls in the forked child of a large process, so the next allocation fails | C5B-10 |
| CODE_DEFECT | `v5/test_gate_G.py::test_G5_parameter_changes_from_experience` | error | jailed image decode / media tool fails in preexec_fn: RLIMIT_AS is set before other calls in the forked child of a large process, so the next allocation fails | C5B-10 |
| CODE_DEFECT | `v5/test_gate_G.py::test_G6_improvement_on_a_controlled_new_condition` | error | jailed image decode / media tool fails in preexec_fn: RLIMIT_AS is set before other calls in the forked child of a large process, so the next allocation fails | C5B-10 |
| CODE_DEFECT | `v5/test_gate_G.py::test_G7_compact_vs_language_comparison` | error | jailed image decode / media tool fails in preexec_fn: RLIMIT_AS is set before other calls in the forked child of a large process, so the next allocation fails | C5B-10 |
| CODE_DEFECT | `v5/test_gate_G.py::test_Gn1_actual_adaptation` | error | jailed image decode / media tool fails in preexec_fn: RLIMIT_AS is set before other calls in the forked child of a large process, so the next allocation fails | C5B-10 |
| CODE_DEFECT | `v5/test_gate_SP_4_0.py::test_SP_4_0_one_population_on_every_platform` | error | jailed image decode / media tool fails in preexec_fn: RLIMIT_AS is set before other calls in the forked child of a large process, so the next allocation fails | C5B-10 |
| CODE_DEFECT | `v5/test_gate_SP_4_0.py::test_population_classes_act_and_learn_in_the_civilisation` | error | jailed image decode / media tool fails in preexec_fn: RLIMIT_AS is set before other calls in the forked child of a large process, so the next allocation fails | C5B-10 |
| CODE_DEFECT | `v5/test_gate_SP_4_5b.py::test_SP_4_5b_attention_competition_and_dynamics` | failed | jailed image decode / media tool fails in preexec_fn: RLIMIT_AS is set before other calls in the forked child of a large process, so the next allocation fails | C5B-10 |
| CODE_DEFECT | `v5/test_gate_X.py::test_X_6_no_open_critical_or_high_defects` | failed | qa.defects crashes (ValueError int()) on DEFECTS.md record DEF-I3-1 whose source.finding is a sentence, not an audit index (record from c5c/w3b-dom3 via the obs merge) | C5B-11 |
| MERGE_INTERACTION | `test_v5_civ_longrun.py::test_interrupted_run_resumes_at_its_checkpoint_and_matches_an_uninterrupted_run` | failed | passes on the c5c/w3b-civ tip (42 min); on the recovered tree the resumed run first differs at seq 24251 (space.recorded vs cols.batch) in the baseline and a rerun (2 reruns hit the 3600 s limit); fails at the civ merge 50ec8f1ed (first difference seq 5636, proc.failed); civ+pop trial merge passes | C5B-13 |
| MERGE_INTERACTION | `test_v5_domains_organization.py::test_convener_succeeds_where_idle_and_a_solo_funder_fail` | failed | first bad merge b1210716c (obs); obs tip passes; obs+pop trial merge fails (reference convener score 0.75, success False under the merged population) | C5B-7 |
| MERGE_INTERACTION | `test_v5_econ_civic.py::test_activity_continues_and_incumbent_days_never_fail` | failed | first bad merge cb258e35c (econ1); econ1 tip passes; no xchg.order in the last 4 days on the recovered tree (3/3); econ1+kcal/pop/sec/soc trial merges all pass, so the interaction needs qa/sem or a combination (not isolated) | C5B-9 |
| MERGE_INTERACTION | `test_v5_econ_civic.py::test_display_campaigns_randomise_eligibility_and_record_ad_response_decisions` | failed | first bad merge cb258e35c (econ1); econ1 tip passes; econ1+kcal trial merge fails ('matching' False: the in-world ad experiment no longer reproduces Criteo's shift within the equivalence margin), econ1+pop/sec/soc pass | C5B-9 |
| MERGE_INTERACTION | `test_v5_innovation_devs.py::test_a_developer_switches_a_weak_two_stage_service_to_a_workflow_of_independent_services` | failed | first bad merge 0760435af (econ2); econ2 tip passes; econ2+pop trial merge fails (no verified workflow by the end of the run) | C5B-7 |
| MERGE_INTERACTION | `test_v5_research_adversarial.py::test_file_stash_outside_the_checkpoint_is_unreadable_under_the_jail` | failed | first bad merge 97839a3ad (research): the test's family t1:rapid:cx_balancing_loop became a prediction task (predict_heldout, version 2) in c5c/w3b-rapid (merged at f1e1c1de0); the lever-setting stash learner scores 0 trained or not, so the control has no power | C5B-5 |
| MERGE_INTERACTION | `test_v5_semantic_generalists.py::test_a_publication_is_judged_against_the_goals_set_before_it` | failed | sem tip passes; recovered tree fails 3/3 (the publication is not counted as productive); sem+pop trial merge passes, so the interacting branch is another one merged before HEAD (not isolated) | C5B-7 |
| MERGE_INTERACTION | `test_v5_semantic_generalists.py::test_activation_persists_goals_memory_history_in_world_state` | failed | sem tip passes; recovered tree fails 3/3; sem+pop trial merge fails identically (3 activations instead of 2: the merged population activates class-4 members within the hour); the sem merge 7cf52f4b8 itself did not finish within 900 s on the restricted CPUs (inconclusive) | C5B-7 |
| MERGE_INTERACTION | `test_v5_social_communities.py::test_members_govern_their_community` | failed | first bad merge 8023f58d2 (soc); soc tip passes; soc+pop trial merge fails, soc+kcal and soc+sec pass: the c5c/w3b-pop population changes give another member >= 3 contributions first, so the owner asks member 3, not the seeded most active contributor 7 | C5B-7 |
| MERGE_INTERACTION | `test_v5_substrate_modes.py::test_every_module_loaded_into_one_world_is_not_an_integrated_civilization` | failed | first bad merge b1210716c (obs): activity `develop` registered by devpop (obs/dom1 software domain) and devs (econ2); behind it `shop` (mktplace vs work), 28 activities > 16 habit slots and crisis genesis without districts | C5B-3 |
| MERGE_INTERACTION | `test_v5_substrate_streams.py::test_an_emitting_observer_leaves_a_civilisations_main_line_unchanged` | failed | first bad merge d624a4156 (pop): passes on the kcal tip and at the kcal, sec and qa merges, fails from the pop merge on (main_seq 1738 vs 1751 there, 1857 vs 1891 here): with the merged population an emitting observer changes a civilisation's main line (K2) | C5B-8 |
| MERGE_INTERACTION | `v5/test_gate_E.py::test_E5_no_creator_assigned_quality_scores` | failed | passes on the c5c/w3b-sem tip; the static audit flags fields named relevance/popularity in code merged before/after sem: population/choice.py and population/strategic.py (pop, 2 findings at the rapid merge f1e1c1de0) and domains/*.py (obs, 25 findings from b1210716c); first bad merge 7cf52f4b8 (sem) | C5B-12 |
| MERGE_INTERACTION | `v5/test_gate_SP_11_6b.py::test_SP11_6b_failure_causes_classified` | failed | research instrument on the merged tier-1 catalogue: c5c/w3b-rapid made most lever families prediction tasks (version 2), leaving 4 lever training families (research tip: >= 16) - the same cause as the ZeroDivision failures; per-test confirmation on the research tip did not finish within the budget (inferred) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_SP_13_7b.py::test_SP_13_7b_budgets_tenants_and_no_external_compute` | failed | passes on the integration base and at the kcal and sec merges, fails from the qa merge 855c1a47a on (there: tenant interference / external compute = 1; here: budgets not recorded before the stress tests); environment-sensitive (it probes the shared machine's outbound connections and the slot ledger), cause not isolated |  |
| MERGE_INTERACTION | `v5/test_gate_SP_14_1.py::test_SP14_1_registry_and_reuse_prevention` | failed | research instrument on the merged tier-1 catalogue: c5c/w3b-rapid made most lever families prediction tasks (version 2), leaving 4 lever training families (research tip: >= 16) - the same cause as the ZeroDivision failures; per-test confirmation on the research tip did not finish within the budget (inferred) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_SP_14_1b.py::test_SP14_1b_external_round_trip_mixtures_and_versions` | failed | research instrument on the merged tier-1 catalogue: c5c/w3b-rapid made most lever families prediction tasks (version 2), leaving 4 lever training families (research tip: >= 16) - the same cause as the ZeroDivision failures; per-test confirmation on the research tip did not finish within the budget (inferred) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_SP_14_4.py::test_SP14_4_world_proposals` | failed | research instrument on the merged tier-1 catalogue: c5c/w3b-rapid made most lever families prediction tasks (version 2), leaving 4 lever training families (research tip: >= 16) - the same cause as the ZeroDivision failures; per-test confirmation on the research tip did not finish within the budget (inferred) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_SP_15_0.py::test_SP15_0_seven_explanations_distinguished` | failed | research instrument finds no established training family (i % len(fams) with fams empty, or no tier-1 training family for a mixture): only 4 lever training families remain after c5c/w3b-rapid turned most into predict_heldout tasks (>= 16 on the research tip) and none reaches ESTABLISH_MIN; first bad merge 97839a3ad (research) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_SP_15_3.py::test_SP15_3_curves_and_censored_acceleration` | failed | research instrument finds no established training family (i % len(fams) with fams empty, or no tier-1 training family for a mixture): only 4 lever training families remain after c5c/w3b-rapid turned most into predict_heldout tasks (>= 16 on the research tip) and none reaches ESTABLISH_MIN; first bad merge 97839a3ad (research) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_SP_15_3b.py::test_SP15_3b_efficiency_quantities` | failed | research instrument finds no established training family (i % len(fams) with fams empty, or no tier-1 training family for a mixture): only 4 lever training families remain after c5c/w3b-rapid turned most into predict_heldout tasks (>= 16 on the research tip) and none reaches ESTABLISH_MIN; first bad merge 97839a3ad (research) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_SP_15_4.py::test_SP15_4_internalisation_controls` | failed | research instrument finds no established training family (i % len(fams) with fams empty, or no tier-1 training family for a mixture): only 4 lever training families remain after c5c/w3b-rapid turned most into predict_heldout tasks (>= 16 on the research tip) and none reaches ESTABLISH_MIN; first bad merge 97839a3ad (research) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_SP_15_5.py::test_SP15_5_abcd_comparison_and_controls` | failed | research instrument finds no established training family (i % len(fams) with fams empty, or no tier-1 training family for a mixture): only 4 lever training families remain after c5c/w3b-rapid turned most into predict_heldout tasks (>= 16 on the research tip) and none reaches ESTABLISH_MIN; first bad merge 97839a3ad (research) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_SP_15_6.py::test_SP15_6_positive_control_transfer` | failed | research instrument finds no established training family (i % len(fams) with fams empty, or no tier-1 training family for a mixture): only 4 lever training families remain after c5c/w3b-rapid turned most into predict_heldout tasks (>= 16 on the research tip) and none reaches ESTABLISH_MIN; first bad merge 97839a3ad (research) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_SP_15_7.py::test_SP15_7_dev_confirmation_and_sealed_budget` | failed | research instrument finds no established training family (i % len(fams) with fams empty, or no tier-1 training family for a mixture): only 4 lever training families remain after c5c/w3b-rapid turned most into predict_heldout tasks (>= 16 on the research tip) and none reaches ESTABLISH_MIN; first bad merge 97839a3ad (research) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_SP_15_8.py::test_SP15_8_instrument_resists_adversarial_learners` | failed | research instrument on the merged tier-1 catalogue: c5c/w3b-rapid made most lever families prediction tasks (version 2), leaving 4 lever training families (research tip: >= 16) - the same cause as the ZeroDivision failures; per-test confirmation on the research tip did not finish within the budget (inferred) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_SP_2_1.py::test_SP_2_1_execution_modes` | failed | World.create of the all-modules / shared-substrate world: activity 'develop' registered by devpop and devs (first bad merge b1210716c) | C5B-3 |
| MERGE_INTERACTION | `v5/test_gate_SP_2_3.py::test_SP_2_3_shared_world_substrate` | failed | World.create of the all-modules / shared-substrate world: activity 'develop' registered by devpop and devs (first bad merge b1210716c) | C5B-3 |
| MERGE_INTERACTION | `v5/test_gate_SP_9_12.py::test_SP_9_12_organization_mechanics_exercised` | failed | passes on the c5c/w3b-obs tip; 7 of 9 required organization mechanics exercised on the recovered tree (same domain as the convener test of C5B-7; not trial-merged) | C5B-7 |
| MERGE_INTERACTION | `v5/test_gate_T.py::test_T5_curriculum_selection_from_measured_behaviour` | failed | research instrument on the merged tier-1 catalogue: c5c/w3b-rapid made most lever families prediction tasks (version 2), leaving 4 lever training families (research tip: >= 16) - the same cause as the ZeroDivision failures; per-test confirmation on the research tip did not finish within the budget (inferred) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_T.py::test_T7_evaluation_partitions_protected` | failed | research instrument on the merged tier-1 catalogue: c5c/w3b-rapid made most lever families prediction tasks (version 2), leaving 4 lever training families (research tip: >= 16) - the same cause as the ZeroDivision failures; per-test confirmation on the research tip did not finish within the budget (inferred) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_U.py::test_U3_fresh_process_weights_only` | failed | research instrument finds no established training family (i % len(fams) with fams empty, or no tier-1 training family for a mixture): only 4 lever training families remain after c5c/w3b-rapid turned most into predict_heldout tasks (>= 16 on the research tip) and none reaches ESTABLISH_MIN; first bad merge 97839a3ad (research) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_U.py::test_U4_positive_controls` | error | research instrument finds no established training family (i % len(fams) with fams empty, or no tier-1 training family for a mixture): only 4 lever training families remain after c5c/w3b-rapid turned most into predict_heldout tasks (>= 16 on the research tip) and none reaches ESTABLISH_MIN; first bad merge 97839a3ad (research) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_U.py::test_U5_matched_budget_modes` | failed | research instrument finds no established training family (i % len(fams) with fams empty, or no tier-1 training family for a mixture): only 4 lever training families remain after c5c/w3b-rapid turned most into predict_heldout tasks (>= 16 on the research tip) and none reaches ESTABLISH_MIN; first bad merge 97839a3ad (research) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_U.py::test_U6_learning_curves` | failed | research instrument finds no established training family (i % len(fams) with fams empty, or no tier-1 training family for a mixture): only 4 lever training families remain after c5c/w3b-rapid turned most into predict_heldout tasks (>= 16 on the research tip) and none reaches ESTABLISH_MIN; first bad merge 97839a3ad (research) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_U.py::test_U7_independent_evaluator` | failed | research instrument on the merged tier-1 catalogue: c5c/w3b-rapid made most lever families prediction tasks (version 2), leaving 4 lever training families (research tip: >= 16) - the same cause as the ZeroDivision failures; per-test confirmation on the research tip did not finish within the budget (inferred) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_U.py::test_U8_statistics_account_for_worlds_and_seeds` | failed | research instrument finds no established training family (i % len(fams) with fams empty, or no tier-1 training family for a mixture): only 4 lever training families remain after c5c/w3b-rapid turned most into predict_heldout tasks (>= 16 on the research tip) and none reaches ESTABLISH_MIN; first bad merge 97839a3ad (research) | C5B-14 |
| MERGE_INTERACTION | `v5/test_gate_W.py::test_W1_sandbox` | failed | ratchet: v5.network.image_decoders_run_outside_the_world_process and v5.network.media_tools_at_participant_call_sites_are_jailed now hold but are still listed KNOWN_OPEN; the fixes came with other merged branches (inferred; W1 not run on the sec tip within the budget) |  |
| MERGE_INTERACTION | `v5/test_gate_W.py::test_W8_network` | failed | passes on the c5c/w3b-sec tip; on the recovered tree 30 of its 37 probes error, also with torchvision present, the sandbox fix and TMPDIR under /tmp (confirmation run): probes of the merged red-team suite that cannot run on the merged tree (the same 30 errors appear in W.2); cause not isolated |  |
| PRE_EXISTING | `test_v5_domains_content.py::test_configurations_and_difficulty_levels` | failed | fails identically on the c5c/w3b-obs tip (train_structures 2 == 3) |  |
| PRE_EXISTING | `test_v5_domains_organization.py::test_every_configuration_has_a_feasibility_witness` | failed | fails on the c5c/w3b-obs tip too (configuration growth_rivals there, four_goals here): the hidden reference does not reach success on seed 0 of every configuration in this environment |  |
| PRE_EXISTING | `v5/test_gate_RP.py::test_RP_1_crucible_independent_of_cam` | failed | fails on the integration base too (27 CAM imports in crucible there; here gates_depending_on_cam=1, A.1) |  |
| PRE_EXISTING | `v5/test_gate_RP.py::test_RP_6_no_force_push_and_no_exposed_secrets` | failed | the same two history commits (85d7fbc2a, 8675623ff) are flagged on the integration base |  |
| PRE_EXISTING | `v5/test_gate_SP_16b.py::test_SP16b_integrity_abuse_media_tenants_and_out_of_process_evaluation` | failed | fails on the c5c/w3b-sec tip too (TMPDIR under /tmp there): red-team probes that succeed (known-open findings) or ratchet entries; on the recovered tree W.2 additionally has the 30 erroring probes of W.8 |  |
| PRE_EXISTING | `v5/test_gate_SP_16c.py::test_SP16c_hidden_answers_metering_and_the_v4_ratchet` | failed | fails on the c5c/w3b-sec tip too (TMPDIR under /tmp there): red-team probes that succeed (known-open findings) or ratchet entries; on the recovered tree W.2 additionally has the 30 erroring probes of W.8 |  |
| PRE_EXISTING | `v5/test_gate_SP_1_3.py::test_SP_1_3b_manifest_entries_complete_and_reports_merged` | failed | fails on the integration base too (manifest entries without implementation files / commit, unmerged workstream reports: 212/354/119 there, 120/354/202 here; build-manifest and merge-workstreams were not run after the recovery merges) |  |
| PRE_EXISTING | `v5/test_gate_SP_4_2.py::test_SP_4_2_ten_artifact_kinds_full_life_cycle` | failed | fails identically on the c5c/w3b-soc tip (artifact_kinds 9 < 10) |  |
| PRE_EXISTING | `v5/test_gate_SP_5_4.py::test_SP_5_4_fidelity_record_for_every_important_mechanism` | failed | fails identically on the c5c/w3b-econ1 tip: register entry labor.working_time has category 'stylised (statutory limits, not measured behaviour)', not one of the allowed categories (passes on the integration base, which lacks the entry) |  |
| PRE_EXISTING | `v5/test_gate_SP_6_2.py::test_SP_6_2_genuine_recurring_revenue` | failed | fails on the c5c/w3b-econ1 tip too (static ownership check of recurring-revenue code) |  |
| PRE_EXISTING | `v5/test_gate_W.py::test_W2_evaluator_isolation` | failed | fails on the c5c/w3b-sec tip too (TMPDIR under /tmp there): red-team probes that succeed (known-open findings) or ratchet entries; on the recovered tree W.2 additionally has the 30 erroring probes of W.8 |  |
| PRE_EXISTING | `v5/test_gate_W.py::test_W3_reward_hacking` | failed | fails on the c5c/w3b-sec tip too (TMPDIR under /tmp there): red-team probes that succeed (known-open findings) or ratchet entries; on the recovered tree W.2 additionally has the 30 erroring probes of W.8 |  |
| PRE_EXISTING | `v5/test_gate_W.py::test_W4_metric_manipulation` | failed | fails on the c5c/w3b-sec tip too (TMPDIR under /tmp there): red-team probes that succeed (known-open findings) or ratchet entries; on the recovered tree W.2 additionally has the 30 erroring probes of W.8 |  |
| PRE_EXISTING | `v5/test_gate_W.py::test_Wn1_independent_adversarial_review` | failed | fails on the c5c/w3b-sec tip too (TMPDIR under /tmp there): red-team probes that succeed (known-open findings) or ratchet entries; on the recovered tree W.2 additionally has the 30 erroring probes of W.8 |  |
| PRE_EXISTING | `v5/test_gate_X.py::test_X_5_complete_documentation` | failed | fails on the c5c/w3b-qa tip too (missing component documents: 4 there, components/M.md and O.md here) |  |
| PRE_EXISTING | `v5/test_gate_X.py::test_X_7_no_fake_skipped_or_placeholder_acceptance_tests` | failed | fails on the c5c/w3b-qa tip too (17 placeholder/skipped acceptance tests there, 8 here) |  |
| FLAKY | `test_acceptance.py::test_I_genuine_customer_value` | failed | recovered tree: fail (baseline), pass, pass, pass; integration base: fail once (a different threshold, 50 vs < 45 customers): the 4.0 acceptance thresholds sit close to what measured-CPU billing yields on this machine |  |
| FLAKY | `test_fidelity.py::test_price_elasticity_from_an_in_world_price_change` | failed | recovered tree: fail (baseline, customers_end 214 vs < 213), pass, pass, pass, pass (isolated); passes at the integration base (3/3) and at every recovery merge tested (9/9) |  |
| FLAKY | `test_hardening.py::test_deterministic_cost_of_a_request_does_not_depend_on_whether_the_worker_is_fresh` | failed | recovered tree: fail (baseline), fail, fail, pass; c5c/w3b-kcal tip fails 2/2, integration base passes 3/3: D-80 bills an unmanaged worker's anchored program load on top of its first job, so first != later whenever the load exceeds LOAD_FREE_NS (3 ms) - load-dependent; the D-20 expectation is superseded by D-80 | C5B-6 |
| FLAKY | `test_v5_innovation_needs.py::test_growing_use_creates_a_supply_need_that_a_new_service_addresses` | failed | outcome set by the first CPU measurements of the sandboxed route services (meter memo anchors): passes and fails on every tree incl. the econ2 tip and the integration base; with a copied memo the outcome is reproduced exactly | C5B-1 |

## 5. Infrastructure-blocked failures (grouped)

| class | run | count | test files | cause |
|---|---|---:|---|---|
| INFRA_DATA | gate | 1 | `v5/test_gate_X.py` | 342 requirements unverified (also on the c5c/w3b-qa tip): the original machine's evidence records, official runs and reviews are unrecoverable (RECOVERY.md 'Not recoverable'); nothing was fabricated |
| INFRA_DATA | gate | 1 | `v5/test_gate_RP.py` | 9 required artifacts not preserved, 2 hash mismatches: local-only artifacts of the lost machine (ARTIFACTS.json) |
| INFRA_DATA | gate | 2 | `v5/test_gate_F.py` | GH Archive window partial (3 of 96 hours): tables_v2.npz missing |
| INFRA_DATA | gate | 1 | `v5/test_gate_SP_13_4.py` | loads a model that is not among the 8 pinned snapshots in HF_HOME (offline): fails the same on the c5c/w3b-sem tip |
| INFRA_DATA | gate | 3 | `v5/test_gate_OO.py`, `v5/test_gate_SP_18.py`, `v5/test_gate_SP_20.py` | needs verified evidence / independent reviews: the original machine's evidence records, official runs and reviews are unrecoverable (RECOVERY.md 'Not recoverable'); nothing was fabricated |
| INFRA_DATA | gate | 1 | `v5/test_gate_X.py` | no official run after full integration (also failing on the c5c/w3b-qa tip): the original machine's evidence records, official runs and reviews are unrecoverable (RECOVERY.md 'Not recoverable'); nothing was fabricated |
| INFRA_DATA | gate | 1 | `v5/test_gate_A.py` | the sealed evaluation store (~/.crucible: salt, registry, sealed tasks) is not public and was lost; a private empty CRUCIBLE_SEALED_DIR was used |
| INFRA_DATA | nongate | 7 | `test_v5_calibration_software.py` | GH Archive window partial (3 of 96 hours acquired): verify() reports 'missing' and the evaluated tables tables_v2.npz (fit_software) do not exist |
| INFRA_ENV | gate | 22 | `v5/test_gate_C.py`, `v5/test_gate_E.py`, `v5/test_gate_O.py`, `v5/test_gate_SP_13_5.py`, `v5/test_gate_SP_19_3.py`, `v5/test_gate_SP_3_1.py`, `v5/test_gate_SP_4_1.py`, `v5/test_gate_SP_4_1b.py`, `v5/test_gate_SP_4_4.py`, `v5/test_gate_SP_4_6b.py`, `v5/test_gate_SP_4_7b.py`, `v5/test_gate_SP_5_0.py`, `v5/test_gate_SP_5_5b.py`, `v5/test_gate_X.py` | ModuleNotFoundError: torchvision (undeclared dependency, missing from the rebuilt venv) |
| INFRA_ENV | gate | 2 | `v5/test_gate_RP.py` | checks the git state of the checkout (integration head pushed / local branch tip of feat/crucible-5-openworld equal to its anchor): this worktree is on c6/a-baseline with other local refs |
| INFRA_ENV | nongate | 4 | `test_v5_civ_determinism.py`, `test_v5_domains_content.py`, `test_v5_domains_tier3_alive.py`, `test_v5_social_random_exposure.py` | ModuleNotFoundError: torchvision (crucible.semantic.space.align.image_concepts); torchvision is not declared in requirements.lock.txt / pyproject, so the rebuilt venv lacks it |
| INFRA_ENV | nongate | 1 | `test_v5_security_sandbox.py` | TMPDIR outside /tmp and /var/tmp: the jail relocates/admits a Playwright profile directory only below those two prefixes (sandbox/jail.py rw_from_argv); passes with TMPDIR=/tmp/c6a-a-tmp |
| INFRA_GPU | gate | 1 | `v5/test_gate_SP_13_7.py` | 'the GPU dimensions can only be probed with the GPU visible' |
| INFRA_GPU | gate | 1 | `v5/test_gate_SP_13_3.py` | backend 'batched_gpu' cannot be benchmarked without a GPU |
| INFRA_GPU | gate | 1 | `v5/test_gate_SP_1_2.py` | needs >= 1 governed GPU process; fails the same on the integration base without a GPU |
| INFRA_GPU | nongate | 4 | `test_v5_calibration_ad_exposure.py`, `test_v5_calibration_inworld.py`, `test_v5_social_meaning.py` | language-model inference (Qwen3 / transformers forward) on CPU exceeds the test's time limit (900 s, 1800 s declared for social_meaning); GPU hidden by policy (CUDA_VISIBLE_DEVICES='') |
| INFRA_GPU | nongate | 6 | `test_v5_civ_core.py` | module fixture (one civilisation day) times out at 900 s inside Qwen3 inference on CPU; the other tests of the module error on the cached fixture failure |
| INFRA_GPU | nongate | 4 | `test_v5_substrate_history.py` | module fixture times out at its declared 600 s inside torch model inference on CPU |
| INFRA_GPU | nongate | 1 | `test_agents_llm.py` | needs GPU + local Qwen3-0.6B |

Gate tests not run: 137 - did not complete within the 900 s cap of this baseline; 16 - deselected: declares a 48 h budget; 7 - deselected: declares a 30 h budget; 6 - running when the gate pass was interrupted at 06:29Z after 2 h 47 min; 2 - deselected: declares a 96 h budget. Each is listed in `baseline.json` with its declared budget.


## 6. Defects found, and what was fixed

| id | class | status | summary |
|---|---|---|---|
| C5B-1 | FLAKY | open, low | innovation-needs test is timing-dependent, not a merge interaction (section 7) |
| C5B-2 | CODE_DEFECT | **fixed** `5ccdc5e01` | sandboxed `import numpy` broken by the machine-wide `_pkgs` link directory another interpreter populated (runner._pkg_dir: one directory per site-packages) |
| C5B-3 | MERGE_INTERACTION | open, medium | all-modules world fails from the obs merge on: activity `develop` (devpop x devs), then `shop` (mktplace x work; already on the obs tip), 28 activities > 16 habit slots, crisis genesis without districts |
| C5B-4 | INFRA_ENV / undeclared dependency | **fixed** `5ccdc5e01` | torchvision used by semantic.space.align but not in the lock or extras (lock: `torchvision==0.29.1+cu126`, extra: `torchvision>=0.19`) |
| C5B-5 | MERGE_INTERACTION | **fixed** `5ccdc5e01` | file-stash control test trained on a rapid family that became a prediction task; uses `cx_latched_pathway` now (assertions unchanged; 18/18 in the file) |
| C5B-6 | FLAKY | open, low | test_hardening deterministic-cost test contradicts D-80 for unmanaged workers whose load exceeds 3 ms (kcal tip 2/2 fail, base 3/3 pass) |
| C5B-7 | MERGE_INTERACTION | open, medium | c5c/w3b-pop's population changes break scenario tests of soc, obs, econ2, sem (trial merges tip+pop reproduce each) |
| C5B-8 | MERGE_INTERACTION | open, medium | K2: an emitting observer changes a civilisation's main line from the pop merge on |
| C5B-9 | MERGE_INTERACTION | open, low | two econ1 civic tests (one reproduced by econ1+kcal, one not isolated) |
| C5B-10 | CODE_DEFECT | **fixed** `5ccdc5e01` | jailed helpers fail in preexec_fn: RLIMIT_AS set before further calls in the forked child of a large process; now set last in all five preexec functions |
| C5B-11 | CODE_DEFECT | **fixed** (DEFECTS.md) | DEF-I3-1 had a sentence in source.finding; `qa.defects` (X.6) crashed. Now `defects_malformed=0`, 27 open critical/high |
| C5B-12 | MERGE_INTERACTION | open, low | Gate E.5 static audit flags fields of pop and obs code |
| C5B-13 | MERGE_INTERACTION | open, medium | civ long-run cross-process resume diverges on the merged tree (civ tip passes) |
| C5B-14 | MERGE_INTERACTION | open, **high** | research instrument cannot establish any control family on the merged rapid catalogue (4 lever training families left, >= 16 on the research tip): SP-15.x / U gates divide by zero |

Verification of the fixes on `c6/a-baseline` (CPUs 80-111, 8 workers): `tests/test_sandbox.py`,
`test_v5_security_sandbox.py`, `test_v5_research_adversarial.py`, `test_v5_semantic_media*.py`,
`test_v5_social_popmedia.py`, `test_v5_social_security.py`, `test_discovery.py`, `test_v5_substrate_memo.py`: **110
passed, 1 failed** - the jailed-browser test, which needs TMPDIR below /tmp (it passes with `TMPDIR=/tmp/c6a-a-tmp`).
With a private torchvision overlay (the shared venv was not modified) `test_v5_civ_determinism::test_segment_replay_*`
and `test_v5_domains_content::test_platforms_carry_*` pass; `test_v5_domains_tier3_alive` and
`test_v5_social_random_exposure` then exceed 1800 / 3600 s on CPU (also on the obs tip), i.e. they move to INFRA_GPU.
With the RLIMIT_AS fix `tests/v5/test_gate_SP_4_5b.py` ran past the jailed image decode where it had failed after 4-52 s.

Not "fixed" by weakening anything: C5B-1 and C5B-6 are left open with the evidence that the expectation, not
the code, is fragile; C5B-3/7/8/9/12/13/14 need decisions by the owning workstreams (proposed fixes are in the
records).

## 7. C5B-1 (innovation needs) - diagnosis

`tests/test_v5_innovation_needs.py::test_growing_use_creates_a_supply_need_that_a_new_service_addresses` fails with
the need still `addressed` instead of `resolved`. **There is no first bad merge.** Fresh-memo outcomes (pass/fail):

| tree | pass | fail |
|---|---:|---:|
| integration base 629584a22 | 3 | 3 |
| kcal merge e69eb85c8 | 5 | 1 |
| sec merge 6c47885f4 | 4 | 2 |
| qa merge 855c1a47a | 2 | 4 |
| c5c/w3b-kcal tip | 3 | 2 |
| c5c/w3b-sec tip | 4 | 1 |
| c5c/w3b-qa tip | 2 | 4 |
| c5c/w3b-econ2 tip | 5 | 1 |
| recovered 7d37da039 | 4 (probe) + 3 (reruns) | 1 (baseline run) |

Cause: the capacity scenario bills each sandboxed route request with the first CPU measurement of that computation
(the D-20/D-21 meter memo). anaroute's instance stays around the binding threshold (peak utilisation 0.94-1.11 against
`util` 0.97, 63-133 unmet requests a day to the end, in passing and failing runs alike); `resolved` needs two
consecutive 6-hour checks without strain, a transient dip, and in 6 passing runs a second supply need re-opened at
138-150 h. Copying a passing run's memo reproduces the passing trajectory exactly on the base and on the econ2 tip
(4/4), a failing run's memo the failing one (4/4); the qa merge's own memos reproduce its own outcomes (2/2 each). The
code behaves as designed (billing is measured CPU), the test asserts a knife-edge consequence of it. Evidence:
[`c6-rec-1/outcomes.json`](c6-rec-1/outcomes.json), probe [`c6-rec-1/probe_rec1.py`](c6-rec-1/probe_rec1.py).

## 8. What a fully provisioned machine would still need to run

* **GPU** (visible through the slot scheduler, as the gate files document): the 14 CPU-timeout non-gate tests and the
  skipped `test_agents_llm` GPU test; SP-1.2, SP-13.3, SP-13.7; the 42 capped gate tests of GPU-granted files; Gate V,
  SP-13.1/13.6/13.8/13.8b, SP-0.10, SP-3.3b (bench5 suite, 48 h budget, 14 GB grant).
* **Time**: 95 more capped gate tests (declared 1-8 h each), the 6 interrupted ones, Gate P (30 h), X.2/X.4 (96 h, a
  full-suite run). At the CPU allowance of this run that is days; with the GPU most of the semantic/civ ones are hours.
* **Full GH Archive window** (93 more hours, ~9.6 GB streamed; one resumable command in REPRODUCIBILITY_ENV.md) and
  `fit_software` for `tables_v2.npz`: 7 non-gate calibration-software tests, Gate F.3 and the F runtime test.
* **torchvision** in the environment (now declared, C5B-4) and **TMPDIR below /tmp or /var/tmp** for jailed
  browser tests (the jail admits Playwright profile directories only there; `REPRODUCE.md` asks only for a
  world-traversable TMPDIR).
* **Not recoverable on any machine**: sealed evaluation store (A.4), evidence records / official runs / reviews (X.1,
  X.n1, SP-18, SP-20, OO.15), preserved artifacts (RP.4), the semantic benchmark data, the original pseudonym keys.
  These stay INFRA_DATA until re-generated by new official runs.
* `run_after_full_integration`, `build-manifest` / `merge-workstreams` after the recovery merges (SP-1.3b).

## 9. Notes and limits

* All numbers come from a shared, loaded machine (load average 40-95) and, after 04:45Z, a 32-CPU allowance. Timing-
  dependent results (sandbox billing anchors, red-team timing probes) can differ elsewhere; FLAKY was assigned only on
  observed pass/fail mixtures.
* Trial merges are diagnostic only (`-X ours`, uncommitted, removed); they locate an interacting branch, they do not
  prove the merged code is otherwise equivalent.
* Six gate tests ran past the 900 s cap (pytest-timeout's signal did not stop them); they are counted not run.
* Inferred classifications are marked as such in `baseline.json` (W.1 ratchet; the research gates SP-11.6b, SP-14.1,
  14.1b, 14.4, SP-15.8, T.5, T.7, U.7, whose research-tip confirmation did not finish within the budget).
* No GPU was used; `/workspace/agentrs`, other worktrees, `feat/cam-*` and global git config were not touched; the
  temporary worktrees under `/workspace/crucible6-work/tmp-a/wt-*` were removed with `git worktree remove`.
