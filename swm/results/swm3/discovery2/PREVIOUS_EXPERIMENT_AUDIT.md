# Audit of the first cycle

Checked against the code and the committed tables of commit 671fcd70 (nothing of the first cycle was changed). Numbers come from `swm2.discovery2.review`, saved as records `A0.*`; tests are in `tests/swm2/discovery2/test_previous.py`.
"Result after correction" is filled from the records named there; a dash means the corrected experiment is not finished.

## 1. Different kinds of generalisation (§8) - confirmed

Source: `tables/curves.csv`, jobs `F.<set>.main0-2` against `F.<set>.eng:net`. Log error of the engineered learner minus the neural one, mean over 1-10 experiments, families as clusters.

| Worlds | Claimed | Rebuilt | 95% interval | Worst family | Three trainings |
|---|---|---|---|---|---|
| Familiar laws | +1.044 | +0.934 | 0.68 to 1.25 | trail +0.39 | 0.93, 0.93, 0.94 |
| New combinations | +0.908 | +0.856 | 0.67 to 1.06 | screened+trail +0.62 | 0.84, 0.87, 0.86 |
| Held-out laws | +0.463 | +0.437 | 0.24 to 0.62 | gate3 -0.14 | 0.43, 0.43, 0.46 |
| Other simulators | +0.309 | +0.304 | 0.01 to 0.48 | wake +0.01 | 0.28, 0.33, 0.31 |
| Crucible | -0.558 | -0.553 | -0.69 to -0.41 | scm_delay -0.71 | -0.49, -0.57, -0.61 |

The first two rows are lower than claimed by the review (0.93 for 1.04, 0.86 for 0.91); it probably averaged other numbers of experiments (the values at one experiment are 1.21 and 1.09). Order and signs agree.
Per held-out law: fuse +0.85, twofield +0.84, inertia +0.67, density +0.66, terrain +0.51, thermal +0.36, encounter +0.35, retarded +0.23, budget +0.04, gate3 -0.14.
Affected conclusion: "+0.59 on unfamiliar laws" mixed new combinations with new laws. The honest number for new laws is +0.44. Test: `test_advantage_by_kind_of_generalisation_is_reproduced`.

## 2. The advantage does not grow with experiments (§9) - confirmed, but the learner does learn

Held-out laws, advantage after 0, 1, 2, 3, 6, 8, 10 experiments: 0.33, 0.62, 0.47, 0.46, 0.41, 0.38, 0.32 (claimed 0.33, 0.64, 0.49, 0.48, 0.44, 0.41, 0.35).
The neural learner's own log error falls from -0.34 to -1.99 over ten experiments; the engineered one falls from 0.02 to -1.69. So both learn, at about the same rate after the first experiment; what training bought is mostly a better start.
Causes tested: missing credit (item 3), more runs in training, revision (item 4). Result after correction (fresh confirmation worlds, three trainings, `C1.old.*`, table in item 3): neither credit nor training on 1-32 runs makes the advantage grow with experiments. So the cause lies elsewhere. Consistent with a fixed set of functions as the limit: the new learner whose functions grow with the evidence still gains +0.19 [0.07, 0.33] from 12 to 24 runs on 21 new kinds, the one with fixed functions +0.06 [-0.08, 0.16] (`C1.limits.*`).

## 3. Training horizon and credited prefixes (§10) - confirmed

Source: `neural.train`, line `ask = sorted({int(r.integers(2, n + 1)), n})` with n from 4 to 8. Share of episodes with credit at 1...10 experiments: 0, .22, .22, .36, .30, .26, .23, .20, 0, 0. Solve and Law were trained with different schedules.
Affected: every comparison of the two updaters, every statement about 1, 9 and 10 experiments.
Correction: `fix.credited` and `fix.plan`: 1-32 runs, prefixes from strata, one stored plan for all learners. Tests: `test_old_schedule_never_credits_one_nine_ten`, `test_new_schedule_credits_everything_and_is_the_same_for_every_learner`.
Result after correction, gain over the uncorrected learner trained under the same conditions, log units, fresh worlds, three trainings (`C1.old.*`):

| Correction | Worlds | 1 run | 2-4 | 6-10 | 16-32 |
|---|---|---|---|---|---|
| credit at every number of runs | familiar laws | +0.12 [0.03, 0.22] | +0.06 [-0.02, 0.17] | +0.02 [-0.06, 0.12] | -0.01 [-0.07, 0.05] |
| | held-out laws | +0.07 [0.00, 0.13] | +0.04 [-0.02, 0.11] | -0.01 [-0.07, 0.06] | -0.01 [-0.08, 0.05] |
| | simulators | +0.06 [-0.03, 0.17] | +0.07 [0.01, 0.15] | 0.00 [-0.06, 0.08] | 0.00 [-0.08, 0.06] |
| training on up to 32 runs | familiar laws | +0.11 [0.02, 0.21] | -0.01 [-0.09, 0.08] | -0.06 [-0.14, 0.02] | -0.07 [-0.14, -0.02] |
| | held-out laws | +0.07 [0.01, 0.14] | +0.01 [-0.04, 0.06] | -0.06 [-0.11, -0.01] | -0.06 [-0.11, -0.01] |
| both and all other corrections | held-out laws | +0.09 [0.02, 0.16] | +0.06 [-0.03, 0.15] | -0.02 [-0.09, 0.05] | -0.05 [-0.12, 0.03] |

So the defect was real and cost something at one experiment, exactly where credit was missing; at 9 and 10 runs, also without credit, nothing was lost. More runs in training at equal steps made long histories slightly worse, not better.

## 4. Revision of old evidence (§11) - confirmed

Source: `neural.Revise`: weight of a run = cumulative softmax over change points plus a learned floor, one number per run for the whole world. It can only prefer recent runs.
Rebuilt, learner without revision minus with it, after ten runs: regime +1.45, cut +0.31, the other nine familiar laws -0.03 to -0.22; all ten held-out laws negative, mean -0.084; combinations -0.135; simulators -0.215 (claimed +1.52, +0.35, -0.092, -0.150, -0.174). Crucible +0.07.
At 16 to 32 runs, never measured before, the harm is larger: held-out laws 0.22/0.20/0.18 without against 0.30/0.26/0.23 with revision, simulators 0.23/0.20/0.19 against 0.39/0.42/0.34 (`E1.long.main.law.s0`, `E1.long.main.calm.s0`).
Affected: "revision improves the learner" holds for two laws with real changes only.
Correction: `revise.py`, nine ways of weighing on six kinds of histories. Test: `test_one_bad_run_is_set_aside_without_losing_older_ones` (disturbed run 0.52 against 0.90 for good ones; recency 0.76 against 0.75, it cannot tell). Result after correction (`E1.revision.*`, 99 development worlds per kind of history, gain over using all evidence, mean of 6 to 10 experiments):

| History | per channel (new) | recency (as in cycle 1) | whole runs | regimes | outdated evidence known |
|---|---|---|---|---|---|
| nothing changes | +0.01 [-0.03, 0.05] | +0.02 [-0.01, 0.06] | +0.01 [-0.03, 0.06] | -0.03 [-0.08, 0.03] | 0.00 |
| the whole law changes | +0.58 [0.41, 0.76] | +0.64 [0.43, 0.86] | +0.03 [-0.06, 0.12] | +0.39 [0.22, 0.55] | +1.18 [0.82, 1.54] |
| one part of the law changes | +0.41 [0.27, 0.54] | +0.26 [0.17, 0.36] | +0.05 [-0.01, 0.10] | +0.16 [0.07, 0.25] | +0.64 [0.38, 0.92] |
| one bad run looks like a change | +0.08 [-0.04, 0.22] | +0.02 [-0.08, 0.14] | +1.09 [0.60, 1.63] | +0.32 [0.12, 0.57] | +1.34 [0.83, 1.85] |
| the old law returns | +0.05 [-0.07, 0.20] | +0.03 [-0.08, 0.17] | +0.31 [0.11, 0.56] | +0.32 [0.19, 0.47] | +1.13 [0.74, 1.52] |
| a sensor drifts | +0.10 [-0.03, 0.28] | +0.10 [-0.01, 0.26] | +0.08 [-0.06, 0.31] | +0.15 [-0.01, 0.32] | 0.00 |

The harm of the old revision in unchanged worlds is gone. No way of weighing is good at every kind of change, and all stay far behind knowing which evidence is outdated.

## 5. Growth replaced the learner it was meant to extend (§12) - confirmed

Source: `grow.sprout` sets the updater to `Solve`; `rejoin` restores only recall and revision. Law became Solve, Whole became Solve (`A0.growth`). `grow2` returns without trying below four runs; its features were prepared at the coarse resolution.
Affected: "growth does not help" compared a new feature **and** a weaker updater with the intact learner. The negative result says nothing about growth.
Correction: `growth.py`: programs are attached with their use forbidden; belief, 36-step prediction and weights of old runs differ by less than 1e-9 at every number of runs, for all three updaters. Test: `test_new_growth_changes_nothing_before_adoption`. Result after correction (`E1.growth.*`, 48 worlds of 8 kinds, three learners): attaching new parts changes no earlier prediction by more than 1e-12. What the learner invented from the world's own evidence gains +0.31 [0.01, 0.82], +0.45 [0.03, 1.07] and +0.50 [0.02, 1.22]; what comes from another world's evidence -0.03 to +0.01; from shuffled evidence and from noise nothing is adopted. No kind of world is made clearly worse (`switchyard` -0.14 in one of three learners).

## 6. Planner depth was stored and never used (§13) - confirmed

Source: `Planner.choose` never reads `self.depth`. With depth 1, 2 and 5: 66 simulated transitions each time, identical gains and choices (`A0.planner`). `_measure` ignores the choice of precise sensors that the real laboratory honours; `_error` uses the regime before the price of the action.
Affected: every statement about planning several experiments ahead in the first cycle, including its privileged bound.
Correction: `labs.transition`, one pure function for real runs and branches. Tests: `test_real_and_simulated_runs_are_the_same_function`, `test_depth_changes_transitions_ranking_and_behaviour` (scan worth 1.15 against 1.02 for a blind read one step ahead, 4.35 against 1.79 three steps ahead, 120 tasks).

## 7. Integrity of the evaluation (§14) - confirmed in all but one point

| Issue | Finding |
|---|---|
| `replay=True` | parameter of `compare.world_job` never read |
| costs | records keep J, e, regret, runs, adopted; price is dropped |
| pairing | `confirm.paired` compares lists of families, not worlds |
| frozen code | `confirm.where` throws the list of changes away |
| done | `records.done` = the file exists |
| eligibility | the episode filter only checks for finite numbers. Of 600 regenerated practice worlds 2 fail the registered checks (claimed 6 of 550 matched worlds). Among the evaluation worlds: laws 1 of 100, simulators 1 of 45, crucible 15 of 40 |
| text task | 7.2% of validation examples occur word for word in training (claimed about 9%); standardised before splitting |
| Stop hook | tested in this cycle, item 10 |

14 of the 15 crucible worlds fail because the noise in the start alone moves the result by more than the allowed share, one because it is not finite; two more were rejected by the old filter already. They stay in the old numbers and are listed separately in new ones.
Corrections: `rec.py` (sealed records with code and artifact hashes, crashed jobs are invalid, a renamed record does not count), `fix.reasons` (registered checks, each rejection recorded), `ml.Task` (split first, standardise on training data, disjoint text regions, windows seen in training are removed). Tests: `test_a_file_is_not_a_result`, `test_changed_checkpoint_changed_record_and_renamed_record_are_noticed`, `test_text_parts_are_disjoint_and_statistics_come_from_training_only`.

## 8. ML laboratory - confirmed

Always computes a batch of 96 whatever batch is chosen, so small batches cost as much as large ones; own update rules bypass clipping and the momentum contract the built-in ones have; physical worlds have one control, ML worlds five, so the transfer comparison also changed the size of the action.
Correction: `ml.Rule` (same clipping and contract for all; built-in rules agree with torch to 1e-6), true batch cost, one format for all worlds.

## 9. Self-improvement (§53) - confirmed

| Point | Finding | Test |
|---|---|---|
| A no-op edits | of 60 measured edits in 7 lineages 14 left the program exactly as it was (`learned_form` 9, `closed_form` 3, `practise_futures` 2); 8 of them were credited with a gain (up to +0.021), 4 were chosen as the best edit of their round, 0 accepted as progress | `test_algebraic_and_behavioural_no_ops` |
| B seeds | `seed*1000 + calls`: candidate a gets 1001 when asked first, 1002 when second | `test_old_seeds_depended_on_the_order_of_asking` |
| C identity | the 14 no-ops are identity edits: credited gains from -0.021 to +0.021 instead of 0 | `test_identity_edit_order_and_repetition`, `test_interrupted_search_gives_the_same_result` |
| D causal path | not checked edit by edit in the old code; in the new code every operation has a test | `test_every_editable_operation_reaches_the_measured_result`, `test_every_operation_of_the_improver_changes_what_it_does` |
| E duplicates | 6 of 60 measured edits led to a program already measured in the same round | `test_every_measurement_is_charged_and_nothing_is_measured_twice` |
| F optimizer | rebuilt at every rung; ten plus ten steps differ from twenty by 0.11 in a weight, zero when the state is carried | `test_training_in_pieces_equals_training_in_one_piece` |

Affected: all reported gains of the first cycle's improvement lineages; they cannot be separated from seed luck.

## 10. Supervisor

See `swm2.discovery2.audit` and `tests/swm2/discovery2/test_audit.py`.
