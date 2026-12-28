# Independent verification

Read-only checks by an agent that did not write the code, with its own scripts. "Independent" means: another context and other code; it is still a model run by the same worker, not another laboratory. External reviews of the supervisor are answered in `coordination/CPU_STATUS.json`.

## V1. Memory and judge, implementation (2026-12-27, code of commit 73cb9502a plus the edits present at 08:00 UTC)

| Question | Result | How |
|---|---|---|
| Can a choice depend on rows kept for the score, or on the truth? | no, for nine arms; stored contents unchanged too | rows and truth scrambled, programs compared |
| Is the leave-one-out error right, intercept included? | yes: 1e-13 for `fit`, `outcomes`, `worth`; 2e-4 for the pair search (4 of 200 candidates differ, by at most 0.012, all with clipped values) | brute-force refits |
| Does experience leak into the targets other than through stored computations? | no | shared columns and streams searched |
| Is the learning rule of the judge right? | gradient equal to finite differences to 1e-13; it is the gain of one step, not of later ones | finite differences |
| Is the untrained judge the conventional method? | yes, with threshold 0.02, not with the tuned one of 0.2 | same programs in 9 cells |

**Findings and what was done, all before a confirmatory world or examination was generated:**

| Finding | Severity | Done |
|---|---|---|
| B1 `direct` solved other problems than the other arms | blocks | repaired; every arm sees the same problems; a record that does not name its problems is refused |
| B2 the strongest search without memory was called infeasible; it runs in 28 CPU seconds and is as good as memory on nested tasks | blocks | added as opponent; claim changed from better quality to less computation (`PREREG_MEMORY.md`, amendment 1) |
| B3 the judge was compared with one-step searches only; a two-step search is better than all of them (mean -1.10 against -0.62 for the judge) | blocks | judge rebuilt on top of the two-step search (`building.second`); the old comparison is restricted to one-step candidates |
| S1 "experience accumulates" measured the rule "found twice" | should fix | small memory may use what it found once |
| S2 pairs were tried too late | should fix | pairs compete on every turn (also found independently in V14) |
| S3 selection was mixed up with lookahead | should fix | tested on sums without lookahead on both sides |
| S4 the shared network learned nothing, also in two stronger versions of the checker | should fix | reported, supports no claim |
| S5 five kinds of wrong records passed the claim functions | should fix | each one is now a test that must be refused |

**Not checked by V1:** joint pair search for sums at 24 rows, the privileged arms, CPU seconds, trained judges other than seed 0.

## V2. Ladder and self-editing experiments, read before registration (2026-12-27 09:51 UTC)

An independent reader (separate context, read-only, own scripts, about 6 CPU minutes) checked `PREREG_LADDER.md`, `PREREG_PROCEDURE.md` and their code before any registered world was run.

| Finding | Weight | What was done |
|---|---|---|
| The gap between `recursive` and `frozen` comes from accumulating edits, not from edited editing (toy landscape: 0.50 with, 0.46 without) | high | claim renamed "accumulating edits"; the text no longer calls it a test of recursion |
| Selection cannot act on "how far an edit goes": copies differing only there tie with the parent | high | the two settings are removed; an edit now always changes something |
| "Beat all others on levels 3 and 4" could be SUPPORTED while level 3 is lost (development world 1: -0.09 there, +2.73 on level 4) | high | claims concern level 4 only; the decision code counts the worst level |
| Price of the earlier lives not counted, and first-generation claims were capped by the cost of later generations | medium to high | cost counted up to the examined generation; earlier lives declared as price; rival `heir` added, which inherits the last procedure without knowing the outcomes |
| `first` and `unrelated` had less computation than `recursive` | medium | equal computation for both |
| Text said "12 newest"; the code keeps those with the largest gain | medium | text corrected |
| Units share tables and laws | medium to low | stated |
| The auditor did not check that an arm is what its name says | low | it does now, with two new damage tests |

**Found in order:** no way for independent rows, hidden mechanisms or examination tasks to reach the search (checked by destroying all independent rows: identical candidates and memories); no colliding seeds; no trivial computation passes as a level 3 or 4 mechanism (100 mechanisms per level against all 89,888 computations of four operations: none; all 30 development discoveries match with correlation 1.0000); equal computation of the ancestor; direction, margins and intervals of the decision code apart from the points above.

## V3. Transfer and self-editing decisions, read while the runs were going on and before any result (2026-12-27 11:38 UTC)

An independent reader (separate context, read-only, own scripts, development records only) checked the decision code and its meaning. Details and numbers: ledger V21.

| Finding | Weight | What was done |
|---|---|---|
| "Worth as much as practice on tables" compared two arms after so much further practice that first practice of any kind no longer matters | verdict could be wrong | the yardstick must beat its own absence, else INCONCLUSIVE (amendment 1 of `PREREG_TRANSFER.md`) |
| The rule for equal computation would have refuted the claim about experience instead of leaving it open | verdict could be wrong | the rule can stop a claim, not refute it (amendment 1 of `PREREG_PROCEDURE.md`) |
| One table carries 87% of the gain on real tables | meaning | reported per table |
| Predictions of edits are beaten by "closer to where an earlier life ended" | meaning | new claim against that rule |

Both amendments were entered before any confirmatory result was read. Every repair has a test.

## V4. Registration of self-made operations (reader, read-only, 13:48 to 15:33 UTC, 2026-12-27; repairs until 16:40 UTC)

The reader saw code, draft and development records, ran development worlds 0 and 900 only, and never generated a confirmatory world. Verdict: **do not freeze yet**. No leakage found.

| Finding | Serious? | What was done |
|---|---|---|
| Hidden functions of levels 2 and 3 were standardised on the rows of each task, exactly as the learner does it, so no whole function can represent them; the gap (0.5 to 2.0 log units) exceeds the margin | yes, against the rivals | every hidden function and every learned operation has a shift and a scale of its own; a computation is one function of its inputs in every task (test) |
| The new check "equal results under two names" refuses honest frozen learners that learned nothing | yes | compares only arms that must differ, and digests of memories |
| `flat` had only two, too large, widths; with better ones level 2 improves from -0.30 to -0.94 | yes, weak rival | six widths, chosen again from the pooled tasks |
| "Every day makes a better learner" averages over levels a day cannot touch and shows knowledge, not learning | yes, wording | two claims: solves more (own level of each day), learns *new* functions better |
| A life that ends early was "not tested" | yes | its last learner stands for the missing evenings |
| "Nothing is made of nothing" could pass with every functionless task explained | yes | two rates |
| The world without reuse was lived through by another procedure | yes | same procedure, settings checked |
| `foreign` lost its material in the exam; revision crashed on foreign operations | yes | repaired, test |
| The network rival has learned nothing | yes, wording | said in the registration; no claim rests on it |
| New functions correlated up to 0.9 with old ones | medium | must differ (below 0.7) |
| Signs of stored computations | suspicion | both signs tried; a test with a turned operation passes |

Repeated by me with the frozen decision code: 15 kinds of damaged records give the intended verdicts (`test_evidence.py`).

## V5. Recount of self-edited lineages (17:04 UTC, after R000015/F46)

`procedures.recount`: for lineages 1002, 1005 and 1008, one generation each of `recursive`, `frozen`, `drift` and `learned`, drawn by a fixed rule, was lived through again from the stored procedures alone. All 12 generations: every score and the number of candidates come out exactly as recorded.

## V6. Results of the five decided families, recomputed (17:14 to 17:27 UTC, 2026-12-27)

An independent verifier with own code computed all 35 verdicts (inventor, memory, ladder without the refused claim, transfer, self-editing) from the per-problem values. **All 35 agree** with `CLAIMS.md`; raw files match the published digests, units are complete, chains and discoveries rebuild. The faults are in the prose. I checked the main ones with own code before correcting them.

| Finding | Done |
|---|---|
| "Only with true lessons" was wrong: false lessons give 60% of the help, and what true ones add hangs on one table | ledger V28, H5a, report, `TRANSFER_RESULTS.md` corrected; the verdict stands |
| The self-editing gain is one setting whose default was poor; the descendant uses memories better and does not make better ones | V27, H12a, report corrected; reported per lineage in the running follow-up |
| V25 said the registration names one learner for all cells; it does not, and "selection and combination" belongs to another one | corrected, also in `CLAIMS.md` |
| "Without harm", "three kinds of targets": physics is not better, the bound on harm holds barely (six of eight leave-one-out drops: INCONCLUSIVE) | corrected |
| Three INCONCLUSIVE claims were missing in V27, one needed to read "predicts" | added |
| "Inheriting is better" holds in the first generation only | corrected |
| Caveats asked for by the registrations were missing in the report | added, also in `CLAIMS.md` |
| Practice elsewhere hurts at 128 rows | added |
| Ranges, "about 100 times dearer", "not shown to be repeated" | corrected |
| `PREREG_INVENTOR.md`, amendment 3 was committed minutes after two seeds had finished and does not say so; `PREREG_MEMORY.md` line 66 is false (the unrelated memory holds a needed mechanism in four worlds, which favours the opponent) | stated here; the registrations stay as they were |
| `claims.json` lacked claims added later | rebuilt |

Not checked by the verifier: whether the records are what the code produces (see V5 for a sample), leakage in data generation, CPU seconds, families still running.

## V7. Architecture challenger (18:46 to 18:53 UTC, 2026-12-27)

Read-only, by an independent agent asked whether the mechanisms are the right ones and what the designs cannot show. I checked its facts in the records before acting.

| Finding | Done |
|---|---|
| Self-made operations judged in-sample; false ones on record (4 of 8 one-off tasks "explained" in the world without reuse) | learner repaired (`forms.tested`), third rate in the claim; my sentence "no false one" was wrong |
| Fixed threshold does harm on unsolvable tasks; weak controls; claims by construction; confounded revision arm; missing rival | all repaired in `PREREG_FORMS.md` before its freeze |
| **Main limitation: experience adds stored parts and never changes how an unknown function is learned** | taken up: `prior.py`, `PREREG_EXPECT.md` |
| Its proposed test world has no room (true covariance gains 0.1 to 0.3) | confirmed; domains whose functions differ from what was built in have 1 to 2 log units of room |
| Hierarchical core trained with gradients through all 24 calls, unlike upstream; learning rate swept for one core only | `depth.hrm.*` with lower rate and the upstream recipe queued; the ranking of cores is not established |
| Judge of computations starts with a stopping threshold far from the tuned one; much of its transfer may be repair of that default | control to be run (starts at 0.4) |
| Credit rule: led starts are privileged practice; a random explorer with the same critic is missing | control to be run; limits stated in the report |
| Buying policy: bins of its critic wider than the plan's whole gain | development run with a narrower span after the registered runs |
| Inventor: "failure information needed" removes the target as well; the failure-specific effect is 0.32 | wording corrected |

## V8. Results of buying, doubting, credit and the matched ladder, recomputed (independent reader with code of its own, 23:02 to 23:12 UTC, 2026-12-27)

All 17 verdicts agree with `CLAIMS.md` (own reading of the raw records; for the ladder also an own evaluator of the stored computations). No margin, unit or comparison was changed after results. Examined digests match the registration; one of 768 fresh buying problems looks identical to a development one. What the reader found wrong, and what was done:

| Finding | Checked by me | Done |
|---|---|---|
| The report said learned trust is lost after a move; the registered claim is UNSUPPORTED | yes, my error | corrected |
| "Beats every plan without trials" was two plans; a plan with column counts and a stopping rule, chosen on practice problems, is 0.009 [0.004, 0.014] behind the learner, below the margin | rerun, same numbers | wording corrected in ledger, report and claim name; a further registration needs a searched plan |
| "Tries first, so delayed value is learned" ignores that policies with false outcomes also try first (3 of 6) | yes | corrected |
| V30 misreads the exploring head: it opens a key in 93 to 100% of the problems, the right one by chance | yes | corrected; led to the diagnosis in V36 |
| "Luck, not capacity" rests on three seeds per variant | yes | corrected |
| "Every generation makes better tools" holds on one new level per generation; elsewhere descendants find the same | yes | limit stated with the claim |
| One of 224 stored discoveries is spurious (world 1003, first generation, level 3: correlation 0.95 on 400 probe rows, 0.12 on 30000); it counts against the claim | not rerun | recorded; verdict unaffected (their recount 0.81 [0.67, 0.96], published 0.78) |
| "One head gambles" compares arms that also differ in who finishes the training branches; letting the old networks' critic decide gives the same reading (0.44 [0.38, 0.51]) | not rerun | limit stated with the claim |
| Wrong memory "rejected": its tools are still used about 45 times in 48 tasks | not rerun | "costs less than 0.1" stated with the claim |

Not checked by the reader: retraining from seeds, and whether the exports equal their commits.

## V9. Results of self-edits, real training and expectations, recomputed (independent reader with code of its own, 03:45 to 04:18 UTC, 2026-12-28)

All 25 verdicts, means and intervals agree with `CLAIMS.md`. Claim functions, arms, margins and seeds are the same at the three frozen commits as now; one code version per family; first starts follow the freezes; no target of an experience recurs in the examination. One youth's plans and regrets were rebuilt with an own list builder and agree. What the reader found, and what was done:

| Finding | Checked by me | Done |
|---|---|---|
| "Cheaper" (real training) rests on convolutional networks; without them 0.030, below the margin | yes | headline changed in ledger, report, hypotheses, claims page |
| The 31 usual kernels have no direction; with separable and oriented ones the lead over the best chosen kernel is gone (-0.006 [-0.091, 0.079]); learning on top of it keeps one (0.136) | code read, numbers not rerun | limit stated with the claim; later experiments get the longer list |
| "Gains nothing from exchanged answers" is wrong: 0.091 [0.066, 0.116], 12 of 12 seeds | yes, my error | corrected |
| The rereading learners read 512 tasks, not 256 | yes, my error | corrected in ledger, report, RSI_RESULTS |
| "A second reading is worth more than twice the experience" is reversed in two of four domains and nothing against longer estimation (0.005) | yes | second half added to the ledger |
| "The model does nothing", "were luck" (self-edits) do not follow from inconclusive results | yes, my error | corrected |
| Self-edit gains are fragile: one switch supplies 77 to 93% of every step; single lineages decide the lower ends | not rerun | stated with the claims |
| "Improves how it investigates": with other chance draws 5 of 8 repetitions supported, averaged 0.034 [0.024, 0.045]; the better chooser has seen more trainings | second part yes (V40) | stated; `PREREG_HEIRS.md` separates the two |
| Payback of 192 targets is against random tries; against the Gaussian process about 288; the person's elimination plan is better (0.020 [0.005, 0.035]), not equal | first yes, second not rerun | stated |

Explanations the reader excluded: the usual list is not handicapped by taking the nearest of 256 rules (the 16 intended rules trained exactly on 85 targets: the learner still wins by 0.125 [0.057, 0.193], not on sequences); no other order of that list comes near. Not excluded: that a good default order is all that transfers. Not checked: lineages were not lived again, the Gaussian process was not recomputed.

## V10. Who vouches for a record, and can one result stand for two units? (own check after R000028/F72 and F75, 2026-12-28 05:44 UTC)

- **Fault found here as well:** the reader took a finished marker that names no records for an older one, and read records that no finished job had written. **Now** a record counts only if a finished job names it with its digest, or if it stands in `settled.json`, a frozen list of 565 records from code before that rule. An entry needs a finished marker of the same code written after the record; only `handoff/settle.py write`, started by hand, adds entries, and it never replaces one.
- **Effect:** all 83 decided claims keep verdict and numbers. Not accounted for are 67 records (development, superseded files, stores without a code name); five claims that were untested before stay so.
- **Copied units:** the measurements of one unit under the name, seed, digests and bills of another. Without the new guard 7 of the 12 decided families accept that (invention, beliefs, transfer, self-editing, research generations, real training, memory); the other five had checks of their own. The reader now refuses two records with nine tenths of their measurements in common; on the real records every one of the 12 decided families refuses, and each accepts the untouched copy (`test_records.py`). In the real records no two units share a result; the runs on buying information share 65% of their lists, all of them fixed plans examined on the common problems.
- **Costs:** a missing, zero or negative bill gives no verdict on costs.

