# Preregistration: does a learner find out by itself that trying first pays, when the outcomes are those of real learning?

Written 2026-12-27 13:35 UTC, changed 13:43 UTC (below). Known: development seed 0 of all four rules on the exam problems with salt 0 (ledger V24). Confirmatory: training seeds 1 to 6 and **exam problems measured anew** (salt 1: 4 kinds x 192; `trees.*.fresh`). No policy has been run on them. The policies practise on the same 1200 problems as in development.

**Problem (`buy.py`).** A learning task with few labelled rows and its inputs hidden in six groups. Twelve units: a group costs 4 to buy; a trial costs 1, returns how well a specialist did on a few other rows with that group alone, and brings **no gain by itself**. After the last purchase a specialist is generated from the bought inputs by the trained investigator `main.gated.0`; its independent loss relative to a specialist without inputs is the outcome. All 42 affordable sets of every problem were really trained and measured beforehand, so every branch of every decision has a true outcome.

**Rules.** `full`: every possible action at a visited state is followed to the end and credited with the measured final loss; one head explores, another decides by expected return (rule 7 of `PREREG_CREDIT.md`, chosen on another problem). `myopic`: an action is credited with the state right after it. `shuffled`: returns of other actions.

| Claim | Comparison (mean log loss over the 768 fresh problems) | Decision | Expectation |
|---|---|---|---|
| later returns are what teaches it to try first | `myopic` minus `full` | margin 0.01 | SUPPORTED |
| the outcomes must be true | `shuffled` minus `full` | margin 0.01 | SUPPORTED |
| it beats every plan without trials | the better of "buy three blind" and "keep buying while the own cross-checked loss improves", minus `full` | margin 0.01 | SUPPORTED |
| it is as good as the best fixed plan with trials | `full` minus that plan | equivalence: both intervals below 0.01 | uncertain; development 0.006 [0.002, 0.010] over sources |
| it is better than the best fixed plan with trials | that plan minus `full` | margin 0.005 | **UNSUPPORTED** |

The fixed plan is the best of 68 (number of trials, number of purchases, reading of the trial with or without a fitted regression, threshold for buying), chosen on the 1200 practice problems. That is an exhaustive search a person wrote for this problem; the learner is told nothing about plans.

**Units and decision.** Two sources of chance: training seeds (6), and sources of problems. The 768 problems come from about 43 sources (30 real tables, 13 families of generated mechanisms); several problems of one table are not independent, so the losses are averaged over seeds and then within each source. For a superiority claim the 95% t interval must be above 0 over seeds **and** over sources, and both means at least the margin; UNSUPPORTED if either interval lies below the margin; else INCONCLUSIVE. Every record carries digests of the practice and exam tables; runs with different inputs are refused. Code: `evidence.claim_buy`. (First version, 13:35 UTC: intervals over single problems and no digests. Changed 13:43 UTC after R000012/F36 and F37, before any confirmatory run.)

**What "fresh" means.** New draws of rows, inputs and mechanisms. The kinds `known` and `tables` draw from the same real tables as in development, so raw rows can come back in other samples; `mech` and `newmech` are generated anew.

**Training length.** 200 rounds as in development, or 600 if `buy.long.0` (running while this is written, development problems) is better than `buy.full.0` by more than 0.003 on average over the four development exams. The same length for all rules. The choice is entered here before any confirmatory run starts.

**Entered 2026-12-27 14:13 UTC: 200 rounds.** Mean of the four development exams: 600 rounds -0.0557, 200 rounds -0.0543; the difference 0.0014 is below 0.003 (over sources 0.0008 [-0.0026, 0.0042]). No confirmatory run has started and the fresh problems are still being measured.

**Reported without a test:** trials and purchases per problem, share of problems where the first action is a trial, results per kind of problem, computation.

**Not claimed.** The credit rule, the action set and the costs were written by a person (Claude); the learner finds the plan. Trying groups before buying is an obvious plan for a person. The advantage of the learned policy would be that the same rule finds it in problems with other plans; the registered twin problems test that.

## Freeze (2026-12-27 14:29 UTC, before the first confirmatory run)

Code: export 35fd2fc13267 (entered 14:46 UTC; the first export 702172240c05 never ran. New after R000013/F38: records carry a digest of the trained weights, claims refuse one policy or one set of results under two names and untrained policies; the comparison is unchanged), queue `queue_buy.txt`, worker 8. Inputs (sha256 of names, types, shapes and values, `pilots.digest`): practice `233da73b346d00f69e125d4a03b82912bae66a14e9cf6d6e0dc3c7149461926e`; exams of salt 1: known `759b04d8c5c88360d9417e7ca1752a8dd08aee8e592794c977c0b5cff9a02eca`, tables `b86976f1239b204b9c8dbe0a2cbfdc8b62fabc961d7634ad5c53425aa5eab653`, mech `4ab24ca2dcd94016289052690edfdc42dd29379220c5057413f4b3bee9befe82`, newmech `6ddb88389d1ac0f2b89071055d7ec32689e4996ee5f42eb8855d7132a4974f67`. Only their digests and their overall mean losses (printed while measuring) were looked at; no policy or plan has been run on them.

After the freeze (2026-12-27 15:51 UTC; worker 8 had started but no confirmatory run had finished): the decision code now also refuses records whose stated best fixed plan is not the winner of the search recorded in the same file, or whose search is shorter than 60 plans (R000014/F42). It can only refuse; the comparison, margins and units are unchanged.

Added 18:28 UTC on 2026-12-27, no confirmatory score read (after review R000016/F48): the claims are refused unless every stored policy, examined again on the same problems from its saved weights alone (`buy.replay.*`), gives the recorded losses. Only a refusal is added; claims, margins and units stay.
