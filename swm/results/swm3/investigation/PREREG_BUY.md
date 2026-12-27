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
