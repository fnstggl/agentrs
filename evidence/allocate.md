# Which investigations benefit from more evidence?

[Prespecified test](https://github.com/fnstggl/agentrs/blob/d65ef098834bdd9e3d66d3608d359fa0541c0dae/evidence/allocate_plan.md) · [Live execution](allocate_live.py) · [Spending rule](../swm/src/swm2/v3gpu/allocate.py) · [Raw paths](allocate.jsonl) · [Results](allocate_results.json) · [Numerical check](allocate_check.json)

**The learned allocator failed the promotion test.** Its mean error was 15.7% below random allocation. The comparison varied considerably across the 16 independent histories. A simple strategy that spreads the same budget more evenly had lower mean error than the learner. There is no demonstrated advantage in all-in cost to quality.

## What actually runs

On 32 earlier histories the [trainer](allocate_train.py) fits a regularized linear model of the change in held-out error from extending a run from nine to twelve labels. It centers each history to learn within-group comparisons. Its inputs are eight log-magnitude features of two forecasts, the first paid error and the next two forecasts. The targets are measured consequences of continuing the solver. Leave-one-history-out selection gave almost zero estimated benefit on development. [Frozen parameters](allocate_lock.json).

The [solver](../swm/src/swm2/v3gpu/refine.py) can now suspend four ongoing investigations inside research_episode, with live beams and belief states intact. It sends the allocator only numerical summaries before revealing any second answer. The learned rule funds two continuations, then every investigator exports an executable collection. Each is refitted on its own paid rows and graded on 96 new queries. No query outcome or recipient identifier enters the decision. Only after live deployment do isolated counterfactual runs complete the two stopped trajectories. The reader checks equality of prefix losses and purchases. These paths permit exact evaluation of alternate two-of-four choices under noninteracting research states.

64 tasks on 16 fresh synthetic histories share the [previous generator](fresh.md). Each history includes four problems, including a correlated twin pair. Starting with eight labels each, the allocator has ten additional labels for the four problems combined. Each policy allocating 1,1,4,4 purchases spends 848,576 search fits per group. Values are average terminal held-out MSE. Lower is better.

| Choice | MSE | Gain over random | 95% paired interval |
|---|---:|---:|---:|
| Random, exact mean across six choices | .07571 | 0 | |
| Learned allocation, live | .06383 | .01189 | [−.00320, .03165] |
| Best development heuristic, next forecast divergence | .07115 | .00456 | [−.01062, .02557] |
| Mean posterior variance on unused inputs | .06267 | .01305 | [−.00290, .03299] |
| Largest initial absolute error | .08968 | −.01396 | [−.03361, .00026] |
| Perfect hindsight, unavailable to policy | .05014 | .02558 | [.01382, .04256] |

The learned rule improved on random in 8 of 16 histories. Its gain over the locked heuristic was .00733 [−.00894, .02413]. Omitting history 15 left gains .01096 and .00488 over these two controls. The intervals resample 16 whole histories jointly, 10,000 draws at seed 6571. All secondary intervals are marginal. Average MSE of buying one everywhere was .08652, of buying four everywhere .06491. Their costs differ. Numerical proximity does not establish equivalence. Hindsight includes noise and any surprises that were impossible to anticipate.

## Why stopping is difficult

[Additional experiment](allocate_balance.py) · [Per-recipient records](balanced_rows.jsonl) · [Paired differences](allocate_matched.json)

Continuing improved 49 of 64 tasks. Nine improved by more than .1 and three deteriorated by more than .1. The learned policy stopped all three of the large regressions, including two from history 11. Removing the single most favorable history reduced its gain over random from .01189 to .00386. That fragile tail contribution merits a direct test of the update itself.

| Extra purchases per investigation | Search fits per history | Terminal MSE |
|---|---:|---:|
| 2,2,3,3 without refreshing the shortlist | 544,384 | .06766 |
| 2,2,3,3 with an extra screen on the two longer runs | 848,576 | .05848 |
| 1,1,4,4 with learned allocation | 848,576 | .06383 |

The first row uses the original run prefixes. The second, added after registration, uses fresh searches at eleven labels for the longer runs, retaining the original ten-label states for the shorter ones. Values average the six possible assignments. All three answers and all forecasts through that point matched. Refreshing at eleven reduced error on those recipients by .01837 [.00102, .04069]. Against this even-spending control, the learned rule's advantage was −.00535 [−.01179, .00179].

Holding the nine-label programs fixed and refitting their readouts on all twelve rows gave .08970. Letting their programs and operation parameters change on the same answers gave .06491, a gain of .02479 [−.00280, .04351]. The three large regressions had losses .274, .168 and .203 under the frozen-program refit versus .523, .607 and .509 after revision. In these three cases the same evidence can support a much better model. Expanding the budget alone will not fix how a new model replaces an old one. These are post-hoc diagnostics.

## Cost and verification

The original bank run stopped during preparation of history 15. The fitted smooth operation beat the conditional one for the second slot (.06643 vs .07648 validation MSE). The solver expects one of each type. The [typed builder](allocate_banks.py) fixed the required types before testing and kept all 16 histories. This is an engineered restriction. [Original costs](allocate_banks.jsonl) · [Final bank](allocate_extra.jsonl). Completed banks used 94.82 CPU seconds. The failed attempt had no timing record. Each uses 2,144 prior labels. Per history, prior fitting also includes 384 distinct structural practice labels, an alternate history and repeats. The three practice passes cost 10,321,920 candidate fits in total. Their CPU time including setup was 112.03 seconds. Only the full prior is consumed.

The live solver and ranker used 51.24 CPU seconds including .013 for ranking, 160 additional purchases and 13,577,216 fits across the panel. Grading cost 1.83 seconds. Completing stopped trajectories used 36.56 seconds, 128 acquisitions including duplicated first answers, and 9,094,144 additional fits. The extra balanced study used 36.41 seconds for prior fitting, 71.47 for replay and scoring, 3,440,640 practice fits and 17,932,288 target fits. Each scored collection adds eight affine refits. Processor time includes concurrency effects. The allocation model also reuses 128 historical trajectories and their grades, about 36.4 million historical candidate fits, plus their own prior training. These figures rule out extrapolating an all-in speedup from a per-task average.

[Verification](verify_allocate.py) reconstructs scores and all six assignments separately from the main reader, checks 256 paid replies against the generator and rejects six corrupted inputs. Unit tests also compare stopped and resumed paths to uninterrupted execution and change all still-hidden answers. This is an author audit. No human participant data or descendant improvement results are involved.

Use the [original commands](allocate_plan.md) to reproduce the raw panel. To verify the published data from the repository root, keep the CPU environment from README and put evidence and swm/src on PYTHONPATH. For fresh runs of the additional study use a separate checkout, keeping the raw paths and regenerated bank cache aligned.

```sh
python evidence/audit_allocate.py evidence/allocate.jsonl
python evidence/verify_allocate.py
python evidence/allocate_balance.py {0..15} > /tmp/balanced_rows.jsonl
python evidence/allocate_balance.py read  # reads the published rows
```
