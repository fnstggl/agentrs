# Keeping competing explanations through deployment

[Locked plan](compact_plan.md) at 8e90229 · [Solver](../swm/src/swm2/v3gpu/refine.py) · [Export](../swm/src/swm2/v3gpu/compact.py) · [Experiment](compact_trial.py) · [Reader](audit_compact.py) · [Summary](compact_results.json) · [Practice](compact_banks.jsonl) · [Histories 0](compact_0.jsonl) · [1](compact_1.jsonl) · [2](compact_2.jsonl) · [3](compact_3.jsonl) · [4](compact_4.jsonl)

**Keep multiple plausible programs. Use the cheaper systematic quantiles as the next control.** Across 20 fresh histories, the proposed export won against the single winner and the top eight in all 20 history means. More distinct practice did not pass the transfer test. These are new synthetic instances of known families. No conventional ensemble or human comparison was run here.

## What actually changed

The same investigator ranks possible programs from eight observations, makes predictions before each of four purchases, and reopens structural search on the last answer. The export change only affects deployment. It does not alter the question sequence. To represent uncertainty with eight programs, start with residual zero. Each step adds the probability-weighted mean of 4,000 predictions to the residual, then subtracts the closest candidate vector. Repetitions encode weight. Each program contains its actual learned operations and wiring. Deployment discards the trial readouts, refits a slope and intercept per program from the visible examples, then averages their predictions.

The proposed approximation uses independently scrambled offer columns as probes. Alternatives approximate on unmodified offers, take systematic quantiles of the cumulative weights in enumeration order, keep the highest eight masses or export the previous single winner. All are graded on the same 96 unused inputs per recipient. Operation priors come from a separate set of short tasks within that history.

| Deployment | 8 labels | 9 | 10 | 11 | 12 | Average MSE | Above .1 at end / 80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scrambled probes | .11682 | .07386 | .06736 | .05779 | .03014 | .06919 | 6 |
| Quantiles | .12071 | .07400 | .06453 | .05942 | .03186 | .07011 | 6 |
| Original offers | .12108 | .07613 | .06835 | .06032 | .03082 | .07134 | 6 |
| Highest eight masses | .14093 | .08797 | .07634 | .07398 | .06125 | .08809 | 14 |
| Single | .15973 | .10178 | .08200 | .07503 | .04213 | .09213 | 10 |

Paired gains for scrambled probes over single and highest eight were .02294 [.01462, .03444] and .01890 [.01155, .02714]. Both survived removing the best history and both had positive means even when the usual operation association broke. The advantage over single **shrinks** from .04291 to .01199. The primary improvement is early prediction. Scrambling gained .00214 [.00031, .00423] over plain offers but only .00091 [-.00054, .00240] over quantiles. Fail the special probe claim. Intervals are percentile intervals over whole histories with 5,000 paired draws. They are marginal intervals.

At 12 labels, refitting the initial eight programs without revising the collection gave .12424 versus .03014 after revision, a paired gain of .09410 [.06679, .12714]. This combines changes of representation, operation parameters and mixture composition. It cannot isolate the effect of rewiring. The mean number of distinct candidate indices fell from 6.81 to 3.59. Only one problem never hit .1 under scrambled probes, yet six finished above it. First crossing can exaggerate success.

## What prior experience bought

| Structural experience | 8 labels | 12 labels | Average MSE | Paired gain of full practice |
|---|---:|---:|---:|---:|
| 12 different problems | .11682 | .03014 | .06919 | reference |
| Two repeated six times | .12026 | .03228 | .07068 | .00149 [-.00030, .00383] |
| No structural prior | .12506 | .05339 | .08885 | .01966 [.00153, .04612] |
| No prior, same purchases as full | .12506 | .04370 | .08578 | .01659 [.00524, .03244] |

The first two practice tasks already cover both directed operation relationships. Full practice changed the purchase sequence versus replay on only 10 of 80 recipients and beat replay in 8 of 20 history means. Extra experience could refine confidence or average out noise, but there was no new kind of dependency to learn. The comparison to no prior therefore cannot establish continued acquisition. The lead over no prior grew by .01501 [-.01694, .06919] between 8 and 12. A growing lead remains unsupported. Next vary where internal results enter a parent and allow programs beyond the current left-chain and balanced templates.

## Cost and checks

Each history used 2,144 base and adaptation examples, then 384 unique structural practice examples or 64 repeated to 384 exposures. The two practice paths each scored 80,640 candidates per history. Each recipient and arm used 8 initial and 4 purchased labels and 143,200 solver fits including rejections. Across 320 episodes this is 45,824,000 fits plus 3,225,600 practice fits, upstream operation learning, proposal computation and grading. Grading made 181 affine refits per episode across the five exports and two checks. CPU seconds were 131.86 for the banks plus 418.35 for the panel including 29.48 for loading and structural practice. All exports were computed together. Single has fewer deployment fits and scrambling needs extra projections. There is no isolated runtime win or all-in savings claim.

The reader checks history coverage, costs, identical forced choices, identical initial neutral predictions and finite curves. Duplicate histories, changed forced IDs and a nonfinite score were each rejected. A separate arithmetic pass over all rows recovered the means and win counts. The test suite passed 39 tests. No worker or frozen campaign changed.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python evidence/fork_banks.py operation_cache 11871300 {0..19} > evidence/compact_banks.jsonl
python evidence/compact_trial.py {0..19} > compact.jsonl
python evidence/audit_compact.py compact.jsonl
```
