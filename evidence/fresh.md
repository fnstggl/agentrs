# A replicated improvement in screening candidate programs

[Locked plan](repair_plan.md) at 9defd17 · [Screen](../swm/src/swm2/v3gpu/repair.py) · [Runner](repair_fresh.py) · [Audit](audit_fresh.py) · [Estimates](fresh_results.json) · [Bank costs](repair_banks.jsonl) · [Practice](repair_practice.jsonl) · [Rows 0](fresh_0.jsonl) · [1](fresh_1.jsonl) · [2](fresh_2.jsonl) · [3](fresh_3.jsonl)

**Both prespecified tests passed on new histories.** On this synthetic distribution, changing how the investigator handles a promising program that contradicts one observation reduced average held-out error by 27.2%. With this change in place, diverse experience beat equal-length replay by 15.2%. These are two different results. The first is an engineered search improvement. The second is an effect of learning from previous tasks within the supplied language.

## Problem and intervention

A useful candidate may make an extremely wrong prediction because a nonlinear internal switch fires on the wrong side of its boundary. The [previous diagnostic](motif.md) showed that 14 of 16 missing target graphs were eliminated before fine fitting. The new solver reserves half of its 512 gate trials for wirings that would fit well after excluding one observation. It computes the deletion score analytically using the residual and ridge leverage. It then tries 48 gate changes per wiring. Each actual trial, ranking and deployed prediction still uses every paid answer. This counterfactual eligibility test is what we changed by hand.

The learned component observes eight previous three-instruction problems from one operation history. It infers which sequences of two adjacent connections recur. New tasks have four instructions and five variables. For every task the program starts with eight labels, chooses four more sequentially from 48 offers and exports a collection of eight programs after each prefix. Fresh affine fits are scored on 96 untouched queries. Prior operation weights persist. The readout is refit while the prior stays fixed. Candidate families, operation count, query strategy and the rule for learning the prior are supplied.

Each of 16 fresh independent histories contributes two related problems, a twin with a changed final transition and an unrelated branched composition. They share the same underlying synthetic generator as in development. The new panel was easier for the original method too. Compare treatments **within** this panel. All five arms independently choose their own measurements. All five score 284,192 candidates per recipient, including the rejected ones.

| Arm | 8 | 9 | 10 | 11 | 12 | Average loss | Above .1 at 12 / 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Repaired, varied experience | .12013 | .09002 | .07642 | .06409 | .05340 | .08081 | 7 |
| Original, varied experience | .15414 | .12175 | .10571 | .09866 | .07503 | .11106 | 10 |
| Deeper search alone, varied | .16436 | .13530 | .12133 | .12408 | .08866 | .12675 | 14 |
| Repaired, no path prior | .12930 | .09561 | .08205 | .08038 | .07064 | .09159 | 12 |
| Repaired, two tasks repeated | .14594 | .09924 | .08653 | .07789 | .06662 | .09524 | 11 |

The original spreads gate trials across 4,096 candidates. Deeper search alone uses the same 512 by 48 allocation as repair but selects all by ordinary fit. The flat and replay comparisons use the repaired search. The latter sees 96 unique path-practice examples repeated four times, the full arm sees 384 distinct examples. Both receive 384 exposures and the same practice fit count. All have the same earlier operation training.

| Control | Gain averaged over 8 to 12 | Paired 95% interval | Winning histories | Gain excluding best history |
|---|---:|---:|---:|---:|
| Original | .03024 | [.00246, .06482] | 12/16 | .01823 |
| Deeper | .04593 | [.01828, .08045] | 10/16 | .03465 |
| Flat | .01078 | [.00198, .02347] | 12/16 | .00545 |
| Replay | .01443 | [.00635, .02427] | 13/16 | .01096 |

All four contrasts pass their average-loss, deletion and terminal-harm rules. These percentile intervals resample histories in pairs, 5,000 draws at seed 451. They are marginal and the 16 histories are the independent units. A second arithmetic pass over the published rows recovered all four gains, positive counts and leave-best-out means.

**Limits.** The final gain over the original is .02163 [-.00498, .05750], which is uncertain. Versus replay the advantage starts at .02581 and ends at .01322. Its change of -.01259 [-.03200, .00663] does not support a growing relative advantage. On changed transitions, the gain over flat was -.00506 [-.01438, .00320]. Failure to reject a misleading prior remains a concern. Five repaired recipients never reached .1 and seven finished above it. The result gives no direct comparison to human learning or the worker's separate ensemble.

## What did the learned memory actually change?

[Crossed decisions](cross_fresh.py) · [Audit](audit_crossf.py) · [Scores](crossf_results.json) · [Rows 0](crossf_0.jsonl) · [1](crossf_1.jsonl)

After reading the primary results I replayed each measurement order under the other inference procedure. All 64 recipients are paired. On 24 the two policies already made identical purchases, so the matching cells were reused. On 40 they differed and both crossed episodes were executed. Every revealed label was the actual answer for that recipient, verified against the forecast and residual. This is a diagnostic intervention. It does not tell us how a different policy would behave online after each changed answer.

| Inference procedure | Flat questions | Joint questions |
|---|---:|---:|
| Flat | .09159 | .08798 |
| Joint | .08201 | .08081 |

Take the average within-column improvement from changing the inference procedure, then the average within-row improvement from changing the questions. These symmetric contrasts sum to the observed gap. Inference accounted for .00838 [.00056, .02065] of the .01078, about 78% descriptively. Question choice accounted for .00240 [-.00046, .00541]. Restricting to the four post-purchase prefixes gives .00818 [.00085, .01965] and .00301 [-.00057, .00676]. The learned prior helps interpret evidence. A reliably better investigation policy has yet to be demonstrated.

## Target-only references

[Conventional fits](fresh_baseline.py) · [Rows and estimates](fresh_baseline.json)

The 465-configuration kernel mixture from the previous study scored .33571 at 8, .28228 on the same 12 purchased rows, .30067 on 12 passive rows and .18785 on 32 passive rows. Cross-validated kernel ridge scored .38362, .35369, .34032 and .21629 respectively. These are extra diagnostics. The repaired solver has useful prior experience with the operation families and a strongly constrained hypothesis language. The kernels had neither. All four support conditions for both references together took just 4.37 CPU seconds. The comparison demonstrates high quality at low **current** sample count in this family. It does not establish lower total cost to learn.

## Does later evidence keep helping?

[Supplemental plan](extend_plan.md) at f102632 · [Runner](extend_repair.py) · [Audit](audit_extend.py) · [Estimates](extend_results.json) · [Rows 0](extend_0.jsonl) · [1](extend_1.jsonl) · [2](extend_2.jsonl) · [3](extend_3.jsonl)

Before examining the fresh scores, I specified one recipient per history (index modulo four) for a longer diagnostic. Every decision, forecast, error and grade through the first 12 labels matched the original runs for both arms. This panel of 16 is smaller and different in difficulty from the full panel of 64. Do not splice its curve to the preceding table.

| Solver | 8 | 12 | 16 | 20 | 24 | 28 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Repaired, joint | .12078 | .04941 | .04321 | .02512 | .01654 | .01560 | .01641 |
| Repaired, flat | .12047 | .09405 | .08058 | .04339 | .03470 | .03034 | .02475 |

Joint improved from 12 to 32 by .03301 [.00108, .07789]. Eleven recipients improved, five regressed. The median fell from .01819 to .01003. Mean loss was almost flat from 24 through 32. The relative advantage over flat at 32 was .00835 [-.00003, .02152]. Its change since 12 was -.03629 [-.10157, .02133]. The comparison does not establish a growing relative learning advantage. At 32, zero joint and one flat problem remained above .1. Both had reached .1 at least once on all problems. At .03 the never-hit counts were 1 and 3, while 4 and 5 ended above it respectively.

For joint, refitting the frozen twelve-label program set on 32 labels produced .04605. Revising the set as evidence arrived improved on this by .02964 [.00130, .06943]. The same final search from scratch produced .04085 on 32 genuine labels, .11210 on twelve cycled to length 32 and .09887 on the unique twelve alone. Genuine labels gained .07125 [.02445, .12732] over cycling. This comparison controls final-search work, while the acquisition cost of those labels is reported separately. Cycling also weights the first eight more heavily.

The .02444 advantage of continuing over one cold 32-row screen is concentrated in just two recipients. Fourteen were exact ties. The paired interval touches zero. For flat all 16 tied. The active run spends more total search work. These results support acquiring more evidence and revising a model, with weak evidence for retaining intermediate state at 32.

## Cost and limits

Practice used 2,144 base and direction labels per history plus 384 distinct path labels for full practice. Across all arms the 16 banks cost 107.38 CPU seconds, structural practice including an unused alternative history cost 129.47 seconds, and the five-arm study cost 534.85 seconds. Search consumed 90,941,440 candidate fits and 10,321,920 additional structural practice fits. The 64 repaired episodes used 98.12 CPU seconds plus 5.18 for grading. The corresponding original figures were 112.30 and 5.08. These are observed CPU times in concurrent runs. There was no isolated speed trial. Each episode had 48 extra fresh affine fits across graded collections and a frozen control.

Crossing decisions added 80 episodes, 22,735,360 candidate fits and 144.81 measured solver and grading CPU seconds. The 32-row extension including its controls cost 626.53 CPU seconds, 32,789,504 interactive fits and 13,065,216 restart fits. Diagnostic compute is reported even where it would be unnecessary at deployment. The reader rejected a duplicated history, a nonfinite score and a repeated purchase. The counterfactual calculation has separate explicit deletion tests.

This comparison is limited to new instances of an engineered distribution. Neither the practical value of this cost profile nor improved learning on independent sources is established. The current solver uses a hand-designed search and an estimated statistical prior. There is no direct human trial or replicated descendant result in this study.

## Reproduce

Run on CPU from the repository root. The cache must be empty for these origins. Follow-ups use the immutable public per-history records to check exact equality. Do not overwrite reference evidence when comparing runs.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python evidence/fork_banks.py operation_cache 18674000 {0..15} > /tmp/repair_banks.jsonl
python evidence/repair_fresh.py fit {0..15} > /tmp/repair_practice.jsonl
python evidence/repair_fresh.py test {0..15} > /tmp/fresh.jsonl
python evidence/audit_fresh.py /tmp/fresh.jsonl
python evidence/cross_fresh.py {0..15} > /tmp/crossf.jsonl
python evidence/audit_crossf.py /tmp/crossf.jsonl
python evidence/fresh_baseline.py
python evidence/extend_repair.py {0..15} > /tmp/extend.jsonl
python evidence/audit_extend.py /tmp/extend.jsonl
python -m unittest discover -s evidence -p 'test_*.py'
```
