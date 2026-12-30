# An operation can be identifiable before its wiring

[Design](plan.md) · [Locked code](https://github.com/fnstggl/agentrs/commit/5b3b70c0d959fcf9a6a8f0df65f5d385f3e03427) · [All histories](main) · [Reconstructed scores](report.json) · [Failure trace](consensus.log) · [Full binding check](alias.log)

**G2 fails. Retire the sensor mixer after this second study.** Keep the cheap conventional solver and the exact replay. No changes to development.jsonl or later gates.

## What the program actually discovered

Three anonymous tables were calibrated by querying every ordered pair. Earlier tasks required finding the greater and lesser of two hidden channels under an unknown permutation of eleven signal codes. These tasks and the alphabet structure are supplied by the designer. In 22 histories the editor synthesized both computations from the observed tables, then tabulated them as reusable operations. It looked for partitions of the alphabet on which both operations could be evaluated using just one bit. Ten together distinguished all eleven symbols. It used those codes to merge equivalent expressions exactly. The grammar, number of variables, depth, group schedule and disagreement rule were hand-designed. Neither the correct input indices of the third signal nor the median formula were arguments to the editor. Two old channels were visible through the donor.

One synthesized expression was the smaller of the larger of x and y and the larger of z and the smaller of x and y. This clips z to the interval between x and y. That is a median. It uses four binary operations and was absent from the three-operation search. This result is bounded composition from experience. The fixed library includes the same computation by design. It also gets the learned tables.

## Scores including failures

24 new histories, six recipients each, 64 uniform questions each. The two median variants share their prefix. Bootstrap unit is a history. Percent correct at 16 and 32 was identical for the structural tasks.

| Arm | Median | Branch |
| --- | ---: | ---: |
| Acquired operations and adaptive purchases | 92.71 | 92.64 |
| Pooled reconstruction | 92.71 | 92.64 |
| Conventional selector library | 92.71 | 92.64 |
| Script selected in practice | 83.37 | 76.30 |
| Three-operation cap | 39.10 | 92.64 |
| One delayed input cut, head fitted anew at 16 | 42.51 | 25.91 |

Exact on all assignments of the relevant channels in 44/48 median and 22/24 branch recipients for each of the top three arms. The checker reconstructs the practice tables and purchases, regrades every fitted response and tests semantic equality by enumerating the union of actual and predicted inputs. Unused inputs cannot affect those expressions. The serialized VM was run on the paid and sampled inputs. The universal check is on the reconstructed expressions, not an exhaustive execution of the VM. There were 487 distinct deployments counted within recipients, including cuts. Reversing the edit restored identical bytes. Verified scores are a separate calculation in this repo, not external replication.

Against the practice script, the paired gains are 9.34 points [3.52,16.28] and 16.34 [10.09,22.59]. Swapping fits at 16 preserves the two mean scores per family. These swaps see more labels and are diagnostic only. A script is selected among four options using only two simple practice kinds. The first script frequently ties for best. The disagreement score is engineered. A learned research policy is not established. Real feedback changed purchase indices between twins in 21 histories. Harm relative to the shared donor was zero on keep and relabel, but all top arms shared the same failure fallback, so this is a weak safety test.

The unsupported arithmetic mean scored 11.26% at 16 and 11.85% at 32. In these histories the surviving operations always return one of their inputs, so every expression built from them does too. A global reversal only changes which codes can be returned. This explains why the system has no general solution to the mean. The empty search falls back to the donor. Acquiring arbitrary new primitives is unsolved.

Each successful history has 363 calibration readings, 64 earlier task readings and 512 extra blind training exposures including repeated scripts. The two failures skipped blind training. All recipients have 32 readings per full trajectory. Parent CPU 34.30 seconds (including 23.52 prior and practice), separate child CPU 42.69 seconds. These are combined research costs including replays and comparisons, excluding development and auditing. Mean online collection/search 8.87 ms versus pooled 10.86/15.11 and conventional search 2.05/2.09 ms. The clocks cover different operations and the CPU was shared. Quality ties already rule out a positive bound. There is no all-in compute or matched-work superiority claim.

## Why the two failures matter

In 97829 and 97843 the second calibration task started with a slot subset that had no viable program. The buyer still acquired its readings. On another subset the first compatible expression picked the wrong physical input. Reading 19 or 17 contradicted it. The old admission policy rejected the whole candidate instead of retaining its computation separately. Two slot subsets each had six explanations at 16 and three at 32. All at 16 already agreed on the reusable two-input operation. Binding uncertainty was real and did not imply operation uncertainty.

The first diagnosis in rescue.log and consensus.log is deliberately preserved. Testing one subset with one representative per channel group suggested agreement even at eight. That inference is unsound. The post hoc correction in lab/contour_memory.py enumerates all three-slot subsets and independently expands every occurrence within an identical input group. At eight each viable subset has 12,288 bindings and the conservative admission rule abstains. At 16 it admits a common symmetric table only if every survivor has two syntactic inputs and the tables agree everywhere. This is conditional on the supplied finite grammar. It can decline safe admissions. No operation credit for unsupported inputs.

On the two earlier failed logs, replaying only the first 16 readings of each calibration task now gives the two operators, all 18 three-variable expressions and the correct second operation on all 121 ordered input pairs through a fresh VM. No further labels, no change to the original recipient scores. This is a regression fix, not a fresh performance estimate. The simple alternative of returning the other input from the first selector also recovers the dual when the tasks are known to be paired. The patch is a separate memory path on the evidence branch.

The crucial limitation here is that the operator tables already determine the whole relevant class. The conventional solver recovers a ranking by counting wins and filters triples by asking whether each answer is one of the observed codes. The on-line search improves the evidence it collects relative to the script but supplies no further information to a recipient solver given the same rows. Tests that compare only to the donor would incorrectly promote this result. Future tests should force revision of the allowed computation itself, with missing-operation cases in the primary test and the same memory given to the restart.

## Replay

From evidence, single BLAS thread, run python -m lab.contour_check contours/main and compare to report.json. Run python -m lab.contour_rescue and python -m contours.alias for both diagnoses. Run python -m unittest test_contour test_contour_memory for the focused checks. To rerun training supply an unused directory to lab.contour_trial with the registered range. Record CPU separately.
