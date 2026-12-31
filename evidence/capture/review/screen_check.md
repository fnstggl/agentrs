# Independent decision and deployment replay

From the evidence directory, extract the archived records into an empty folder.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m capture.archive unpack capture/.cache/public
python -B -m unittest capture.review.test_screen_check
python -B -m capture.review.screen_check capture/.cache/public | cmp - capture/review/screen_check.json
```

The [reader](screen_check.py) reconstructs downstream choices. It accepts the native candidate lists and prior masses as inputs. The [receipt](screen_check.json) covers 2,043 records including 27 source manifests, 320 acquisitions, 32 extended fits, 320 support fits, 704 ordinary and extended grade records and 640 support grade records. Per buyer, 2,560 resets cost 122,880 settings, 40,960 tokens and 20,480 replies. Recorded timing pairs in the summary give the number of records and sum of their CPU fields. The reader verifies coverage, finite nonnegative times and positive peak memory. Commitments and recorded durations cannot authenticate the execution order or measure omitted work.

## Which choices were checked

* All 10,240 input commitments, all measured ticks and all active forecasts were replayed. Each active block used weights proportional to the returned prior masses. There was no fallback. Of 320 menus, 303 offered no forecast disagreement. In group 13 at eight logs, the 16 exposed candidates retained 59.57% of Guard mass and 1.70% of Copy mass. That entropy describes only the shortlist.
* The fixed search checks 2,598 candidates per lock, including the raw options, duplicates, actual ties, costs in both orientations and unsigned prediction counts. The axis pairs uniquely identify the raw controls and exclude each structural case on its measured data. The exclusion proof depends on distinct trigger arguments.
* All 944 ordinary and extended native banks were checked for paid orientation and loss. Using the 512 MT19937 synthetic log profiles, the reader reproduced native agreement, distance selection and represented masses wherever candidate lists were available. At 16 and 32 the full support records supply the native order, including the three truncated paired lists. At 8 and 12 the early checks use the exposed order for exact ties. For the two truncated early banks above, omitted candidates are unavailable. The initial native ranking for those two remains unchecked. Their recorded choices, weights and subsequent purchases were still replayed.
* For all 640 support decisions the reader independently summed integer masses by possible terminal answer. It selected the first maximizing candidate on the 2,048 synthetic logs. For grading it regenerated separate 13-row goals, required the reference terminal behavior to occur in support and checked all utility contributions. Every receipt declares complete support and resolved orientation. Completeness and the original mass calculation require separate validation.
* Every locked choice was recompiled and checked with the [independent packed interpreter](../../rollup/review/rollup_math.py) on paid and goal inputs. Frozen choices used identical bytes at 32. The reader re-estimated signs on each prefix, verified every forecast and recomputed all scores. The controls combine keep, inversion and route. Score keys use the selection cap followed by the sign-fit cap. Reverse and offset are separately reconstructed evaluator checks using the same goals as the [visibility study](visibility_check.md). The benchmark grade records omit distinct sentinel deployments.

## What the comparison supports

All active, axis and dense native and pooled decisions were terminal-correct at both caps on these goals. Every active support bank at 16 and 32 contained one canonical candidate. The active fixed bank achieved 1,309 of 4,096 structural terminals at 16. Paired structural results were 3,911 for the ordinary method and 3,908 for pooled selection at 16. At 32 both fresh fits reached 4,080.

For each paid history, weight each compatible program by its supplied prior mass. The buyer's response-dependent schedule is fixed by the same history and external random choices. Given no other evidence, the action likelihood contributes equally for every compatible program. Summing the largest answer mass at each terminal and dividing by total mass times 128 bounds the conditional mean of any rule. A single supported program maximizes a different objective and can do worse. The deployed medoid is chosen on mock inputs only.

On the 80 paired cases at 16, the average conditional accuracy of the deployed medoid was 98.17859%. The best supported choice on actual goal inputs reached 98.21613%, and the per-terminal upper bound was 98.38232%. The receipt averages per-case fractions equally. At 32 only paired group 9 Copy retained disagreement. Its three candidates agreed on 111 terminals. The chosen candidate attained the conditional upper bound of 46,976/49,152. It scored 112/128 on the actual device. These are conditional expectations and a realized sample respectively. Shared group draws, other devices' histories and hidden labels are outside the calculation. The results establish no population bound or gate outcome.
