# Responsiveness and recovery audit

The first control run reused the label `32` for the actual 32-observation decision and for replacing the final question. The latter displaced the former in the saved dictionary. All 240 overwritten inputs had different prefix digests, including 51 different program hashes. These original records cannot directly compare the two decisions.

The [independent reader](late_check.py) reconstructs the 13 intended entries from the original paid histories. It gives the replacements distinct labels and demands exactly one altered question with every other position held fixed. It then projects the recovered record back onto the original twelve labels, keeping the replacement at position 32. All 2,880 original picks were preserved exactly. All three partial grade files agreed with this projection. The reader also verifies the original 16 and 32 selections directly against their earlier locked graphs, policy signals and inputs. The repair required no additional purchases.

## Charges and selection

The reader rebuilds every same-length replay and neutral purchase. A replay without a matching early length uses the first early reader and the required number of explicit zero submissions of key zero. This happened 72 times. Every variant had the same word lengths and charges as its original. Across ten variants on each of 240 histories that gives 76,800 resets and replies, 438,200 packed tokens, 366,200 rating settings and 289,400 key choices including 72,000 defaults.

A separate terminal simulator recomputes all purchased replies, prefix commitments and query logs. The checker recreates the exposure signals by summing over legal subsets of distinct submitted keys, then applies the [independent network calculation](retain_check.md) to the saved live parameters. It reconstructs the writer masks and temporal decisions from the signs of the logits. It uses the supplied compiler to recover the exact graph serialization. Direct decisions use the commissioned shift and the test against the full empty-memory response. Choices are checked before reading grades. A separate simulation sums or overwrites just the writes reaching the terminal reader. It checks the fitted sign and all 399,360 final answers against the 3,120 graded programs. It additionally verifies recalibration of the early graph under the complete actual evidence.

## Scope of the diagnostic

The [receipt](late_check.json) records 144 unchanged, reversed or shifted control histories. These used direct dispatch throughout and gave perfect predictions. The remaining 96 histories are repeated development comparisons on the same 16 paired groups and 128 test words per device.

| First error of the 16 program | Histories | Early | Frozen refit | Rebuild 24 | Rebuild 32 | Replay | Zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Through 16 | 14 | 834 | 834 | 901 | 940 | 836 | 834 |
| 17 to 24 | 82 | 5,218 | 5,218 | 5,480 | 5,770 | 5,226 | 5,218 |
| All structural | 96 | 6,052 | 6,052 | 6,381 | 6,710 | 6,062 | 6,052 |

No structural first error arose at 25 to 32 or remained unseen. Cohorts use the commissioned sign. They do not affect any choice. The 32 rebuild improved the goal count in all 96 histories compared with the earlier choice. No gain arose from recalibrating that unchanged graph. The replay and zero controls use the original late lengths, and zero retains the later action choices. These can contain information from adaptive acquisition. Against the early choice, zero changed the signals in 96 structural records, four graph hashes and zero sampled prediction vectors. Repeated early requests changed 14 graphs and seven prediction vectors. Equal predictions on the finite test sample need not imply equal programs.

Of 768 individual structural replacements, 448 changed the returned rating. All changed the link scores and 646 changed the temporal scores. There were 372 different graph hashes, 296 different prediction vectors and 235 changed hit counts, including 83 increases and 152 decreases relative to the original 32 decision. With no rating change, 29 graphs and 24 prediction vectors still changed. Downstream purchases were held fixed, so this isolates sensitivity to an edited history without rerunning acquisition. It establishes neither online search savings nor improvement on new devices.

Run from the evidence directory using the local live checkpoint. The full replay took about 24 CPU seconds on one thread. The original timing fields are range checked only.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m unittest prefill.review.test_late_check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m prefill.review.late_check prefill/.cache | cmp - prefill/review/late_check.json
```
