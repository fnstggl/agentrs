# Reconstruction of assignments from the learned inputs

The [checker](effects_check.py) starts from local checkpoint files, the dose and control definitions and the original paid records. It verifies the parameter signatures and the forecasts for both proposal matrices. It calls the supplied scoring network. The scores are inputs to a separate implementation of generation, legal repair, pricing and selection from the [cold review](proposals_check.md). The score pair is shared across the two update modes. The tie score remains the original local likelihood. A repeated identical prefix within an arm reuses its verified deterministic replay. Its stored forecast, choice and proposal receipt must still match.

The first pass completes all check and control nominations before the evaluator reads any deployment record. The second uses the same separate scalar calculation of all answers as the cold review. It includes the sign-only refit of each early decision and the separate terminal rebuild. For structural devices the checker also executes every cold-budget pool on the 128 existing goals, then computes the [exact conditional law](exact_goals.md) on that identical pool. Both are hindsight diagnostics. The exact average removes variation from the finite expressions. It does not remove uncertainty about new devices or the use of hidden truth in maximizing over candidates.

The [receipt](effects_check.json) reports data in group order by buyer, budget, arm and law. The first columns use the cold convention for counts. Every column beginning with `law_` gives an integer numerator over the recorded common denominator. The best tied pool includes only programs with the same minimum paid loss and highest local likelihood. The best paid pool omits that secondary constraint. The full pool includes rejected, replaced and repeated programs. Selection and survival are different, since the earliest quarter of each population is always refreshed.

The checker shares network inference, checkpoint weights, NumPy random draws and compilation. It does not replay optimizer updates, certify the learned scores themselves independently, or check the state surgery and calibration diagnostics. It takes paid inputs as given. The reviewer also designed the fixed and cluster buyers. Reproduction requires the recorded input records, grades and matching locally reproduced weight files.

```sh
OPENBLAS_NUM_THREADS=1 python -B -m unittest prefill.review.test_effects_check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m prefill.review.effects_check prefill/.cache | cmp - prefill/review/effects_check.json
```

## Results

All 3,360 decisions matched, including 1,344 structural pools. Repeating the deterministic search once per distinct arm and paid prefix required 1,260 replays. The selected deployments matched 645,120 recorded outputs, including frozen sign refits. The alternative pools contributed 396,361,728 additional simulated ratings. The complete reconstruction used about 174 CPU seconds. Both boundary fixtures passed, including the equivalence of supplied zero matrices to the random control.

Final ratings on Information for the two structural laws are out of 2,048 per cell. The percentage columns give the mean exact law accuracy of the selected graphs on these same 32 devices.

| Arm | Last 16 | Total 16 | Law 16 | Last 32 | Total 32 | Law 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 693 | 635 | 32.94% | 735 | 702 | 33.95% |
| Short | 709 | 676 | 33.82% | 751 | 737 | 35.04% |
| Mid | 770 | 692 | 35.89% | 962 | 955 | 45.77% |
| Live | 771 | 699 | 35.93% | 926 | 926 | 45.13% |
| Blind | 702 | 674 | 33.52% | 744 | 712 | 34.05% |
| Individual | 804 | 703 | 36.21% | 930 | 872 | 43.81% |
| Shuffled | 688 | 668 | 33.66% | 729 | 724 | 33.50% |

Mid and live each attained zero paid loss on all 192 structural fits across the three schedules. Individual achieved that on 67, the other network conditions on zero. The separate cold local decoder also fit every tape. On Information at 32, live law accuracy was 45.13% for the selected graph, 57.15% for the best exact tie, 57.57% for the best minimum-cost candidate and 58.77% for the entire pool. The apparent gain over the cold local decoder at this budget was below one percentage point. Live fell behind mid and both conventional prior searches on this task. The measured increase in the number of fitting programs alone cannot justify a claim of improved deployment.
