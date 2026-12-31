# Independent readback of revision one

From the evidence directory with numerical libraries limited to one thread, run

```sh
python -m unittest gauge.review.test_preserve_read
python -m gauge.review.preserve_read | cmp - gauge/review/preserve_read.json
python -m gauge.review.preserve_read archive | cmp - gauge/review/preserve_read.json
```

The first comparison reads local rank snapshots in `work/.cache/gauge/ranking` or an explicit directory argument. It verifies the network and normalization digests, independently initializes the untrained selector and executes the feedforward models with functional PyTorch operations. The archive path takes recorded rank score vectors as input. Both routes reproduced the same receipt. The untrained selector uses normalization from the trained two-horizon arm. The random choice reuses one pseudorandom draw per cap across installations with equal bank sizes.

## Coverage

The reader reuses the earlier independent review modules for tape and goal formats, trajectory and head arithmetic, first graph bindings and intervention definitions. It takes the original released coefficients as given. It does not call the proposal, ranking, compiler or grading pipeline. It independently evaluates the edits, half-away rounding, duplicate collapse, prefix state and feature commitments, selections, D01 operands, reset and sign conventions and every deadline. Selection recomputation uses only the corresponding prefix, prior release and frozen rank inputs. Inspection of the saved logs and the 40 Info replay seals agreed. This is a reproducibility check on artifacts. It cannot attest to clock readings or prove the history of access during execution. Practice training and source generation are separate reviews.

Across 120 buyer and installation combinations the 240 prefix decisions produced 17,280 candidates and 69,120 rank scores. The 3,120 releases and 4,680 deadline grades were within the recorded resource caps. The largest recorded single arm took 1.886 CPU seconds or less and peak usage was at most 332,048 KiB. Costs include the old inference, common bank, chosen ranker, release and applicable edit. The reader verifies sums, peak arithmetic and eligibility. It validates recorded execution and diagnostic cost fields separately. No withheld score changed a reconstructed choice.

All new graphs including history cuts use 14 instructions, one cell and 14,652 units. Equal input tables still occupy separate addresses. Checks cover all 65 prior output values and 36 tokens per graph. The 240 restorations recovered exact bytes and the shams reversed the internal sign while preserving all transitions and predictions. The original study's unequal history footprint remains a separate failure. Of 240 new interventions per type, history already had zero effect on bytes in 8, format in 5 and interaction in 138. A zero contrast there provides no evidence of independence.

## Limits of selection

The Info schedule has 5,040 coefficient-distinct alternatives summed within prefix, with 4,471 distinct paid output traces. For 12 of 80 format interventions the trace on the construction prefix did not change. Eleven of these did change held outputs. Empirical equality does not establish all-word equivalence.

The examiner independently checked 25,920 hypothetical scores using fresh calibration. The best choice at 16 and the best choice on that same bank under a 32-order refit had disjoint maximizers for 31 of 120 combinations. The receipt's last two mean columns give the per-deadline maximum and the maximum mean over both deadlines for a single choice. For a fresh 32-order build these coincide. These hindsight values use true probabilities and are limited to this finite bank. They provide no decision procedure for a new case.

On Info Flux at 16 the mean selected score was 0.87692, below the untouched program at 0.89055 and the likelihood selector at 0.91839. The mean bank maximum was 0.93549. Filter reached 0.91610 against 0.91025 untouched and 0.90442 likelihood. The learned ranker therefore left a substantial attainable gap on Flux under the same evidence. Summaries use eight matched histories per law and buyer. Wins and losses compare the two-horizon selector to each arm. The raw cases share histories, budgets and schedules. This internal diagnostic makes no independent gate claim.
