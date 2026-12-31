# Payment and decision readback

This check uses the published frozen exception forecasts and regression coefficients. It does not refit the regressions or assess transfer from practice. The reader rebuilds the manual opening orientation, six evidence channels, and prior using the existing separate `synth_ballots.forward` reader. It uses PyTorch's binary32 GRU and linear operations to retain comparable rounding. The value modules and production network are not called.

For each discretionary purchase the reader constructs all six menu positions with an independent draw procedure and computes the predicted marginal on each of eight frames. Two leader distributions propagate separately, one per persistent policy, with the mixture taken only at readout. A small exact rational test enumerates the branches for words containing idle, repeated and intervening roles. It checks both policy extremes and an interior mixture. Blind has no forecast. It receives only preceding words and frozen geometry coefficients. Zero receives the trained forecaster, so only its menu **index** is response independent.

Feature bytes, display forecasts, mode, all six utilities, chosen index, submitted word, coefficient and network hashes and pre-answer commitments must agree exactly. The candidate index uses the first maximum, except for the seeded random buyer. The reader then checks all sensor replies and charges using the earlier pilot reconstruction. Matching a commitment confirms reproducibility of the logged contents. It cannot authenticate a wall-clock ordering. The independent calculation takes no later response.

The reset check reconstructs the entire Two log on the stored answers. Withheld uses just the two opening responses in the network, retaining actual elapsed length and word exposure. Exchange takes post-opening responses from the next cyclic group in the same case while keeping the original words. Repeat alternates the opening observations on the actual words. These sensitivity comparisons fix each visible prefix. They do not measure alternate host answers or scores on changed histories.

## Results

All 320 histories matched. The replay reconstructed 9,600 discretionary decisions and 403,200 marginal display forecasts. All 10,240 purchased words, including 640 openings, accounted for 112,640 primitive actions. No acquisition exceeded the reported CPU or memory limits. Peak charges were 0.372 CPU seconds rounded up and 330,348 KiB. Setup attempts and diagnostic replays are separate in the receipt. Clocks were inspected as recorded.

The 40 reset commitments and all 3,600 substitutions matched. Each row below counts changes from the actual Two purchase. The early column includes the first discretionary choice, for which there are no intervening replies to alter.

| Control | Changed menus, first 560 | Changed words, first 560 | Changed menus, last 640 | Changed words, last 640 |
|---|---:|---:|---:|---:|
| Withheld | 520 | 347 | 640 | 543 |
| Exchanged | 519 | 362 | 640 | 526 |
| Repeated | 514 | 375 | 640 | 528 |

All eight Exposure schedules were identical across the five cases within each group. The coefficients can vary by practice history. All 40 Zero schedules were distinct despite the same random indices. Excluding Zero, 105 decisions tied for the top utility. The first maximum rule matched throughout.

## Numerical sensitivity

A separate unregistered diagnostic replaces the NumPy row sum for strength by `math.fsum` over the same 24 probabilities, then recomputes menu, features and choice. Of 8,400 decisions with a forecaster, 1,359 included an exact strength tie in the nine sampled roles. In 23 decisions a pair with an originally nonzero difference tied under the alternative sum. The menu changed at 19 decisions. No chosen index changed, yet two selected words changed, both in One at group 375501. In Invert after four purchases, unseen roles 9 and 16 scored 0.5036109377528559 and role 13 scored 0.5036109377528558. All three tied at the latter value under the alternative, preserving sample order 9, 16, 13. In Appeal after five purchases, unseen roles 6 and 7 returned to sample order 7, 6. Two had two changed menus and no changed purchases. These are fixed-prefix comparisons. Subsequent observations on different words are unknown.

## Reproduction

From the evidence directory, run the following on one CPU thread with the published pilot and synthesis readers available. The full replay took about 61 CPU seconds. Exact event bytes depend on floating point kernels and reduction order.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest council.review.test_value_actions
python -B -m council.review.value_action_check
```

The latter command emits `value_action_check.json`. Optional policy names limit replay to those methods. Four tests check explicit latent paths, blind isolation, stable ties and corrupt commitments.
