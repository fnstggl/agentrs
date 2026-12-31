# Readback of gauge acquisition, display and arithmetic

## Recorded evidence

An independent implementation matched all 120 tapes, 3,840 purchases, 30,720 binary replies and 122,880 held states. Each schedule charged 12,800 actions including resets and requests. The three replay archives charged zero new actions. Every recorded acquisition met its cap.

The reader computes current-state odds from the predicted odds and the report likelihood. For change evidence it conditions the two possible transitions first, then propagates the old mean. It uses integer ratios and rounds half away from zero. It regenerated the paired uniforms and held words, kept the state at zero at each reset, and checked strict comparison against the display probability.

At each purchase the reader verifies the order, predictor and prior commitment **before** comparing the reply and checking the posterior commitment. Uniform uses the same seeded independent token stream across installations. Cycle makes the same choices regardless of responses while still recording conditional forecasts. Cycle examines connectors 0 through 5 twice and 6 and 7 once after the two openers through order 16. All three schedules covered all eight unknown gains at both budgets in these records. Shared uniforms across laws and schedules create pairing. Repeated choices receive fresh uniforms within a tape.

## Conditional inquiry

The one-connector restriction factors the likelihood given family and calibration. The reader maintains integer numerators over the common denominator 3200. Multiplying the sums of the local factors and weighting the six families by 2, 1, 1, 1, 1 and 4 gives the shared posterior after normalization. The last family puts all local mass on gain +4. Its two slope signs combine Keep and Invert. This mixture also accounts for the all-positive Rewire draw.

All state commitments matched a separate binary64 replay. The integer calculation confirmed each posterior and selected forecast within rounding tolerance. The checker recovered the 307,200 offered scores across Cycle and Info and each operational choice. Info had 340 menu decisions with multiple options within 1e−12 nats of the maximum. Of these, 33 differed from the first near-maximal option. This is a reproducibility sensitivity to numerical order.

A separate diagnostic enumerated all 256 joint reply patterns per offered question. Conditional on a fully specified local hypothesis, tick noise is independent. Marginalizing over hypotheses creates dependence. The sum of tick information was 467.100 nats on the 1,200 selected Info offers versus 277.669 nats of joint information. In 180 decisions the best joint option exceeded the selected one by more than 1e−10 nats. The sum of these local gaps across visits was about 1.0063 nats. This comparison keeps the observed histories fixed. It does not forecast results of running a different policy. The restricted menu also leaves untested mixed-connector orders. No future input was required to reconstruct any decision. Record consistency alone cannot authenticate physical chronology.

## What an exact display could separate

Two exact opening-probability vectors reveal the intercept and slope from the opposite first states ±26 and identify the rate from the second magnitude 26, 30 or 31. They cannot separate Filter from Flux. One more legal word suffices, at total price 30 actions.

```text
[1, 7, 9, 13, 17, 21, 25, 29]
```

Every connector is used once. The first state is ±13 or ±26. At those values and either dynamic rate the second token yields eight distinct results across the two formats of update and four gains. Every remaining current step distinguishes all four gains at every state. This proves distinctness of 327,680 prior programs and 1,966,080 calibrated probability functions, counting fully overlapping memoryless cases once. Actual displays only return bits. Every bit probability lies between .06 and .94, so no finite admissible binary transcript eliminates a prior hypothesis through likelihood zero.

## Post hoc collision bound

On both Cycle and Info, group 478107 had identical Filter and Flux inputs and replies through order 16. In each case all seven matched methods froze identical graphs across the twins. This is one paired group observed under two schedules. The raw held input words are also identical. With shared random choices and a common initial readout, the sum of absolute errors on each held position is at least the distance between the two true probabilities. The pair-average quality at 16 is at most 0.950858.

Even after two arbitrary independent affine refits, a common scalar output confines all prediction pairs to one affine line. In true-state coordinates, the two axes have the same conversion factor 34/3200. Normalize the larger absolute normal coefficient to one and allow either axis order. For each slope m in [−1,1] the sum of the absolute errors on both axes is at least the sum of |y−mx−c|. Its best c is a median. Between changes of ordering of the residuals this minimized sum is affine in m. Ordering only changes at ratios of differences of integer states. Testing reduced slopes with denominator at most 64 including the endpoints is therefore exhaustive. The minimum occurs at m=17/27 and c=22/27 in the reported order. This gives a frozen pair-average error of at least 2284409/53084160 and quality at most 0.956967. The bound permits unconstrained real-valued outputs along the line. It is specific to that pair, the common graph assumption and the recorded held words.

## Program and calibration checks

For all 1,800 emitted or privileged graph records the independent integer reader evaluated every state-token transition, compared with the direct law, checked resource accounting, then executed the resulting table over paid and held words. It verified all 2,760 grade records. Independent integer likelihood products gave the six posterior weights and affine calibration to rounding tolerance. A separate floating calculation recovered the exact prediction digests. Both integer and floating arithmetic gave zero exact point-probability matches. The evaluator accepts the proposed specifications as supplied and does not certify search optimality, timing, or a gate.

## Reproduction

Use the project environment in the evidence directory. Exact floating-point ordering assumes the same numerical backend.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m gauge.review.gauge_read | cmp - gauge/review/gauge_read.json
python -m gauge.review.gauge_pairs | cmp - gauge/review/gauge_pairs.json
python -m gauge.review.gauge_vm | cmp - gauge/review/gauge_vm.json
python -m unittest gauge.review.test_gauge_read
```
