# Audit of paid path returns and inspection policies

The reader reconstructed all 8,800 practice examples, 44,000 options (including the common follow-up) and 88,000 occupied branch grids. All proposed starts were already anchored at a measured site. Each new half-line added 11 or 12 sites relative to the starting prefix. The cut moved back from 26 to 25 on 372 training examples and 41 held examples.

## Returns

This readback uses the previously checked paid arrays, the live 10,000-example checkpoints and the recorded calibration thresholds. It checks their identities against the practice and value receipts. It builds each branch from the union of actual visited sites, checks the independent Edge path composition and uses the earlier functional convolution reader. All occupancy commitments, quantized forecasts, measured pair counts and branch hit counts matched. Integer sums over periodic squares reconstruct the 36 descriptors within 1.12e−15 of the retained float32 values.

Each bundle of ten views uses zero new physical actions. The underlying 8,800 investigations cost 4,224,000 actions already counted in the practice histories. Thirteen conditional orders **per installation** would cost 195 actions after restoring the common prefix independently for every view. This amounts to 1,716,000 action equivalents over training plus held practice. The 13 comprise four single orders, four two-order branches and the fifth order alone. Five distinct interventions suffice because replies on reset do not depend on previous orders.

The score uses every eligible unordered comparison at 18 specified offsets once, with a fixed denominator per installation. Each one-order utility subtracts the initial accuracy and .001. Each two-order utility subtracts the initial accuracy and .002. Subtracting the fifth-order-only return gives the first intervention's incremental value with that follow-up present. This changes the level and leaves all within-installation choices and contrasts unchanged. The four options have equal price. The policy receives neither a separate description of the fifth order nor its response.

A post hoc phase reversal keeps descriptors unchanged. It flips a comparison if exactly one endpoint is pinned and the other has score zero, since a zero is evaluated as nonpositive. This affects 427,245 comparisons on the held block across all ten views and changes 100 of 800 first-step and 87 of 800 two-step hindsight argmax choices. The sign convention is a source of target variation that the predictor cannot see. These counts use first index for ties. They describe the scoring target, separate from the learned choices.

## Policy

The functional replay uses the archived float32 features after checking them as above. It reconstructs both price-adjusted targets and checks them against integer difference arithmetic. The credit control rotates two-order returns by one **offer** within the same installation. The blind learner uses only the 12 observation-independent columns. Independent tensor initialization, two linear maps, the centered and raw residual losses, autograd, explicit clipping and manual Adam updates reproduce all 32 fits (7,680 updates, 380 clips). All five logged points per fit, parameters, exported forecasts, 3,200 held choices, regrets and statistics agreed. Forming the raw residual loss before the centered term matters for bitwise float32 adjoint accumulation.

The held policy block is the eleventh block of each history. It was already used by the frozen spatial learner and distance calibration. Each history trained its policy on its first ten blocks. The descriptive two-order means on those 800 held rows are .028395 for short, .027498 for delayed, .027474 for blind and .023679 for shifted credit. Uniform choice averages .024090. The best observed two-order choice averages .034954. Delayed beats shifted credit in all eight histories and blind in three. It trails short in all eight histories. Delayed and short agree on 587 of 800 decisions. No independent claim about deployment or genuine delayed acquisition follows.

## Reproduction

From the evidence directory, use the project environment and the same numerical backends. The first command needs the local paid arrays and frozen weights in `work/.cache/survey/learn`. The second uses only the released archives.

```sh
export PYTHONPATH=work/.cache/survey-deps:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m survey.review.returns_read | cmp - survey/review/returns_read.json
python -m survey.review.policy_read | cmp - survey/review/policy_read.json
python -m unittest survey.review.test_returns_read
```

The readback shares numerical primitives, including PyTorch CPU kernels, with the original implementation. It uses the earlier independent practice and tensor readers. It does not authenticate elapsed times, repeat acquisition, re-fit the spatial model or use the live schedules. The held rows are paired within eight prior histories.
