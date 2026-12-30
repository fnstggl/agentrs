# Replay of unsigned importance training

From the evidence root, use the same CPU PyTorch and NumPy builds as the original run.

```sh
PYTHONPATH=. python -B matchup/review/verify_prior.py
PYTHONPATH=. python -B matchup/review/test_prior.py
```

The reader uses the earlier independent practice reader. It verifies the local 10,000-environment source checkpoint against its archived hash before loading the true arm. If absent, it reconstructs that history in memory. Add `--local` to compare the new checkpoint files, sidecars and optimizer tensors too.

## Scope

The reader reconstructs the related programs and schedules from seeds, then calculates the ordinal replies and all unsigned descriptors. It independently implements the conditional fit, objective, paired update loop and checkpoint restoration with shared PyTorch layers and optimizer primitives. The original review used independently replayed source states and two workers on disjoint histories, one thread each. It reconciled the staged results against the public archives and local bundles. The distributed command runs sequentially.

Every donor contributes 16 observations. The second episode uses inverted polarity. Its equal first comparison calibrates the orientation of the seven remaining balanced comparisons. The conditional fit regresses on their signed feature differences with a unit target. The next 96 comparisons supply future win signs. Rotation moves the complete second design, future feature differences, nominal margins and signs together by one episode while retaining the donor. Both arms share the same data purchases. The earlier source training is separate.

All eight histories matched through 10,000 pairs each. The 80,000 pairs used 9,600,000 paid decisions and 4,000 shared batches. All 8,000 losses and gradient norms, 24 checkpoint digests and 48 local model and optimizer states matched. For the first practice batch of each history at final weights, all 57,376 scalar gradient entries across both arms agreed with a separate 84-coordinate primal ridge fit in double precision. The training implementation solves a seven-row dual system. The five tests also exercise reply perturbations, complete rotation, malformed counts, checkpoint corruption and a two-batch comparison of uninterrupted and resumed training.

## Interpretation

The source is frozen. The new loss uses only measured comparisons. It does benefit from the designed dependence between paired instances. Of 216,476 independently resampled signs, 107,554 coincided. All signs matched on 10,327 nonempty pairs. After rotation 9,824 pairs shared at least one unsigned term. The complete unsigned sets still matched on 748 pairs, of which 739 were empty.

The training fit is differentiable ridge regression. Its learned positive feature weights have no guarantee of being calibrated probabilities of membership. The replay covers training only. It uses no held recipient records and makes no claim about payload construction, recipient performance, process isolation, measured time or gate status.
