# Independent readback of single-order practice

## Findings

All 8,512 histories, split commitments and per-episode meter sums matched. Each of the eight training histories includes 1,000 installations for practice and another 64 for validation. Their worlds, words and sensor errors use distinct seeds. The 100-example dose uses the first 100 training installations within each history. The full panel paid for 272,384 words including 19 within-device repeats. This is 2,996,224 actions, 2,451,456 field choices and 2,179,072 displayed bits. The orientation estimate was wrong on one training installation. The audit retained its displayed targets. Validation had no orientation errors.

Each comparison target concerns the first challenger against the reset incumbent. In the two final probes the intervening zeros leave the incumbent fixed and give the next nonzero challenger a comparison against idle. Without appeal the initial pair winner remains undefeated. With appeal every alternating challenger at the last three nonzero positions displaces its predecessor. These facts justify the probes, but all learning targets use only paid displays corrected by the opening estimate. The six corrected temporal bits enter as their average, which gives the same binary cross entropy as six equal-weight observations with a common prediction.

The reader checked all 34,048 prefix feature tensors against the implementation. The independent recurrence retains a provisional incumbent index, updates it from the measured outcome, and distinguishes comparisons involving a different predecessor. Only prefixes of length 4, 8, 12 or 16 contribute to training inputs. The validation uses 16. Changing a later word or outcome alters the relevant target while leaving earlier evidence unchanged.

**Control qualification.** The whole outcome block and comparison identities are permuted together. The draw has nine fixed points in 8,000 training episodes, so 99.8875% of blocks change owner. The same assignment is reused in each epoch. `council_model_check.json` records the exact positions. The short dose gives 384 logged optimizer steps over eight histories, and both full-dose procedures give 3,072 each. Their orders and input lengths agree.

| Frozen state | Duel loss | Route loss | Joint loss |
|---|---:|---:|---:|
| Initial | 0.699553 | 0.688625 | 0.837278 |
| 100 episodes | 0.456369 | 0.361524 | 0.528674 |
| 1,000 episodes | 0.438878 | 0.314878 | 0.501854 |
| Permuted | 0.695254 | 0.702670 | 0.835788 |

These are mean validation losses over the eight histories with the joint loss equal to duel plus 0.20 times route. The 512 validation installations are reused across four frozen variants. They address held single-order prediction only. No result on majority arbitration, transfer or a cold rival follows from this comparison.

## Numerical checks and scope

The NumPy implementation evaluates directed counts, the two attention heads, three recurrent steps, antisymmetric margins, policy pooling and the sensor-floor objective in double precision. Its explicit reverse pass includes both opponent roles, attention normalization, all gate paths and the policy maximum with tie splitting. It has no dependency on the production network. Across 32 frozen models with 5,044 parameters each, maximum deviations from the float32 implementation were below 1.50e-6 for raw logits, 1.01e-7 for losses and 3.61e-8 for validation gradients. Central differences along a random unit direction per snapshot agreed within 8.09e-12. Active slot permutations preserving idle changed the transferred comparisons and route logit by at most 1.78e-15 after matching roles.

For a byte check, the reference side reuses PyTorch and the submitted `council.network` implementation and matched every full raw validation digest. PyTorch generators reproduce the initial weights and logged permutations. Source inspection and recorded orders support the intended split. No optimizer was run. Intermediate weights, Adam updates and per-epoch training means were not independently reconstructed. The unit cache confirmed the recorded charges and individual training files during review. Replaying published aggregates cannot independently time the original execution. No conventional solver is checked here.

## Commands

Run from the evidence root using NumPy and CPU PyTorch. The three reader commands produce `practice_read.json`, `council_model_check.json` and `council_direction.json`. For local unit and timing comparisons, append `--cache work/.cache/council` to either of the first two readers when those local files are available.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest council.review.test_council_practice
python -B -m council.review.practice_read
python -B -m council.review.council_model_check
python -B -m council.review.council_direction
```
