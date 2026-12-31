# What is learned from paired recipient bills?

The reader independently generates the second practice stream, draws 16 sender orders and 15 recipient orders, and reconstructs eight possible questions and eight reversed validations per episode. It computes the prediction commitment before the first trial reply is generated. The controls start from identical weights. The shuffled arm permutes full 8 × 2 return arrays among the 25 episodes in each batch. Live and shuffled take identical features. The blind arm keeps the indicators for an earlier query, packet membership, any packet, and joint membership with an earlier query. It is blind to the recipient's reply features. It still has the donor packet, which is itself based on donor observations.

## Two related targets

A reset at duration four expires all tickets under both practice lifetimes. Four resets followed by short transfers to a second route therefore charge four or eight, regardless of route order. The trial and reverse validation agree in the absence of noise. Let A be the trial magnitude, B the validation magnitude and C the utility of predicting four minus that of predicting eight against B. A prior guess of eight gives inquiry reward C when A equals four and zero otherwise. A prior guess of four gives −C when A equals eight and zero otherwise. Thus a useful inquiry here means that changing one fixed prior prediction improves its validation score. This objective does not directly measure the downstream value of relearning a whole partition.

For a clean bill b, each measurement gives b with probability 72/80 and any other magnitude with probability 1/80. Conditional on b the trial and validation errors are independent of one another and the old guess. The reader integrates all 81 pairs to calculate expected rewards. An ideal guess still has a small negative inquiry reward on average because an occasional false trial can reverse it. The measured target is a difference of two scores, with a range from −1 to +1. It is not a calibrated probability of membership.

| Clean bill | Old guess | Count | Expected inquiry | Observed | Expected commitment | Observed |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 66,838 | −.01133 | −.01207 | .90625 | .90717 |
| 4 | 8 | 59,229 | .81563 | .81751 | .90625 | .90681 |
| 8 | 4 | 16,498 | .78188 | .78299 | −.86875 | −.87126 |
| 8 | 8 | 497,435 | −.01086 | −.01122 | −.86875 | −.86892 |

The reader uses clean balances for these strata only after verifying the prediction commitment. Among 640,000 options, 566,380 have exactly zero inquiry gain and 64,706 have positive inquiry gain. The other 8,914 have negative gain. The permutation moved 76,751 of 80,000 episode positions. Across the two target columns, 884,419 of 1,280,000 scalar entries were unchanged, including coincidences. Shuffling preserves many individual values even as their correspondence to observations changes.

## Exposure and timing

Exactly 40,175 pairs share a group by construction. A further 285 do so by chance. There are 24,053 withheld predicates. Of 55,947 nonempty packets, 2,836 reproduce the donor group at the anchor and 1,638 reproduce the recipient group. The same two roles always have opposite orientation. Magnitudes alone enter the link predictors.

Among 640,000 offered questions, 358,230 cover a route already tested in the eight isolation orders. This is legal repetition with fresh independent errors. Under each fixed size the expected repeat fraction is 8/(size−1), ranging from 8/11 to 8/19 in practice. A uniform option among 23 at deployment instead has probability 8/23. In practice the eight paid routes are sampled without a parity constraint, and the final four common orders follow the practice mixture. The transfer menu samples four slots of each parity and uses fixed last shapes. The two protocols share their anchors, timing cue and eight isolated pairs. Packets in practice use top individual prior scores against anchor zero. A transferred Guide predicate comes from selecting an entire partition. These differences limit extrapolation.

As an exploratory check, the reader selects the first maximum among the eight pre-return inquiry forecasts for each of the last 1,000 episodes per history. For every branch it then measures the actual common inquiry reward of that option. Uniform averages over all eight. This calculation uses data from continuing updates and evaluates short-term rewards only.

| Predictor | Mean forecast at pick | Measured return | Tied maxima out of 8,000 | Earlier tested pick |
|---|---:|---:|---:|---:|
| Live | .25043 | .27297 | 295 | 2,625 |
| Shuffled | .09316 | .19047 | 509 | 276 |
| Blind | .16987 | .16953 | 5,314 | 13 |
| Uniform | | .08782 | | |

## Checks and costs

The eight histories match all 3,200 batches from initialization, including paired data, packet withholding, stable tie ordering, three forecasts, validation replies, return stacks, squared losses, gradient digests, updated parameters and both optimizer moments at all 32 snapshots. They cover 3,760,000 orders and 97,760,000 moves. The three branches share the measurements and are charged together. Recorded initialization, prior loading, updates and checkpoint writes sum to 77.724 CPU seconds with peak RSS 323,120 KiB. The reader took 85.254 CPU seconds with peak RSS 324,824 KiB. Five focused tests passed. Times and peak memory vary across runs.

The reader uses the earlier independent `read_learn` order and expiry routines, its functional frozen relation pass, and the checkpoint loader from `read_guidance`. It constructs the new paired stream, incidence by sorted lag segments, forecast inputs, targets and update trajectory separately. It uses the same PyTorch CPU floating point primitives, gradient engine and initialization library. Exact matches establish that the paid data and saved practices suffice to reproduce the claimed sequence. The commitment precedes the trial draw in the reconstruction. A receipt written after processing cannot independently attest the original wall-clock order. No measurement from a deployment or recipient archive is needed. The reader uses previously saved local checkpoints and exports no trained tensors.

From the evidence directory, with original checkpoints available or an equivalent directory passed via `--prior`, run

```
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest fares.review.test_read_choice
python -B -m fares.review.read_choice
```
