# Reconstructing the delayed training signal

The [reader](retain_check.py) consumes the [verified practice records](options_check.md) and the six saved training logs. It regenerates the link features from only the slot count and early tapes, using the independent [earlier feature and message calculation](learn_check.py). The future two-writer order and requested key define the indices used in the objective. Stored predictions are reconstructed from the submitted values and the opening code. Each action earns one if its predicted final rating equals the purchased reply. No latent address, true model class or future answer is passed into the feature calculation.

For different writers the four inclusion choices multiply the two Bernoulli probabilities or their complements. A repeated writer has just one gate. It can deliver twice or deliver neither time. Both alternatives are crossed with Last and Total. On every step the reader checks normalization and exact zero weight on impossible assignments. The mean successful probability and the negative logarithm of that same probability supply the two terms of the joint objective. The predictive control retains the logarithmic term only.

The checker uses the same CPU PyTorch primitives for initialization, differentiable operations and reduction order. It does not call the production networks, training routine, batching, loss, clipping or optimizer. It reconstructs both Adam moments, updates and all saved snapshots from seed 17296350. It checks all five distinct trajectories against six ledgers, comparing the regenerated live state to both the main and parity records. This establishes agreement of the observed trajectories. The checker does not independently authenticate when the training process stopped or resumed.

A second calculation uses double precision, matrix products and explicit enumeration of all eight alternatives with complementary logits. It checks probabilities, loss and gradients before updates 1, 5, 50, 100 and 500 in each mode. The [tests](test_retain_check.py) cover the analytic derivative with one shared gate, independent gates, an impossible shifted reward and the blind input mask. The [receipt](retain_check.json) gives the largest absolute gradient difference for each trajectory. The measurements are conditional on this training history and evaluate implementation fidelity only.

Run from the evidence directory using the matching local checkpoints.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m unittest prefill.review.test_retain_check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m prefill.review.retain_check prefill/.cache | cmp - prefill/review/retain_check.json
```

## Findings

The replay matched all 3,000 logged steps, including every feature, chronological writer and reader index, reward digest, objective value, pre-clipping norm and resulting parameter fingerprint. All 24 snapshots, final model tensors and first and second moment arrays agreed. The largest difference in the 25 alternate gradient comparisons was below 3.89 × 10⁻¹⁶. No gradient exceeded the clipping threshold of two. This check took about 95 CPU seconds on one thread.

Of 160,000 measured returns, 81,016 changed when changing only the update rule for at least one legal gate assignment. All 160,000 had a reachable successful choice. In 100 cases all reachable choices succeeded. The rule can change the rating without changing match reward, so the contrast count is smaller than the number of different predicted ratings in the question audit.

Shuffling rolls the entire reward table by ten rows, preserving the recipient writer indices and repeat masks. The moved reward can then be supported exclusively on positions impossible for the recipient. This occurred on 678 questions, about 0.424%. Their match mass is identically zero. The clipped logarithm adds a constant and they give zero directional gradient. All 678 clamped terms in this condition were accounted for by this mechanism. Interpret this control as shifting returns with an occasional loss of legal support. The logarithm also reached its floor on seven live examples and five individual examples despite a legal correct action. The expected reward term still uses their unclipped probability. Blind and predictive never reached the floor.
