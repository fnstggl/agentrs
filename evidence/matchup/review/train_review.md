# Ordinal practice replay

Run from the evidence root using the original CPU PyTorch and NumPy builds. The public reader recreates all weights in memory. Add `--local` to compare the original 24 checkpoint bundles and sidecars when available.

```sh
PYTHONPATH=. python -B matchup/review/train_review.py
PYTHONPATH=. python -B matchup/review/test_train_review.py
```

## Replay

All eight histories matched through 10,000 environments. This covered 4,000 batches, 12,000 loss and gradient-norm pairs and 72 arm states across 24 checkpoints. The shared stream purchased 10,240,000 decisions. Of these, 9,072,000 entered the chosen prefixes or later objectives.

The reader independently rebuilds the laws, schedules, observations, objective, optimization loop and restart. It shares the PyTorch model and AdamW primitives. The six tests include a scalar simulator, rotation, blind deletion, AdamW moment equations, tampered fields and tied projection. The original review used two one-thread workers on disjoint histories, comparing staged outputs against the archives and local bundles. The public command checks each history sequentially. It compares practice hashes, losses, gradient norms, weight fingerprints and serialized checkpoint digests. The local check also compares every parameter and optimizer entry. History 0 reproduced every loss, norm and final checkpoint byte in a separate uninterrupted run through 1,000 environments across the 100 boundary.

Practice used all 168 signed primitives in the supplied dictionary. Changed practice rules have two through four terms with at most two handoffs. The six-term evaluation tests recombination. Unchanged and recoded rules occur in practice. After calibration by each episode's own tie, rotation moves future plans and signs together within the batch. Of 80,000 episodes, 737 retained an identical normalized rule, all empty. Another 5,106 shared at least one signed term. The blind network receives nominal answers. Its deployment still benefits from the common safeguard using true replies.

## Deployment checks on practice and constructed inputs

A separate double-precision GRU calculation checks all three estimates and scales. Direct augmented normal equations check every legal pair or singleton at each search step, including refits of earlier terms. Checks cover the dense, stopped, shuffled, cut, sham and restored variants. In all 16 informative practice prefixes, changing a reply or removing feedback changed final estimates. Under one team permutation per history all 16 rolling vectors remapped exactly. A dense coefficient at column 22 rounded to 4,184 before renaming and 4,183 afterward in history 6 at 16, with maximum pre-rounding change below 6e−8.

**Symmetric forecasts can lead to asymmetric sparse actions.** In history 0 give the 10,000-environment model an empty tie and then `[255,0,0,0,0]` losing to `[15,240,0,0,0]`. Simultaneous negative links from teams 0 and 1 to team 4 explain both answers. Swapping 0 and 1 preserves the inputs and all three estimates. The sparse projection keeps (0,4) at −2,531 of 16,384 and drops (1,4). Compare four shifts of mask 17 followed by six empty shifts against four of 1, four of 16 and two empty shifts. D01 selects B, then A after the swap. The dense score retains the same decision.

Repeating the second observation 15 times for 16 total rows, six within-crew transpositions per model changed 46 of 48 sparse bindings and 4,085 of 49,152 decisions on a fixed 1,024-pair synthetic stream. Dense bindings and decisions remained unchanged. This diagnostic does not estimate tie frequency on held cases.

No held outcomes or registers entered the review. Historical isolation, timing, memory, held grades and gate decisions are outside scope. The trajectory digest excludes timing and memory. Byte equality depends on the numerical and serialization builds.
