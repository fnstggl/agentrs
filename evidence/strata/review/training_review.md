# Replay of practice updates

The [replay](replay_training.py) independently generates the practice
stimuli, measurements, prior statistics and update schedule. It shares
the EventSplit class, the specified NumPy random generator, and PyTorch
autograd and AdamW with the experiment. It imports neither the training
runner nor its practice sampler. The reviewer also implemented the
earlier particle competitor. This check concerns single-band training
only and uses no particle solutions or held outcomes.

[All eight histories](training_replay.jsonl) matched on 4,000 paired
updates. The 24 local checkpoint records and their archived commitments
also matched. The two training arms shared 128,000 practice episodes
and 7,839,744 scalar readings. Pre-clipping norms exceeded one on six
matched and twelve rotated updates. The replay intervals used about
410 single-thread CPU seconds in this run, excluding imports and
initialization.

## Information available during practice

The simulator draws one path and mode per episode. The choice of
questions never branches on those values. They enter the examples
only through scalar replies. The 32 episodes in a batch
share the initial questions and the 56 target words. The paired control
cyclically moves all 56 target replies together by one episode. This
preserves their marginal distribution and pair structure. Its source
measurements and features remain unchanged.

Enumerating all 26,244 proposal strings retains the multiplicity of
clipped edge moves. The replay matches observations in both modes by
packing each reading into six bits. It reconstructs the static mean and
the matrix of recovery co-occurrences using only the initial count
replies and the supplied prior. The learner receives these two arrays.
The objective scores predictions on the 56 target words against their
scalar replies.

The prior supplies considerable knowledge. If B is the static mean and
L the recovery co-occurrence matrix, the exact conditional expectation
of each increment is B[current] minus L[previous,current], with zero
terms for blanks. Direct enumeration on four examples agrees within
0.000002 counts per word. The same initial responses can fit both modes
while producing different later counts. This is a test of compressing
conditional predictions into a small register under a supplied sensor
model.

## Checks and limits

The replay starts paired models from identical initial parameters and
runs continuously across the three checkpoint boundaries. It checks
every batch's commitments to stimuli, answers and features, support
sizes, query counts, losses and pre-clipping gradient norms. At steps
32, 160 and 500 it checks parameter fingerprints and the joint model
and optimizer commitment. With local checkpoints it compares the
tensors and optimizer state directly. Each output row covers one
history. Interval counts refer only to new steps since the preceding
checkpoint. The two clipping counts are norms above one, ordered as
matched then rotated feedback.

The [gradient check](check_gradients.py) spells out the gates, messages,
token lookup and losses in double precision at common initial weights.
It uses four examples from batches 0, 80 and 499 of history 0, with
rotated feedback for batch 80. [All 4,367 components](gradient_check.json) agreed to within
4.2 × 10⁻¹⁷. Site relabeling preserved predictions. A finite difference
checked a soft directional derivative. Hard-choice checks concern the
specified straight-through surrogate. Numerical agreement does not
establish that training improves held performance.

Run from the evidence directory with one CPU thread and the original
runtime. Exact float traces and checkpoint serialization can vary across
library versions. The default input is the compiled archives. Supply
`strata/.cache` as the first replay argument to use local checkpoints.
Optional following arguments select history numbers.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m strata.review.replay_training
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m strata.review.check_gradients
```
