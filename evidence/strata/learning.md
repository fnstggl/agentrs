# Predicted transitions survive compression better with a conventional fit

The learned event register changes behavior on recovery and improves over
a static counter. It still loses to conventional projection on the same
bank of plausible materials. Keep the latter, the dense mean and the
physical solvers. This first change to the learner fails on the exposed
[development panel](plan.md).

## Active buyer on the original eight groups

Exact uniform readings per 4,096. The deployed 16 graph gives the same
values when read out on 32. The right pair instead allows every model
a new fit. Complete independent results on both streams for every buyer
are in [the original summary](learning.json) and [localization](isolation.json).

| Projection | Dose 16 | Recovery 16 | Dose rebuilt 32 | Recovery rebuilt 32 |
|---|---:|---:|---:|---:|
| Initial |789|367|1024|370|
| Step 32 |2603|126|2560|122|
| Step 160 |2888|2388|3128|2382|
| Step 500 |3445|2045|3808|2540|
| Rotated outcomes |21|415|21|352|
| Static or register cut |3542|20|4096|17|
| Random split |3542|662|4096|692|
| Remove all lag inputs |3445|21|3808|18|
| Cluster |3542|3469|4096|3952|
| Dense transition mean |3542|3466|4096|3952|
| Physical posterior particles |3428|3214|4096|3952|
| Full inversion |3308|3588|4096|3988|
| Refit learned assignments |3542|3142|4096|3975|
| Two-state threshold fit |3542|3297|4096|3960|
| Diagonal input alone |3445|57|3808|54|
| Conditional independence |3445|2045|3808|2540|
| Add inert symbols |3445|1145|3808|1056|

On the three-pass scans at 16, step 500 gets 3,448 dose and 1,641
recovery, against 3,516 and 3,463 for clustering. Scores use the last
checkpoint without selecting a favorable stop. Control laws retain the
original program. Zero observed harm here cannot certify safety. The
eight groups are the independent units. The simultaneous screens on
696 contrasts are too wide for superiority. For example, the live
minus clustered recovery point difference is −34.77 percentage points
at the lock, with bounds covering the full range.

## What failed

1. The [intervention](induction.md) learned to use the prior event.
   Cutting the write preserved isolated hits, changed every recovery
   fit and removed 2,025 active recovery hits at 16. A consistent
   state relabeling and reversal restored predictions and then bytes.
   The [independent reader](review/deployed.md) verified these facts.
   The supplied second moment already reveals the correct sensor mode
   in every changed fit. This experiment cannot credit the learner
   with inventing the law.
2. Holding the learned event assignment fixed and fitting projections
   recovers 1,097 of the 1,424 active recovery hits lost to clustering
   at 16. The assignments still matter. A single threshold without
   training beats the learned assignment after the same refit. On
   dose the true predicted suppression is zero. Projecting it correctly
   removes the damage from a spurious state. Identical fitted rows can
   then collapse under canonical serialization.
3. The [input tests](isolation.md) are post hoc. Changing off-diagonals
   to independence changes 13 of 48 recovery prediction vectors across
   buyers and caps, with only 24 additional correct responses in total.
   Dropping them nearly destroys the benefit. Even when physical
   distinctions are unchanged, inert padding changes all 48 recovery
   vectors and 33 induced partitions. All permutations tested and full
   duplication leave every local increment unchanged. The message
   means depend on event density. Valid padding therefore requires an
   explicit mask if this network is ever used again.
4. Even perfect use of both moments yields a conditional mean. The
   [same-input example](review/deployed.md) demonstrates a different
   best exact-count action under a perturbed feasible distribution.
   This is a limitation of the representation for general beliefs.
   It neither quantifies observed errors nor shows that the exact
   posterior is ambiguous under one fixed prior.

## Reproduction and work

Practice used 128,000 episodes and 7,839,744 scalar responses, with
4,000 optimizer steps on each of the two arms, 600.90 CPU seconds
combined. Peak recorded training or compilation process 351,284 KiB.
Compilation and testing used 223.07 CPU seconds, including 105.25
to reconstruct the banks. The 4,320 grade entries cover 59,523,072
interpreter frames including both streams. Missing complete-support
diagnostics have zero quality and are separately marked. Localization
used a further 92.51 CPU seconds on saved banks, 4,032 entries and
44,728,320 frames. Acquisition and original individual solvers are
[billed separately](feasibility.md). Design, warmup, archiving and
independent checks are extra. No total efficiency claim.

From evidence with single-threaded numerical libraries, use the archived
outputs directly. The [practice replay](review/training_review.md) also
regenerates independent stimuli, support and optimizer steps from scratch.

```sh
sha256sum -c strata/compiled.sha256
sha256sum -c strata/ablate.sha256
python -m strata.learning | cmp - strata/learning.json
python -m strata.isolation summary | cmp - strata/isolation.json
python -B strata/review/deployed.py | cmp - strata/review/deployed.json
python -m strata.review.check_gradients | cmp - strata/review/gradient_check.json
python -m strata.review.replay_training | cmp - strata/review/training_replay.jsonl
```

For a new timed run, preserve the prior pilot inputs and retained banks
and use a separate checkout with empty scratch and no compilation or
localization outputs. Build the [particle library](pooled.md) first.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m strata.teach 0 1 2 3 4 5 6 7
python -m strata.distill 0 1 2 3 4 5 6 7
python -m strata.distill archive
python -m strata.isolation 0 1 2 3 4 5 6 7
python -m strata.isolation archive
```

The [early information deficit](conditional.md) still applies even with
perfect computation of both moments. Next change the experiments before
the lock. Test a learned conditional value for coding a question against
direct entropy synthesis, keeping the same inference and all late fits.
No promotion on this proxy.
