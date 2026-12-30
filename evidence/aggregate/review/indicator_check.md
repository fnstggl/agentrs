# Aggregate-panel execution, calibration and information limits

All 16 groups admit short witnesses against prediction from the current
switches alone under the supplied linear calibration. For select the
obstruction is an interaction. For store even a nonlinear decoder of only
the final mask loses information. The following bounds average over
these fixed systems and uniform independent eight-mask inputs.

| Law and allowed predictor | Accuracy upper bound |
|---|---:|
| Select, sum-eight linear on current flags | 68.7012% |
| Select, free affine on current flags | 69.2917% |
| Store, sum-eight linear on current flags | 30.5265% |
| Store, any function of current flags | 50.6680% |

## Certificates

Undo the opening polarity throughout. Complementary final masks give
linear scores summing to eight when the weights sum to eight. Clipping
preserves this relation. Rounding halfway upward leaves the sum eight
or nine. In select, 20,512 of 32,768 disjoint complement pairs violate
that necessary condition. Each violation costs at least one hit. The
distance of the true sum to the nearest permitted sum also bounds the
sum of absolute errors below, giving at least 0.5787 per word. In group
zero, four repetitions of mask 1078 give one, while four repetitions
of 3017 give two. The two masks are complementary.

Even a free affine function has a common pre-clipping sum C across
all complementary pairs. For an observed integer k the required score
lies in [k − 0.5, k + 0.5), unbounded below for zero or above for eight.
Add the two intervals for each pair. Their finite endpoints are integers,
so checking integer C suffices to maximize simultaneous coverage. This
leaves 20,125 incompatible pairs. These are bounds for mathematical
half-up rounding. The conclusion depends on the sampled panels. Reversing
the two data switches of a selector and including both devices can
cancel the interaction, as a separate fixture demonstrates.

For store, masks (0, 0, 0, 1101) and (4095, 0, 0, 1101) in group zero
give zero and seven. For exact conditional counts, tabulate the write
mask and new bits for all 4,096 commands. Propagate an integer histogram
of eight memory bits for seven independent steps. A write preserves
only bits outside its write mask. Check the total at each step against
4,096 raised to that step. For a fixed last mask, the newly written
contribution is fixed and the remaining contribution counts prior bits
under the visible unwritten positions. Give each final mask its modal
response for the best current-only score. For the linear bound give each
complement pair its own best two responses summing to eight or nine.
Both bounds use denominator 4,096^8 per panel. The exact integer ratios
are in the result file. For each device, the probability it has been
written is 1 − 2^−8. Its latest written bit and current reveal flag
are independent fair bits given the write history. Thus the panel's
mean count is 255/128. The normalized raw linear response has mean
at least four. This forces mean absolute error at least 257/128.

The fixed 256-word assessment samples also have direct obstructions.
Group final masks into pairs with the same coordinate-wise sum, identified
by bitwise intersection and union. Two pairs with disjoint response-sum
intervals force an error on at least one of those four words. Greedily
pack disjoint witnesses in each group. For select the 4,096 words give
667 disjoint rectangles, 510 with a strict interval gap. For store
there are 69 disjoint equal-mask collisions followed by 628 disjoint
rectangles, 480 with a strict gap. Every group has a strict witness in
each law. Each store group also has at least one direct history collision.
The results record the first zero-based witness indices and a commitment
to all witnesses in each group. The uniform bounds in the table are
expectations. These finite certificates apply to the actual sampled words.

## What a late refit can change

The exact eight-device graph matches every normalized count at unit
weights. This attains zero residual and zero penalty. The unique optimum
remains fixed at either budget. For a misspecified graph the opposite
changes can happen together. Sense only flags zero and one of the known
installation. After the opening and 14 zero runs the two weights are
(4,4). Add 16 runs ending in mask one. The weights become (4/3,20/3).
Novel eight-step words ending in 257 and 29 have true counts one and
four and the same observed features. Both predictions move from four
to one, gaining one correct answer and losing another.

For a separate unprivileged control fix 30 uniform four-mask words using
the string seed `indicator review/{group}`, after the two opening words.
Refit the unchanged 12-flag graph and the first-eight-flags graph from
zero on each prefix. No buyer or learned code is called. The control
uses the public port. Reference execution and structural certificates
are separate evaluator-side diagnostics.

| Raw 12 flags, each out of 4,096 | 16 | 32 | Newly correct | Newly wrong |
|---|---:|---:|---:|---:|
| Plain replacement | 2,689 | 3,967 | 1,278 | 0 |
| Select | 1,315 | 1,371 | 587 | 531 |
| Store | 490 | 520 | 374 | 344 |

Eight select groups and seven store groups declined after refit. The
output includes the unchanged installation and inverted sentinel
controls, absolute-error sums and alternative fixed-graph fits.

## Replay scope

Independently reconstructed device draws, inputs, forward evolution
and canonical graph bytes. Compared the shared D01 interpreter and
batch implementation to direct packed-bit trajectories. The check
covers every final mask after a cleared prefix and, for the store
graphs, a fully written prefix. The checked circuits have one
independent register per store term. All 20,480 reference assessment
words matched at both cutoffs.

Eliminating the last weight leaves a matrix D of feature differences
against the last column x. The exact normal equations have matrix
DᵀD + I + 11ᵀ and right side Dᵀ(y − 8x) + 8·1. Integer elimination
and rational back substitution matched all 480 program fits within
1e−10, with no differences on rounded assessments. The implementation
uses ten-place stabilization before half-up rounding. Values extremely
close to a boundary can differ from ideal rounding in general.

The check used 2,560 local port calls, 122,880 switch settings and
10,240 steps. Timed once at about 29 CPU seconds including diagnostics.
Repeated controls are shared mechanisms. No new application or
training claim follows. From the evidence directory run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest aggregate.review.test_indicator_check
python -m aggregate.review.indicator_check | cmp - aggregate/review/indicator_check.json
```
