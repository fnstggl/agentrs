# Interference probes and a conditional finite solver

This independent conventional challenge was designed from the public
law family on synthetic fixtures. It uses only the submitted traces
and scalar replies. The file exports `probe(ask)` and `fit(x,y)`.
The discrete solver covers its own prefixes and the anchor coverage
design, where every post-commissioning word uses at most one other
channel. Other disjoint pairs can be handled under the same commissioning
schedule. Overlapping groups outside this factorization are unsupported.

## Measurements

Write H for channel zero, oriented internally to be positive. Negating
every weight together leaves every answer invariant. In addition to
the empty and singleton runs, issue five repeats of the two-pulse
patterns [0,16] and [0,48]. In uncalibrated squared units the returns
are multiples of H².

| Law | [0,16] repeated | [0,48] repeated |
|---|---:|---:|
| Static | 10 | 10 |
| Follow | 37 | 2 |
| Bridge | 10 | 37 |

The coverage design's fourth word, one 0 then nine 48s, has the same
return. The buyer compares bounded-offset profiles on a scale grid
with the family prior, using the sign of the empty reading. A wrong
family selection remains possible with noise. In the static branch
it measures individual repeated channels and retains all 16 rotations
as candidates. Changed laws use the following schedule.

* First obtain H² + 9(H + I)² separately for channels 1 through 9.
  Follow alternates the anchor and a reversed I on one track. Bridge
  writes the anchor once and repeats reversed I on the opposite track.
* The last three probes up to 16 each cover a disjoint pair of the six
  remaining channels. Their return is H² + 6(H + I)² + 3(H + J)².
  Three more measurements isolate the J terms.
* Given those 19 responses, rank all 15 channels by conditional variance.
  For the first 13 take a self-power reading equal to 37 I² by using
  the corresponding repeated pattern above. The full schedule spends
  365 actions, including 64 resets and terminal requests. The real
  prefix costs 173 actions.

Given H, offset and scale, the remaining uncertainty factors into
independent single channels or pairs. Sum over all 50 signed values
per singleton or 2,500 per pair. Orient the measured responses first.
For the changed laws, use 250 midpoint scales, 25 anchor magnitudes and
39 offset bins of width 0.02 near the conditional offset optimum.
Discard out-of-range offsets and cells more than 36 log units below the
best commissioning fit. Integrate one-channel terms before compressing
to at most 2,048 weighted cells by stratification of tempered mass,
with importance correction. Reweight the conditional joint tables by
the paired likelihoods, and retain both conditional first and second
moments. The display grid, truncation, hard family decision and
stratification approximate the posterior. The report charges tables
before pruning or deduplication. No claim of an exact posterior follows.

## One deployed program

Use posterior mean offset and M = E[scale × W Wᵀ / 1024] as the
reference for squared error. For each candidate integer vector fit
the prescribed affine head on the actual evidence, giving offset
error d and fitted matrix minus M equal to C. Denote mean and variance
of its diagonal by T and V. Given a future track sequence with n pulses,
m predecessor edges and kᵢ children per pulse, the exact expected squared
difference to the reference over independent uniform channel indices
and polarities is

    (d + (n+m)T)² + V sum_i (1+kᵢ)² + 4m sum_ij Cᵢⱼ² / 256.

Each diagonal term has weight 1+kᵢ. Independent polarities cancel
all products between distinct edges, since two different directed
predecessor edges cannot share both endpoints. The track-only moments
are computed analytically. Follow misses one predecessor if all tracks
are equal and two otherwise. It has at most one child per pulse.
Bridge misses the initial same-track run. A pulse has at least j
children exactly when the following j events use the opposite track,
with probability 2⁻ʲ where those positions exist. The tests verify
all moments by track enumeration for lengths 12 through 16.

The posterior variance of the target adds a constant to mean squared
error. Local coordinate descent therefore targets this exact surrogate
under the retained moments. It explores all integers −32 through 32
per coordinate, at most six passes from each of five proposed starts,
including rounded means and dominant-axis projections. This optimizes
neither the exact hit probability nor the global integer minimum.
Only one vector and law emerge. No goal or response table is used.

## A real indistinguishability limit

Take H=9 and all other channels −8. Every measured leaf in the first
19 purchases contributes through (H + I)². Only 13 leaves can receive a
self-power test. On any path selecting the correct changed law, replacing
an untested −8 by −10 leaves the whole measured history invariant under
the same noise. Some leaf is skipped on a positive-probability set of
noise paths because at least two are skipped on each such path. A legal
16-event alternating self-power goal on that leaf differs by
61 × (100 − 64) / 1024 ≈ 2.145 at unit scale. This exceeds twice the
0.75 tolerance throughout the scale range. Both worlds cannot be
predicted perfectly on all legal goals. Also, with all magnitudes 30,
rescaling to 31 while changing scale from 1 to 900/961 is invisible on
every trace. Recovery of the underlying integer representation is a
different question from predictive performance.

## Reproduction

From the evidence root, use one CPU thread.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest pulses.test_challenge
python -m pulses.challenge_synthetic
```

[Engineering results](challenge_synthetic.json) use a separate simulator
and unrelated seeds. The first fixtures force anchor magnitudes 8, 12,
17, 23, 30 and 32. Fifteen additional paired fixtures use random anchors.
Each pair shares weights, meter, noise and future words across its
two changed laws. There is also one fixture per static law.

| Law | 16 readings | 32 readings |
|---|---:|---:|
| Follow | 1,415 / 4,608 | 4,608 / 4,608 |
| Bridge | 1,402 / 4,608 | 4,608 / 4,608 |
| Three static fixtures | 384 / 384 | 384 / 384 |

On these 42 changed fixtures the full-budget selected weights also
match the simulated values in anchor coordinates. Scores at 16 are
much weaker. These fixtures support feasibility and expose limitations.
They are neither independent confirmation of the challenge code nor
evidence from an unexposed assessment.
