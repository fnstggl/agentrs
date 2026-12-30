# Conditional extension audit

I wrote the native posterior draw routine and the weighted D01 compiler.
This internal check reuses the native rank search. It provides no independent
certification of that search, compiler or any scientific gate.

## What the contrast identifies

Condition separately on each changed opening with equal prior mass on
the two families. A policy whose next question uses only its history and
external randomness has the same action likelihood under every compatible
law. This factor cancels. A simultaneous graph has 160 times the prior mass
of an individual handoff graph, from 20 choices of three positions and
eight orientations. The posterior therefore weights the families by
160 times the surviving simultaneous count and the surviving handoff count.
Every changed opening here excludes the original rule. The diagnostic
can use the ordinary old-rule safeguard without changing the results.

For a fresh question let p be the conditional chance of the first schedule
winning. Every prediction using only the opening incurs expected loss at
least min(p, 1−p), even if given the full question design and unlimited
computation. The cold rule sees the 16 later answers computed in that
same possible world. Averaging over all such answers before comparing the
two losses keeps a common conditioning set.

This estimates average marginal risk under the specified prior. Knowing
the paired family assignment, pooling observations across twins, inferring
a finite generator key, conditioning on one actual continuation or buying
different schedules would change the problem. The result does not describe
all 16-question strategies, a population effect, matched runtime or the
effect of previous practice. The opening set and the ridge rule are fixed.
Using the simulation to choose the rule or to select favorable openings
would invalidate this calculation.

## Sampling and sensitivity

The empirical minority is downward biased by concavity. Its bias is at
most the expected absolute error of the sample frequency, bounded by
1/(2√N). With the regression fixed before evaluation, the cold loss is
unbiased. Replacing one world changes the minority and the loss by at
most 1/N each. Replacing one question changes them by at most 0.5/M and
1/M. The Cartesian cells share both inputs. Counting all NM cells as
independent would understate uncertainty.

A prefix appearing c times among k records reuses every random stream.
Its contribution to the sum of squared sensitivities is
(c/k)² (4/N + 2.25/M). Two duplicate pairs in the fixed panel give
60 singletons and two prefixes of weight 2/64. The effective count
is 4096/68. The active panel has 16 unique prefixes. Splitting 0.05
across two panels and two tails gives the stated log(80) factor for
simultaneous 95% simulation coverage. Add the bias allowance
on the upper side only. This assumes independent ideal draws for distinct
random streams, conditional on the fitted regressions.

The positive lower endpoints for minority loss minus cold loss are
0.481 and 1.070 percentage points for active and fixed respectively.
They refer only to the panel means under these conditional priors.

## Numerical scope

The reader checks both input manifests and all changed openings. It
recreates the later schedules from the public stream without using later
labels, then regenerates rank multisets in a temporary native build. A
separate decoder and mixture calculation check every sampled graph's
syntax, consistency and commitment. The regression uses raw second
moments and subtracts outer products of means. Voting uses centered
signed imbalance, blocking by world. It compares the two counts, all
policy and stream hashes, and all simulation counters on every row.
The replay matched all 80 rows using 78 unique simulations with
1,277,952 posterior draws and 5,234,491,392 world–question pairs.
Timing, memory, prior process isolation and historical execution order
are outside this check. Literal D01 execution is in the original runner.

For any later answer vector the exact ridge optimum has
0.001 ‖gain‖²_F ≤ 6 by comparison with zero gain. Each teacher has six
unit entries. The norm of the centered 16-bit answer vector is at most
four, so the estimated weight vector has L1 norm at most
√84 (√6 + 4√6000) < 2863. This permits integer scale at least 146 even
after rounding reserves. Each sampled quantized score satisfies the
compiler range check. Its integer dot products are exactly representable
in binary32 since the absolute products sum to less than 2²².

Six tests include full enumeration of a small adaptive buyer with
independent random tapes, a counterexample when hidden state affects
its questions, all two-question by three-world samples for a finite
posterior, duplicate weighting, all interaction terms, an augmented
least-squares check, integer-score parity and tampered records.

From the evidence root use the experiment's NumPy and compiler build.
Floating-point factorization digests may differ on other builds.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B matchup/review/test_extension_review.py
python -B matchup/review/extension_review.py | cmp - matchup/review/extension_review.json
```
