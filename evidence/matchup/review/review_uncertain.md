# Independent replay of reweighted recipient inference

The reader checks all eight histories. It reuses the earlier pilot,
held and transfer review modules for public schedule generation, independent
ridge fitting, D01 assembly and interpretation. This reviewer wrote the
held and first transfer checkers and the pilot information-limit diagnostic.
The public combinatorial sampler is a shared dependency. The reader
compiles a temporary copy and verifies its records, hypotheses and use.
It does not independently attest the sampler or retrain the networks.

## What is checked

The donor's first 16 decisions determine the canonical occurrence order.
The reader groups tied columns into orbits and independently selects whole
admissible blocks without reusing an unordered pair. It checks the posterior
inclusion probabilities and their unsigned packet. With local checkpoints,
it also reconstructs the frozen donor estimates, input feature digest,
all variance and magnitude rating hashes, and discrete choices for all
versions. The public archive by itself permits replay of the transmitted
packets and recipient decisions. It lacks the full neural parameters needed
to reproduce those ratings directly.

Packets contain sorted triples without signs, weights or ranking. The
reader checks the same sender across both conditions and compares old and
compressed packets with the prior transfer. A cyclic role shift is applied
only to the wrong-binding control. Restoration requires identical weights,
serialized bytes, predictions and grades. The two no-transfer controls
must agree under each fit.

The equal-schedule query must win under the underlying changed law.
For each recipient it loses on the recorded interface. The reader
complements **all eight** response bits before sampling, verifies that the
sampler sees normal polarity, and checks that every sampled graph agrees
with every original observation when the complement is reapplied. Passing
the inverted channel directly to the original sampler would invoke its
old-rule convention. Final grading independently restores the actual
recipient polarity.

For each packet the checker partitions the 8,192 draws by the number j
of matching sites, retaining repeated graphs. It sums signed coefficients
within each partition and multiplies by 2^j. Division by the sum of these
same masses gives the weighted mean for integer compilation. Deletion
corresponds to zero overlap, yielding the ordinary mean on the exact
same sample. A factor of two applies per matching occurrence. Correlated
features need not each double their marginal odds. A fixture demonstrates
a factor of four for two slots always occurring together.

The hard control uses an independent dual Newton solve on the eight
observations. Its default six sites must maximize the successive projection
gains. All exported program bytes, signed integer predictions, terminal
questions, win counts and restored controls are checked. A direct D01
execution sample uses the first recipient of each history and all its
distinct programs. The external old-compatible safeguard is common to
both fitters. The soft fit transfers a preference over a pre-existing
feature set. It does not demonstrate construction of a new operator.

## Findings

The local run matched all rating digests, 1,572,864 sampled hypotheses,
128 polarity corrections, 3,328 deployment grades and 100 paired
comparisons. Direct execution checked 156 programs. All 64 donors had
distinct occurrence signatures for their eight roles. The synthetic
fixture exercises the tied case. Two recipients activated the common
old rule. Among the remaining 126, replacing the learned packet with
deletion changed both program bytes and the combined output digest for
each fit. Both soft arms used 83 or 84 nonzero coefficients in every
such case. The hard learned arm used six.

Each entry below is a difference in correct independent decisions out
of 16,384. Positive values favor the first named option.

| Class and condition | Learned minus delete, hard | Learned minus delete, soft | Soft minus hard, delete |
| --- | ---: | ---: | ---: |
| Same, aligned | −70 | 36 | 135 |
| Handoff, aligned | −114 | −6 | 35 |
| Same, misleading | −274 | 17 | 136 |
| Handoff, misleading | −256 | −25 | 198 |

Soft deletion alone improved all four means relative to hard deletion.
The added value of a learned packet within the soft procedure changed
sign across classes. On aligned simultaneous tasks the original rolling
packet with soft fitting had 13,547 correct decisions versus 13,525 for
the learned packet. On aligned handoff tasks the inclusion-probability
packet had 13,485 versus 13,460 for learned. This comparison does not
establish consistent added value from learning what to send.

## Scope and reproduction

The two deletion baselines are different fitting algorithms. Hard
deletion chooses a six-site fallback using a full ridge model, then
refits those six coefficients. Soft deletion compiles an unconditional
mean over the consistent changed graphs from the recipient's own data.
Any claim about the sender must compare packets within the same fitter.
The strength two is a specified heuristic. Correct implementation does
not establish that it is a calibrated prior for aligned or misleading
recipients.

The fixed random keys reproduce the same posterior approximation.
The review does not estimate variability across sampling keys. The
paired comparisons use eight histories of four groups each. The
bootstrap calculation uses exact convolution over history totals.
Reported clock and memory totals are arithmetic reconciliations of
the source logs.

Run from the evidence directory alongside the earlier matchup review
modules. The public pass uses NumPy and the native sampler's C++17
toolchain. The optional local checkpoint pass additionally needs Torch.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python matchup/review/verify_uncertain.py --test
python matchup/review/verify_uncertain.py | cmp - matchup/review/result_uncertain.json
python matchup/review/verify_uncertain.py --cache matchup/.cache | cmp - matchup/review/result_uncertain.json
```
