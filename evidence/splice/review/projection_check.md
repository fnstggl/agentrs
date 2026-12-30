# Reconstructing retrospective projection

All 192 prefixes, 384 size-specific evidence counts and corresponding
256-word marginal vectors matched. All 1,152 selections matched the
program, integer numerator and denominator. Independent graph bytes,
paid fit, immediate grade and late grade matched every selected program.

## Check and limits

The reader takes the original frozen banks identified by `selection.json`.
It verifies the committed results and paid-input digests. The reviewer
contributed the conventional merger. This check treats its output as a
fixed extra candidate. It does not establish the quality of that search,
repeat bank construction or independently audit its origin.

The reader reconstructs each transcript and proxy stream. It compiles a
temporary wider version of the earlier `bit_sum.cpp` checker. Only array
widths and loop bounds change. That checker enumerates reachable machines
in discovery order, restoring the number of state namings, arbitrary
unreachable cells and unobserved decoder bits. For each size it first
checks recovery of all labelled transition tables. It then counts
compatible assignments and per-question positive mass. The reported
visit maximum was 1,354,526 against a limit of 30 million per call.
No result was censored. Visit fields are range checked. The independent
counter has a different work model and does not attest runner time or
visit counts.

For size s the prior denominator is V(s) = 2^s × s^(3s). Multiplying
the size-three counts by V(4) and the size-four counts by V(3) gives
equal prior weights before observing answers. In 26 contexts no
size-three assignment survived. All had size-four support. This prior
describes practice and can be misspecified on copy. For total surviving
mass M and positive masses y, predicting one on a question contributes
y correct mass and zero contributes M − y. The resulting sum matched
the signed calculation with increment 2y − M. The worst-case total
2 × V(3) × V(4) × 256 is 21,641,687,369,515,008, within signed 64 bits.
Fifty-nine individual proxy words had exactly equal positive and negative
mass.

For the medoid, each distinct 256-bit forecast receives one vote.
The reader ranks by total Hamming agreement. All rules resolve ties
by fewer states and then original list order. Across the six rules,
838 choices had multiple top-scoring entries, including duplicates
introduced by adding the merger. Only 14 of these had distinct winning
forecast vectors. The size tie break displaced the first maximizer 62
times. Stable order was required 359 times, sometimes for duplicate
entries. The tests include a single-unit signed advantage above 2^53.

The proxy seed is shared across cases. The independent reconstruction
uses only paid words, with repeated words and paid words rejected. At 16
there were 412 coincidences with later purchases and 621 with assessment
words among 24,576 proxies. At 32 there were 633 assessment coincidences.
These are identity overlaps. No assessment membership, assessment label
or future purchase enters the reconstructed selection. The early proxy
cannot exclude the unpaid 16 words, while final assessment excludes all
32. The proxy objective is exact on a finite sample and does not exactly
integrate the assessment distribution.

The deployment check rebuilds the D01 instructions, pads singleton tables
and computes canonical byte hashes. Direct state-major arithmetic and a
fresh majority head supply grades. State ties go to zero. Unseen states
use global majority, also breaking ties to zero. This reader does not
execute the production virtual machine.

## How much hindsight gain is recovered?

Columns use 16 paid words, the same frozen table refitted at 32, and
a fresh 32-word fit. Each score has denominator 6,144. Hindsight
maximizes over the same original candidate pool separately for each
grade, using inaccessible assessment replies. The recovered percentage
is the realized projected gain divided by the retrospective gap from
the original choice to that hindsight maximum.

| Bank and decision | 16 | Frozen 32 | Fresh 32 |
|---|---:|---:|---:|
| Trained, original | 5,388 | 5,440 | 5,775 |
| Trained, projected | 5,594 | 5,595 | 5,881 |
| Trained, hindsight | 5,940 | 5,941 | 6,065 |
| Trained, recovered | 37.32% | 30.94% | 36.55% |
| Base-rate, original | 5,164 | 5,288 | 5,683 |
| Base-rate, projected | 5,608 | 5,628 | 5,893 |
| Base-rate, hindsight | 5,972 | 5,968 | 6,073 |
| Base-rate, recovered | 54.95% | 50.00% | 53.85% |

Adding the merger changed three trained and six base-rate selections.
Proxy mass never decreased. Base-rate fresh 32 fell from 5,893 to
5,890 on actual assessment. This diagnostic reuses completed data and
cannot support a prospective or generalization claim.

## Reproduction

After rebuilding the original frozen fit cache and projection reports,
run from the evidence directory with Python and a C++17 compiler.

```sh
python -m unittest splice.review.test_projection_check
python -m splice.review.check_projection | cmp - splice/review/projection_check.json
```

The counter and selection checks took about 91 CPU seconds combined
on one local run. The script writes only within a temporary directory.
