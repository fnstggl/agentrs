# Independent readback of ranking proposals

Run from the evidence directory after reproducing the training snapshots.
This check only reads the local state. It exports digests and aggregate
counts, never parameters or optimizer states.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest assortment.review.test_read_proposal
python -B -m assortment.review.read_proposal | cmp - assortment/review/read_proposal.json
```

The default snapshot root is `work/.cache/assortment/checks`. An alternate
root can be supplied with `--states`. Exact signatures depend on the
project's NumPy, BLAS and floating-point environment. No production
modules, acquired scores or held goals enter this reader.

## Reconstruction

The reader checks step 5, 50 and 500 seals for both training treatments
against the public training updates, and checks the whole final checkpoint
against each final lock. It rebuilds initial parameters from the declared
random stream. It derives the rotation and law from paid probes and
reconstructs all 40,320 individual response patterns in lexicographic
order from inverse ranking positions.

For each adjusted prior it recomputes the four recurrent messages from
discretionary orders, including the law probes. It uses per-order weighted
histograms, then adds one message per ranking and order. The first two
calibrations participate in eligibility and paid agreement. A separate
scalar synthetic test checks the update equations. Every normalized mass
digest and effective support value matched.

All draws are reconstructed from the declared uniform stream and checked
against the enclosing cumulative probability interval. A running
per-profile table of remaining votes gives the first six placements and
the subsequent strict replacements. The reader checks every menu, gain
and pick digest, then verifies final hits by directly comparing the six
predictions with each paid tally. It separately rebuilds the 96 synthetic
forecast scenarios, 512 extra draws, count forecasts and L1 losses.
Crossovers hold the bank fixed and substitute only the forecast for
breaking paid ties. The reset run redoes the forward computation,
sampling and selection. The selected ranking list, reported prefix,
artifact digest and reset byte equality are checked at each release.

## Findings on the five development schedules

Each budget contains 200 prefixes, of which 120 take the direct common
ranking shortcut. The remaining 80 use inference. These are paired
observations across eight underlying groups, so counts are descriptive.

| Inferred cases or paid votes | 16 | 32 fresh fit |
|---|---:|---:|
| Learned maximum paid hits higher / tied / lower than ratio | 60 / 15 / 5 | 73 / 3 / 4 |
| Total best paid hits, ratio | 7,485 | 14,686 |
| Total best paid hits, initial | 7,477 | 14,704 |
| Total best paid hits, exchanged feedback | 7,458 | 14,595 |
| Total best paid hits, 1,000 practice cases | 7,603 | 14,975 |
| Total best paid hits, 10,000 practice cases | 7,594 | 14,965 |
| Learned forecast-selected profile absent from ratio bank | 80 | 80 |
| Learned paid-only choice changed by its own forecast | 31 | 23 |
| Learned choice changed by substituting ratio forecast | 20 | 16 |
| Ratio choice changed by substituting learned forecast | 17 | 6 |

All 6,800 arms, including 400 reset comparisons, reproduced. Inferred
banks accounted for 51,609,600 rank probabilities, 4,480 intermediate
histogram digests, 16,384,000 uniform draws and 163,840 six-ranking
profiles including the reset arm. Every inferred learned bank differed
from the ratio, initial and exchanged-feedback banks. Mean total
variation from those three distributions was .279, .276 and .372 at
16, then .326, .323 and .421 at 32. The 1,000-case version slightly
exceeded the later one on total paid hits at both budgets.

The reader verifies shared and reused stage charge identities, all 800
additional crossover charges, and lower bounds on the reported combined
bills. Every recorded fit alone was within the CPU and memory caps.
Compilation is inside the aggregate bill and cannot be separately
authenticated from these records. No timing attestation is possible.

Differences above compare unordered multisets of six rankings. Multiple
profiles can produce identical aggregate behavior, and paying more
training cost need not raise fresh quality. This reader covers selection
and prefix binding only. Training, buyer quality, D01 semantics, fresh
head refits and grading require separate checks. The author also supplied
the conventional adaptive comparator and does not certify its performance
here.
