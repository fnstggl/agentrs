# Structural replay of the second Snap revision

This internal check covers every 16-order call and every
fresh 32-order call in the five project archives. It starts with the
separate [proposal reader](read_proposals.py)'s ordered banks. The
[advantage reader](read_advantage.py) reconstructs the signed scores
from the registered fitted moments and the prefix observations.
No live or future goal labels are input to the structural search.
The separate bank generator also checks held outcomes, but the reader
consumes only candidate rows and prefix identities from that cache.
I authored a conventional competitor. I do not check its algorithm
or its conclusions here.

For each bank I recompute paid errors and signs, objective digests and
the ordinary medoid risk via pairwise disagreement. The start index
order uses the recorded binary64 objective definition and stable bank
order. Free can choose either profile. Other arms require the ordinary
divider and exact credit. The neighborhood reader removes occupied,
repeated and out-of-grid locations from the row-major square followed
by the seeded list. A sweep follows the original positions even when
an earlier edit changed the sorted slot numbering.

The separate evaluator orders sites by 256 times squared distance
plus position, then compares the nearest with the discounted winner
of the preceding tick. It resets on each four-tick observation and
each 12-tick simulated sequence. Each site accumulates a signed paid
margin and a signed score from independent simulated paths. For each
of the 128 possible colorings with a zero at home I compute two
eight-term signed dot products. A negative paid margin negates
the utility, and a tie retains the original orientation. This checks
the producer's incremental mask sums with independent arithmetic.
The initial ranking uses exact matching including score digests.
Search decisions require improvement exceeding 1e-10 in summed score.
The final adoption check uses that same tolerance on mean score.
Recorded path utilities allow 1e-8 absolute discrepancy on the sum.
Every accepted layout, color, sweep and location must match exactly.

## Findings

* There are 400 paid prefixes with 10,604 candidates after
  deduplication within each prefix, 2,000 method decisions and 400 matching identity
  receipts. The primary reconstruction includes 800 geometry searches
  and 1,200 threshold decisions. Identity archive contents match
  the protected result except for clocks. The audit does not rerun
  a duplicate generation for each identity.
* All 1,646,519 attempted site substitutions including 304,156
  rejections, 20,468 credit attempts, 1,364,827 profiled geometries
  and 174,697,856 palette decisions reconcile. There are 14,500
  logged start or improvement rows. There were 167 layouts with
  tied best palettes within tolerance. On 18,022 layouts the winning
  palette had an exact paid tie, all in the shuffled arm.
* Protected adopted a new geometry on 129 of 160 geometric
  prefixes. It differed from the ordinary vote projection on 135
  and from the value projection on 78. Free differed from the
  protected solution on 76, changing the inherited credit. These
  are program counts, without an accuracy or behavioral claim.
* The written stop after no site changes needs qualification.
  Free continues when only a credit change improves the first sweep.
  This occurred twice, at the first start of the fresh 32-order fit
  on Cover 1215203 Nearest and Active 1215201 Capture. Neither extra
  sweep made any accepted change. Active kept the first sweep's
  credit-only result. Ending those searches after the first sweep
  would preserve the released programs. Both extra sweeps are
  included in the recorded charges. They added 574 site attempts,
  118 rejections, 34 credit attempts and 488 profiles in total.

This check reconciles operation and prefix accounting, fit cost
eligibility, rankings, interventions, and the resulting specs. It
does not attest machine time or acquisition chronology, independently
retrain the scores or verify D01 lowering and grades. The empirical
objective and its optimization do not establish a true posterior
or a universal optimum.

## Reproduction

Use the same single-thread numerical environment and recorded
practice snapshots. From the evidence directory, run the proposal
reader as documented to generate the bank cache. The bank input
digest in [the receipt](read_sculpt.json) must match the digest in
[the bank receipt](read_proposals.json). The native code here is
only used for independent readback.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
scratch=$(mktemp -d)
g++ -O3 -std=c++17 -march=native -fPIC -shared snap/review/read_trajectory.cpp -o "$scratch/bank.so"
export SNAP_TRAJECTORY_READ="$scratch/bank.so"
python -B -m snap.review.read_proposals "$scratch/banks.gz" | cmp - snap/review/read_proposals.json
g++ -O3 -std=c++17 -march=native -fPIC -shared -ffp-contract=off snap/review/read_sculpt.cpp -o "$scratch/palette.so"
export SNAP_SCULPT_READ="$scratch/palette.so"
python -B -m unittest snap.review.test_read_sculpt
python -B -m snap.review.read_sculpt "$scratch/banks.gz" | cmp - snap/review/read_sculpt.json
```
