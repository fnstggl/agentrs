# Conventional decisions and endpoint reconstruction

Run in Bash from the evidence root with the project Python environment.
The physical model, exact alias criterion and three fixed buyers are in
[read.md](read.md). The separate [flag disclosure experiment](read_flags.md)
also applies to the three adaptive schedules below.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest gimbal.review.test_read gimbal.review.test_read_selection
python -B -m gimbal.review.read_exposure | cmp - gimbal/review/read_exposure.json
python -B -m gimbal.review.read_tape active probe rival | cmp - gimbal/review/read_extra.json
python -B -m gimbal.review.read_flags active probe rival | cmp - gimbal/review/read_flag_active.json
python -B -m gimbal.review.read_active | cmp - gimbal/review/read_active.json
python -B -m gimbal.review.read_probe | cmp - gimbal/review/read_probe.json
python -B -m gimbal.review.read_rival | cmp - gimbal/review/read_rival.json
buyers=(plain cover step active probe rival)
python -B -m gimbal.review.read_deploy base "${buyers[@]}" | cmp - gimbal/review/read_base.json
python -B -m gimbal.review.read_deploy hub "${buyers[@]}" | cmp - gimbal/review/read_hub.json
python -B -m gimbal.review.read_deploy beam "${buyers[@]}" | cmp - gimbal/review/read_beam_grade.json
python -B -m gimbal.review.read_reference | cmp - gimbal/review/read_reference.json
```

## Findings

Rival plus Beam matches the true signed component on **every possible
command history** in all 40 development cases at both deadlines. The
16 changed cases include six where the specification differs only on
an unobservable side flag. Independent reconstruction from physical
matrix products gives exactly the same paid features. The archived
heads, goal features, within-quarter hits, length sums and scores equal
the literal true-graph reference in all 120 comparisons.

| Slice | Graph → head | Cases | Mean Q | Minimum Q | Mean room to 1 |
|---|---|---:|---:|---:|---:|
| Frame and Clutch | 16 → 16 | 16 | .98518 | .95684 | .01482 |
| Frame and Clutch | 16 → 32 | 16 | .98904 | .98030 | .01096 |
| Frame and Clutch | 32 → 32 | 16 | .98904 | .98030 | .01096 |
| Three controls | 16 → 16 | 24 | .98497 | .95811 | .01503 |
| Three controls | 16 → 32 | 24 | .98855 | .97929 | .01145 |
| Three controls | 32 → 32 | 24 | .98855 | .97929 | .01145 |

On this panel no rule can improve these changed-case means by .03125,
since Q cannot exceed one. This also holds for each changed family mean.
The simple bound still leaves that much room on two individual changed
cases at 16. Exact behavior with a noisy fitted head gives no proof of
best possible finite-sample Q across all other programs. These are eight
paired development groups. The result does not imply a population bound,
unique inference from paid data or a solver guarantee on another draw.

## What was checked

* The exposure reader validates 104 reference graphs, 16 recorded
  same-input-ending collisions and the paid-length Frame versus Clutch
  separator for each group. It checks the recorded range-two sample
  arithmetic using 50,000 comparisons and .05 and the zero sentinel.
  Even allowing a separate forecast for each feature value after
  seeing the realized goals, the old graph reaches mean Q at most
  .82958 on Frame and .82994 on Clutch. A clipped triangular payoff
  is convex between target levels so scanning the three target levels
  suffices. This upper bound applies to that fixed feature alone.
* All 240 tapes have the required openings, 32 prior-prefix seals,
  576 moves and 256 observed responses each. The noise-paired physical
  reconstruction is exact. Every primary purchase cleared the recorded
  cap, with a largest reported CPU time of 2.552 seconds. The observed
  clocks and peak memory are inputs to arithmetic checks.
* On Active, all 760 post-scan menu choices match. For 12,160 nominated
  programs, independent constrained energies agree within 3e−13. I
  checked adjusted ordering, weights, unbounded predictive gains, all
  256 candidate words per step, covariance scores and commitments.
  An eigenvalue implementation had 74 different first maximizers
  within 1e−10 of the delivered score. Repeating the prescribed
  summation and determinant order recovered every score digest and
  selected word, including 72 exact ties. The supplied search pool
  is an input. No new annealing chains were run.
* On Probe, I regenerated single-key scan fits, both root choices and
  reciprocal words, and every remaining menu from the paid prefix.
  Conditional enumeration uses 21 root settings and 96 local triples
  with mode-specific masks. Checks cover all 760 choices after the
  scans, their forecasts, overlap controls, mode weights and 240 Hub
  fitting passes. The other five schedules use ordinary consensus on
  all 400 missing-scan fallbacks. The fallback reader checks bytes
  and inherited cost.
* On Rival, all 1,200 choices after the two openings passed prefix,
  legal key introduction, forecast range, separation monotonicity
  and meter checks. Of these, 563 had zero last separation, the
  randomized fallback condition. On all 480 Beam fits the reader
  independently computes the optimal subset release order, active
  layer sizes, collapsed choices, attempted and discarded counts,
  bounded peak loss and unrestricted output loss. It verifies the
  exported peak and medoid against their nomination, integer-gain
  constraints, full-width and small-width work identities, and
  aggregate costs. The beam contents, discarded paths, random samples
  and actual Rival argmax remain unverified. Several counts including
  expansion ticks and bound exits are checked only for feasibility.
* The deployment reader checked all 6,000 program records, including
  references, and 9,120 grades. It reconstructs canonical bytes,
  exhaustively compares legal graph transitions, consumes all goals,
  refits ordinary least squares including the zero-variance case,
  and checks eligibility, identity, heads and immutable features at
  the 16 → 32 deadline. The largest absolute differences were below
  5e−16 for the head and Q, and 3.5e−13 for the length sums. All grades
  cleared the recorded cap. Peak fit plus refit was 2.503 CPU seconds
  rounded upward, with a peak of 60,832 KiB.

For each arm and deadline, the deployment summary gives mean Q,
mean upper bound with a free three-value decoder, total hits,
count at .90 or better, exact specification count, exact clean goal
feature count and all-history equivalence count. Each row has eight
cases. The proof uses the specified grammar and signed components.
Timing authenticity, process isolation and all possible alternative
optimizers are outside this reconstruction.
