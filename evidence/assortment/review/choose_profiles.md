# Cross-checking selection from common profile draws

Generate a temporary local bank with the separate sampling reader and
run this check from the evidence directory. Keep the bank local. The
saved result contains aggregate counts and losses only.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
scratch=$(mktemp -d)
c++ -std=c++17 -O3 -shared -fPIC assortment/review/read_random.cpp -o "$scratch/read_random.so"
export ASSORTMENT_READ_RANDOM="$scratch/read_random.so"
python -B -m assortment.review.read_samples "$scratch/joint_banks.json.gz" | cmp - assortment/review/read_samples.json
python -B -m unittest assortment.review.test_choose_profiles
python -B -m assortment.review.choose_profiles "$scratch/joint_banks.json.gz" | cmp - assortment/review/choose_profiles.json
```

The reader requires the local training snapshots as in
[the earlier forward check](read_proposal.md). It reuses that independent
reader for rank responses, probability updates, random quantiles and
synthetic scenarios. It checks the bank digest against the release,
reconstructs paid agreement from the full histogram errors and rebuilds
all forecasts on the 96 common scenarios. Parameter, probability, correction
and forecast checksums are also bound to the original proposal releases.

The empirical medoid calculation tabulates the frequency of counts 0 to
6 for each item and scenario. Multiplying by the 7 by 7 absolute-distance
matrix gives the loss for every possible count. Summing those lookup
values for each whole profile gives its total distance to the other
draws, with duplicate draws retained. A synthetic test independently
sums all ordered pair distances. The mean selector compares to a single
mean tally, a different loss which can choose a different profile.

The reader restricts choices to maximum paid agreement and chooses the
first minimum loss in draw order. It verifies the full loss vector
digest, chosen index, best value, selected rankings, prefix, generator
charge sharing, and restart byte identity. It checks lower bounds on
combined charges. These checks cannot authenticate original process
clocks, unseen information access or compilation costs in isolation.

## Results

All 3,200 decisions, including 400 reset comparisons, matched. Of 400
prefixes, 240 took the direct common-ranking shortcut. The remaining
160 used 163,840 whole-profile draws. Every draw gave exact paid counts.
Fourteen searches at 16 and sixteen at 32 used capped generation. Across
both budgets the four marginal-forecast selectors reproduced 25,804,800
ranking probabilities and 327,680 additional rank draws. All archived
pre-head fit charges were within the limits.

| Counts over 80 inferred units per budget | 16 | 32 fresh fit |
|---|---:|---:|
| Duplicate unordered profiles beyond the first occurrence in a bank | 1,251 | 26,589 |
| Learned and ratio chose the same profile | 8 | 31 |
| Learned and medoid chose the same profile | 6 | 21 |
| Mean and medoid chose the same profile | 50 | 63 |
| First and learned chose the same profile | 0 | 21 |

In the JSON cross-tables, rows name the selecting procedure and columns
name the comparator objective. The seven selectors follow the order in
`selectors`. `optima` includes true ties. `same_profile` ignores consumer
order and `same_scenarios` checks agreement on 96 synthetic cases only.
`mean_gap` is average excess over that column's minimum divided by 12,
96 and the number of draws used to form that column's target. First has
a constant zero objective. The learned choice's normalized excess loss
against the bank's own empirical L1 medoid criterion was .007784 and
.005522. For ratio those values were .013767 and .007659. These are
within-bank comparisons on synthetic scenarios. They cannot establish
held accuracy, exact posterior probabilities, or all-input equality.

The author contributed the original conventional solver. The bank
generator and sampling procedure are treated here as inputs from a
different reader. This check covers decision arithmetic and telemetry
binding only. It does not grade or approve the solver.
