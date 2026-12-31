# Independent check of conditional proposals

From the evidence directory with the project Python and the local training
snapshots present, run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest assortment.review.test_read_condition
python -B -m assortment.review.read_condition | cmp - assortment/review/read_condition.json
```

The preselected sample contains groups 1013200 and 1013201 at 16 and 32
on all five schedules. This is 100 prefixes, including 60 bypasses of
inference. The checker imports the previous independent proposal reader
for the shared weights, global rank mass, scenario generator, greedy
construction and chooser. It imports no production modules. It reads no
grade data and exports no weights.

For each of the 40 remaining prefixes the reader reconstructs the two
initial placements, subtracts both predictions bin by bin and checks
that the signed balance sums to four per order. Negative entries are
clipped before normalizing the remaining demand. Independent batch
inference uses 512 sampled ranking IDs per provisional pair, including
repeated IDs. The four new placement menus use the original uniform
quantiles. The first two menus, all six replacement menus, initial picks
and the forecast tiebreaker are checked against the earlier bank. The
local, full-tally, damped, uniform and replay branches have their own
sample, conditional mass, correction and final choice checks.

All 900 releases and 100 program reset comparisons reproduced. This
includes 13,107,200 conditional probabilities, 640 intermediate histogram
digests and 25,600 complete profile constructions. The 200 banks issue
3,276,800 menu entries including draws later replaced. They actually
consider 2,457,600 entries during greedy placement and replacement.
Reported construction and selection charges fit inside every archived
combined bill. These checks cannot authenticate process clocks.

| Sample diagnostic | 16 | 32 fresh fit |
|---|---:|---:|
| Provisional pairs, shared by all treatments | 2,560 | 2,560 |
| Pairs overdrawing a bin | 6 | 16 |
| Local profiles replacing at least one provisional anchor | 747 | 1,011 |
| Selected local programs replacing an anchor, out of 20 | 3 | 12 |
| Selected local programs with an initial overdraw | 0 | 0 |
| Sum of best paid hits, original learned | 1,894 | 3,723 |
| Sum of best paid hits, local | 1,905 | 3,752 |
| Sum of best paid hits, full tally | 1,891 | 3,748 |
| Sum of best paid hits, damped | 1,891 | 3,721 |
| Sum of best paid hits, uniform | 1,884 | 3,701 |
| Exact paid profiles in original / local banks, out of 20 | 4 / 10 | 0 / 0 |

At 32, the full-tally control accounts for 25 of the 29 additional
aggregate hits over the old treatment. The causal comparison specific
to residual demand holds the sampled 512-candidate restriction fixed.
Comparing only with the old bank also changes that restriction. The
anchor pair is provisional during generation and can change in the
replacement sweep. The synthetic tests verify these mechanics and the
product identity underlying ties between equally fitting profiles.

This is a two-group readback of development records. It does not test
fresh utility, certify the conventional buyer, establish optimizer
provenance, or independently check D01 execution.
