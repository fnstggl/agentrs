# Conventional inverse for exact thermal readings

This baseline assumes noiseless measurements and the public graph
constraints. It receives only the observations and weights.
`solve(rows, weights)` returns a graph and counters. `recover` returns
a sorted bank and counters. Both first try the old independent model.
If that model fits, the returned singleton is a shortcut and
`complete=0`. Empty support in `recover` makes `solve` fall back to
the old model. This method is unsuitable for noisy readings.

## Why an exact join works

Consider the first nonzero excitation x following a reset or leading
zeros. Let u be the following sample. All zone values immediately
after x are 2x. With even rounding, adding an even integer commutes
with rounding. Hence the next temperature in zone i is

    2u_i + round_even((3x_i + 2(1−d_i)x_p + x_q)/4).

Subtract the reset and the known input contribution from the measured
aggregate. The remainder must be the sum of eight weighted terms.
For each zone there are 42 ordered instantaneous choices and seven
distinct delayed q choices before grouping. Every delayed choice keeps
all six legal p values for later expansion. Merge only terms with the
same delay flag and equal weighted vectors across the usable tapes.
Tapes without a sample after the first excitation are still replayed.

Split the zones four and four. A fixed additive 64-bit checksum of
the left vector must equal the checksum of the target minus the right
vector. Bucket the two-zone sums into 512 additive residues to process
one four-zone table at a time. Reject delay totals other than zero and
three. Compare the actual vectors on a checksum match. Each compatible
assignment fixes all eight second temperatures because the weights
are nonzero. The third observation is therefore another sum of local
terms. Check a second additive checksum while expanding all underlying
choices. Every surviving graph must reproduce every step of every
tape using integer arithmetic. Checksum collisions can add work but
cannot eliminate an exact fit or admit a false one. Each legal graph
belongs to one grouped assignment and one refinement. In an uncapped
search after rejecting the old model the resulting support is exact.

Sort accepted graphs lexicographically and digest their compact JSON.
If several fit, choose the first maximum of weighted terminal agreement
on 64 separate uniform 16-sample design tapes. Give each direct graph
weight 56 and each delayed graph weight one, corresponding to equal
family mass with 56 possible triples of delayed zones. This is an
approximate decision rule within the recovered set.

## Limits and tests

By default, at most two million checksum hits, two million full
candidate replays, 4,096 stored solutions and 128 million tested
refinements. The nonzero `stopped` codes 1, 2, 3 and 4 correspond
to those limits in order. Censored banks cannot certify uniqueness
or impossibility. `visits` counts entries visited in residue chains,
`sums` exact aggregate checks, `third_values` local third-sample
calculations, `replay` complete eight-zone time steps including
partial rejected trajectories and the old check. `bytes` records
the reserved join tables and chunks, excluding temporary grouping,
option storage, output, compilation and process overhead. The counters
are different operations and should be reported separately.

In standalone fixtures, eight draws with both delay conditions and
two budgets gave 32 unique exact recoveries at 16 and 32. One of
three smaller eight-tape stress fits hit the refinement limit. The
largest recorded join table was 489,664 bytes. These are baseline
fixtures only.

An independent exhaustive oracle starts with 24 unequal-weight pairs.
Apply +1 and −1 to i and j respectively with zero elsewhere. After
subtracting the second sample and the known self term w_i−w_j, the
residual is −w_i h_ij + w_j h_ji where h denotes an active immediate
neighbor. Inactive zones round to zero. The four shifts are distinct.
Enumerate every graph compatible with those 48 incidence bits and
the two permitted delay counts, then replay every tape. The two
fixtures leave 256 and 7,168 candidates before replay. The complete
surviving sets match. Additional tests cover duplicate inputs with
two exact solutions, reduced enumeration, delayed onset, contradictory
data, the old shortcut, rounding and caps.

Run beside these files with Python, NumPy and g++ supporting C++17.
`prepare()` compiles once into the local `.cache` directory. Report
setup separately from in-process fitting.

```
python -m unittest test_thermal_inverse
python thermal_fixtures.py | cmp - thermal_fixtures.json
```
