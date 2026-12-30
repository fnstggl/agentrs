# Exact search over demanded calls

From the evidence directory, build the single-threaded C++17 solver and run
its independent synthetic checks.

```sh
c++ -O3 -std=c++17 -shared -fPIC splice/cold.cpp -o splice/_cold.so
python -m unittest splice.test_cold
python -m splice.cold_fixtures
```

`SPLICE_COLD_LIB` can point to another build. The wrapper never invokes a
compiler. `cold.solve(states, alphabet, rows, queries, memory=True,
limit=2_000_000)` returns a plain JSON-compatible dictionary. Each observation
is a word and an integer terminal state. Forecasts are marginal counts per
query in numeric state order. Every table entry is an independent uniform
choice, including entries unreachable from reset. The flat witness is in
state-major order, with event index varying fastest.

## Enumeration

Execute each labelled word from zero to its first undetermined call. Its
possible returns initially cover every state. For each return, follow the
remaining events while transitions are determined, reusing that same
return whenever the original call recurs. Reject a value only when this
deterministic suffix contradicts the label. Encountering another missing
entry suspends the trial. Intersect these necessary domains across words.
Identical unresolved calls with identical remaining tails must also report
identical labels. A singleton forces its return. Rescan after deductions.
For the memoryless interface only the last event can affect the terminal
state, so reduce all words to their final symbol. Repeated constraints and
duplicate queries need only one computation.

When propagation stalls, branch on a demanded cell with the smallest domain.
Favor shared frontiers with short remaining tails, then earlier cell indices.
Depth-first search tries all surviving values in increasing order. Branches
are disjoint and every consistent total table survives some branch. Once all
labels execute to completion, changing a free cell cannot change those
executions. With f free cells there are exactly states^f extensions. Filling
those cells with zero gives a witness. The witness is checked against every
original record. Its uniqueness is never assumed.

For each accepted partial table the solver then independently continues
each unlabelled query. Unknown calls split into all possible consistent
returns. An unknown final call splits uniformly with one fewer free cell.
Undo each query's temporary bindings before considering another query.
Every histogram must sum to the observation count. This supplies marginals
only. A query execution never updates the observation constraints. The
native code accumulates coefficients indexed by free-cell count, each
bounded by the node allowance. Python expands powers using arbitrary-size
integers. Counts can exceed 64 bits even when there is only one search leaf.

## Limits and work

The visit cap covers both observation nodes and forecast nodes. It does
not bound wall time or event count directly. On exhaustion the result has
`complete=false` and null count and forecasts. A verified witness can still
survive if search reached an accepted observation leaf. A complete rejected
system has count zero, null witness and all-zero histograms. The solver
retains a single table, a reversible trail and a bounded coefficient array.
It never stores the set of total tables. Worst-case running time remains
exponential. Weak observations and many unlabelled long queries can exhaust
the cap.

Inputs allow 1–32 states, 1–256 symbols, at most 256 return cells, words of
1–256 symbols, up to 1,024 observations and 8,192 queries. The visit allowance
is an integer from zero to 100 million. Coefficient storage is limited to
8,388,608 signed 64-bit integers, or 64 MiB. Recursion adds an assignment
at each step and cannot be deeper than the number of cells plus constant
overhead. The statistics report visits by type, propagation scans, forced
assignments, branch and rejection counts, accepted leaves, peak bindings,
ordinary and trial transition lookups, tail comparisons and coefficient bytes.
Recorded work counts native enumeration. Timing also includes validation,
normalization of duplicates, witness verification and output construction.

## Fixtures

Eight tests include exhaustive checks on all pairs of binary labelled
words of length one or two, random prefixes through 3 × 3, both interfaces,
unreachable cells, incompatible marginal choices, self-referential calls,
partial search, later-label changes and exact counts through 32^256.
For a single binary symbol, observing 00 → 0 leaves tables 00, 01 and 10.
Both cells can individually return one, yet 11 is impossible.

The timing file contains two prefixes per synthetic table, with 16 additional
query words. All twenty calls completed at the default cap. Each line below
groups repeated draws of tables, with CPU timing after library loading.

| Table | Word length | Labels | Tables | Maximum visits | Median CPU ms |
| --- | --- | ---: | ---: | ---: | ---: |
| 3 × 3 | uniform 1–12 | 16 | 4 | 54 | 0.148 |
| 3 × 3 | uniform 1–12 | 32 | 4 | 22 | 0.171 |
| 4 × 4 | uniform 1–12 | 16 | 4 | 51,697 | 7.307 |
| 4 × 4 | uniform 1–12 | 32 | 4 | 1,201 | 0.355 |
| 4 × 4 | fixed 12 | 16 | 2 | 1,296,266 | 1,695.912 |
| 4 × 4 | fixed 12 | 32 | 2 | 623,006 | 1,775.968 |

The longest recorded call took 2.094 CPU seconds. These are small timing
checks, including host-dependent variation. The solver is conventional,
with no experience, learned structure or assessment claim.
