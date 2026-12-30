# Greedy count measurements

This conventional buyer takes a finite weighted program bank and a menu of legal
32-token offers. It uses the calibrated count orientation. It needs no labels,
training data, program fitting or teacher calls. The objective is the Shannon
entropy in bits of this bank's predicted count. For a deterministic instrument
that equals expected information about the bank atom under the supplied weights.
It can disagree with actual information about the unknown field or with the
question best suited to improving fresh predictions.

## Search

`probe.propose(bank, masses, menu)` returns a word and deterministic statistics.
Use `probe.prepare()` to load the library ahead of timing. Each graph has two
length-16 walks and a binary sensor. The code normalizes nonnegative finite
double weights, omits zero mass and sums aliases with identical mode and
192-site coverage. Site profiles equal on every remaining atom are interchangeable
for any word. The first representative in order 192, 0, ..., 191 remains
available, so the search can use repeated sites and the blank. Original menu
words retain their actual tokens. No atom subsampling occurs.

Each atom's current 32-bit hit string lets the program compute dose by population
count and recovery by counting hit bits without an immediately preceding hit.
For any chosen group of positions, it tries setting those positions to a common
new site. Some moves also clear interleaved positions to blank. Per atom the
effect is one of two precomputed counts, corresponding to a miss or a hit at
the common site. These account for adjacent dependencies on both sides of every
edit. With those two counts the engine evaluates the full weighted histogram
for every distinct profile. If both predictions coincide for all atoms, one
profile suffices. Scores use double precision and ties after rounding to
trillionths of a bit favor earlier candidates. Every menu word competes.
The best can be replaced only by a strict rounded improvement. An empty menu
starts from the all-blank word.

Five starts use the menu winner, a blank with guarded powers of two, a blank
with unguarded powers of two, the menu runner-up and the best-so-far. If the
runner-up is unavailable, that start also uses the incumbent. Proposals change
equal-token groups, single positions in two deterministic orders, contiguous or
alternating dyadic blocks, and pairs at offsets 1, 2 and 9. The last two starts
include the pairs. The run may stop at an upper bound or before a group that
would exceed the generated-word allowance of
`min(160000, floor(12000000 / atoms))`. Groups reserve the full profile count
even if the two possible outcomes might coincide. This is bounded local search.
The entropy scores integrate the full retained finite bank, but generally there
is no proof that the best legal word was reached.

## Bounds and checks

For a word with d hits, each run consumes a hit and all but the first need a
separating miss. Hence recovery is at most min(d, 33−d) ≤ 16. Alternating hit
and blank achieves 16. Dose ranges from 0 to 32. The tests count every binary
trace by propagating numbers of prefixes jointly by last bit, dose and runs,
checking that their multiplicities sum to 2^32.

If recovery has mass r, the probability v of counts above 16 is at most 1−r.
Conditioning on this event bounds entropy by
`h2(v) + v log2(16) + (1−v) log2(17)`, maximized at
`v = min(16/33, 1−r)` over the allowed range. A second bound uses that a
deterministic histogram groups indivisible atom masses. The largest k histogram
bins must carry at least the mass of the k heaviest atoms, since those atoms
occupy at most k bins. Thus the most uniform distribution obeying these
constraints leaves each atom heavier than the remaining average alone, then
spreads the residual mass uniformly over remaining bins. Indeed all admissible
histograms dominate those initial partial sums, and by sortedness also dominate
the straight-line continuation to total mass one. Entropy cannot exceed that
of this distribution. Use 17 bins for pure recovery and 33 otherwise. For
exactly equal weights one can also balance integer occupancies to within one.
The reported upper bound takes the minimum with the entropy of the atoms.
`reached_upper` means agreement to the native rounded precision.

The Python wrapper checks the returned and best menu words on the original
unmerged bank using dose minus adjacent hit pairs. It normalizes histograms by
accurate sums and checks scores within 2e−11 bits. Large or tiny finite input
weights are scaled by the largest before normalization. Extremely small relative
weights can underflow to zero in double precision. A singleton or a fully
aliased bank returns the first menu word with zero entropy and no edits.
With no menu that bank returns the blank. Floating-point ties may depend on
the platform math library.

## Work and synthetic checks

`evaluated` counts atom forecasts for menu words, whole starts and replacement
trials, including repeated evaluations. `popcounts` counts whole-word and
two-channel group computations. `native_site_queries` counts hit lookups for
whole words, generated candidates and accepted edits. The log also includes
original field comparisons, Python check predictions, generated words,
move groups, moves, starts, budget status, entropy, expected histogram and
pairwise separation probability. Empirical timings cover proposal only,
excluding compilation, menu creation, support fitting and verification of the
fixtures. Work in the Python wrapper is included.

Run from the evidence directory with single-thread numerical libraries.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
c++ -O3 -std=c++17 -fPIC -shared strata/probe.cpp -o strata/_probe.so
python -m unittest strata.test_probe
python -m strata.probe_fixtures
```

The optional `STRATA_PROBE_LIB` points to an alternate build. The recorded
`probe_fixtures.json` uses 36 independent synthetic exercises spanning six
prior constructions, three sizes and two seeds. Each exercise compares against
all 482 offers from `buyer.candidates`, checking every score using padded first
differences. The 31 improvements and five ties average 3.419 bits from the
menu and 3.937 after synthesis. All 12 size-12 exercises attain the upper bound.
Larger ones leave gaps. Size-96 means follow, two exercises per row.

| Synthetic prior | Menu bits | Synthesis bits | Upper bits |
| --- | ---: | ---: | ---: |
| Dose | 4.635 | 4.951 | 5.037 |
| Recovery | 3.845 | 4.069 | 4.082 |
| Mixed | 3.997 | 4.771 | 5.037 |
| Matched dose and recovery twins | 3.939 | 4.782 | 5.037 |
| Half the mass on one program | 2.895 | 3.323 | 3.500 |
| Local edits around shared walks | 2.751 | 4.450 | 5.023 |

For 96 programs the recorded median proposal took 43.73 ms of CPU and the
maximum was 92.01 ms. Ten of twelve exhausted the generated-word allowance.
Timing varies with host conditions and is not a hard bound. The two local
examples illustrate the scope for targeted sites when most of the field is
shared. These small artificial priors establish neither posterior calibration
nor a downstream performance advantage.
