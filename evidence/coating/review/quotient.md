# Half-period reconstruction from aggregate ink

This conventional challenger was specified in code before reading results
from the [coating screen](../plan.md). It uses the public law, notional
print geometry, 17-site prior and scale ranges. Its only inputs are legal
paid words and signed terminal replies. Both selections start afresh.
The buyer can carry a search bank forward within the same transcript.
There is no learned component or assessment approval.

## Results

Each cell reports accepted lines within one division, exact hits and
total absolute error over 1,024 lines per case. The eight independent
tile draws are the sampling units. These are descriptive totals for
the screening veto. The per-unit records also separate walks and
independent positions. Only the head is refit for the frozen column.

| Case | Fresh 16 | Frozen 32 | Fresh 32 | Positions at 16 / 32 |
| --- | --- | --- | --- | --- |
| Keep | 1024, 993, 31 | 1024, 970, 54 | 1024, 970, 54 | 400 / 798 |
| Flip | 1024, 993, 31 | 1024, 970, 54 | 1024, 970, 54 | 400 / 798 |
| Offset | 1024, 986, 38 | 1024, 964, 60 | 1024, 964, 60 | 377 / 740 |
| Single | 299, 157, 3312 | 368, 86, 3393 | 1024, 1024, 0 | 691 / 1306 |
| Double | 179, 92, 5758 | 196, 69, 5842 | 1024, 1009, 15 | 696 / 1346 |

All changed cases reached exactly one calibrated shape modulo translation
by 18 to 21 purchases for Single and 18 to 19 for Double. The fresh
32 choices matched the true masks up to translation on all sixteen.
Both laws are translation-invariant for every history. The deployed
heads stayed within one division on every integer quantity in the
long-run ranges Single 17 to 64 and Double 34 to 128. The controls
likewise stayed within tolerance on every attainable mass. Thus even
long runs outside the finite grade sample cannot raise this particular
fresh 32 score. This statement concerns these forty fitted cases.

The calibrated supports at 16 were still 115 to 49,947 Single and 19
to 1,082 Double, each with one compatible scale. None of the early
changed selections was a translation of the source. This schedule
has a substantial early gap. Other ways to spend 16 purchases and
the 32-purchase frozen graph question remain separate considerations.

## Why half-period probes work

Use a half-period h, initially four rows. In a basis where h is
vertical, identify each site with the one four rows away. The quotient
is a 4 by 8 torus. Let O mark its nonempty pairs, D the doubly occupied
pairs and n the size of O. Then D is contained in O and has size
17 − n. Stamping a translated pair (t,t+h) deposits the same amount
at both sites of each pair. This amount is the translated sum of the
two indicator functions O and D.

The first two readings separate Single and Offset from Double and
ordinary mass. On the latter branch all 180 scale and baseline pairs
have distinct opening profiles. Three repetitions of (0,h) yield
2n on Single, 4n on Double and mass 102 on either cheap control.
Offset always has meter magnitude over 110 there, Single at most 110.
Double uses up to three half-periods, choosing the largest observed n
and stopping early at 14 or more to reduce D placement cost. After
calibration every purchase determines its quantity uniquely, since
the increment in unrounded magnitude exceeds one. For Single carry
all compatible scale and baseline pairs through the projected search.

Each of eleven fixed lines applies three translated pairs.

* For Single the quantity is twice the size of the union of O and two
  translates of O. Equal translations give simple overlaps. Unequal
  translations add directed triple information.
* For Double use (0,h,0,h,t,t+h). The first four impressions saturate O.
  The reading before calibration is
  `4n + 34 − 2(|O ∩ (O−t)| + |D ∩ (O−t)|)`.
  For any proposed O this fixes the required size of each D intersection.
  Reject impossible sizes. A zero forces D outside the shifted set, and
  a full intersection forces D inside. Enumerate the remaining placements
  and check every intersection exactly.

Enumerate quotient rows as bytes. Translate to put a numerically maximal
cyclic rotation of any row first, allowing all rotations of the other
rows whose maxima are no larger. Enforce the total occupancy using the
last row. After filtering, break ties by the largest translated mask
pair among representatives with the same first byte. This covers each
translation orbit. Quotient translations lift to full torus translations.

For Single place the 17 − n doubles in O in all possible ways. For
Double these are already known per candidate. Each of the 2n − 17
singleton pairs has a binary orientation. Fix the first such orientation
using translation by h, leaving 2^(2n − 18) choices. The largest fiber
for Single is 430,080 shapes. Recheck all extra markers and mixed lines
on the full mask. If O is periodic in Single, minimize each oriented
mask under the remaining translations preserving O, restoring the
orientation convention after each shift. For Double any nonidentity
quotient translation preserving O and D would partition their total
weight 17 into even orbits. This is impossible. With no truncation,
`hypotheses_complete` means the full calibrated mask support modulo
translation. A projected bank is an intermediate superset and does
not get that flag.

When many projections survive, seek high reply entropy on paired
probes. Once the full bank fits, use an independently generated menu
of 1,024 ordinary legal words and at most 768 compatible masks for the
entropy estimate. Selection among multiple masks estimates one-division
success on 320 independently generated lines with half walks. It
compares a single fitted graph with the conditional responses, using
at most 768 candidates. This in-search estimate is optimistic and has
no optimality guarantee. After reaching a unique mask, choose from
the menu to minimize the worst unrounded extrapolation error at the
two extreme long-run quantities after a least-squares update. Only
the actual purchased responses enter the deployed head.

## Identifiability with the entire legal menu

This separate argument costs far more than the two budgets. It rules
out an exact full-menu alias with differing long-run responses.

Normalize the sign from the opening. For Single the mean of m(0,t,u)
minus 17 over all 4,096 ordered pairs of shifts is
`47(4096 − 47²)/4096`. Each of the 47 positions outside the initial
stamp receives ink for 4096 − 47² ordered shift pairs. With
`8(y − y₁) = A(m − 17) + ε − ε₁`, the rounding remainder ε lies in
[−3,4]. The possible intervals for the mean left side at distinct
integer A are disjoint because the mean quantity difference exceeds
14. The first answer then fixes B. Double already fixes both at the
opening. The marker separates both modes from the cheap controls.

Let f be the binary stamp indicator. Single unions on pairs and triples
determine every triple intersection by inclusion-exclusion. Double
on three impressions gives 51 minus the number of triple intersections.
Thus both yield the full function
`T(t,u) = Σₚ f(p)f(p−t)f(p−u)`.
For the finite translation group its Fourier transform is a product
of three stamp coefficients at frequencies summing to zero, for example
`F(−k)F(−l)F(k+l)` with negative exponents in the transform. Each
coefficient is a sum of 17 eighth roots of unity. Writing it as a
polynomial in a primitive eighth root shows it cannot vanish. Otherwise
the monic minimal polynomial X⁴+1 would divide that integer polynomial,
forcing its evaluation at 1 to be even.

Two indicators with identical T therefore have a well-defined nonzero
ratio of Fourier coefficients. Its value at zero is one, and setting
one frequency to zero shows that the ratio has unit magnitude at
every frequency. The triple products then imply that the ratio at
k+l is the product of its values at k and l. Such a character of
the finite frequency group is precisely the phase factor of a common
translation. Fourier inversion completes the argument.

Pair evidence alone admits aliases. The synthetic fixture in
`test_quotient.py` and its central reflection have identical two-way
overlaps at all 64 shifts. The line [0,1,4] gives 38 versus 37 on
Single and 50 versus 51 on Double before scale. A second synthetic
fixture gives two disjoint impressions and equal 34-unit readings.

## Costs and limitations

The 40 trajectories used 1,280 resets, terminal replies and words,
4,988 positions and 9,976 coordinate settings. The recorded acquisition
and two fresh solves used 17.30 process seconds in total, at most 1.33
per case on the collection machine, excluding separate grading.
The native scans attempted 430,145,742 occupancy representatives for
Single and 453,316,098 for Double, counting duplicates before final tie
breaking. Double tested 3,765,285 placements. They expanded 13,857,792
and 927,744 full masks respectively across acquisition and fresh solves.
These work counters omit some Python loops and memory traffic. The
clock provides an environment-specific measurement.

The solver caps each projected pass at 250 million attempted placements
and 1,048,576 records before reservoir sampling. Full
expansion waits above two million possible lifts or above 2^20 retained
records per profile. One Single acquisition postponed expansion for a
further paired query. No reservoir, placement cutoff or fallback was
used. The unresolved projected path may use bounded rejection sampling
or fail to separate hypotheses. The runner preserves failures with a recorded fallback. The method requires its structured
schedule. It does not promise reconstruction in 32 purchases for
arbitrary stamps. Menu, synthesis and extrapolation choices depend
on the fixed random generator and numerical implementation.

Both the public host and public D01 modules are shared with other
methods. The runner recompiles both locked selections, checks program
digests, compares scalar and batched VM counts with direct deposit
arithmetic and records all three grades. Single uses 128 nodes, 16 cells
and 5,376 gather entries. Double uses 256 nodes, 32 cells and 13,824
entries, reaching both node and cell limits. The author of this
challenger also ran the pilot. Digest replay checks the stored evidence
and cannot independently authenticate collection chronology.

## Reproduction

From the evidence directory with NumPy and a C++17 compiler, use a
fresh output directory. Omit the optional x86 popcount flag on other
architectures. The timing file will vary.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export COATING_QUOTIENT_LIB="$(mktemp -d)/quotient.so"
g++ -std=c++17 -O3 -mpopcnt -fPIC -Wall -Wextra -pedantic -shared coating/review/quotient.cpp -o "$COATING_QUOTIENT_LIB"
python -m unittest coating.review.test_quotient
out=$(mktemp -d)
python -m coating.review.quotient_panel lock "$out"
python -m coating.review.quotient_panel grade "$out"
cmp "$out/quotient_locks.json" coating/review/quotient_locks.json
cmp "$out/quotient_grades.json" coating/review/quotient_grades.json
```

For a single chronological acquisition use
`buyer = quotient.Buyer()` and
`word, work = buyer.buy_with_stats(words, replies)` after the two
mandatory openings. Both prefix selections call
`(law, tile), work = quotient.solve_with_stats(words, replies)`
without accessing the buyer. The separate scoring step requires all
40 transcripts and both locked choices first.
