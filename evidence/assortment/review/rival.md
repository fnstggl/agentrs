# Independent ranking search

From the evidence directory use the project Python and a single CPU thread.

```sh
mkdir -p work/.cache/assortment
g++ -O3 -mpopcnt -std=c++17 -fPIC -shared assortment/review/rival.cpp -o work/.cache/assortment/rival.so
g++ -O3 -mpopcnt -std=c++17 -fPIC -shared assortment/review/rival_probe.cpp -o work/.cache/assortment/probe.so
python -B -m unittest assortment.review.test_rival
python -B -m assortment.review.rival_examples work/.cache/assortment/probe.so
```

The second library only audits the earlier search budget. Keep both shared
objects outside the Python module directory. `ASSORTMENT_RIVAL_LIB` can
override the first path. Menu streams use the C++ implementation of shuffle.
`buyer(ask)` buys 32 orders. `solve(x,y)` uses the paid prefix alone. Its
return is a projected program and a receipt with the separate medoid program.
Run both through the normal compiler and fresh rotation head.

## Isolating the law

After the two required rotation tests, ask for the full set three times.
Let u and v have the largest two positive top counts. Use a final offer B
excluding u and the first two offers A excluding both u and v. Static
retains at least the original count for v. Sticky retains only items in A,
so the count for v is zero. With only one positive top choose v equal to
that top and B the full set. The same argument applies. If the response
is static and unanimous, remove each unanimous winner in turn until the
first split or seven known places. The solver also recognizes the two
fixed law probes and the conditional one or two probes used by Flow.

## Conditioning on the histogram

Enumerate the 40,320 rankings. Discard an individual choice pattern if
it predicts a zero-count bin anywhere. Group the rest by identical vectors
of paid choices, packed into two integers without approximation. Each
compatible six-person profile is a multiset of six such classes meeting
every histogram count exactly.

The cover search selects a remaining positive bin with the fewest available
classes. It tries each contributing class, decrementing its counts in every
order and excluding classes that would overfill a bin. When a branch
returns, its pivot class is barred in later sibling branches. A multiset
therefore follows the unique branch of its first available class covering
that pivot, including when the same class can be used repeatedly. This
proves the counting rule by induction over the six positions.

For class size s and multiplicity k the factor is s^k / k!. The product
over classes, multiplied by 6!, counts ordered iid profiles. `mass` is the
sum of the products evaluated in double precision. `leaves` counts visited
class multisets. `exhausted=1` is required to interpret this as complete.
When all static observations are unanimous the forecast mixes the
common-ranking prior with the iid prior in proportion to K/40320 and
(K/40320)^6, where K is the number of admissible rankings. A compatible
deterministic control with the observed shift has prior mass larger than
all remaining compatible cases together. The literal shortcut returns it
directly, without claiming a census.

## Caps, repair and identifiability

The search checks work at node boundaries. A fit allows 320 million mask
operations, 350,000 nodes and 120,000 leaves. A buying step allows
8 million mask operations, 350,000 nodes and 30,000 leaves. A node may
cross those thresholds. The buyer uses the visited mass on truncation,
or a seeded offer if no witness was found.

When a fit runs out of search work it uses a pairwise sampler instead of
treating a partial list as the posterior. If needed, repair starts with
whole-ranking best responses to count deficits, alternating with exact
pair completions. The 6 million single-position candidate limit is
checked after a sweep through available classes. Given four fixed
positions, each of the other two must use one of the two residual choices
in every order. Intersect those constraints by bitsets. Pack the sum of
both labels into four bits per order. Subtracting one permissible choice
has no borrow and gives the required partner signature. Weight each legal
ordered pair by the product of its class sizes.

These conditional updates preserve all current predicted counts. With
an exact seed the ideal conditional kernel preserves the iid posterior.
The code uses 256 burn-in pair updates followed by 1,024 records at
intervals of three. There is no guarantee of mixing or connectivity.
`chain_exact` reports only seed consistency. If repair fails, the sampler
preserves the best approximate counts and `chain_loss` records missing
units. `chain` marks this entire capped route. Modulo-index draws have
small finite-generator biases.

Distinct rankings can yield the same Static histogram on every input.
For instance, swap two suffixes below equal sets of already-ranked
items. Offers intersecting the common prefix use only that prefix. Other
offers see exactly the original two suffix choices as a multiset.
The unit test gives an example separated by Sticky offers 12,7,7.

## Buying and projection

The active menu includes all nontrivial final masks as repeated triples.
Sticky adds 384 random or enlarged-final triples. Previously paid actions
are rejected, including redundant final masks under Static. Menu duplicates
remain charged. Evaluate 224 conditional draws, using the empirical
histogram entropy and retaining offers within 1/sqrt(224) bits of the
best. The tiebreaker maximizes reduction in conditional mean absolute
disagreement between two posterior resamples. It uses all 255 masks with
their exact fresh weights under Static, or 128 balanced synthetic
six-offer tests under Sticky. Encoded forecasts store three bits per
raw bin and the frequency of each histogram. Each adaptive event commits
the prefix and proposal before the reply. Work counters cover screening,
branching, rejected menu entries, simulated offers and risk comparisons.

For any two six-count vectors, quality equals the sum of the eight
componentwise minima divided by six. Given the other five predicted
choices, adding one choice for item i gains the posterior probability
that the true count for i exceeds the current predicted count, divided
by six. Estimate these probabilities on 1,024 profiles. Evaluate the
sampled compatible medoid and then try improving its single deployed
program without a tape-consistency restriction. Count errors on the
paid prefix use the calibration offset, before the head is independently
refitted.

Static uses all masks at their fresh weights. For an ordering whose
remaining items are S, naming i first collects the gains on masks
contained in S and containing i. The remaining subproblem is S without
i. Subset sums and a 256-state dynamic program compute each whole-ranking
best response. Up to five starts and eight sweeps are used. Sticky uses
1,024 balanced synthetic six-offer cases, one sweep over all 40,320
rankings per position, then a cleanup sweep over individually compatible
rankings if needed. The last scan stores gains as floats, with double
accumulation. The final candidate is retained only on improved sample
quality. These are approximate in-sample decisions. They supply no
guarantee of better fresh performance.

## Separate synthetic evidence

`rival_examples.json` records 17 invented instances, with 512 new synthetic
six-offer tests per instance and two independently reconstructed prefixes.
The original 64 million mask budget failed to find any witness on a
32-order pair tape. The optional probe repeats that budget with the
current leaf cap. It finds no witness at 32 on four of six stress tapes.
Repair and pair updates produced compatible medoids in all twelve pair
fits, although eleven searches remained incomplete. In one Sticky fit
the projection added two units of paid absolute error. The table gives
means over the indicated synthetic cases.

| Schedule and mode | Cases | Medoid 16 | Projection 16 | Medoid 32 | Projection 32 |
|---|---:|---:|---:|---:|---:|
| Active Static | 4 | .968831 | .969401 | 1 | 1 |
| Active Sticky | 4 | .978678 | .979574 | 1 | 1 |
| Pairs Static | 4 | .849365 | .864095 | .909749 | .909261 |
| Pairs Sticky | 2 | .803223 | .815755 | .864421 | .860352 |

The three controls scored one. Buyer CPU was at most 0.514 seconds and
fit CPU at most 1.662 seconds, rounded up. Peak process memory was
82,180 KiB. The timings include the synthetic callback for buying and
exclude the external compiler, rotation fit and judge. They vary on
replay. Perfect finite grades do not imply all-input identity. These
fixtures use no development or reserved sources and establish no gate
or external approval.
