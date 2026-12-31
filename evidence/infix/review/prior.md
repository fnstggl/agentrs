# Independent cold comparison on partially known dictionaries

Run from evidence. This implementation uses C++17 with the compiler's
128-bit integer extension for exact counts above the 64-bit range.

```sh
export INFIX_PRIOR_LIB="$(mktemp -d)/libprior.so"
g++ -std=c++17 -O3 -march=native -fPIC -shared infix/review/prior.cpp -o "$INFIX_PRIOR_LIB"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v infix.review.test_prior
```

`prior.fit(x,y,limit=512)` returns ranked candidates and a receipt.
Each candidate is a style and a list mapping 21 buttons bijectively to
operation and binding codes. The first is the proposed single program.
`flags` applies the fitted reversal, `errors` reports both absolute losses,
`costs` takes the smaller and `weights` gives normalized voting weights.
`prior.predict(candidates,flags,x)` executes packed expressions of up
to 12 operations for diagnostic use. Fitting accepts 1 to 32 expressions
of up to five operations. Only expressions and their replies enter fit.

## Counting before full identification

Work independently for each style and reversal. Literals check the code.
Single-operation observations restrict the function domain of each key.
For multi-operation constraints, order the active keys by adding the
constraint with the smallest estimated number of new assignments. Test
a constraint as soon as all of its keys are assigned. Untouched buttons
come last.

A dynamic program counts unary-compatible semantic completions. The
state is seven remaining counts c, each in 0..3. The next key index is
21 minus their sum. Start with one way at the empty state and add the
counts after consuming one copy of each admissible function in turn.
There are only 4⁷ states. In the two structured styles, each surviving
partial dictionary has that many semantic completions times the product
of the remaining c factorials, one bijection to available tiers per
function. In immediate mode tiers never affect a reply, so assign them
canonically by key order and count all 6⁷ possible tier permutations.

The traversal assigns each active key one admissible function or one
available concrete code, discards impossible unary completions and
checks all newly closed expressions. For an uncapped traversal every
solution follows one unique path. Remaining keys at the end are covered
by the dynamic counts without enumeration. For example, with 15
different isolated calibrations there are 6! divided by the product
of remaining factorials semantic completions. Multiply by 6⁷ for
ordered dictionaries per style. All three styles give the same
calibration replies in the absence of compound expressions.

Each stratum allows 4,194,304 attempted edges and 320,000 surviving
partial assignments at each depth. If either limit interrupts a layer,
discard the entire partial layer. Draw 32,768 independent completions
from the last fully constructed layer, with prefix probability
proportional to completion count. Within each prefix choose a uniform
semantic completion by dynamic counts and uniform unused levels for
structured keys. Reject violations of remaining expression constraints.
Accepted draws have the desired conditional distribution. The estimated
stratum mass is the preceding exact mass times the acceptance rate.
A stratum with no hits can still contain real solutions.

## Selection and interpretation

Assume a uniform mixture of the five kinds for one isolated device.
In units of 1/(10 × 21!), each compatible signed ordered dictionary
contributes one and each compatible installed convention contributes
2 × 21!. The installed behavior also appears in immediate mode.
Identical canonical programs are merged, preserving both contributions.
For only replies of three, both fitted losses agree. Use positive
orientation and fold the common factor two from the counts. This
case does not identify the prediction orientation under that prior.

The independent comparison uses its own reproducible random streams.
Expand a completed stratum exactly up to the per-stratum limit. For
larger strata use that many uniform conditional draws with replacement.
For incomplete strata keep up to the limit of accepted draws. Give a
stratum's entire mass to its representatives in equal shares before
merging repetitions. `masses` gives exact intrinsic prior numerators
for the individual representatives. `weights` also represents omitted
alternatives through sampling and can differ from normalized numerators.
A shared bank of 1,024 separate random expressions uses 256 each with
6, 7, 9 and 12 operations. Choose maximum estimated terminal agreement
against the weighted bank, then greater represented mass and stable
index for ties. This approximate decision is a separate comparator
from the registered direct sampler. The same sample both estimates
the distribution and supplies candidate actions.

`complete` certifies ordered counts. `full_support` additionally requires
an exhaustive nonempty returned bank. `posterior_complete` also excludes
unresolved signs. Distinct canonical programs can still coincide
behaviorally. `strata` records the active and reached depths, frontier
sizes, dynamic terms, attempted edges, failures, cap flags, draws,
acceptances and counts. `paid_checks` and `mock_rollouts` count expression
executions outside traversal. If no consistent program is retained,
fall back to the installed rule fitted on all paid replies and report
`fallback`. An incomplete result cannot establish absence or an upper
bound.

The test `test_incomplete_backoff` preserves a failure outside the
scheduled designs. Generate `fixture(794163,'priority',21,n=32,known=10)`
and call `fit(x,y,limit=64)`. The ten isolated calibrations followed by
21 dense five-operation expressions include a planted solution. Sampling
from the capped search returned no hit, and the fallback had positive
loss. A separate synthetic case with ten calibrations and five compound
expressions retained consistent draws under the same caps. No development
or fresh scoring records were used to construct these tests.
