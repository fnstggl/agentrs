# Reverse alignment control

These independent conventional routines take public transcripts. The buyer calls the same
inference code on prefixes but saves no hidden state for a later fit. Each fit reads a
fresh transcript. All orders in the synthetic checks below came from a separate scalar
program. There is no practice pretraining or access to scoring words.

From the evidence directory on x86 with SSE4.1, use

```sh
mkdir -p work/.cache/align
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC align/review/rival.cpp -o work/.cache/align/rival.so
python -B -m unittest align.review.test_rival
python -B -m align.review.rival_check
```

`ALIGN_RIVAL_LIB` may specify the shared library. The synthetic receipt includes
machine-dependent CPU seconds and peak RSS. No solver or buyer decision uses a clock.

## Information and support

At length eight a score of eight requires eight matches in order under either law.
The set of such words equals the Cartesian product of the eight acceptance sets.
Its projections therefore recover the entire reference. Appending a symbol outside
the last acceptance set to any of those words leaves Skip at eight and Edit at seven.
This separates every two-law pair with the same reference. The magnitude separates
structural cases from all keys. Each compatible display sign has strictly positive
likelihood on some such witness and opposite signs give distinct response laws.

This is behavioral identifiability. A finite noisy transcript can still be ambiguous.
Under the independent prior in the plan, condition on a paid prefix known to be
structural and let p index its posterior over unsigned law-reference combinations.
This calculation assumes a randomized or deterministic policy using the prefix and
independent randomness only. A single frozen raw vector, even with an arbitrary
later sign refit, incurs at least

```text
min(256 * .1 * .08^7, 2048 * .1 * .08^8) * (1 - sum(p^2)) / 44
```

expected fraction of incorrect ticks on the stated fresh distribution. Distinct
references differ on at least 256 eight-stroke prefixes, since each accepts 256 and
their intersection has size at most 128. Equal references under opposite laws
differ on at least 2,048 nine-stroke prefixes. Each specific prefix of length k
has probability at least .1 times .08 to the power k−1. For two independent posterior
draws and the same fresh word, any magnitude disagreement costs at least one tick
between the two predictions. Divide by twice 22 and average. This positive bound is
very small. Multiplicity alone does not show a material ceiling below .95, a loss
on a particular judge, or that a different buyer cannot succeed.

## Reverse search and proof

For each sign, normalize the observations to y. All scores must be within one of y.
A constant prefix on letter a has score min(t,c[a]) where c counts the reference
positions accepting a. Filter such counts for every observed initial run and require
their sum to be 16. Up to 32 count vectors are traversed separately, ordered by a
proxy based on count factorials and initial-run likelihood. When a 33rd occurs the
search instead uses each letter's maximum possible count and includes every order
in the search. This relaxation only changes pruning. Fixed-count traversals score
fully constant words once without revisiting them in the tree.

For each of Skip and Edit let b be the incoming skip penalty and F[t,j] the clean
score on t strokes and j positions. F is bounded by j and by the number of available
matches ignoring order, sum over letters of min(prefix occurrences, remaining
reference count). Its consecutive changes lie in [−b,1] by the dynamic recurrence.
At j=8 intersect those caps with y+1 and tighten over time using both slope
inequalities. Given an upper envelope H on column j+1 and the chosen pair there,
the previous column j is bounded at t by both H[t] and H[t+1] minus the match
indicator for the next stroke, when that next stroke exists. Apply availability
and slope bounds again. Negative envelopes kill that branch. Replaying the chosen
suffix from this upper vector bounds the final scores above, by monotonicity. Kill
any branch falling short of y−1. The all-zero left boundary at j=0 gives the true
score vector after replay. The upper conditions are sufficient there because the
tightened H also bounds the incoming skip term. Thus every surviving leaf has the
required residuals. The byte-vector implementation evaluates a word with time zero
and twelve actual ticks in parallel.

The recursion visits every compatible ordered reference exactly once per sign and
law when completed. A pair must draw from two available letters. In fixed-count
mode any letter needed in all remaining slots must occur now. In relaxed mode unused
capacity is allowed and every observed word participates. Test the 20 signed key
hypotheses separately. With E nonzero residuals, each surviving likelihood is
proportional to 2^(-E). The prior factor, omitting a common 1/5, is one per zero-key
sign, 1/18 per nonzero key and sign, or 1/(2 × 45^8) per dynamic sign, law and
reference. Adaptive questions add no likelihood factor conditional on earlier
responses. Support counts concern only this prior, which has constant penalties.

## Action and decision

After the two required orders, strokes 2 through 9 each receive an eight-repeat
prefix and four distinct other letters. Three shuffled coverage orders follow.
From order 14, generate up to 176 proposals per step using random orders, words
containing a sampled exact reference path and mutations of the current best.
For two candidate clean reply vectors the Bhattacharyya coefficient is the product
over ticks of 1, 1/sqrt(2), 1/4 or 0 according as the absolute gap is 0, 1, 2 or
larger. Maximize mean one minus this coefficient over independent posterior draws.
The forecast digest covers the 12 by 17 signed clean score histograms in row-major
order with score −8 first and rounded billionth weights. The order commitment hashes
the preceding words, replies and chosen word using compact JSON before the callback.
If the bank is singleton a random validation order is still paid.

`solve(x,y)` returns a single reference or key and its receipt. Include the largest
mass hypothesis and maximize predicted exact agreement among representatives on
96 independent synthetic words drawn from the plan's word law. For this comparison
fit the sign of each candidate by paid dot product, positive on ties. The logged
sign on a hypothesis denotes its modeled data sign. Deployment fits its own head.
Agreement estimates are finite approximations. A deterministic stratified reduction
uses up to 96 weighted representatives for buying and 256 for fitting. Its accuracy
depends on traversal order. Even an exact prior census does not prove optimal choice.

There are 20 million pair tests or vector column updates per law and sign per fit,
1.5 million per decision before 16 and 4 million thereafter, checked between pair
extensions. Ordinary search also stops at a 120,000-item bank. A cut launches 24
annealed restarts of 4,800 attempts each for a fit, four of 1,400 for a purchase.
They edit endpoints, exchange pairs and reverse intervals, preserving counts when
enumerated. The relaxed version permits free endpoint changes. Rescue energy is
the number of nonzero residuals plus twelve times excess absolute error beyond one.
Combine distinct feasible discoveries. If none survive, approximate with the best
soft endpoint of each restart at temperature three. A missing result defaults to
the starting predicate. The signed counts in the ordinary log are tree hits only.
A false `complete` flag rules out treating the retained mass as the full posterior.
`census(x,y,limit)` separately counts exact leaves by loss, without the bank cap or
rescue. Its resource cap can be raised for analysis. A cut gives partial counts and
its top weight is normalized only on observed leaves. Larger diagnostics are outside
the priced decisions.

## Disjoint engineering checks

The reduced test fixes counts with alternating extreme residuals on the last two
constant ticks. One letter occupies all eight positions and the other endpoints have
multiplicities 5, 2, 1. Full brute force checks 168 assignments per law and both true
signs against the native support and loss histograms. Other tests cover known cuts,
prefix replay, control fits and explicit distinguishing words.

The synthetic receipt includes eight paired references on the active buyer, three
of those on two alternative designs and three key controls. On the active design the
selected ordered reference matched in 13/16 at 16 orders and 16/16 at 32. All 32
of those searches finished, with singleton support in 6/16 then 16/16. At 16 one of
six searches on each alternative was cut. Every synthetic fit found a hard-compatible
candidate. Maximum observed CPU was .171 seconds per active buyer and .428 per cold
fit on this machine. This fixture measures recovery and work. It supplies neither
a general runtime guarantee nor a graded deployment result.
