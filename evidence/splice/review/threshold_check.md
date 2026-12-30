# Independent conditional refit check

Enumerate all 3^9 named transition tables in increasing base-three index
(first cell least significant). On each table the 16 observed terminal
bits determine a partial decoder. Enumerate every filling, including
bits on unreachable states. Only the original 16 replies are drawn from
the test device. All later and goal replies come from this conditional
support, with multiplicity. Group by the later reply vector and sum the
goal margins. For each later vector, take the earliest feasible table,
refitting observed terminal labels and using the global majority with
ties zero elsewhere. This choice needs only the 32 replies and words.
The assessment inputs play no role in the choice.

The independent counter checks the support, branch count, denominator,
first-program correct mass, unrestricted best vote, per-goal threshold
upper bound and number of strict threshold deficits on all 32 cases.
It does not check the additional projected solver, timing or graph bytes.

## A stronger relaxation

For each nonempty subset of m later words, a refitted state has an
early signed count c between minus the observed zeros and the observed
ones. Its first positive late count t satisfies
m − 2t + 1 ≤ c ≤ m − 2t + 2, allowing boundary tails via the nearest
equivalent integer. Each goal can also take a constant supported by an
early bit, or global fallback. Maximizing separately gives the
`feasible` upper bound. This still allows the same word to vote in
different states.

For a joint upper bound, let B(g,S) be the best correct mass for goal g
using a subset of S, including those baseline options. Compute B by a
subset maximum transform. Give g a free baseline

    F(g) = max over S of min(B(g,S), B(g,complement S)).

For each nonempty subset T, maximize over a **single** feasible
threshold the sum across goals of positive excess over F. Call that
gain D(T). Every actual state with later support T produces just one
threshold. Different states have disjoint nonempty supports. Therefore
total correct mass cannot exceed sum F plus the best sum of D over a
partition of the 16 positions. The recurrence tries every block
containing the least remaining position. Unused positions can be filled
with singleton blocks of nonnegative gain. Two disjoint classifiers
cannot both exceed the same F, so the calculation also stays below the
individual feasible bound. It relaxes the shared budget of early labels
and makes no claim that the maximizing mapping exists.

One fixture reverses the single varying late bit. The unrestricted vote
is perfect while no increasing threshold exceeds one half. Another
requires sharing one late word between a copy and an OR. Its two
individually perfect classifiers give a joint bound of 224/256.

## Interpretation

Across 925 branches, conditional means were 93.4071% for per-goal
early votes, 97.3700% for the original relaxation, 97.3689% with
feasible counts and 97.0122% with shared-state constraints. Fresh
first-compatible reached 98.1218% and unrestricted votes 98.4465%.

Each case receives equal weight after integrating over compatible
device pairs. This is a conditional expectation for the fixed word
designs and three-state law. It permits advance knowledge of later
words in the upper bound. The simple upper bound already lies below
the feasible fresh first-program rule. This rules out matching that
fresh expected score by a frozen deterministic mapping with this
head, even if randomized independently. It says nothing decisive about
the realized scores, a different device distribution, adaptive word
selection or richer readouts.

From the evidence directory with a C++17 compiler run

```sh
python -m splice.review.check_threshold | cmp - splice/review/threshold_check.json
```

The additional mass arrays in the result are ordered by case index.
The digest covers all independently reconstructed integer records.
