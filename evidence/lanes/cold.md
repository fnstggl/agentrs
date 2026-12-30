# A functional challenger for lane routing

`cold.solve(rows)` takes only normalized triples of previous batch, current
batch and paid reply. The zero measurement and polarity refit stay with
the caller. The return values are a serializable specification and work
counters. `cold.predict(spec, waves)` and the last eight integers from
`cold.build(spec).run(encode(waves))` give the same raw priorities.

## Threshold inference

At each threshold from one through seven mark the input lanes reaching
it. Min and max become intersection and union of bits. The subset map
is monotone and preserves rank, the number of active lanes. A scalar
priority is the sum of its seven threshold bits.

An input symmetry hypothesis is one of 105 partitions into unordered
pairs. Exchange within each pair makes four counts in {0,1,2} sufficient.
For a hypothesized partition of outputs, sort any delayed pairs to
erase their dependence on the earlier wave. The resulting output
subset function G must satisfy

    |G(s) minus G(t)| <= sum_i max(0, s_i - t_i).

Indeed G of the componentwise minimum is contained in both output sets
and its cardinality is fixed. The solver tests this inequality across all
observed threshold pairs, including incomparable ones. A repeated batch
identifies the low and high sides of candidate output pairs whenever
their values differ. If every experiment repeats its batch, prefer
immediate sorting since the two classes give identical replies.

The eight indicators that a count reaches one or two suffice to express
the first sorted outputs. Two more comparisons give at most four such
arguments per lane just before the last decision. Allow **every**
nonconstant monotone function of up to four indicators. After
deduplication on the 81 states this gives 2,876 functions, including
three-way majority. Each final pair reveals the sum of its two hidden
bits at all observed thresholds regardless of swapping. Index candidate
functions by their bits at states where this sum is one, and require
complements there. Both functions must agree with any observed zeros
and twos. For delayed pairs test both assignments of the two functions
by comparing their previous scalar sums strictly and applying that
decision to the current sums. The other output follows by conservation.

Join the four pair-sum tables to match the total rank at **all 81**
states. The join packs 81 digits in base sixteen with at most eight
units per digit. Every surviving solution predicts an entire increasing
chain of nested sets, hence preserves the input multiset, including ties.

## Selection, limits and execution

Prefer assignments with fewer pre-final functions lacking a plausible
counterpart. Two ordered functions can be counterparts if their sum
table equals the sum of two monotone functions of at most two indicators
each. This local test leaves 1,052 individually eligible functions. It
requires no consistent matching of counterparts, internal wiring, or
realizability proof. Next prefer fewer effective delays. Drop delays
that can never trigger. Resolve remaining ties by complete-vector
agreement with the other finalists on a fixed unlabeled design of 128
permutation pairs and 64 pairs with replacement. Break ties by the
lexicographic specification. Counts refer to distinct table and lag
specifications reached by the search. They do not estimate posterior
mass or count physical programs.

An exact match to the original rule returns it immediately with
`original` true. Search failure sets `empty` and returns the same
original rule. `capped` reports any truncation. `skipped_pairs`
counts candidate lists exceeding 32,768 before the lag check.
`skipped_joins` counts joins exceeding a 200,000-entry build side or
the cumulative two-million combination limit. `local_cap` marks
truncation at 500,000 local tests. `model_cap` marks 4,096
specifications or 100,000 completions. Other counters report
configurations, distance inequalities, function tests, lag checks,
joins and model evaluations on the agreement design. The cached
function dictionary and agreement inputs are task-wide constants.

The artifact has one byte for each binary subset, shared across
thresholds. It accepts a sequence of encoded batches, each lane exactly
once in the prescribed order. The emitted D01 program accumulates seven
eight-bit masks. It reads one Boolean output per lane and mask, sums
the seven bits and commits up to two strict comparisons before clearing
the masks at each wave boundary. This handles all four waves within
183 nodes, nine cells and 15,158 static charge. It stores no answers
indexed by a full priority vector or sequence.

From the evidence directory run `python -m unittest lanes.test_cold`.
These tests use unrelated local fixtures. They cover monotonicity,
rank, three-way majority, duplicate-wave ambiguity, tied and reset
events, interpolation, empty fallback and serialized D01 execution.
