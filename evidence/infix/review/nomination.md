# Independent replay of infix nominations

From the evidence root, with the public acquisition records restored, run

```sh
export INFIX_REVIEW_LIB="$(mktemp -d)/nomination.so"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -O3 -std=c++17 -fPIC -shared infix/review/nomination.cpp -o "$INFIX_REVIEW_LIB"
python -B -m unittest -v infix.review.test_nomination
python -B -m infix.review.nomination infix/.cache/public/acquire
```

Compare the result with [nomination.json](nomination.json). The reader uses the
recorded measurements as given. Each decision sees only one prefix. Identical
prefixes share reconstruction work and all receipts are checked separately.
There are 18 distinct early, 50 fixed late and 50 active late prefixes.
The totals below count decisions, including repetitions.

| Measurement | Early | Fixed late | Active late |
|---|---:|---:|---:|
| Verified decisions | 80 | 80 | 80 |
| Installed atom retained | 32 | 32 | 32 |
| Fully represented support | 0 | 80 | 80 |
| Single canonical model | 0 | 7 | 80 |
| Largest canonical support | 403,108,560 | 303 | 1 |
| Both approaches chose the same model | 32 | 62 | 80 |
| Tied positions in the conditional bank, cases | 36 | 3 | 0 |
| Ties between distinct conditional models, cases | 0 | 3 | 0 |

An immediate dictionary is represented by assigning successive occurrences
of each function to levels zero through two. The 6⁷ permutations of these
levels retain their prior weight. A canonical count describes distinct
tables after this convention. A pair of tables could still agree on every
expression in some test set. Repeated bank positions explain all early
top ties. The installed atom uses a direct dominance test and bypasses
the conditional agreement calculation.

## Reconstruction

The literal fixes the sign. The ordered isolated responses reveal 15, 21
or 20 meanings in the three phases. With r functions missing and cᵢ copies
of each missing function, there are r! / ∏ cᵢ! assignments of meanings.
Every assignment has 6⁷ ordered levelings per style. The two installed
conventions each have mass 2 × 21! in these units before conditioning.
The literal excludes one of them.

At 16 the reader reconstructs both streams. It uses the registered NumPy
shuffle and permutation indices for the conditional bank. For the other
bank it uses the same standard 64-bit generator and bounded draws as the
native candidate, computing suffix counts by multinomial arithmetic.
A possible next function owns cᵢ/r of the remaining assignments. Initial
isolated positions still consume draws. Small immediate strata are
expanded in semantic lexicographic order.

Late measurements leave a single semantic sequence. A separate C++ reader
evaluates each level assignment against the compound measurements until
the first contradiction. The expression tree splits at the rightmost
weakest operator, except that pending level zero takes the leftmost such
operator. This checks the conditional survivor index hashes and first-failure
work. The native solver's surviving rows can be recovered in its traversal
order by sorting the exhaustive survivors lexicographically by binding
codes in greedy variable order. Every observed late stratum fits under
512 representatives. This replay rejects larger late strata.

The reader independently verifies all retained programs on paid evidence,
recreates both sets of synthetic long expressions, and recomputes weighted
agreement from response histograms. Conditional votes use integer arithmetic.
Native votes use floating point and merge repeated models before voting.
The check covers both bank digests, the complete conditional receipt, native
signed counts, retained sizes, sampling flags and draw counts, normalized
weights, intrinsic masses, errors, flags, utilities, ranking hashes, winning
values and all selected model descriptions. Tests exercise tree and stack
agreement, a contradiction with a known surviving fraction, ties, malformed
input and mutations of the ranking, counts and choice.

## Scope

These are checks on recorded device evidence for the stated prefix formats.
The review uses separate evaluator, enumerator and decision code with shared
random stream specifications. The reviewer supplied the active buyer.
Inputs, device replies, graph serialization, actual grading, internal native
traversal work, timing and execution isolation are outside this check.
Full support still leaves a finite simulated agreement objective.
No test targets or other devices inform a reconstructed decision.
