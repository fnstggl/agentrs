# Pooled legal probes and information limits

A separate conventional baseline for the [alias screen](plan.md).
The solver was developed with synthetic fixtures before any group
results. It receives only a measurement callback, or a chronological
prefix for a fresh decision. Its prior, token semantics and practice
line distribution come from the public specification. It has no
training step. It reads no hidden contexts, random seeds or assessment
examples.

## What a single reading can say

Write x and y for the trigger bits of two legal context masks.
Copy B from A with the first mask, set A to one, copy C from B with
the second mask, set B to one and inspect C. Both changed laws return
x OR y in ordinary orientation. A final edit of B to zero instead
gives x AND NOT y. In Share, copy A to B, B to C, C to B, then B
to D with four separate contexts. Set A to one and inspect D. This
returns the AND of all four bits. The same line gives zero in
Subscribe. For both laws, a triggered and an untriggered copy from a
blank source leave all visible marks zero yet a subsequent edit of
the source can separate the outputs. The snapshot state alone loses
the distinction.

The finite classifier in `shape.py` fixes the inspected name as zero
and introduces all other names in their order of first use. This
enumerates operation streams up to simultaneous name permutations.
Treat each copy argument as a distinct Boolean variable, even when a
later experiment will reuse a mask. Maintain truth-table columns for
each current mark. For Subscribe, also track each destination's last
listening source with its enabling variable, clearing it on direct
Set. For Share, track pairwise object equality as four rows of truth
tables, replacing a destination's incident row and column on Copy.
Evaluate Keep and Clear in parallel. Delete variables unused by
both changed-law outputs, then minimize the two tables jointly over
all argument permutations.

The 566,090 visited patterns of length zero through five reduce to
89 signatures. These are symbolic templates prior to substitution,
so substituting specific legal masks can merge them further. A single
Subscribe output depends on at most two trigger variables and a Share
output on at most four. The per-length counts and a witness for
every signature are in `shapes.json`. Each witness uses triples
(destination, source, argument slot), with negative sources encoding
Set as minus one minus the value. A negative argument slot on a Copy
uses context zero. `test_pooled.py` checks every witness under all
Boolean assignments with a separate object-partition editor.

The deterministic port identifies an entire rule given sufficiently
many experiments. A test for exactly two raised flags succeeds iff
they form a positive pair. Then raise one of the four leftover flags
alongside that pair to identify its inhibiting flag. A source edit
and destination inspection give membership under both laws. Reversing
the final edit direction distinguishes Share from Subscribe on a
known positive mask. Clear can be tested by overwriting a marked
destination with a blank source using context zero. The orientation
comes from the opening. With nonzero bit noise every finite transcript
has positive likelihood and exact identification cannot be guaranteed.

## Buyer and single graph

The native prior builder recursively chooses the two partners of
the least unused flag, then one of the three flags as negative.
There are 1,247,400 equally weighted four-clause rules. The buyer
tracks both changed-law raw mistake counts for every rule, plus
Keep and Clear. Reversal changes a count e to n − e. Under a binary
symmetric channel with crossover 1/16, the likelihood of e mistakes
is proportional to 15^(n−e). The prior assigns equal weights to the
five public cases. After clearing common factors, each changed
law, rule and orientation has prior weight one. Each Clear sign has
weight 1,247,400 and each mass of ordinary or flipped snapshot has
twice that weight. All error-bin counts and posterior mass receipts
are integers. Sampling a bin by cumulative weights uses binary64,
so extremely rare bins may round away. The evidence score includes
all bins.

Every optional step considers 24,292 legal instantiations, including
all 4,096 masks for a common membership test and for each one-law
test with blank controls. Other forms receive a bounded random menu
including shared and complementary masks. For clean proposed bit A
and clean public-law practice bit Z, let p = 1/16 + (7/8) E[A]. The
expected reduction in the conditional variance of Z after seeing
the noisy bit is

    (7/8)^2 Cov(A,Z)^2 / (p(1−p)).

This follows by projecting Z onto a single binary observation. The
buyer estimates that quantity across simulated histories. Its merit
is normalized channel information multiplied by one plus three times
the mean reduction divided by mean practice variance floored at
0.02. Use 512 posterior draws and 64 lines for the first pass. Recheck
the leading 128 and each template's top candidate on 2,048 fresh
draws and 192 separate lines. This heuristic has no optimality claim.
The winning menu entry and its chronological prefix are recorded
before the response.

At a deadline, 3,072 conditional draws predict 1,024 separately
simulated histories. Evaluate 1,280 proposed draws and four
representatives, including controls. Fit each displayed sign from
the actual paid prefix by the registered rule. Score by agreement
with the sampled conditional targets. Retain the best complete-rule
or control choice and try all proper clause subsets of the leading
32 changed candidates. Deduplicate within each pass. Only a strict
estimated improvement allows a partial replacement. This heuristic
can overfit the simulations. It executes a single graph in either
case. All latent worlds still have the original four clauses when
the mechanism is changed.

The solver exposes `probe(ask)`, whose `x`, `y` and `events` retain
the paid words, replies and action receipts. `choices` holds the two
locked decisions. `work.decisions` records each full choice, simulated
hits, fitted orientation and work counts. `fit(x,y)` reconstructs
the posterior from arbitrary legal scripts and returns a single
candidate and its bill. Candidate replay and sample ranking use
the same seeds across cases at each prefix. The two paths agreed on
independent synthetic examples. Measured synthetic 32-reading time
was about two process seconds for a control and four to five for the
changed examples on the development CPU. Work counts include every
full posterior update, estimated utility cells and decision lines,
excluding some Python bookkeeping and native bit arithmetic.

## A converse with adaptive feedback

The capacity per purchased bit is at most 1 − H₂(1/16) = 0.66271
bits. A uniform four-clause trigger has 20.25049 bits of entropy.
A sharper finite bound uses all possible transcripts. Give the
procedure the true display orientation and condition on both common
openings, which are independent of the rule. Let n be the remaining
14 or 30 readings, M the number of possible targets and L the maximum
list size. Condition on the procedure's private random tape. For
each target the n error bits are in bijection with reply transcripts,
even under adaptive acquisition. Thus at most L·2^n target/error
pairs can receive credit. At error count k there are M·C(n,k) pairs,
each with probability 15^(n−k)/(M·16^n). Sum the largest probabilities
first, including any partial shell. This is `shell` in
`pressure_bound.py`. It applies also to arbitrary legal pooled probes.

| Maximum recovery probability | 16 paid | 32 paid |
| --- | ---: | ---: |
| Exact rule with timing supplied | 0.005322 | 0.728545 |
| Exact rule and timing jointly | 0.002661 | 0.688841 |

These upper bounds round up. Recovery and clean predictive accuracy
differ. To bound the latter, use the Hamming distance between the
trigger truth tables on the 4,096 equiprobable masks. Flag relabeling
acts transitively on rules of a fixed clause count. One representative
per count therefore suffices to measure the sizes of all balls against
the full prior. The complete four-clause table contains 1,695 ones,
and the smallest positive distance between two full rules is 588.
There are 386 different distances between full rules.

For any radius r, replace L in the previous shell bound by the largest
number of full targets within r of any permitted center. This bounds
the probability of error distance at most r. Integrate one minus
these bounds to obtain a lower bound on expected distance. The
implementation uses exact integer counts and rational probabilities.
For the flexible set of zero through four clauses it first takes
the maximum cumulative ball size at each radius. The zero-clause
center includes every rule by distance 1,695, hence this also bounds
distance clipped there. The resulting lower bounds on expected
fractional trigger disagreement are 0.21514 at 16 and 0.03729 at 32.

The public longer history law has 43 source-edit endings and 43
destination-edit endings per 128 lines. On a source edit, if the two
trigger bits differ, one prediction follows the fresh fair mark and
the other is independent of that mark. Disagreement then has probability
one half, irrespective of all earlier history and display signs.
The same statement holds for a destination edit when comparing two
Share rules. For a true Share evaluated against Subscribe on this
second direction, the latter follows the fresh mark iff the source
was already listening to the destination. That condition is independent
of the fresh mask. The probability of differing dependence is therefore
at least 1,695/4,096, the smaller trigger marginal. A static baseline
is the never-triggered case for this argument. Thus either candidate
timing obeys the flexible clipped-distance bound for each true mechanism.

For an arbitrary predictor outside the supplied graph family, decode
to its nearest full rule under expected output disagreement, supplying
the correct mechanism and orientation. By the triangle inequality
the original predictor's disagreement is at least half the disagreement
of this decoded rule. Combine that inequality with the complete-rule
distance bound. All arguments concern population expectation over
independent public draws and a predictor of one history from a fixed
prefix. They are not bounds on any realized panel.

| Population accuracy ceiling, rounded up | 16 paid | 32 paid |
| --- | ---: | ---: |
| Supplied graph, Subscribe | 0.963862 | 0.993737 |
| Supplied graph, Share | 0.927724 | 0.987473 |
| Unrestricted, Subscribe | 0.980912 | 0.996457 |
| Unrestricted, Share | 0.961823 | 0.992913 |

The 90% target remains possible under these bounds. They do not
establish a practical ceiling for clean prediction.

## Replay

Use C++17, Python and NumPy 2 or later. The native array interface
is internal and expects the layouts constructed by `pooled.py`.
From the evidence directory run the following.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export ALIASES_PRESSURE_LIB="$(mktemp -d)/pooled.so"
g++ -std=c++17 -O3 -march=native -fPIC -shared aliases/pooled.cpp -o "$ALIASES_PRESSURE_LIB"
python -m unittest aliases.test_pooled
out=$(mktemp -d)
python -m aliases.shape > "$out/shapes.json"
python -m aliases.pressure_bound > "$out/pressure_bound.json"
cmp "$out/shapes.json" aliases/shapes.json
cmp "$out/pressure_bound.json" aliases/pressure_bound.json
```
