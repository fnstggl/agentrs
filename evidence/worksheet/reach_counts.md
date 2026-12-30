# What can still be learned from later sheets?

The first two constant sheets determine the result coding exactly.
Consequently a frozen expression with just this calibration has
**identical predictions at 16 and 32**. Any benefit of later sheets
requires structural reconstruction in a separate fresh fit.

## Reachability and blind ambiguity

[Exact counts](reach_counts.json) use 68 renaming patterns for three
ordered tests along a path. A pattern involving m distinct columns
has 8!/(8-m)! realizations. Marginalizing the four other tests gives
equal mass to each of 56 × 55 × 54 assignments on each path. The
eight paths have different outcomes along their three tests. Summing
over them gives 1,330,560 assignment and path pairs. This sum can
compute a mean number of leaves per tree. It does not treat the
eight leaves of a tree as independent.

* For current expressions, 22,848 paths are impossible. The expected
  number of dead leaves per tree is 68/495. The least positive branch
  probability on uniform rows is 1/256. A chained strict comparison
  of four entries attains it. The dormant swap example changes only
  the leaf on this chain and an unreachable leaf. The two formulas
  disagree exactly on rows with the chain, yet the blind uniform
  buyer fails to separate them with probabilities 0.645096 at 16
  and 0.390887 at 32. These are (255/256) raised to 8 times the
  number of sheets beyond the two openings.
* Summing `p × (1-p)^N` over paths of probability p, averaging
  over assignments, and using N random acquisition rows gives the
  expected fraction of fresh rows falling on **unvisited** leaves
  under uniform acquisition. It is 0.13179% at 16 and 0.01489% at 32.
  The rightmost path is visited on the openings and excluded.
  These quantities measure physical path coverage only. The paths
  are hidden, the openings carry no leaf identity, and even a
  visited path can give no discriminating information.
* For history the two sets of variables are independent. A path
  with three distinct tests gives a bipartite graph with three
  distinct edges. There is no cycle, and a directed path includes
  at most two strict edges. Starting all variables at one, raising
  bounds along that directed graph requires at most three. Thus
  every leaf is reachable even with all references positive.
  Exhaustive counting gives minimum mass 5/256 on the second
  uniform row and 5/144 conditional on every tested reference being
  positive before a uniform row. At reset only leaf 7 is visited.
  The conditional value is not the distribution of every later row.

Unreachable nodes are only one source of aliasing. The silent example
in the data has all leaves reachable. Its last two leaves sit behind
two opposite failed comparisons that enforce equality of columns
0 and 1. Swapping those leaves changes the syntax and preserves every
answer. Counting compatible trees alone can therefore overstate
uncertainty about the output.

## Fixed schedules cannot universally identify current expressions at 16

Each ordered choice of four distinct columns a,b,c,d admits the rare
chain a < b < c < d. A legal tree can place the chain on its leftmost
path and include a dead leaf elsewhere by testing b < a in the
other branch below the first comparison. All unused tests can be
filled by distinct valid pairs. The column at the rare leaf can
be swapped with the column at the dead leaf without any other effect.

To distinguish every such pair with a fixed schedule, the observations
on each chain must give all eight columns distinct value sequences.
With zero or one such row, two columns must coincide. A legal pair
using those two columns has identical transcripts, yet a fresh row
realizing the chain can distinguish them. In particular the four
chain entries are fixed to 0,1,2,3 and all other entries are free.

There are 1,680 ordered chains. A row with value counts n0 through n3
covers their product in chains, at most 16. At least 210 informative
rows are necessary to cover every chain twice. The 112 available
at 16 leave at least 784 chains covered at most once. This is a
worst-case obstruction for a fixed design. It gives neither a
population error rate nor a lower bound against feedback. At 32
the counting obstruction alone is inconclusive.

## A constructive 32 ceiling when little uncertainty survives

The [buyer](reach.md) splits at least one pair in any non-unanimous
bank. When the entire surviving support is present and remains
complete through refreshes, each new sheet eliminates at least
one behavior class regardless of the answers. With at most 17
classes at 16, this suffices for identification at 32.

[An optional schedule](reach_finish.py) gives a stronger conditional
test. Start from a bank of decoded trees and simple controls. Group
by agreement on a provisional list of witnesses. When two candidate
representatives agree on those witnesses, apply the exact two-path
oracle. Either merge equivalent representations or append a legal
witness separating them. The number of witnesses is at most one less
than the number of distinct functions. For current expressions each
witness takes one row. A complete support with at most 129 current
functions can therefore be distinguished within 16 more sheets.
For history, use at most one fresh sheet per witness. If replacing
reference zeros by ones preserves a distinction on the second row,
the preparation can be appended anywhere. Pack these pairs in any
free space and recheck the entire schedule against the bank.

The schedule is a diagnostic, separate from the registered active
acquisition. No exposed worksheet or hidden parameter enters the
construction. No answer is purchased by this script. Actual use
would cost every proposed sheet. Truncated samples, capped counts
and missing controls do not certify full support. Equivalence after
an exhaustive search can certify perfect predictive quality even
when several physical expressions survive.

From the evidence root run

```sh
python -m worksheet.reach_counts
python -m unittest worksheet.test_reach worksheet.test_reach_finish
```

Use `worksheet.reach_finish.finish(bank)` for the optional sheets,
equivalence labels and work counts. The nine tests exercise only
synthetic fixtures, including reachable aliases and sparse chains.
