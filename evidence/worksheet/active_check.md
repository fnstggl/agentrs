# Active worksheet ceiling

This internal audit covers the 32 changed cases only. It uses the
recorded active purchases at 16 and 32, without importing the production
host, search, acquisition or trial runner. It does not regenerate the
buyer choices, prove their timing, audit their computational cost or
test the other schedules.

From the evidence directory run

```sh
python -m worksheet.active_check worksheet/.cache | cmp - worksheet/active_check.json
```

The reader regenerates the random mechanisms and scoring sheets.
It computes each source reply by following a single path and explicitly
updating last-nonzero references after every row, resetting on each
workbook. It checks the acquisition and assessment source keys, all
1,024 purchased sheets and both lock-prefix digests per case. Coding
is determined by the paid opening and checked against the registered
draw.

For each law the separate search in [frontier_check.py](frontier_check.py)
tries every unused comparison and each partition of the remaining
column set between equal-size children. A partition is impossible if
an assigned row has no matching column in its allocated subtree.
A complete traversal assigns every leaf, including unvisited leaves,
with global distinctness constraints. This method tests 572,308
partitions over the 64 locks and reaches no cap. All named compatible
trees agree with the receipts. No simple column matches a full prefix.

Each lock contains exactly one behavior. The 68 named results include
two current cases with two names at each cap. The reader checks
[diagram equality](frontier.md) and also compares these cases over all
65,536 possible current rows.

* Group 1 exchanges columns 2 and 3 in a comparison and also swaps the
  leaves. Both versions compute their maximum, including ties.
* Group 13 reaches the modified comparison only after both column 3 and
  column 0 were strictly below column 4. Neither 4 below 0 nor 4 below
  3 can then hold.

Greedy branch choices are recalculated with bit sets and exhaustive
enumeration of all 40,320 leaf permutations. Proxy agreement, all
ties and the selected index are checked. An independent wire encoder
regenerates the five canonical graphs per lock. The reader reloads D01
bytes and compares outputs with direct arithmetic on every purchased
and scored row, reusing identical byte strings within each case.
All 154 executions and 480 archived grades agree, including output
strings, calibration orientation, fit counts and whole-sheet grades.

For both the first and pooled candidates the 16-run graph, the same
graph with 32-run calibration, and the fresh 32-run graph each score
12,288 of 12,288 cells and 512 of 512 sheets **per law**. Exact
identification on these recorded prefixes precludes an accuracy gain
in this comparison. It supplies no additional observation-efficiency
or generalization claim. The 16 groups are shared across laws.
