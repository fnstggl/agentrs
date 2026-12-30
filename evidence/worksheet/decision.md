# Coupled conditional reconstruction exhausts the active comparison

**D09 stays open. Retire these formulas for superiority.** No
learning run on this source. A cheap supplied search with the right
structural prior has the maximum possible grade, before any appeal
to model capacity or precision. It cannot serve as an opportunity
for a learned procedure to demonstrate strict superiority.

[Protocol](plan.md) · [Buyers](reach.md) · [Screen](screen.md) ·
[All cases](results.json) · [Independent reconstruction](active_check.md)

## What can be seen

SQLite 3.53.1, a scalar forward evaluator, vectorized evaluation and
D01 agree across the 80 devices on the diagnostic sheets, both fixed
schedules and all fresh goals. The true circuits used at most 111
nodes, 15 registers and 2,017 serialized bytes. The fresh orientation
fit is fixed by the first two sheets. An initial model retaining only
the first current cell must be wrong on one of two equal inputs in
[these witnesses](checked.json). Repeating a digit row before and
after a row of threes exposes every required historical dependency.
[Path analysis](reach_counts.md) distinguishes a sparse but reachable
branch from a branch impossible for any legal row.

## Missed cells per 12,288, lower is better

Every entry shows lock at 16 and fresh reconstruction at 32. Every
frozen refit had the original errors because both openings determine
the code. Each group contributes 32 new 24-row books. Rows and books
are dependent within a group. Simple, keep and reversed are perfect
under the two inverse decisions on all buyers. No control group or
ambiguous case was dropped.

| Buyer | Rule | Greedy | First compatible | Sample consensus |
|---|---|---:|---:|---:|
| Uniform | Current |3203 / 2952|88 / 2|119 / 11|
| Uniform | History |3512 / 1901|63 / 29|16 / 29|
| Balanced | Current |2909 / 2481|139 / 1|115 / 1|
| Balanced | History |3278 / 2290|142 / 0|116 / 0|
| Feedback | Current |3610 / 2258|0 / 0|0 / 0|
| Feedback | History |2916 / 2369|0 / 0|0 / 0|

The [inverse](inverse.md) constructs both halves subject to the
bijection of source columns and counts distinct terminal choices.
The early heuristic scored one split before solving both children.
Those local scores can favor a partial assignment with no compatible
completion. The inverse made no such relaxation. Neither the
calculation nor the targeted buyer required a learned proposal.
Every terminal lock had a complete compatible list. None of 224
additional acquisition counts hit the join limit.

## Opportunity after the lock

An [independent reader](active_check.py) rederived all 68 compatible
names on the 64 changed active locks. At 16 and 32 only current
groups 1 and 13 have two names. The first pair computes the same
maximum. In the second pair earlier tests force the contested branch.
The alternatives agree on all 65,536 current input rows. Every
active case has exactly one observable behavior. Separate replay
matched all 480 changed active grades. This checks decisions against
the paid evidence. The independent reader does not certify acquisition
timing or regenerate the buyer. Other buyers were checked internally.

On every fixed schedule the [counterfactual scripts](reach_finish.py)
could distinguish all remaining current behaviors after 16 in at
most three more sheets and historical behaviors in at most two.
These were computed without buying the extra labels. [Exact decision
bounds](frontier.md) account for aliases, changes in reference
distribution over time and multiplicity of ordered assignments.
At 32 the best compatible member matches the expected upper bound of
any unrestricted predictor on **every** paid support in this pilot.
That statement about conditional expected accuracy does not require
the particular sampled choice to be optimal or to have zero errors.
It need not hold at 16. The largest observed gap on any fixed support
at 16 is about 0.693 points.

## Work and continuation

There were 7,680 resets, 491,520 submitted integers and 61,440 paid
cells. Additional host checks and held grading are separate. Summed
CPU seconds from the per-case records, excluding compilation, imports,
independent audits and storage of final receipts, were as follows.

| Buyer | Purchases and policy | Lock and fresh proposal | Grades | Profiles |
|---|---:|---:|---:|---:|
| Uniform |1.66|5.48|6.95|0.60|
| Balanced |1.46|5.59|7.47|0.57|
| Feedback |8.16|5.06|5.41|0.44|

Here, one wrong result could eliminate every completion of a subtree.
The [next test](../reconcile/plan.md) keeps competing partial assignments
but requires them to share uncertain evidence from multiple reports.
A contradiction no longer removes the candidate.

Run from the evidence directory with Python 3.12 and single-threaded
NumPy. The public archives are compressed JSON. Use an empty directory
for original timing reconstruction, and a different one for fresh work.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
r=$(mktemp -d)
python -m worksheet.results unpack "$r" | cmp - worksheet/results.json
python -m worksheet.active_check "$r" | cmp - worksheet/active_check.json
python -m worksheet.witness | cmp - worksheet/checked.json
d=$(mktemp -d)
export WORKSHEET_INVERSE_LIB="$d/lib.so"
g++ -std=c++17 -O3 -fPIC -shared worksheet/inverse.cpp -o "$WORKSHEET_INVERSE_LIB"
python -m unittest worksheet.test_inverse worksheet.test_reach worksheet.test_reach_finish worksheet.test_frontier
for buyer in uniform balanced active
do
  python -m worksheet.trial "$d" "$buyer" fit
  python -m worksheet.trial "$d" "$buyer" judge
done
python -m worksheet.profiles "$d"
python -m worksheet.results match "$d" | cmp - worksheet/results.json
```
