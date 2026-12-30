# Independent internal review of utility ranking and edits

Use the earlier inventory readers from evidence/ with Python 3.12,
NumPy 2.5.4, single-thread BLAS and pipefail. Run
`python inventory/review/extended.py | cmp - inventory/review/extended.json`
then `python inventory/review/test_extended.py`. About 22 CPU seconds and
one for the tests. All 12 planted defects were rejected.

I independently reconstructed the 8,000 new practice episodes, the
conditional candidates under each width and mode, 32 future job labels
per episode, paired utilities, shuffled outcomes and all 16 fitted
coefficient vectors. Totals were 9,216,000 practice units and 163,840,000
candidate jobs. Development reused the earlier paid tapes. I checked
pool and score hashes, choices, edits, costs and every deployed hash,
readout, packed prediction and step count in both caps. All matched.
The public design used 3,996,672 station attempts and replay repeated
2,180,352. Compatibility filtering rejected 1,880 of 4,096 edits.
The station-attempt counters omit rejected-edit checks, scoring,
deployment and training. Peak memory and process isolation are unverified.

| Selection frozen at 16 | Return / 1,024 | Spend / 1,024 |
|---|---:|---:|
| Fixed medoid | 813 | 738 |
| Learned job utility | 788 | 747 |
| Fixed score with edits | 813 | 749 |
| Learned utility with edits | 779 | 738 |
| Shuffled utility with edits | 836 | 741 |
| Third-input cut | 779 | 671 |

The original 128 candidates remain the only voters. Negating mean
squared distance to these votes recovers the original medoid by design
at both budgets. Reversing tie order picks the same expanded winner on
all 32 recipients at 16. This is a tie-order check on one score vector.
It cannot demonstrate an advantage over a fresh fit.

Edits changed five return and six spend selections. Each of those
winners departs from the generative law's three-tool requirement and
one return winner has no common tool. A consistent predictive model
can still differ from the true mechanism. The cut removes a third
operand where one exists and preserves all consumption writes. A
two-tool station has no third operand. On return the total cut and
intact scores coincide. This does not establish equivalence. Both
unchanged strata stayed perfect throughout. This review excludes the
separate transfer experiment and supplies no gate approval.
