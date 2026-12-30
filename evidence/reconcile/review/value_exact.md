# Population consequences of the second intervention

[Reader](value_exact.py) and [receipt](value_exact.json) for the
[paid utility study](../value.md). From the evidence directory the first
two checks use only public files. The third additionally checks the full
generated locks, active prefix digests, certified codes, frozen grade
equality, reverse-order program digest, and sizes and hashes of every
intact and reduced program.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m reconcile.review.value_exact | cmp - reconcile/review/value_exact.json
python -B -m unittest reconcile.review.test_value_exact
python -B -m reconcile.review.value_exact reconcile/.cache | cmp - reconcile/review/value_exact.json
```

Each recipe lists the point pivot and all nonempty edit sets. An absent arm
uses the unchanged pivot. For each arm with edits, the first numerator index
gives the intact accuracy. Subsequent indices delete one edit at a time in
the order shown. The `zero` entries give the point reference. All 1,120
intact and 101 reduced programs ran through the [symbolic integer calculation](paired_exact.md).
No component exceeded two channels. The 16 locks also apply unchanged at 32.
The summary comparisons give counts of wins, ties and losses. The public
recipe replay checks deployment consequences against the stored digest.
Training, model selection and source chronology require separate checks.

| Mean accuracy | Range 16 | Range 32 | Peak 16 | Peak 32 |
| --- | ---: | ---: | ---: | ---: |
| Privileged truth | .920401 | .920401 | .907737 | .907737 |
| EM or zero | .916555 | .916555 | .902634 | .905186 |
| Fixed likelihood | .918310 | .919073 | .906336 | .906786 |
| Earlier neural | .918183 | .918295 | .905950 | .906835 |
| After 100 | .917529 | .919073 | .905170 | .906081 |
| After 1,000 | .918632 | .919405 | .905921 | .906736 |
| After 10,000 | .918593 | .919331 | .905925 | .906672 |
| One coordinate | .918787 | .919244 | .905882 | .906672 |
| Shifted labels | .915831 | .916247 | .897701 | .900826 |

The final rule and greedy matching make identical choices on all 160 locks.
Direct and both installed orientations remain at .926132 for every final
study arm. Against fixed likelihood the final change in percentage points
is +.028370 and +.025825 on range, −.041094 and −.011366 on peak. Range
has one win at group 10, one loss at group 2 and 14 ties at both budgets.

The final rule edits 17 locks. Five of 19 edits improve accuracy versus
deleting just that edit. Each adds the true competing binding to an
incorrect point estimate. Fourteen harm accuracy. The two double edits
are both at 16. For range group 10 the second edit costs .069597 percentage
points in the final graph. For peak group 2 it costs .176042. The interaction
in percentage points, both minus the two single results plus the point
reference, is −.017795 and +.167782 respectively. Even disjoint edits
interact through the threshold. These effects are conditional on the
development fits and generator. They establish neither a general advantage
over supplied likelihood nor improved search.
