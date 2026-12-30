# Decision-value deployment replay

This check starts from the 500 committed blocks of measured returns.
It checks every input digest, chronological prefix size, pre-feedback
descriptor hash and basic parity and range of every gain. The
underlying practice measurements require a separate generation
check. The review author also supplied the particle baseline on
the earlier screen. No particle results or new acquisitions enter
this review.

Run from the evidence directory after regenerating the active, forced
and values records and placing the first [pairing check](coupling.md)
beside this one.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m reconcile.review.value_check reconcile/.cache | cmp - reconcile/review/value_check.json
python -B -m unittest reconcile.review.test_value_check
```

## Reconstruction

The [reader](value_check.py) regenerates each public and grading pool,
uses only purchased observations to reconstruct offers, and compares
pivots to the active EM locks. It computes overlap weight once for
each other exchange touching either endpoint. It evaluates the
kernel by scalar sums with explicit penalties, including the twenty
zero examples and the 480-reply denominator. At each share the
target is incremental hits from the corresponding forced curve.
The zero, 100, 1,000 and 10,000 prefixes supply 0, 21, 283 and
2,776 curves. The reader enumerates every subset of at most six
proposals to check the selected matching and its predicted gain.
The tests include a strict separation between greedy and optimal
matching, the reverse sum, and all 715 feasible match-count
vectors per law to check the unedited integer decision.

The [receipt](value_check.json) covers 80 cases and two pivots per
case. Of 160 pivots 143 had no proposed changes. The other 17
provided 27 candidates. The six-offer cap never bound. All 189
arm-specific return curves and selected gains matched within
1e−11. Recomputing the live fit with the full list reversed yielded
the identical choices and graph digests on all 160 pivots. This
shows numerical order robustness of a fitted kernel sum. It cannot
establish an advantage for chronological learning.

Using the production compiler, the independent packed interpreter
and direct likelihood-product arithmetic from the pairing check
agreed for 1,120 locked deployments and 101 one-edit deletions.
After restoring each edit in its original position the graph digest
matched exactly. The zero arm yielded the original EM
graph throughout. All 1,680 regular and 165 cut grades, including
reused early bodies at 32, matched the predicted bits, hit counts,
conditional expectations and regrets. The reader reuses each
identical compiled body within a case. It does not re-estimate
runtime bills.

## Interpretation

Exact matching and greedy selection never differed. Across all
arms, nine selected sets had a joint hit effect different from the
sum of their leave-one-out effects. For example, the 16-label range
fit in group 10 gained nine decisions. Removing its first edit cost
twelve, while removing its second gained one. These do not add
to nine. The kernel's objective assumes additivity only as a search
criterion.

At 16 the live rule improved the two incorrect peak pivots by
29 hits combined, giving back 14 on the remaining groups. For
range the one incorrect pivot gained nine and the others lost two.
At fresh 32 the corresponding changes were 17 less ten on peak
and twelve less two on range. The single-coordinate rival tied
both peak totals and exceeded the live range totals at both
budgets. These development outcomes give no evidence that extra
coordinates or exact matching caused the observed improvements.

The results arrays are early and fresh, each containing hits,
summed conditional regret, number of edits, predicted gain in
512-record units summed across groups, and realized gain over EM.
Each live profile contains group, law, structural lock, selected
edit and mass pairs, predicted and realized gains, and the full
program's hit count minus each one-edit deletion in order.
