# An affine ceiling on the starting counts

Post hoc check of representation on the existing 128 goals per changed case. Both fixed-buyer archives have identical goals and targets. No new questions, model selection or training enter these certificates. A separate executable regenerates them in about 2.5 CPU seconds. The tests verify each saved proof directly without running the search.

```sh
python -B -m changeover.review.affine_limit
python -B -m unittest changeover.review.test_affine_limit
```

Let x be the three original counts by job class modulo three, and y the recorded clean cost. With a common intercept and one coefficient per count, every predicted value is affine in x. For a small set of goals take integer coefficients c with both their sum and their weighted sum of the count vectors equal to zero. The same weighted sum of any affine predictions must be zero. Therefore if all these goals score within the inclusive tolerance, the triangle inequality implies

    |sum(c_i y_i)| ≤ 2.5 sum(|c_i|).

Each saved witness strictly violates this condition. The smallest ratio of the left side to the coefficient norm was above 2.539. The verification uses exact rational arithmetic on the archived binary64 targets. Even absolute prediction roundoff of 0.000001 relative to the affine formula is harmless here.

The search tries repeated counts and equal pair sums, then integer cofactors of sampled five-row matrices with a constant column. The certificate does not require this search to be optimal. For each group the saved proofs contain zero-based goal indices and matching coefficients. No goal occurs twice across witnesses within a case. Thus 569 disjoint sets across 16 cases force at least 569 errors. Each law can choose different real coefficients in every group, even with the benefit of knowing every goal.

| Law | Upper hits per 128 in group order | Upper total per 1,024 |
| --- | --- | --- |
| Immediate | 90, 91, 90, 92, 92, 92, 88, 92 | 727 |
| Confirm | 92, 93, 93, 98, 97, 94, 93, 92 | 752 |

No such head can reach 116 in any changed case. This result is specific to the three starting counts, affine calibration and recorded goals. Reassigning the classes, changing the representation, using other readouts or drawing new goals could change the limits.
