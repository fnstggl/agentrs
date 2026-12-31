# Independent allocation acquisition and calibration readback

Run from the evidence root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m allot.review.check_orders
python -B -m unittest allot.review.test_check_orders
```

The reader checks each ordered group and law, reconstructs both fixed schedules, enforces reset lengths and byte domains, recomputes tape commitments and prices, and rebuilds raw readings from site draws and the sine and cosine forms of paired Gaussian draws. No count trace from the simulator enters that calculation. Actions count one per input byte and one per terminal, with separate reset and reading totals. Both fixed designs cost 186 actions per case through purchase 16 and 394 through purchase 32. Summing over 40 cases recovers 7,440 and 15,760 actions in the public action totals for each.

## Independent matching arithmetic

Each attribute turning on adds twice its weight to the all-zero byte projection. Build the set of admissible request indices independently for each slot, using an integer bit mask. The aligned answers count diagonal bits. Queue advances a single marker when the next requested index appears in the slot's mask.

For Flexible, maintain a bit for each increment in the best possible matching size across increasingly long request prefixes. A newly served request can only extend a shorter previous assignment. After adding a slot the earliest last index of a match of size j is therefore the earlier of the previous endpoint for j and the first eligible index strictly after the previous endpoint for j−1. A missing endpoint has infinite rank. To implement this operation, take the union of old endpoints and the slot mask, then subtract the bit pattern of starts just after each old endpoint, also starting at index zero. Borrowing up to the first set bit picks the earliest admissible endpoint of each disjoint interval. Intersecting the union with the complement of that difference keeps precisely the picked bits. Count the final bits. The test suite checks all 7,225 pairs of lists of length at most three over four ordered values for both changed mechanisms by exhaustive increasing index selection.

## Oracle and scope

The supplied emitter constructs canonical D01 bytes. The earlier separate integer interpreter in `aliases.review.reference` runs the code on request bytes, slot bytes offset by 256 and a terminal 512. Every decoded count must equal the independent calculation. The reader checks resource and graph fields, the original-bin collision witnesses, the exact and reversed controls, goal commitments and full clean targets. It solves the two normal equations over rationals from each prefix with a 0.1 slope penalty, an anchor of signed 2.5 and an unpenalized intercept. All hit comparisons use absolute error at most 9/10. The numerical comparisons require a margin above 1e−10 to avoid ambiguous floating-point decisions.

Blind first separates the coupled changed twins at readings 4, 3, 7, 3, 4, 3, 3, 3. Blocks separates them at 6, 4, 4, 4, 6, 4, 6, 8. A repeated request makes any successful assignment into a feasible prefix of equal size, so odd-numbered readings from 3 on never separate the two laws under Blocks. Both fixed buyers give the true structure full credit for every case at both caps. Those are evaluator-only reference scores. The receipt reports summed absolute errors and the smallest number of distinct reference count levels over the eight groups. Reported CPU and peak memory are checked for cap coverage. They are recorded measurements without independent timing attestation.

The challenge buyer gives the same 186 and 394 actions and first splits at 5, 3, 3, 4, 4, 4, 3, 4. The oracle has perfect hit coverage on this buyer as well. Maximum discrepancy over all 240 fresh head vectors and their 30,720 forecasts is below 8e-15. The smallest true-structure forecast margin to the tolerance threshold exceeds 0.50.

The bit-vector recurrence above is also used in part of the challenge planning code. An additional calculation checks every retained D01 count by a distinct method. Enumerate feasible pairs in increasing slot order, breaking ties by decreasing request index. For Flexible, any strictly increasing subsequence of request indices in this order consumes distinct slots and conversely every feasible assignment is such a subsequence. Maintain the smallest attainable last request index of each subsequence length by binary search. For Queue scan for the next required index in that order. Reversing the within-slot order prevents a second use of the same slot. The exhaustive fixture covers both representations.
