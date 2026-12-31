# Comparison and assignment limits

Independent development challenge on invented fixtures. The exact-recovery result below rules out a universal solution across the full input space. It leaves open the possibility that a conventional buyer reaches the empirical target on the sampled long schedules.

## A finite lower bound on exact identification

Each pair asks for the sign, with zero accepted, of a 16-coordinate signed sum. Every pattern of input signs is legal because the two bytes are unrestricted. Absorb the minus on the request side into its coefficients. If both a sign vector and its negative are accepted the sum must be zero. The threshold table therefore reveals its entire set of ties.

Consider absolute normals with eight fixed coordinates

    1, 1, 2, 4, 8, 16, 32, 64

and eight other distinct magnitudes from the 57 nonpowers in 1..63. Require that the latter eight can be signed to sum to zero. For each p in {1,2,4,8,16,32}, also require a positive signed sum equal to 2p modulo 4p, at most 126. The following argument proves uniqueness on this subfamily.

1. Pair the second 1 with the first 1. Pair each successive fixed power p with all earlier fixed coordinates, which sum to p. Set each such group of earlier signs positive and p negative, or reverse that whole group. Its contribution is zero either way. The larger powers can balance a certified residual sum, since they realize all odd multiples of 2p through 128−2p. For the final 64 use the zero residual. Subtracting the two tie equations forces each coordinate of any other normal in the tie nullspace to equal the sum of its predecessors, in this coordinate order. All eight fixed coordinates are thus proportional to the displayed list.
2. For any one of the other coordinates, sign the remaining seven greedily to keep their absolute sum at most 63. Both signs of the chosen coordinate give even residual sums of magnitude at most 126. The fixed list can balance either, since it realizes every even sum between −128 and 128. Subtract the two tie equations. The same proportionality must hold on that coordinate.
3. These arguments survive arbitrary coordinate permutations and sign changes. The normals are primitive because they include a unit. The signs of nonzero sums distinguish opposite orientations. Hence every permitted signed permutation yields a distinct table, after accounting once for the repeated unit magnitude.

The C++ counter checks all C(57,8) = 1,652,411,475 sorted residual tuples. For even total S its reachable subset bit set, shifted by S/2, reports signed sums 2d at displacement d. Bit 0 and one bit for each 2-adic valuation 0..5 within 1..63 suffice. The certificate accepts 443,809,100 tuples. Multiplying by 16! × 2^15 gives **304,274,622,043,992,254,054,400,000** distinct threshold tables. The Python reader checks subtree totals, recomputes small subtrees using direct signed sums, and verifies one tie rank by exact elimination modulo 101.

Fix the changed mechanism, display and noise sequence and all independent buyer randomness. The empty opening has one outcome, the second at most two and every later count at most seven. A depth-n adaptive tree has at most 2 × 7^(n−2) distinct transcripts, even if a genie discloses all nuisance parameters and the noise in advance. For a uniformly drawn member of this certified family, at most 14.8152% can be exactly identified by 32, and fewer than 4.46 × 10⁻¹⁵ by 16. Averaging over independent noise and randomization preserves those bounds. Two different threshold tables disagree on some pair. Eight copies of its request and seven copies of its slot then have counts seven versus zero, with clean prices at least 14 apart. No one prediction can satisfy both tolerances. Consequently universal pricing also requires at least 33 purchases. The family is a subset of the stated prior. The witness lists can be rare under random goal draws. Neither percentage estimates the pilot hit rate.

## Informative probes, ambiguity and stopping

Let A be the sum of absolute request weights, and B the smallest absolute slot score. If A is zero or B>A every request row is identical, so Queue and Flexible agree on every input. Otherwise use a slot scoring −B, one request scoring A and then five requests scoring −A. Six copies of this slot give Queue zero and Flexible five. That gap is maximal for a paid word because a Flexible count of six requires all six requests served, which also serves the full queue. A single two-request one-slot witness already separates the laws. This test assumes access to a candidate plane.

For repeated requests, both changed mechanisms count exactly how many offered slots qualify. Six ordered reference thresholds therefore give a seven-way cut. With a known slot ordering, three adaptive cuts locate a whole row's transition among 257 boundaries. Without a known order, five arbitrary comparison bits against the same request can be read in two clean purchases. Write them a,b,c,d,e. Use six identical requests each time. The first slot multiset yields b+c+d+3e. On zero or six only a remains unknown. On three, query a+2e. Otherwise the sum of b,c,d is known to be one or two. Query 3a+c+2d to identify all remaining bits. Multiplicities denote repetitions of that slot. Six independent bits cannot fit into two counts. Nor can eight independent bits fit into three such repeated-request counts over just those slots. The only possible first multiset up to relabeling has weights 0,0,0,0,1,1,1,3. On a first sum of one there are 48 possibilities. The best second multiset leaves a branch of eight, exceeding the last count's seven possibilities. These are exact finite coding statements for this restricted query form.

The four artificial joint cases in the receipt use one common unit axis h in {0,1} on both sides and a law bit f, one for Flexible. The openings agree. With low slots, six copies of request 2 give 6(1−h) assignments, and requests 112211 give 2(h+f). The first alone cannot reveal the law. The second alone leaves the two middle cases confounded. Their combination determines the law in the clean setting. A stronger single legal shortcut uses request 3 followed by five zeros. Its outputs are zero and five. The long problem with request 3 then seven zeros and seven low slots requires zero versus seven. At offset 8 and slope 2.5, noisy observations are fallible, but adjacent second-probe means are five units apart. For stopping, eight requests and slots all zero give eight matches in every case. Opening readings 8 and 10.5 already fit this price exactly under the specified ridge. Continuity gives a positive-probability neighborhood with the same hit. An additional purchase cannot improve a hit there.

Two aligned-count collisions use unit low bits. Requests 10 versus 01 against 00 both have aligned count one, but Queue counts zero and one. The same requests 10 with slots 010 versus 001 also have aligned count one and equal slot histograms, yet Flexible counts two versus one.

## Projection and calibration sensitivity

Conditional on a fixed estimated comparison matrix, a fresh count mismatch always misses the price tolerance if the fitted display differs by at most .9 from the true display on counts zero and eight. Affinity carries the bound to the other counts, and unequal true counts differ by at least two price units. Equal counts then always hit.

A single comparison error can block a whole queue. With both sides weighted (1,1,0,…), change the first request weight to 2. Use byte 1 then seven zeros on each side. Only the first pair changes eligibility in this grid. Queue falls from eight to zero. Flexible falls to seven. Generally removing from an optimal ordered assignment every pair on which the matrices disagree leaves a valid assignment under the other matrix. The Flexible count error is at most the size of the largest ordered matching of disagreeing cells. This proof fails for the prefix constraint.

The comparison receipt includes conservative population lower bounds on count agreement for a fixed plane perturbation. Each row shows perturbation, differing byte pairs, Queue bound and Flexible bound. For Queue, for each request i let aᵢ,bᵢ be the fractions of slots jointly accepted and jointly rejected. Set C(0,m)=C(n,0)=1. Then

    C(n,m) = meanᵢ [ bᵢ^m + Σ_{d=0}^{m−1} bᵢ^d aᵢ C(n−1,m−1−d) ].

This is the probability the fronts never diverge before one stream ends. A common acceptance restarts on two fresh suffixes. For Flexible, if dᵢ is the fraction of disagreeing slots in row i, the chance of any disagreement is at most n times the mean of 1−(1−dᵢ)^m. Use the analogous column bound too. Average the bounds over the 12 allowed length pairs. These are sufficient conditions for agreement. The tests independently enumerate all pairs of 2×2 Boolean matrices on short streams.

For reliable head calibration, after the two openings buy six copies of 0 on each side and six copies of 255 on each side. Complement symmetry forces one or both of the latter counts to be six. The three possible prefix count vectors are in the reader. Let H be the inverse of the prefix normal matrix with .1 added to the slope diagonal, z=(1,c) and h=zᵀHz. For a fixed true graph and any additional fixed schedules chosen independently of response noise, the full inverse is bounded above by H in positive semidefinite order. With the correct sign in the penalty the prediction error variance is at most .18² h and absolute bias at most .05 √(h H₂₂). Bound the chance of choosing the wrong sign separately from the empty reading. A Gaussian tail union bound at c=0 and c=8 gives failure probability below .000264 at either individual fit. This argument does not justify the same bound after adaptive schedule choice or model selection.

## Bytecode and host checks

Run from the evidence directory with one CPU thread.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
g++ -std=c++17 -O3 allot/review/tie_count.cpp -o /tmp/tie_count
/tmp/tie_count >/tmp/allot-counts.txt
cmp /tmp/allot-counts.txt allot/review/counts.txt
python -m allot.review.comparison_limits /tmp/allot-counts.txt >/tmp/comparison_limits.json
cmp /tmp/comparison_limits.json allot/review/comparison_limits.json
python -m allot.review.allocation_check >/tmp/allocation_check.json
cmp /tmp/allocation_check.json allot/review/allocation_check.json
python -m unittest allot.review.test_allocation_check
```

The host and compiler are the objects of these tests. An independent interpreter from the earlier alias audit checks actual serialized graphs. An independent arithmetic reader tracks all feasible subsets of assigned requests. For each new slot it may add one admissible request after the last selected one, restricting Queue to the next request. The Flexible graph's diagonal-plus-one when the last pair fits is valid because either skip can increase the previous diagonal by at most one. The reader also tests the equivalent formula maximizing over all endpoints served by the new slot. It covers all 256 possible binary progress increments crossed with all 256 eligibility masks, 2,304 Queue transitions, and 20,736 transitions per aligned family including boundary states. All 256² pair comparisons are checked per constructed graph, including all 49 binding configurations, all-zero and extremal dense weights. The −513 sentinel remains ineligible even at the largest slot score of 512.

The two invented sites 3140700 and 3140701 exercise every law, opening, stream limit, noise, charge, calibration and 128 fresh goal words at both refits. The three grade entries per cap are true-graph hits, hits with the fitted slope negated alone, and maximum absolute true-graph error. All true-graph fits in this check hit every goal. No pilot data, measurements or training artifacts enter these tests. This is a finite check of projections and update arithmetic, with no claims about any particular solver finding the true graph.
