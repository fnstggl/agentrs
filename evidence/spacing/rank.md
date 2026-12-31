# Can a fresh numeric fit recover the unseen glyphs?

A development diagnostic prompted by the independent anchor scan. The
first 16 questions on either changed rule touch only glyphs 0 through 12.
Before checking scores, fix the following finite test. For all eight
screening keys, both required changes, keep the actual 128 goals. Hold
the first thirteen bindings fixed and permute all five remaining names.
Use all 120 permutations with multiplicity. Keep the same scales, sign
and law. This defines a conditional challenge under exchangeability, with
128 × 120 cells per key and law. These are deliberately coupled clones.
No estimate of population uncertainty from repeated columns or clones.
No purchased data in this test enter training. Audit that every member
would give the same first 16 replies to the same legal policy.

At 16 even an unrestricted predictor can pick only one value per goal.
Maximize the overlap of ±1 pixel intervals in each column. The sum of
uncovered rows is a lower bound on misses and exact for independently
chosen column answers. At 32 allow **arbitrary** new linear coefficients
for each clone. Even a numerical optimizer with privileged access to
all the answers cannot change the frozen feature space. Test two claims.

1. With n and b fixed, every pair of clone predictions is in the
   span of n, b and the same third feature. On four goals the four rows
   consisting of n, b and the two unrounded magnitudes are singular.
2. Even if all three feature values could be chosen freely at freeze,
   any four clone predictions on four goals would still be singular.

For either test let M be the 4 × 4 integer matrix of true values using
unsigned widths. Let J select the 2 or 4 width rows. Correctness in
all cells permits real errors of at most 1.5 pixels in those rows
before rounding. No clipping to zero can help on these long lines.
Use 1.51 for slack. If M is nonsingular and

    151 max_s || adj(M) J s ||_1 < 100 |det M|

where s ranges over sign vectors, there must be at least one missed
width. Indeed if (M + J E) v = 0 for some unit 1-norm v, then E v
lies in a box of radius 1.51. The maximum 1-norm of the inverse image
over that box is at a vertex by convexity. The displayed strict
inequality gives norm less than one, a contradiction. This proof is
for the specified real linear head. The extra 0.01 accounts for small
rounding perturbations. No sign or stale stored answer enters a feature.

Count disjoint certificates by partitioning the 120 row indices into
pairs or groups of four after a fixed shuffle per key and law. Within
each group try 16 shuffles of the 128 columns, greedily keep passing
quartets with unused columns. Save every selected certificate. Use
integer arithmetic for the veto. Report each bound separately. Never
add the two counts. A found conflict proves a limitation of locking
before the scan, even under very favorable calibration. It cannot
establish a limit on another buyer that investigated different letters,
or rule out another way to use the observations after reopening.
