# Can overlapping short contradictions certify more misses?

Exploratory extension on exactly the same [rank challenge](rank.md).
After seeing the disjoint results, a reader proposed using every passing
quartet in a block of eight consecutive goals. Check both eight and
sixteen, always using consecutive columns in original goal order and
the saved pairing. Retain every outcome. No purchases or selection on
test outcomes for deployment. This is a certificate on an exposed
finite set, never a confidence interval for a new population.

Within each block let S contain the indices of columns on which both
rows are answered correctly. For each passing quartet Q it is necessary
that Q is not a subset of S. Enumerate the subsets, including the empty
one. Take the maximum feasible size m. At least block width minus m
cells are wrong, since every missing column must have at least one
error. Add over disjoint blocks and disjoint row pairs. Report the
two totals separately. For fixed n,b, passing only involves the four
cofactors of each of two uncertain rows. Use strict integer arithmetic
with the same 1.51 tolerance. Doubling the block size preserves every
old constraint, so a weakened bound is a bug. Test agreement at eight
against the separate reader and validate the subset solver on small
known hypergraphs.
