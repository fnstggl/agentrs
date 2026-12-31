# How the same evidence induces different layouts

Conventional fitting implementation fixed after collecting the first
four purchasing schedules and seeing only the counts of decided bits.
Use [the pilot](pilot.md) on all five, with identical known prefixes.
No confirmation use. A separate solver can account for exact group
multiplicities. Here test a simpler grouping algorithm against that
prior and independent completions.

## Balanced grouping and repair

For each mode surviving the local consequences of the purchased
readings, consider all pairs of rows. On columns both have measured,
score an agreement by log(2 × 122/144) and a disagreement by
log(2 × 22/144). These likelihood ratios against unrelated rows
are heuristic when measurements are selected. They follow the
probability of copying a common bit correctly (11/12) or flipping
it (1/12) independently in the two rows.

Use a population of balanced partitions. Pick two entire blocks,
optimize the split of their eight rows into two quartets, and repeat
for every pair of blocks. Enumerate 35 unordered splits for each
exchange. Use two passes with independent Gumbel perturbations
at scales 2 then 1, then one deterministic pass. Generate each
candidate relation by filling each row to twelve ones. Keep every
known bit. Score an unresolved cell by the total number of observed
ones minus zeros in that column of the three neighbors, weighted by
log(11), and add independent Gumbel perturbations to each score before
taking the highest remaining ones. Allow exceptions. This method
does not force every quartet to have a single accurate common set.

If residual constraints remain unsatisfied, choose one violated clause
and try exchanging an undecided entry there with an opposite undecided
entry in the same row. Evaluate all these swaps by the change in
unresolved violations, including repeated addresses once. Accept
a lowest loss offer with random ties, occasionally accept an uphill
step if trapped, retain the best. Stop after at most 80 attempts
or at zero. Record costs and proposal counts. Check the actual
ordered predictions of every candidate including imperfect ones.
Never assume that a contradiction on earlier paid readings leaves
a later conditional prediction correct.

Run 64 candidates per viable interpretation, 256 for a larger
independent restart. Compare to independently drawn balanced rows
with repair but no neighbor terms, and a balanced random filling
with neither grouping nor repair. Report the first lowest paid error
and a projected choice of minimum expected position error among the
lowest paid-error candidates. Compute agreement with the latter
set on 64 independent proxy words under both public input regimes.
Use a fixed proxy seed independent of the scored goals. Count
duplicate programs only once for this comparison. No fit can use
a graded word. Keep no-growth, full library and the specialist
posterior on every bought history. The only arm receiving an actual
matrix or mode from the host is the privileged reference.

Use the history length and a fixed method-independent initialization
for each restarted candidate budget. All variants have the same
per-fit caps. The true-rule count and grouping recovery, including
unselected candidates and how many observed entries remain
undecidable by the local test, are examiner diagnostics. Do not
interpret a budgeted failure to infer a row as proof of uncertainty.
