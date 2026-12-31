# Can a geographic search already settle the decision?

Before training use both exact 15-divider enumeration and
geometry search. At each center proposal, compute ownership
using only the proposed geometry. Calculate the loss change
for assigning a positive color to each independent handle.
Choose the best subset of four, checking both output
polarities. Compare a separate free-color, variable-credit
restart. Keep the top likelihood and the candidate most
central to a collection of good fits, using synthetic
trajectories. Discount simple dividers by four paid errors
as a complexity preference. Include a calibrated stopping
rule for simple cases. Use 32 chains per credit at 1,024
proposals, and 48 at 1,536 proposals in the wider search.
Propose local steps and independent replacements, plus
occasional paired moves. Include exact replay of the
first fit. Compare to a fixed library of 8,192 proposals
and independent random generation of 65,536 proposals
using the same color optimization. Account for rejected
placements and collapsed candidates.

Consider two adaptive buyers besides the fixed schedules.
One targets uncertain paths under a tempered bank of
early fits. The other uses its own independently constructed
posterior over color assignments and positions. All
solvers see the identical paid orders under each schedule.
Keep the independent posterior decision and its additional
nominations as competitors. Before any structural training,
measure behavior and accuracy under all schedules and
estimate the gap remaining among competing nominations.
Use the prior and hard caps in the [plan](plan.md).
No study grades were opened for this selection. The
initial exposure and original representation limits were
already available.
