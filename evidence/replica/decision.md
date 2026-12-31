# Three calibration replies are enough

Keep this as a [mechanism test](falsifier.md) only. Two policies
require memory of causal predecessors that the displayed mark
does not reveal. Nevertheless one singleton and both delivery
orders of a concurrent Set and Clear identify the correct program
and output reversal. Six distinct possibilities require at least
three binary replies. Spending 16 or 32 cannot create any strict
advantage over this direct solver.

For Set wins retain for each origin the latest Set tick and the
greatest tick from that origin observed in any delivered Clear.
A Set survives precisely if some former value exceeds its latter.
For Clear wins retain the maximum delivered Clear tick of each
origin and the latest delivered Set clock **per Set origin**.
One such clock must cover all those Clear ticks. Operations of one
origin have nondecreasing clock components, so componentwise maxima
within that origin are a real clock if any Set arrived. Pooling Sets
across origins instead creates a false positive in the independent
counterexample. Repeats and omissions do not invalidate these maxima.

The [screen](screen.json) matched 206,544 intermediate outputs in
0.50 CPU seconds. Eighteen resets, 30 deliveries total for the
three calibration queries under each of six possibilities. The
[separate replay](review/check.md) verified the finite fixtures
and both hidden distinctions. The proof of sufficiency does not
depend on sampling the stress histories. No learner or retained
state advantage tested. Examine [conditional retry](../receiver/plan.md)
before assuming that deferred and consumed edits can be merged.
