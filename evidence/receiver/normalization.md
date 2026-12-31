# Normalization repair before the first held construction

The first eight-weight fit used an average over the empirical
distribution of all 64 positions. Each candidate's self distance
is zero. Relative to the [registered mean over the other
draws](marginal.md) this scales every feature by 63/64. That
can change optimization. The discrepancy was detected during
independent replay after initial weight estimation and a
synthetic compatibility test, before running any marginal
program on the development cases. All original results remain
in the cost directories. No evaluator or decision rule changed.

Use the 63 alternative positions for fitting and n−1 at evaluation.
Retain the same sampled actions, programs, reward, optimizer and
interruption point. Duplicate draws remain distinct positions.
Run the final original weights as an extra diagnostic named
inclusive. Scaling held distances by a common positive constant
does not change the ordering in exact arithmetic. Retain also
the original n denominator for that diagnostic. Treat both
runs as development. No new purchases or credit for a repair.
