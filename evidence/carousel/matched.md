# Last revision, train with compatible motion proposals

The learned paths severely over-edit good starting tables.
On the active Direct 32 histories changing only when to stop
restores 92.77% from 56.59%. But even the best point on a
learned Dwell path averages just 63.18%. Out of 720 installed
links at full depth on Dwell over six 32-order schedules,
only 132 use holds. At practice the best of 32 unrelated
tables need not resemble the compatible table used to start
deployment. Test that source of credit mismatch.

Make exactly one change to training. When practice uses
single-command pulses (the odd batches), replace the anchor
by a sample from the compatible set. Keep the even batches,
the candidate pairs, log, calibration rule, response targets,
true and shifted credit, regression, validation and deployment
procedure fixed. Reuse every public practice order. Rebuild
the original screening proposals as a parity check and charge
the calculation. No new interaction and no hidden target.

Given a mode and one of the 729 columns, tabulate the
dispersion of the six movers after the 31 binary command
patterns at the 13 possible sensors. Conditional on that
mode the four columns have independent uniform priors. Count
compatible columns per command, multiply counts to weight
modes, sample a mode with the normalized weights, then sample
one compatible column per command uniformly in lexicographic
order. Use default_rng([710316,h,b]) and five independent
uniform variates per row in row-major order, cumulative
probability from the left with exact ties advancing. Leave
the three unused response columns unchanged. Pass only the
table to the learner. Retain no mode flags in its inputs.

A change in generalization must survive matched deployment.
Replay the eight-step search on precisely the same starting
motion rows. Compare continuous credit, exchanged replies,
sums of one-link effects and paid-only stopping. Keep crossed
comparisons to original training at an unchanged stopping
rule, identity, all stronger rivals, fixed control handling,
and matched edge cuts with refitting and exact restoration.
This is the second substantive revision. Keep the decision
at D09 if the strong conventional reconstruction wins.
