# Stopped before grading the first structural joint changes

The initial check in 4a8755a4 compared the proposal count plus
six parent evaluations directly with scored_ranks. That counter
counts every compressed rank term in each objective evaluation.
The native solver completed a first 16-order Reserve computation
in group 388700 for each of Rival, Mix and Atlas. The wrapper
rejected it. No structural program or grade was released and the
three earlier single-law checkpoints in each schedule remained
valid. No new purchases. Those aborted native calls were unmetered
on failure.

A diagnostic re-execution of those three computations took .319,
.304 and .215 CPU s. Rival used 86 × (41166 + 6) = 3540792 terms.
Mix used 81 × (44082 + 6) = 3571128. Atlas used
65 × (41374 + 6) = 2689700. Independently count the nonempty
terms after combining equal multisets at the observed cutoff for
each law, then check the total including parent work. The corrected
wrapper checks the exact total for a single active law and the
feasible range and integral mixture for two. The unit test also
requires rejecting a zero count when work was done. No objective,
operation, thermal schedule or resource limit changed.
