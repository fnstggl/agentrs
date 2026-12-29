# Fresh measurements explain the gain over repetition

[Locked design](diversity_plan.md) at 73d23dc4d07a493600505792900c1228f283cdad. [Full results](diversity_results.json). Mean squared error on fresh recipients, lower is better. All 48 independent histories included, averaging straight, bent and rippled boundaries within each history.

| Earlier practice | Unique observations | 8 | 12 | 32 |
|---|---:|---:|---:|---:|
| First block | 32 | .02899 | .02141 | .02142 |
| First block repeated four times | 32 | .02349 | .01903 | .01901 |
| Four blocks, same wiring and readout | 128 | .01423 | .01085 | .01069 |
| Same data pooled into one fit | 128 | .01452 | .01071 | .01099 |
| Four blocks, varying readout | 128 | .01406 | .01049 | .01132 |
| Four blocks, varying wiring and readout | 128 | .01571 | .01180 | .01154 |

The [earlier advantage over repetition](uncertain.md) reproduces at 12 examples (+.00722, paired 95% interval .00382 to .01142). Four fresh blocks of just one task suffice (+.00818, .00492 to .01197). Pooled also beats repetition (+.00832, .00507 to .01202). All four locked measurement contrasts pass.

**The diversity hypothesis failed.** At equal observations, changing wiring increased mean loss by .00131 relative to changing only readout (.00030 to .00250). The difference comes mostly from curved boundaries. Comparisons with same and pooled include zero. Treat individual contrasts as pointwise. The three-control requirement for promotion failed.

A likely bottleneck is visible in [decode](inverse.cjs). Each block commits to a single inferred tree before pooling its inequalities, so repeated hidden structure across blocks is never jointly inferred. A wrong tree can suggest false inequalities. Other explanations include easier access to the boundary through particular compositions and differences in signal strength. These data do not separate them. More diverse training by itself is a poor prescription for this solver.

Summed 207.101 history seconds in Node 24 including shared setup and all six arms. Across the panel there were 5,971,968 practice fits, 120,932,352 recipient candidate fits and 41,472 exported affine fits in addition to component learning, scoring and inference. The pooled arm has one quarter as many practice fits with four times the rows per fit. No speed claim. Use `python evidence/audit_diversity.py` with NumPy to reproduce. A separate calculation using paired.cjs agrees on all nine paired contrasts.
