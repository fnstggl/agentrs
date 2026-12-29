# Which source error survives the refit?

After [the multiple-edit test](retain.md), substitute exact components inside the frozen exported programs on all 96 histories. Keep the learned edit roster, original observations, priors and evaluator unchanged. Refit amplitudes and the affine output using 32 rows each time. This is privileged diagnosis. The learner never receives the exact components.

| Replacement | Stable | Familiar | Logarithmic | Misleading |
|---|---:|---:|---:|---:|
| None | .008052 | .010255 | .009935 | .011156 |
| Smooth operation | .007236 | .009882 | .009624 | .010472 |
| Switching operation | .006741 | .005684 | .005188 | .006968 |
| Both | .002736 | .004885 | .004530 | .006408 |

Replacing the whole switch reduces related error by 46%. This intervention changes both its boundary and its two conditional functions. It cannot identify which is responsible. The effects are not additive. The 92 correctly wired graphs have stable error .000963 after both substitutions. Four wiring failures still average .04350 under both replacements. On the stable cases, substituting the true graph, both exact components and no edit gives .000961 overall.

The [script](retain_source.cjs) reproduces every unmodified prediction loss to within 1e−10 before using the same execution path for substitutions. It imports the simulator for this diagnosis alone. Run `node retain_source.cjs $(printf 'retain_%s.jsonl ' $(seq 0 23)) > retain_source.jsonl` in evidence with Node 24. [Records](retain_source.jsonl).
