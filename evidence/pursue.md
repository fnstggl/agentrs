# The learner recognized the kind of clock but stopped too early

[Locked plan](https://github.com/fnstggl/agentrs/blob/a46729442667d3de7e8523b139f3832cf1e06465/evidence/pursue_plan.md) · [Inference](pursue.cjs) · [Policy learning](pursue_fit.cjs) · [All comparisons](pursue_results.json) · [Checks](pursue_audit.json)

**Both promotion tests failed.** Earlier inferred programs still help. On fresh linked histories the mixed model reduced early error from .16078 to .02760. Its probability favored the general model in 46 of 48 saturating worlds and the invertible one in 47 of 48 reversible worlds. Yet its advantage over general search was .00216 [−.00072, .00579]. Under independent timing, early error was .16957 versus .16201 without memory. No evidence that pooling clock classes solves misuse of memory.

The second question was whether a learned decision tree could tell when further investigation justified its price. The training procedure saw 96 pairs of prior trajectories. It tried 38,941 tree splits. A much cheaper learner tried 36 splits, using only the predicted information of the next offer.

| Rule | Extra labels | Error | Frozen graph refit at 32 | Error + .01 per extra label |
|---|---:|---:|---:|---:|
| Always two | 2 | .03202 | .02823 | .05202 |
| Always three | 3 | .01676 | .01558 | .04676 |
| Always four | 4 | .01432 | .01315 | .05432 |
| Decision trees, 24 histories | 1.70 | .02176 | .02051 | .03874 |
| Decision trees, 96 histories | 1.55 | .02808 | .02603 | .04355 |
| Misassigned training returns | 1.73 | .08201 | .06665 | .09930 |
| Information alone | 1.76 | .02110 | .01989 | .03865 |

The larger learned rule cost .00490 [.00109, .00933] more than the information rule. It also missed the quality margin against four purchases. Its negative result persists with fresh refits. The smaller archive performed better on average. There is no reliable advantage for increasing experience here.

## Failure analysis

On linked problems the tree stopped after one purchase 74 times. Those 74 had mean excess loss of .00019 versus continuing to four. On unrelated problems the tree stopped with no purchase four times and after one purchase 12 times. Their respective excess losses were .09655 and .06367. These 16 cases account for about .0060 of the .01376 overall shortfall across all 192 cases. The tree can stop on in-sample residual before any evidence about timing. At that point the eight constant rows cannot distinguish independent and related timing. [Inspect the frozen rules](pursue_rules.json). Later, a small residual on what was bought still need not imply low error on new inputs. For this protocol retain the simpler information baseline. Whether estimating the risk of the actual executable on varied inputs helps is open.

Each history costs 2,144 prior measurements, then 256 component measurements and 8 settled rows per new task before buying. The practice learner consumed both 24-offer pools per history. Conditional stopping saves only a small share of the total. Worker times summed across fresh histories were 520 seconds for donor preparation, 15 for memory and 197 for both recipients with all counterfactuals and shared fits. These exclude pilot, practice and verification. No wall-clock efficiency or recursive claim.

Run [the checker](pursue_check.cjs) on the 24 raw files in numeric order into pursue_check.jsonl. It independently reconstructed the held responses, checked every graph refit, replayed the tree in a new compiler with unpaid replies refused, and compared the full mixed path to the previous compiler. Across 25,728 numerical checks the maximum difference was below 5e−16. [Python](audit_pursue.py) recomputed the paired loss, cost, counts and common-refit intervals and the descriptive hindsight stop benchmark. Both checks share the simulator.
