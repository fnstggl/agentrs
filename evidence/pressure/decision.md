# First pressure screen. Hold G2.

Frozen at eded34d54bec2dd2c663c75d621af5463de26a30. All 16 histories and all 80 devices retained. 242 distinct VM deployments counted within devices. All 270 within-device graph and head pairs rechecked with a separate bitmask and flags implementation, a different alphabet partition and regenerated grades. The training and measurement run used 76.88 parent plus 37.35 child CPU seconds. Reconstruction and regrading added 5.50 CPU seconds. These are costs of the study on this host. No scalar-example or compute advantage follows. No human or recursion test.

Accuracy on free motion and paired live minus pooled difference, in percentage points, across the 16 wirings per row. Frozen is also the best result of the three-state fallback. All rows use the same free motion for every arm.

| Fault | Traces | Live | Restart | Frozen | After cut | Difference and 95% bounds |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| confirm | 16 | 94.89 | 99.89 | 95.52 | 93.62 | -5.00 [-14.79, 0] |
| confirm | 32 | 94.84 | 99.98 | 98.36 | 93.57 | -5.14 [-15.23, 0] |
| retry | 16 | 99.84 | 99.84 | 91.80 | 96.71 | 0 [0, 0] |
| retry | 32 | 99.84 | 99.85 | 96.71 | 96.71 | -0.02 [-0.05, 0] |

All ordinary rewiring, keep and relabel controls were exact for live and restart. Both estimated upper harms were zero at both horizons. Refitting alone gained nothing at 32. The self-loop of the first pilot cut was replaced before this trial by a transition to an earlier state with the same output. All 31 available single-edge restorations were byte-identical. Cuts destroyed exact equivalence in all 23 previously exact cases. The more demanding score gate fails. On retry at 16, the cut retained an advantage over the frozen library. On confirm, one case never grew an edge.

## What the evidence distinguishes

Every tested fault required 16 distinguishable memory states even allowing the current input in the output function. Basic required eight. The three ordinary binary chambers cannot simulate either change just by changing the readout. This bound concerns this architecture, not arbitrary integer registers. Live recovered behavior on all finite command sequences on 10/16 confirm and 13/16 retry, against 3 and 1 for the practice-selected script, 4 and 8 with ordinary disagreement, and 10 and 12 for restart at 16. Restart at 32 also reached 10 and 13. Live and restart at 16 produced byte-identical graphs on 28 of 32. Both could infer new memory states within an engineered decomposition. Evidence for invented local dynamics is stronger than evidence for a benefit of persistent reasoning.

A very large error matters. 125740 confirm retained the true wiring initially. Several rounds exhausted the local search cap and returned the donor, wrong on 357/512 acquired readings. Pooled search spent 143029 binding attempts at 16 against 209515 for the live repairs and yielded an almost correct device. Mean CPU seconds for live including acquisition versus cold solver alone were .441 vs .226 on confirm, .171 vs .034 on retry at 16. The comparison does not show a savings even before charging practice. See diagnosis.log for attempts conditional on being given the true location. This post-hoc diagnosis is never a candidate.

Eight other failed live circuits found the right wiring and location and explained all the training readings. In frontier, an unspecified edge defaults to returning to the same state. This assumption is invisible to a policy which treats a completed graph as certainty. Rebinding a single untried transition without changing *any* training output recovers the exact behavior in 2 of 9 live failures and 6 of 9 restart failures at 32. The rest require more than this single repair. See missing.log for all witnesses and alternatives. At 32, 125755 retry was corrected by restarting after new observations. The fixed live partition could not be repaired by a fresh head.

## Decision and replay

Keep pooled search. One remaining question on this proxy is whether explicitly querying untested transitions, including the effects on later outputs, closes the exactness gap even for different dynamics. Compare against the same solver given all those replies. If they tie, credit better measurement and retire the proxy. Detecting a useful distinction alone does not clear G2.

From evidence, run python -m lab.pressure_check pressure/main for the full audit, python -m pressure.explain pressure/main and python -m pressure.untested for the post-hoc analyses. CPU timing will vary. The 93 checks in full.log are the selected regression suite, not a claim about all project tests.
