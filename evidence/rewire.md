# Reopening the inherited wiring

[Screen](rewire_panel.cjs) · [Rewrites](rewire.cjs) · [Second comparison](rewire_check.cjs) · [Outcomes](rewire_results.json) · [Second outcomes](rewire_recheck.json)

**Exploratory.** Used the same 96 histories as [adapt](adapt.md), after identifying the five wrong graphs. Each geometry is reused in four response scenarios. There were 20 instances of the five mistakes across 768 deployments. The reported counts are dependent.

The estimator committed to one tree after eight neutral observations. The downstream repair grammar could change responses inside a node but could never move a sensor to a different time. Increasing the posterior probability of any program in that grammar leaves the wrong wire in place.

The new path explicitly constructs alternatives by changing the lag at each leaf, replacing individual operators or exchanging two non-overlapping subtrees. The first screen compares the probability of all 16 observed responses under those graphs assuming no additional change. It uses both previous source estimates and the uncertain-observation likelihood. To move, the best challenger must beat the incumbent by a likelihood ratio above 32 times the number of alternatives. The threshold is supplied, not learned.

This screen corrected eight of the 20 wrong cases and broke five correct cases. At 5113, using the second-latest value of a sensor in place of its oldest value caused a severe error. On the familiar disturbance the investigator changed the index from 5 to 9, reducing error at 32 from .17788 to .06472. At 5116 the screen replaced index 0 with 8 on a correctly wired graph. Error went from .00556 to .0977.

The two explanations for 5116 were different wiring and a new response to the controls. The screen allowed only the first. A second comparison now lets **both** the incumbent and its challenger propose their own internal corrections. For each it recomputes the joint evidence across the retained corrections before accepting a change. This uses approximate evidence because the rosters themselves are data-dependent. The second comparison runs only when the first one proposes a change. In the replay identical no-change branches were cached. The new comparison vetoed all five harmful changes and kept all eight correct ones. It still missed twelve.

| Treatment | 16 | 32 |
|---|---:|---:|
| Never reconsider | .007218 | .006169 |
| Initial screen | .006606 | .005642 |
| With second comparison | .006298 | .005328 |
| Initial screen on the first eight repeated | .006067 | .005087 |

Loss averages all four scenarios. The last row gives the wiring decision duplicate evidence, then the correct 16 or 32 readings to discover and refit internal corrections. It fixed four of five wrong graphs in all four scenarios. The actual second comparison failed to beat it. There is no independent evidence here that the extra measurements improved the wiring decision. The [fresh challenge](switch_plan.md) removes this ambiguity by giving three different mechanisms exactly the same initial observations.

Replay in a copy of evidence with the published adapt inputs and scores. The original screen used 877.75 summed worker seconds excluding that history and the subsequent filter replay. This is a diagnostic with more work per case. It does not establish a reduction in computation.

```sh
for i in $(seq 0 23); do node rewire_panel.cjs adaptbase_$i.jsonl > rewire_$i.jsonl; done
python rewire_read.py > rewire_results.json
node rewire_check.cjs $(printf 'rewire_%s.jsonl ' $(seq 0 23)) > rewire_check.jsonl
python rewire_recheck.py > rewire_recheck.json
```
