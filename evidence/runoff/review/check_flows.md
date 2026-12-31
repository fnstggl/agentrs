# Independent runoff preflight

Run from the evidence directory using only the Python standard library. The scalar reader imports no application modules. Its replay took about 1.5 CPU seconds.

```
python -B -m unittest runoff.review.test_check_flows
python -B -m runoff.review.check_flows | cmp - runoff/review/check_flows.json
```

## Count, timing and reference deployment

The independent recurrence tracks cumulative supplied volume minus evaporation, retained water and undelivered water. Drying removes one unit from each previously nonempty tray. The only possible new sender is the selected inlet. Its excess goes either to the paired sink now or to a separate one-tick queue. Prior queues reach the sink after drying. There is no final flush. In particular a simultaneous arrival, local input and prior retained level can reach 8+8+6 = 22 before retention. A queue is neither lost to drying nor counted as runoff.

A separate emitter regenerates each canonical graph and checks its length and digest. The interpreter handles the D01 integer subset in these artifacts, including static limits, typed edges, bounded gathers and one delayed write per cell. A write followed by a read in the same tick still exposes the old value. Tests change that dependency, include the 22-unit case, distinguish an empty last tick from no tick, and exercise malformed inputs, overflow, clipping and an unidentified slope.

| Feature | Nodes | Registers | Charge | Maximum table length |
|---|---:|---:|---:|---:|
| Untreated | 5 | 1 | 149 | 144 |
| Local | 76 | 9 | 1,868 | 144 |
| Direct | 76 | 9 | 1,868 | 144 |
| Transit | 84 | 13 | 1,876 | 144 |

All 400 measured replies, 5,120 noiseless goal means and 60,955 D01 prefix counts reproduced. The 1,024 no-purchase control goals at unit slope were exact. Rational through-zero regression on the recorded binary64 observations and independent scoring recovered all preflight grades. Every fitted true feature passed every goal in these data.

## Noiseless identification in the registered probe family

For six full doses with drying, a sink of capacity b collects 43−b alone. A source of capacity a feeding a sink of capacity c collects 38−a−c under Direct and 32−a−c under Transit. In Direct the pair loses ten units to evaporation. In Transit the last seven units remain queued and nine units evaporate.

For alternating trains of six full doses at distinct inlets, an unrelated sink contributes 20−b. An unrelated source contributes 16−a−c unless it goes second under Transit, when the last dose does not arrive and it contributes 12−a−c. If the two inlets are linked, add 3+b to the sum under Direct, 4+b under Transit with source first, or 2+b under Transit with source second. The extra counts account for sharing the receiving tray. The four-tray census checks the formulas against the independent recurrence. Orientation, capacity and pairing enumeration give 1,944 models, 1,404 distinct solo directions and 1,944 distinct directions including ordered alternating trains. The largest solo ambiguity is two. The full integer table hash and example pair agree.

A separate finite argument extends the noiseless construction to eight sites. The two opening signals are nonzero for untreated runoff only. Equal homogeneous readings among the remaining laws distinguish Local. For a structural case the four largest absolute homogeneous means identify sinks because their counts range from 37 through 41, strictly above either source range. Consider a source i and potential sink j. Enumerate all capacities a for i, b for j and c for the actual recipient, with c=b when i feeds j. For each timing law compute the three counts for i alone, j alone and i then j alternating. Divide by their integer GCD. Among the 300 local possibilities all 140 distinct directions each determine the raw count vector, timing law, linked status, b and a+c. The check records the digest of this mapping.

Thus the first such alternating query resolves timing, one linkage and the common signed scale in the noiseless problem. To match the four sources, test each against remaining sinks until success or elimination. At most 3+2+1 additional-pair queries suffice including the first one. Sink capacities follow from solo values and source capacities by subtraction. The two openings plus eight solo lines and up to six alternating lines fit in 16 purchases. This is a statement about querying exact means. Noisy readings can change the order or make any exact ray assignment invalid.

## Gaussian limits and fit scope

The Direct and Transit twins differ on four source probes by exactly six signed gain units each. Their Euclidean mean difference on the ten measurements is 12 times absolute gain. Under known simple alternatives, equal priors and independent errors with common standard deviation 1.25, projecting onto the difference of means yields optimal binary error Φ(−distance/2.5). The observed designs imply roughly 0.54% to 1.74% on the best single probe and 0.000017% to 0.00122% on all ten. These calculations concern two specified simple alternatives. The actual observer lacks their parameters. Finite Gaussian likelihoods remain positive under all legal models, so perfect discrimination with certainty does not follow.

For a fixed ten-probe design and true feature vector z, the unconstrained gain estimator is normal with mean equal to the true signed gain and standard deviation 1.25 divided by the Euclidean norm of z. For a goal count m>0, accepting a prediction requires the clipped estimate to be within 2/m of that gain. Remove a tail whenever its clipping endpoint already lies inside the acceptable interval. Zero counts always succeed. The resulting expectation over repetitions of the meter is 1,023.9767 Direct and 1,023.9624 Transit successes per 1,024 fixed goals. This expectation uses linearity across dependent goals. It does not condition on a noise-adaptive schedule or on choosing a feature from those observations. A fit with all z zero uses +1 by convention, even for negative orientation.
