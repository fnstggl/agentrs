# Foreign-route readback

The 40 sender records link to the Rival purchases and Guide release fitted at 16. Every grouped sender sent exactly the six slots in its selected group containing zero. The other 24 packets were empty. That leaves 96 payload bytes across the 40 senders, excluding the shared public crosswalk. Both receiver populations used each sender. All 80 purchases, 560 arm results, prediction and edit digests, held forecasts, restored programs and fresh sign fits matched. No release missed its budget or tied on sign.

## Does the guard help?

The guard rejected **all 32 intact packets** on changed receivers, so guarded use exactly reproduced deletion. Both incorrect and correct fragments were lost. Misleading harm fell to zero because no intact packet was used. This does not establish selective transfer.

| Population and law | Deletion | Intact | Rotated | Guard intact | Guard rotated |
|---|---:|---:|---:|---:|---:|
| Aligned Issue | .81372 | .68994 | .67792 | .81372 | .81372 |
| Aligned Extend | .72919 | .49396 | .54449 | .72919 | .73145 |
| Misleading Issue | .81976 | .45422 | .54327 | .81976 | .81824 |
| Misleading Extend | .71490 | .38483 | .43011 | .71490 | .71490 |

Each row averages eight paired groups. Unconditional intact use lost more than .02 on five misleading devices per law. Its bias changed the pool and the final graph on every changed receiver. Only 16 of the 32 graphs actually contained the indicated group. Twelve fell back to a simple rule. The bias acts on assignment proposals, with a fresh competition over the paid errors and projected estimates. All 32 intact fits got the sign right. Simple controls never received a nonempty packet here, so they cannot demonstrate safety under a misleading nonempty donor.

Only two intact aligned predicates were exactly correct, both for 1225800. In that group the fifth request returned eight after a +4 fault on a true bill of four. That apparent contradiction vetoed the correct group on both laws. Intact use before the veto would gain 90/2048 on Issue and 165/2048 on Extend. Two rotated predicates passed despite being wrong, both for 1225803. The changes were +37/2048 for aligned Extend and −25/2048 for misleading Issue. The measured tests leave 15 nonanchor memberships untested. The test suite constructs two distinct predicates that agree on every tested slot.

As a retrospective check only, substituting the actual receiver anchor group in the validation calculation passes on 10/16 aligned cases with the measured noise, 14/16 with clean bills. The corresponding misleading counts are 12 and 16. No such substitute was given to a fit. The receipt also integrates the probability of passing over independent redraws of the eight comparison errors, conditional on each recorded packet, receiver and chosen menu. For each predicted class, multiply 79/80 for each correct membership and 8/80 for each incorrect one. Each factor permits a matching observed magnitude or one of seven ignored magnitudes. Subtract (7/80) raised to that class size to require at least one interpretable agreement. Multiply the two class results. The mean aligned pass probability of the actual intact packets was about .147 under both laws. Grouped devices share errors within a group, so these marginal means should not be multiplied across devices.

## Scope and replay

The transfer reader independently constructs the receiver groups, public slot permutation, sign reversal, paid menus, guard, matrix interventions and altered held traffic. It uses the separate review implementations in read_world, read_tape, read_machine, read, read_guidance, read_pool and read_guided, including the earlier Snap D01 interpreter. It replays each distinct proposal input within a receiver once and verifies every recorded arm against that result, including projected scores, edits and work. Identity of empty and deletion and of intact and restoration is required for program bytes, sign and predictions. The verified counts cover 184 sender and receiver search inputs including simple stops. Replay of candidate search uses independently reconstructed fixed-weight inference and exchange arithmetic. It takes the sender's paid Rival order choices as given and checks seals and responses. It neither retrains nor authenticates clocks or process isolation.

Sender acquisition refers to the existing full 32-order records, although only their first 16 orders reach the sender fits. Full acquisition charges sum to 61.528 CPU seconds, sender discovery 5.513 and packing .001. The 1,280 fresh receiver orders cost 33,280 moves. Receiver acquisition, fit, sign and held execution sum to .049, 41.715, .444 and 1.335 CPU seconds respectively. The receiver tick and trial totals cover all seven arms including reruns. The reported replay work counts reuse identical inputs. The fee sums omit earlier practice and training, receiver environment generation and outer bookkeeping.

Run from the evidence root with local original checkpoints under the standard practice directory, or use `--prior` for an equivalent directory.

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=$(mktemp -d)
export FARES_READ_LIB="$d/read.so"
c++ -O3 -std=c++17 -fPIC -shared fares/review/read_guided.cpp -o "$FARES_READ_LIB"
python -B -m unittest fares.review.test_read_reuse
python -B -m fares.review.read_reuse
```

Five tests passed. The readback took 8.79 CPU seconds with peak RSS 364,028 KiB. Those two receipt fields vary by run. The `per_change` vectors contain group, rule, population, hits by arm, selected mode by arm, intact correctness and rotated guard admission. No goal answer or actual recipient membership reaches the reconstructed proposal or guarded decision.
