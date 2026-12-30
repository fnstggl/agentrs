# A remembered partition changes which experiments get bought

[Design at 65f517f](latch_plan.md) · [Complete results](latch_result.json) · [Independent scoring implementation](lab/latch_verify.py) · [Replay log](latch_replays.txt). D09 development, G2 failed. The original ledger remains binding.

Previously a host handed a recipient a single paired part. Here the same bank contains parts extracted from three different solved combinational devices. No matching serial reaches the buyer. A single internal bit now feeds a recurrent transition. The only visible result is the final output of a reset sequence. We supplied one state bit, a ternary function grammar, the wiring search, a fixed mixture prior and disagreement acquisition. The new operation values came from experience. The 57,800 possible controllers are enumerable. No discovery of recurrence or of a general update algorithm is claimed.

All 384 cases are included. On 96 recurring and 96 independently redrawn problems respectively, paired 95% intervals resample 32 whole histories. Each held-out score uses 256 fresh sequences.

| Accuracy | Recurring | Redrawn |
|---|---:|---:|
| Same learner at 8 | .6572 | .6430 |
| Same learner at 12 | .8297 | .7177 |
| Uniform prior on same 12 labels | .7410 | .7322 |
| Frozen live graph, refit at 16 and at 32 | .9903 | .8896 |
| Suppress memory only in reader at 16 | .9814 | .8901 |
| Suppress memory in buyer and reader at 16 | .9502 | .9324 |
| Freeze forecasts at 8 for buyer at 16 | .9146 | .8435 |
| Cut interior signal, refit at 16 | .6565 | .6451 |
| Fixed part library at 16 | .9916 | .7294 |
| Same-prior restart on all 16 labels | .9930 | .8902 |
| Same-prior restart on all 32 labels | .9990 | .9940 |

At 12 the prior adds 8.87 points [5.71, 12.22] over uniform on recurring problems but loses 1.45 [−3.22, +0.50] on unrelated problems. Harm cannot be bounded below two points. At 16, with buyers collecting their own data the corresponding gains are +4.01 [+1.88, +6.47] and −4.28 [−7.90, −0.83]. With identical purchased data only −0.05 points remains in the latter comparison. The buyer considers a split valuable when posterior probability is balanced. If most probability is assigned to just a few familiar functions, a balanced split can leave many unfamiliar alternatives indistinguishable. On unrelated problems 44 live arms reported a single survivor at stop versus 58 for uniform. One shortcut can also declare a singleton without checking all hypotheses. These comparisons motivate a direct buyer and reader crossover.

All 384 exact cold reconstructions at the stop matched. Intersecting constraints sequentially or in a single pass produces the same solution here. Live cannot beat this reconstruction. Edge destruction hurt both groups, restoration was exact, and neither control lost ground. The two-entry refit cannot repair a wrong transition. The late restart can change it. This is a real failure to carry enough structure through the 32-label test. Stop using this solver to claim retention beats restart. Keep it for one causal acquisition test. Do not open E–H.

The 56.42 CPU seconds are for all trial arms excluding prior acquisition, separate audits and design. The cold and live filters processed equal transition counts at stop. Live also paid for experiment planning. Fixed 16 and 32 endpoints count passive refits. No savings or human comparison is claimed. Each live graph ran in two fresh interpreters with all steps independently checked. Replaying the full generator and policy reproduced the trajectories apart from timing. This is internal verification.

```sh
# From evidence with NumPy installed
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m lab.relay_unpack /tmp/latch_sources
python -m lab.latch_report unpack /tmp/latch_b
python -m lab.latch_report /tmp/latch_b | cmp - latch_result.json
seq 600 631 | xargs -P 5 -n 1 sh -c 'python -m lab.latch_report /tmp/latch_b "$0" /tmp/latch_sources' | sort -n | cmp - latch_replays.txt
# New copy of the full experiment
mkdir /tmp/latch_a
seq 600 631 | xargs -P 5 -n 1 sh -c 'python -m lab.latch_trial /tmp/latch_sources "$0" /tmp/latch_a/"$0".jsonl'
```
