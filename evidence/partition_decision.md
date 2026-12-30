# D09. Memory can bias the choice of evidence

[Predeclared comparison](partition_plan.md) · [All contrasts and counters](partition_result.json) · [Replay log](partition_replays.txt) · [Previous experiment](latch_decision.md). Preserve the original ledger. The acquisition criterion failed, as did G2. Retire the latch proxy for research on representation invention. It supplies the full hypothesis class. The following narrowly tests how previously discovered content affects prediction and which experiments are bought.

Both the learner and the conventional control can enumerate every legal two-gate controller. A memory-heavy buyer seeks a 50/50 split of predicted probability. A count-balanced buyer aims to divide the surviving hypotheses in half. The new buyer tries to keep both branches identifiable with the number of bits left and maximize the worse of the forecast variance reductions with and without memory. It gets neither a match indicator nor a known donor identity. We infer only the component truth masks on previous devices. We supplied the buyer objectives and the one-bit recurrence.

## Observed

Each row uses the same reader with memory unless specified. These are independent test-word accuracies with 16 terminal labels per recipient. There are 192 devices per column, clustered by 32 histories. Two other columns for keep and relabel are in the machine-readable record. Unrelated cases can overlap by chance.

| Buyer | Recurring | Unrelated |
|---|---:|---:|
| Count-balanced, reader without memory | .9428 | .9327 |
| Count-balanced, reader with memory | .9864 | .9332 |
| Memory-weighted | .9969 | .9231 |
| New protected buyer | .9909 | .9422 |
| New buyer, reader without memory | .9667 | .9433 |
| New buyer, edge removed | .6730 | .6745 |
| New buyer, cold with identical evidence | .9909 | .9422 |
| Restart with all 32 | .9985 | .9964 |

On unrelated devices the new buyer gains 1.92 points over the memory-weighted buyer [0.36, 3.65]. Its gain over ordinary purchases with the same reader is 0.91 points [−0.71, 2.52]. On recurring devices it loses 0.60 points [−1.13, −0.19] to memory-weighted purchases, and the gain over ordinary purchases is only 0.45 [−0.14, 1.03]. The latter interval fails the prespecified superiority test. No overall buyer win. With ordinary purchases held fixed, putting the old parts back into the reader alone changes mean recurring accuracy by 4.36 points. This is a better starting distribution for inference.

At 12, keeping the protected buyer's evidence fixed, memory helps on recurring devices by 7.76 points [5.57, 9.92] but hurts on unrelated ones by 2.04 [0.84, 3.20]. Reusing an inappropriate prior can therefore harm interpretation as well as acquisition. These 12-label contrasts are diagnostics. The previous experiment used different tasks and a different fill policy. Do not subtract performance across the two studies.

The 32-label readout refit leaves the protected graph at .9909 and .9422. The late restart is better in both groups. More labels cannot separate states that a one-bit output partition already combined. An all-in comparison cannot favor an adaptive memory search here. The reader at 16 literally uses the cold solver. The 137.59 CPU seconds include all trial arms, excluding verification and prior acquisition. All buyers calculated all three scores. E.g. on unrelated cases the new buyer used 325.2 million forecast transitions against 316.0 million for ordinary. Passive labels cost the same as active labels. There is no savings claim.

Keep count-balanced acquisition with the memory reader as a simple control. Hold E–H. For a genuine invention test remove the supplied controller enumeration. Test whether a learner can invent a variable number of internal distinctions that make future labels useful after freezing the graph. Preserve a strong restart with the same prior and measurements.

```sh
# From evidence. Supply a new output directory each time.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m lab.relay_unpack /tmp/part_sources
python -m lab.partition_report unpack /tmp/part_check
python -m lab.partition_report /tmp/part_check | cmp - partition_result.json
seq 600 631 | xargs -P 6 -n 1 sh -c 'python -m lab.partition_report /tmp/part_check "$0" /tmp/part_sources' | sort -n | cmp - partition_replays.txt
mkdir /tmp/part_new
seq 600 631 | xargs -P 6 -n 1 sh -c 'python -m lab.partition_trial /tmp/part_sources "$0" /tmp/part_new/"$0".jsonl'
```
