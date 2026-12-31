# Better ranking alone cannot close the gap

D09 exploratory screen. No gate replacement. The deployment
[schedule](synthesis.md) held prices, bought words and the scorer
fixed. The [practice checks](review/council_practice.md) cover the
single-order forecaster. It learned to predict comparisons. The
question here is what that buys after the actual ballot search,
a separately supplied conventional ranker, D01 export and independent
refitting. All entries below are mean Q × 100. Each row uses eight
paired groups. Values on a common group are dependent.

| Feedback buyer | Leader 16 | Frozen 32 | Appeal 16 | Frozen 32 |
|---|---:|---:|---:|---:|
| Untrained |90.541|90.546|78.782|75.493|
| Shuffled |90.643|90.645|76.995|76.997|
| 100 |93.532|93.640|87.876|88.628|
| 1,000 Live |93.671|93.772|88.142|89.066|
| Fresh same prior at 16 |93.671|93.772|87.885|88.902|
| Direct utility |81.692|81.712|87.839|89.237|
| Paid likelihood |86.905|86.944|87.820|89.300|
| Replace voting operands |93.614|93.706|87.895|88.670|
| Remove previous reference |93.671|93.772|78.916|79.044|
| Sham, restoration, identity |93.671|93.772|88.142|89.066|
| Conventional projection and Union |93.902|93.984|87.976|88.487|
| Best Live candidate on each held test, privileged |93.761|93.880|88.412|89.513|
| Conventional projection rebuilt at 32 | |94.695| |91.028|
| Fresh same prior rebuilt at 32 | |94.250| |92.333|

The conventional entry above is one competitor. Retain the whole
[pilot](review/pilot_check.md) including conditional MAP. Q at 16 on
Route was 98.100 for Live and 99.080 for projection. Keep and Invert
matched projection at both budgets. Union kept the conventional
winner on every installation. In particular a lower synthetic loss
did not guarantee a higher measured Q on Appeal. The previous reference
matters substantially. A small mean vote cut effect alone cannot
establish novel voting.

At 32 the **best possible reranking** of each original 16 bank
misses even conventional projection rebuilt on all eight Leader and
all eight Appeal histories of the feedback buyer. Also compare all
fixed schedules below, using an independent privileged choice per
installation. The same mean obstruction applies to both fresh solvers.

| Buyer and law | Frozen | Privileged | Projection rebuilt | Learned rebuilt |
|---|---:|---:|---:|---:|
| Climb Leader |93.078|93.275|94.305|93.681|
| Climb Appeal |87.412|87.890|90.247|91.019|
| Blind Leader |93.467|93.581|93.950|94.060|
| Blind Appeal |87.217|87.704|90.602|90.291|
| Triples Leader |91.534|91.933|92.472|92.384|
| Triples Appeal |83.598|84.309|85.250|85.921|

Averaging each group's maximum number of directed triangles gives
11.25 on feedback Leader and 15.625 on feedback Appeal, against
119.875 in the generating relation. Even the fewest pair errors
average 52.625 and 51.75 of 276. Matching cycle count is neither the
objective nor a sufficient repair. Different cycles may be useful.
This screen cannot separate absent evidence from deficient generation.
Continue by crossing less transitive experience with a change to how
the network receives uncertain challenges. Preserve cheap cold
reconstruction. No credible lower bound for superiority. With eight
groups the plan's simultaneous Hoeffding radius for differences
exceeds their full possible magnitude.

## Accounting and replay

After the [pilot](rival_plan.md) and practice, build the insertion
library and run from evidence in an independent checkout. Keep
existing archives for readback. Regeneration uses clean output paths.
Single threaded CPU, g++ 14.2, Python 3.12.14 and PyTorch CPU.

```sh
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared council/ballots.cpp -o work/.cache/council_ballots.so
for b in rival blind climb triples
do
    python -m council.deploy "$b"
    python -m council.deploy "$b" identity
    python -m council.grade "$b" ballots evaluated
    python -m council.localize "$b"
done
```

Across 160 installations the synthesis blocks used 79.617 CPU s
including all generations, shared candidate objectives and emissions,
plus 12.898 setup. Every eligible selection is charged the whole
common objective, and Union also the pilot comparison. These
overlapping charges sum to 361.365 s, max .716 per selection and
342,636 KiB peak. No cap failures. Identity reconstruction took
21.162 s plus 8.724 setup. Scoring 4,320 endpoints used 34.628 s.
Separate localization of 2,181 candidates used 22.719 s. These are
internal meters, excluding interpreter startup, transport and archive
I/O. No savings claim. Sensor noise, synthetic forecasts and the
small group count limit generalization.
