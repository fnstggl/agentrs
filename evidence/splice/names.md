# Revealing the return removes the need to infer latent states

The [method check](trial.md) used six exposed fixtures, one draw at each
size. Counts include unreachable entries. The following are numbers of
total operations consistent with random measurements. A dash means the
run hit its limit, leaving the count unknown. The last column uses a
different, adaptive experiment and gives the purchases to recover all
reachable behavior. No score comparison across transcripts is intended.

| States × events | Ordered diagram 16 | Ordered 32 | Shortest 32 | Demand 16 | Demand 32 | Access words |
|---|---:|---:|---:|---:|---:|---:|
| 2 × 3 |10|8|8|10|8|3|
| 3 × 3 |735|729|729|735|729|3|
| 3 × 4 |1|1|1|1|1|12|
| 4 × 4 |–|–|2|34|2|16|
| 4 × 6 |–|–|–|–|68|24|
| 5 × 5 |–|–|–|–|4512|25|

[All cases](trial.json) include forecasts, timing, work and exports.
Changing variable order alone rescued none of the timeouts. At 16,
shortest-first completed the same three shapes as chronological.
At 32, demand-driven inversion finished all six. On the first two,
only reset is reachable and all survivors at 32 behave identically.
In contrast the 4 × 4 witness correctly answered all eight forecast
questions despite a second possible behavior. Event forecasts on
these exposed words are debugging checks only. Exhaustion on 4 × 6
and 5 × 5 at 16 includes, respectively, 1,694,237 and 1,520,722
forecast nodes within two million visits each. Neither partial
witness certifies a distribution. All completed calculations for the
same observations agreed. The size checks used 8.68 CPU seconds for
incremental fitting, 44.06 for the 48 fresh calls including checks and
0.006 for access. Peak reported process RSS was 123,200 KiB. Work
units and caps differ by solver.

[Independent exhaustive review](review/operator_check.md) matched both
implementations on 1,682 small fixtures, including 861 contradictions.
It proves breadth-first access minimizes the worst-case number of
purchases on each of the six shapes. It does not independently certify
the large counts. The bound requires directly revealed state names.
Keep this as a regression for inversion only. All six shapes admit
certain recovery by a conventional policy at 32. The next method
question is whether the effects of public continuations can teach
the learner to recover a latent distinction when the report is a bit
shared by several states. No gate evidence or new application.

Recheck in a clean evidence tree without overwriting the measured file.

```sh
build=$(mktemp -d)
export SPLICE_COLD_LIB="$build/cold.so"
c++ -O3 -std=c++17 -shared -fPIC splice/cold.cpp -o "$SPLICE_COLD_LIB"
python -m unittest splice.test_inverse splice.test_cold splice.review.test_check_operator
python -m splice.review.check_operator | cmp - splice/review/operator_check.json
python -m splice.repeat
```
