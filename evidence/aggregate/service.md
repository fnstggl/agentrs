# Serving several prefixes of the meter run

Operational diagnostic under the first editor, separate from the
two revisions and from the frozen representation comparison.
The learned updater is recurrent across internal reasoning steps.
It carries no hidden neural state **between** measurements. The
reusable output of the computation is the compiled graph.

On each of the 32 select and store streams of the integrated buyer
serve 16 new eight-mask words each at 4, 8, 16 and 32 measured runs.
Repeat with only a final request. Generate the words with Random
seed 971833 + 100g + n at deadline n of group g. Structural changes
are permitted. Provide only the currently available rows and the
current request. No future measurements, no grades between calls.
Use a single CPU thread, randomized method order, 10 cumulative CPU
seconds per stream, 1 MiB of serialized mutable state beyond frozen
model and fixed proxy computations, and 1 GiB process peak. Include
starting, fitting, serialization, lookup, refit, reloading, prediction
and failed work. After a missed deadline score zero on all further
requests. Common upstream practice, acquisition, imports, immutable
proxy construction and judging remain separate.

* Run the learned graph selector and cache its output when it
  still explains every newly arrived measurement under the previous
  calibration. Refit each served head on all current rows. Compare
  to the identical computation with this cache removed. The ordinary
  memo of the same graph under the same policy is identical by
  construction, so no learned saving over that control is possible.
* Run a stricter generic memo rule. Reuse iff a new measurement
  does not duplicate a final mask with a contradictory count and
  the old head predicts the new answers. This guard only blocks
  reuse of a static graph. Run the Gaussian projection from scratch
  and the conventional hard search on every current prefix.
* Compare an ordinary incremental sufficient statistic for the raw
  flag graph with optimized recomputation of the same predictor.
  Store normal equations, update with only new observations and
  refit using the common constrained ridge prior. Charge VM execution.

Require 10% CPU savings over every comparably accurate method and
at most one percentage point of quality loss at each request with
simultaneous paired support. No promotion by service performance.
Record actual quality and savings, including negative savings. This
diagnostic can characterize ordinary memoization even though it cannot
establish a specifically learned causal advantage.
