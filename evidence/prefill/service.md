# Retention under repeated requests

A separate operational comparison on all 80 Information histories.
Independently require 32 predictions at each of purchases 4, 8, 16
and 32. Include one final request at 32 alone. Use the original goal
law with eight examples per length from Random(17996350+64g+n).
Answers never feed back. Each request may use the entire public
record so far. Choosing a fresh program at 32 here has no effect
on durability.

* Recompute the live procedure on the full record using the same
  decision at every deadline. Allow an ordinary cache of the program
  and reversal losses when the chosen program is unchanged.
* Update the observed local effect counts from only new purchases.
  Recompute the learned policy on the current statistics, reusing
  the ordinary program cache as above. The network has no learned
  state across deadlines. This ordinary sufficient statistic and
  cache constitute its entire reusable state. Dropping specifically
  learned persistent information leaves that procedure unchanged.
  Compare their selected program hashes, reversal costs and
  predictions exactly. Keep direct dispatches in every arm.
* Also run the deterministic forced-link choice, the direct
  calibration and the two partial posterior optimizers on each
  prefix. Reuse identical graphs and cumulative sign costs.
  Preserve candidate evaluations, repairs and sampler work.
  All methods may use the stored parameter prior and ordinary
  in-process library caches. Include an actual standalone refit
  on the final prefix with no previous service state for each.

Single CPU thread. Per stream cap four CPU seconds, 1 MiB of
serialized working state and 1 GiB process peak. Charge all fit,
increment, cache, scoring of paid evidence, serialization and
inference. Record common prefix charges, setup and verification
outside the service limit. A missed or later deadline receives zero
hits. Compare cumulative work, state sizes, failures and exact match
quality at every deadline. A learned retention claim needs at least
10% CPU savings over every equally accurate alternative with paired
support, accuracy within one point at every deadline, and loss of
the gain after removing only learned retained information. A shared
implementation is timed once. No such gain is possible when the
ordinary incremental state is identical. Report that result and the
other contrasts, without attributing generic reuse to learning.
