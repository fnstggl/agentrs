# Can earlier messages reduce decision time?

Separate retention diagnostic on all 40 Pairs installations.
Use the first learned procedure, whose messages actually
generate candidates, with the same paid quantiles and
selection. At 16, 20, 24 and 32 make a new decision with
a new readout from the prefix available at that time. Keep
one final-only control. No votes from later positions in an
earlier decision. One underlying purchase of 32 orders per
installation. Five CPU seconds per decision, 20 cumulative
and 512 MiB. Keep the same cap charges, external judging and
zero score on misses. No new training or tuning.

All methods can reuse the same deterministic public
permutation table. Build once per workload and include
the charge once per arm. Keep the fastest implementation
of the same calculation. Time program construction, reading
and writing any retained bytes, all proposals and a new
rotation fit. Compare the following service methods.

* Fresh uses the precomputed table to reconstruct every
  currently paid response per ranking, then recomputes
  all four learned updates from uniform mass.
* Cache saves the first 16 response vectors and reads only
  the remaining rows on later calls. Incremental appends
  new response rows and carries the set of rankings that
  never hit an empty bin. Both recompute the messages. Also
  cache the initial uniform per-order histograms in the
  incremental variant for use by the shared recurrence.
* Warm carries the same incremental data plus the learned
  distribution **before** hard filtering. Initialize the
  next log weights at half the centered previous log mass
  and run just two update steps using all paid rows. Remove
  that information alone and run the same two steps from
  uniform mass. Use the same progress inputs (steps three
  and four) and zero prior messages in both branches.
  The initial call in both cases uses four steps.
* Reuse the fresh 32 decision with its full startup cost
  as the one-call control. Service time includes common
  startup, with buyer work reported separately.

Require identical artifacts for all exact implementations
including the archived program at 16 and fresh rebuild at
32. Deny retention support if any deadline misses, the
20 percent useful reduction does not survive the fastest
baseline or deleting the learned state does not remove the
gain. Guard a 0.02 noninferiority margin per class and
deadline. Use the original paired simultaneous allocation.
Keep every control and report quality even for faster arms.
