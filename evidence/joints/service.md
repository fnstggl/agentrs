# Service requests for an updated assembly forecast

Independent operational diagnostic under negative structural results.
The procedure measured is the original learned solver at each prefix
using its learned prior and the actual [Seeker](seek.md) orders. No
change to scoring or promotion. Compare the cost of providing a
fresh program, complementary calibration and executable predictions
on requests arriving at 4, 8, 16, 32 readings. Include the control
where only the final decision is requested. Only the order and reply
currently released by the clock can enter a solver. No lookahead.
Each service solution may reopen on arrival. This does not replace
the separate frozen decision.

## Implementations

* Live updates the full ordered posterior as observations arrive,
  retaining that learned inference state between requests. Store
  minimal sufficient counts for fitting.
* Reset removes prior episode inference after each service. It can
  reuse all public immutable setup, initial learned priors and
  observation logs, and process all received rows together.
* Counts updates only two integer vectors for positive responses
  and clean bits. Recover the posterior at a requested decision from
  the ordered count likelihoods tabulated over all 18 heads.
* Cache does the same ordinary count reduction with a dictionary of
  computed word predicates. Charge new word encoding and storage.
* Batch uses the full public history and a vectorized pooled count
  fit from scratch. All solvers can precompute these common prefix
  likelihood tables and the assignment basis once. Equal access.

Use the same inexpensive risk evaluation, eligibility and projection
across all five methods. Charge receipt, calculations, graph creation
and validation, serialization, and cold deployment using the prefix
for a fresh readout. Service returns a graph and both probabilities.
The independent application check computes actual forecasts on the
full held goal set outside the service clock with the same cost
accounting for each solver. Report bit disagreements, Q at each
deadline, misses, times, payload sizes and process high-water mark.
Use 10 single-thread CPU seconds cumulative per installation per
schedule, 512 MiB including common setup in the peak, normal action
limit 256, the previously measured acquisition costs separate and
identical. Charge a new common solver setup to each complete
40-installation workload. Keep initial training and readings
separate and report fully charged totals as well. Disk checkpoints
and timing-only harness orchestration stay outside service CPU.
Storage payload covers retained arrays, cached words, prior and raw
evidence. Report runtime overhead separately through peak RSS.

Rotate call order by installation, and the single vs multiple schedule
by group. Use all 40 installations with pairing in eight groups.
The proposed practical benefit is at least 10% lower solver CPU than
every other method at equal quality. Require exact deterministic
program agreement with the designated computation and zero misses,
noninferiority at every deadline within .001 Q, and support over
the fastest competitor in paired uncertainty. Examine whether
the savings disappear on Reset. Require simultaneous two-sided
95% bounds at the independent group level on quality and time,
adjusted across all method and deadline checks. A faster generic
alternative with identical service output refutes the point estimate
for this run. Timing data are hardware-specific. Do not use them as
a substitute for a D09 structural result.
