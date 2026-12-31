# Checking delayed evidence, transfer and service

The readback reproduced 3,560 graded decisions across the four
diagnostics. All stored score masks, fresh sign choices, predictions,
commitments and resource decisions agreed. The follow-up sections
of the joint report matched on 90 cells, 78 cost entries and 1,530
paired contrasts. None of those intervals excludes zero.

## Findings

* All 16 structural devices in the original late comparison had their
  first clean prediction error on order 1, tick 1. The underlying
  order first reports a clean conflict during order 17. The initial
  lag fit to the constant scripts made an immediate error.
* On the two-key opening, all 16 structural first errors occurred
  during order 17. For four devices the error tick differed from the
  tick of the first actual conflict. Reopening fixed the first error
  for 4 of 8 Protect devices and 6 of 8 Promote devices. The fresh
  script score improved over the frozen graph on all 16. None reached
  .95. In both late comparisons the same final heads were obtained
  using each branch's own observations or the common actual 32.
* Each of the 16 structural senders enabled **zero** passage slots.
  The actual message was byte 1 or 65. Every recipient already chose
  the sender's repair rule. On 15 devices the intact graph matched
  no transmission byte for byte. The remaining Protect score fell
  by 6 of 9,216 ticks. Wrong and misleading messages coincided on
  all 16 structural devices and both harmed all 16. These are the
  same adverse intervention in this sample. Restoration matched
  intact and deletion matched no transmission everywhere. The
  24 recognized lag devices retained their lag graph.
* Replaying 1,320 service decisions produced five accepted cache
  reuses and 43 rejected stale layouts. Retaining the learned starts
  used 14.7011 total cumulative CPU seconds at 32 across the 40
  tapes versus 14.5631 on erasure. Neither reached .95 on any
  structural device at that deadline. The population arm matched its
  fresh independent counterpart at both long deadlines and reached
  .95 on five Promote devices at 32. The measurements give no
  support for the proposed service saving.

## Method and limits

The reader uses the earlier independent `precedence_math` routines
for public draws, canonical records, resource conventions and
unrestricted layout checks. It reuses `precedence_practice` and
`precedence_guidance` for pair features, predictions and offer values,
and `precedence_read` for Active tape validation and ordinary solver
finalists. It imports no follow-up runner. A separate Boolean matrix
calculation applies each subset of enabled intermediate vertices.
A second interpreter runs the observed D01 instructions on the actual
serialized graphs. The two calculations agree on the evaluation
scripts and relevant calibration prefixes. Paid words are padded
after tick 24 for batching and truncated for scoring. Checks include
table contents, dimensions, resource charges, delayed writes, hashes,
head ties, individual hits, final twelve, whole scripts and the
best possible error after a one-bit readout collision.

For the learned fits the full check reloads checkpoint arrays against
the practice archive signatures. It reconstructs the 900 pair values,
prices the recorded initial and terminal layouts, checks retained
slots, and reconstructs the 64 subset forecasts, feature matrices,
value predictions and mask decisions for each structural menu.
Selection is checked on the retained alternatives. Search trajectories,
optimizer updates and claims of optimum discovery are outside scope.
The transfer checks the declared packets and all recipient bindings.
Records alone cannot demonstrate process isolation or exclude an
unlogged communication channel.

Each delayed unit materializes four 32-order tapes with the same
noise indexed by position. Each costs 832 moves on its own. The
recorded pure replay reuses the first 416 moves and adds none.
Counting the four full materializations gives 128 orders per unit.
Sharing the common first 16 and the first eight actual late orders
with the mutation gives 72 orders per unit before any additional
reuse of identical reset inputs. These counts describe different
accounting conventions. The final eight mutation inputs and reports
coincide with the end of the neutral branch. On the constant opening,
the repeat and neutral reports coincide at every tick despite the key
change. These branches cannot be treated as independent samples.

Costs are checked by addition of reported CPU and wall durations and
maximum recorded memory. Clocks are not independently authenticated.
Late and recipient loads include the selected pair weights and mask
prior. They omit some reads of the other releases in the prior helper.
The service histories instead charge the outer load and all earlier
builds and sign fits at each deadline. Active acquisition is separate.
The calculation rechecks the published paired bounds conditional on
the declared family size and group ordering. It grants no approval.

## Replay

Run from the evidence directory after regenerating the prior files
under `work/.cache/precedence`. Only the two fitted arrays per group
are required. Without local weights, append `--logs-only` to the
read and service commands to check recorded choices and commitments
without reconstructing the unarchived model outputs. Those receipts
carry different checkpoint flags and model counts.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest precedence.review.follow_tests
for stage in late narrow receive
do
    python -B -m precedence.review.follow_read "$stage" | cmp - "precedence/review/follow_$stage.json"
done
python -B -m precedence.review.follow_service | cmp - precedence/review/follow_service.json
python -B -m precedence.review.follow_summary | cmp - precedence/review/follow_summary.json
```

The compact law tables retain integer hits over eight histories of
9,216 ticks. In the late and transfer files, wins, losses, total
difference and worst paired difference are measured against the
specified common baseline. In service, CPU is summed over the
eight histories for that deadline and storage is the largest
serialized state in bytes. All coordinates for first errors start
at one.
