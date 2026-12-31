# Practice and update readback for the gauge study

From the evidence directory run `python -B -m gauge.review.train_replay`
and `python -B -m unittest gauge.review.test_train_replay`. The public
reader uses the three training archives and the parity archive. Add
`--cache work/.cache/gauge/prior` to include local training files. The
two saved receipts include the original local files, including historical
costs. Running solely from the archives sets `local_check` to false.
Use the archived records for portable verification. The optional cache
checks expect the original clock records.

To reproduce both receipts from the evidence directory, run

```sh
python -B -m gauge.review.train_replay --cache work/.cache/gauge/prior > train_replay.json
python -B -m gauge.review.train_replay --cache work/.cache/gauge/prior --all-groups > train_all.json
```

The smaller replay checks group zero in full. The second replay adds the
remaining seven groups and leaves the shared receipt fields unchanged.

## Reconstruction

There are 800 distinct blocks of 100 simulated installations, shared
between treatments. Regeneration from the separate order and response
streams matched all raw tensor digests and all locally stored arrays.
Eight histories together bought 2,560,000 orders with 61,440,000 token
fields and 20,480,000 readings for 25,600,000 actions. Every practice
block matches its original meter and charge on reuse. The two anchors
replace two orders in an initially balanced schedule on half the cases.
Each discretionary position on those cases has a 19% chance of
using the reference connector. Realized connector counts can differ.

Each arm uses the same 800 case permutations and 3,200 prefix draws. The
12,625, 13,700, 40,500 and 13,175 appearances at 4, 8, 16 and 24 orders
are common to each arm. The repeat arm reuses only 800 distinct
installations, the first 100 from each history. Shift rolls the eight
target words of **replies** by one installation within each 25-case
minibatch. The future input tokens, paid features and fitted calibration
stay with the original case. All pre-update losses use true continuations
at 16 orders. For repeat they concern the same block across steps.

The reader reconstructs the 20 local feature sums by integer
histograms, adds counts and two public tags, and uses separate tensor
code for attention, gated recurrence, quantization, the six-calibration
mixture and continuation loss. The proposer uses only the prefix.
Within-word context can include later replies from that same purchased
word. The final eight words enter the training objective. Changing
unobserved middle orders left the objective unchanged in a test.
A NumPy finite-difference check holds the rounding residuals fixed
to test the specified straight-through derivative on both real and
shifted targets. It does not approximate a derivative of the discrete
deployment function.

## Scope of the saved runs

* All 96 initial and milestone parameter commitments were linked to
  the histories and verified on local arrays. The reader also regenerated
  the initial states from their random streams.
* Across eight groups all 24 trajectories matched exactly at 2,400 block
  boundaries, including pre-update losses, 9,600 minibatch losses,
  squared errors and norms, final model and Adam moment tensors. The
  two-block interrupted and continuous histories agree on the published
  seal, which also matches the live run. A fresh optimizer loaded at
  the first live boundary of group zero reproduced subsequent steps.
* Across the 9,600 recorded gradients, only repeat exceeded the clip
  threshold, nine times with a maximum pre-clip norm of 34.35.

The implementation imports no study modules. It shares NumPy's PRNG and
PyTorch's CPU linear, GRU, automatic differentiation, clipping and Adam
routines. Bitwise replay may depend on those versions. The recorded
one-thread checks took about 30 and 203 CPU seconds respectively.
Training clocks include the block loader, which can generate missing practice data. Adding practice
timers to training timers may double count generation. Historical clocks
and process isolation are not independently authenticated. The reviewer
also implemented an earlier conventional comparison. This readback is
confined to practice and updater training and gives no deployment or
model superiority assessment.
