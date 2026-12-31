# Independent readback of the first learned deployment

The reader checked 240 paid prefixes across all three schedules. It reconstructed each of the 20 per-event products within its own eight-tick order, aggregated by the 18 connector and format slots, and checked count normalization and tags. The tentative orientation compares sums of eight replies on each of the two opening orders. A tie would assign negative orientation. None of the 120 records tied or assigned the wrong orientation.

The full run checked the local arrays and published weight digests at 48 history and checkpoint combinations. Functional linear projections, the two attention exchanges and explicit reset, update and candidate gates reproduced all 1,440 unrounded float32 output digests. Keeping the strided activation slices during the GRU updates matters for exact CPU rounding. All 77,760 rounded integer coefficients agreed. The replay also verified the 40 Info reset commitments from the regenerated outputs.

## Integer execution and controls

The independent reader rebuilt the product table and the 6,145-point nonlinearity via the logistic identity. Float32 tanh rounded identically across the entire table. It checked each released byte string and every state-token transition under the 2,640 programs, then propagated those transitions over both paid and held words. The reversal sham changes the sign of the additive term and of the emitted state. The internal coordinate follows the negated original at every tick. All 240 shams therefore give identical outputs to live. All 240 restorations also recover the original bytes.

**The history removal failed the equal-size control.** Every live release and sham has 14 nodes, one cell and 14,652 charged units. All 240 history removals have 13 nodes, one cell and 14,615 units. Suppressing both delayed coefficients makes two 36-entry lookups identical, so the emitter shares one zero table and uses its result twice. The exact difference is one instruction and 36 table entries. The recurrence still executes the zero gate. The archived size and charged work are accurate. The measured differences show the effect of the released history-removal program, but cannot support an instruction- or work-matched comparison. The format and interaction cuts retained the intended footprint.

Every history, format and interaction cut changed at least one held prediction per program. Four Info format cuts left all in-prefix raw predictions unchanged. On Info Flux, mean live minus format-cut quality was about .0360 at 16 and .0349 after the frozen refit. Live minus interaction-only removal was about .0029 and .0054. These effects describe the supplied template and paired development histories.

## Grades and reproduction

All 3,960 recorded grades matched the independent reader using exact integer likelihood products for the six possible calibrations and a separate float64 replay of the recorded head, display and score arithmetic. The 16-order release remained fixed for the 32-order refit. The 32-order cold graph was checked independently. All entries met their recorded caps. The receipt arrays use the stated arm order. Wins, losses and per-group effects compare live with each named arm. The `identical_function` count compares all emitted one-step transitions in the common coordinate, including states that may be unreachable.

From the evidence directory with the project dependencies, run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m gauge.review.induct_read | cmp - gauge/review/induct_read.json
python -m gauge.review.induct_read archive | cmp - gauge/review/induct_read.json
python -m unittest gauge.review.test_induct_read
```

The first command uses the local checkpoints under `work/.cache/gauge/prior` or a supplied directory. The second uses the public archives only. It accepts the released unrounded hashes and original coefficients, and checks the feature and history commitments, edits, integer execution, predictions, bills, grades and replay linkage. The compact receipt contains the quantities recoverable in either mode. The full check shares CPU numerical primitives with the training system and reuses the earlier independent gauge arithmetic and head readers. It does not retrain, authenticate clocks, or establish how an original process obtained its data.
