# Retained receiver deployment checks

This is an internal D09 development replay. I contributed to the
conventional posterior and Toggle buyer. The inputs to this check are
the signed tapes, stored candidate lists and selected model records.
It makes no finding about training, ranking quality, support completeness
or the optimality of any buyer.

Use the five buyer subdirectories of `buy`, `pool`, `cold16` and
`cold32` including their provenance keys. From evidence run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest receiver.review.test_cold_check
python -B -m receiver.review.cold_check receiver/.cache | cmp - receiver/review/cold_check.json
```

The checker regenerates its expected panel from signed purchases and
the nested `choices` records before comparing to the two sets of
deployment files. The source commitment in each grade covers the
choices object. Each lock must agree with its first retained model,
signed prefix and regenerated program bytes. The same prefix and
arm must produce the same model and byte lock. Pool order is preserved
as stored. Giving priority to a new approval can move an entry ahead
of a cheaper alternative. Exact, short-probe and full continuation
matches use one-based positions in that order.

The [previous execution reader](execution_check.md) supplies separate
policy and goal reconstruction, Boolean retry-machine comparison,
data-flow tracing for the denial and sham edits, and an interpreter
that compares D01 and receiver state at every step. The production
compiler is shared. No production grading, intervention or posterior
routine runs in this replay. This reader packs the 32 paid responses
and 256 goal responses of the raw graph in chronological order.
It compares both reversal costs on the exact paid prefix and uses
identity at a tie. It computes every displayed answer, total score,
template count, disagreement-subset hit and transition between intact
and changed correctness. It requires equality of the complete grade
objects, including the 16 graphs used again at 32.

For every structurally changed live graph the cut prevents entry to
pending from reset. As a separate behavioral check the legal Latch
model with the same approval A and eligibility also A must give the
same unsigned answers as the cut on all paid and fresh histories.
The sham leaves behavior intact and restoration reproduces the original
bytes. Linear and Route controls skip the edits. Synthetic tests
exercise nonmonotone pool scores, a short-word alias that diverges on
a second retry, tie calibration, raw changes masked by a new reversal,
and corruptions of graph selection, digests and terminal answers.

The [receipt](cold_check.json) lists hit totals using scoring budget,
arm and construction budget. Each case type contributes 4,096 terminal
bits per buyer. The cut table splits the observed hit change into
holding the live sign fixed and then refitting. The two changes sum
to gains minus losses. The primary grading rule refits the sign.
Counts of edited or skipped cases are per deadline. Byte deltas count
each live 16 graph once. The content digest binds purchases, choices
and both reconstructed grades, excluding profiling objects.
