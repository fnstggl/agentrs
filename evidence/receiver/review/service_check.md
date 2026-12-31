# Receiver service replay

Internal D09 diagnostic. I contributed to the original conventional
posterior and Toggle buyer. This service check receives the Seek tapes
and previously recorded training ledgers. It makes no finding on the
quality of prior training or whether Seek was the right buyer.

Run from evidence with a fresh scratch directory in `D`.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m receiver.pair_data adaptive unpack "$D"
python -B -m receiver.cost_data risk unpack "$D"
python -B -m receiver.cost_data offers unpack "$D"
python -B -m receiver.extra_data serve unpack "$D"
python -B -m unittest receiver.review.test_service_check
python -B -m receiver.review.service_check "$D" | cmp - receiver/review/service_check.json
```

## Scope

The [sample reader](pool_check.md) supplies the independent support,
sample order, replacement draws, weight checks and eight behavioral
distances. For each signed prefix, reconstruct the one and 2,048 draw
procedures separately. Retain the first distinct descriptions in draw
order for Reservoir. For scored methods compare in weighted loss order
with stable ties. For Keep and Flat, prioritize first occurrences of
each approval, then fill from other distinct syntaxes in order. Check
against the offer records at 16 and 32. Reuse a computed plan for an
identical signed prefix in this reader only. The service is charged
for every recorded fresh proposal.

Each stream begins without alternatives or a cached executable. Replay
each earlier alternative on the new block in chronological order until
its first error. Only surviving alternatives remain. Distinguish a
retained list from reusing an unchanged first program. Even Fresh can
reuse a program's bytes and paid error count if the newly selected
graph matches. Recompute signed errors from scratch and compare to
the incremental count. Check the exact serialized state including
stored wire bytes, proposal work, compatibility tests and requested
outputs. The [execution reader](execution_check.md) reconstructs D01
bytes using the shared compiler and independently interprets the graph
and receiver state. Query generation uses the first eight examples
of each 64-example shape block and consumes all intervening random
draws. The separate 32-only request starts empty and uses the same
final questions. It supplies no independent sample of test quality.

Apply the strict cumulative cutoffs of four CPU seconds, 1 MiB of
serialized state and 1 GiB peak resident memory. Any failure forces
zero subsequent credit for that stream. Check monotonic CPU, wall and
peak records within each stream, case-level process peaks and the
accounting of all stream times plus fixture time against each outer
record. Synthetic tests cover exact cap boundaries, persistent failure,
promotion of an alternative, cached graph reuse, diversity order and
corruption of state length or cumulative error counts.

## Results and limits

The [receipt](service_check.json) covers 80 cases, 99 distinct signed
prefixes and 3,200 requests across eight policies. All 102,400 answer
bits and all state and score records matched. No cap fired. In the
method tables CPU and wall are sums of recorded cumulative times at
that deadline. Work fields are for the current requests only. The
final-only streams are separate.

* Keep retained choices 147 times after the opening request. Of those,
  144 were controls and three promoted a different candidate after
  eight observations. At 16 and 32 all 32 structural streams rebuilt.
* Keep and Plain differed in stored choices on 57 online requests.
  Their deployed bytes and predictions agreed throughout. Cache and
  Fresh also agreed throughout. Against Cache the three promotions
  changed 22 of the answers at eight observations and reduced hits
  by two overall.
* Recorded total online CPU was 10.813 s for Keep, 10.845 s for Plain,
  10.304 s for Fresh and 9.566 s for Cache. Keep misses the 10% work
  reduction criterion even on the point comparison with Plain.
  On the single-deadline test Sample returned 2,557 correct out of
  2,560 in 2.175 s and Keep returned 2,556 in 2.651 s.

The clock and memory values are recorded observations. Arithmetic
replay cannot authenticate them, establish physical isolation or
quantify run-to-run timing noise. The fixed method order, shared
process and inherited process peak matter to interpretation. This
review makes no simultaneous confidence or general savings claim.
