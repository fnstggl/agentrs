# Independent internal check of eight-reading transfer

Run these commands from `evidence/` with single-thread BLAS, `PYTHONPATH=.`
and pipefail. The only reader dependencies from the project are the
independently implemented deployment, pilot and physics readers.

```sh
python rheology/review/transport_review.py | cmp - rheology/review/transport.json
python rheology/review/transport_ablation.py | cmp - rheology/review/transport_ablation.json
python rheology/review/test_transport_review.py
```

The reader matched the three archives, 32 cases, 192 adaptive decisions,
sensor mapping, private device responses, source and wrong packets, guard
errors, all recipient prior fits, conventional NNLS and separate fits,
affine heads, integer execution, scores and nominal work. For the two
integer solvers it checked budgets, scale/signature diagnostics and
deployment of their stored choices. It did not independently search those
supports. Fifteen deliberate corruptions were rejected.

## What crossed the boundary

A packet contains sorted active dictionary indices at 16 demonstrations.
Selecting the indices after quantization can depend on the donor gains.
It contains no explicit gains, priority order, examples, answers or
optimizer state. The public dictionary maps each ID back to absolute
physical thresholds. The related recipient uses all eight of the same
device parameters per case, with new positive gains and reversed meter
orientation. The public input adapter exactly undoes a permutation of
the 75 command codes. The adverse cases redraw devices within family,
coincidentally retaining five of 64 sliding components and zero of 64
switches. They do not represent an adversarially selected worst case.

The packet triples entry priority in a conventional pursuit over all
568 available components. The wrong packet shifts IDs bijectively within
each family. It preserves the family counts and 16 entries but can retain
some original terms. Transmission lengths differ for 44 of 64 wrong
packets. There is useful prior information in these indices. This design
cannot separate reusing absolute thresholds from discovering executable
structure that transfers across new parameters.

## Outcomes

Each cell totals 1,024 goals in eight groups. The binary column is the
distinct fresh integer solver.

| Receiver | Empty | Live | Live wrong | Conditional | Conditional wrong | Binary |
|---|---:|---:|---:|---:|---:|---:|
| Related switch | 242 | 325 | 292 | 350 | 257 | 455 |
| Related slide | 131 | 237 | 186 | 796 | 441 | 863 |
| Adverse switch | 326 | 326 | 333 | 317 | 340 | 497 |
| Adverse slide | 131 | 213 | 197 | 460 | 361 | 864 |

Related conditional packets included 12 of 64 true switch IDs and 25 of
64 true slide IDs. Wrong packets included one and five, respectively.
Every conditional packet used only the correct family. Original live
slide packets included just two or three slide IDs each. Differences
between these methods entangle family inference and parameter selection.

On adverse switches the conditional packet lost nine goals overall and
17 of 128 in its worst group. The guard gained eight overall but still
lost eight in one group. It tests prior activation by leaving out each
noncalibration reading, at extra work. The empty comparison does not make
that choice. The exploratory file reports paired counts, means and
simultaneous bounded intervals over 24 contrasts at eight groups. None
resolves the required benefit and safety margins. Guarded and unguarded
results are separate. No confirmation or sign-off.

## Post-hoc attribution challenge

Using only the family inferred from the conditional packet, generate
16 evenly spaced dictionary indices. Refit on exactly the same readings.
Also send supports from alternative 16-reading donor
projections and compare them with identical binding. The measured sender
uses the same learned family decision but fits donor measurements without
the learned within-family mass. Its support sometimes has fewer than 16
entries. The flat alternative has different capacity.

| Receiver | Conditional | Family alone | Measured | Uniform | Flat |
|---|---:|---:|---:|---:|---:|
| Related switch | 350 | 275 | 352 | 284 | 340 |
| Related slide | 796 | 561 | 665 | 612 | 774 |
| Adverse switch | 317 | 342 | 337 | 324 | 318 |
| Adverse slide | 460 | 429 | 395 | 422 | 476 |

Sixteen offsets of the family-only rule averaged 504.75 on related slide
and 462.75 on adverse slide. The fixed selector above is the first offset.
These are diagnostics on the same outcomes, without a selected ensemble.
The source does not isolate a necessary contribution from the learned
within-family weights on both classes.

## Costs and restoration

Each recipient used 112 measurement units and 183,987 acquisition
operator-word evaluations. Binding charged 4,936 evaluations unguarded
and 9,544 guarded. The largest individual recipient arm including purchase
work used 1,333,203. Add donor discovery per 16-row source, 224 measurement
units plus 749,701 operator-word evaluations live or 838,549 conditional.
These counts omit practice, network arithmetic, framework overhead and the
shared calibration table. Intact payload totals for 32 deliveries were
1,964 bytes live and 2,034 conditional. This is incomplete cost accounting.

The production child reused 281 of 576 outputs by identical program digest.
All 64 restored outputs were aliases. Production therefore establishes
recompilation equality and reuse of the corresponding predictions. The
reader independently recomputed each restored response from integer
signals and cold heads. Distinct programs account for 74,025,072 nominal
steps versus 152,817,984 with aliases counted again.
