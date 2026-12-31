# Checking the two composition releases

Internal D09 development check. From the evidence root run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest carousel.review.test_assembly_read
python -B -m carousel.review.read_assembly assembly | cmp - carousel/review/read_assembly.json
python -B -m carousel.review.read_assembly revised | cmp - carousel/review/read_revised.json
```

Each stage covers six schedules, 240 tapes, 4,800 program records and
7,200 grades. Repeated groups across schedules and laws share inputs.
Early is the 16-order fit, frozen is the same graph calibrated again at
32 and cold is a new 32-order fit. The hits entries are counts out of
2,048 per stage, schedule, law, arm and endpoint.

The reader checks the measured tape, principal medoid binding and paid
prefix, every successive path extension, admissible counts, earliest
maxima of logged cumulative scores and paid agreements, and agreement of
the selected graph with its paid record. It checks learned replay fields,
ignoring timing. Prior fitting, proposal forecasts and rankings within a
slate are outside this deployment check. It uses no learned weights.

Compile canonical pair assignments independently. Compute all six proposals
before acting on any cancellation. A cancelled mover may also acquire a
delay from a different coincident pair. Check bytes, digest, gather lengths,
operation charges, state dimensions and limits. Compare every tick for each
distinct released program per tape against the common D01 batch interpreter,
plus scalar states on five rows spanning the three lengths. Short rows are
right-padded for batching only. Their final sample is read before padding.
Separately regenerate the two goal lists and truth. Check each held output,
both length scores, least maximizing offset, all seven paid hit counts,
prefix, resource eligibility and awarded accuracy.

Assembly carries a reset replay and a full-path variant. Revised also has
three edits. Cutting each contact selector passes its inactive operand for
either Boolean. All resulting signals must equal the no-contact trajectory
on the same movement table. Sham reverses the inputs to each contact
equality. Restore regenerates the original bytes. Identities, shams and
restorations must preserve features, calibration, predictions and grades.
Cut and sham retain cells, nodes and gather charge. Encoded byte lengths
may change when an operand index changes digit count.

The ordinary cost is the sum of anchor, path and compilation charges with
peak memory maximized. Grade eligibility adds that grade's calibration fee.
Interventions report cumulative costs. The reader checks monotonicity over
the live program and full cap eligibility. It cannot recover a separately
measured mutation duration. Cut and sham retain the original emission field
and upstream digest. Restore supplies the original graph and metadata
without that field or direct anchor digest. All timing and memory values
are recorded observations. The checks establish no independent timing or
process isolation guarantee.

All deployments were eligible with perfect controls. Assembly and Revised
had 11 and 24 offset changes respectively among frozen releases. In
Revised all 288 changed-case fitted bodies had active selectors. At each
endpoint disabling them changed 144 of the 144 changed-case feature
vectors and predictions. Cut lengths increased by at most 24 bytes.
The cut offset differed from the live one in 11 early, 7 frozen and
1 cold grades. The observed effect therefore includes refitting.

| Live minus cut hits | Direct | Yield | Dwell | Total |
|---|---:|---:|---:|---:|
| Early | 207 | 383 | 151 | 741 |
| Frozen | 240 | 314 | 70 | 624 |
| Cold | −943 | 1,123 | 178 | 358 |

Each law column has 12,288 readings per endpoint. A functionally relevant
connection set can harm accuracy. Cutting all gates together does not
isolate any single connection or distinguish learned credit from the
mechanics of the supplied operation family.
