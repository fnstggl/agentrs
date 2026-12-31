# Rebinding contacts to the six reset positions

The independent reader covers all 40 revised Rival donors and the 40
registered recipients at group +1000. It takes the archived donor
search paths as inputs, checks their first rounded maximum, medoid
ancestry, emission, costs and 16-order grade. The [path reader](revised_read.md)
separately checks proposal generation. No checkpoint weights enter this
reader. The author of the conventional factor method contributed this
review. The implementation uses the separate `read_factor`, `read_picker`
and `read_motion` checks for acquisition and fitting, `sequence_read` for
graph reconstruction, and `read_contact` for integer execution.

For each recipient the reader checks its fresh physical table and code,
both calibration readings, all 14 discretionary buyer decisions from
their preceding replies, order commitments and bills. The acquisition
archive stores no internal candidate counters. The reader reports its
reconstruction of these counters. It recomputes the medoid and the
alternate projection from the public prefix, then uses only the former's
motion rows. The 24 dynamic recipients all had different rows from
their donors. The two literal controls per group retain their fixed rows.

Every message was the count byte followed by the sorted contact indices.
The decoder expands them to pairs of distinct reset sites in
[0, 2, 4, 6, 8, 10]. Rotation moves each endpoint one slot, including
10 back to 0, and normalizes the order again. Every rotation preserved
contact type counts and the number of hold cells. The misleading selector
depends on the evaluator's class and is a controlled intervention. The
reader verifies the alternate donor's recorded identity and exact
message. Deletion and absence both use the single zero byte, so they
constitute the same computation. Restoration resends the original bytes.

All 240 recipient bindings, serialized graph hashes, 16-order refits and
256-job forecasts matched. Each raw result was checked against a separate
simultaneous-motion implementation. All grades were eligible. The receipt
stores deltas as counts of correct answers over absence. A loss of at
least six on 256 jobs breaches .02 for one installation.

| Message | Correct / 10,240 | Delta | Better | Worse | Harm above .02 |
|---|---:|---:|---:|---:|---:|
| Absent or deleted | 5,914 | 0 | 0 | 0 | 0 |
| Intact or restored | 6,107 | +193 | 20 | 3 | 2 |
| Cyclic | 6,125 | +211 | 21 | 3 | 2 |
| Misleading | 6,114 | +200 | 19 | 3 | 1 |

The intact losses were 3, 11 and 18 jobs, all on Dwell. The controls
were unaffected even by real misleading packets. The 40 original messages
used 382 bytes including 16 empty messages, 300 cancellations and 42 hold
contacts. Of 24 nonempty originals, seven were unchanged by rotation and
five matched the misleading packet. As a descriptive check, among the 17
actually changed rotations, 16 changed the finite prediction vector.
Intact won five, lost nine and scored 18 fewer hits in total. Among 19
changed nonempty-source comparisons to misleading transfer, 17 changed
the prediction vector. Intact won seven, lost six and scored seven fewer
hits. These outcomes provide little evidence for an advantage specific
to the donor's wiring. Groups recur across rules with common jobs.

## Charges and scope

The 40 original acquisitions cost 1,280 paid orders and 10,240 moves in
their full recorded runs. Only the first 640 orders enter the donor fits.
There is no separate measurement of the opening prefixes' purchase time.
The source ledger counts each already available donor once, including
32.116 CPU seconds acquisition, 6.902 fit including emission and .099
calibration. The other donor is reused from this set. The recipient
ledger reports 640 orders and 5,120 moves, 3.164 seconds acquisition,
3.076 purchase replay and 5.551 base fit. It separately retains .0415
seconds stripping original donors, .0416 stripping alternate donors
and .0032 rewiring. Recipient eligibility uses its recorded purchase
and its fit plus binding and refit. The JSON keeps timing sums for each
component, with maximum resident memory. Shared work counted in an arm's
eligibility should not be summed across arms as distinct physical work.

The readback took 9.24 CPU seconds on one thread excluding compilation
and tests. These checks establish reproducibility from the records. They
cannot attest to process isolation, actual timing, or whether an external
transport exposed other information. The experiment uses a simulated
local byte interface.

From the evidence root run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
scratch=$(mktemp -d)
export CAROUSEL_READ_FACTOR="$scratch/read_factor.so"
g++ -O3 -std=c++17 -shared -fPIC carousel/review/read_factor.cpp -o "$CAROUSEL_READ_FACTOR"
python -B -m unittest carousel.review.test_reuse_read
python -B -m carousel.review.reuse_read | cmp - carousel/review/reuse_read.json
```
