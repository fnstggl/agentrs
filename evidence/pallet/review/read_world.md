# Pallet measurements and contact checks

Independent D09 readback on the eight paired development groups. Run from the
evidence root with the project environment.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m unittest pallet.review.test_read pallet.test_source
python -B -m pallet.review.read_witness | cmp - pallet/review/read_witness.json
python -B -m pallet.review.read_tape | cmp - pallet/review/read_fixed.json
```

Generate each profile, shift, experiment and goal array afresh. The scalar
reader visits columns in part order. The batched reader indexes part
heights from the actual covered sites and detects key mismatch by testing
whether the product of the keys is two. Compare the D01 byte graph
reconstructed independently from legal profiles. Check every output on
all acquired orders and longer jobs, and the exposed cell states in
selected scalar executions. The common D01 library supplies the integer
interpreter and batch executor. Compare all fixed orders and forecasts
with their prescribed seeds. The standard prediction uses zero offset
on the first order and the inferred shift on the rest. Check seals,
movement and field tariffs, eligibility and replay bills.

All 120 fixed units passed. The three schedules each used 1,280 resets,
7,680 placements, 1,280 reads, 23,040 input fields and 7,680 height
readings, for 10,240 moves. This verifies the recorded commitments and
resource arithmetic. It cannot certify that the system ran in isolation,
that a seal preceded the reply, or that timings are accurate.

## D01 limits

An occupied site always rises by at least one since top minus bottom is
at least one. The first height is at most five and the gain in global
height is at most six per placement. Before placement 16 the largest H
is therefore 89. Each encoded contact H + 2 − b + mismatch is in 0..92.
The difference lookup adds 100 to a difference in −92..92. Its table
of 201 entries suffices. Zero rise code is reserved for uncovered sites
because t − 2 is positive. The graph reads all contacts before committing
any future height or key. The seven height cells and optional seven key
cells do not receive an order index, caller identity or trace length.
An extreme repeated keyed command reaches the bound 95 on the final
raw height. The head sees only the current part's maximum.

## What Gauge exposes

Remove the display shift using the known first block. For a type i, let
the first five readings in its edge experiment be a,b,c,d,e. The crown
is a. The left top is b−4. The right bottom is b+a−c. The right top is
d−4−c+a. The left bottom is d+a−e. Each standard block rests at the newly
raised contact, which strictly exceeds earlier covered sites. The final
standard placement exposes the maximum of the left and middle top heights
as its reading minus four and minus the lift e−a.

For each spanning order, the placements at left positions 0,2,4 contact
successively at a single endpoint. Recover two ordered mismatch bits by
subtracting the known endpoint lifts. The next standard block at 4
sets a common contact for the part returning to 2. The offset of this
part is at least six above the lift of the first visitor at 2. Any older
contact there has height plus penalty at most that lift plus six. Thus
the last placement at 0 reads one more ordered mismatch. Seven orders
give every entry in the first row and column of the 11 by 11 contact
matrix. The remaining entries are the exclusive-or of the corresponding
first row value, first column value and their shared corner. This follows
from the two nonzero key values, or a completely neutral law. All Gauge
units recover the 121 entries and endpoint tuples. Globally exchanging
the two key names preserves every reading.

## Reproducible witnesses

The first two delayed jobs give equal exposed heights and different keys
after five ticks. A displacement to the left reads 8 versus 9, even though
the global maximum is 20. Moving that last part to the middle masks the
difference and reads 24 in both. The two-edit example changes a top
endpoint from 3 to 4 and an incoming bottom from 1 to 0. The contact
rises strictly above the competing support only when both edits apply.

For an incoming part with bottom endpoints zero, changing the middle
bottom between 1 and 2 is detectable if some available supplier has
an endpoint two above its middle, or a middle two above both endpoints.
Position the high site at the incoming center and, for an endpoint,
overlap just two sites. Conversely, in the absence of either feature,
the supplier covering the center also covers a neighbor at most one
lower. Replacement of a neighboring contact cannot reduce height plus
penalty. The contact height increases by at least one while its surcharge
can drop by at most one. Thus the incoming center never strictly
determines lift. This applies to the whole legal catalogue, including
the part itself. A test enumerates both key relationships, all 27
supplier top triples and all relative overlaps.

The additional synthetic sequence [21,14,39,26,14,32] assumes calibrated
endpoints and crowns. Type 2 has left top 5 and middle 3. Type 3 has
middle bottom 2 and right bottom zero. Type 1 is under test. Subtract
each crown to get the six lifts. At placements 2 and 3, endpoint
contacts expose mismatches 2→1 and 1→3. Placement 3 raises lift by at
least three, and placement 4 by at least one further unit. The gain
5−b_middle plus the 2→1 mismatch on placement 5 therefore dominates the
old footprint of type 1. The last gain is t_middle plus the 1→3 mismatch.
This isolates both central heights. The fixture checks all 8,208 choices
of the type 1 profile and keys and relevant anchor keys. It assumes those
anchor profiles are available and makes no universal acquisition claim.
