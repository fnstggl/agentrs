# Single-row alternatives and conditional limits

Internal D09 diagnostic on scored development groups. No proposal or deployment
is chosen from these results. The examiner grants the exact changed law,
the complement and the other eleven rows of a board. Try all 165 unordered
triples for Once or Relay, and all 495 choices of a delayed source and
unordered current pair for Lag. Exclude self-inputs and repeated sites.
For each candidate require **all** two-round output bits on the paid
prefix, including downstream changes. Count a nontrivial alternative if
its canonical row differs. The other rows remain fixed.

Compare forecasts after three and five pulses on the 256 scored inputs
and on every possible input. Bit-parallel simulation uses a Python
integer per site, one bit per initial mask. Complement symmetry gives the
larger half of the 4,096 masks from the smaller half, since majority
commutes with a common inversion even with a delayed parent. A witness
is the first alternate row, its first distinguishing input and the
displayed replies, checked by a separate scalar simulator. The witness
fields are group index 0–7, row index, replacement triple, initial mask,
pulse count, original reply and alternate reply.

| Buyer | Once 16 / 32 | Relay 16 / 32 | Lag 16 / 32 |
|---|---:|---:|---:|
| Plain | 71 / 0 | 30 / 0 | 83 / 3 |
| Balanced | 18 / 0 | 5 / 0 | 16 / 2 |
| Sparse | 501 / 13 | 1,474 / 289 | 2,270 / 156 |
| Code | 0 / 0 | 4 / 0 | 14 / 3 |
| Active | 0 / 0 | 1 / 0 | 8 / 1 |

Cells pool distinct alternate rows over the original 8 boards and 12
possible hidden sites. A board can admit multiple alternatives. Every
entry counted here changes at least one scored goal bit. Failure to find
a one-row substitution leaves joint ambiguity open. Read groups_with_field_disagreement
for the number of affected groups. The four fixed buyers and subsequent
Active buyer have separate receipts.

## Conditional expectation

Under the independent uniform row prior, each legal canonical choice has
equal probability. Conditioning on the other rows, law, display and paid
history leaves equal mass on compatible replacements. The argument also
holds for adaptive actions depending only on prior observations and
board-independent randomness. Group indices and random seeds are
examiner inputs. They are unavailable to a predictor.

For a fixed hidden site and each bit of a goal, count how many compatible
replacements produce a one. With s replacements including the true row
and c ones, the least expected bit error without further information is
min(c,s−c)/s. This grants an arbitrary predictor for each goal. The
error_ceiling field reports one minus the mean of this quantity over
the scored bits, averaged over a uniformly chosen hidden site and the
eight boards. The uniform_ceiling uses all masks instead. Each is a
sample average of conditional posterior optima. These values need not
bound the realized score on a single board or the finite panel.
High ceilings are weak limits. The more difficult inference problem has
all rows hidden.

For Once given its law and display, the constraints separate by output
site. The exact conditional bit risk with all rows hidden is the sum of
the twelve individual site contributions. Thus it equals twelve times
the uniform-site risk. The all_hidden entries use this identity, and the
product of the separate support sizes counts compatible Once models.

For a common feature body frozen at a paid prefix allow a clairvoyant
choice of display for each possible hidden row even after later purchases.
This can flip a subset of the rows of the s-by-3,072 label array before
majority voting. A subset and its complement give the same best accuracy.
For k reversed rows, k at most floor(s/2), each unanimous bit loses k
matches and each nonunanimous bit can gain at most k. With A nonunanimous
bits the gain is at most max(0,2A−3072) times floor(s/2). The free_ceiling
adds this bound, capped at one. At least half the bits were unanimous in
every scored single-row calculation above. The ordinary and clairvoyant
ceilings therefore coincide there.

## Exact Lag collision

The synthetic fixture in read_world.twins has three sites with identical
first-pulse outputs. Swapping which one of them is delayed at site 6
leaves the first pulse invariant, and the other two agree at pulse two.
All 4,096 possible two-pulse orders are therefore identical. At pulse
three 256 inputs differ, including mask 240 with outputs 4,063 and
3,999. At pulse five 512 inputs differ, including mask 75 with outputs
0 and 64. This shows a legal obstruction to unconditional recovery.
It says nothing about typical incidence. The test also runs both complete
graphs on all masks.

From the evidence root with single-thread numerical libraries run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m quorum.review.read_world | cmp - quorum/review/read_alias.json
python -B -m quorum.review.read_tape | cmp - quorum/review/read_fixed.json
python -B -m quorum.review.read_row | cmp - quorum/review/read_row.json
python -B -m quorum.review.read_tape active | cmp - quorum/review/read_active.json
python -B -m quorum.review.read_row active | cmp - quorum/review/read_active_row.json
python -B -m unittest quorum.review.test_world_read quorum.test_source
```
