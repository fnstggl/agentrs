# One-byte receiver readback

Run these from the evidence root with the project CPU environment.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m unittest marking.review.test_receiver_read
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m marking.review.receiver_read
```

The verifier uses the earlier independent graph, search and learning
readers. It requires the eight Live 1,000-processor weight files under
`work/.cache/marking/learn` or a directory passed with `--store`.
It checks their archived digests and advances each receiver to the following
practice history modulo eight. No training or buying occurs.

It recovers the transmitted position from the donor graph after checking
the 16-order Ent release, paid prefix and sender charge. It regenerates
the receiver permutation and rotation, inverted display, every order and
goal, then checks prefix commitments, prices and replies. From each
prefix it enumerates the single-register candidates, computes predicted
losses and ranks the forced position. It tests all 11,880 memory options
at each selected site in order. It separately checks the unrestricted
local ranking, including the extra stateless options. Verification includes
each recorded loss-vector digest, tie choice, final expression, readout,
cost addition, cap and score. Every compiled graph is checked against
direct semantics on all four state assignments and 4,096 possible lines.
Exactness uses reachable state pairs from reset. Restoration includes
byte, fitted choice and prediction identity.

All 480 records matched. No receiver missed its cap. The 640 orders
include the 12-order prefixes once. Site counts include duplicate work
for repeated packets and restoration. Search work excludes unchanged
baseline comparisons. Every control stopped at a perfect static flag
regardless of packet. Their physical polarity is reversed from the
original control. Counts in `packets` are ordered intact and misleading
values by group, with 1 for read, 2 for set, 3 for clear and 0 for an
empty transmission. Local is a distinct null instruction. Only 12 of
16 changed donors sent a byte, none clear. A misleading packet equals
the intact one on both changed cases in groups 547406 and 547407.

| Cap and mechanism | Intact misses | Local misses | Deleted misses | Wrong misses | Misleading misses |
|---|---:|---:|---:|---:|---:|
| 12 Sequence | 4,103 | 3,719 | 5,631 | 4,492 | 4,756 |
| 12 Concurrent | 3,011 | 2,799 | 4,230 | 3,758 | 3,469 |
| 16 Sequence | 3,482 | 3,350 | 4,804 | 3,759 | 3,834 |
| 16 Concurrent | 2,159 | 1,934 | 3,213 | 2,766 | 2,843 |

Each cell covers 24,576 marks. At 12 the intact arm trails local by
1.56 percentage points on Sequence and 0.86 points on Concurrent.
Its advantage over deletion and wrong placement does not meet the
three-way superiority requirement. Every strict loss to local at 12 is
an absent-packet case. Sequence gains 11 hits on the seven present
cases but loses 395 on the absent one. Concurrent gains 162 across five
present cases and loses 374 across three absent ones. Presence is
selected by the donor. This breakdown is descriptive and leaves all
cases in the main comparison. The missing-packet fallback disables new
growth, whereas local permits it. At 16 even some present packets cause
losses. Misleading falls more than two points below local at 12 on four
Sequence and three Concurrent devices.

Comparison triples are wins, ties and losses. Delta arrays are signed
additional hits per device against local, in archive order. This check
conditions on previously selected donor programs. Only the encoded
position is needed for each forced binding with the local prior and
evidence. The shared process can see other records, and a replay cannot
establish process isolation, historical time, or independent sampling
of matched controls. The donor charge is the archived fit, with
acquisition recorded separately. Receiver eligibility uses its own fit
and acquisition clocks.
