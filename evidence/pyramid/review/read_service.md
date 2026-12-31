# Stars operational control readback

Run from the evidence root with one CPU thread.

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest pyramid.review.test_read_service
python -B -m pyramid.review.read_service
```

The reader takes only Stars purchases and their purchase audit, the shared target archive and the Stars service and service-grade archives. The earlier independent terrain reader checks the purchases, commitments, packing, source laws, displayed answers and goals. This review infers each comparison from the physical pulse locations, adding pulses and replies within a Carry purchase. It reconstructs current groups from positive, negative and as yet unasked comparisons. Unasked slots fill in wire order. The tap decision is checked against every possible tap wire. All candidate identities are established without future answers. The earlier independent program reader parses the complete emitted graph and verifies instruction and storage counts. Explicit node remainders reproduce all predictions. The exact hit head is refitted at every request, giving identity priority on ties.

## Results

All 800 service replies, archived fees, eligibility decisions and grades matched. The 40 tapes cost 48,640 primitive actions in total, bought once per comparison. The four methods returned identical program and head payloads at each deadline. The full stream and the isolated last request also agreed at 32. No recorded request was over the limits. Exact held records numbered 8, 24, 24 and 40 of the 40 cases at deadlines 4, 8, 16 and 32 respectively. Stream paid errors were 3, 4, 5 and 0 across those deadlines. All four methods sent 9,173,352 bytes in the stream and 2,290,982 bytes at a single last request.

| Method | Stream CPU seconds | Drop and Carry stream CPU seconds | Single last CPU seconds | Peak persistent bytes per stream case |
|---|---:|---:|---:|---:|
| Fresh | 1.52548 | 0.61015 | 0.30523 | 0 |
| Cache | 1.11642 | 0.69576 | 0.36504 | 59,181 |
| Incremental | 1.45552 | 0.59945 | 0.33297 | 323 |
| Replay | 2.97820 | 1.52510 | 0.57935 | 0 |

The stream cache has 40 initial requests and 120 opportunities to reuse a prediction. Ten prior predictions already disagreed with purchased answers. Of the remaining 110, checks of the newly paid orders with the old head rejected 54. All 56 hits came from controls, with 16 Flat, 16 Flip and 24 Tap. No Drop or Carry request hit. On Drop and Carry together, caching took less CPU than fresh fitting in only two of eight groups. The incremental approach did so in three. With only the final request the cache starts empty, and fresh fitting had the lowest aggregate time.

## Accounting limits

The receipt separates the outer records from reconstructed work inside all calls.

* The logged comparison work includes padding positions and any extra cache checks. It omits classification, graph construction and full-prefix head fitting. Every ordinary four-deadline service recalibrates 9,600 paid frames. The incremental initialization also repeats 128 comparison positions across cases when interrogating the first four orders. The standalone last request has the same initialization overhead.
* Replay rebuilds each cache trajectory from its beginning. Its outer records have 160 requests, 56 hits and 7,088 checks. Counting the inner calls gives 400 requests, 96 hits, 11,696 checks and 16,640 calibration frames. The original CPU measurements include the inner loop. Summing outer hit records understates the work replayed.
* Stored bytes use the canonical state object after each reply. The empty state counts as zero. Summing state sizes across requests counts snapshots. The peak column concerns one persistent state, excluding transient graph construction, access to the original history and grading. Incremental uses the full history for final calibration, even when earlier flags suffice for inference. The receipt also checks cumulative CPU, process high-water records and deployment caps separately. Acquisition, grading and simulated execution costs are outside the table.

This verifies recorded work and relative CPU on these runs. It cannot authenticate the clocks or isolation, or control allocator warming, execution order and variation across repeated runs. The operational control directly exercises a conventional mechanism only. Learned retention remains NOT_TESTED.
