# Independent check of repeated service

The [reader](service_check.py) uses the 80 original Information tapes and regenerates their terminal replies, paid event commitments and charges. It rebuilds the 32 independent service expressions per deadline, checks the seeds and lengths, and computes the true final rating by reversing the output convention only where commissioned. The four-request stream and the standalone 32 request are checked separately. Goal replies enter evaluation only.

For each prefix it reconstructs both full and incremental local statistics, the live logits from the verified model parameters, the thresholded graph, the direct calibration and the conservative forced-link choice. It reruns the supplied posterior optimizer on each distinct prefix at both scales, checking its work fields and the resulting selected programs. At 16 and 32 these must also match the original selective deployment records. It uses the same graph compiler. It assesses graph behavior by directly evaluating only the selected writer inputs to each destination at recall.

The checker determines cache reuse by exact model equality and reconstructs the serialized metadata length. Incremental neural calls retain a further 49,392 bytes, two sets of 21 × 21 × 7 binary64 statistics. It recomputes both reversal losses on the new suffix and checks that adding the cached losses is identical to rescoring the entire prefix. Final requests save nothing. The service logs commit program hashes, lengths and outputs. They do not contain retained cache bodies. Their consistency with this procedure does not certify their memory contents.

The review adds the recorded CPU and wall components, recreates each cumulative deadline flag and sets subsequent hits to zero after a miss. The cap fixtures include exact limits, each excess and a latched failure. The process high-water mark is in KiB. The service limit covers measured request work. Shared setup, test generation, checks outside the timed regions and log writing are outside the cap. The checker cannot authenticate the historical CPU readings. Summed wall times have no interpretation as an independent concurrent throughput trial.

The [receipt](service_check.json) carries the recomputed report, unpenalized scores and additional work counts. For each comparison, positive savings mean that the ordinary incremental arm used less recorded CPU than that comparator. Paired counts group all five histories of one device family before comparing CPU. Deadline hit differences use 2,560 ratings per deadline. The learned policy is reevaluated on a generic accumulated statistic. It has no separate learned state to remove.

From the evidence directory use the original CPU libraries built as described in [partial.md](partial.md), with `PREFILL_PRIOR_LIB` and `PREFILL_PARTIAL_LIB` pointing to them. Pass the service report as the optional second argument to enforce equality.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m prefill.review.service_check prefill/.cache prefill/.cache/service.json | cmp - prefill/review/service_check.json
```

## Findings

All 2,800 requests matched, including 89,600 predicted ratings. The two solver scales reproduced the conventional work receipts on 128 distinct prefix histories each. All standalone final requests reproduced the graph hash, both reversal losses and prediction vector of the corresponding repeated stream at 32. No request missed its cap. The largest cumulative CPU was 1.738 seconds, the largest retained state 57,146 bytes and the largest process peak 378,560 KiB. The recorded setup took 2.492 CPU seconds. The full independent replay took about 40 CPU seconds.

| Repeated stream | CPU seconds | Reuses | Peak retained bytes | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recompute | 3.300 | 0 | 0 | 1,985 | 2,001 | 2,025 | 2,132 |
| Cached graph | 3.416 | 146 | 7,754 | 1,985 | 2,001 | 2,025 | 2,132 |
| Incremental statistics | 2.997 | 146 | 57,146 | 1,985 | 2,001 | 2,025 | 2,132 |
| Forced links | 2.828 | 146 | 7,796 | 1,986 | 2,001 | 2,027 | 2,133 |

Incremental statistics saved 9.16% of recompute CPU and 12.26% of cached-graph CPU. In each comparison only six of sixteen paired groups reached 10% savings. Incremental CPU exceeded forced-link CPU by 6.00%, with no improvement in hit counts at any deadline. The 10% requirement against every equally accurate alternative fails even before accounting for the lack of learned persistent information. A timing difference between standalone requests with no saved state cannot be credited to retention.
