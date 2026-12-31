# Independent service replay

From evidence on one numerical thread, run

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -B -m unittest gimbal.review.test_service_check
    python -B -m gimbal.review.service_check | cmp - gimbal/review/service_check.json

Inputs are the 40 public Probe records and corresponding service and two-root program archives. The replay uses the independent tape, signed-axis and D01 readers in this directory. It imports no production service or solver and uses no general-beam outputs.

## Reconstructed decisions

For each paid tape, verify the observation process, price and prefix commitments. Recompute the initial calibration in both polarities, the twelve motion choices, their uncertainty and selection of two roots. Confirm that the two reciprocal orders use these roots. Construct 21 contexts from the eligible laws and root flags. An order may touch at most one nonroot key. Generate all 96 local possibilities per context and order with the independent rotation product table. Accumulate the legal local log masses and common context effects in chronological order. Marginalize over the ten free keys to choose a context, then take its local maxima. Keep the root orientations fixed even when re-estimating calibration.

Recover three-pass decisions at every prefix and the independent one-pass fit at the initial calibration. For incremental service, encode the first local and context likelihoods in little-endian binary64. Decode them on the next request and apply just the newly paid observations. Require exact byte identity to a new full accumulation at the same calibration. The state contains 13 × 21 × 96 local slots, 21 context slots and 65 bytes of prefix identity. This gives 209,897 bytes. The answer-only caches use the same prefix identity with a canonical program specification, at most 156 bytes. Verify prior and new state lengths and digests throughout. For each cached answer compute the fresh unconstrained regression on the current prefix and rebuild only if mean squared prediction error exceeds .135. The nearest observed error was .006235 away from that cutoff.

Check the selected specification, bytes, instruction and state charges, every released trit and all coefficients and grades. The 60 different D01 programs passed 238,680 joint state and command checks. Across 840 service requests all deadlines were met. The releases were identical across all methods at every matched prefix. Mean Q was .906606, .919892, .976991 and .988791 at 16, 20, 24 and 32. Both static and dynamic cases are included. Frame started at .795664 and Clutch at .781518.

## Work and comparisons

Times below are sums of the recorded CPU seconds for selection, state handling, graph export and head refit. Add 6.946233 seconds for the common buyer once per 40 streams. The structural subset uses 3.017318 buyer seconds for its 16 streams. The independent readback checks arithmetic on the archived clocks and peak memory. It does not authenticate hardware timing or isolation.

| Stream | CPU seconds | Savings with buyer | Structural CPU seconds | Structural savings with buyer | Tapes meeting both criteria with buyer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three-pass fresh | 10.347912 | 0% | 3.917970 | 0% | 0/40 |
| Single pass | 3.443531 | 39.92% | 1.444746 | 35.66% | 39/40 |
| Incremental | 1.699347 | 50.01% | .717680 | 46.15% | 40/40 |
| Three-pass answer cache | 3.841220 | 37.62% | 2.896839 | 14.72% | 31/40 |
| Single-pass answer cache | 1.694284 | 50.04% | 1.167865 | 39.65% | 39/40 |

The final column requires 20% CPU savings versus fresh together with at most .02 Q loss at every deadline of each tape. Single final-only service cost 3.330268 seconds across 40 requests. Its receipt compares to the matched fresh 32 calls alone. The held evaluator's execution is logged separately. Maximum recorded CPU time was .408456 seconds for acquisition, .287859 for one release and .525102 for a complete service stream. Maximum recorded resident memory in the service results was 61,348 KiB.

Both answer caches reused 83 times and rebuilt 37 times following 40 starts. All 72 follow-ups in the three simpler classes reused the previous answer. This leaves six reuses on Frame and five on Clutch among 24 follow-ups apiece. Every rebuild changed the released graph. By contrast the incremental method reused likelihoods on all 120 follow-ups, including the 37 changes. Its aggregate CPU time was within .0051 seconds of the fast answer cache, with larger differences inside the structural subset.

The tick counts cover hypothesis simulation for likelihood updates. They exclude some work such as checking an old answer, recomputing commissioning and recalibration. The release CPU records cover those operations. These results concern supplied conventional methods on a fixed development panel. They provide neither learner evidence nor a robust ordering of very close timings. The reader checks the actual paid histories without replaying acquisition optimization. Its producer-independent arithmetic still shares numerical conventions with earlier calibration and machine checks. Four synthetic tests challenge memory identity, the one-nonroot restriction, the rebuild decision and cap boundaries.
