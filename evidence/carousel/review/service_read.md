# Pulse repeated service, independent check

The reader reconstructs 40 Pulse histories and all 960 releases. It takes the recorded 16-order medoid fit and its charges as given. It verifies the eight final practice statistics against their public digests, solves the ridge regression, and uses the separate sequence simulator, features and graph builder. The outputs are checked against an independent interpreter of the reconstructed canonical D01 bytes. Both held lengths, display heads, deadlines, fees and scores are checked. The decision updates never use held predictions.

At each deadline the reader computes all paid forecasts from the complete prefix, then separately verifies new-column forecasts. It checks that adding new offset votes to the retained seven-count arrays recovers all complete histograms. A previous Warm action retains the previous winner and head. Erase stores selector zero and recomputes its previous head from that row’s histogram. Only new readings count for a skip. These policies still need to simulate new columns before potentially skipping rank selection. Frozen retains only the selector beyond common metadata. Every release reconstructs its own head. The state checks cover serialized contents and payload sizes. Object overhead and allocator state are outside the byte counts.

| Method | Service CPU seconds | Simulated columns | Match skips | Releases differing from Fresh |
|---|---:|---:|---:|---:|
| Fresh | 11.7430 | 2,208 | 0 | 0 |
| Cache | 11.6862 | 768 | 0 | 0 |
| Increment | 11.6888 | 768 | 0 | 0 |
| Warm | 11.6653 | 768 | 0 | 0 |
| Erase | 11.6222 | 768 | 2 | 2 |
| Frozen | 11.5474 | 384 | 0 | 42 |

Each recomputed column here covers 451 options. The two matches both occurred for Erase at 20 on Dwell, losing 10 correct readings across the 2,048 scheduled for that group of eight devices. Warm saved 0.66% of Fresh CPU and cost 0.37% more than Erase. Its worst quality difference against Frozen was −38/2,048. These observed differences use each law and deadline separately. The same Warm and Increment decisions gave different recorded timings. No causal speed gain is established by those timings.

The common 16-order binding and prior accounted for 10.7965 seconds. At the recorded costs a hypothetical service with only that common startup could save at most 8.06% against Fresh, short of the requested 20%. No deadline or memory cap missed. The separate single-request total of 11.0237 seconds combines the startup and existing 32 Fresh body and head, with no intermediate calls. It is an accounting estimate from those measured components. The buyer and judge are reported separately. The receipt includes per-history CPU totals, call ceilings, retained bytes, quality by law and deadline, and paired Warm comparisons.

This verifies bill arithmetic and logged resource limits. Historical clock accuracy and cold-launch latency are outside this check. The 40 installations span eight shared groups. Numerical results apply to the fixed experiments.

## Reproduce

Using the original local practice checkpoints and the separate sequence kernel, the reader took about 2.8 CPU seconds. Rebuild the local practice state if needed as in the sequence notes. From the evidence root use

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export SEQUENCE_MOTION="$(mktemp -d)/sequence_motion.so"
g++ -O3 -fPIC -shared -std=c++17 carousel/review/sequence_motion.cpp -o "$SEQUENCE_MOTION"
python -B -m unittest carousel.review.test_service_read
python -B -m carousel.review.service_read "$SEQUENCE_MOTION" | cmp - carousel/review/service_read.json
```
