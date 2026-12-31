# Independent readback of service requests

All 800 streams and 2,000 deadline responses reproduced. The reader checked eligibility from recorded cumulative CPU and peak memory, the original 80 buyer records (38,400 already paid actions), all prefix commitments, candidate counts, erasure, bytes sent and saved, and every reply. It reconstructed each selected D01 program and display sign and compared integer execution with direct semantics on the paid prefix and held goals.

## What was reused

For each available prefix the reader solved the relative signs and generated the four folds independently of earlier requests. It also reconstructed the complete uncompressed parent forest in recorded edge order to check the incremental solver's bytes. The tile reader padded the torus and computed each missing second-layer interior from its 16 by 16 window. It assembled the four interiors for the last spatial step. Only locally generated cache bytes were deserialized. All state hashes, logit hashes and selected programs matched the corresponding records.

Erasure reset the variable state while retaining the immutable parameters. Between deadlines, stored tiles supplied 48 lookups in one Rival request and four across two Delayed requests. All were at eight orders. Deduplicating within each request would have reused 44 of the 48 Rival lookups anyway. The net savings over erasure were eight distinct tile computations across both schedules. The completed-frame cache had zero cross-request hits.

The maximum retained blob was 8,382,090 bytes. The untrimmed serialized buffer reached 12,231,782 bytes, with 2,208 entries evicted over 14 trims. The 8 MiB limit holds for persistent state at the request boundary. It would fail as a limit on the transient serialized buffer. Reported process high water reached 459,020 KiB under a separate 512 MiB limit.

## Costs and quality

All responses passed the recorded resource caps. Across repeated requests, summed fit CPU in seconds was

| Buyer | Retained | Erased | Frame | Fresh | Incremental |
|---|---:|---:|---:|---:|---:|
| Rival | 6.798 | 6.898 | 3.916 | 3.993 | 3.831 |
| Delayed | 5.094 | 2.585 | 1.997 | 2.022 | 1.807 |

These sums cover 40 service streams per buyer across eight independent groups. Retention was slower than incremental on 31 of the 32 structural streams and achieved a 20% saving on none. The Delayed total includes a 2.489 CPU-second retained request on the initial Lag case. One-time setup may have affected that comparison. No cost is removed. These are paired comparisons within the recorded rotation. The expanded simultaneous normalized Hoeffding radius is 1.9934 on eight groups and provides no useful positive bound.

Logit hashes differed from repeated fresh evaluation for 106 retained, 106 erased and 32 frame-cache responses. Every decision agreed with its fresh output at orders 4 and 8 and its original published graph at 16 and 32. There was no relative grade harm. None of the structural cases attained .95 through order 16. At 32 all 16 Rival structural cases attained .95 and none on Delayed did. The output agreement does not support a repeated-service saving or an all-deadline quality pass.

## Reproduction and scope

Run in the evidence directory with the project environment and the frozen local checkpoints. An alternative checkpoint root may be passed as the first argument.

```sh
export PYTHONPATH=work/.cache/survey-deps:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m survey.review.service_read | cmp - survey/review/service_read.json
python -m unittest survey.review.test_service_read
```

The receipt lists methods in array order. For each buyer, service type and class, each timing row gives total CPU, median CPU, mean paired (alternative minus retained) CPU divided by five seconds, number faster with retention, number saving at least 20% with retention and number slower with retention. Deadline counts use 3,072 readings per installation. Harm counts track a retained shortfall of at least .02 against each alternative. The `all` summary is descriptive across five classes sharing eight groups. The fees section combines repeated and final-only lookup counts, without summing the purchase bill across arms.

Shared dependencies include the earlier independent parity, covariance, frozen-network and VM readers plus numerical and serialization primitives. Exact serialization and floating-point hashes can be build-specific. Prefix reconstruction checks consistency with recorded data. It cannot authenticate the process timer, execution order or causal isolation from records alone. This readback does not buy new paths or retrain a model.
