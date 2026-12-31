# Independent readback of the reservation service

Run from the evidence directory. The second command reproduces service_check.json. These checks need the published records only.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest reserve.review.test_service_check
python -B -m reserve.review.service_check
```

## Reconstruction

I used the earlier [Two tape checks](schedule_read.md), [Hall feasibility and all-session equivalence](hall.md), independent integer interpreter and grade arithmetic. I did not import the service implementation or judge. Each request is bound to the exact ordered paid prefix and its tariff, program and reply hashes, graph metadata, fresh head and fee. I checked the program with the integer VM and Hall rules, replayed the scored sessions and compared every reported grade field. The confusion table for Incremental is reconstructed both by adding suffix counts on reuse and from scratch. I checked response and logical state lengths by deterministic serialization.

The validation predicate uses raw mismatches relative to the idle commission code. A refitted head can have a different training error. The reader computes suffix mismatches directly from the prior graph even when Cache or Incremental could reject on an earlier mismatch. Only actual validator positions count in the bill. Retain also tests a suffix when a prior miss already rules out reuse. Replay reconstructs the retained path from reset for each arrival. Its 400 internal steps include 100 hits and 300 searches. Endpoint counts refer to the 160 actual requests.

At 16 and 32, new fits bind the earlier ordinary and learned joint work records and graphs. At 4 and 8 I take the submitted new fits as inputs, cross-check learned fits against Fresh on the same evidence and check their charges and decisions. I did not rerun the stochastic searches. Commitment and argument checks support prefix consistency. They cannot authenticate execution isolation, historical clocks, resident memory or process separation. I checked the online service bills only. Training, practice collection, parameter conversion, judging and this audit are separate.

## Reuse

All 1,000 requests passed their recorded limits. All four retaining paths that check a previous solution had the same 52 stream endpoint hits, comprising 48 on Keep and Recode and four on Route at 32. No Reserve or Fill request hit. Among the 68 stream rejections after startup, Retain had 59 cases with new validation errors alone and nine with both previous and new errors. Cache had the same decisions and reply bytes, while checking fewer positions. Incremental had 58 new-only and ten combined failures.

All 52 skipped Fresh reconstructions had zero coordinate proposals and zero block alternatives. Other work such as singleton fitting remains. Four Route hits have different bytes from Fresh. Retain and Fresh still agree in head and all-session function on all 160 stream replies. I also compared every stream endpoint at 32 to its own final-only reconstruction. All 40 match in function for each method. Four differ in bytes for each method except Fresh. These are observed identities of the supplied programs. They do not guarantee a future timing deadline or correctness on another installation.

## Pricing

Each row covers 40 installations per workload. Acquisition costs 20,480 actions and 5.192801 recorded CPU seconds once per workload row. The columns give recorded CPU seconds. The fit includes live loading and response construction under the supplied measurement boundary.

| Method | Stream fit | Stream with purchases | Final only fit | Final only with purchases |
|---|---:|---:|---:|---:|
| Retain | 25.159 | 30.352 | 14.156 | 19.349 |
| Cache | 24.996 | 30.189 | 13.314 | 18.507 |
| Fresh | 26.682 | 31.875 | 14.044 | 19.237 |
| Incremental | 7.120 | 12.313 | 4.033 | 9.226 |
| Replay | 46.591 | 51.784 | 14.064 | 19.257 |

For each group the paired margin sums .9 times the alternative's combined CPU minus Retain's combined CPU, across the five related laws. Incremental is cheapest in both workloads and the margin is negative in every group against both Incremental and Fresh. The required point saving fails. No positive timing bound can be inferred from these negative point margins. Actual runtime is not known to be bounded by the service cutoff, which assigns a zero score after a miss.

Retain falls below .97 on 70 of 160 stream requests and six of 40 final-only requests. It fails on all eight Reserve cases at 4, 8 and 16, and on six at 32. For the remaining two structural and routing patterns of failure, Fill misses on all cases through 16 and Route on all cases through 8. All eight Keep and Recode groups pass at every arrival. Using the eight paired histories, the two-sided simultaneous Hoeffding half-width for differences on [−1,1] at the declared 100,000 comparisons is about 1.9495. Empirical mean quality differences cannot establish the .005 condition by this band. The cheaper ordinary result cache already reproduces Retain's outputs here. The retention claim remains unsupported.
