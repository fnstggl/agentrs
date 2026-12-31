# Uniform service replay

All 1,120 requests matched their archived program, local state, cumulative bill, eligibility and grade. The largest cumulative charge was 0.4831 CPU seconds and the highest reported memory was 78,904 KiB. The largest serialized local state was 64,109 bytes. No purchase or request missed a resource cap.

Every method failed the .95 accuracy requirement on each of the 16 changed installations at every deadline. All 24 single-contact controls were perfect from four orders onward. For the changed installations, each accuracy column uses 65,536 readings. CPU sums the recorded cumulative inference and calibration seconds over the 16 installations through the final request. It excludes execution on scoring goals.

| Method | 4 | 8 | 16 | 32 | CPU seconds |
|---|---:|---:|---:|---:|---:|
| Retain | .6457 | .6625 | .6578 | .6574 | 2.782 |
| Erase | .6457 | .6571 | .6523 | .6608 | 2.307 |
| Cache | .6457 | .6515 | .6562 | .6545 | 2.827 |
| Fresh | .6457 | .6596 | .6749 | .6855 | 4.293 |
| Memo | .6457 | .6596 | .6749 | .6855 | 4.374 |
| Incremental | .7231 | .7333 | .7333 | .7333 | .645 |
| Final only | | | | .6855 | 1.422 |

Retain saved 35.2% against Fresh, losing 1,120 hits at 16 and 1,842 at 32. Both deficits exceed one point. Erasing its state saved time and gained 222 hits at 32, with nine gains and seven losses. Incremental beat Retain on each changed installation at 32. Final-only reproduced every Fresh decision and graph at that endpoint. Its CPU excludes the first three requests.

The first-tick timing decision was right on 13 of 16 at four orders and all 16 from eight. Three corrections discarded stale candidates in each of Retain and Cache. Retain chose an entry from its old bank on 13, 12 and 16 changed installations at eight, 16 and 32 respectively. Cache uses plain paid errors to **store** candidates and still uses learned affinity to break final ties. Memo stored only exact prefix fits and rechecked the expanded tape. All 72 exact hits came from the single-contact controls. All 32 failed rechecks were on changed installations. Early service passed on 8, 16 and 17 of 40 cases at zero, one and two orders. One whole order costs 26 moves, leaving only the zero-order answer through 16 primitive moves.

## Coverage

The checker regenerated device readings, scoped each request to its paid prefix, verified the eight weight digests, derived local state bytes, and checked both sides of every state transition. The independent C++ replay used the prior reviewer's route filters and a separate packed path update. It reconstructed the 64 distinct structural banks with 19,959,591 evaluations. Charging each service call separately gives 192 bank requests and 48,606,663 evaluations. All 4,096 saved candidates were checked again against paid observations. The banks at 16 and 32 also matched the earlier conditional records. Auxiliary center voting enters the work count by formula. Its unused center choice was outside this replay.

The reader uses earlier review modules for numerical features, the physical path model, weights and count thresholds. It rebuilds canonical program bytes, loads them with the shared D01 parser, runs the shared batch interpreter with scalar checks and compares each returned signal with the physical calculation. Duplicate programs within a case share evaluation. Fresh prefix signs, all future hit masks and totals, early and final-only decisions, and all cumulative fees were recomputed. Each learned episode pays one prior load even on a control. The reviewer authored the original Design route solver underlying part of bank generation. This checks its service use, with no independent endorsement of that solver. Timing and peak memory are recorded measurements. Arithmetic replay cannot authenticate clocks, isolation, training or the order of the original jobs.

## Reproduction

From the evidence directory with the original numerical build and regenerated deletion snapshots in the local cache, run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/conduit
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC conduit/review/service_bank.cpp -o work/.cache/conduit/service_audit.so
python -B -m conduit.review.service_read
python -B -m unittest conduit.review.test_service_read
```

Compare stdout to `service_read.json`. Each request's CPU and wall fields are sums of cumulative charges, while marginal CPU is the current build and sign fit alone. Goal CPU is separate. Comparisons use Retain minus the other method, in order 4, 8, 16, 32. The timing ratio divides their summed charges. The flags for 20% savings and loss below one point summarize observed means separately. They do not establish a service pass or a population claim.
