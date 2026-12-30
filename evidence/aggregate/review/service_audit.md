# Replay of the meter service

This internal check uses all 32 integrated select and store streams.
Each runs once with four requests and once at the final deadline only.
It reconstructs every program and checks the forecasts from the **old**
graph and recorded head on the new measurements before inspecting the
next cache decision or refitting a head.

## No clean block to reuse

| New observations | Select mistakes | Store mistakes | Minimum errors in any block |
| --- | ---: | ---: | ---: |
| 5–8 | 53 / 64 | 51 / 64 | 2 |
| 9–16 | 95 / 128 | 88 / 128 | 4 |
| 17–32 | 164 / 256 | 148 / 256 | 4 |

There were 599 wrong predictions in 896 new observations. Every one
of the 96 distinct opportunities therefore fails the all-correct
condition. The guarded policy makes identical predictions and cannot
veto a successful reuse. These are the same blocks for both policies.
Each new learned program also has a different digest from its
predecessor. The final-only workload has no earlier decision to cache.
These results leave the behavior and value of a successful cache hit
untested on this workload.

## Accounting and grading

The [request archive](../requests.xz.b64) stores program digests and
heads. The first two prefix lengths require additional reconstruction.
[service_early.json](service_early.json) contains their term lists
recovered from the locked checkpoint, Gaussian projection and sparse
solver. Each reconstructed graph is tied to its original digest.
The 16 and 32 terms come from the public transfer and pilot records.
The shared [indicator reader](indicator_check.md) regenerates D01 bytes.
The independent audit executes those reloaded bytes, verifies each
head by rational constrained ridge, checks half-up rounding before
mirroring, regenerates the request words and true counts, and checks
all 17,920 predictions over 1,120 calls. The final-only and last
multi-request graphs, predictions and grades agree per arm.

Recorded cumulative CPU per stream and arm is at most 1.217057 s.
Peak process memory is 370,048 KiB. Reconstructed serialized state
uses at most 100,992 bytes, including the graph, head and any normal
equations. No deadline is missed. The reader checks the randomized
order, reconstructs the cumulative failure test and later zero-score
rule, and matches [service.json](../service.json) byte for byte.
The receipt hash excludes the final newline. CPU and
process memory come from the original recordings.
These data cannot verify historical isolation or wall-clock order.

In the four-request run memo consumes 14.75% more aggregate CPU than
fresh and guard consumes 16.14% more. Incremental raw fitting saves
4.73% versus full raw refitting. The final-only differences do not
measure reuse. Timing comparisons here have no uncertainty guarantee.
Normal-equation maintenance and retaining raw graph bytes are separate
from hits in the learned graph memo. The totals exclude upstream
acquisition, training, common setup and judging.

## Reproduction

From the evidence directory, the published files suffice for the
service replay.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest aggregate.review.test_service_audit
python -B -m aggregate.review.service_audit | cmp - aggregate/review/service_audit.json
```

The optional early reconstruction below uses the trained live
checkpoint and its run log in `aggregate/.cache/live`. It invokes the
submitted graph selectors and compares the early hard-search receipts.
The operational reader verifies the resulting decisions and inferences
independently of those selectors. It does not independently optimize
the original choices.

```sh
d=$(mktemp -d)
export AGGREGATE_SPARSE_LIB="$d/sparse.so"
g++ -std=c++17 -O3 -march=native -shared -fPIC aggregate/sparse.cpp -o "$AGGREGATE_SPARSE_LIB"
python -B -m aggregate.review.service_audit aggregate/.cache | cmp - aggregate/review/service_early.json
```
