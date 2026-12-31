# Read-only audit of conditional service

The check uses the existing 40 delayed streams. For each observation it
updates sets of rule indices by exact mismatch count. Both orientations
contribute to selecting the operation. Integer weights for zero through n
mismatches are proportional to powers of 15. All 1,280 post-observation
mass vectors and pre-observation commitments agree. No new question is
submitted. The paid records contain 1,280 observations, 2,239 edits,
19,006 settings and 5,727 tokens.

At each of 160 prefixes, the reader forms the complete signed measurement
list and the float32 writer input independently of any previous request.
A functional check evaluates the trained parameters and checks integer
rounding again via the separate projection reader. Both dynamic and static
programs are built and reloaded. Every paid output bit, fresh majority
head and previously graded output vector agrees, including agreement with
the live locks at 16 and cold rebuilds at 32. All active predicates are
checked on the 4,096 masks. The reader then checks the 800 request records
under the four methods and two schedules, including role changes,
incremental measurement rows, cache keys, serialized sizes and charges.

## Reuse and cost

| Method | Repeated hits | Repeated writer calls | Repeated CPU s | Final-only CPU s | Peak stored bytes |
|---|---:|---:|---:|---:|---:|
| Retain | 69 | 62 | 22.493850 | 21.388170 | 14,545 |
| Memo | 71 | 62 | 22.456429 | 21.386637 | 55,113 |
| Arithmetic | 0 | 62 | 22.462336 | 21.475938 | 538 |
| Fresh | 0 | 62 | 22.481598 | 21.358371 | 0 |

**Zero hits reused a neural computation.** Both caches hit once on a
dynamic stream, Subscribe 96105 at eight readings. That prefix still chose
the static Keep operation. All 62 dynamic decisions in each repeated run
required fresh inference. The final-only workload had 16 calls per method
and no hits. The two extra memo hits return to Keep after briefly choosing
Subscribe on the Keep and Flip streams of 96107.

Every CPU total includes 20.985246 seconds for initialization and the
common posterior, charged once per stream per workload. Exclusive figures
include method setup. Service-only figures remove that setup as well.
The common writer loading receipt separately records 0.010582 CPU seconds
and 32,556 parameter bytes. Four posterior arrays account for 32,432,664
bytes. Cache sizes cover the reported serialization convention, excluding
Python overhead, archive and common storage. Judgment is reported
separately at 3.800130 CPU seconds. The largest deadline charge is
0.990737 seconds, largest cumulative charge 1.013497 and largest recorded
request RSS 349,560 KiB. No declared cap was breached.

The reported contrasts average the five cases within each group first.
All 48 group contrasts with common work included are negative after the
10% margin. Even before seeing the data, the simultaneous Hoeffding test
could not certify a win here. The contrast 0.9 times competitor CPU minus
retained CPU ranges from −60 to +54. The specified radius of 70.2323
seconds for six comparisons and eight groups exceeds the largest possible
mean. Even using the exact range gives 114 times sqrt(log(240)/16), about
66.72 seconds. This limitation is separate from the observed losses.

## Scope and reproduction

The reviewer previously built a conventional buyer and an independent
condition replay. The service reader reuses that replay, earlier review
helpers for partition sets, role truth tables, mask features, published
goal inputs and typed D01 execution, and the shared production graph
builder for canonical serialization. Held targets are recovered from
the locked, fully correct scored oracle vectors. This conditions the score
check on those reference outputs. The tool neither instantiates the true
source nor calls the service or timing implementation. It checks the
rotation field and timing arithmetic without certifying actual clocks,
historical execution order, peak allocation or a causal timing difference.
Repeated evidence can be reproduced from scratch. This workload allows
fresh rebuilds at requests and says nothing about persistence during
learning.

Run from evidence with the experiment's CPU libraries.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest aliases.review.test_service_audit
python -m aliases.review.service_audit aliases > /tmp/service_audit.json
cmp /tmp/service_audit.json aliases/review/service_audit.json
```

An optional second argument `work/.cache/aliases/models` loads the final
condition by its checked fingerprint instead of reconstructing it from the
public paid practice records. With local weights the reader used about
11.33 CPU seconds and 540,364 KiB peak RSS. Tests include corrupt cache
decisions, output and accounting fields, and cap violations.
