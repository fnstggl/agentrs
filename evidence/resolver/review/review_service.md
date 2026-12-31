# Operational parity and sufficient state

The readback matches all 1,000 service requests and independent grades on
160 distinct installation and deadline pairs. This includes each method's
one-call endpoint, all prefix commitments and all 16 and 32 earlier weighted
exports. No deadline or memory failures occur in the supplied measurements.

| Schedule | Live CPU s | Fastest alternative | Alternative CPU s | Live ratio |
|---|---:|---|---:|---:|
| Four decisions | 18.951 | Counts | 4.298 | 4.41 |
| One decision | 19.091 | Rebuild | 1.938 | 9.85 |

These totals charge the common initialization once to each installation's
schedule. The first deadline includes its setup charge. The reader checks
each call and overall cap, nested time, rotated order and the four independent
history groupings. Across four decisions, live integrates 1,280 times and
produces 1,280 intermediate predictions. Counts integrates 160 times and
uses the same 1,280 new response rows. The number of optimizer offers, pair
trials and replacements coincides across methods. Live is slower than the
leading alternative in every practice history in both schedules.

## Independent construction

For each deadline the reader directly evaluates every generated predicate
on purchased words. It forms mismatch masks and reconstructs single-version
and mixed posterior contributions with a separate integer enumeration.
Triples with simultaneous misses have zero likelihood. The remaining masks'
parity counts the one-miss observations. This gives the exact likelihood
numerators, including permutation weights. Component summation and prior
scaling follow the recorded floating-point convention.

To check the exact selected program and work counters, the reader uses the
public `resolver.quantize.optimize` routine. Its inputs are the separately
reconstructed beliefs and a separate vectorized register recurrence matching
the kernel rounding order. This recurrence is further checked against integer
word counts. The independent weighted D01 assembler, interpreter, reference
term simulation, orientation and grade reader check every distinct decision.
No held sequence is used in selection.

The largest live payload is 141,061 bytes, the ordinary cached table reaches
46,084 and the counts vector with metadata reaches 5,768. These lengths
measure the explicitly serialized data. Every call receives its full public
prefix. The live payload includes the earlier, separately checked event log.
The verifier reconstructs all retained byte strings, compares hashes and
checks meter totals. It does not reload these strings into a running process,
remeasure clocks or treat a serialized length as peak RSS.

## Replay from the evidence directory

The single-thread setting is important for numerical replay. Omit
`-mpopcnt` on CPUs without that instruction.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export DEADLINE_REVIEW="$(mktemp -d)/deadline.so"
g++ -std=c++17 -O3 -fPIC -shared -mpopcnt resolver/review/deadline_mass.cpp -o "$DEADLINE_REVIEW"
python -B -m unittest resolver.review.test_service_read
python -B -m resolver.review.service_read "$DEADLINE_REVIEW"
```
