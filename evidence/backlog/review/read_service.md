# Independent readback of the backlog service

From the evidence directory, run the following with the project Python environment.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared backlog/review/read_mixture.cpp -o /tmp/read_service_mixture.so
python -B -m unittest backlog.review.test_read_service
python -B -m backlog.review.read_service /tmp/read_service_mixture.so | cmp - backlog/review/read_service.json
```

The default route regenerates practice with the independent mixture reader.
An optional `--cache work/.cache/backlog/reweight` checks the available stage
snapshots against the archived training seals. Both routes gave identical
selection, quality and timing summaries. The reader uses the earlier
independent order, mixture, practice and arithmetic readers and the independent
integer interpreter. It does not import the deployment, service or judge code.

## What the records show

The five schedules give 200 tapes across eight shared histories and five
conditions. Each supplies 32 orders at 14 moves each. Six callers serve six
deadlines and a separate final-only workload. Three additional prior stages
each serve order one. All 9,000 calls passed the recorded cumulative limits.
The largest cumulative decision CPU was 0.192224 seconds rounded up. Peak
recorded decision memory was 54,176 KiB. The first 16 moves can pay for just
one order. The separate positive installed control is used through move 8
and has mean quality .682755.

| Caller | Stream CPU ms | Mean stream quality | Final-only CPU ms | Final quality |
|---|---:|---:|---:|---:|
| Live | 19.951 | .907816 | 4.544 | .957526 |
| Generic cache | 19.269 | .907816 | 4.089 | .957526 |
| Scratch | 21.098 | .907816 | 4.106 | .957526 |
| Integral | 17.323 | .907745 | 3.719 | .957526 |
| Paired | 17.490 | .912368 | 3.542 | .963000 |
| Increment | 23.797 | .915043 | 5.115 | .967710 |

Stream CPU sums all six calls before averaging over tapes. Stream quality
weights the six deadlines equally. All 1,200 stream finals reproduce the
program, sign, retained payload and grade of the corresponding fresh final.
The generic cache and scratch callers match live on all 2,800 comparisons,
including the serialized graph and fitted head. Live took 1.035 times the
generic cache CPU in the stream and 1.111 times in final-only service.
Removing learned retention while allowing generic caching loses no quality.
The registered attribution and speed criterion therefore fails here.

The four practice stages agree on every first-order grade, mean .860216,
despite 85 program byte differences in the 600 comparisons to live.
Integral and live differ on 0, 50, 17, 7, 5 and 0 held prediction arrays
at the successive deadlines. Equal grades at order one or at the final
deadline do not establish all-input functional equivalence.

## Reconstruction and limits

For each tape and deadline the reader rebuilds all 18 offers from the paid
prefix, checks the direct control bypass and each ranker, and rebuilds both
incremental least-squares designs using signed event stacks. It recomputes
the integer sufficient statistics in one batch and verifies their 3,025-byte
encoding. All 20 systems with a coordinate within 1e-9 of a half-integer
matched rational elimination after rounding and clipping. There are 1,800
additional comparisons to previously released program records.

The reader verifies canonical bytes, sign with integer likelihood products
(585 ties), state digests, eligibility, quality, prediction and error hashes.
It executes 1,835 distinct tape-specific D01 programs over paid and fresh
orders and 44,040 clones with replies flipped from a chosen tick forward.
The clones preserve the prediction through that tick. The 1,925 unique
program and sign combinations per tape summed across tapes match the judge
memoization counts. Each fresh grade covers 256 orders of 24 steps.

The reported 17,664 bytes retained for live and cache measure the numerical
weight payload. The NumPy view in each keeps a 211,968-byte backing allocation
alive, before object overhead. The serialized field measures the canonical
output before adding its own length and meter fields. Those two quantities
serve different purposes from process peak memory.

Separately, the original acquisition CPU totals 110.910 seconds across the
200 tapes, recorded replay 111.162 seconds and judging 11.565 seconds. Each
workload inherits its tape cost once. The table covers the additional service
work. The reader checks arithmetic on the clocks and peak memory in the
records. It cannot authenticate those instruments, filesystem cache effects
or exact process access. Six-way order rotation across eight histories is
uneven and the final-only workload follows the stream. Orders are reused,
with no fresh adaptive acquisition or optimization of the saved schedules.
These paired descriptions do not imply 200 independent histories, frozen
evaluation, an end-to-end speedup or external approval.
