# Independent pressure service review

From `evidence/` use single-thread BLAS, `PYTHONPATH=.` and pipefail.
With the local neural checkpoints run the following commands.

```sh
python rheology/review/service_review.py | cmp - rheology/review/service_review.json
python rheology/review/test_service_review.py
```

With only public archives, use `service_review.py --public` to regenerate
the networks in memory. The service reader uses the independent training,
neural, physics, projection and pilot readers. It imports no service code.

The 32 source tapes, shuffled schedules, 960 requests, 15,360 predictions
and 26,619,888 nominal VM steps matched. No recorded request exceeded
the budget. The largest cumulative CPU figure was 269,736,739 ns. The
reader checks timestamp order and evaluates misses at the stored CPU
measurement. It cannot authenticate historical execution time, process
isolation, machine load, actual allocation or the ordering in real time.
All 15 deliberate corruptions were rejected.

## Recorded point comparisons

Scores are correct readings out of 512 at each prefix. The two workloads
use the same final batch. Aggregate CPU seconds sum only the last cumulative
timestamp per method and case.

| Method | 4 | 8 | 16 | 32 | Four requests | Final only |
|---|---:|---:|---:|---:|---:|---:|
| Retained state | 360 | 397 | 424 | 473 | 2.9592 | 1.3022 |
| Prefix memo | 360 | 397 | 424 | 473 | 3.1420 | 1.1845 |
| Recompute state | 360 | 397 | 424 | 473 | 3.2419 | 1.2274 |
| Fresh rows and state | 360 | 397 | 424 | 473 | 3.1772 | 1.2431 |
| Incremental ridge | 277 | 289 | 293 | 312 | 1.1610 | 0.3392 |
| Separate sparse fits | 309 | 375 | 398 | 479 | 2.2852 | 0.7599 |

For each group sum the four paired cases. The saved CPU margin is
`9 × comparator − 10 × retained` in tenths of a nanosecond, positive
when the saving exceeds 10%. Groups run from 20 through 27. Across
the multi-request workload the retained run saved 5.82% against memo,
8.72% against recomputing state and 6.86% against full recomputation.
Only 5, 2 and 1 groups respectively reached the 10% target. At the
single request retained was slower in aggregate against all three.
Only one group per comparison met the target. Separate sparse fitting
was also faster, with six more correct final readings. Earlier deadlines
gave it lower scores.

All four neural paths yielded identical posterior masses in the
reconstruction and identical recorded programs, heads and predictions.
A memo hit uses the same recurrent state and subsequent arithmetic as
retention. The multi-request recurrent and memo versions each process
32 events. Removal and full recomputation each process 60. All process
32 on a single final request. Every neural version repeats the two
conditional solves and compresses the full prefix at each deadline.
The analysis includes conservative exploratory simultaneous quality
bounds based on eight paired groups and 35 comparisons. Exact observed
ties alone cannot establish the population one-point noninferiority
margin. Even the point CPU threshold failed.

## Meter and interpretation

Retained numerical storage reached 146,176 bytes, including 512 bytes
of recurrent state. A memo also keeps one canonical prefix key and reached
147,668 bytes. Removing the recurrence retained 145,664 bytes. Ridge
used 153,856. The fresh method counts zero persistent numerical bytes.
Model parameters add 421,528 bytes per neural service. These figures
exclude output history, temporary matrices, interpreter memory, the
shared design cache and framework overhead. The encoded byte field counts
the program and graded reply. It excludes the request payload.

The CPU measurement includes model loading, compilation and in-process
grading. The cumulative solve clock also includes earlier replies. Deadline
checks precede the current prefix digest, ground-truth comparison and
final logging. Multi-request service always runs first, followed by
final-only service in the same method order per case. Model loading
occurs per stream, but shared library warmup and a cached quadrature
can benefit later executions. This review establishes neither a learned
retention advantage nor an all-in efficiency claim. No gate approval.
