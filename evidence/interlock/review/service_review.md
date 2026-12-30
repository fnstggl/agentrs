# D09 service review

Internal reconstruction of the development services at `55913f2c`.
From `evidence/`, set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS
to 1, then run `python -m interlock.review.service_check`. Compare output to
`service_result.json`. About five CPU seconds on Python 3.12 with NumPy 2.5.4.

The checker reuses the independent readers' bitset evaluation, public menu
and canonical assembly. It verifies all 64 recipient keys, prices and paid
responses on the information buyer tape. It filters both possible polarities
of all 8,106 programs, reranks each prefix from the recorded training prior
with and without the retained top eight, and reconstructs every serialized
length, prediction word, grade, search count and rejected count. Completed
2,304 requests across six methods and two schedules. No unexplained prefix
difference between retained, replay, removal, cache or pooled. Identical
quality for all five was 6,716, 6,366, 6,561, 8,192 and 8,192 of 8,192.
The sufficient-statistics solver got 6,838, 6,302, 6,442, 8,192 and 8,192.

**RETENTION_UNSUPPORTED.** Multi-request retained cost 5.748 recorded CPU
seconds, versus 4.671 for the exact-quality cache and 5.371 after removing
inertia. Sufficient statistics took 4.345 with different early decisions.
No group attained 10% savings over cache. The exploratory margin of 0.9 ×
cache minus retained was −1.544 seconds, paired 95% interval [−1.891, −1.159]
resampling eight whole groups 20,000 times. Versus replay from scratch the
margin is positive, but ordinary caching accounts for the savings. Final-only
retained cost 3.626 seconds versus 3.825 replay, all perfect. This misses 10%.

Timing totals sum the last **cumulative** request in each schedule. Recorded
CPU and partial storage counters were within the stated caps. They cannot
establish end-to-end timing, full memory use, actual process isolation,
deadline compliance under load or equal startup cost. The syntax catalogue
has a process-global cache, some ranking and temporary arrays are omitted
from counters, and RSS is process-wide. No fresh timing run or independent
confirmation. No structural approval.
