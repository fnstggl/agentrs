# Incremental path choice versus caching the viable paths

Separate service question on Isolate. Require independent
decisions at 16, 20, 24 and 32 orders. Only a new decision
may update the program. Keep a final-query-only control.
The same original 32 actual orders cost 1,696 moves once
per workload. Allow five CPU seconds per decision including
selection, emission, serialization and a fresh offset fit,
20 seconds cumulatively and 512 MiB. Score a late decision
at zero. Use the same goals and controls.

The first complete join is common to all arms and charged
at actual cost including encoding the record. Retain the
original fresh 32 fit as the final-query control. Complete
the same fresh reconstruction at the two middle deadlines.
Keep output positions and original timings for all calls.
Compare the following given identical exposure.

1. Rebuild from all currently paid trials. Reuse the
   previously recorded full cold calls at 16 and 32
   with the matching costs.
2. Keep the full candidate list from order 16. Re-evaluate
   missing rows at each call. Keep the initial cache.
3. After each query store only surviving candidates and
   which observations have already been checked. Process
   only arrivals. Give the cache and incremental solvers
   identical code for filtering, tie choice and head fits.

If the earlier set is incomplete, use the affordable fresh
search and record the fallback. Require identical programs,
offsets and predictions whenever complete. Never use the
consumer to pick a decision. Compare CPU reduction with
a 20 percent useful threshold at equal quality and the
original simultaneous allocation. Report bytes, measured
costs and omissions. Both caching and filtering are normal
algorithmic operations. Neither demonstrates learned retention.
