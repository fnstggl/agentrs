# REPRO-1 progress (session 2)

Agent: REPRO-1 (independent reproduction, DIRECTIVE Part 5 §33 items 1, 2, 3, 4, 9). CPUs 98-100, 1 thread/process;
**lane changed by coordinator (~21:50 UTC) to CPUs 98-99, at most 2 concurrent processes.**
Writes: reviews/repro/REPRO-1_*, reviews/repro/code/REPRO-1/.

| step | state |
|---|---|
| 0. read preamble, README, DIRECTIVE P5-6, RECOVERY, STATUS, SCHEMA | done (21:36 UTC) |
| 1. ICL (item 1) | DONE -> REPRO-1_ICL.md |
| 2. layer-wise displacement projection (item 2) | DONE -> REPRO-1_PROJECTION.md |
| 3. H2 PSM integrity (item 3) | DONE -> REPRO-1_H2.md |
| 4. X1 additive evidence exactness (item 4) | DONE -> REPRO-1_X1.md |
| 9. H1 claims (item 9; FINAL marker 21:49) | DONE -> REPRO-1_H1.md |
| index + KB entries | DONE -> REPRO-1_INDEX.md, REPRO-1_KB_ENTRIES.md |

Running: nothing (all REPRO-1 processes finished ~22:45 UTC). Next: nothing; coordinator to merge KB entries.
Deviations: 1 BLAS thread everywhere (builders used 2 in ICL, H1, projection_check); H1 E9 200k instead of 10^6 streamed
facts per seed; H2 saturation seed-0 bitwise JSON was overwritten by the null-space-only run (same output filename in
the builder script) — the bitwise seed-0 numbers are taken from its log `logs/h2b_sat_s0.log`.
