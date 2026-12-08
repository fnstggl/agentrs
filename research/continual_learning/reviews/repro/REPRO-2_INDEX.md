# REPRO-2 — independent reproduction of Round-1 findings (DIRECTIVE Part 5 §33 items 5-8)

Team REPRO-2 (session 2). Built nothing in Round 1. Lane: CPUs 101-103 until 21:43 UTC, then CPUs 100-101
(coordinator lane change), 1 thread per process. Code at `reviews/repro/code/REPRO-2/` (job lists, logs and
`*.done` markers in `queue/`); all raw outputs are JSON next to the code. Commit of the reproduced code:
`e7cf7a284` (the builders' files are unchanged since their Round-1 commits).

Labels used in every report: **builder-code rerun** = the builder's own script executed unchanged (outputs redirected
to our directory); **independent implementation** = code written by REPRO-2 from the written description only.
Privileged-information audits follow DIRECTIVE Part 5 §5.6: for every reproduced number we list what the learner was
given beyond its raw observation stream, and where cheap we rerun without it (oracle-assisted numbers are diagnostic
upper bounds only).

| item | report | builder-code rerun | fresh seeds | independent implementation | privileged info removed | verdict |
|---|---|---|---|---|---|---|
| 5 X2 LACE zero-forgetting toy | [REPRO-2_X2_LACE.md](REPRO-2_X2_LACE.md) | bitwise identical (A, A2, NN s0, E1) | A 3-7, A2 3-5, E1 3-4 | own world + LACE, full R matrix | matched dictionary order removed (k=2; order-4 world) | **reproduced; scope narrower** (matched order + exact model class; ceiling result; mismatch → 1.6-2.9 / 11-14 pp forgetting) |
| 6 X3 VFML recurrence + novel objective | [REPRO-2_X3_VFML.md](REPRO-2_X3_VFML.md) | bitwise identical (FML, MLP, oracle, FQI) | 3-4 | planning evaluator only (own MPC + normalisation) | clean 30-transition identification window removed (online, sliding, contaminated, none) | planning **reproduced with oracle window** (0.92 [0.85, 1.00]); **0.81 online, 0.62 boundary-free**; growth **partially** (23 vs 18) |
| 7 factored worlds, WM vs MF, OA | [REPRO-2_WORLDS.md](REPRO-2_WORLDS.md) | bitwise identical (supervised, growth, control s0) | supervised 3-4, control 3 | own factored + monolithic ridge | codes (window routing / none), boundaries (chunks), C2 codes | **reproduced; scope narrower** (needs per-variable identification; growth needs boundaries; C2 needs codes) |
| 8 best neural baselines | [REPRO-2_BASELINES.md](REPRO-2_BASELINES.md) | bitwise identical (15 learners × 3 seeds) | 3-4 | own analytic + own replay | comp task descriptor removed | **reproduced** except cls replay (fresh 0.47 / 0.42); **all comp claims need the descriptor** (R² < 0 without) |

Compute: 227 jobs, ≈ 138 CPU-min (item 5 ≈ 13, item 6 ≈ 57, item 7 ≈ 36, item 8 ≈ 32), 1 thread each; per-job
times in `code/REPRO-2/queue/*.log`.

Notes for the coordinator:
- `code/REPRO-2/x3/libs/` (36 MB: saved VFML libraries `*.npz`, raw transition logs `*_raw.npy`) is regenerable with
  the commands in REPRO-2_X3_VFML.md §4 and should not be committed; everything else is small JSON/logs/code.
- Forgetting values quoted from builder-code reruns use the Round-1 (signed, unclipped) definition the builders
  reported; EVAL-HARDEN changed `clr.metrics.summarize` to clip at 0 at 22:36 UTC (v1.3) while these runs were in
  progress. All supervised/baseline runs whose summaries are quoted finished before 22:36; our own recomputations
  follow the definition stated in each report.
- Lane deviation: 3 brief moments with 3 concurrent processes (X2 check_exact spawns 4 shard workers by design,
  pinned to the lane; one 6-s smoke test of mechlib_ablation while two queue jobs ran).

KB entries: [REPRO-2_KB_ENTRIES.md](REPRO-2_KB_ENTRIES.md). Progress log: [REPRO-2_PROGRESS.md](REPRO-2_PROGRESS.md).
