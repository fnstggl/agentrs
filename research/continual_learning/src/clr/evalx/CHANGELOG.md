# evalx / PROTOCOL changelog (owner EVAL-HARDEN)

Every change to `PROTOCOL.md` is logged here first. "compatible" = existing generators / learners keep working.

## v1.1 (2026-12-08 ~21:50 UTC, EVAL-HARDEN) — clarifications of §3, compatible

Written early so BENCH (`src/clr/bench/`) can rely on it. None of these changes the field names of §3.

1. **Duck typing.** The evaluator accepts any object with the §3 attribute names (`train_events`, `boundaries`,
   `capabilities`; `Capability.capability_id, learned_at, kind, n_classes, splits, private, valid_until`).
   BENCH's `clr.bench.contract` is the canonical dataclass definition; `clr.evalx.episodes` holds a minimal
   compatible implementation plus the adapter that wraps `clr.streams` streams.
2. **`boundaries`**: sorted event indices at which a new hidden segment STARTS (index of its first event). The
   default evaluation schedule evaluates after the last event of every segment (just before each boundary) and after
   the last event.
3. **`learned_at`**: 0-based index of the LAST training event of the capability's teaching segment. Cell (row r, i)
   counts as "learned" iff the last event delivered before row r has index >= learned_at. `None` = never trained
   (held-out / novel combination; scored under §5 G only).
4. **`valid_until`**: last event index at which the capability's ground truth is valid. Rows taken after an event with
   index > valid_until are masked "revised" (excluded from §5 C, reported under §5 F). `None` = never revised.
5. **Splits**: `"sealed"` is mandatory and is the scored split for R[t,i]. `"dev_anchor"` and any other named split
   are optional and are scored separately (R_<split>). Each split is a pair `(x, y)` with `len(x) == len(y)`.
6. **Public event fields**: `x` and `y` are always forwarded. Any other key must be listed in an optional
   `Episode.public_fields` (list of str); an undeclared key makes the evaluator refuse the episode with an explicit
   `LeakageError` (never silently dropped). Declared non-array fields are additionally screened for acting as a
   hidden-task surrogate (see `clr.evalx.leakage`); a surrogate is reported unless the run's setting declares task
   identity as public.
7. **Learner sizing**: optional `Episode.in_dim`, `out_dim`, `kind`; otherwise derived (in_dim from x; out_dim from y
   for regression or max `n_classes` for classification).
8. **Scoring**: per capability with `clr.core.score` (regression: R^2 clipped below at -1; classification: accuracy,
   predictions may be (n, n_classes) scores or (n,) labels). Higher is better for every R cell.
9. **Seed policy**: public (dev/tuning) seeds are integers in [0, 2^31); sealed seeds are drawn by the evaluator in
   [2^32, 2^62) from an HMAC of a salt kept in `$CLR_SEALED_DIR` (outside the repository) — disjoint by construction.
   `make(config, seed)` must accept any Python int in [0, 2^62) (numpy `default_rng` does).

## v1.2 (2026-12-08 ~22:25 UTC, EVAL-HARDEN) — compatible additions (read BENCH's `clr.bench.contract`)

1. **Evaluation schedule**: `EvalConfig.schedule = "segments"` (default: a row after every hidden segment, as
   `clr.core.run_stream`) or `"eval_points"` (a row after every index in `Episode.eval_points`, plus the last event).
2. **Adaptation**: if `Episode.adaptation = {capability_id: [public events]}` is non-empty, the evaluator saves the
   final learner state, then for every listed capability scores its sealed split before and after each adaptation
   event on (a) a copy of the final learner loaded in a fresh process and (b) a fresh learner (`reset`), and reports
   both curves (§5 G sample efficiency vs fresh).
3. **Overlap**: when the episode has `overlap_allowed_splits`, train/evaluation row overlap is allowed only in those
   splits (BENCH E-B2/E-B3 "protected"); otherwise `allow_train_test_overlap` applies to all splits.
4. **Non-supervised events** (E-B10 RL: no x/y) pass the audit when the episode declares its public fields; they are
   delivered to the learner's `observe_event` (a learner without it fails explicitly). The supervised scoring path
   (`R[t,i]` from `predict`) still requires capabilities with (x, y) splits.

## v1.3 (2026-12-08 ~22:35 UTC, EVAL-HARDEN) — post-EVALX-VALIDATION code changes (no protocol change)

Applied only after all 24 EVALX-VALIDATION cells had finished (evalx sources were frozen during the run; the shared
modules core/metrics/verify/analytic/streams/neural* were unchanged since session 1). Recorded as a deviation event
of EVALX-VALIDATION in experiments/REGISTRY.jsonl.
1. `batch_dependence` flag: one scale-aware tolerance `batch_rtol = 1e-4 x max|output|` for every learner. v1.2 chose
   1e-10 when the OUTPUT dtype was float64, but clr.neural learners compute in float32 and upcast, so float32
   summation-order noise (max 5.7e-6 on logits of size ~20) was flagged as batch dependence (false positive on all
   MLP cells). Bitwise / ulp statistics are still reported unchanged; label agreement stays 1.0 on every cell.
   The verdict is recomputable from the stored row statistics (atol = rtol_used x scale).
2. `python -m clr.evalx.runner remetric <manifest>`: rebuilds the evaluation record from the raw artefacts (R.npz,
   items.npz, checks.json, curves.json, env.json, resources.json) and writes `metrics.recomputed.json` next to the
   run-time `metrics.json` (never overwritten; DONE.json checksums it). `summarize` prefers the recomputed file.
3. Metrics D: ratios to the fresh learner are undefined (None) when the fresh mean is <= 0 (signed R^2); differences
   `*_diff_to_fresh` are reported next to every ratio. SUMMARY: no interval for n < 2 (clr.metrics.mean_ci returns
   a zero-width one).
4. `checks.json` also stores the adaptation curves; `cell.json` and registry events carry `evalx_digest`
   (evalx + the shared modules it uses) next to `code_digest` (whole clr package, which changes whenever another team
   adds a module — the 24 validation cells carry 9 different `code_digest` values for that reason only).
5. **Defect fixed in the shared `src/clr/metrics.py` (mandate: "fix and document any defect")**: `summarize()`
   computed per-task forgetting as `best - final` with `best` EXCLUDING the final row and without clipping, so tasks
   that improved after their previous best contributed NEGATIVE forgetting to `forgetting_mean` / `forgetting_p95`
   (DIRECTIVE §11 C: F = max(0, ...)). On the 18 EVALX-VALIDATION dev cells this underestimated forgetting_mean by up
   to 0.0216 (cls-finetune s2) and by a factor 2.3 on comp-analytic s1 (0.00126 vs 0.00289). Now clipped; the old
   value is kept as `forgetting_mean_signed`. After the fix clr.metrics and clr.evalx agree exactly (forgetting
   mean and p95, 18/18 cells). Numbers previously reported from `summarize()["forgetting_mean"]` (H2, H3, IMPL-N
   baselines_sanity) are low by the clipped amount; `forgetting_max` was not affected whenever any task forgot.
   Not fixed (outside the evaluator path, documented in KB_ENTRIES C-EVALX-7): `clr.planning.control_summary` takes
   the running max over ALL rows, including rows before the task was trained.
6. The evaluator removes its own scratch directory (learner scratch, persisted states) also when a run fails, and
   kills any learner process still alive (before: failed runs left empty /tmp/clr-evalx-* directories).
7. `metrics.A.verdict` is now present in both branches (declared / not declared). The Observatory reads `/A/verdict`
   and failed (KeyError) on RES-G-EB7 cells, whose learners declare integrity manifests; those cells' run-time
   metrics.json lack the key — `python -m clr.evalx.runner remetric` regenerates them as metrics.recomputed.json.
