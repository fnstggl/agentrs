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

## v1.4 (2026-12-09 ~00:50 UTC, EVAL-P5 — new owner of clr.evalx) — evaluator-measured accounting, compatible

Mandate: reviews/R5/PLAN.md "Matching" and ADV-FAIR on REX O1/O2, on VCEN O3 (Q-ADVFAIR-1: one byte convention,
measured by the evaluator from the serialised state; CPU measured, not self-reported FLOPs). Existing manifests and
learners run unchanged; old cells keep their metrics (remetric reports `M.measured = false` for them).
1. **Persistent bytes measured by the evaluator** (`accounting.py`, `EvalConfig.measure_bytes = "every_row"`): at
   every evaluation row the learner writes its `state_dict()` with `clr.verify.save_state` (exactly what the
   kill-and-restart check loads) and the EVALUATOR opens the file and counts array leaves at their stored dtype (npy
   headers) plus scalar leaves at their JSON length = `evalx_state_bytes`; format overhead is reported separately
   (`evalx_state_file_bytes`); restart files are measured too. Learner-declared `regenerable_bytes` (arrays rebuilt
   from a seed and hash-checked, e.g. FeatureMap) give `evalx_strict_bytes` (E-B12 strict frontier). Per-row values
   are added to each `resources.json` row under `evalx_*` keys (a learner's own `evalx_*` keys are renamed
   `learner_evalx_*`); the cell-level summary is `resources.json[-1]["evalx_cell_accounting"]`.
2. **Self-report check**: `evalx_underreport` per row; flag `bytes_underreported` when the self-reported
   `persistent_bytes` is below the measurement by > 10% and > 16 KiB (honest learners omit only rng / counter / config
   leaves). Negative control `controls:HiddenArchive` (keeps a raw archive in its state, reports only its base) is
   caught (tests/test_evalx.py::test_control_underreported_bytes_caught_and_budget_enforced).
3. **Byte-matching rule**: `EvalConfig.budget_bytes` (+ `budget_basis` "state" | "strict"): max over evaluation rows
   and restart points of the measured bytes must be <= budget, else flag `over_budget` (the cell is excluded from
   byte-matched comparisons and reported on the Pareto frontier). Scope: rows and restart points, not every event.
4. **CPU per cell, learner process**: `/proc/<pid>/task/*/schedstat` deltas around every call, attributed to train
   (observe, end_task) / query (predict, route) / state (save, load, digest) / other; totals from `/proc/<pid>/stat`
   read before the process is reaped. Main lineage (learner + restarted processes) and aux (fresh reference,
   recovery, adaptation) are separate. `metrics.M` summarises bytes, budget verdict and CPU; SUMMARY adds
   `M.max_state_bytes`, `M.cpu_train_s`, `M.cpu_total_s`.
5. **Runner**: `"sealed_seed_scope": "paired"` (manifest) draws ONE sealed episode seed per index for all cells of
   the manifest (paired arms and paired controls; before, each config got its own seeds); `"sealed_namespace"` lets
   a later manifest (candidate arms registered after the baselines) share them. `learner.tuned_from: {path, arm}`
   resolves the selected hyper-parameters from a tuning SELECTION file in the evaluator (path, sha256 and kwargs
   recorded in cell.json); `learner.requires_ready: <path>` and a missing selection make a cell **blocked** (skipped,
   no attempt consumed, no registry completion event). `run --actor` records the actor.
6. **Prequential (test-then-train) scoring** (`EvalConfig.prequential_every = k`): before every k-th training event is
   delivered the evaluator queries the learner on that event's inputs and records the loss against the event's own
   public target (MSE / error rate) in `curves.json["prequential"]` (E-B6 recurrence savings, BENCH definition).
7. **Capability tags**: `checks.json["caps"][i]["tags"]` holds the scalar evaluator-only metadata of each capability
   (e.g. `low_energy_task`, `task_type`, `phase_range`, `recurrence`, `regime`) and `checks.json["episode_protocol"]`
   the scalar / list part of `Episode.protocol`, so family-specific metrics can be recomputed from raw files
   (experiments/R5-PLAN/famx.py). Results never reach the learner.
8. **Read-only bytecode cache for the learner child** (`$CLR_LEARNER_PYCACHE_PREFIX`, used only if owned by the
   evaluator's uid and not group/other-writable): the shared venv has no .pyc for torch._dynamo / sympy /
   torch.distributed, which `torch.optim` imports on first use, so every learner process spent ~7 s of CPU in
   `compile()` (measured: learner construction 9.1 s -> 3.6 s CPU). The child keeps PYTHONDONTWRITEBYTECODE=1; the
   cache is populated by `experiments/R5-PLAN/warm_pycache.py` outside the repository and the venv.
9. **Reference scores**: `checks.json["references"][split] = {oracle, bayes, trivial}` per capability (privileged
   oracle, public-information Bayes predictor when the family defines one, trivial mean / majority predictor), for
   Bayes-ceiling controls (E-B4 no_cue, E-B5 indistinguishable) and normalised scores.
10. **Read-only diagnostics probe** (`EvalConfig.diagnostics_probe`, R5-DEC-6): at every row, when the learner
    declares `diagnostics`, the evaluator sends ONE shuffled, unlabeled batch of every learned capability's sealed
    inputs to `diagnostics(x)`, regroups per-input arrays per capability evaluator-side (fraction > 0 / True stored in
    `checks.json["rows"][r]["diag_probe"]`) and fails the cell if the learner's state digest changes during the probe.
    Used for CRISP-lite / certgate certificate coverage (BC.2) on R5-SCREEN-EB{3,7}-IMPLB.

## v1.5 (2026-12-10, R8 engineering team) — integer (image) inputs, compatible

Mandate: reviews/R8/PLAN.md §6.1 (uint8 image families E-B13 / E-B14; E-B15 float32 features). Earlier already true
and unchanged: `codec.py` carries every numeric dtype bit-exactly, and the evaluator never casts inputs to float64
(`public_spec` stays in_dim / out_dim / kind; image geometry is a learner kwarg such as `x_shape=[3,32,32]`).
1. **Canaries for integer inputs** (`leakage.make_canaries`): v1.4 added float noise of 1e-3 x the per-feature std
   and cast back to the input dtype. For uint8 images the cast truncated the noise, so about half of all pixels of a
   canary moved DOWN by one (a biased, not tiny, perturbation) and the whole sealed pool was materialised as float64
   at every row (CIFAR test: 10k x 3072 x 8 B = 245 MB per row; E-B14 at 1,000 tasks: ~630 MB). Now integer and bool
   inputs take an integer path: copy the source rows, move `CANARY_INT_CELLS` = 3 distinct entries per row by
   exactly +-1 (random sign; an entry at the top of the dtype range goes down, one at the bottom goes up; bool flips),
   no float conversion. Every canary differs from its source row, stays inside the dtype range and keeps the input
   dtype. The float path is byte-for-byte the v1.4 code with the same random draws, so float-input manifests keep
   their query order, canaries and results (tested against a frozen copy of the v1.4 function).
2. Bench contract (`clr.bench.contract`): families E-B13 (Split CIFAR-100), E-B14 (long-horizon permuted / rotated
   MNIST) and E-B15 (E-B13 on frozen CLIP ViT-B/32 features) registered; `IMAGE_FAMILIES` lists them. Their public
   events carry uint8 (E-B13, E-B14) or float32 (E-B15) inputs; `check_episode` (row-disjointness of every evaluation
   split from training) passes; evaluation images that duplicate a training image are dropped and counted in
   `protocol["dropped_eval_rows"]`. Dev seeds evaluate on the fixed validation split; only sealed seeds load the
   official test sets (inside the generators).
3. **Segment-end acquisition** (`metrics.D`, added fields only; existing fields unchanged): `acquisition_*` is R at
   the capability's learned ROW, which lags its teaching segment by up to `eval_every_segments - 1` segments (E-B14
   evaluates every 50th of 1,000 segments: its "acquisition" was mostly forgetting, 0.21 vs 0.36 at segment end on the
   calibration cell). New: `segment_end_acquisition` (last point of the within-segment curve = score at the end of the
   capability's own teaching segment, before its end_task call), `segment_end_{ratio,diff}_to_fresh` against the fresh
   learner's end-of-segment score, the same per early / middle / late third, and `learned_row_lag_segments_max`.
   Boundary-consolidating learners (GDumb, Joint) train inside end_task, so their segment-end score is pre-consolidation
   (the fresh reference is post-end_task); use the row-based fields for them. `remetric` recomputes old cells.
Tests: tests/test_r8_vision.py (canary integer path incl. dtype bounds and the frozen v1.4 float path, uint8
episodes through the evaluator, family contracts, vision learners); the full suite passes.
