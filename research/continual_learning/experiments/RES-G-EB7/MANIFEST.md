# RES-G-EB7 (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `1fe97ccf229ce652321695d5d82e6e624afbfea260c66d8560c04192f6a1b2ff`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** E-B7 feature expansion (DIRECTIVE Part 5 §25, §13): when a relationship the declared initial map (affine) cannot represent appears, how do the ways of reconstructing historical statistics for an admitted feature family (fixed / uncertified zero-fill / Case-1 certified zero + window backfill / exact archive backfill / approximate reservoir backfill with and without the old-capability gate / protected residual modules, dense and gated / joint retraining) trade historical retention against new expressivity and persistent bytes?

**Hypothesis.** [HYP] H-G7a: certzero (gated candidates, Case-1 certificate on evicted history + exact window backfill, no archive) keeps phase 1 in history_mode 'zero' (phase-1 mean forgetting <= 0.02 on the sealed split) while reaching phase-2 mean R2 >= 0.7, at <= 1/2 of backfill's max persistent bytes. H-G7b: exact dense backfill equals joint retraining within float64 tolerance (final outputs, max relative difference <= 1e-8) and nevertheless forgets phase 1 in 'zero' (phase-1 mean forgetting > 0.2: capacity interference of an exact joint optimum, RET-G Thm 3). H-G7c: uncertified zero-fill forgets phase 1 at least as much as exact backfill (both modes). H-G7d: reservoir backfill (256 rows) never passes the old-capability gate (degenerates to fixed); ungated it commits and forgets phase 1 more than exact backfill in 'zero'. H-G7e: ungated protected residual modules lose phase 1 (module extrapolation); gated residual modules keep phase 1 (forgetting <= 0.02) in 'zero', and the frozen base W is unchanged at every row (integrity). H-G7f: in 'overlap' no arm reaches both phase-1 mean forgetting <= 0.05 and phase-2 mean R2 >= 0.8.

**Refutation criterion.** H-G7a refuted if certzero phase-1 mean forgetting > 0.02 or phase-2 mean R2 < 0.7 (mean over dev seeds) or its bytes exceed half of backfill's. H-G7b refuted if backfill and joint final outputs differ by > 1e-8 relative on any query, or if backfill phase-1 forgetting <= 0.2 in 'zero'. H-G7c refuted if zerofill phase-1 forgetting < backfill's in either mode. H-G7d refuted if gated approx commits any admission on any seed, or ungated approx forgets phase 1 less than backfill. H-G7e refuted if residual_gated phase-1 forgetting > 0.02 in 'zero' or its integrity unit changes. H-G7f refuted if an arm meets both thresholds in 'overlap'. Dev seeds only: these are development results, not sealed claims.

**Git commit at registration.** `ca9802fdc3e60d8c4156d74854ffc7874d2d31fe`

**Architecture configuration.**
```json
{
 "code": "src/clr/components/{learners,admission,registry,evidence}.py",
 "learners": {
  "approx": {
   "cand_width": 64,
   "factory": "clr.components.learners:build",
   "min_dev_gain": 0.1,
   "variant": "approx"
  },
  "approx-ungated": {
   "cand_width": 64,
   "factory": "clr.components.learners:build",
   "min_dev_gain": 0.1,
   "old_tol_rel": 1000000000.0,
   "variant": "approx"
  },
  "backfill": {
   "cand_width": 128,
   "factory": "clr.components.learners:build",
   "min_dev_gain": 0.1,
   "variant": "backfill"
  },
  "certzero": {
   "cand_width": 64,
   "factory": "clr.components.learners:build",
   "min_dev_gain": 0.1,
   "variant": "certzero"
  },
  "fixed": {
   "factory": "clr.components.learners:build",
   "variant": "fixed"
  },
  "joint": {
   "cand_width": 128,
   "factory": "clr.components.learners:build",
   "min_dev_gain": 0.1,
   "variant": "joint"
  },
  "residual": {
   "cand_width": 128,
   "factory": "clr.components.learners:build",
   "min_dev_gain": 0.1,
   "variant": "residual"
  },
  "residual_gated": {
   "cand_width": 128,
   "factory": "clr.components.learners:build",
   "min_dev_gain": 0.1,
   "variant": "residual_gated"
  },
  "zerofill": {
   "cand_width": 128,
   "factory": "clr.components.learners:build",
   "min_dev_gain": 0.1,
   "variant": "zerofill"
  }
 },
 "replay": {
  "budget": 256,
  "factory": "clr.evalx.learners:build",
  "hidden": [
   128,
   128
  ],
  "key": "replay",
  "lr": 0.003,
  "note": "BENCH calibration's tuned replay setting (lr 0.003, 4 steps), buffer 256",
  "steps_per_batch": 4
 },
 "shared_defaults": {
  "approx_capacity": 256,
  "cand_scales": [
   1.0,
   2.0,
   4.0
  ],
  "check_every": 160,
  "gate_margin": 0.5,
  "lam": 0.001,
  "max_admissions": 4,
  "mismatch_ratio": 1.5,
  "old_tol_rel": 0.25,
  "probe_capacity": 128,
  "psd_repair": true,
  "window": 320
 },
 "tuning": "results/RES-G/eb7_tuning.json (tuning seed 100 only; 4 configs per arm: cand_width {64,128} x min_dev_gain {0.1,0.2}; selection by mean dev_anchor final score)"
}
```

**Environment configuration.**
```json
{
 "benchmark": "clr.bench E-B7 v1 (history_mode zero | overlap; other knobs default)",
 "eval": {
  "canaries_per_row": 16,
  "curve_points": 4,
  "eval_batch": 64,
  "fresh_reference": true,
  "persistence": [
   "mid",
   "final"
  ],
  "recovery_budget_events": 4,
  "setting": "task_free",
  "single_per_cap": 8
 },
 "evaluator": "clr.evalx (separate learner process, randomised mixed batches, canaries, kill-and-restart persistence, fresh reference, integrity of declared units)",
 "setting": "task_free (no boundaries, no task ids)"
}
```

**Seeds.**
```json
{
 "dev": [
  0,
  1,
  2
 ],
 "sealed": 0
}
```

**Resource budget.**
```json
{
 "concurrent_processes": "evaluator + learner child",
 "cpus": "48 only",
 "memory_gb": 2,
 "threads": 1,
 "wall_estimate_min": 25
}
```

**Dependencies.**
```json
{
 "numpy": "2.5.4",
 "python": "3.12.16",
 "scipy": "1.18.1",
 "torch": "2.14.1+cpu"
}
```

**Training command.** `cd research/continual_learning && PYTHONPATH=src taskset -c 48 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /workspace/venvs/clr/bin/python -m clr.evalx.runner run experiments/RES-G-EB7/manifest.json`

**Evaluation command.** `cd research/continual_learning && PYTHONPATH=src taskset -c 48 /workspace/venvs/clr/bin/python experiments/RES-G-EB7/analyze.py`

**Expected outputs.**
- results/RES-G-EB7/<mode>-<arm>__s{0,1,2}/ (evalx cell files, DONE.json)
- results/RES-G-EB7/SUMMARY.json, SUMMARY.md (runner)
- results/RES-G/eb7/RESULTS.md, results/RES-G/eb7/analysis.json (analyze.py)

**Status at registration.** registered

**Deviations.** none at registration
