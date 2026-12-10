# R7-CONF-EB4PH (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `141f019f11a6dcf36e7693f880f1fb6332386098f326587125d6c697c93e0192`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** POST HOC (R7-DEC-1) confirmation on E-B4 calib: with routeL re-tuned on 10 fresh dev seeds and the layout-given replay given more optimisation, does either reach or beat mech-layout on 20 new sealed seeds?

**Hypothesis.** [HYP] frozen predictions (reviews/R7/PREDICTIONS_PH.json): P-R7PH-1: 2M-routeL-ph - cand-mech-layout: advantage (point forecast +0.017); re-tuned on 10 dev seeds, routeL no longer merges mechanisms and beats the mechanism learner (diagnostic, dev seeds 2000-2010, tau 0.8: +0.017, sd 0.007, 11/11 seeds); P-R7PH-2: 2M-replayLx2-ph - cand-mech-layout: tie (point forecast +0.005); a layout-given replay with enough optimisation reaches the mechanism learner; P-R7PH-3: 2M-routeL-ph - 2M-replayL: advantage (point forecast +0.035); P-R7PH-4: cand-mech-layout - 2M-replayL: advantage (point forecast +0.020); third replication of the R6 margin; P-R7PH-5: 2M-routeL-ph - 2M-replayLx2-ph: tie (point forecast +0.010); P-R7PH-6: 2M-replayLx2-ph - 2M-replayL: advantage (point forecast +0.030)

**Refutation criterion.** As R7-CONF-EB4 (PLAN.md §5); every result of this experiment is labelled post hoc.

**Git commit at registration.** `16b25a134b9b70c4b8fd6038aec16894d116549f`

**Architecture configuration.**
```json
{
 "arms": {
  "2M-knnL": {
   "budget_bytes": 2097152,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "knnL",
    "capacity": 65107,
    "x_layout": "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
   },
   "group": "layout-given",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   },
   "tuned_from": {
    "arm": "calib/knnL",
    "path": "results/R6-CONFIRM/tuning/EB4L/SELECTION.json"
   }
  },
  "2M-replayL": {
   "budget_bytes": 2097152,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "replayL",
    "budget": 17958,
    "hidden": [
     128,
     128
    ],
    "x_layout": "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
   },
   "group": "layout-given",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   },
   "tuned_from": {
    "arm": "calib/replayL",
    "path": "results/R6-CONFIRM/tuning/EB4L/SELECTION.json"
   }
  },
  "2M-replayLx2-ph": {
   "budget_bytes": 2097152,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "replayL",
    "budget": 17958,
    "hidden": [
     128,
     128
    ],
    "x_layout": "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
   },
   "group": "layout-given",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   },
   "tuned_from": {
    "arm": "calib/replayLx2",
    "path": "results/R7-EB4/tuning/EB4PH/SELECTION.json"
   }
  },
  "2M-routeL-ph": {
   "budget_bytes": 2097152,
   "factory": "r7lb:build",
   "fixed_kwargs": {
    "arm": "routeL",
    "max_routes": 16,
    "width": 126,
    "x_layout": "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
   },
   "group": "layout-given",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   },
   "tuned_from": {
    "arm": "calib/routeL",
    "path": "results/R7-EB4/tuning/EB4PH/SELECTION.json"
   }
  },
  "cand-mech-layout": {
   "budget_flag_bytes": 2097152,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "mech",
    "x_layout": "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
   },
   "group": "candidate",
   "tuned_from": {
    "arm": "calib/mech-layout",
    "path": "results/R5/tuning/EB4/SELECTION.json"
   }
  }
 },
 "budgets_bytes": [
  2097152
 ],
 "family_variant": "E-B4 calib {} (x_layout '[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]')",
 "frozen_predictions": [
  "P-R7PH-1",
  "P-R7PH-2",
  "P-R7PH-3",
  "P-R7PH-4",
  "P-R7PH-5",
  "P-R7PH-6"
 ],
 "frozen_predictions_source": "reviews/R7/PREDICTIONS_PH.json (sha256 in dependencies.r7_predictions_sha256)",
 "hyperparameters": "routeL-ph / replayLx2-ph: results/R7-EB4/tuning/EB4PH/SELECTION.json (R7-TUNE-EB4PH); others as R7-CONF-EB4",
 "level3_thresholds": {
  "L3_mean": 0.005,
  "L3_worst": 0.02,
  "acquired_frac": 0.5,
  "plasticity_ratio": 0.95
 },
 "pairing": "sealed_seed_scope paired, sealed_namespace R7-EB4-CALIB-PH (new HMAC inputs)",
 "primary_score": "final_mean (C.final_mean over learned capabilities, sealed split)",
 "verdict_rule": "reviews/R7/PLAN.md \u00a75"
}
```

**Environment configuration.**
```json
{
 "cpus": "48-55, 100-103 (CLR lane; at most 12 processes, 1 thread each)",
 "evaluator": "clr.evalx v1.4 (process-separated learner, uid isolation when root), driven by experiments/R7-PLAN/drive7.py (runner.run_one per cell)",
 "generator": "clr.bench (BENCH, VERSION 1 of every family)",
 "learner_child_pythonpath": "src + experiments/R6-PLAN/learners + experiments/R7-PLAN/learners (D-R7-DEV-2)",
 "learner_pycache": "read-only prefix /tmp/clr-pycache-r7 (CHANGELOG v1.4 item 8), results unaffected",
 "threads": 1
}
```

**Seeds.**
```json
{
 "dev": [],
 "sealed": 20
}
```

**Resource budget.**
```json
{
 "cells": 100,
 "est_cpu_hours": 0.83,
 "max_parallel_processes": 12,
 "per_cell_timeout_s": 3600
}
```

**Dependencies.**
```json
{
 "evalx_digest_at_generation": "d282a925d05c22268e72f3d0a3020c709ff9b7453e53ba51398c2bb7b9992908",
 "numpy/scipy/torch": "/workspace/venvs/clr (torch 2.14.1+cpu)",
 "python": "3.12",
 "r6_learner_sha256": "6f9dbe28eddaefe09da6f8efa4c7761cd87b88dd07d94f381a7ea755ec1a8f7a",
 "r7_learner_sha256": "595807e691964acfaf0b8ee9061183965b02404b8024635e613830cf2170d471",
 "r7_predictions_sha256": "99ea1b6b2dd2ca9e0275433692089aecda3c1bf058d7b54d8c8af676270072bf",
 "selections_sha256": {
  "results/R5/tuning/EB4/SELECTION.json": "2a1c101371ada8d2a30ce45a082cdcf11ffdaac2189413c0f5eb2dc4f8ddbff7",
  "results/R6-CONFIRM/tuning/EB4L/SELECTION.json": "832e74f6bedf33e1d76098be2d9e342cf9b583115847564c5ebfb8804de1b416"
 }
}
```

**Training command.** `CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r7 PYTHONPATH=src taskset -c <cpu> python experiments/R7-PLAN/drive7.py work --worker <k> $(cat experiments/R7-PLAN/ORDER.txt)`

**Evaluation command.** `the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R7/make_report7.py`

**Expected outputs.**
- results/R7-CONF-EB4PH/<config>__<seed>/ (R.npz, items.npz, metrics.json, checks.json, curves.json, resources.json, env.json, cell.json, r7_env.json, DONE.json | FAILED.json)
- results/R7-CONF-EB4PH/SUMMARY.md
- reviews/R7/REPORT.md (generated)

**Status at registration.** registered

**Deviations.** 
- R7-DEC-1 (POST HOC, declared before any R7-*-PH cell ran): after partial R7-CONF-EB4 sealed results (routeL 0.78 on one seed, 0.95-0.97 on others) and an exploratory dev-seed diagnostic (experiments/R7-PLAN/diag_routes_dev.py, dev seeds 2000-2039: at tau 1.1 routeL ends with fewer routes than mechanisms and one route mixes two mechanisms on most episodes), routeL is re-tuned on 10 fresh dev seeds (3000-3009) over its UNCHANGED registered grid, and, so that the layout-given replay gets the same second chance, replayL is re-tuned with more optimisation (steps_per_batch 16 / 32 / 64 / 128; replayLx's selection sat at the most-steps corner of its grid). Both are confirmed on 20 NEW sealed seeds against the unchanged candidate and R6 baselines. Labelled post hoc everywhere; the registered R7 verdicts are unchanged.
- D-R7-DEV-2 (declared at registration): the learner child's PYTHONPATH is src + experiments/R6-PLAN/learners + experiments/R7-PLAN/learners (r6lb.py and r7lb.py; both sha256-pinned in dependencies, checked by drive7.py before every cell); isolation otherwise unchanged (as R6's D-R6-DEV-2).
