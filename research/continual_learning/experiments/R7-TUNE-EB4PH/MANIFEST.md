# R7-TUNE-EB4PH (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `0c899eb866e70921679f6a23793970c19f8cc564fe64a936998c2c36988b486e`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** POST HOC (R7-DEC-1) re-tuning of routeL and of a longer-optimised replayL on 10 fresh dev seeds, E-B4 calib, 2 MiB.

**Hypothesis.** [HYP] none (tuning).

**Refutation criterion.** not applicable (tuning only).

**Git commit at registration.** `16b25a134b9b70c4b8fd6038aec16894d116549f`

**Architecture configuration.**
```json
{
 "arms": {
  "calib/replayLx2": {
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
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "calib/routeL": {
   "budget_bytes": 2097152,
   "factory": "r7lb:build",
   "fixed_kwargs": {
    "arm": "routeL",
    "max_routes": 16,
    "width": 126,
    "x_layout": "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
   },
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  }
 },
 "grids": {
  "replayLx2": [
   {
    "lr": 0.001,
    "replay_batch": 64,
    "steps_per_batch": 16
   },
   {
    "lr": 0.003,
    "replay_batch": 64,
    "steps_per_batch": 16
   },
   {
    "lr": 0.001,
    "replay_batch": 64,
    "steps_per_batch": 32
   },
   {
    "lr": 0.003,
    "replay_batch": 64,
    "steps_per_batch": 32
   },
   {
    "lr": 0.001,
    "replay_batch": 64,
    "steps_per_batch": 64
   },
   {
    "lr": 0.003,
    "replay_batch": 64,
    "steps_per_batch": 64
   },
   {
    "lr": 0.001,
    "replay_batch": 64,
    "steps_per_batch": 128
   },
   {
    "lr": 0.003,
    "replay_batch": 64,
    "steps_per_batch": 128
   }
  ],
  "routeL": [
   {
    "lam": 1.0,
    "scale": 0.5,
    "tau": 0.5
   },
   {
    "lam": 1.0,
    "scale": 1.0,
    "tau": 0.5
   },
   {
    "lam": 1.0,
    "scale": 0.5,
    "tau": 0.8
   },
   {
    "lam": 1.0,
    "scale": 1.0,
    "tau": 0.8
   },
   {
    "lam": 1.0,
    "scale": 0.5,
    "tau": 1.1
   },
   {
    "lam": 1.0,
    "scale": 1.0,
    "tau": 1.1
   },
   {
    "lam": 1.0,
    "scale": 0.5,
    "tau": 1.4
   },
   {
    "lam": 1.0,
    "scale": 1.0,
    "tau": 1.4
   }
  ]
 },
 "role": "POST HOC tuning only (dev seeds); never reported as a result",
 "selection_rule": "per arm: argmax over the 8 configurations of the mean C.final_mean over dev seeds 3000-3009 (failed = -inf; ties lowest index); written once by experiments/R7-PLAN/r7select.py EB4PH to results/R7-EB4/tuning/EB4PH/SELECTION.json"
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
 "dev": [
  3000,
  3001,
  3002,
  3003,
  3004,
  3005,
  3006,
  3007,
  3008,
  3009
 ],
 "sealed": 0
}
```

**Resource budget.**
```json
{
 "cells": 160,
 "est_cpu_hours": 0.89,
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
 "r7_predictions_sha256": null,
 "selections_sha256": {
  "results/R5/tuning/EB4/SELECTION.json": "2a1c101371ada8d2a30ce45a082cdcf11ffdaac2189413c0f5eb2dc4f8ddbff7",
  "results/R6-CONFIRM/tuning/EB4L/SELECTION.json": "832e74f6bedf33e1d76098be2d9e342cf9b583115847564c5ebfb8804de1b416"
 }
}
```

**Training command.** `CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r7 PYTHONPATH=src taskset -c <cpu> python experiments/R7-PLAN/drive7.py work --worker <k> $(cat experiments/R7-PLAN/ORDER.txt)`

**Evaluation command.** `the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R7/make_report7.py`

**Expected outputs.**
- results/R7-TUNE-EB4PH/<config>__<seed>/ (R.npz, items.npz, metrics.json, checks.json, curves.json, resources.json, env.json, cell.json, r7_env.json, DONE.json | FAILED.json)
- results/R7-TUNE-EB4PH/SUMMARY.md
- reviews/R7/REPORT.md (generated)

**Status at registration.** registered

**Deviations.** 
- R7-DEC-1 (POST HOC, declared before any R7-*-PH cell ran): after partial R7-CONF-EB4 sealed results (routeL 0.78 on one seed, 0.95-0.97 on others) and an exploratory dev-seed diagnostic (experiments/R7-PLAN/diag_routes_dev.py, dev seeds 2000-2039: at tau 1.1 routeL ends with fewer routes than mechanisms and one route mixes two mechanisms on most episodes), routeL is re-tuned on 10 fresh dev seeds (3000-3009) over its UNCHANGED registered grid, and, so that the layout-given replay gets the same second chance, replayL is re-tuned with more optimisation (steps_per_batch 16 / 32 / 64 / 128; replayLx's selection sat at the most-steps corner of its grid). Both are confirmed on 20 NEW sealed seeds against the unchanged candidate and R6 baselines. Labelled post hoc everywhere; the registered R7 verdicts are unchanged.
- D-R7-DEV-2 (declared at registration): the learner child's PYTHONPATH is src + experiments/R6-PLAN/learners + experiments/R7-PLAN/learners (r6lb.py and r7lb.py; both sha256-pinned in dependencies, checked by drive7.py before every cell); isolation otherwise unchanged (as R6's D-R6-DEV-2).
