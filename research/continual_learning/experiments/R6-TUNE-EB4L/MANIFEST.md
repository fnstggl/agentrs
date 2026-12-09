# R6-TUNE-EB4L (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `b60168b73295e7b34daf9ca6d0073dbc276cdd6ff5ca9538169028aa72cfed04`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** R6 tuning (dev seed only) of the layout-given baselines ['ridgeL', 'replayL', 'knnL'] on E-B4 calib (x_layout '[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]') at 1 MiB, for the R6 confirmation manifest R6-CONF-EB4.

**Hypothesis.** [HYP] none (tuning): selection by the declared rule; the configurations are not compared as results.

**Refutation criterion.** not applicable (tuning only; the selection rule is fixed above).

**Git commit at registration.** `f96dab50b608282d20610b4bfeb94b4fa5956aaa`

**Architecture configuration.**
```json
{
 "arms": {
  "calib/knnL": {
   "budget_bytes": 1048576,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "knnL",
    "capacity": 32548,
    "x_layout": "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
   },
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "calib/replayL": {
   "budget_bytes": 1048576,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "replayL",
    "budget": 7895,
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
  "calib/ridgeL": {
   "budget_bytes": 1048576,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "ridgeL",
    "width": 71,
    "x_layout": "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
   },
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  }
 },
 "byte_rule": "experiments/R6-PLAN/r6sizing.py (same rule as clr.baselines.sizing) at 1 MiB",
 "grid_source": "clr.baselines.grids: ridgeL <- GRIDS['ridge'], replayL <- GRIDS['replay'], knnL <- GRIDS['knn'] (exactly 8 each, R5-DEC-1)",
 "grids": {
  "knnL": [
   {
    "k": 1
   },
   {
    "k": 2
   },
   {
    "k": 3
   },
   {
    "k": 5
   },
   {
    "k": 7
   },
   {
    "k": 10
   },
   {
    "k": 15
   },
   {
    "k": 20
   }
  ],
  "replayL": [
   {
    "lr": 0.001,
    "replay_batch": 0,
    "steps_per_batch": 1
   },
   {
    "lr": 0.001,
    "replay_batch": 64,
    "steps_per_batch": 1
   },
   {
    "lr": 0.001,
    "replay_batch": 0,
    "steps_per_batch": 4
   },
   {
    "lr": 0.001,
    "replay_batch": 64,
    "steps_per_batch": 4
   },
   {
    "lr": 0.003,
    "replay_batch": 0,
    "steps_per_batch": 1
   },
   {
    "lr": 0.003,
    "replay_batch": 64,
    "steps_per_batch": 1
   },
   {
    "lr": 0.003,
    "replay_batch": 0,
    "steps_per_batch": 4
   },
   {
    "lr": 0.003,
    "replay_batch": 64,
    "steps_per_batch": 4
   }
  ],
  "ridgeL": [
   {
    "lam": 0.001,
    "scale": 1.0
   },
   {
    "lam": 0.001,
    "scale": 0.5
   },
   {
    "lam": 0.1,
    "scale": 1.0
   },
   {
    "lam": 0.1,
    "scale": 0.5
   },
   {
    "lam": 1.0,
    "scale": 1.0
   },
   {
    "lam": 1.0,
    "scale": 0.5
   },
   {
    "lam": 10.0,
    "scale": 1.0
   },
   {
    "lam": 10.0,
    "scale": 0.5
   }
  ]
 },
 "role": "tuning only (dev seeds); never reported as a result",
 "selection_rule": "per (variant, arm): argmax over the 8 configurations of the mean C.final_mean over dev seeds [1000] (failed = -inf; ties lowest index); written once by experiments/R6-PLAN/r6select.py to results/R6-CONFIRM/tuning/EB4L/SELECTION.json"
}
```

**Environment configuration.**
```json
{
 "cpus": "48,49,50,51 (R6-CONFIRM lane after Round-5 workers exited)",
 "evaluator": "clr.evalx v1.4 (process-separated learner, uid isolation when root), driven by experiments/R6-PLAN/drive6.py (runner.run_one per cell)",
 "generator": "clr.bench (BENCH, VERSION 1 of every family)",
 "learner_child_pythonpath": "src + experiments/R6-PLAN/learners (D-R6-DEV-2)",
 "learner_pycache": "read-only prefix /tmp/clr-pycache-r6 (CHANGELOG v1.4 item 8), results unaffected",
 "threads": 1
}
```

**Seeds.**
```json
{
 "dev": [
  1000
 ],
 "sealed": 0
}
```

**Resource budget.**
```json
{
 "cells": 24,
 "est_cpu_hours": 0.2,
 "max_parallel_processes": 4,
 "per_cell_timeout_s": 3600
}
```

**Dependencies.**
```json
{
 "evalx_digest_at_generation": "d282a925d05c22268e72f3d0a3020c709ff9b7453e53ba51398c2bb7b9992908",
 "numpy/scipy/torch": "/workspace/venvs/clr (torch 2.14.1+cpu)",
 "python": "3.12",
 "r5_selections_sha256": {
  "results/R5/tuning/EB3-IMPLB/SELECTION.json": "91b7de8b12a33aedd800258c5443edeb1124156932e35994a872ed9476cd01fc",
  "results/R5/tuning/EB3/SELECTION.json": "d73ee34e2b693a8a3ee22b4ec1b1a34aa50619cb9eaa121ba76e0470d951de2a",
  "results/R5/tuning/EB4/SELECTION.json": "2a1c101371ada8d2a30ce45a082cdcf11ffdaac2189413c0f5eb2dc4f8ddbff7",
  "results/R5/tuning/EB6/SELECTION.json": "802f0336f888d63c347ca9d99566baf90fba5bd56f0791f9b80c122a3915d198",
  "results/R5/tuning/EB7-IMPLB/SELECTION.json": "7cb15056c41853d56648cf283566e27730b4dd0e7dca25acbfd783508dc99f85",
  "results/R5/tuning/EB7/SELECTION.json": "6b1ef0d98d0b9758fffcfc630a135519535e2c7eaa70417219602025024a103d"
 },
 "r6_learner_sha256": "6f9dbe28eddaefe09da6f8efa4c7761cd87b88dd07d94f381a7ea755ec1a8f7a",
 "r6_predictions_sha256": "95aff634b8ac13790f82c85367a693d6e7f81b23aea4a0f925a473f2ee324563"
}
```

**Training command.** `CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r6 PYTHONPATH=src taskset -c <cpu> python experiments/R6-PLAN/drive6.py work --worker <k> $(cat experiments/R6-PLAN/ORDER.txt)`

**Evaluation command.** `the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R6/make_report6.py`

**Expected outputs.**
- results/R6-TUNE-EB4L/<config>__<seed>/ (R.npz, items.npz, metrics.json, checks.json, curves.json, resources.json, env.json, cell.json, r6_env.json, DONE.json | FAILED.json)
- results/R6-TUNE-EB4L/SUMMARY.md
- reviews/R6/REPORT.md (generated)

**Status at registration.** registered

**Deviations.** 
- D-R6-DEV-1 (declared at registration): the NEW layout-given baselines (ridgeL, replayL, knnL; no R5 tuning exists for them) are tuned on dev seed 1000 with exactly 8 configurations each (R5-DEC-1), on the grid axes of their unstructured counterparts (ridge: lam x scale; replay: lr x steps x replay_batch; knn: k), at 1 MiB; the selection is reused at every budget with size knobs rescaled by the byte rule (as R5 did for E-B12). Every other arm reuses its R5 selection (tuned_from); no tuning on sealed seeds.
- D-R6-DEV-2 (declared at registration): the learner child's PYTHONPATH is src + experiments/R6-PLAN/learners (only r6lb.py; sha256 pinned in dependencies.r6_learner_sha256, checked by drive6.py before every cell) because R6 may not write src/; isolation otherwise unchanged.
