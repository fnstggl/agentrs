# R7-TUNE-EB4X (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `4239a0b3cd4b8c553f98faf6ab93354ab95e153ccfd47a285a12ca98736ff145`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** R7 tuning (dev seeds only) of the new E-B4 arms derppL, replayLx, routeL (E-B4 calib, x_layout '[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]') at 2 MiB, for R7-CONF-EB4 / -EB4H / -EB4LONG.

**Hypothesis.** [HYP] none (tuning): selection by the declared rule.

**Refutation criterion.** not applicable (tuning only; the selection rule is fixed above).

**Git commit at registration.** `16b25a134b9b70c4b8fd6038aec16894d116549f`

**Architecture configuration.**
```json
{
 "arms": {
  "calib/derppL": {
   "budget_bytes": 2097152,
   "factory": "r7lb:build",
   "fixed_kwargs": {
    "arm": "derppL",
    "budget": 16094,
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
  "calib/replayLx": {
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
 "byte_rule": "experiments/R6-PLAN/r6sizing.py (replayLx) and experiments/R7-PLAN/r7sizing.py (derppL, routeL), the R5 rule, at 2 MiB",
 "grid_source": "derppL <- clr.baselines.grids GRIDS['derpp']; replayLx, routeL: D-R7-DEV-1",
 "grids": {
  "derppL": [
   {
    "alpha": 0.1,
    "beta": 0.5,
    "lr": 0.001,
    "steps_per_batch": 1
   },
   {
    "alpha": 0.1,
    "beta": 0.5,
    "lr": 0.001,
    "steps_per_batch": 4
   },
   {
    "alpha": 0.3,
    "beta": 1.0,
    "lr": 0.001,
    "steps_per_batch": 1
   },
   {
    "alpha": 0.3,
    "beta": 1.0,
    "lr": 0.001,
    "steps_per_batch": 4
   },
   {
    "alpha": 0.1,
    "beta": 0.5,
    "lr": 0.003,
    "steps_per_batch": 1
   },
   {
    "alpha": 0.1,
    "beta": 0.5,
    "lr": 0.003,
    "steps_per_batch": 4
   },
   {
    "alpha": 0.3,
    "beta": 1.0,
    "lr": 0.003,
    "steps_per_batch": 1
   },
   {
    "alpha": 0.3,
    "beta": 1.0,
    "lr": 0.003,
    "steps_per_batch": 4
   }
  ],
  "replayLx": [
   {
    "lr": 0.001,
    "replay_batch": 64,
    "steps_per_batch": 8
   },
   {
    "lr": 0.001,
    "replay_batch": 128,
    "steps_per_batch": 8
   },
   {
    "lr": 0.003,
    "replay_batch": 64,
    "steps_per_batch": 8
   },
   {
    "lr": 0.003,
    "replay_batch": 128,
    "steps_per_batch": 8
   },
   {
    "lr": 0.001,
    "replay_batch": 64,
    "steps_per_batch": 16
   },
   {
    "lr": 0.001,
    "replay_batch": 128,
    "steps_per_batch": 16
   },
   {
    "lr": 0.003,
    "replay_batch": 64,
    "steps_per_batch": 16
   },
   {
    "lr": 0.003,
    "replay_batch": 128,
    "steps_per_batch": 16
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
 "role": "tuning only (dev seeds); never reported as a result",
 "selection_rule": "per arm: argmax over the 8 configurations of the mean C.final_mean over dev seeds [1000, 1001] (failed = -inf; ties lowest index); written once by experiments/R7-PLAN/r7select.py to results/R7-EB4/tuning/EB4X/SELECTION.json"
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
  1000,
  1001
 ],
 "sealed": 0
}
```

**Resource budget.**
```json
{
 "cells": 48,
 "est_cpu_hours": 0.27,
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
 "r7_predictions_sha256": "e6166027ab686ad15923f2b7630540b61050626bec95633a44bd1cc8cc088d4b",
 "selections_sha256": {
  "results/R5/tuning/EB4/SELECTION.json": "2a1c101371ada8d2a30ce45a082cdcf11ffdaac2189413c0f5eb2dc4f8ddbff7",
  "results/R6-CONFIRM/tuning/EB4L/SELECTION.json": "832e74f6bedf33e1d76098be2d9e342cf9b583115847564c5ebfb8804de1b416"
 }
}
```

**Training command.** `CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r7 PYTHONPATH=src taskset -c <cpu> python experiments/R7-PLAN/drive7.py work --worker <k> $(cat experiments/R7-PLAN/ORDER.txt)`

**Evaluation command.** `the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R7/make_report7.py`

**Expected outputs.**
- results/R7-TUNE-EB4X/<config>__<seed>/ (R.npz, items.npz, metrics.json, checks.json, curves.json, resources.json, env.json, cell.json, r7_env.json, DONE.json | FAILED.json)
- results/R7-TUNE-EB4X/SUMMARY.md
- reviews/R7/REPORT.md (generated)

**Status at registration.** registered

**Deviations.** 
- D-R7-DEV-1 (declared at registration): the NEW arms derppL, replayLx and routeL are tuned on dev seeds 1000 and 1001 (E-B4 calib) with exactly 8 configurations each (R5-DEC-1) at 2 MiB: derppL on the R5 DER++ grid (clr.baselines.grids GRIDS['derpp']); replayLx = replayL with MORE optimisation (steps_per_batch 8 / 16 x lr 1e-3 / 3e-3 x replay_batch 64 / 128; R6's replayL selection sat at the most-steps corner of its grid); routeL on tau (0.5, 0.8, 1.1, 1.4) x RF scale (0.5, 1.0), lam 1.0 (R5's ridge and R6's ridgeL selections on E-B4 both chose lam 1.0). pooledL is NOT tuned: it is routeL's selected configuration with routing switched off and routeL's width (the routing ablation). replay / replayL / knnL / mech-layout reuse their R5 / R6 selections. The calib selections are reused unchanged on hard_cue and on the long stream (every arm alike). No tuning on sealed seeds.
- D-R7-DEV-2 (declared at registration): the learner child's PYTHONPATH is src + experiments/R6-PLAN/learners + experiments/R7-PLAN/learners (r6lb.py and r7lb.py; both sha256-pinned in dependencies, checked by drive7.py before every cell); isolation otherwise unchanged (as R6's D-R6-DEV-2).
