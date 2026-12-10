# R7-CONF-EB4 (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `f2a3f3596da8df775eca76b6dfc42068b3887ebc71a87904776ff9157cca63e7`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** Round-7 E-B4 follow-up on E-B4 calib: does mech-layout's residual advantage over the layout-given baselines replicate, and does it come from cue-routed per-mechanism (versioned) statistics, from the mechanism learner's archive-backed refits, or from more optimisation?

**Hypothesis.** [HYP] frozen predictions (reviews/R7/PREDICTIONS.json): P-R7-C1: cand-mech-layout - 2M-replayL: advantage (point forecast +0.028); replication of R6's +0.028 [0.016, 0.040] on 20 new seeds; P-R7-C2: cand-mech-layout - 2M-knnL: advantage (point forecast +0.037); P-R7-C3: cand-mech-layout - 2M-derppL: advantage (point forecast +0.045); P-R7-C4: cand-mech-layout - 2M-replayLx: tie (point forecast +0.015); more optimisation for the layout-given replay closes about half the gap; P-R7-C5: 2M-routeL - 2M-pooledL: advantage (point forecast +0.950); separate statistics per cue-discovered route are what makes exact ridge work on E-B4; P-R7-C6: 2M-routeL - cand-mech-layout: advantage (point forecast +0.020); cue-routed exact ridge reaches the mechanism learner without change detection, versions from outcomes, merges or an archive (dev-seed-7 probe: +0.033 at tau 0.8); P-R7-C7: 2M-routeL - 2M-replayL: advantage (point forecast +0.050); P-R7-C8: diag-mech-norefit - cand-mech-layout: tie-equivalent (point forecast +0.000); the archive-backed refits (parent-set backfill, re-split, merge rounds) do not matter on E-B4; P-R7-C9: 2M-replayLx - 2M-replayL: tie (point forecast +0.010); P-R7-C10: 2M-derppL - 2M-replayL: tie (point forecast -0.015); P-R7-C11: cand-mech-layout - 2M-replay: advantage (point forecast +0.200); replication of R6's +0.202; P-R7-C12: mech-layout max measured bytes <= 2 MiB in all 20 seeds; P-R7-C13: routeL max measured bytes <= 2 MiB in all 20 seeds

**Refutation criterion.** Each prediction is judged by the registered verdict rule (PLAN.md §5): paired difference a - b over the sealed seeds, 95% t-interval [lo, hi]: advantage iff lo > 0; reversed iff hi < 0; tie-equivalent iff -0.02 <= lo and hi <= 0.02; else tie-inconclusive ('tie' predictions match either tie subtype). A predicted category that differs from the observed one refutes the prediction.

**Git commit at registration.** `16b25a134b9b70c4b8fd6038aec16894d116549f`

**Architecture configuration.**
```json
{
 "arms": {
  "2M-derppL": {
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
   "group": "layout-given",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   },
   "tuned_from": {
    "arm": "calib/derppL",
    "path": "results/R7-EB4/tuning/EB4X/SELECTION.json"
   }
  },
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
  "2M-pooledL": {
   "budget_bytes": 2097152,
   "factory": "r7lb:build",
   "fixed_kwargs": {
    "arm": "pooledL",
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
    "path": "results/R7-EB4/tuning/EB4X/SELECTION.json"
   }
  },
  "2M-replay": {
   "budget_bytes": 2097152,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "replay",
    "budget": 17796,
    "hidden": [
     128,
     128
    ]
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   },
   "tuned_from": {
    "arm": "calib/replay",
    "path": "results/R5/tuning/EB4/SELECTION.json"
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
  "2M-replayLx": {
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
    "arm": "calib/replayLx",
    "path": "results/R7-EB4/tuning/EB4X/SELECTION.json"
   }
  },
  "2M-routeL": {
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
    "path": "results/R7-EB4/tuning/EB4X/SELECTION.json"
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
  },
  "diag-mech-norefit": {
   "budget_flag_bytes": 2097152,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "mech",
    "merge_every": 1000000000,
    "resplit": false,
    "struct": false,
    "x_layout": "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
   },
   "group": "diagnostic",
   "tuned_from": {
    "arm": "calib/mech-layout",
    "path": "results/R5/tuning/EB4/SELECTION.json"
   }
  }
 },
 "budgets_bytes": [
  2097152
 ],
 "byte_rule": "sized baselines: clr.baselines.sizing (R5 rule); replayL / replayLx / knnL: experiments/R6-PLAN/r6sizing.py; derppL / routeL: experiments/R7-PLAN/r7sizing.py; pooledL = routeL's width; budget enforced as a flag by the evaluator at every row",
 "family_variant": "E-B4 calib {} (x_layout '[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]')",
 "frozen_predictions": [
  "P-R7-C1",
  "P-R7-C2",
  "P-R7-C3",
  "P-R7-C4",
  "P-R7-C5",
  "P-R7-C6",
  "P-R7-C7",
  "P-R7-C8",
  "P-R7-C9",
  "P-R7-C10",
  "P-R7-C11",
  "P-R7-C12",
  "P-R7-C13"
 ],
 "frozen_predictions_source": "reviews/R7/PREDICTIONS.json (sha256 in dependencies.r7_predictions_sha256)",
 "hyperparameters": "replay: results/R5/tuning/EB4/SELECTION.json; replayL / knnL: results/R6-CONFIRM/tuning/EB4L/SELECTION.json; derppL / replayLx / routeL (and pooledL): results/R7-EB4/tuning/EB4X/SELECTION.json (R7-TUNE-EB4X, D-R7-DEV-1); mech-layout: results/R5/tuning/EB4/SELECTION.json (R5 cell copied)",
 "level3_thresholds": {
  "L3_mean": 0.005,
  "L3_worst": 0.02,
  "acquired_frac": 0.5,
  "plasticity_ratio": 0.95
 },
 "pairing": "sealed_seed_scope paired, sealed_namespace R7-EB4-CALIB: every cell with sealed index k runs on the same episode; namespace disjoint from every R5 / R6 namespace (new HMAC inputs)",
 "primary_score": "final_mean (C.final_mean over learned capabilities, sealed split)",
 "verdict_rule": "reviews/R7/PLAN.md \u00a75 (paired 95% t-interval over the sealed seeds; equivalence margin 0.02; Holm across the primary predictions as an extra column)"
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
 "cells": 180,
 "est_cpu_hours": 1.5,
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
- results/R7-CONF-EB4/<config>__<seed>/ (R.npz, items.npz, metrics.json, checks.json, curves.json, resources.json, env.json, cell.json, r7_env.json, DONE.json | FAILED.json)
- results/R7-CONF-EB4/SUMMARY.md
- reviews/R7/REPORT.md (generated)

**Status at registration.** registered

**Deviations.** 
- D-R7-DEV-1 (declared at registration): the NEW arms derppL, replayLx and routeL are tuned on dev seeds 1000 and 1001 (E-B4 calib) with exactly 8 configurations each (R5-DEC-1) at 2 MiB: derppL on the R5 DER++ grid (clr.baselines.grids GRIDS['derpp']); replayLx = replayL with MORE optimisation (steps_per_batch 8 / 16 x lr 1e-3 / 3e-3 x replay_batch 64 / 128; R6's replayL selection sat at the most-steps corner of its grid); routeL on tau (0.5, 0.8, 1.1, 1.4) x RF scale (0.5, 1.0), lam 1.0 (R5's ridge and R6's ridgeL selections on E-B4 both chose lam 1.0). pooledL is NOT tuned: it is routeL's selected configuration with routing switched off and routeL's width (the routing ablation). replay / replayL / knnL / mech-layout reuse their R5 / R6 selections. The calib selections are reused unchanged on hard_cue and on the long stream (every arm alike). No tuning on sealed seeds.
- D-R7-DEV-2 (declared at registration): the learner child's PYTHONPATH is src + experiments/R6-PLAN/learners + experiments/R7-PLAN/learners (r6lb.py and r7lb.py; both sha256-pinned in dependencies, checked by drive7.py before every cell); isolation otherwise unchanged (as R6's D-R6-DEV-2).
- D-R7-DEV-5 (declared at registration): every arm runs once per seed at the stated budget only (calib and hard_cue: 2 MiB; R6 showed the buffer baselines' outputs are identical at 1 and 2 MiB on calib). fresh / joint references and the R5 / R6 controls are not rerun.
- D-R7-DEV-4 (declared at registration): diag-mech-norefit is a DIAGNOSTIC variant of the candidate built from existing MechConfig knobs only (struct=False, resplit=False, merge_every=1e9: no parent-set backfill, no re-split test, no periodic merge rounds), i.e. the archive-backed refits switched off; the archive itself is still stored and still used by the online window and the context association. A full archive ablation would need a change to src/clr/mech by its implementer and is not run.
