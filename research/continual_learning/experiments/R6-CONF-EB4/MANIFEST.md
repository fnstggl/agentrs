# R6-CONF-EB4 (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `05dcd81ec9484b0635f0fe9f1219d506a76988ffeebd6b52dc4496fbae5c3765`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** Round-6 confirmation on E-B4 calib: does each R5 candidate advantage or tie survive 10 fresh paired sealed seeds and baselines given the candidate's measured byte budget (1M, 2M) and schema-matched baselines given the same declared x_layout?

**Hypothesis.** [HYP] frozen predictions (reviews/R6/PREDICTIONS.json): P-R6-EB4-1: mech-layout - replay@1M: advantage (point forecast +0.150); P-R6-EB4-2: mech-layout - replay@2M: advantage (point forecast +0.150); replay's buffer already exceeds the 2,560-row stream at 1 MiB, so 2 MiB adds nothing it can use; P-R6-EB4-3: mech-layout - best_sized@2M: advantage (point forecast +0.150); P-R6-EB4-4: mech-layout max bytes <= 2 MiB in all 10 seeds; P-R6-EB4-5: mech-layout - replayL@2M: tie (point forecast +0.010); F2: the schema-matched replay closes most of the gap (the gain is the declared layout, not the operator); P-R6-EB4-6: mech-layout - best_schema@2M: tie (point forecast -0.010); P-R6-EB4-7: replayL - replay@1M: advantage (point forecast +0.120); the layout alone is worth >= 0.10 to the same replay learner

**Refutation criterion.** Each prediction is judged by the registered verdict rule (PLAN.md §5): paired difference candidate - comparator over the 10 sealed seeds, 95% t-interval [lo, hi]: advantage iff lo > 0; reversed iff hi < 0; tie-equivalent iff -0.02 <= lo and hi <= 0.02; else tie-inconclusive. A predicted category that differs from the observed one refutes the prediction.

**Git commit at registration.** `f96dab50b608282d20610b4bfeb94b4fa5956aaa`

**Architecture configuration.**
```json
{
 "arms": {
  "1M/derpp": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "derpp",
    "budget": 6931,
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
    "arm": "calib/derpp",
    "path": "results/R5/tuning/EB4/SELECTION.json"
   }
  },
  "1M/knn": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "knn",
    "capacity": 10867
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   },
   "tuned_from": {
    "arm": "calib/knn",
    "path": "results/R5/tuning/EB4/SELECTION.json"
   }
  },
  "1M/knnL": {
   "budget_bytes": 1048576,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "knnL",
    "capacity": 32548,
    "x_layout": "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
   },
   "group": "schema-matched baseline",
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
  "1M/replay": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "replay",
    "budget": 7733,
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
  "1M/replayL": {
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
   "group": "schema-matched baseline",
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
  "1M/ridge": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge",
    "width": 359
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   },
   "tuned_from": {
    "arm": "calib/ridge",
    "path": "results/R5/tuning/EB4/SELECTION.json"
   }
  },
  "1M/ridgeL": {
   "budget_bytes": 1048576,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "ridgeL",
    "width": 71,
    "x_layout": "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
   },
   "group": "schema-matched baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   },
   "tuned_from": {
    "arm": "calib/ridgeL",
    "path": "results/R6-CONFIRM/tuning/EB4L/SELECTION.json"
   }
  },
  "1M/ridge_disc": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge_disc",
    "width": 359
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   },
   "tuned_from": {
    "arm": "calib/ridge_disc",
    "path": "results/R5/tuning/EB4/SELECTION.json"
   }
  },
  "2M/derpp": {
   "budget_bytes": 2097152,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "derpp",
    "budget": 15949,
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
    "arm": "calib/derpp",
    "path": "results/R5/tuning/EB4/SELECTION.json"
   }
  },
  "2M/knn": {
   "budget_bytes": 2097152,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "knn",
    "capacity": 21737
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   },
   "tuned_from": {
    "arm": "calib/knn",
    "path": "results/R5/tuning/EB4/SELECTION.json"
   }
  },
  "2M/knnL": {
   "budget_bytes": 2097152,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "knnL",
    "capacity": 65107,
    "x_layout": "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
   },
   "group": "schema-matched baseline",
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
  "2M/replay": {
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
  "2M/replayL": {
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
   "group": "schema-matched baseline",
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
  "2M/ridge": {
   "budget_bytes": 2097152,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge",
    "width": 508
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   },
   "tuned_from": {
    "arm": "calib/ridge",
    "path": "results/R5/tuning/EB4/SELECTION.json"
   }
  },
  "2M/ridgeL": {
   "budget_bytes": 2097152,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "ridgeL",
    "width": 101,
    "x_layout": "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
   },
   "group": "schema-matched baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   },
   "tuned_from": {
    "arm": "calib/ridgeL",
    "path": "results/R6-CONFIRM/tuning/EB4L/SELECTION.json"
   }
  },
  "2M/ridge_disc": {
   "budget_bytes": 2097152,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge_disc",
    "width": 508
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   },
   "tuned_from": {
    "arm": "calib/ridge_disc",
    "path": "results/R5/tuning/EB4/SELECTION.json"
   }
  },
  "cand/mech-layout": {
   "budget_flag_bytes": 2097152,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "mech",
    "x_layout": "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
   },
   "group": "candidate",
   "matched_budget_bytes": 2097152,
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   },
   "r5_max_bytes_KiB": 1587,
   "r5_source": "R5-SCREEN-EB4/calib-mech-layout",
   "tuned_from": {
    "arm": "calib/mech-layout",
    "path": "results/R5/tuning/EB4/SELECTION.json"
   }
  }
 },
 "budgets_bytes": [
  1048576,
  2097152
 ],
 "byte_rule": "sized baselines: clr.baselines.sizing.size_for_budget (R5 rule, unchanged); layout-given: experiments/R6-PLAN/r6sizing.py (same rule); budget enforced as a flag by the evaluator at every row",
 "family_variant": "E-B4 calib {} (x_layout '[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]')",
 "frozen_predictions": [
  "P-R6-EB4-1",
  "P-R6-EB4-2",
  "P-R6-EB4-3",
  "P-R6-EB4-4",
  "P-R6-EB4-5",
  "P-R6-EB4-6",
  "P-R6-EB4-7"
 ],
 "frozen_predictions_source": "reviews/R6/PREDICTIONS.json (sha256 in dependencies.r6_predictions_sha256)",
 "hyperparameters": "R5 selections (tuned_from, sha256 in dependencies); layout-given arms: results/R6-CONFIRM/tuning/EB4L/SELECTION.json (R6-TUNE-EB4L, D-R6-DEV-1)",
 "level3_columns": "registered (trend >= 0) and R5-DEC-8 post hoc (trend >= -0.005)",
 "level3_thresholds": {
  "L3_mean": 0.005,
  "L3_worst": 0.02,
  "acquired_frac": 0.5,
  "plasticity_ratio": 0.95
 },
 "matched_budget_rule": "candidate's R5 max measured bytes (famx bytes_max, max over the 5 R5 sealed seeds) rounded up to the next of {2, 4, 8, 16} MiB; candidates below 1 MiB: see D-R6-DEV-3",
 "matched_budgets": {
  "mech-layout": {
   "matched_bytes": 2097152,
   "r5_max_KiB": 1587
  }
 },
 "pairing": "sealed_seed_scope paired, sealed_namespace R6-CONFIRM-EB4: every cell with sealed index k runs on the same episode; namespace disjoint from every R5 namespace (new HMAC inputs)",
 "primary_comparator": "replay",
 "primary_schema_matched_comparator": "replayL",
 "primary_score": "final_mean (C.final_mean)",
 "secondary_comparators": "best sized baseline at each budget (max mean primary score among replay, derpp, ridge, ridge_disc, knn within budget in every seed; selected on the sealed results, i.e. conservative for the candidate); best schema-matched baseline at each budget",
 "verdict_rule": "reviews/R6/PLAN.md \u00a75 (paired t-interval 95% over the 10 sealed seeds; equivalence margin 0.02; Holm across the registered primary comparisons)"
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
 "dev": [],
 "sealed": 10
}
```

**Resource budget.**
```json
{
 "cells": 170,
 "est_cpu_hours": 2.83,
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
- results/R6-CONF-EB4/<config>__<seed>/ (R.npz, items.npz, metrics.json, checks.json, curves.json, resources.json, env.json, cell.json, r6_env.json, DONE.json | FAILED.json)
- results/R6-CONF-EB4/SUMMARY.md
- reviews/R6/REPORT.md (generated)

**Status at registration.** registered

**Deviations.** 
- D-R6-DEV-1 (declared at registration): the NEW layout-given baselines (ridgeL, replayL, knnL; no R5 tuning exists for them) are tuned on dev seed 1000 with exactly 8 configurations each (R5-DEC-1), on the grid axes of their unstructured counterparts (ridge: lam x scale; replay: lr x steps x replay_batch; knn: k), at 1 MiB; the selection is reused at every budget with size knobs rescaled by the byte rule (as R5 did for E-B12). Every other arm reuses its R5 selection (tuned_from); no tuning on sealed seeds.
- D-R6-DEV-2 (declared at registration): the learner child's PYTHONPATH is src + experiments/R6-PLAN/learners (only r6lb.py; sha256 pinned in dependencies.r6_learner_sha256, checked by drive6.py before every cell) because R6 may not write src/; isolation otherwise unchanged.
- D-R6-DEV-3 (declared at registration): where a candidate's R5 max bytes are below 1 MiB (E-B7 certgate 84 KiB, crisp-posthoc100 374 KiB; E-B6 rexc 626 KiB) the brief's {2,4,8,16} MiB rule only enlarges the baselines; R6 runs that literal budget (E-B7: 2 MiB) AND candidate-matched budgets = next power of two in KiB above the R5 max (E-B7: 128 KiB, 512 KiB; E-B6 rexc: 1 MiB, plus rexc with budget_bytes = 4 MiB next to the 4 MiB baselines).
- D-R6-DEV-4 (declared at registration): unsized candidates (mech-layout, VCEN, CRISP, certgate) run once per seed with the evaluator's budget flag at their matched budget; within-budget at any other budget is read from the same measured quantity (max serialised state bytes, famx bytes_max) in the report.
- D-R6-DEV-5 (declared at registration): references fresh / joint and the controls (E-B3 nodesc, E-B4 nocue, E-B7 overlap) are not rerun: the confirmation targets the main-variant comparisons; the evaluator's per-arm fresh reference (Level-3 plasticity check) stays on exactly as in R5.
