# R6-CONF-EB3 (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `686074870e0c72a29c579394a1a3d29a0d5a76ca724568dd4b8afc19d82902d7`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** Round-6 confirmation on E-B3 calib: does each R5 candidate advantage or tie survive 10 fresh paired sealed seeds and baselines given the candidate's measured byte budget (1M, 4M, 8M, 16M) and schema-matched baselines given the same declared x_layout?

**Hypothesis.** [HYP] frozen predictions (reviews/R6/PREDICTIONS.json): P-R6-EB3-1: crisp-design-schema - ridge@1M: advantage (point forecast +0.090); P-R6-EB3-2: crisp-posthoc100-schema - ridge@1M: advantage (point forecast +0.090); P-R6-EB3-3: crisp-design-schema - ridge@4M: advantage (point forecast +0.080); P-R6-EB3-4: crisp-posthoc100-schema - ridge@4M: advantage (point forecast +0.080); P-R6-EB3-5: crisp-design-schema - ridgeL@4M: tie (point forecast +0.020); ridgeL at 4 MiB (D ~ 102, F ~ 721) has about the function class of CRISP's global tensor block; P-R6-EB3-6: crisp-posthoc100-schema - ridgeL@4M: tie (point forecast +0.020); P-R6-EB3-7: v0p_schema - ridge@8M: advantage (point forecast +0.050); P-R6-EB3-8: v0p_schema - ridgeL@8M: tie (point forecast -0.010); P-R6-EB3-9: v1 - ridge@1M: advantage (point forecast +0.050); P-R6-EB3-10: v1 - ridge@16M: tie (point forecast +0.030); P-R6-EB3-11: ridgeL - ridge@1M: advantage (point forecast +0.050); the declared descriptor block is worth >= 0.04 to exact ridge; P-R6-EB3-12: every E-B3 candidate stays within its matched budget (4 / 4 / 8 / 16 MiB) in all 10 seeds

**Refutation criterion.** Each prediction is judged by the registered verdict rule (PLAN.md §5): paired difference candidate - comparator over the 10 sealed seeds, 95% t-interval [lo, hi]: advantage iff lo > 0; reversed iff hi < 0; tie-equivalent iff -0.02 <= lo and hi <= 0.02; else tie-inconclusive. A predicted category that differs from the observed one refutes the prediction.

**Git commit at registration.** `f96dab50b608282d20610b4bfeb94b4fa5956aaa`

**Architecture configuration.**
```json
{
 "arms": {
  "16M/derpp": {
   "budget_bytes": 16777216,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "derpp",
    "budget": 257955,
    "hidden": [
     128,
     128
    ]
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/derpp",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "16M/knn": {
   "budget_bytes": 16777216,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "knn",
    "capacity": 348590
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/knn",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "16M/replay": {
   "budget_bytes": 16777216,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "replay",
    "budget": 293525,
    "hidden": [
     128,
     128
    ]
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/replay",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "16M/replayL": {
   "budget_bytes": 16777216,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "replayL",
    "budget": 294806,
    "hidden": [
     128,
     128
    ],
    "x_layout": "[x(4), e(6)]"
   },
   "group": "schema-matched baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/replayL",
    "path": "results/R6-CONFIRM/tuning/EB3L/SELECTION.json"
   }
  },
  "16M/ridge": {
   "budget_bytes": 16777216,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge",
    "width": 1444
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/ridge",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "16M/ridgeL": {
   "budget_bytes": 16777216,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "ridgeL",
    "width": 205,
    "x_layout": "[x(4), e(6)]"
   },
   "group": "schema-matched baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/ridgeL",
    "path": "results/R6-CONFIRM/tuning/EB3L/SELECTION.json"
   }
  },
  "16M/ridge_disc": {
   "budget_bytes": 16777216,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge_disc",
    "width": 1444
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/ridge_disc",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "1M/derpp": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "derpp",
    "budget": 12846,
    "hidden": [
     128,
     128
    ]
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/derpp",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "1M/knn": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "knn",
    "capacity": 21781
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/knn",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "1M/replay": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "replay",
    "budget": 14692,
    "hidden": [
     128,
     128
    ]
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/replay",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "1M/replayL": {
   "budget_bytes": 1048576,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "replayL",
    "budget": 14499,
    "hidden": [
     128,
     128
    ],
    "x_layout": "[x(4), e(6)]"
   },
   "group": "schema-matched baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/replayL",
    "path": "results/R6-CONFIRM/tuning/EB3L/SELECTION.json"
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
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/ridge",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "1M/ridgeL": {
   "budget_bytes": 1048576,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "ridgeL",
    "width": 50,
    "x_layout": "[x(4), e(6)]"
   },
   "group": "schema-matched baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/ridgeL",
    "path": "results/R6-CONFIRM/tuning/EB3L/SELECTION.json"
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
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/ridge_disc",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "4M/derpp": {
   "budget_bytes": 4194304,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "derpp",
    "budget": 61868,
    "hidden": [
     128,
     128
    ]
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/derpp",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "4M/knn": {
   "budget_bytes": 4194304,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "knn",
    "capacity": 87143
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/knn",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "4M/replay": {
   "budget_bytes": 4194304,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "replay",
    "budget": 70753,
    "hidden": [
     128,
     128
    ]
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/replay",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "4M/replayL": {
   "budget_bytes": 4194304,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "replayL",
    "budget": 70560,
    "hidden": [
     128,
     128
    ],
    "x_layout": "[x(4), e(6)]"
   },
   "group": "schema-matched baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/replayL",
    "path": "results/R6-CONFIRM/tuning/EB3L/SELECTION.json"
   }
  },
  "4M/ridge": {
   "budget_bytes": 4194304,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge",
    "width": 721
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/ridge",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "4M/ridgeL": {
   "budget_bytes": 4194304,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "ridgeL",
    "width": 102,
    "x_layout": "[x(4), e(6)]"
   },
   "group": "schema-matched baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/ridgeL",
    "path": "results/R6-CONFIRM/tuning/EB3L/SELECTION.json"
   }
  },
  "4M/ridge_disc": {
   "budget_bytes": 4194304,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge_disc",
    "width": 721
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/ridge_disc",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "8M/derpp": {
   "budget_bytes": 8388608,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "derpp",
    "budget": 127231,
    "hidden": [
     128,
     128
    ]
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/derpp",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "8M/knn": {
   "budget_bytes": 8388608,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "knn",
    "capacity": 174292
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/knn",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "8M/replay": {
   "budget_bytes": 8388608,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "replay",
    "budget": 144775,
    "hidden": [
     128,
     128
    ]
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/replay",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "8M/replayL": {
   "budget_bytes": 8388608,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "replayL",
    "budget": 145309,
    "hidden": [
     128,
     128
    ],
    "x_layout": "[x(4), e(6)]"
   },
   "group": "schema-matched baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/replayL",
    "path": "results/R6-CONFIRM/tuning/EB3L/SELECTION.json"
   }
  },
  "8M/ridge": {
   "budget_bytes": 8388608,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge",
    "width": 1020
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/ridge",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "8M/ridgeL": {
   "budget_bytes": 8388608,
   "factory": "r6lb:build",
   "fixed_kwargs": {
    "arm": "ridgeL",
    "width": 144,
    "x_layout": "[x(4), e(6)]"
   },
   "group": "schema-matched baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/ridgeL",
    "path": "results/R6-CONFIRM/tuning/EB3L/SELECTION.json"
   }
  },
  "8M/ridge_disc": {
   "budget_bytes": 8388608,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge_disc",
    "width": 1020
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "tuned_from": {
    "arm": "calib/ridge_disc",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "cand/crisp-design-schema": {
   "budget_flag_bytes": 4194304,
   "factory": "clr.candidates.crisp:build_design",
   "fixed_kwargs": {
    "family": "tensor",
    "x_layout": "[x(4), e(6)]"
   },
   "group": "candidate",
   "matched_budget_bytes": 4194304,
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "r5_max_bytes_KiB": 2500,
   "r5_source": "R5-SCREEN-EB3-IMPLB/calib-crisp-design-schema",
   "tuned_from": {
    "arm": "calib/crisp-design-schema",
    "path": "results/R5/tuning/EB3-IMPLB/SELECTION.json"
   }
  },
  "cand/crisp-posthoc100-schema": {
   "budget_flag_bytes": 4194304,
   "factory": "clr.candidates.crisp:build_posthoc100",
   "fixed_kwargs": {
    "family": "tensor",
    "x_layout": "[x(4), e(6)]"
   },
   "group": "candidate",
   "matched_budget_bytes": 4194304,
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "r5_max_bytes_KiB": 2500,
   "r5_source": "R5-SCREEN-EB3-IMPLB/calib-crisp-posthoc100-schema",
   "tuned_from": {
    "arm": "calib/crisp-posthoc100-schema",
    "path": "results/R5/tuning/EB3-IMPLB/SELECTION.json"
   }
  },
  "cand/v0p_schema": {
   "budget_flag_bytes": 8388608,
   "factory": "clr.candidates.vcen:build_v0p_schema",
   "fixed_kwargs": {
    "layout": "[x(4), e(6)]"
   },
   "group": "candidate",
   "matched_budget_bytes": 8388608,
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "r5_max_bytes_KiB": 7919,
   "r5_source": "R5-SCREEN-EB3/calib-v0p_schema",
   "tuned_from": {
    "arm": "calib/v0p_schema",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  },
  "cand/v1": {
   "budget_flag_bytes": 16777216,
   "factory": "clr.candidates.vcen:build_v1",
   "fixed_kwargs": {},
   "group": "candidate",
   "matched_budget_bytes": 16777216,
   "public_spec": {
    "in_dim": 10,
    "kind": "regression",
    "out_dim": 2
   },
   "r5_max_bytes_KiB": 9322,
   "r5_source": "R5-SCREEN-EB3/calib-v1",
   "tuned_from": {
    "arm": "calib/v1",
    "path": "results/R5/tuning/EB3/SELECTION.json"
   }
  }
 },
 "budgets_bytes": [
  1048576,
  4194304,
  8388608,
  16777216
 ],
 "byte_rule": "sized baselines: clr.baselines.sizing.size_for_budget (R5 rule, unchanged); layout-given: experiments/R6-PLAN/r6sizing.py (same rule); budget enforced as a flag by the evaluator at every row",
 "family_variant": "E-B3 calib {} (x_layout '[x(4), e(6)]')",
 "frozen_predictions": [
  "P-R6-EB3-1",
  "P-R6-EB3-2",
  "P-R6-EB3-3",
  "P-R6-EB3-4",
  "P-R6-EB3-5",
  "P-R6-EB3-6",
  "P-R6-EB3-7",
  "P-R6-EB3-8",
  "P-R6-EB3-9",
  "P-R6-EB3-10",
  "P-R6-EB3-11",
  "P-R6-EB3-12"
 ],
 "frozen_predictions_source": "reviews/R6/PREDICTIONS.json (sha256 in dependencies.r6_predictions_sha256)",
 "hyperparameters": "R5 selections (tuned_from, sha256 in dependencies); layout-given arms: results/R6-CONFIRM/tuning/EB3L/SELECTION.json (R6-TUNE-EB3L, D-R6-DEV-1)",
 "level3_columns": "registered (trend >= 0) and R5-DEC-8 post hoc (trend >= -0.005)",
 "level3_thresholds": {
  "L3_mean": 0.005,
  "L3_worst": 0.02,
  "acquired_frac": 0.5,
  "plasticity_ratio": 0.95
 },
 "matched_budget_rule": "candidate's R5 max measured bytes (famx bytes_max, max over the 5 R5 sealed seeds) rounded up to the next of {2, 4, 8, 16} MiB; candidates below 1 MiB: see D-R6-DEV-3",
 "matched_budgets": {
  "crisp-design-schema": {
   "matched_bytes": 4194304,
   "r5_max_KiB": 2500
  },
  "crisp-posthoc100-schema": {
   "matched_bytes": 4194304,
   "r5_max_KiB": 2500
  },
  "v0p_schema": {
   "matched_bytes": 8388608,
   "r5_max_KiB": 7919
  },
  "v1": {
   "matched_bytes": 16777216,
   "r5_max_KiB": 9322
  }
 },
 "pairing": "sealed_seed_scope paired, sealed_namespace R6-CONFIRM-EB3: every cell with sealed index k runs on the same episode; namespace disjoint from every R5 namespace (new HMAC inputs)",
 "primary_comparator": "ridge",
 "primary_schema_matched_comparator": "ridgeL",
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
 "cells": 320,
 "est_cpu_hours": 5.33,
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
- results/R6-CONF-EB3/<config>__<seed>/ (R.npz, items.npz, metrics.json, checks.json, curves.json, resources.json, env.json, cell.json, r6_env.json, DONE.json | FAILED.json)
- results/R6-CONF-EB3/SUMMARY.md
- reviews/R6/REPORT.md (generated)

**Status at registration.** registered

**Deviations.** 
- D-R6-DEV-1 (declared at registration): the NEW layout-given baselines (ridgeL, replayL, knnL; no R5 tuning exists for them) are tuned on dev seed 1000 with exactly 8 configurations each (R5-DEC-1), on the grid axes of their unstructured counterparts (ridge: lam x scale; replay: lr x steps x replay_batch; knn: k), at 1 MiB; the selection is reused at every budget with size knobs rescaled by the byte rule (as R5 did for E-B12). Every other arm reuses its R5 selection (tuned_from); no tuning on sealed seeds.
- D-R6-DEV-2 (declared at registration): the learner child's PYTHONPATH is src + experiments/R6-PLAN/learners (only r6lb.py; sha256 pinned in dependencies.r6_learner_sha256, checked by drive6.py before every cell) because R6 may not write src/; isolation otherwise unchanged.
- D-R6-DEV-3 (declared at registration): where a candidate's R5 max bytes are below 1 MiB (E-B7 certgate 84 KiB, crisp-posthoc100 374 KiB; E-B6 rexc 626 KiB) the brief's {2,4,8,16} MiB rule only enlarges the baselines; R6 runs that literal budget (E-B7: 2 MiB) AND candidate-matched budgets = next power of two in KiB above the R5 max (E-B7: 128 KiB, 512 KiB; E-B6 rexc: 1 MiB, plus rexc with budget_bytes = 4 MiB next to the 4 MiB baselines).
- D-R6-DEV-4 (declared at registration): unsized candidates (mech-layout, VCEN, CRISP, certgate) run once per seed with the evaluator's budget flag at their matched budget; within-budget at any other budget is read from the same measured quantity (max serialised state bytes, famx bytes_max) in the report.
- D-R6-DEV-5 (declared at registration): references fresh / joint and the controls (E-B3 nodesc, E-B4 nocue, E-B7 overlap) are not rerun: the confirmation targets the main-variant comparisons; the evaluator's per-arm fresh reference (Level-3 plasticity check) stays on exactly as in R5.
