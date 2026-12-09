# R6-CONF-EB7 (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `37fcc66174f05345478ec21be33131ead8730f54dd21c26cb9c72d4aa833cad6`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** Round-6 confirmation on E-B7 zero: does each R5 candidate advantage or tie survive 10 fresh paired sealed seeds and baselines given the candidate's measured byte budget (128K, 512K, 1M, 2M)?

**Hypothesis.** [HYP] frozen predictions (reviews/R6/PREDICTIONS.json): P-R6-EB7-1: certgate - knn@1M: tie (point forecast -0.005); P-R6-EB7-2: certgate - knn@128K: tie (point forecast -0.005); kNN holds the whole 3,200-row stream at 128 KiB (capacity 6,460), so knn@128K = knn@1M; P-R6-EB7-3: crisp-posthoc100 - knn@512K: reversed (point forecast -0.150); P-R6-EB7-4: crisp-posthoc100 passes the Level-3 mean-forgetting check (95% upper bound of mean F <= 0.005); P-R6-EB7-5: certgate does not pass the Level-3 mean-forgetting check (R5: mean F 0.017)

**Refutation criterion.** Each prediction is judged by the registered verdict rule (PLAN.md §5): paired difference candidate - comparator over the 10 sealed seeds, 95% t-interval [lo, hi]: advantage iff lo > 0; reversed iff hi < 0; tie-equivalent iff -0.02 <= lo and hi <= 0.02; else tie-inconclusive. A predicted category that differs from the observed one refutes the prediction.

**Git commit at registration.** `f96dab50b608282d20610b4bfeb94b4fa5956aaa`

**Architecture configuration.**
```json
{
 "arms": {
  "128K/derpp": {
   "budget_bytes": 131072,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "derpp",
    "budget": 3416,
    "hidden": [
     32,
     32
    ]
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/derpp",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "128K/knn": {
   "budget_bytes": 131072,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "knn",
    "capacity": 6460
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/knn",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "128K/replay": {
   "budget_bytes": 131072,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "replay",
    "budget": 3910,
    "hidden": [
     32,
     32
    ]
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/replay",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "128K/ridge": {
   "budget_bytes": 131072,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge",
    "width": 125
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/ridge",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "128K/ridge_disc": {
   "budget_bytes": 131072,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge_disc",
    "width": 125
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/ridge_disc",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "1M/derpp": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "derpp",
    "budget": 26012,
    "hidden": [
     128,
     128
    ]
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/derpp",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "1M/knn": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "knn",
    "capacity": 52073
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/knn",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "1M/replay": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "replay",
    "budget": 29621,
    "hidden": [
     128,
     128
    ]
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/replay",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "1M/ridge": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge",
    "width": 360
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/ridge",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "1M/ridge_disc": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge_disc",
    "width": 360
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/ridge_disc",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "2M/derpp": {
   "budget_bytes": 2097152,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "derpp",
    "budget": 58672,
    "hidden": [
     128,
     128
    ]
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/derpp",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "2M/knn": {
   "budget_bytes": 2097152,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "knn",
    "capacity": 104158
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/knn",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "2M/replay": {
   "budget_bytes": 2097152,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "replay",
    "budget": 67143,
    "hidden": [
     128,
     128
    ]
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/replay",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "2M/ridge": {
   "budget_bytes": 2097152,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge",
    "width": 509
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/ridge",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "2M/ridge_disc": {
   "budget_bytes": 2097152,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge_disc",
    "width": 509
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/ridge_disc",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "512K/derpp": {
   "budget_bytes": 524288,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "derpp",
    "budget": 14452,
    "hidden": [
     64,
     64
    ]
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/derpp",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "512K/knn": {
   "budget_bytes": 524288,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "knn",
    "capacity": 26030
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/knn",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "512K/replay": {
   "budget_bytes": 524288,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "replay",
    "budget": 16540,
    "hidden": [
     64,
     64
    ]
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/replay",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "512K/ridge": {
   "budget_bytes": 524288,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge",
    "width": 254
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/ridge",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "512K/ridge_disc": {
   "budget_bytes": 524288,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge_disc",
    "width": 254
   },
   "group": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "tuned_from": {
    "arm": "zero/ridge_disc",
    "path": "results/R5/tuning/EB7/SELECTION.json"
   }
  },
  "cand/certgate": {
   "budget_flag_bytes": 1048576,
   "factory": "clr.candidates.certgate:build",
   "fixed_kwargs": {
    "base_width": 256,
    "cand_width": 64,
    "min_dev_gain": 0.1
   },
   "group": "candidate",
   "matched_budget_bytes": 131072,
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "r5_max_bytes_KiB": 84,
   "r5_source": "R5-SCREEN-EB7-IMPLB/zero-certgate",
   "tuned_from": {
    "arm": "zero/certgate",
    "path": "results/R5/tuning/EB7-IMPLB/SELECTION.json"
   }
  },
  "cand/crisp-posthoc100": {
   "budget_flag_bytes": 1048576,
   "factory": "clr.candidates.crisp:build_posthoc100",
   "fixed_kwargs": {},
   "group": "candidate",
   "matched_budget_bytes": 524288,
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   },
   "r5_max_bytes_KiB": 374,
   "r5_source": "R5-SCREEN-EB7-IMPLB/zero-crisp-posthoc100",
   "tuned_from": {
    "arm": "zero/crisp-posthoc100",
    "path": "results/R5/tuning/EB7-IMPLB/SELECTION.json"
   }
  }
 },
 "budgets_bytes": [
  131072,
  524288,
  1048576,
  2097152
 ],
 "byte_rule": "sized baselines: clr.baselines.sizing.size_for_budget (R5 rule, unchanged); layout-given: experiments/R6-PLAN/r6sizing.py (same rule); budget enforced as a flag by the evaluator at every row",
 "family_variant": "E-B7 zero {} (x_layout None)",
 "frozen_predictions": [
  "P-R6-EB7-1",
  "P-R6-EB7-2",
  "P-R6-EB7-3",
  "P-R6-EB7-4",
  "P-R6-EB7-5"
 ],
 "frozen_predictions_source": "reviews/R6/PREDICTIONS.json (sha256 in dependencies.r6_predictions_sha256)",
 "hyperparameters": "R5 selections (tuned_from, sha256 in dependencies); layout-given arms: results/R6-CONFIRM/tuning/EB7L/SELECTION.json (R6-TUNE-EB7L, D-R6-DEV-1)",
 "level3_columns": "registered (trend >= 0) and R5-DEC-8 post hoc (trend >= -0.005)",
 "level3_thresholds": {
  "L3_mean": 0.005,
  "L3_worst": 0.02,
  "acquired_frac": 0.5,
  "plasticity_ratio": 0.95
 },
 "matched_budget_rule": "candidate's R5 max measured bytes (famx bytes_max, max over the 5 R5 sealed seeds) rounded up to the next of {2, 4, 8, 16} MiB; candidates below 1 MiB: see D-R6-DEV-3",
 "matched_budgets": {
  "certgate": {
   "matched_bytes": 131072,
   "r5_max_KiB": 84
  },
  "crisp-posthoc100": {
   "matched_bytes": 524288,
   "r5_max_KiB": 374
  }
 },
 "pairing": "sealed_seed_scope paired, sealed_namespace R6-CONFIRM-EB7: every cell with sealed index k runs on the same episode; namespace disjoint from every R5 namespace (new HMAC inputs)",
 "primary_comparator": "knn",
 "primary_schema_matched_comparator": null,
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
 "cells": 220,
 "est_cpu_hours": 3.67,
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
- results/R6-CONF-EB7/<config>__<seed>/ (R.npz, items.npz, metrics.json, checks.json, curves.json, resources.json, env.json, cell.json, r6_env.json, DONE.json | FAILED.json)
- results/R6-CONF-EB7/SUMMARY.md
- reviews/R6/REPORT.md (generated)

**Status at registration.** registered

**Deviations.** 
- D-R6-DEV-3 (declared at registration): where a candidate's R5 max bytes are below 1 MiB (E-B7 certgate 84 KiB, crisp-posthoc100 374 KiB; E-B6 rexc 626 KiB) the brief's {2,4,8,16} MiB rule only enlarges the baselines; R6 runs that literal budget (E-B7: 2 MiB) AND candidate-matched budgets = next power of two in KiB above the R5 max (E-B7: 128 KiB, 512 KiB; E-B6 rexc: 1 MiB, plus rexc with budget_bytes = 4 MiB next to the 4 MiB baselines).
- D-R6-DEV-4 (declared at registration): unsized candidates (mech-layout, VCEN, CRISP, certgate) run once per seed with the evaluator's budget flag at their matched budget; within-budget at any other budget is read from the same measured quantity (max serialised state bytes, famx bytes_max) in the report.
- D-R6-DEV-5 (declared at registration): references fresh / joint and the controls (E-B3 nodesc, E-B4 nocue, E-B7 overlap) are not rerun: the confirmation targets the main-variant comparisons; the evaluator's per-arm fresh reference (Level-3 plasticity check) stays on exactly as in R5.
