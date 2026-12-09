# R5-TUNE-EB6 (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `cc87599945ade2e383ec3f56c56ae8e4bd846c9ff6e17203533177a7f5bb6ab0`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** Tuning (dev seeds only) for Round-5 screening (E-B6 calib {}): how do the R5 baseline arms (and, through later candidate manifests sharing these sealed episodes, REX / VCEN / CRISP-lite) perform on retention, acquisition and generalisation at equal evaluator-measured persistent bytes (1 MiB unless stated), and which frozen Round-3 predictions hold?

**Hypothesis.** [HYP] H-R5-EB6-1: discounted RF ridge has current_regime_final >= MLP+replay (ADV-FAIR dev 0.976 vs 0.730); H-R5-EB6-2: no baseline has savings >= 0.6. Frozen predictions cross-referenced as the hypotheses this run tests (judged when the corresponding arm is scored; ids by design): {"VCEN": ["P6.1[yes]", "P6.2[yes]", "P6.3[yes]", "P6.4[no]", "P6.5[no]", "P6.6[no]", "P6.7[partial]", "NW1[no]", "NW6[partial]", "F1[partial]", "F2[no]"], "REX": ["P6a[yes]", "P6b[yes]", "P6c[yes]", "P6d[partial]", "P6e[partial]"], "CRISP": ["B6.1[proxy-only]"], "VMWM": ["P-B6-1[proxy-only]", "P-B6-2[proxy-only]", "P-B6-3[proxy-only]", "P-B6-4[proxy-only]", "P-B6-5[proxy-only]", "P-B6-6[no]", "P-B6-7[no]", "VMWM-5.7-3[proxy-only]", "VMWM-8-2[no]"], "RES-E-MECH": ["H-EB6-1[partial]", "H-EB6-2[partial]", "H-EB6-3[no]", "H-EB6-4[no]"]}

**Refutation criterion.** Baseline hypotheses are refuted by the stated inequality failing on the mean over the 5 sealed seeds with the 95% t-interval excluding it; each frozen prediction is judged by its own refutation criterion and decision rule as written by its designer (PREDICTIONS_INDEX.json); Level-3: an arm passes a check only if the seed mean satisfies it (forgetting thresholds also on the 95% upper bound).

**Git commit at registration.** `1342da21a93b0c4c387fed3497a066abf01050e9`

**Architecture configuration.**
```json
{
 "ablations": [
  {
   "families": "all main variants",
   "fixed": {
    "routability": "off"
   },
   "label": "v1-routoff",
   "of": "v1"
  },
  {
   "families": [
    "EB12",
    "EB8"
   ],
   "fixed": {
    "gate": "off"
   },
   "label": "rex0-gateoff",
   "of": "rex0"
  },
  {
   "families": [
    "EB6"
   ],
   "fixed": {},
   "label": "rexc-design",
   "of": "rexc"
  }
 ],
 "arms": {
  "calib/derpp": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "derpp",
    "budget": 20777,
    "hidden": [
     128,
     128
    ]
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 2
   }
  },
  "calib/fresh": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "fresh",
    "hidden": [
     128,
     128
    ]
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 2
   }
  },
  "calib/joint": {
   "budget_bytes": null,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "joint",
    "hidden": [
     128,
     128
    ],
    "retrain_every": 1
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 2
   }
  },
  "calib/knn": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "knn",
    "capacity": 43536
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 2
   }
  },
  "calib/mech-nolayout": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "mech",
    "x_layout": null
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 2
   }
  },
  "calib/replay": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "replay",
    "budget": 25999,
    "hidden": [
     128,
     128
    ]
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 2
   }
  },
  "calib/rex0": {
   "budget_bytes": 1048576,
   "factory": "clr.candidates.rex:build_rex0",
   "fixed_kwargs": {
    "budget_bytes": 1048576
   },
   "label": "candidate REX-0 (main)",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 2
   }
  },
  "calib/rexc": {
   "budget_bytes": 1048576,
   "factory": "clr.candidates.rex:build_rexc",
   "fixed_kwargs": {
    "budget_bytes": 1048576
   },
   "label": "candidate REX-C (main)",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 2
   }
  },
  "calib/rexc-design": {
   "budget_bytes": 1048576,
   "factory": "clr.candidates.rex:build_rexc_design",
   "fixed_kwargs": {
    "budget_bytes": 1048576
   },
   "label": "ablation of rexc (its selected configuration)",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 2
   }
  },
  "calib/ridge": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge",
    "width": 359
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 2
   }
  },
  "calib/ridge_disc": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge_disc",
    "width": 359
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 2
   }
  },
  "calib/v0p": {
   "budget_bytes": 1048576,
   "factory": "clr.candidates.vcen:build_v0p",
   "fixed_kwargs": {},
   "label": "candidate VCEN V0+ (main, schema-free)",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 2
   }
  },
  "calib/v1": {
   "budget_bytes": 1048576,
   "factory": "clr.candidates.vcen:build_v1",
   "fixed_kwargs": {},
   "label": "candidate VCEN V1 (main, schema-free)",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 2
   }
  },
  "calib/v1-routoff": {
   "budget_bytes": 1048576,
   "factory": "clr.candidates.vcen:build_v1",
   "fixed_kwargs": {
    "routability": "off"
   },
   "label": "ablation of v1 (its selected configuration)",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 2
   }
  }
 },
 "byte_rule": "src/clr/baselines/sizing.py (knob = largest with evaluator-measured serialised state <= budget - max(1 KiB, 0.2%)); budget enforced by the evaluator at every row (flag over_budget)",
 "candidates": "REX (IMPL-A, READY) and VCEN V0+/V1 (IMPL-A, READY; schema-conditional arms labelled) are cells of this manifest; IMPL-B's certgate / CRISP-lite are registered later as R5-SCREEN-<FAM>-<CAND> with sealed_namespace = this exp_id (same paired sealed episodes), the same tuning budget (8 configurations on the same dev seed) and the same evaluation configuration",
 "frozen_predictions_source": "reviews/R5/predictions/PREDICTIONS_INDEX.json (verbatim, by id; [yes|partial|proxy-only|no] = screening testability); designs: VCEN PREDICTIONS_FROZEN.md, REX PREREG_FROZEN_DESIGN.md \u00a75, CRISP PREDICTIONS.md, VMWM DESIGN.md \u00a75 (proxy: RES-E mech), RES-E PROGRESS",
 "frozen_predictions_tested": {
  "CRISP": [
   "B6.1[proxy-only]"
  ],
  "RES-E-MECH": [
   "H-EB6-1[partial]",
   "H-EB6-2[partial]",
   "H-EB6-3[no]",
   "H-EB6-4[no]"
  ],
  "REX": [
   "P6a[yes]",
   "P6b[yes]",
   "P6c[yes]",
   "P6d[partial]",
   "P6e[partial]"
  ],
  "VCEN": [
   "P6.1[yes]",
   "P6.2[yes]",
   "P6.3[yes]",
   "P6.4[no]",
   "P6.5[no]",
   "P6.6[no]",
   "P6.7[partial]",
   "NW1[no]",
   "NW6[partial]",
   "F1[partial]",
   "F2[no]"
  ],
  "VMWM": [
   "P-B6-1[proxy-only]",
   "P-B6-2[proxy-only]",
   "P-B6-3[proxy-only]",
   "P-B6-4[proxy-only]",
   "P-B6-5[proxy-only]",
   "P-B6-6[no]",
   "P-B6-7[no]",
   "VMWM-5.7-3[proxy-only]",
   "VMWM-8-2[no]"
  ]
 },
 "grid_source": "src/clr/baselines/grids.py (exactly 8 configurations per arm: R5-DEC-1; query mode is a grid hyper-parameter: R5-DEC-2)",
 "grids": {
  "derpp": [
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
  "fresh": [
   {
    "lr": 0.0003,
    "steps_per_batch": 1
   },
   {
    "lr": 0.0003,
    "steps_per_batch": 4
   },
   {
    "lr": 0.001,
    "steps_per_batch": 1
   },
   {
    "lr": 0.001,
    "steps_per_batch": 4
   },
   {
    "lr": 0.003,
    "steps_per_batch": 1
   },
   {
    "lr": 0.003,
    "steps_per_batch": 4
   },
   {
    "lr": 0.01,
    "steps_per_batch": 1
   },
   {
    "lr": 0.01,
    "steps_per_batch": 4
   }
  ],
  "joint": [
   {
    "joint_batch": 0,
    "joint_epochs": 2,
    "lr": 0.001
   },
   {
    "joint_batch": 64,
    "joint_epochs": 2,
    "lr": 0.001
   },
   {
    "joint_batch": 0,
    "joint_epochs": 5,
    "lr": 0.001
   },
   {
    "joint_batch": 64,
    "joint_epochs": 5,
    "lr": 0.001
   },
   {
    "joint_batch": 0,
    "joint_epochs": 2,
    "lr": 0.003
   },
   {
    "joint_batch": 64,
    "joint_epochs": 2,
    "lr": 0.003
   },
   {
    "joint_batch": 0,
    "joint_epochs": 5,
    "lr": 0.003
   },
   {
    "joint_batch": 64,
    "joint_epochs": 5,
    "lr": 0.003
   }
  ],
  "knn": [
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
  "mech": [
   {},
   {
    "detector": "glr",
    "n_rff": 64,
    "tau_new": 8.0
   },
   {
    "detector": "glr",
    "n_rff": 128,
    "tau_new": 8.0
   },
   {
    "detector": "glr",
    "n_rff": 64,
    "tau_new": 12.0
   },
   {
    "detector": "bocpd",
    "n_rff": 64,
    "tau_new": 8.0
   },
   {
    "detector": "bocpd",
    "n_rff": 128,
    "tau_new": 8.0
   },
   {
    "detector": "bocpd",
    "n_rff": 64,
    "tau_new": 12.0
   },
   {
    "detector": "bocpd",
    "n_rff": 128,
    "tau_new": 12.0
   }
  ],
  "replay": [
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
  "rex0": [
   {
    "lam_phi": 0.1,
    "lr": 0.001,
    "steps": 1
   },
   {
    "lam_phi": 0.1,
    "lr": 0.001,
    "steps": 4
   },
   {
    "lam_phi": 10.0,
    "lr": 0.001,
    "steps": 1
   },
   {
    "lam_phi": 10.0,
    "lr": 0.001,
    "steps": 4
   },
   {
    "lam_phi": 0.1,
    "lr": 0.003,
    "steps": 1
   },
   {
    "lam_phi": 0.1,
    "lr": 0.003,
    "steps": 4
   },
   {
    "lam_phi": 10.0,
    "lr": 0.003,
    "steps": 1
   },
   {
    "lam_phi": 10.0,
    "lr": 0.003,
    "steps": 4
   }
  ],
  "rexc": [
   {
    "lam_phi": 0.1,
    "lr": 0.001,
    "steps": 1
   },
   {
    "lam_phi": 0.1,
    "lr": 0.001,
    "steps": 4
   },
   {
    "lam_phi": 10.0,
    "lr": 0.001,
    "steps": 1
   },
   {
    "lam_phi": 10.0,
    "lr": 0.001,
    "steps": 4
   },
   {
    "lam_phi": 0.1,
    "lr": 0.003,
    "steps": 1
   },
   {
    "lam_phi": 0.1,
    "lr": 0.003,
    "steps": 4
   },
   {
    "lam_phi": 10.0,
    "lr": 0.003,
    "steps": 1
   },
   {
    "lam_phi": 10.0,
    "lr": 0.003,
    "steps": 4
   }
  ],
  "ridge": [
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
  ],
  "ridge_disc": [
   {
    "gamma": 0.99,
    "lam": 0.1
   },
   {
    "gamma": 0.99,
    "lam": 10.0
   },
   {
    "gamma": 0.995,
    "lam": 0.1
   },
   {
    "gamma": 0.995,
    "lam": 10.0
   },
   {
    "gamma": 0.998,
    "lam": 0.1
   },
   {
    "gamma": 0.998,
    "lam": 10.0
   },
   {
    "gamma": 0.999,
    "lam": 0.1
   },
   {
    "gamma": 0.999,
    "lam": 10.0
   }
  ],
  "v0p": [
   {
    "D_rf": 128,
    "b0": 1e-06,
    "query_mode": "independent"
   },
   {
    "D_rf": 128,
    "b0": 1e-06,
    "query_mode": "stream"
   },
   {
    "D_rf": 128,
    "b0": 0.01,
    "query_mode": "independent"
   },
   {
    "D_rf": 128,
    "b0": 0.01,
    "query_mode": "stream"
   },
   {
    "D_rf": 256,
    "b0": 1e-06,
    "query_mode": "independent"
   },
   {
    "D_rf": 256,
    "b0": 1e-06,
    "query_mode": "stream"
   },
   {
    "D_rf": 256,
    "b0": 0.01,
    "query_mode": "independent"
   },
   {
    "D_rf": 256,
    "b0": 0.01,
    "query_mode": "stream"
   }
  ],
  "v0p_schema": [
   {
    "D_rf": 128,
    "b0": 1e-06,
    "query_mode": "independent"
   },
   {
    "D_rf": 128,
    "b0": 1e-06,
    "query_mode": "stream"
   },
   {
    "D_rf": 128,
    "b0": 0.01,
    "query_mode": "independent"
   },
   {
    "D_rf": 128,
    "b0": 0.01,
    "query_mode": "stream"
   },
   {
    "D_rf": 256,
    "b0": 1e-06,
    "query_mode": "independent"
   },
   {
    "D_rf": 256,
    "b0": 1e-06,
    "query_mode": "stream"
   },
   {
    "D_rf": 256,
    "b0": 0.01,
    "query_mode": "independent"
   },
   {
    "D_rf": 256,
    "b0": 0.01,
    "query_mode": "stream"
   }
  ],
  "v1": [
   {
    "D_rf": 128,
    "b0": 1e-06,
    "query_mode": "independent"
   },
   {
    "D_rf": 128,
    "b0": 1e-06,
    "query_mode": "stream"
   },
   {
    "D_rf": 128,
    "b0": 0.01,
    "query_mode": "independent"
   },
   {
    "D_rf": 128,
    "b0": 0.01,
    "query_mode": "stream"
   },
   {
    "D_rf": 256,
    "b0": 1e-06,
    "query_mode": "independent"
   },
   {
    "D_rf": 256,
    "b0": 1e-06,
    "query_mode": "stream"
   },
   {
    "D_rf": 256,
    "b0": 0.01,
    "query_mode": "independent"
   },
   {
    "D_rf": 256,
    "b0": 0.01,
    "query_mode": "stream"
   }
  ],
  "v1_schema": [
   {
    "D_rf": 128,
    "b0": 1e-06,
    "query_mode": "independent"
   },
   {
    "D_rf": 128,
    "b0": 1e-06,
    "query_mode": "stream"
   },
   {
    "D_rf": 128,
    "b0": 0.01,
    "query_mode": "independent"
   },
   {
    "D_rf": 128,
    "b0": 0.01,
    "query_mode": "stream"
   },
   {
    "D_rf": 256,
    "b0": 1e-06,
    "query_mode": "independent"
   },
   {
    "D_rf": 256,
    "b0": 1e-06,
    "query_mode": "stream"
   },
   {
    "D_rf": 256,
    "b0": 0.01,
    "query_mode": "independent"
   },
   {
    "D_rf": 256,
    "b0": 0.01,
    "query_mode": "stream"
   }
  ]
 },
 "level3_thresholds": {
  "L3_mean": 0.005,
  "L3_worst": 0.02,
  "acquired_frac": 0.5,
  "plasticity_ratio": 0.95
 },
 "role": "tuning: selection per the rule above; never reported as a result",
 "screening_budget_bytes": 1048576,
 "selection_rule": "per (variant, arm): config with the highest mean over tuning seeds [1000] of F.current_regime_mean (failed cell = -inf; ties: lowest index); controls reuse the selection of their main variant; E-B12 reuses EB4/calib; written by experiments/R5-PLAN/r5select.py to results/R5/tuning/EB6/SELECTION.json"
}
```

**Environment configuration.**
```json
{
 "cpus": "48,51,52,54 (EVAL-P5 lane)",
 "evaluator": "clr.evalx v1.4 (process-separated learner, uid isolation when root)",
 "generator": "clr.bench (BENCH, VERSION 1 of every family)",
 "learner_pycache": "read-only prefix (CHANGELOG v1.4 item 8), results unaffected",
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
 "cells": 96,
 "est_cpu_hours": 0.67,
 "max_parallel_processes": 4,
 "per_cell_timeout_s": 3600
}
```

**Dependencies.**
```json
{
 "evalx_digest_at_generation": "8ce3374b90b23623d69e927a88265a459b4cc06249d3703a31abe2abf3fb48ee",
 "numpy/scipy/torch": "/workspace/venvs/clr (torch 2.14.1+cpu)",
 "predictions_index_sha256": "7c7e4cfb754f9d4ea37ae97e9ee9b70e09dc290e75406ef8befef4aca1fdef72",
 "python": "3.12"
}
```

**Training command.** `CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-TUNE-EB6/manifest.json --actor EVAL-P5 [--only <regex>]`

**Evaluation command.** `the evaluator scores inside the run; tables: python reviews/R5/make_report.py`

**Expected outputs.**
- results/R5-TUNE-EB6/<config>__<seed>/ (R.npz, items.npz, metrics.json, checks.json, curves.json, resources.json, env.json, cell.json, DONE.json | FAILED.json)
- results/R5-TUNE-EB6/SUMMARY.md

**Status at registration.** registered

**Deviations.** none at registration
