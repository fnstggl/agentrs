# R5-SCREEN-EB12 (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `f6cd607c0d634ccf89328a6067f7c810cb456db52d686a4c2508888dda7ea7c2`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** Round-5 screening (E-B12 long {"base": "E-B4", "base_config": {"n_tasks": 480}}): how do the R5 baseline arms (and, through later candidate manifests sharing these sealed episodes, REX / VCEN / CRISP-lite) perform on retention, acquisition and generalisation at equal evaluator-measured persistent bytes (1 MiB unless stated), and which frozen Round-3 predictions hold?

**Hypothesis.** [HYP] H-R5-EB12-1: MLP+replay final_mean >= exact RF ridge final_mean at every budget (BENCH E-B12 sweep, base E-B4 calib); H-R5-EB12-2: kNN and replay bind (buffer < stream) at all three budgets. Frozen predictions cross-referenced as the hypotheses this run tests (judged when the corresponding arm is scored; ids by design): {"VCEN": ["P8.4[no]", "P12.1[partial]", "P12.2[partial]", "P12.3[no]", "P12.4[no]", "P12.5[no]"], "REX": ["P12a[partial]", "P12b[partial]", "P12c[no]", "P12d[no]"], "CRISP": ["B12.1[proxy-only]"], "VMWM": ["P-B12-1[no]", "VMWM-8-6[no]"]}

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
   "label": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "1M/knn": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "knn",
    "capacity": 10867
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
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
   "label": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "1M/rex0": {
   "budget_bytes": 1048576,
   "factory": "clr.candidates.rex:build_rex0",
   "fixed_kwargs": {
    "budget_bytes": 1048576
   },
   "label": "candidate REX-0 (main)",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "1M/ridge": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge",
    "width": 359
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "256K/derpp": {
   "budget_bytes": 262144,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "derpp",
    "budget": 1605,
    "hidden": [
     64,
     64
    ]
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "256K/knn": {
   "budget_bytes": 262144,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "knn",
    "capacity": 2710
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "256K/replay": {
   "budget_bytes": 262144,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "replay",
    "budget": 1792,
    "hidden": [
     64,
     64
    ]
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "256K/rex0": {
   "budget_bytes": 262144,
   "factory": "clr.candidates.rex:build_rex0",
   "fixed_kwargs": {
    "budget_bytes": 262144
   },
   "label": "candidate REX-0 (main)",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "256K/ridge": {
   "budget_bytes": 262144,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge",
    "width": 178
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "64K/derpp": {
   "budget_bytes": 65536,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "derpp",
    "budget": 437,
    "hidden": [
     16,
     16
    ]
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "64K/knn": {
   "budget_bytes": 65536,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "knn",
    "capacity": 667
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "64K/replay": {
   "budget_bytes": 65536,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "replay",
    "budget": 488,
    "hidden": [
     16,
     16
    ]
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "64K/rex0": {
   "budget_bytes": 65536,
   "factory": "clr.candidates.rex:build_rex0",
   "fixed_kwargs": {
    "budget_bytes": 65536
   },
   "label": "candidate REX-0 (main)",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "64K/ridge": {
   "budget_bytes": 65536,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "ridge",
    "width": 87
   },
   "label": "baseline",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "unsized/mech-layout": {
   "budget_bytes": 1048576,
   "factory": "clr.baselines:build",
   "fixed_kwargs": {
    "arm": "mech",
    "x_layout": "[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]"
   },
   "label": "baseline (no byte rule: Pareto point)",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "unsized/v0p": {
   "budget_bytes": 1048576,
   "factory": "clr.candidates.vcen:build_v0p",
   "fixed_kwargs": {},
   "label": "candidate VCEN V0+ (main, schema-free) (no byte rule: Pareto point)",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  },
  "unsized/v1": {
   "budget_bytes": 1048576,
   "factory": "clr.candidates.vcen:build_v1",
   "fixed_kwargs": {},
   "label": "candidate VCEN V1 (main, schema-free) (no byte rule: Pareto point)",
   "public_spec": {
    "in_dim": 21,
    "kind": "regression",
    "out_dim": 3
   }
  }
 },
 "byte_rule": "src/clr/baselines/sizing.py (knob = largest with evaluator-measured serialised state <= budget - max(1 KiB, 0.2%)); budget enforced by the evaluator at every row (flag over_budget)",
 "candidates": "REX (IMPL-A, READY) and VCEN V0+/V1 (IMPL-A, READY; schema-conditional arms labelled) are cells of this manifest; IMPL-B's certgate / CRISP-lite are registered later as R5-SCREEN-<FAM>-<CAND> with sealed_namespace = this exp_id (same paired sealed episodes), the same tuning budget (8 configurations on the same dev seed) and the same evaluation configuration",
 "frozen_predictions_source": "reviews/R5/predictions/PREDICTIONS_INDEX.json (verbatim, by id; [yes|partial|proxy-only|no] = screening testability); designs: VCEN PREDICTIONS_FROZEN.md, REX PREREG_FROZEN_DESIGN.md \u00a75, CRISP PREDICTIONS.md, VMWM DESIGN.md \u00a75 (proxy: RES-E mech), RES-E PROGRESS",
 "frozen_predictions_tested": {
  "CRISP": [
   "B12.1[proxy-only]"
  ],
  "REX": [
   "P12a[partial]",
   "P12b[partial]",
   "P12c[no]",
   "P12d[no]"
  ],
  "VCEN": [
   "P8.4[no]",
   "P12.1[partial]",
   "P12.2[partial]",
   "P12.3[no]",
   "P12.4[no]",
   "P12.5[no]"
  ],
  "VMWM": [
   "P-B12-1[no]",
   "VMWM-8-6[no]"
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
 "screening_budget_bytes": [
  65536,
  262144,
  1048576
 ],
 "selection_rule": "per (variant, arm): config with the highest mean over tuning seeds [1000] of C.final_mean (failed cell = -inf; ties: lowest index); controls reuse the selection of their main variant; E-B12 reuses EB4/calib; written by experiments/R5-PLAN/r5select.py to results/R5/tuning/EB4/SELECTION.json"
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
 "dev": [],
 "sealed": 5
}
```

**Resource budget.**
```json
{
 "cells": 95,
 "est_cpu_hours": 1.58,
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

**Training command.** `CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-SCREEN-EB12/manifest.json --actor EVAL-P5 [--only <regex>]`

**Evaluation command.** `the evaluator scores inside the run; tables: python reviews/R5/make_report.py`

**Expected outputs.**
- results/R5-SCREEN-EB12/<config>__<seed>/ (R.npz, items.npz, metrics.json, checks.json, curves.json, resources.json, env.json, cell.json, DONE.json | FAILED.json)
- results/R5-SCREEN-EB12/SUMMARY.md

**Status at registration.** registered

**Deviations.** none at registration
