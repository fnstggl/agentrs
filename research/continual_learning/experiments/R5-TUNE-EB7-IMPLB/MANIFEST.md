# R5-TUNE-EB7-IMPLB (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `2ce9fa91bfd7913c357b01e1f9ca1c719f5bbd9d33cb8cd0ad00089d870ea3d0`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** Tuning (dev seed only) for Round-5 screening, IMPL-B candidates (certgate = RES-G certified gated features; CRISP-lite design rule and post-hoc 100-nat rule; schema-conditional CRISP arms on E-B3 calib) on EB7, paired with the registered baseline arms of R5-SCREEN-EB7: retention, acquisition, generalisation at measured bytes.

**Hypothesis.** [HYP] H-R5-IMPLB-1 (RES-G E-B7, CRISP sealed E-B7): certgate and crisp-design keep phase 1 in E-B7 zero (phase1_forgetting_mean <= 0.05) while reaching phase2_final_mean >= 0.6, which no baseline arm does; H-R5-IMPLB-2: on E-B3 neither beats exact RF ridge on fresh / boundary / unseen_region by > 0.05. Frozen CRISP predictions (proxy: CRISP-lite is not W2-W4): {"CRISP": ["A7.1[proxy-only]", "A7.1-banded[proxy-only]", "A7.1-sealed[proxy-only]", "A7.2[proxy-only]", "A7.3[proxy-only]", "A7.4[proxy-only]", "A7.4-banded[proxy-only]", "A7.4-sealed[proxy-only]", "A7.5[no]", "A7.6[partial]", "B7.1[proxy-only]", "B7.2[no]", "BC.2[proxy-only]", "BC.3[proxy-only]", "C7.1[proxy-only]", "C7.2[proxy-only]", "C7.3[proxy-only]", "C7.4[proxy-only]", "C7.5[proxy-only]"]}

**Refutation criterion.** H-R5-IMPLB-1 refuted for an arm if its phase1_forgetting_mean 95% lower bound > 0.05 or its phase2_final_mean upper bound < 0.6; H-R5-IMPLB-2 refuted if an arm's paired difference to ridge has a 95% lower bound > 0.05 on any of the three splits.

**Git commit at registration.** `1342da21a93b0c4c387fed3497a066abf01050e9`

**Architecture configuration.**
```json
{
 "arms": {
  "overlap/certgate": {
   "budget_bytes": 1048576,
   "factory": "clr.candidates.certgate:build",
   "fixed_kwargs": {
    "base_width": 256,
    "cand_width": 64,
    "min_dev_gain": 0.1
   },
   "label": "candidate certgate (RES-G certified gated features; exact ridge base + Case-1 box-certified admissions) (main, schema-free)",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   }
  },
  "overlap/crisp-design": {
   "budget_bytes": 1048576,
   "factory": "clr.candidates.crisp:build_design",
   "fixed_kwargs": {},
   "label": "candidate CRISP-lite, design pool-vs-isolate rule (main, schema-free)",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   }
  },
  "overlap/crisp-posthoc100": {
   "budget_bytes": 1048576,
   "factory": "clr.candidates.crisp:build_posthoc100",
   "fixed_kwargs": {},
   "label": "candidate CRISP-lite, POST-HOC 100-nat Bayes-factor growth rule (ADV-EMP, threshold chosen on dev seed 6 after seeing data) (main, schema-free)",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   }
  },
  "zero/certgate": {
   "budget_bytes": 1048576,
   "factory": "clr.candidates.certgate:build",
   "fixed_kwargs": {
    "base_width": 256,
    "cand_width": 64,
    "min_dev_gain": 0.1
   },
   "label": "candidate certgate (RES-G certified gated features; exact ridge base + Case-1 box-certified admissions) (main, schema-free)",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   }
  },
  "zero/crisp-design": {
   "budget_bytes": 1048576,
   "factory": "clr.candidates.crisp:build_design",
   "fixed_kwargs": {},
   "label": "candidate CRISP-lite, design pool-vs-isolate rule (main, schema-free)",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   }
  },
  "zero/crisp-posthoc100": {
   "budget_bytes": 1048576,
   "factory": "clr.candidates.crisp:build_posthoc100",
   "fixed_kwargs": {},
   "label": "candidate CRISP-lite, POST-HOC 100-nat Bayes-factor growth rule (ADV-EMP, threshold chosen on dev seed 6 after seeing data) (main, schema-free)",
   "public_spec": {
    "in_dim": 4,
    "kind": "regression",
    "out_dim": 1
   }
  }
 },
 "frozen_predictions_source": "reviews/R5/predictions/PREDICTIONS_INDEX.json (CRISP: reviews/R3/SYN-WILD/PREDICTIONS.md)",
 "frozen_predictions_tested": {
  "CRISP": [
   "A7.1[proxy-only]",
   "A7.1-banded[proxy-only]",
   "A7.1-sealed[proxy-only]",
   "A7.2[proxy-only]",
   "A7.3[proxy-only]",
   "A7.4[proxy-only]",
   "A7.4-banded[proxy-only]",
   "A7.4-sealed[proxy-only]",
   "A7.5[no]",
   "A7.6[partial]",
   "B7.1[proxy-only]",
   "B7.2[no]",
   "BC.2[proxy-only]",
   "BC.3[proxy-only]",
   "C7.1[proxy-only]",
   "C7.2[proxy-only]",
   "C7.3[proxy-only]",
   "C7.4[proxy-only]",
   "C7.5[proxy-only]"
  ]
 },
 "grid_source": "IMPL-B READY files (exactly 8 configurations per arm, R5-DEC-1/2)",
 "grids": {
  "certgate": [
   {
    "base": "affine",
    "lam": 0.001
   },
   {
    "base": "affine",
    "lam": 0.1
   },
   {
    "base": "affine",
    "lam": 1.0
   },
   {
    "base": "affine",
    "lam": 10.0
   },
   {
    "base": "rf",
    "lam": 0.001
   },
   {
    "base": "rf",
    "lam": 0.1
   },
   {
    "base": "rf",
    "lam": 1.0
   },
   {
    "base": "rf",
    "lam": 10.0
   }
  ],
  "crisp-design": [
   {
    "D_local": 128,
    "family": "affine",
    "kappa": 3.0
   },
   {
    "D_local": 256,
    "family": "affine",
    "kappa": 3.0
   },
   {
    "D_local": 128,
    "family": "affine",
    "kappa": 4.0
   },
   {
    "D_local": 256,
    "family": "affine",
    "kappa": 4.0
   },
   {
    "D_local": 128,
    "family": "concat",
    "kappa": 3.0
   },
   {
    "D_local": 256,
    "family": "concat",
    "kappa": 3.0
   },
   {
    "D_local": 128,
    "family": "concat",
    "kappa": 4.0
   },
   {
    "D_local": 256,
    "family": "concat",
    "kappa": 4.0
   }
  ],
  "crisp-posthoc100": [
   {
    "D_local": 128,
    "family": "affine",
    "kappa": 3.0
   },
   {
    "D_local": 256,
    "family": "affine",
    "kappa": 3.0
   },
   {
    "D_local": 128,
    "family": "affine",
    "kappa": 4.0
   },
   {
    "D_local": 256,
    "family": "affine",
    "kappa": 4.0
   },
   {
    "D_local": 128,
    "family": "concat",
    "kappa": 3.0
   },
   {
    "D_local": 256,
    "family": "concat",
    "kappa": 3.0
   },
   {
    "D_local": 128,
    "family": "concat",
    "kappa": 4.0
   },
   {
    "D_local": 256,
    "family": "concat",
    "kappa": 4.0
   }
  ]
 },
 "level3_thresholds": {
  "L3_mean": 0.005,
  "L3_worst": 0.02,
  "acquired_frac": 0.5,
  "plasticity_ratio": 0.95
 },
 "pairing": "sealed_namespace R5-SCREEN-EB7: the same 5 paired sealed episodes as the baseline arms",
 "post_hoc_label": "crisp-posthoc100 uses ADV-EMP's 100-nat threshold chosen after seeing dev data: labelled POST HOC in every table",
 "role": "tuning only",
 "selection_rule": "as R5-TUNE-EB7 (C.final_mean, argmax over 8, ties lowest index), dev seed [1000]; controls reuse the main variant's selection; written by experiments/R5-PLAN/r5select.py to results/R5/tuning/EB7-IMPLB/SELECTION.json"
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
 "cells": 24,
 "est_cpu_hours": 0.2,
 "max_parallel_processes": 4,
 "per_cell_timeout_s": 3600
}
```

**Dependencies.**
```json
{
 "evalx_digest_at_generation": "8bba8740e2996b1b5f4620fa7adc4f19b0c311ed5e00e5acbee1f3223179e244",
 "numpy/scipy/torch": "/workspace/venvs/clr (torch 2.14.1+cpu)",
 "predictions_index_sha256": "7c7e4cfb754f9d4ea37ae97e9ee9b70e09dc290e75406ef8befef4aca1fdef72",
 "python": "3.12"
}
```

**Training command.** `CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-TUNE-EB7-IMPLB/manifest.json --actor EVAL-P5 [--only <regex>]`

**Evaluation command.** `the evaluator scores inside the run; tables: python reviews/R5/make_report.py`

**Expected outputs.**
- results/R5-TUNE-EB7-IMPLB/<config>__<seed>/ (R.npz, items.npz, metrics.json, checks.json, curves.json, resources.json, env.json, cell.json, DONE.json | FAILED.json)
- results/R5-TUNE-EB7-IMPLB/SUMMARY.md

**Status at registration.** registered

**Deviations.** none at registration
