# R7-CONF-EB4HPH (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `dd7dc2ce9d6b465166a2b3ac947f1c5dfdb98fbebbd4648f9ee5d29c38d3dbed`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** POST HOC (R7-DEC-2) on E-B4 hard_cue (cue_noise 0.35): with the re-selected route threshold, does routeL still lose to / tie the registered arms on the same sealed seeds?

**Hypothesis.** [HYP] frozen predictions (reviews/R7/PREDICTIONS_PH2.json): P-R7PH2-1: 2M-routeL-ph - cand-mech-layout: tie (point forecast -0.010); without route merges, cue-discovered versions match outcome-discovered ones under a weak cue (H2's reversal was routeL's tau-1.1 merges, not the weak cue); P-R7PH2-2: 2M-routeL-ph - 2M-routeL: advantage (point forecast +0.020)

**Refutation criterion.** As R7-CONF-EB4 (PLAN.md §5); labelled post hoc.

**Git commit at registration.** `913a4d96ee2a2eabbc61a5d0c86ce905323e39a0`

**Architecture configuration.**
```json
{
 "arms": {
  "2M-routeL-ph": {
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
    "path": "results/R7-EB4/tuning/EB4PH/SELECTION.json"
   }
  }
 },
 "budgets_bytes": [
  2097152
 ],
 "family_variant": "E-B4 hard_cue (cue_noise 0.35) {\"cue_noise\": 0.35} (x_layout '[x_1..x_3 (3 each), cue_1..cue_3 (4 each)]')",
 "frozen_predictions": [
  "P-R7PH2-1",
  "P-R7PH2-2"
 ],
 "frozen_predictions_source": "reviews/R7/PREDICTIONS_PH2.json (sha256 in dependencies.r7_predictions_sha256)",
 "hyperparameters": "results/R7-EB4/tuning/EB4PH/SELECTION.json (R7-TUNE-EB4PH)",
 "level3_thresholds": {
  "L3_mean": 0.005,
  "L3_worst": 0.02,
  "acquired_frac": 0.5,
  "plasticity_ratio": 0.95
 },
 "pairing": "sealed_seed_scope paired, sealed_namespace R7-EB4-HARDCUE (SHARED with R7-CONF-EB4H: same episodes)",
 "primary_score": "final_mean (C.final_mean over learned capabilities, sealed split)",
 "verdict_rule": "reviews/R7/PLAN.md \u00a75"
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
 "sealed": 10
}
```

**Resource budget.**
```json
{
 "cells": 10,
 "est_cpu_hours": 0.33,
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
 "r7_predictions_sha256": "f67c648a857fad8bda4340e43176770f84bda4f895ca0022572922b1f51272bc",
 "selections_sha256": {
  "results/R5/tuning/EB4/SELECTION.json": "2a1c101371ada8d2a30ce45a082cdcf11ffdaac2189413c0f5eb2dc4f8ddbff7",
  "results/R6-CONFIRM/tuning/EB4L/SELECTION.json": "832e74f6bedf33e1d76098be2d9e342cf9b583115847564c5ebfb8804de1b416"
 }
}
```

**Training command.** `CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r7 PYTHONPATH=src taskset -c <cpu> python experiments/R7-PLAN/drive7.py work --worker <k> $(cat experiments/R7-PLAN/ORDER.txt)`

**Evaluation command.** `the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R7/make_report7.py`

**Expected outputs.**
- results/R7-CONF-EB4HPH/<config>__<seed>/ (R.npz, items.npz, metrics.json, checks.json, curves.json, resources.json, env.json, cell.json, r7_env.json, DONE.json | FAILED.json)
- results/R7-CONF-EB4HPH/SUMMARY.md
- reviews/R7/REPORT.md (generated)

**Status at registration.** registered

**Deviations.** 
- R7-DEC-2 (POST HOC, declared before any R7-CONF-*PH cell of this kind ran): the registered hard_cue result routeL - mech-layout -0.031 [-0.052, -0.010] used routeL's registered tau 1.1, which R7-DEC-1 showed merges mechanisms; to separate 'weak cue' from 'route merges', routeL with the R7-DEC-1 selection (tau 0.8, chosen on dev seeds 3000-3009) runs on the same sealed seeds as the registered hard_cue and long-stream arms (shared sealed namespaces, paired). Labelled post hoc; the registered verdicts are unchanged.
- D-R7-DEV-2 (declared at registration): the learner child's PYTHONPATH is src + experiments/R6-PLAN/learners + experiments/R7-PLAN/learners (r6lb.py and r7lb.py; both sha256-pinned in dependencies, checked by drive7.py before every cell); isolation otherwise unchanged (as R6's D-R6-DEV-2).
