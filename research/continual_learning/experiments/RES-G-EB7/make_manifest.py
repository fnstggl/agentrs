"""Writes experiments/RES-G-EB7/manifest.json from the tuning selection (results/RES-G/eb7_tuning.json).
Run once before registration; the manifest is immutable after registration (deviations via clr.evalx.registry)."""
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sel = json.load(open(os.path.join(ROOT, "results", "RES-G", "eb7_tuning.json")))["selected"]
commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

EVAL = {"setting": "task_free", "eval_batch": 64, "single_per_cap": 8, "canaries_per_row": 16,
        "persistence": ["mid", "final"], "fresh_reference": True, "recovery_budget_events": 4, "curve_points": 4}
ARMS = {"fixed": "fixed", "zerofill": "zerofill", "certzero": "certzero", "backfill": "backfill", "approx": "approx",
        "approx-ungated": "approx", "residual": "residual", "residual_gated": "residual_gated", "joint": "joint"}
cells = []
for mode in ("zero", "overlap"):
    ep = {"factory": "clr.bench:make", "kwargs": {"family": "E-B7", "config": {"history_mode": mode}}}
    for arm, variant in ARMS.items():
        kw = {"variant": variant, **sel[arm]}
        cells.append({"config": f"{mode}-{arm}", "episode": ep,
                      "learner": {"factory": "clr.components.learners:build", "kwargs": kw, "seed_from_cell": True},
                      "eval": EVAL})
    cells.append({"config": f"{mode}-replay", "episode": ep,
                  "learner": {"factory": "clr.evalx.learners:build",
                              "kwargs": {"key": "replay", "hidden": [128, 128], "lr": 0.003, "steps_per_batch": 4,
                                         "budget": 256}, "seed_from_cell": True},
                  "eval": EVAL})

m = {
    "exp_id": "RES-G-EB7",
    "version": 1,
    "question": ("E-B7 feature expansion (DIRECTIVE Part 5 §25, §13): when a relationship the declared initial map "
                 "(affine) cannot represent appears, how do the ways of reconstructing historical statistics for an "
                 "admitted feature family (fixed / uncertified zero-fill / Case-1 certified zero + window backfill / "
                 "exact archive backfill / approximate reservoir backfill with and without the old-capability gate / "
                 "protected residual modules, dense and gated / joint retraining) trade historical retention against "
                 "new expressivity and persistent bytes?"),
    "hypothesis": (
        "[HYP] H-G7a: certzero (gated candidates, Case-1 certificate on evicted history + exact window backfill, no "
        "archive) keeps phase 1 in history_mode 'zero' (phase-1 mean forgetting <= 0.02 on the sealed split) while "
        "reaching phase-2 mean R2 >= 0.7, at <= 1/2 of backfill's max persistent bytes. "
        "H-G7b: exact dense backfill equals joint retraining within float64 tolerance (final outputs, max relative "
        "difference <= 1e-8) and nevertheless forgets phase 1 in 'zero' (phase-1 mean forgetting > 0.2: capacity "
        "interference of an exact joint optimum, RET-G Thm 3). "
        "H-G7c: uncertified zero-fill forgets phase 1 at least as much as exact backfill (both modes). "
        "H-G7d: reservoir backfill (256 rows) never passes the old-capability gate (degenerates to fixed); ungated it "
        "commits and forgets phase 1 more than exact backfill in 'zero'. "
        "H-G7e: ungated protected residual modules lose phase 1 (module extrapolation); gated residual modules keep "
        "phase 1 (forgetting <= 0.02) in 'zero', and the frozen base W is unchanged at every row (integrity). "
        "H-G7f: in 'overlap' no arm reaches both phase-1 mean forgetting <= 0.05 and phase-2 mean R2 >= 0.8."),
    "refutation": (
        "H-G7a refuted if certzero phase-1 mean forgetting > 0.02 or phase-2 mean R2 < 0.7 (mean over dev seeds) or "
        "its bytes exceed half of backfill's. H-G7b refuted if backfill and joint final outputs differ by > 1e-8 "
        "relative on any query, or if backfill phase-1 forgetting <= 0.2 in 'zero'. H-G7c refuted if zerofill "
        "phase-1 forgetting < backfill's in either mode. H-G7d refuted if gated approx commits any admission on any "
        "seed, or ungated approx forgets phase 1 less than backfill. H-G7e refuted if residual_gated phase-1 "
        "forgetting > 0.02 in 'zero' or its integrity unit changes. H-G7f refuted if an arm meets both thresholds "
        "in 'overlap'. Dev seeds only: these are development results, not sealed claims."),
    "git_commit": commit,
    "architecture": {"learners": {k: {"factory": "clr.components.learners:build", "variant": v, **sel[k]}
                                  for k, v in ARMS.items()},
                     "replay": {"factory": "clr.evalx.learners:build", "key": "replay", "hidden": [128, 128],
                                "lr": 0.003, "steps_per_batch": 4, "budget": 256,
                                "note": "BENCH calibration's tuned replay setting (lr 0.003, 4 steps), buffer 256"},
                     "shared_defaults": {"lam": 1e-3, "check_every": 160, "window": 320, "probe_capacity": 128,
                                         "approx_capacity": 256, "cand_scales": [1.0, 2.0, 4.0],
                                         "max_admissions": 4, "gate_margin": 0.5, "old_tol_rel": 0.25,
                                         "mismatch_ratio": 1.5, "psd_repair": True},
                     "code": "src/clr/components/{learners,admission,registry,evidence}.py",
                     "tuning": "results/RES-G/eb7_tuning.json (tuning seed 100 only; 4 configs per arm: cand_width "
                               "{64,128} x min_dev_gain {0.1,0.2}; selection by mean dev_anchor final score)"},
    "environment": {"benchmark": "clr.bench E-B7 v1 (history_mode zero | overlap; other knobs default)",
                    "setting": "task_free (no boundaries, no task ids)", "eval": EVAL,
                    "evaluator": "clr.evalx (separate learner process, randomised mixed batches, canaries, "
                                 "kill-and-restart persistence, fresh reference, integrity of declared units)"},
    "seeds": {"dev": [0, 1, 2], "sealed": 0},
    "budget": {"cpus": "48 only", "threads": 1, "concurrent_processes": "evaluator + learner child",
               "wall_estimate_min": 25, "memory_gb": 2},
    "dependencies": {"python": "3.12.16", "numpy": "2.5.4", "scipy": "1.18.1", "torch": "2.14.1+cpu"},
    "train_command": ("cd research/continual_learning && PYTHONPATH=src taskset -c 48 env OMP_NUM_THREADS=1 "
                      "MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /workspace/venvs/clr/bin/python "
                      "-m clr.evalx.runner run experiments/RES-G-EB7/manifest.json"),
    "eval_command": ("cd research/continual_learning && PYTHONPATH=src taskset -c 48 /workspace/venvs/clr/bin/python "
                     "experiments/RES-G-EB7/analyze.py"),
    "expected_outputs": ["results/RES-G-EB7/<mode>-<arm>__s{0,1,2}/ (evalx cell files, DONE.json)",
                         "results/RES-G-EB7/SUMMARY.json, SUMMARY.md (runner)",
                         "results/RES-G/eb7/RESULTS.md, results/RES-G/eb7/analysis.json (analyze.py)"],
    "status": "registered",
    "deviations": [],
    "relation_to": ("experiments/E-B7 (BENCH design manifest, registered-design): this experiment uses its generator "
                    "unchanged on DEV seeds 0-2 with RES-G learners; the sealed E-B7 evaluation is a separate later "
                    "step"),
    "cells": cells,
}
tmp = os.path.join(HERE, "manifest.json.tmp")
with open(tmp, "w") as f:
    json.dump(m, f, indent=1)
os.replace(tmp, os.path.join(HERE, "manifest.json"))
print("cells", len(cells), "commit", commit)
