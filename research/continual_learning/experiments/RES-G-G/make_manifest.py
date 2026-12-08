"""Writes experiments/RES-G-G/manifest.json from results/RES-G/g/tuning.json (run once, before registration)."""
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sel = json.load(open(os.path.join(ROOT, "results", "RES-G", "g", "tuning.json")))["selected"]
commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
BUDGETS = [16384, 65536, 262144, 1048576]
MEMS = ["routed", "hashmap", "knn", "rfridge", "replay"]
BASES = {"EB2": "E-B2", "EB4": "E-B4"}
EVAL = {"setting": "task_free", "schedule": "eval_points", "eval_batch": 128, "single_per_cap": 4,
        "canaries_per_row": 16, "persistence": ["final"], "fresh_reference": False, "recovery_budget_events": 0,
        "curve_points": 2}
cells = []
for bn, fam in BASES.items():
    ep = {"factory": "clr.bench:make", "kwargs": {"family": "E-B12", "config": {"base": fam}}}
    for mem in MEMS:
        for B in BUDGETS:
            cells.append({"config": f"{bn}-{mem}-{B // 1024}K", "episode": ep,
                          "learner": {"factory": "clr.components.learners:build",
                                      "kwargs": {"variant": "memory", "memory": mem, "budget_bytes": B,
                                                 **sel[bn][mem]}, "seed_from_cell": True},
                          "eval": EVAL})
m = {
    "exp_id": "RES-G-G",
    "version": 1,
    "question": ("DIRECTIVE Part 5 §19 Component G: does a sparse high-dimensional analytic memory with structured "
                 "co-activation (routed block ridge, exact per cell, lazily allocated) beat equally budgeted plain "
                 "hash maps, nearest neighbours, dense random-feature ridge and MLP + replay on recall capacity "
                 "(E-B12 over E-B2 random associations) and on generalisation (E-B12 over E-B4 hidden mechanisms), "
                 "counting ALL persistent bytes?"),
    "hypothesis": (
        "[HYP] G1 (capacity, E-B2): at every budget the plain hash map and/or kNN recall at least as many facts "
        "(protected / sealed final accuracy) as the routed analytic memory, which in turn beats dense RF ridge at "
        "equal bytes (routed storage is linear in D, dense quadratic). G2 (generalisation, E-B4): the routed memory "
        "is below dense RF ridge and MLP + replay on fresh-sample R2 at budgets >= 256 KiB (routing fragments data, "
        "H1 E4), and hash maps are worst. G3: the routed memory shows zero cross-cell interference by construction "
        "but its forgetting is not zero once cells saturate (effective rank = b in saturated cells)."),
    "refutation": ("G1 refuted if routed > max(hashmap, knn) on E-B2 sealed final accuracy at any budget (mean over "
                   "dev seeds, CI excluding equality) or routed <= rfridge at budgets >= 64 KiB. G2 refuted if routed "
                   ">= max(rfridge, replay) on E-B4 final R2 at >= 256 KiB. Budget violations (max persistent bytes "
                   "> budget) are excluded at that budget and listed."),
    "git_commit": commit,
    "architecture": {"memories": MEMS, "budget_rule": "src/clr/components/sparse_memory.py module docstring",
                     "tuned": sel, "tuning": "results/RES-G/g/tuning.json (tuning seed 100, budget 256 KiB)"},
    "environment": {"benchmark": "clr.bench E-B12 v1 with base E-B2 (calib: 2,000 facts, d_key 32, 10 classes) and "
                                 "base E-B4 (calib)", "setting": "task_free", "eval": EVAL,
                    "budgets_bytes": BUDGETS, "accounting": "E-B12 strict (max persistent bytes over evaluation rows)"},
    "seeds": {"dev": [0, 1], "sealed": 0},
    "budget": {"cpus": "48 only", "threads": 1, "wall_estimate_min": 60, "memory_gb": 2},
    "dependencies": {"python": "3.12.16", "numpy": "2.5.4", "scipy": "1.18.1", "torch": "2.14.1+cpu"},
    "train_command": ("cd research/continual_learning && PYTHONPATH=src taskset -c 48 env OMP_NUM_THREADS=1 "
                      "MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /workspace/venvs/clr/bin/python "
                      "-m clr.evalx.runner run experiments/RES-G-G/manifest.json"),
    "eval_command": ("cd research/continual_learning && PYTHONPATH=src /workspace/venvs/clr/bin/python "
                     "experiments/RES-G-G/analyze.py"),
    "expected_outputs": ["results/RES-G-G/<base>-<memory>-<budget>__s{0,1}/ (evalx cells)",
                         "results/RES-G/g/RESULTS_TABLES.md, results/RES-G/g/analysis.json"],
    "status": "registered",
    "deviations": [],
    "cells": cells,
}
with open(os.path.join(HERE, "manifest.json.tmp"), "w") as f:
    json.dump(m, f, indent=1)
os.replace(os.path.join(HERE, "manifest.json.tmp"), os.path.join(HERE, "manifest.json"))
print("cells", len(cells))
