"""Write and register the REHAB-A experiment manifests (before running). usage: python register.py A1 [A2 ...]"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import expkit
from expkit import EXPERIMENTS, REGISTRY, ROOT

from clr.evalx.registry import register


def code_digest() -> dict:
    out = {}
    for base in ("cam_rehab/common/camrehab", "cam_rehab/A/scripts"):
        for f in sorted(os.listdir(os.path.join(ROOT, base))):
            if f.endswith(".py"):
                with open(os.path.join(ROOT, base, f), "rb") as fh:
                    out[f"{base}/{f}"] = hashlib.sha256(fh.read()).hexdigest()
    return out


def deps() -> dict:
    import numpy
    import scipy
    import torch
    return {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": numpy.__version__,
            "scipy": scipy.__version__, "cam_live_copy": "cam_rehab/common/camlive_c8db8c48a (PROVENANCE.json)"}


COMMON_ARCH = {"model": "camrehab.model.CamResearchModel(ModelConfig()) — d_model 64, 2 layers, 4 heads, d_ff 128, 4 slots, "
                        "F 16, head hidden 64; CAM modules verbatim from c8db8c48a",
               "schedule": "camrehab.learner.ScheduleConfig() defaults = CAM Live values (cam_rehab/A/SYMBOLS.md §3)",
               "selection": "LCL rule with RestartBetting tests (predict/lcl.py verbatim), probe 0.1, experiment 0.15"}
ENV = {"env": "camrehab.envs.Evaluator: clr.worlds.WorldFamily(n_state 4, n_action 2, n_mech 8, leak 0.15, noise 0.02), "
              "directional-threshold objectives, 6 proposals, horizon 6, verification lag 2, sealed evaluator in the "
              "parent process, learner in a separate spawned process",
       "cpu": "taskset 102, 1 torch / BLAS thread"}

MANIFESTS = {
    "A1": {
        "exp_id": "CAM-REHAB-A1",
        "question": "Does the faithful CPU-sized research copy of CAM Live's learning stack reproduce the audit's failure "
                    "modes on controlled tasks: (a) near-zero-information per-decision LCL steps dominating summed core "
                    "step length and belief probe drift, (b) degradation across warm starts that the promotion gate does "
                    "not see (first promotion of every run has no baseline), (c) learned-policy authority alpha ~ 0, "
                    "plus weight-spectrum decline and random-walk displacement across runs?",
        "hypothesis": "In the sparse (live-like, unattainable objective) regime (a) and (c) reproduce: LCL per-decision "
                      "steps carry > 50 % of summed experiential step length with a weight-change / gradient-norm ratio "
                      "> 10x that of matured steps, and alpha = 0 in > 90 % of decisions. In the informative regime "
                      "(b) reproduces: at least one run-start promotion is granted while the independent evaluator "
                      "measures a drop of an earlier family's learned-policy normalised return or verified-outcome "
                      "AUROC below its historical best.",
        "refutation": "(a) refuted if the LCL share of summed experiential step length is <= 50 % in the sparse arm "
                      "(mean over seeds, 95 % CI excluding 50 %); (b) refuted if no run-start promotion coincides with "
                      "an independently measured drop > 0.1 normalised return (or > 0.05 AUROC) on an earlier family; "
                      "(c) refuted if alpha > 0 in > 50 % of sparse-arm decisions.",
        "architecture": {**COMMON_ARCH, "condition": "cam_live (faithful: betting-test authority)"},
        "environment": {**ENV, "arms": {"sparse": "regime sparse (tau beyond the state clip: success impossible, 'new' = success), "
                                                  "8 runs x 24 episodes, 4 families cycled",
                                        "informative": "regime informative, 8 runs x 40 episodes, families A,B,C,D,A,B,C,D"},
                        "independent_eval": "after every run, on all 4 families: 32 sealed held-out episodes with the "
                                            "ordinary and the learned (full-authority) policy, 48 sealed prediction states"},
        "seeds": {"dev": [0, 1, 2], "sealed": 0, "evaluator_streams": "7_000_000 + 1000*seed + arm (hash recorded per cell)"},
        "budget": {"cpu": "1 CPU (102)", "estimate": "~6 min per cell, 6 cells"},
        "train_command": "CAMREHAB_CPU=102 taskset -c 102 python cam_rehab/A/scripts/a1_lifetime.py --seeds 0,1,2 --arms sparse,informative",
        "eval_command": "python cam_rehab/A/scripts/analyze_a1.py",
        "expected_outputs": ["results/cam_rehab/A/CAM-REHAB-A1/<arm>/seed<k>/{result.json,logs/updates.jsonl,logs/promotions.jsonl,logs/decisions.jsonl,agent_final.pt,DONE.json}",
                             "results/cam_rehab/A/CAM-REHAB-A1/summary.json"],
    },
    "A2": {
        "exp_id": "CAM-REHAB-A2",
        "question": "Item 6 / Stage F: at matched decision budgets on controlled tasks with verified outcomes, which "
                    "learning condition improves verified decisions: frozen, context-only (in-context proxy), "
                    "retrieval-only, parametric (CAM research copy, fixed authority), combined, existing CAM "
                    "(betting-test authority) and parametric knowledge at its initial state? Item 7 data: prediction "
                    "accuracy and value calibration recorded at every checkpoint.",
        "hypothesis": "The parametric CAM copy at fixed authority improves held-out normalised return over frozen; "
                      "existing CAM (betting authority) does not differ from context-only because alpha stays ~0; "
                      "param_init does not differ from frozen-with-tilt noise.",
        "refutation": "Parametric not better than frozen (paired difference CI includes 0 at 120 episodes) refutes the "
                      "first part; cam_live differing from context-only (CI excludes 0) refutes the second.",
        "architecture": {**COMMON_ARCH, "conditions": ["frozen", "context", "retrieval", "parametric", "combined", "cam_live", "param_init"]},
        "environment": {**ENV, "protocol": "one informative family per seed (family index = seed), 120 learning episodes; "
                                            "evaluations at 0/30/60/90/120 episodes: 48 sealed held-out episodes "
                                            "(common random numbers) + 48 sealed prediction states"},
        "seeds": {"dev": [0, 1, 2, 3, 4], "sealed": 0, "evaluator_streams": "8_000_000 + seed"},
        "budget": {"cpu": "1 CPU (102)", "estimate": "~8 min per seed"},
        "train_command": "CAMREHAB_CPU=102 taskset -c 102 python cam_rehab/A/scripts/a2_usefulness.py --seeds 0,1,2,3,4",
        "eval_command": "python cam_rehab/A/scripts/analyze_a2.py",
        "expected_outputs": ["results/cam_rehab/A/CAM-REHAB-A2/<condition>/seed<k>/result.json",
                             "results/cam_rehab/A/CAM-REHAB-A2/summary.json"],
    },
    "A3": {
        "exp_id": "CAM-REHAB-A3",
        "question": "Item 5: direct functional plasticity. After a CAM-REHAB-A1 lifetime, does the aged CAM research copy "
                    "adapt to fresh controlled tasks (never-seen mechanism variants) as fast as a freshly initialised "
                    "copy, measured by learning-curve AUC of verified-outcome prediction, value ranking and held-out "
                    "decisions, and by a supervised fresh-target fitting probe through the whole network?",
        "hypothesis": "Aged models adapt more slowly (lower AUC) than fresh ones, more so after the sparse "
                      "(near-zero-target) lifetime.",
        "refutation": "Aged/fresh AUC ratio CI includes or exceeds 1 for all metrics.",
        "architecture": {**COMMON_ARCH, "learners": ["aged_sparse (A1 sparse final state incl. optimizer)",
                                                     "aged_informative (A1 informative final state)",
                                                     "fresh (new initialisation, seed 100+k)"],
                         "condition": "parametric (fixed authority 4) on the fresh tasks; faithful schedule"},
        "environment": {**ENV, "fresh_tasks": "families 40.. of the variant pool (disjoint from A1's 0-3), "
                                              "informative regime, 80 episodes, evaluation every 20",
                        "supervised_probe": "random-teacher targets on 512 decision inputs of the fresh family, 300 "
                                            "AdamW steps with CAM's recipe through all trainable parameters"},
        "seeds": {"dev": [0, 1, 2], "sealed": 0, "evaluator_streams": "8_500_000 + seed"},
        "budget": {"cpu": "1 CPU (102)", "estimate": "~5 min per (learner, seed)"},
        "train_command": "CAMREHAB_CPU=102 taskset -c 102 python cam_rehab/A/scripts/a3_plasticity.py --seeds 0,1,2",
        "eval_command": "python cam_rehab/A/scripts/analyze_a3.py",
        "expected_outputs": ["results/cam_rehab/A/CAM-REHAB-A3/<learner>/seed<k>/result.json",
                             "results/cam_rehab/A/CAM-REHAB-A3/summary.json"],
    },
    "A4": {
        "exp_id": "CAM-REHAB-A4",
        "question": "Item 9: which parameter groups (mapped to the ~86 M live parameters by module) contribute to useful "
                    "learning? Freeze (never trained), reset-to-init (after training) and remove (structural bypass or "
                    "provider removed) each group; measure verified-outcome prediction, value ranking and held-out "
                    "decisions.",
        "hypothesis": "Decision usefulness depends mainly on the value / verified heads and the decision-latent path "
                      "(trunk, encoders); auxiliary world / transition / fast-prior providers and the persistent-slot "
                      "machinery contribute nothing measurable.",
        "refutation": "A group whose freeze or removal lowers held-out normalised return or verified AUROC with a CI "
                      "excluding 0 contradicts 'contributes nothing' for that group.",
        "architecture": {**COMMON_ARCH, "condition": "parametric (fixed authority 4)",
                         "cells": "full; freeze:{tokenizer,core_blocks,core_state,encoders,trunk,feature_map,lcl_attend,lcl_value}; "
                                  "reset:<12 groups> (from the full model); remove:{lcl_attend,trunk,core_blocks,world,transition,"
                                  "fast_prior,lcl_verified,retention}"},
        "environment": {**ENV, "protocol": "one informative family per seed, 80 learning episodes, then 48 sealed "
                                            "held-out episodes (learned policy) + 48 prediction states"},
        "seeds": {"dev": [0, 1, 2], "sealed": 0, "evaluator_streams": "9_000_000 + seed"},
        "budget": {"cpu": "1 CPU (102)", "estimate": "~25 min per seed"},
        "train_command": "CAMREHAB_CPU=102 taskset -c 102 python cam_rehab/A/scripts/a4_ablation.py --seeds 0,1,2",
        "eval_command": "python cam_rehab/A/scripts/analyze_a4.py",
        "expected_outputs": ["results/cam_rehab/A/CAM-REHAB-A4/<cell>/seed<k>/result.json",
                             "results/cam_rehab/A/CAM-REHAB-A4/summary.json"],
    },
}


def main(which):
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    for k in which:
        m = dict(MANIFESTS[k])
        m.update(version=1, git_commit=commit, dependencies=deps(), status="registered",
                 deviations=["PROTOCOL §3 sealed seeds: the evaluator's private random streams are derived from a "
                             "fixed formula in the experiment script (listed under seeds.evaluator_streams), not from "
                             "a salt outside the repository; the learner process never receives them or any truth.",
                             "code is not committed at registration (only the coordinator commits); code_sha256 "
                             "under architecture identifies it"])
        m["architecture"] = {**m["architecture"], "code_sha256": code_digest()}
        d = os.path.join(EXPERIMENTS, m["exp_id"])
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "manifest.json")
        if not os.path.exists(path):
            with open(path + ".tmp", "w") as f:
                json.dump(m, f, indent=1, sort_keys=True)
            os.replace(path + ".tmp", path)
        print(k, register(path, registry=REGISTRY, actor="REHAB-A"))


if __name__ == "__main__":
    main(sys.argv[1:])
