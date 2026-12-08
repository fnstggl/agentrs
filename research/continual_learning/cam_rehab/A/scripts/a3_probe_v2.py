"""CAM-REHAB-A3 deviation 1: rerun of the supervised fresh-target probe with an exact log-domain BCE (v1 clamped
probabilities to [1e-6, 1 - 1e-6], which zeroes the gradient of a saturated value head: an artifact for the aged
sparse models whose values are ~1e-7). Same starting states, queries, targets, steps and recipe as v1.
Cells: results/cam_rehab/A/CAM-REHAB-A3/probe_v2/<learner>/seed<k>/.

usage: python a3_probe_v2.py --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import os

import expkit  # noqa: F401
from expkit import CPU, REAL_RESULTS, run_cell

from a3_plasticity import LEARNERS, teacher_targets
from camrehab.envs import EnvConfig, Evaluator
from camrehab.harness import LearnerHandle

EXP = "CAM-REHAB-A3"


def cell(learner: str, seed: int):
    def fn(d: str) -> dict:
        kw = {"seed": seed if learner != "fresh" else 100 + seed}
        if learner.startswith("aged"):
            arm = learner.split("_", 1)[1]
            kw["init_state"] = os.path.join(REAL_RESULTS, "CAM-REHAB-A1", arm, f"seed{seed}", "agent_final.pt")
        ev = Evaluator(EnvConfig(regime="informative", world_seed=1), n_families=1, sealed_seed=8_500_000 + seed,
                       family_offset=40 + seed)
        h = LearnerHandle("subprocess", "parametric", kw, cpu=CPU)
        q, _ = ev.prediction_queries(0, 512 + 128, key="probe")
        y = teacher_targets(q, seed)
        out = {"exp": EXP, "learner": learner, "seed": seed, "probe_version": 2,
               "probe": h.call("supervised_probe", {"queries": q, "targets": y, "n_train": 512, "steps": 300,
                                                    "seed": seed}),
               "sched_step": h.call("diagnostics", {})["counters"]}
        h.close()
        return out
    return fn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    for s in [int(x) for x in a.seeds.split(",")]:
        for L in LEARNERS:
            run_cell(EXP, f"probe_v2/{L}", s, cell(L, s))
