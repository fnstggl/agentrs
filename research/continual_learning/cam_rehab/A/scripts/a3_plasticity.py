"""CAM-REHAB-A3: direct functional plasticity (Part 6 item 5). Aged models (end of a CAM-REHAB-A1 lifetime, weights
+ optimizer moments + schedules) vs freshly initialised copies, on fresh controlled tasks of a NEW world (world_seed 1:
different parent structure and mechanism library), with CAM's faithful schedule and fixed authority, plus a supervised
fresh-target fitting probe through the whole network.

usage: python a3_plasticity.py --seeds 0,1,2 [--learners aged_sparse,aged_informative,fresh]
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import expkit  # noqa: F401
from expkit import CPU, REAL_RESULTS, SMOKE, atomic_json, run_cell

from camrehab.envs import EnvConfig, Evaluator
from camrehab.harness import LearnerHandle
from camrehab.metrics import prediction_metrics

EXP = "CAM-REHAB-A3"
LEARNERS = ["aged_sparse", "aged_informative", "fresh"]
N_EPISODES, EVAL_EVERY, EVAL_EPS, PRED_STATES = (80, 20, 32, 48) if not SMOKE else (4, 2, 4, 6)
PROBE_STEPS = 300 if not SMOKE else 10


def teacher_targets(queries, seed: int) -> np.ndarray:
    """Evaluator-side random teacher: y(obs, a, goal) = sigmoid(2.5 * MLP(x)) with fixed random weights."""
    r = np.random.default_rng(10_000 + seed)
    W1, b1 = r.standard_normal((12, 32)) / np.sqrt(12), r.standard_normal(32) * 0.3
    W2 = r.standard_normal(32) / np.sqrt(32)
    out = []
    for q in queries:
        obs = q["history"][-1]["obs"] if q["history"] else q["obs0"]
        X = np.stack([np.concatenate([obs, a, q["goal"]]) for a in q["cands"]])
        out.append(1 / (1 + np.exp(-2.5 * (np.tanh(X @ W1 + b1) @ W2))))
    return np.stack(out)


def cell(learner: str, seed: int):
    def fn(d: str) -> dict:
        kw = {"seed": seed if learner != "fresh" else 100 + seed}
        if learner.startswith("aged"):
            arm = learner.split("_", 1)[1]
            src = os.path.join(REAL_RESULTS, "CAM-REHAB-A1", arm, f"seed{seed}", "agent_final.pt")
            if not os.path.exists(os.path.join(os.path.dirname(src), "DONE.json")):
                raise RuntimeError(f"A1 {arm} seed{seed} not done")
            kw["init_state"] = src
        ev = Evaluator(EnvConfig(regime="informative", world_seed=1), n_families=1, sealed_seed=8_500_000 + seed,
                       family_offset=40 + seed)
        h = LearnerHandle("subprocess", "parametric", kw, cpu=CPU)
        out = {"exp": EXP, "learner": learner, "seed": seed, "family": ev.labels[0], "world_seed": 1,
               "sealed_hash": ev.sealed_hash(), "checkpoints": [], "train": []}
        # supervised probe first (on a copy: the agent itself is unchanged)
        q_probe, _ = ev.prediction_queries(0, 512 + 128, key="probe")
        out["probe"] = h.call("supervised_probe", {"queries": q_probe, "targets": teacher_targets(q_probe, seed),
                                                   "n_train": 512, "steps": PROBE_STEPS, "seed": seed})
        out["probe_reset_moments"] = h.call("supervised_probe", {"queries": q_probe, "targets": teacher_targets(q_probe, seed),
                                                                 "n_train": 512, "steps": PROBE_STEPS, "seed": seed,
                                                                 "keep_moments": False})
        q_act, _ = ev.prediction_queries(0, 64, key="act")
        out["activations_start"] = h.call("activation_stats", {"queries": q_act})
        out["weights_start"] = h.call("analyze", {})
        h.call("begin_run", {"run_id": "fresh_task", "family": ev.labels[0]})
        n = 0
        while True:
            row = {"episodes": n, "heldout": ev.heldout_eval(h, 0, EVAL_EPS, key="eval")}
            pe = ev.prediction_eval(h, 0, PRED_STATES, key="pred")
            row["pred"] = prediction_metrics(pe["truth"], pe["preds"])
            out["checkpoints"].append(row)
            atomic_json(os.path.join(d, "partial.json"), out)
            if n >= N_EPISODES:
                break
            out["train"] += ev.run_block(h, 0, EVAL_EVERY, stream="train")
            n += EVAL_EVERY
        out["activations_end"] = h.call("activation_stats", {"queries": q_act})
        h.call("dump", os.path.join(d, "logs"))
        h.close()
        return out
    return fn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--learners", default=",".join(LEARNERS))
    a = ap.parse_args()
    for s in [int(x) for x in a.seeds.split(",")]:
        for L in a.learners.split(","):
            run_cell(EXP, L, s, cell(L, s))
