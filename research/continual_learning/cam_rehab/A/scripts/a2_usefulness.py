"""CAM-REHAB-A2: decision usefulness at matched decision budgets (Part 6 item 6, Part 5 §30 Stage F) and the item-7
data (prediction accuracy / value calibration / behaviour at every checkpoint).

usage: python a2_usefulness.py --seeds 0,1,2,3,4 [--conds frozen,context,...]
"""
from __future__ import annotations

import argparse
import os

import expkit  # noqa: F401
from expkit import CPU, SMOKE, atomic_json, run_cell

from camrehab.envs import EnvConfig, Evaluator
from camrehab.harness import LearnerHandle
from camrehab.metrics import prediction_metrics

EXP = "CAM-REHAB-A2"
CONDS = ["frozen", "context", "retrieval", "parametric", "combined", "cam_live", "param_init"]
N_EPISODES, EVAL_EVERY, EVAL_EPS, PRED_STATES = (120, 30, 48, 48) if not SMOKE else (4, 2, 4, 6)


def cell(cond: str, seed: int):
    def fn(d: str) -> dict:
        ev = Evaluator(EnvConfig(regime="informative"), n_families=1, sealed_seed=8_000_000 + seed, family_offset=seed)
        h = LearnerHandle("subprocess", cond, {"seed": seed}, cpu=CPU)
        out = {"exp": EXP, "cond": cond, "seed": seed, "family": ev.labels[0], "sealed_hash": ev.sealed_hash(),
               "env": ev.cfg.to_dict(), "checkpoints": [], "train": []}
        h.call("begin_run", {"run_id": "run0", "family": ev.labels[0]})
        n = 0
        while True:
            row = {"episodes": n, "heldout": ev.heldout_eval(h, 0, EVAL_EPS, key="eval", policy="ordinary")}
            if cond in ("cam_live",):
                row["heldout_learned"] = ev.heldout_eval(h, 0, EVAL_EPS, key="eval", policy="learned")
            pe = ev.prediction_eval(h, 0, PRED_STATES, key="pred")
            row["pred"] = prediction_metrics(pe["truth"], pe["preds"])
            row["diag"] = h.call("diagnostics", {})
            out["checkpoints"].append(row)
            atomic_json(os.path.join(d, "partial.json"), out)
            if n >= N_EPISODES:
                break
            res = ev.run_block(h, 0, EVAL_EVERY, stream="train")
            out["train"] += res
            n += EVAL_EVERY
        out["end_promotion"] = h.call("end_run", {})
        h.call("dump", os.path.join(d, "logs"))
        h.close()
        return out
    return fn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--conds", default=",".join(CONDS))
    a = ap.parse_args()
    for s in [int(x) for x in a.seeds.split(",")]:
        for c in a.conds.split(","):
            run_cell(EXP, c, s, cell(c, s))
