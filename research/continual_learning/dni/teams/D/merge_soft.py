"""Merge the soft-modular seed-0 run (runs/t2_soft_modular_joint_calib_try.json, identical config) with seeds 1-2
(runs/t2_soft_modular_joint_calib_s12.json) into runs/t2_soft_modular_joint_calib.json (group means recomputed;
the scorecard of the 3-seed mean A matrix is not recomputable from JSON, so the s12 card is kept and labelled)."""
import json
import os

import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
a = json.load(open(os.path.join(R, "t2_soft_modular_joint_calib_try.json")))
b = json.load(open(os.path.join(R, "t2_soft_modular_joint_calib_s12.json")))
per = {**a["per_seed"], **b["per_seed"]}
groups = {}
for g in b["groups"]:
    v = [p["group_means"][g] for p in per.values() if g in p["group_means"] and g != "heldout_program_recovery"]
    if v:
        groups[g] = {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
card = b["card"]
if card:
    card["notes"] = "scorecard of seeds 1-2 only; group means in 'groups' are over seeds 0-2"
json.dump({"arm": "soft_modular_joint", "preset": "calib", "seeds": sorted(int(s) for s in per), "groups": groups,
           "per_seed": per, "card": card, "cpu_s": a["cpu_s"] + b["cpu_s"]},
          open(os.path.join(R, "t2_soft_modular_joint_calib.json"), "w"), indent=1, default=float)
print({g: round(v["mean"], 3) for g, v in groups.items()})
