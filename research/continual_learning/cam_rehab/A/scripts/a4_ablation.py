"""CAM-REHAB-A4: parameter-group ablations (Part 6 item 9): freeze (never trained), reset-to-init (after training),
remove (structural bypass / provider removed). Condition "parametric" (fixed authority 4), faithful schedule.

usage: python a4_ablation.py --seeds 0,1,2 [--cells full,freeze:trunk,...]
"""
from __future__ import annotations

import argparse
import os

import expkit  # noqa: F401
from expkit import CPU, SMOKE, atomic_json, run_cell

from camrehab.envs import EnvConfig, Evaluator
from camrehab.harness import LearnerHandle
from camrehab.metrics import prediction_metrics

EXP = "CAM-REHAB-A4"
GROUPS = ["tokenizer", "core_blocks", "core_state", "encoders", "trunk", "feature_map", "lcl_attend", "fast_prior",
          "lcl_value", "lcl_verified", "world", "transition"]
FREEZE = ["tokenizer", "core_blocks", "core_state", "encoders", "trunk", "feature_map", "lcl_attend", "lcl_value"]
REMOVE = ["lcl_attend", "trunk", "core_blocks", "world", "transition", "fast_prior", "lcl_verified", "retention"]
CELLS = ["full"] + [f"freeze:{g}" for g in FREEZE] + [f"remove:{x}" for x in REMOVE]
N_EPISODES, EVAL_EPS, PRED_STATES = (80, 48, 48) if not SMOKE else (4, 4, 6)


def agent_kw(cell: str, seed: int) -> dict:
    kw = {"seed": seed, "sched_cfg": {}, "model_cfg": {}}
    kind, _, g = cell.partition(":")
    if kind == "freeze":
        kw["sched_cfg"]["frozen_groups"] = [g]
    elif kind == "remove":
        if g in ("lcl_attend", "trunk"):
            kw["removed"] = (g,)
        elif g == "core_blocks":
            kw["model_cfg"]["n_layers"] = 0
        elif g in ("world", "transition", "fast_prior"):
            kw["sched_cfg"]["disabled_providers"] = ["world_model" if g == "world" else g]
        elif g == "lcl_verified":
            kw["removed"] = ("lcl_verified",)
            kw["sched_cfg"]["w_verified"] = 0.0
        elif g == "retention":
            kw["sched_cfg"]["retention"] = False
    return kw


def evaluate(ev, h) -> dict:
    he = ev.heldout_eval(h, 0, EVAL_EPS, key="eval", policy="learned")
    pe = ev.prediction_eval(h, 0, PRED_STATES, key="pred")
    return {"heldout": he, "pred": prediction_metrics(pe["truth"], pe["preds"])}


def cell(c: str, seed: int):
    def fn(d: str) -> dict:
        ev = Evaluator(EnvConfig(regime="informative"), n_families=1, sealed_seed=9_000_000 + seed,
                       family_offset=20 + seed)
        h = LearnerHandle("subprocess", "parametric", agent_kw(c, seed), cpu=CPU)
        out = {"exp": EXP, "cell": c, "seed": seed, "family": ev.labels[0], "sealed_hash": ev.sealed_hash(),
               "params": h.call("diagnostics", {})["params"]}
        out["init"] = evaluate(ev, h)
        h.call("begin_run", {"run_id": "run0", "family": ev.labels[0]})
        out["train"] = ev.run_block(h, 0, N_EPISODES, stream="train")
        out["trained"] = evaluate(ev, h)
        out["counters"] = h.call("diagnostics", {})["counters"]
        if c == "full":
            path = os.path.join(d, "agent_trained.pt")
            h.call("save", path)
            out["reset"] = {}
            for g in GROUPS:
                h.call("load", path)
                n = h.call("reset_groups", {"groups": [g]})
                out["reset"][g] = {**evaluate(ev, h), **n}
                atomic_json(os.path.join(d, "partial.json"), out)
        h.call("dump", os.path.join(d, "logs"))
        h.close()
        return out
    return fn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--cells", default=",".join(CELLS))
    a = ap.parse_args()
    for s in [int(x) for x in a.seeds.split(",")]:
        for c in a.cells.split(","):
            run_cell(EXP, c, s, cell(c, s))
