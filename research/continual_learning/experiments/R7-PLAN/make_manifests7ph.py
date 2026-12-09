"""Generate the Round-7 POST-HOC manifests (R7-DEC-1, reviews/R7/PLAN.md §8). Written after partial R7-CONF-EB4 sealed
results showed that routeL's registered selection (tau 1.1, chosen on 2 dev seeds) merges two mechanisms into one
route on some episodes, and that replayLx's selection again sat at the most-steps corner of its grid:

  R7-TUNE-EB4PH    dev seeds 3000-3009 (never used before), E-B4 calib, 2 MiB: routeL on the SAME registered grid
                   (tau 0.5 / 0.8 / 1.1 / 1.4 x RF scale 0.5 / 1.0, lam 1); replayLx2 = replayL with steps_per_batch
                   16 / 32 / 64 / 128 x lr 1e-3 / 3e-3, replay batch 64 (8 configurations each)
  R7-CONF-EB4PH    E-B4 calib, 20 NEW paired sealed seeds (namespace R7-EB4-CALIB-PH): cand-mech-layout, replayL,
                   knnL, routeL-ph, replayLx2-ph at 2 MiB

    PYTHONPATH=src python experiments/R7-PLAN/make_manifests7ph.py
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_manifests7 as M7  # noqa: E402

TUNE_SEEDS = list(range(3000, 3010))
SELPH = "results/R7-EB4/tuning/EB4PH/SELECTION.json"
PREDPH = "reviews/R7/PREDICTIONS_PH.json"
REPLAYLX2_GRID = [{"lr": lr, "replay_batch": 64, "steps_per_batch": s} for s in (16, 32, 64, 128) for lr in (1e-3, 3e-3)]
PH_GRIDS = {"routeL": M7.ROUTEL_GRID, "replayLx2": REPLAYLX2_GRID}
DEV = ("R7-DEC-1 (POST HOC, declared before any R7-*-PH cell ran): after partial R7-CONF-EB4 sealed results "
       "(routeL 0.78 on one seed, 0.95-0.97 on others) and an exploratory dev-seed diagnostic "
       "(experiments/R7-PLAN/diag_routes_dev.py, dev seeds 2000-2039: at tau 1.1 routeL ends with fewer routes than "
       "mechanisms and one route mixes two mechanisms on most episodes), routeL is re-tuned on 10 fresh dev seeds "
       "(3000-3009) over its UNCHANGED registered grid, and, so that the layout-given replay gets the same second "
       "chance, replayL is re-tuned with more optimisation (steps_per_batch 16 / 32 / 64 / 128; replayLx's selection "
       "sat at the most-steps corner of its grid). Both are confirmed on 20 NEW sealed seeds against the unchanged "
       "candidate and R6 baselines. Labelled post hoc everywhere; the registered R7 verdicts are unchanged.")


def ph_lay_cell(arm: str, B: int, xl: str, ps: dict) -> tuple[dict, dict]:
    if arm == "routeL-ph":
        c, doc = M7.lay_cell("EB4", "routeL", B, xl, ps)
        tuned = {"path": SELPH, "arm": "calib/routeL"}
    else:
        c, doc = M7.lay_cell("EB4", "replayLx", B, xl, ps)
        tuned = {"path": SELPH, "arm": "calib/replayLx2"}
    c["learner"]["tuned_from"] = tuned
    doc["tuned_from"] = tuned
    c["config"] = f"{M7.BL(B)}-{arm}"
    c["role"] = f"POST HOC (R7-DEC-1) layout-given {arm} sized at {M7.BL(B)}"
    return c, doc


def build_tune() -> dict:
    xl, ps = M7.MM.x_layout("E-B4", {})
    B = 2 * M7.MIB
    cells, arms_doc = [], {}
    for arm, grid in PH_GRIDS.items():
        base, _ = M7.lay_cell("EB4", "routeL" if arm == "routeL" else "replayLx", B, xl, ps)
        kw, fac = base["learner"]["kwargs"], base["learner"]["factory"]
        arms_doc[f"calib/{arm}"] = {"factory": fac, "fixed_kwargs": kw, "public_spec": ps, "budget_bytes": B}
        for k, g in enumerate(grid):
            cells.append({"config": f"calib-{arm}-cfg{k}", "episode": M7.MM.episode("E-B4", {}),
                          "learner": {"factory": fac, "kwargs": {**kw, **g}, "seed_from_cell": True},
                          "eval": M7.MM.eval_cfg("EB4", "replay", True, B), "thresholds": M7.MM.L3,
                          "role": f"POST HOC tuning of {arm} (R7-DEC-1)",
                          "tuning": {"variant": "calib", "arm": arm, "config_id": f"cfg{k}", "grid_kwargs": g}})
    arch = {"arms": arms_doc, "grids": PH_GRIDS,
            "selection_rule": "per arm: argmax over the 8 configurations of the mean C.final_mean over dev seeds "
                              f"{TUNE_SEEDS[0]}-{TUNE_SEEDS[-1]} (failed = -inf; ties lowest index); written once by "
                              f"experiments/R7-PLAN/r7select.py EB4PH to {SELPH}",
            "role": "POST HOC tuning only (dev seeds); never reported as a result"}
    m = M7.common("R7-TUNE-EB4PH", "POST HOC (R7-DEC-1) re-tuning of routeL and of a longer-optimised replayL on 10 "
                  "fresh dev seeds, E-B4 calib, 2 MiB.", "[HYP] none (tuning).", "not applicable (tuning only).",
                  arch, {"dev": TUNE_SEEDS, "sealed": 0}, len(cells) * len(TUNE_SEEDS),
                  20.0 * len(cells) * len(TUNE_SEEDS), [DEV, M7.DEVIATIONS[1]])
    m["cells"] = cells
    m["dependencies"]["r7_predictions_sha256"] = None
    return m


def build_conf() -> dict:
    xl, ps = M7.MM.x_layout("E-B4", {})
    B = 2 * M7.MIB
    cells, arms_doc = [], {}
    for cd in (M7.cand_cell("EB4", "cand-mech-layout", B, {}), M7.lay_cell("EB4", "replayL", B, xl, ps),
               M7.lay_cell("EB4", "knnL", B, xl, ps), ph_lay_cell("routeL-ph", B, xl, ps),
               ph_lay_cell("replayLx2-ph", B, xl, ps)):
        c, doc = cd
        cells.append(c)
        arms_doc[c["config"]] = doc
    pred = json.load(open(os.path.join(M7.ROOT, PREDPH)))
    arch = {"arms": arms_doc, "family_variant": f"E-B4 calib {{}} (x_layout {xl!r})", "budgets_bytes": [B],
            "hyperparameters": f"routeL-ph / replayLx2-ph: {SELPH} (R7-TUNE-EB4PH); others as R7-CONF-EB4",
            "primary_score": "final_mean (C.final_mean over learned capabilities, sealed split)",
            "verdict_rule": "reviews/R7/PLAN.md §5", "level3_thresholds": M7.MM.L3,
            "frozen_predictions": [p["id"] for p in pred["predictions"]],
            "frozen_predictions_source": f"{PREDPH} (sha256 in dependencies.r7_predictions_sha256)",
            "pairing": "sealed_seed_scope paired, sealed_namespace R7-EB4-CALIB-PH (new HMAC inputs)"}
    q = ("POST HOC (R7-DEC-1) confirmation on E-B4 calib: with routeL re-tuned on 10 fresh dev seeds and the "
         "layout-given replay given more optimisation, does either reach or beat mech-layout on 20 new sealed seeds?")
    hyp = "[HYP] frozen predictions (reviews/R7/PREDICTIONS_PH.json): " + "; ".join(
        f"{p['id']}: {p['statement']}" for p in pred["predictions"])
    refut = "As R7-CONF-EB4 (PLAN.md §5); every result of this experiment is labelled post hoc."
    m = M7.common("R7-CONF-EB4PH", q, hyp, refut, arch, {"dev": [], "sealed": 20}, len(cells) * 20, 30.0 * len(cells)
                  * 20, [DEV, M7.DEVIATIONS[1]])
    m["dependencies"]["r7_predictions_sha256"] = M7.sha_file(PREDPH)
    m["cells"] = cells
    m["sealed_seed_scope"] = "paired"
    m["sealed_namespace"] = "R7-EB4-CALIB-PH"
    return m


def main() -> None:
    for m in (build_tune(), build_conf()):
        d = os.path.join(M7.ROOT, "experiments", m["exp_id"])
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "manifest.json")
        if os.path.exists(p) and json.load(open(p)) != m:
            print(f"{m['exp_id']}: manifest exists and differs: NOT overwritten (deviation needed)")
            continue
        with open(p + ".tmp", "w") as f:
            json.dump(m, f, indent=1, sort_keys=True)
        os.replace(p + ".tmp", p)
        print(m["exp_id"], len(m["cells"]), "cells x seeds", m["seeds"])


if __name__ == "__main__":
    main()
