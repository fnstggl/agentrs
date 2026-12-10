"""Generate the Round-7 POST-HOC R7-DEC-2 manifests (reviews/R7/PLAN.md §9): routeL with the R7-DEC-1 re-selection
(results/R7-EB4/tuning/EB4PH/SELECTION.json, tau 0.8) on the SAME sealed seeds as the registered hard_cue and long-stream
experiments (sealed_namespace R7-EB4-HARDCUE / R7-EB4-LONG), so every cell pairs with the registered arms:

  R7-CONF-EB4HPH     E-B4 hard_cue, 10 sealed seeds, 2M-routeL-ph
  R7-CONF-EB4LONGPH  E-B4 n_tasks 480, 10 sealed seeds, 1M-routeL-ph and 16M-routeL-ph

    PYTHONPATH=src python experiments/R7-PLAN/make_manifests7ph2.py
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_manifests7 as M7  # noqa: E402
import make_manifests7ph as PH  # noqa: E402

PREDPH2 = "reviews/R7/PREDICTIONS_PH2.json"
DEV2 = ("R7-DEC-2 (POST HOC, declared before any R7-CONF-*PH cell of this kind ran): the registered hard_cue result "
        "routeL - mech-layout -0.031 [-0.052, -0.010] used routeL's registered tau 1.1, which R7-DEC-1 showed merges "
        "mechanisms; to separate 'weak cue' from 'route merges', routeL with the R7-DEC-1 selection (tau 0.8, chosen on "
        "dev seeds 3000-3009) runs on the same sealed seeds as the registered hard_cue and long-stream arms (shared "
        "sealed namespaces, paired). Labelled post hoc; the registered verdicts are unchanged.")


def build(var: str, exp_id: str, budgets: list) -> dict:
    d = M7.VARIANTS[var]
    xl, ps = M7.MM.x_layout("E-B4", d["cfg"])
    cells, arms_doc = [], {}
    for B in budgets:
        c, doc = PH.ph_lay_cell("routeL-ph", B, xl, ps)
        c["episode"] = M7.MM.episode("E-B4", d["cfg"])
        cells.append(c)
        arms_doc[c["config"]] = doc
    pred = json.load(open(os.path.join(M7.ROOT, PREDPH2)))
    mine = [p for p in pred["predictions"] if p["family"] == var]
    arch = {"arms": arms_doc, "family_variant": f"{d['name']} {json.dumps(d['cfg'])} (x_layout {xl!r})",
            "budgets_bytes": budgets, "hyperparameters": f"{PH.SELPH} (R7-TUNE-EB4PH)",
            "primary_score": "final_mean (C.final_mean over learned capabilities, sealed split)",
            "verdict_rule": "reviews/R7/PLAN.md §5", "level3_thresholds": M7.MM.L3,
            "frozen_predictions": [p["id"] for p in mine],
            "frozen_predictions_source": f"{PREDPH2} (sha256 in dependencies.r7_predictions_sha256)",
            "pairing": f"sealed_seed_scope paired, sealed_namespace {d['ns']} (SHARED with R7-CONF-{var}: same episodes)"}
    q = (f"POST HOC (R7-DEC-2) on {d['name']}: with the re-selected route threshold, does routeL still lose to / tie "
         "the registered arms on the same sealed seeds?")
    hyp = "[HYP] frozen predictions (reviews/R7/PREDICTIONS_PH2.json): " + "; ".join(
        f"{p['id']}: {p['statement']}" for p in mine)
    m = M7.common(exp_id, q, hyp, "As R7-CONF-EB4 (PLAN.md §5); labelled post hoc.", arch,
                  {"dev": [], "sealed": d["n"]}, len(cells) * d["n"], 120.0 * len(cells) * d["n"],
                  [DEV2, M7.DEVIATIONS[1]])
    m["dependencies"]["r7_predictions_sha256"] = M7.sha_file(PREDPH2)
    m["cells"] = cells
    m["sealed_seed_scope"] = "paired"
    m["sealed_namespace"] = d["ns"]
    return m


def main() -> None:
    for m in (build("EB4H", "R7-CONF-EB4HPH", [2 * M7.MIB]),
              build("EB4LONG", "R7-CONF-EB4LONGPH", [M7.MIB, 16 * M7.MIB])):
        dd = os.path.join(M7.ROOT, "experiments", m["exp_id"])
        os.makedirs(dd, exist_ok=True)
        p = os.path.join(dd, "manifest.json")
        if os.path.exists(p) and json.load(open(p)) != m:
            print(f"{m['exp_id']}: manifest exists and differs: NOT overwritten")
            continue
        with open(p + ".tmp", "w") as f:
            json.dump(m, f, indent=1, sort_keys=True)
        os.replace(p + ".tmp", p)
        print(m["exp_id"], [c["config"] for c in m["cells"]], m["seeds"])


if __name__ == "__main__":
    main()
