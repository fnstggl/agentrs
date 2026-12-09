"""Manifests for IMPL-B's candidates (certgate, CRISP-lite), delivered after the baseline manifests were registered
(EVAL-P5). Same design as make_manifests.py: R5-TUNE-<FAM>-IMPLB (8 configurations per arm, dev seed 1000, same
selection rule) and R5-SCREEN-<FAM>-IMPLB with ``"sealed_namespace": "R5-SCREEN-<FAM>"`` so every candidate cell runs
on exactly the sealed episodes of the registered baseline manifest (paired comparisons). Families per IMPL-B's READY
files and reviews/R4/SUMMARY.md (proceed only on E-B7 / E-B3). Grids are the implementer's declared 8 (READY).

    PYTHONPATH=src python experiments/R5-PLAN/make_manifests_implb.py
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
import make_manifests as MM  # noqa: E402

READY = {"certgate": "src/clr/candidates/certgate/READY", "crisp": "src/clr/candidates/crisp/READY"}


def ready_arms() -> dict:
    out = {}
    for pkg, p in READY.items():
        d = json.load(open(os.path.join(MM.ROOT, p)))
        for arm, spec in d["arms"].items():
            out[arm] = {**spec, "ready": p}
    return out


ARMS_BY_FAM = {"EB7": ["certgate", "crisp-design", "crisp-posthoc100"],
               "EB3": ["certgate", "crisp-design", "crisp-posthoc100", "crisp-design-schema",
                       "crisp-posthoc100-schema"]}
SCHEMA_ONLY_MAIN = {"crisp-design-schema", "crisp-posthoc100-schema"}     # need descriptor columns: main variant only


def build(fam: str) -> tuple[dict, dict]:
    spec = ready_arms()
    tune_cells, screen_cells, arms_doc = [], [], {}
    for vname, fam_id, cfg, tuned_var in MM.FAMILIES[fam]:
        xl, ps = MM.x_layout(fam_id, cfg)
        is_control = vname != tuned_var
        for arm in ARMS_BY_FAM[fam]:
            if arm in SCHEMA_ONLY_MAIN and is_control:
                continue
            s = spec[arm]
            fixed = dict(s.get("fixed_kwargs") or {})
            if fixed.get("x_layout", "").startswith("<"):
                fixed["x_layout"] = xl
            ev = MM.eval_cfg(fam, arm, False, MM.BUDGET_SCREEN)
            ev["diagnostics_probe"] = True          # R5-DEC-6 (registry deviation 2026-12-09, before any cell ran)
            arms_doc[f"{vname}/{arm}"] = {"factory": s["factory"], "fixed_kwargs": fixed, "public_spec": ps,
                                          "budget_bytes": MM.BUDGET_SCREEN, "label": s["label"]}
            learner = {"factory": s["factory"], "kwargs": fixed, "seed_from_cell": True, "requires_ready": s["ready"]}
            if vname == tuned_var:
                for k, g in enumerate(s["grid"]):
                    tune_cells.append({"config": f"{vname}-{arm}-cfg{k}", "episode": MM.episode(fam_id, cfg),
                                       "learner": {**learner, "kwargs": {**fixed, **g}},
                                       "eval": MM.eval_cfg(fam, arm, True, MM.BUDGET_SCREEN), "thresholds": MM.L3,
                                       "role": s["label"],
                                       "tuning": {"variant": vname, "arm": arm, "config_id": f"cfg{k}",
                                                  "grid_kwargs": g}})
            screen_cells.append({"config": f"{vname}-{arm}", "episode": MM.episode(fam_id, cfg),
                                 "learner": {**learner, "tuned_from": {
                                     "path": f"results/R5/tuning/{fam}-IMPLB/SELECTION.json",
                                     "arm": f"{tuned_var}/{arm}"}},
                                 "eval": ev, "thresholds": MM.L3, "role": s["label"]})
    preds = MM.predictions_for(fam)
    arch = {"arms": arms_doc, "grids": {a: spec[a]["grid"] for a in ARMS_BY_FAM[fam]},
            "grid_source": "IMPL-B READY files (exactly 8 configurations per arm, R5-DEC-1/2)",
            "selection_rule": f"as R5-TUNE-{fam} (C.final_mean, argmax over 8, ties lowest index), dev seed "
                              f"{MM.TUNE_SEEDS}; controls reuse the main variant's selection; written by "
                              f"experiments/R5-PLAN/r5select.py to results/R5/tuning/{fam}-IMPLB/SELECTION.json",
            "pairing": f"sealed_namespace R5-SCREEN-{fam}: the same 5 paired sealed episodes as the baseline arms",
            "level3_thresholds": MM.L3, "frozen_predictions_tested": {k: v for k, v in preds.items()
                                                                      if k in ("CRISP",)},
            "frozen_predictions_source": MM.PRED_INDEX + " (CRISP: reviews/R3/SYN-WILD/PREDICTIONS.md)",
            "post_hoc_label": "crisp-posthoc100 uses ADV-EMP's 100-nat threshold chosen after seeing dev data: "
                              "labelled POST HOC in every table"}
    q = (f"Round-5 screening, IMPL-B candidates (certgate = RES-G certified gated features; CRISP-lite design rule "
         f"and post-hoc 100-nat rule; schema-conditional CRISP arms on E-B3 calib) on {fam}, paired with the "
         f"registered baseline arms of R5-SCREEN-{fam}: retention, acquisition, generalisation at measured bytes.")
    hyp = ("[HYP] H-R5-IMPLB-1 (RES-G E-B7, CRISP sealed E-B7): certgate and crisp-design keep phase 1 in E-B7 zero "
           "(phase1_forgetting_mean <= 0.05) while reaching phase2_final_mean >= 0.6, which no baseline arm does; "
           "H-R5-IMPLB-2: on E-B3 neither beats exact RF ridge on fresh / boundary / unseen_region by > 0.05. Frozen "
           "CRISP predictions (proxy: CRISP-lite is not W2-W4): " + json.dumps(arch["frozen_predictions_tested"]))
    refut = ("H-R5-IMPLB-1 refuted for an arm if its phase1_forgetting_mean 95% lower bound > 0.05 or its "
             "phase2_final_mean upper bound < 0.6; H-R5-IMPLB-2 refuted if an arm's paired difference to ridge has a "
             "95% lower bound > 0.05 on any of the three splits.")
    tune = MM.common(f"R5-TUNE-{fam}-IMPLB", fam, "Tuning (dev seed only) for " + q, hyp, refut,
                     {**arch, "role": "tuning only"}, {"dev": MM.TUNE_SEEDS, "sealed": 0},
                     len(tune_cells), 30.0 * len(tune_cells))
    tune["cells"] = tune_cells
    screen = MM.common(f"R5-SCREEN-{fam}-IMPLB", fam, q, hyp, refut, arch, {"dev": [], "sealed": MM.N_SEALED},
                       len(screen_cells) * MM.N_SEALED, 90.0 * len(screen_cells) * MM.N_SEALED)
    screen["cells"] = screen_cells
    screen["sealed_seed_scope"] = "paired"
    screen["sealed_namespace"] = f"R5-SCREEN-{fam}"
    for m in (tune, screen):
        m["deviations"] = [] if m is tune else [
            "2026-12-09 (before any cell ran): eval.diagnostics_probe = true on every screening cell (R5-DEC-6, "
            "read-only purity-checked diagnostics(x) for BC.2 certificate coverage; evalx CHANGELOG v1.4 item 10)"]
        m["registered_after"] = (f"R5-SCREEN-{fam} (baseline / IMPL-A arms) was registered first; IMPL-B delivered "
                                 "later; these manifests are registered before any of their cells runs")
    return tune, screen


def main() -> None:
    for fam in ("EB7", "EB3"):
        for m in build(fam):
            d = os.path.join(MM.ROOT, "experiments", m["exp_id"])
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, "manifest.json")
            if os.path.exists(p) and json.load(open(p)) != m:
                print(m["exp_id"], "exists and differs: not overwritten")
                continue
            with open(p + ".tmp", "w") as f:
                json.dump(m, f, indent=1, sort_keys=True)
            os.replace(p + ".tmp", p)
            print(m["exp_id"], len(m["cells"]), "cells", m["seeds"])


if __name__ == "__main__":
    main()
