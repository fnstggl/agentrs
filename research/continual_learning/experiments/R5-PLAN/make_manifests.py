"""Generate the Round-5 manifests (EVAL-P5): R5-TUNE-<FAM> (dev tuning seeds, declared grids) and R5-SCREEN-<FAM>
(5 sealed seeds, paired across arms and controls, tuned hyper-parameters resolved from the tuning SELECTION files).

    PYTHONPATH=src python experiments/R5-PLAN/make_manifests.py            # writes experiments/R5-*/manifest.json
Registration (hash-chained, before any run): python -m clr.evalx.registry register <manifest> --runnable --actor EVAL-P5

Everything a reader needs to audit the design is in each manifest: arms, byte rule and the resulting knobs, grids,
selection rule, evaluation configuration, Level-3 thresholds, and the frozen predictions each run tests
(reviews/R5/predictions/PREDICTIONS_INDEX.json, verbatim, by id).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))

from clr.baselines.grids import GRIDS  # noqa: E402
from clr.baselines.sizing import size_for_budget  # noqa: E402
from clr.bench import make  # noqa: E402
from clr.evalx.episodes import public_spec  # noqa: E402
from clr.evalx.registry import evalx_digest  # noqa: E402

GIT = "1342da21a93b0c4c387fed3497a066abf01050e9"
MIB = 1 << 20
BUDGET_SCREEN = MIB                                   # B* (REX's default budget; ADV-FAIR O1)
TUNE_SEEDS = [1000]                                  # one dev tuning seed per family (compute; equal for every arm)
N_SEALED = 5
L3 = {"L3_mean": 0.005, "L3_worst": 0.02, "plasticity_ratio": 0.95, "acquired_frac": 0.5}
EB8_H1000 = {"n_shifts": 1000, "n_new_mech": 8, "p_new": 0.01, "delay_min": 100}
EB12_BASE = {"base": "E-B4", "base_config": {"n_tasks": 480}}       # 30,720 rows >= 4 x the 1 MiB replay buffer
BASE_ARMS = ["replay", "derpp", "ridge", "ridge_disc", "knn", "fresh", "joint"]
CAND_ARMS = ["rex0", "rexc", "v0p", "v1"]
SCHEMA_ARMS = ["v0p_schema", "v1_schema"]
SIZED = {"replay", "derpp", "ridge", "ridge_disc", "knn", "fresh", "hashmap"}
BOUNDARY_ARMS = {"fresh", "joint"}
REFERENCE_ARMS = {"fresh", "joint"}                  # not run on control variants (compute)
# arm -> (factory, READY marker or None, label)
FACTORY = {a: ("clr.baselines:build", None, "baseline") for a in BASE_ARMS + ["hashmap", "mech"]}
FACTORY.update({
    "rex0": ("clr.candidates.rex:build_rex0", "src/clr/candidates/rex/READY", "candidate REX-0 (main)"),
    "rexc": ("clr.candidates.rex:build_rexc", "src/clr/candidates/rex/READY", "candidate REX-C (main)"),
    "v0p": ("clr.candidates.vcen:build_v0p", "src/clr/candidates/vcen/READY", "candidate VCEN V0+ (main, schema-free)"),
    "v1": ("clr.candidates.vcen:build_v1", "src/clr/candidates/vcen/READY", "candidate VCEN V1 (main, schema-free)"),
    "v0p_schema": ("clr.candidates.vcen:build_v0p_schema", "src/clr/candidates/vcen/READY",
                   "candidate VCEN V0+ SCHEMA-CONDITIONAL (privileged declared structure)"),
    "v1_schema": ("clr.candidates.vcen:build_v1_schema", "src/clr/candidates/vcen/READY",
                  "candidate VCEN V1 SCHEMA-CONDITIONAL (privileged declared structure)"),
})
# ablations: (label, base arm whose selection they reuse, factory key, fixed kwargs, families or None = all)
ABLATIONS = [("v1-routoff", "v1", "v1", {"routability": "off"}, None),
             ("rex0-gateoff", "rex0", "rex0", {"gate": "off"}, {"EB8", "EB12"}),
             ("rexc-design", "rexc", "rexc_design", {}, {"EB6"})]
FACTORY["rexc_design"] = ("clr.candidates.rex:build_rexc_design", "src/clr/candidates/rex/READY",
                          "ablation REX-C faithful design components")
PRED_INDEX = "reviews/R5/predictions/PREDICTIONS_INDEX.json"

# family -> variants (name, bench family, config, tuned_from variant, schedule, x_layout for mech or None)
FAMILIES = {
    "EB1": [("calib", "E-B1", {}, "calib")],
    "EB3": [("calib", "E-B3", {}, "calib"), ("nodesc", "E-B3", {"descriptor": "none"}, "calib")],
    "EB4": [("calib", "E-B4", {}, "calib"), ("nocue", "E-B4", {"cue_mode": "none"}, "calib")],
    "EB5": [("history", "E-B5", {"level": "history"}, "history"),
            ("indist", "E-B5", {"level": "indistinguishable"}, "history")],
    "EB6": [("calib", "E-B6", {}, "calib")],
    "EB7": [("zero", "E-B7", {}, "zero"), ("overlap", "E-B7", {"history_mode": "overlap"}, "zero")],
    "EB8": [("h1000", "E-B8", EB8_H1000, "h1000")],
    "EB9": [("calib", "E-B9", {}, "calib"), ("noctx", "E-B9", {"context": "none"}, "calib")],
    "EB12": [("long", "E-B12", EB12_BASE, None)],
}
SCHEDULE = {"EB1": "segments", "EB3": "segments", "EB4": "segments", "EB5": "eval_points", "EB6": "eval_points",
            "EB7": "segments", "EB8": "eval_points", "EB9": "segments", "EB12": "eval_points"}
CURVE_POINTS = {"EB8": 2, "EB12": 2}
JOINT_RETRAIN_EVERY = {"EB5": 10, "EB8": 50}          # boundaries between joint retrains (others: every boundary)
MECH = {"EB4": True, "EB5": True, "EB6": True, "EB9": True}
SELECT_METRIC = {"EB6": "F.current_regime_mean"}     # default "C.final_mean"
E_B12_BUDGETS = [("64K", 64 * 1024), ("256K", 256 * 1024), ("1M", MIB)]
E_B12_ARMS = ["replay", "derpp", "ridge", "knn"]

BASELINE_HYP = {
    "EB1": "[HYP] H-R5-EB1-1: exact RF ridge at 1 MiB (D ~ 360) has mean forgetting <= 0.005 on ordinary tasks but "
           "low_energy_final_mean < 0.5 (BENCH calibration: -0.324 at D = 512); H-R5-EB1-2: MLP+replay and DER++ "
           "have low_energy_final_mean < 0.",
    "EB3": "[HYP] H-R5-EB3-1: unprotected exact RF ridge is the best baseline on the sealed, boundary and "
           "unseen_region splits (RES-F); H-R5-EB3-2: removing the descriptor (nodesc) lowers every arm's "
           "novel_zero_shot.",
    "EB4": "[HYP] H-R5-EB4-1: every monolithic baseline has novelslot_mean <= 0.1 (BENCH: ridge -0.259, replay "
           "-0.214); H-R5-EB4-2: RES-E mech with the public typed layout has novelslot_mean > mech without layout "
           "(RES-E dev 0.879 vs 0.085); H-R5-EB4-3 (control): on nocue no arm exceeds the Bayes ceiling. E-B11 "
           "(persistence) is tested by this manifest's kill-and-restart checks (E-B11's default base is E-B4 calib).",
    "EB5": "[HYP] H-R5-EB5-1: on history every baseline's regime_final_mean < 0.6 (Bayes ~ 1.0); H-R5-EB5-2 "
           "(control): on indist no arm exceeds the Bayes ceiling (calibration 0.229) by more than 0.02.",
    "EB6": "[HYP] H-R5-EB6-1: discounted RF ridge has current_regime_final >= MLP+replay (ADV-FAIR dev 0.976 vs "
           "0.730); H-R5-EB6-2: no baseline has savings >= 0.6.",
    "EB7": "[HYP] H-R5-EB7-1: in zero mode every baseline except joint forgets phase 1 (phase1_forgetting_mean > 0.2); "
           "H-R5-EB7-2: in overlap mode no arm reaches both phase-1 forgetting <= 0.05 and phase2_final_mean >= 0.8.",
    "EB8": "[HYP] H-R5-EB8-1: MLP+replay acq_minus_fresh_mean > exact RF ridge's (BENCH: +0.364 vs -0.018); "
           "H-R5-EB8-2: exact RF ridge acq_new_mech < MLP+replay's.",
    "EB9": "[HYP] H-R5-EB9-1: no baseline has novel_zero_shot >= 0.5; H-R5-EB9-2: on noctx RES-E mech with layout "
           "loses most of its novel-composition advantage.",
    "EB12": "[HYP] H-R5-EB12-1: MLP+replay final_mean >= exact RF ridge final_mean at every budget (BENCH E-B12 "
            "sweep, base E-B4 calib); H-R5-EB12-2: kNN and replay bind (buffer < stream) at all three budgets.",
}
FAMILY_IDS = {"EB1": ["E-B1"], "EB3": ["E-B3"], "EB4": ["E-B4", "E-B11"], "EB5": ["E-B5"], "EB6": ["E-B6"],
              "EB7": ["E-B7"], "EB8": ["E-B8"], "EB9": ["E-B9"], "EB12": ["E-B12"]}


def predictions_for(fam: str) -> dict:
    P = json.load(open(os.path.join(ROOT, PRED_INDEX)))
    out: dict = {}
    for p in P:
        fams = p["family"] if isinstance(p["family"], list) else [p["family"]]
        if any(isinstance(f, dict) and f.get("family") in FAMILY_IDS[fam] for f in fams):
            out.setdefault(p["design"], []).append(f"{p['id']}[{p.get('screening_testable')}]")
    return out


def pred_sha() -> str:
    return hashlib.sha256(open(os.path.join(ROOT, PRED_INDEX), "rb").read()).hexdigest()


def x_layout(fam_id: str, cfg: dict):
    ep = make(fam_id, cfg, seed=0)
    return ep.public_info.get("x_layout"), public_spec(ep)


def eval_cfg(fam: str, arm: str, tuning: bool, budget=None) -> dict:
    ev = {"setting": "boundaries" if arm in BOUNDARY_ARMS else "task_free", "schedule": SCHEDULE[fam],
          "eval_batch": 64, "curve_points": CURVE_POINTS.get(fam, 4), "measure_bytes": "every_row",
          "budget_bytes": budget, "budget_basis": "state", "recovery_budget_events": 0}
    if fam == "EB6":
        ev["prequential_every"] = 1
    if tuning:
        ev.update({"single_per_cap": 0, "canaries_per_row": 4, "persistence": [], "fresh_reference": False,
                   "purity_probe": 8, "measure_bytes": "final"})
    else:
        ev.update({"single_per_cap": 4, "canaries_per_row": 16, "persistence": ["mid", "final"],
                   "fresh_reference": arm not in BOUNDARY_ARMS})
    return ev


def arm_kwargs(fam: str, arm: str, ps: dict, budget: int) -> dict:
    kw = {"arm": arm}
    if arm in SIZED:
        kw.update(size_for_budget(ps, arm, budget))
    if arm == "joint":
        kw.update({"hidden": [128, 128], "retrain_every": JOINT_RETRAIN_EVERY.get(fam, 1)})
    return kw


def episode(fam_id: str, cfg: dict) -> dict:
    return {"factory": "clr.bench:make", "kwargs": {"family": fam_id, "config": cfg}}


def common(exp_id: str, fam: str, question: str, hyp: str, refut: str, arch: dict, seeds: dict, n_cells: int,
           cpu_s: float) -> dict:
    return {
        "exp_id": exp_id, "version": 1, "question": question, "hypothesis": hyp, "refutation": refut,
        "git_commit": GIT, "architecture": arch,
        "environment": {"generator": "clr.bench (BENCH, VERSION 1 of every family)",
                        "evaluator": "clr.evalx v1.4 (process-separated learner, uid isolation when root)",
                        "threads": 1, "cpus": "48,51,52,54 (EVAL-P5 lane)",
                        "learner_pycache": "read-only prefix (CHANGELOG v1.4 item 8), results unaffected"},
        "seeds": seeds,
        "budget": {"cells": n_cells, "est_cpu_hours": round(cpu_s / 3600.0, 2), "max_parallel_processes": 4,
                   "per_cell_timeout_s": 3600},
        "dependencies": {"python": "3.12", "numpy/scipy/torch": "/workspace/venvs/clr (torch 2.14.1+cpu)",
                         "evalx_digest_at_generation": evalx_digest(),
                         "predictions_index_sha256": pred_sha()},
        "train_command": f"CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> "
                         f"python -m clr.evalx.runner run experiments/{exp_id}/manifest.json --actor EVAL-P5 "
                         f"[--only <regex>]",
        "eval_command": "the evaluator scores inside the run; tables: python reviews/R5/make_report.py",
        "expected_outputs": [f"results/{exp_id}/<config>__<seed>/ (R.npz, items.npz, metrics.json, checks.json, "
                             "curves.json, resources.json, env.json, cell.json, DONE.json | FAILED.json)",
                             f"results/{exp_id}/SUMMARY.md"],
        "status": "registered", "deviations": [],
    }


def build_family(fam: str) -> tuple[dict, dict]:
    variants = FAMILIES[fam]
    tune_cells, screen_cells = [], []
    arms_doc: dict = {}

    def cell(cfg_name, fam_id, cfg, arm_key, kw, ev, role, tuned=None, tuning=None):
        fac, ready, label = FACTORY[arm_key]
        learner = {"factory": fac, "kwargs": kw, "seed_from_cell": True}
        if ready:
            learner["requires_ready"] = ready
        if tuned:
            learner["tuned_from"] = tuned
        c = {"config": cfg_name, "episode": episode(fam_id, cfg), "learner": learner, "eval": ev, "thresholds": L3,
             "role": role or label}
        if tuning:
            c["tuning"] = tuning
        return c

    for vname, fam_id, cfg, tuned_var in variants:
        xl, ps = x_layout(fam_id, cfg)
        is_control = tuned_var is not None and vname != tuned_var
        arms = [] if fam == "EB12" else [a for a in BASE_ARMS if not (is_control and a in REFERENCE_ARMS)]
        arms += [] if fam == "EB12" else CAND_ARMS
        if xl and fam != "EB12":
            arms += SCHEMA_ARMS
        if MECH.get(fam):
            arms += [a for a in ("mech-layout", "mech-nolayout") if a != "mech-layout" or xl]
        for arm in arms:
            key = "mech" if arm.startswith("mech") else arm
            kw = arm_kwargs(fam, key, ps, BUDGET_SCREEN) if key in FACTORY and key not in CAND_ARMS + SCHEMA_ARMS \
                else {}
            if key == "mech":
                kw = {"arm": "mech", "x_layout": xl if arm == "mech-layout" else None}
            if key in ("rex0", "rexc"):
                kw = {"budget_bytes": BUDGET_SCREEN}
            if key in SCHEMA_ARMS:
                kw = {"layout": xl}
            budget = None if key == "joint" else BUDGET_SCREEN
            arms_doc[f"{vname}/{arm}"] = {"factory": FACTORY[key][0], "fixed_kwargs": kw, "public_spec": ps,
                                          "budget_bytes": budget, "label": FACTORY[key][2]}
            tsel = {"path": f"results/R5/tuning/{fam}/SELECTION.json", "arm": f"{tuned_var}/{arm}"}
            if vname == tuned_var:
                for k, g in enumerate(GRIDS[key]):
                    tune_cells.append(cell(f"{vname}-{arm}-cfg{k}", fam_id, cfg, key, {**kw, **g},
                                           eval_cfg(fam, key, True, budget), None,
                                           tuning={"variant": vname, "arm": arm, "config_id": f"cfg{k}",
                                                   "grid_kwargs": g}))
            screen_cells.append(cell(f"{vname}-{arm}", fam_id, cfg, key, kw, eval_cfg(fam, key, False, budget),
                                     ("reference (uses hidden boundaries)" if key in BOUNDARY_ARMS else None),
                                     tuned=tsel))
        if not is_control and fam != "EB12":
            for lab, base_arm, key, fixed, fams in ABLATIONS:
                if fams is not None and fam not in fams:
                    continue
                kw = {"budget_bytes": BUDGET_SCREEN} if key.startswith("rex") else {}
                kw.update(fixed)
                arms_doc[f"{vname}/{lab}"] = {"factory": FACTORY[key][0], "fixed_kwargs": kw, "public_spec": ps,
                                              "budget_bytes": BUDGET_SCREEN,
                                              "label": f"ablation of {base_arm} (its selected configuration)"}
                screen_cells.append(cell(f"{vname}-{lab}", fam_id, cfg, key, kw, eval_cfg(fam, key, False,
                                                                                            BUDGET_SCREEN),
                                         f"ablation of {base_arm}",
                                         tuned={"path": f"results/R5/tuning/{fam}/SELECTION.json",
                                                "arm": f"{tuned_var}/{base_arm}"}))
        if fam == "EB12":
            for bl, B in E_B12_BUDGETS:
                for arm in E_B12_ARMS + ["rex0"]:
                    kw = {"budget_bytes": B} if arm == "rex0" else arm_kwargs(fam, arm, ps, B)
                    arms_doc[f"{bl}/{arm}"] = {"factory": FACTORY[arm][0], "fixed_kwargs": kw, "public_spec": ps,
                                               "budget_bytes": B, "label": FACTORY[arm][2]}
                    screen_cells.append(cell(f"{bl}-{arm}", fam_id, cfg, arm, kw, eval_cfg(fam, arm, False, B),
                                             f"{FACTORY[arm][2]} @ {bl}",
                                             tuned={"path": "results/R5/tuning/EB4/SELECTION.json",
                                                    "arm": f"calib/{arm}"}))
            kw = {"budget_bytes": MIB, "gate": "off"}
            screen_cells.append(cell("1M-rex0-gateoff", fam_id, cfg, "rex0", kw, eval_cfg(fam, "rex0", False, MIB),
                                     "ablation of rex0 @ 1M", tuned={"path": "results/R5/tuning/EB4/SELECTION.json",
                                                                    "arm": "calib/rex0"}))
            for arm, key, kw in (("mech-layout", "mech", {"arm": "mech", "x_layout": xl}), ("v0p", "v0p", {}),
                                 ("v1", "v1", {})):
                arms_doc[f"unsized/{arm}"] = {"factory": FACTORY[key][0], "fixed_kwargs": kw, "public_spec": ps,
                                              "budget_bytes": MIB, "label": FACTORY[key][2] + " (no byte rule: "
                                                                                              "Pareto point)"}
                screen_cells.append(cell(f"unsized-{arm}", fam_id, cfg, key, kw, eval_cfg(fam, key, False, MIB),
                                         FACTORY[key][2] + " (unsized: Pareto point; budget flag at 1 MiB)",
                                         tuned={"path": "results/R5/tuning/EB4/SELECTION.json",
                                                "arm": f"calib/{arm}"}))
    preds = predictions_for(fam)
    sel_metric = SELECT_METRIC.get(fam, "C.final_mean")
    arch = {
        "arms": arms_doc,
        "byte_rule": "src/clr/baselines/sizing.py (knob = largest with evaluator-measured serialised state <= "
                     "budget - max(1 KiB, 0.2%)); budget enforced by the evaluator at every row (flag over_budget)",
        "screening_budget_bytes": BUDGET_SCREEN if fam != "EB12" else [b for _, b in E_B12_BUDGETS],
        "grids": {a: GRIDS[a] for a in BASE_ARMS + CAND_ARMS + SCHEMA_ARMS + ["mech"]},
        "grid_source": "src/clr/baselines/grids.py (exactly 8 configurations per arm: R5-DEC-1; query mode is a grid "
                       "hyper-parameter: R5-DEC-2)",
        "ablations": [{"label": a[0], "of": a[1], "fixed": a[3], "families": sorted(a[4]) if a[4] else "all main "
                       "variants"} for a in ABLATIONS],
        "selection_rule": f"per (variant, arm): config with the highest mean over tuning seeds {TUNE_SEEDS} of "
                          f"{sel_metric} (failed cell = -inf; ties: lowest index); controls reuse the selection of "
                          f"their main variant; E-B12 reuses EB4/calib; written by experiments/R5-PLAN/r5select.py to "
                          f"results/R5/tuning/{fam if fam != 'EB12' else 'EB4'}/SELECTION.json",
        "candidates": "REX (IMPL-A, READY) and VCEN V0+/V1 (IMPL-A, READY; schema-conditional arms labelled) are "
                      "cells of this manifest; IMPL-B's certgate / CRISP-lite are registered later as "
                      "R5-SCREEN-<FAM>-<CAND> with sealed_namespace = this exp_id (same paired sealed episodes), "
                      "the same tuning budget (8 configurations on the same dev seed) and the same evaluation "
                      "configuration",
        "level3_thresholds": L3,
        "frozen_predictions_tested": preds,
        "frozen_predictions_source": f"{PRED_INDEX} (verbatim, by id; [yes|partial|proxy-only|no] = screening "
                                     "testability); designs: VCEN PREDICTIONS_FROZEN.md, REX PREREG_FROZEN_DESIGN.md "
                                     "§5, CRISP PREDICTIONS.md, VMWM DESIGN.md §5 (proxy: RES-E mech), RES-E PROGRESS",
    }
    qfam = ", ".join(f"{v[1]} {v[0]} {json.dumps(v[2])}" for v in variants)
    question = (f"Round-5 screening ({qfam}): how do the R5 baseline arms (and, through later candidate manifests "
                f"sharing these sealed episodes, REX / VCEN / CRISP-lite) perform on retention, acquisition and "
                f"generalisation at equal evaluator-measured persistent bytes (1 MiB unless stated), and which "
                f"frozen Round-3 predictions hold?")
    hyp = (BASELINE_HYP[fam] + " Frozen predictions cross-referenced as the hypotheses this run tests "
           "(judged when the corresponding arm is scored; ids by design): " + json.dumps(preds))
    refut = ("Baseline hypotheses are refuted by the stated inequality failing on the mean over the 5 sealed seeds "
             "with the 95% t-interval excluding it; each frozen prediction is judged by its own refutation criterion "
             "and decision rule as written by its designer (PREDICTIONS_INDEX.json); Level-3: an arm passes a check "
             "only if the seed mean satisfies it (forgetting thresholds also on the 95% upper bound).")
    n_t = len(tune_cells) * len(TUNE_SEEDS)
    tune = common(f"R5-TUNE-{fam}", fam, "Tuning (dev seeds only) for " + question, hyp, refut,
                  {**arch, "role": "tuning: selection per the rule above; never reported as a result"},
                  {"dev": TUNE_SEEDS, "sealed": 0}, n_t, 25.0 * n_t) if tune_cells else None
    if tune:
        tune["cells"] = tune_cells
    n_s = len(screen_cells) * N_SEALED
    screen = common(f"R5-SCREEN-{fam}", fam, question, hyp, refut, arch, {"dev": [], "sealed": N_SEALED}, n_s,
                    60.0 * n_s)
    screen["cells"] = screen_cells
    screen["sealed_seed_scope"] = "paired"
    return tune, screen


def main() -> None:
    fams = sys.argv[1:] or list(FAMILIES)
    for fam in fams:
        tune, screen = build_family(fam)
        for m in (tune, screen):
            if m is None:
                continue
            d = os.path.join(ROOT, "experiments", m["exp_id"])
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, "manifest.json")
            if os.path.exists(p):
                old = json.load(open(p))
                if old != m:
                    print(f"{m['exp_id']}: manifest exists and differs: NOT overwritten (deviation needed)")
                    continue
            tmp = p + ".tmp"
            with open(tmp, "w") as f:
                json.dump(m, f, indent=1, sort_keys=True)
            os.replace(tmp, p)
            print(m["exp_id"], len(m["cells"]), "cells x seeds", m["seeds"])


if __name__ == "__main__":
    main()
