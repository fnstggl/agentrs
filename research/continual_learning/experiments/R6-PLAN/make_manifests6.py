"""Generate the Round-6 confirmation manifests (R6-CONFIRM):

  R6-TUNE-EB4L, R6-TUNE-EB3L   dev seed 1000, 8 configurations per NEW layout-given baseline (r6lb: ridgeL, replayL,
                               knnL), the R5 rule (R5-DEC-1/2) and the same grid axes as their unstructured
                               counterparts (clr.baselines.grids: ridge, replay, knn); selection by r6select.py
  R6-CONF-EB4, R6-CONF-EB3,    10 NEW paired sealed seeds per family (sealed_seed_scope "paired", sealed_namespace
  R6-CONF-EB7, R6-CONF-EB6     "R6-CONFIRM-<FAM>", distinct from every R5 namespace); every sized baseline at 1 MiB AND
                               at the matched budget(s); candidates run once per seed with the R5 cell's learner and
                               evaluation configuration copied verbatim (only the evaluator's budget FLAG changes)

    PYTHONPATH=src python experiments/R6-PLAN/make_manifests6.py
Registration before any run: python -m clr.evalx.registry register <manifest> --runnable --actor R6-CONFIRM
Design, hypotheses, verdict rule and frozen predictions: reviews/R6/PLAN.md, reviews/R6/PREDICTIONS.json.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(ROOT, "experiments", "R5-PLAN"))

import make_manifests as MM  # noqa: E402  (R5, read-only reuse: eval_cfg, L3, episode, x_layout)
import r6sizing  # noqa: E402
from clr.baselines.grids import GRIDS  # noqa: E402
from clr.baselines.sizing import size_for_budget  # noqa: E402
from clr.evalx.registry import evalx_digest  # noqa: E402

KIB, MIB = 1 << 10, 1 << 20
N_SEALED = 10
TUNE_SEEDS = [1000]
GIT = "f96dab50b608282d20610b4bfeb94b4fa5956aaa"          # worktree HEAD when R6 was designed (read-only)
PRED = "reviews/R6/PREDICTIONS.json"
R6LB = "experiments/R6-PLAN/learners/r6lb.py"
SIZED = ["replay", "derpp", "ridge", "ridge_disc", "knn"]
LAYOUT_GRID = {"ridgeL": GRIDS["ridge"], "replayL": GRIDS["replay"], "knnL": GRIDS["knn"]}
BL = lambda b: f"{b // MIB}M" if b >= MIB else f"{b // KIB}K"  # noqa: E731


def sha_file(rel: str) -> str:
    return hashlib.sha256(open(os.path.join(ROOT, rel), "rb").read()).hexdigest()


# family -> design (variant of the R5 manifest, budgets, layout arms, primary comparators, candidates)
#   candidates: (R6 name, R5 manifest, R5 config, flag budget, extra fixed kwargs)
FAM = {
    "EB4": dict(r5="R5-SCREEN-EB4", var="calib", fam_id="E-B4", cfg={}, budgets=[MIB, 2 * MIB],
                layout=["ridgeL", "replayL", "knnL"], primary="replay", primary_layout="replayL",
                cands=[("mech-layout", "R5-SCREEN-EB4", "calib-mech-layout", 2 * MIB, {})]),
    "EB3": dict(r5="R5-SCREEN-EB3", var="calib", fam_id="E-B3", cfg={}, budgets=[MIB, 4 * MIB, 8 * MIB, 16 * MIB],
                layout=["ridgeL", "replayL"], primary="ridge", primary_layout="ridgeL",
                cands=[("crisp-design-schema", "R5-SCREEN-EB3-IMPLB", "calib-crisp-design-schema", 4 * MIB, {}),
                       ("crisp-posthoc100-schema", "R5-SCREEN-EB3-IMPLB", "calib-crisp-posthoc100-schema", 4 * MIB,
                        {}),
                       ("v0p_schema", "R5-SCREEN-EB3", "calib-v0p_schema", 8 * MIB, {}),
                       ("v1", "R5-SCREEN-EB3", "calib-v1", 16 * MIB, {})]),
    "EB7": dict(r5="R5-SCREEN-EB7", var="zero", fam_id="E-B7", cfg={}, budgets=[128 * KIB, 512 * KIB, MIB, 2 * MIB],
                layout=[], primary="knn", primary_layout=None,
                cands=[("certgate", "R5-SCREEN-EB7-IMPLB", "zero-certgate", MIB, {}),
                       ("crisp-posthoc100", "R5-SCREEN-EB7-IMPLB", "zero-crisp-posthoc100", MIB, {})]),
    "EB6": dict(r5="R5-SCREEN-EB6", var="calib", fam_id="E-B6", cfg={}, budgets=[MIB, 4 * MIB],
                layout=[], primary="ridge_disc", primary_layout=None,
                cands=[("v1", "R5-SCREEN-EB6", "calib-v1", 4 * MIB, {}),
                       ("rexc-1M", "R5-SCREEN-EB6", "calib-rexc", MIB, {"budget_bytes": MIB}),
                       ("rexc-4M", "R5-SCREEN-EB6", "calib-rexc", 4 * MIB, {"budget_bytes": 4 * MIB})]),
}
# matched budget per candidate (R5 max measured bytes over 5 seeds, famx bytes_max; rounded up per PLAN.md §3)
MATCHED = {("EB4", "mech-layout"): (1587, 2 * MIB), ("EB3", "crisp-design-schema"): (2500, 4 * MIB),
           ("EB3", "crisp-posthoc100-schema"): (2500, 4 * MIB), ("EB3", "v0p_schema"): (7919, 8 * MIB),
           ("EB3", "v1"): (9322, 16 * MIB), ("EB7", "certgate"): (84, 128 * KIB),
           ("EB7", "crisp-posthoc100"): (374, 512 * KIB), ("EB6", "v1"): (3949, 4 * MIB),
           ("EB6", "rexc-1M"): (626, MIB), ("EB6", "rexc-4M"): (626, 4 * MIB)}

DEVIATIONS = [
    "D-R6-DEV-1 (declared at registration): the NEW layout-given baselines (ridgeL, replayL, knnL; no R5 tuning "
    "exists for them) are tuned on dev seed 1000 with exactly 8 configurations each (R5-DEC-1), on the grid axes of "
    "their unstructured counterparts (ridge: lam x scale; replay: lr x steps x replay_batch; knn: k), at 1 MiB; the "
    "selection is reused at every budget with size knobs rescaled by the byte rule (as R5 did for E-B12). Every other "
    "arm reuses its R5 selection (tuned_from); no tuning on sealed seeds.",
    "D-R6-DEV-2 (declared at registration): the learner child's PYTHONPATH is src + experiments/R6-PLAN/learners "
    "(only r6lb.py; sha256 pinned in dependencies.r6_learner_sha256, checked by drive6.py before every cell) because "
    "R6 may not write src/; isolation otherwise unchanged.",
    "D-R6-DEV-3 (declared at registration): where a candidate's R5 max bytes are below 1 MiB (E-B7 certgate 84 KiB, "
    "crisp-posthoc100 374 KiB; E-B6 rexc 626 KiB) the brief's {2,4,8,16} MiB rule only enlarges the baselines; R6 "
    "runs that literal budget (E-B7: 2 MiB) AND candidate-matched budgets = next power of two in KiB above the R5 max "
    "(E-B7: 128 KiB, 512 KiB; E-B6 rexc: 1 MiB, plus rexc with budget_bytes = 4 MiB next to the 4 MiB baselines).",
    "D-R6-DEV-4 (declared at registration): unsized candidates (mech-layout, VCEN, CRISP, certgate) run once per seed "
    "with the evaluator's budget flag at their matched budget; within-budget at any other budget is read from the "
    "same measured quantity (max serialised state bytes, famx bytes_max) in the report.",
    "D-R6-DEV-5 (declared at registration): references fresh / joint and the controls (E-B3 nodesc, E-B4 nocue, "
    "E-B7 overlap) are not rerun: the confirmation targets the main-variant comparisons; the evaluator's per-arm "
    "fresh reference (Level-3 plasticity check) stays on exactly as in R5.",
]


def r5cell(exp: str, config: str) -> dict:
    m = json.load(open(os.path.join(ROOT, "experiments", exp, "manifest.json")))
    for c in m["cells"]:
        if c["config"] == config:
            return copy.deepcopy(c)
    raise KeyError((exp, config))


def common(exp_id: str, question: str, hyp: str, refut: str, arch: dict, seeds: dict, n_cells: int, cpu_s: float,
           deviations: list) -> dict:
    return {
        "exp_id": exp_id, "version": 1, "question": question, "hypothesis": hyp, "refutation": refut,
        "git_commit": GIT, "architecture": arch,
        "environment": {"generator": "clr.bench (BENCH, VERSION 1 of every family)",
                        "evaluator": "clr.evalx v1.4 (process-separated learner, uid isolation when root), driven by "
                                     "experiments/R6-PLAN/drive6.py (runner.run_one per cell)",
                        "threads": 1, "cpus": "48,49,50,51 (R6-CONFIRM lane after Round-5 workers exited)",
                        "learner_pycache": "read-only prefix /tmp/clr-pycache-r6 (CHANGELOG v1.4 item 8), results "
                                           "unaffected",
                        "learner_child_pythonpath": "src + experiments/R6-PLAN/learners (D-R6-DEV-2)"},
        "seeds": seeds,
        "budget": {"cells": n_cells, "est_cpu_hours": round(cpu_s / 3600.0, 2), "max_parallel_processes": 4,
                   "per_cell_timeout_s": 3600},
        "dependencies": {"python": "3.12", "numpy/scipy/torch": "/workspace/venvs/clr (torch 2.14.1+cpu)",
                         "evalx_digest_at_generation": evalx_digest(),
                         "r6_learner_sha256": sha_file(R6LB),
                         "r6_predictions_sha256": sha_file(PRED),
                         "r5_selections_sha256": {p: sha_file(p) for p in sorted({
                             f"results/R5/tuning/{k}/SELECTION.json" for k in
                             ("EB3", "EB3-IMPLB", "EB4", "EB6", "EB7", "EB7-IMPLB")})}},
        "train_command": f"CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r6 "
                         f"PYTHONPATH=src taskset -c <cpu> python experiments/R6-PLAN/drive6.py work --worker <k> "
                         f"$(cat experiments/R6-PLAN/ORDER.txt)",
        "eval_command": "the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R6/make_report6.py",
        "expected_outputs": [f"results/{exp_id}/<config>__<seed>/ (R.npz, items.npz, metrics.json, checks.json, "
                             "curves.json, resources.json, env.json, cell.json, r6_env.json, DONE.json | FAILED.json)",
                             f"results/{exp_id}/SUMMARY.md", "reviews/R6/REPORT.md (generated)"],
        "status": "registered", "deviations": list(deviations),
    }


def layout_learner(arm: str, xl: str, kw: dict, tuned: dict) -> dict:
    return {"factory": "r6lb:build", "kwargs": {"arm": arm, "x_layout": xl, **kw}, "seed_from_cell": True,
            "tuned_from": tuned}


def build_tune(key: str, fam: str) -> dict:
    d = FAM[fam]
    xl, ps = MM.x_layout(d["fam_id"], d["cfg"])
    cells, arms_doc = [], {}
    for arm in d["layout"]:
        kw = r6sizing.size_for_budget_L(ps, arm, MIB, xl)
        arms_doc[f"{d['var']}/{arm}"] = {"factory": "r6lb:build", "fixed_kwargs": {"arm": arm, "x_layout": xl, **kw},
                                         "public_spec": ps, "budget_bytes": MIB}
        for k, g in enumerate(LAYOUT_GRID[arm]):
            ev = MM.eval_cfg(fam, arm, True, MIB)
            cells.append({"config": f"{d['var']}-{arm}-cfg{k}", "episode": MM.episode(d["fam_id"], d["cfg"]),
                          "learner": {"factory": "r6lb:build", "kwargs": {"arm": arm, "x_layout": xl, **kw, **g},
                                      "seed_from_cell": True},
                          "eval": ev, "thresholds": MM.L3, "role": f"tuning of layout-given baseline {arm}",
                          "tuning": {"variant": d["var"], "arm": arm, "config_id": f"cfg{k}", "grid_kwargs": g}})
    arch = {"arms": arms_doc, "grids": {a: LAYOUT_GRID[a] for a in d["layout"]},
            "grid_source": "clr.baselines.grids: ridgeL <- GRIDS['ridge'], replayL <- GRIDS['replay'], knnL <- "
                           "GRIDS['knn'] (exactly 8 each, R5-DEC-1)",
            "byte_rule": "experiments/R6-PLAN/r6sizing.py (same rule as clr.baselines.sizing) at 1 MiB",
            "selection_rule": "per (variant, arm): argmax over the 8 configurations of the mean C.final_mean over "
                              f"dev seeds {TUNE_SEEDS} (failed = -inf; ties lowest index); written once by "
                              f"experiments/R6-PLAN/r6select.py to results/R6-CONFIRM/tuning/{key}/SELECTION.json",
            "role": "tuning only (dev seeds); never reported as a result"}
    q = (f"R6 tuning (dev seed only) of the layout-given baselines {d['layout']} on {d['fam_id']} {d['var']} "
         f"(x_layout {xl!r}) at 1 MiB, for the R6 confirmation manifest R6-CONF-{fam}.")
    hyp = "[HYP] none (tuning): selection by the declared rule; the configurations are not compared as results."
    refut = "not applicable (tuning only; the selection rule is fixed above)."
    m = common(f"R6-TUNE-{key}", q, hyp, refut, arch, {"dev": TUNE_SEEDS, "sealed": 0}, len(cells),
               30.0 * len(cells), [DEVIATIONS[0], DEVIATIONS[1]])
    m["cells"] = cells
    return m


def build_conf(fam: str) -> dict:
    d = FAM[fam]
    xl, ps = MM.x_layout(d["fam_id"], d["cfg"])
    cells, arms_doc = [], {}
    sel5 = f"results/R5/tuning/{fam}/SELECTION.json"
    for B in d["budgets"]:
        bl = BL(B)
        for arm in SIZED:
            c = r5cell(d["r5"], f"{d['var']}-{arm}")
            kw = {"arm": arm, **size_for_budget(ps, arm, B)}
            c["learner"]["kwargs"] = kw
            c["eval"]["budget_bytes"] = B
            c["config"] = f"{bl}-{arm}"
            c["role"] = f"baseline {arm} sized at {bl} (byte rule clr.baselines.sizing; R5 selection {sel5})"
            arms_doc[f"{bl}/{arm}"] = {"factory": c["learner"]["factory"], "fixed_kwargs": kw, "public_spec": ps,
                                       "budget_bytes": B, "group": "baseline",
                                       "tuned_from": c["learner"]["tuned_from"]}
            cells.append(c)
        for arm in d["layout"]:
            kw = r6sizing.size_for_budget_L(ps, arm, B, xl)
            tuned = {"path": f"results/R6-CONFIRM/tuning/{fam}L/SELECTION.json", "arm": f"{d['var']}/{arm}"}
            ev = r5cell(d["r5"], f"{d['var']}-replay")["eval"]
            ev["budget_bytes"] = B
            cells.append({"config": f"{bl}-{arm}", "episode": MM.episode(d["fam_id"], d["cfg"]),
                          "learner": layout_learner(arm, xl, kw, tuned), "eval": ev, "thresholds": MM.L3,
                          "role": f"SCHEMA-MATCHED baseline {arm} (given the public x_layout) sized at {bl}"})
            arms_doc[f"{bl}/{arm}"] = {"factory": "r6lb:build", "fixed_kwargs": {"arm": arm, "x_layout": xl, **kw},
                                       "public_spec": ps, "budget_bytes": B, "group": "schema-matched baseline",
                                       "tuned_from": tuned}
    for name, r5m, r5c, flag, extra in d["cands"]:
        c = r5cell(r5m, r5c)
        c["learner"]["kwargs"] = {**c["learner"]["kwargs"], **extra}
        c["eval"]["budget_bytes"] = flag
        c["config"] = f"cand-{name}"
        c["role"] = (f"candidate {name}: R5 cell {r5m}/{r5c} copied verbatim (learner, tuned_from, evaluation); "
                     f"evaluator budget flag {BL(flag)}" + (f"; fixed kwargs {extra}" if extra else ""))
        r5max, mb = MATCHED[(fam, name)]
        arms_doc[f"cand/{name}"] = {"factory": c["learner"]["factory"], "fixed_kwargs": c["learner"]["kwargs"],
                                    "public_spec": ps, "budget_flag_bytes": flag, "group": "candidate",
                                    "r5_source": f"{r5m}/{r5c}", "tuned_from": c["learner"].get("tuned_from"),
                                    "r5_max_bytes_KiB": r5max, "matched_budget_bytes": mb}
        cells.append(c)
    for c in cells:
        assert c["config"] not in [x["config"] for x in cells if x is not c], c["config"]
    pred = json.load(open(os.path.join(ROOT, PRED)))
    arch = {
        "arms": arms_doc,
        "family_variant": f"{d['fam_id']} {d['var']} {json.dumps(d['cfg'])} (x_layout {xl!r})",
        "budgets_bytes": d["budgets"],
        "matched_budget_rule": "candidate's R5 max measured bytes (famx bytes_max, max over the 5 R5 sealed seeds) "
                               "rounded up to the next of {2, 4, 8, 16} MiB; candidates below 1 MiB: see D-R6-DEV-3",
        "matched_budgets": {k[1]: {"r5_max_KiB": v[0], "matched_bytes": v[1]} for k, v in MATCHED.items()
                            if k[0] == fam},
        "byte_rule": "sized baselines: clr.baselines.sizing.size_for_budget (R5 rule, unchanged); layout-given: "
                     "experiments/R6-PLAN/r6sizing.py (same rule); budget enforced as a flag by the evaluator at "
                     "every row",
        "hyperparameters": "R5 selections (tuned_from, sha256 in dependencies); layout-given arms: "
                           f"results/R6-CONFIRM/tuning/{fam}L/SELECTION.json (R6-TUNE-{fam}L, D-R6-DEV-1)",
        "primary_comparator": d["primary"], "primary_schema_matched_comparator": d["primary_layout"],
        "secondary_comparators": "best sized baseline at each budget (max mean primary score among replay, derpp, "
                                 "ridge, ridge_disc, knn within budget in every seed; selected on the sealed results, "
                                 "i.e. conservative for the candidate); best schema-matched baseline at each budget",
        "primary_score": "family.current_regime_final" if fam == "EB6" else "final_mean (C.final_mean)",
        "verdict_rule": "reviews/R6/PLAN.md §5 (paired t-interval 95% over the 10 sealed seeds; equivalence margin "
                        "0.02; Holm across the registered primary comparisons)",
        "level3_thresholds": MM.L3,
        "level3_columns": "registered (trend >= 0) and R5-DEC-8 post hoc (trend >= -0.005)",
        "frozen_predictions": [p["id"] for p in pred["predictions"] if p["family"] == fam],
        "frozen_predictions_source": f"{PRED} (sha256 in dependencies.r6_predictions_sha256)",
        "pairing": f"sealed_seed_scope paired, sealed_namespace R6-CONFIRM-{fam}: every cell with sealed index k "
                   "runs on the same episode; namespace disjoint from every R5 namespace (new HMAC inputs)",
    }
    q = (f"Round-6 confirmation on {d['fam_id']} {d['var']}: does each R5 candidate advantage or tie survive 10 "
         f"fresh paired sealed seeds and baselines given the candidate's measured byte budget "
         f"({', '.join(BL(b) for b in d['budgets'])})"
         + (" and schema-matched baselines given the same declared x_layout" if d["layout"] else "") + "?")
    hyp = "[HYP] frozen predictions (reviews/R6/PREDICTIONS.json): " + "; ".join(
        f"{p['id']}: {p['statement']}" for p in pred["predictions"] if p["family"] == fam)
    refut = ("Each prediction is judged by the registered verdict rule (PLAN.md §5): paired difference candidate - "
             "comparator over the 10 sealed seeds, 95% t-interval [lo, hi]: advantage iff lo > 0; reversed iff "
             "hi < 0; tie-equivalent iff -0.02 <= lo and hi <= 0.02; else tie-inconclusive. A predicted category "
             "that differs from the observed one refutes the prediction.")
    n = len(cells) * N_SEALED
    m = common(f"R6-CONF-{fam}", q, hyp, refut, arch, {"dev": [], "sealed": N_SEALED}, n, 60.0 * n,
               DEVIATIONS if d["layout"] else [DEVIATIONS[2], DEVIATIONS[3], DEVIATIONS[4]])
    m["cells"] = cells
    m["sealed_seed_scope"] = "paired"
    m["sealed_namespace"] = f"R6-CONFIRM-{fam}"
    return m


def main() -> None:
    out = [build_tune("EB4L", "EB4"), build_tune("EB3L", "EB3")] + [build_conf(f) for f in ("EB4", "EB3", "EB7",
                                                                                            "EB6")]
    for m in out:
        d = os.path.join(ROOT, "experiments", m["exp_id"])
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
