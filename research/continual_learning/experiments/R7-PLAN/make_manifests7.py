"""Generate the Round-7 manifests (R7-EB4: the E-B4 follow-up of Q-R6-1; design reviews/R7/PLAN.md):

  R7-TUNE-EB4X     dev seeds 1000, 1001 (E-B4 calib), 8 configurations per NEW arm (derppL, replayLx, routeL) at 2 MiB;
                   selection by experiments/R7-PLAN/r7select.py (R5 rule)
  R7-CONF-EB4      E-B4 calib, 20 NEW paired sealed seeds (namespace R7-EB4-CALIB), every arm at 2 MiB (the R6
                   matched budget of mech-layout)
  R7-CONF-EB4H     E-B4 hard_cue preset (cue_noise 0.35), 10 NEW paired sealed seeds (R7-EB4-HARDCUE), 2 MiB
  R7-CONF-EB4LONG  E-B4 calib with n_tasks 480 (30,720 rows; E-B12's base stream), 10 NEW paired sealed seeds
                   (R7-EB4-LONG), budgets 1 MiB (binds every buffer) and 16 MiB (mech-layout's matched budget)

    PYTHONPATH=src python experiments/R7-PLAN/make_manifests7.py
Registration before any run: python -m clr.evalx.registry register <manifest> --runnable --actor R7-EB4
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
sys.path.append(os.path.join(ROOT, "experiments", "R6-PLAN"))

import make_manifests as MM  # noqa: E402  (R5, read-only reuse: eval_cfg, L3, episode, x_layout)
import r6sizing  # noqa: E402
import r7sizing  # noqa: E402
from clr.baselines.grids import GRIDS  # noqa: E402
from clr.baselines.sizing import size_for_budget  # noqa: E402
from clr.evalx.registry import evalx_digest  # noqa: E402

KIB, MIB = 1 << 10, 1 << 20
TUNE_SEEDS = [1000, 1001]
PRED = "reviews/R7/PREDICTIONS.json"
R6LB = "experiments/R6-PLAN/learners/r6lb.py"
R7LB = "experiments/R7-PLAN/learners/r7lb.py"
R5SEL = "results/R5/tuning/EB4/SELECTION.json"
R6SEL = "results/R6-CONFIRM/tuning/EB4L/SELECTION.json"
R7SEL = "results/R7-EB4/tuning/EB4X/SELECTION.json"
BL = lambda b: f"{b // MIB}M" if b >= MIB else f"{b // KIB}K"  # noqa: E731

REPLAYLX_GRID = [{"lr": lr, "replay_batch": rb, "steps_per_batch": s}
                 for s in (8, 16) for lr in (1e-3, 3e-3) for rb in (64, 128)]
ROUTEL_GRID = [{"tau": t, "scale": sc, "lam": 1.0} for t in (0.5, 0.8, 1.1, 1.4) for sc in (0.5, 1.0)]
NEW_GRIDS = {"derppL": GRIDS["derpp"], "replayLx": REPLAYLX_GRID, "routeL": ROUTEL_GRID}
NOREFIT = {"struct": False, "resplit": False, "merge_every": 10 ** 9}

VARIANTS = {
    "EB4": dict(cfg={}, ns="R7-EB4-CALIB", n=20, name="E-B4 calib"),
    "EB4H": dict(cfg={"cue_noise": 0.35}, ns="R7-EB4-HARDCUE", n=10, name="E-B4 hard_cue (cue_noise 0.35)"),
    "EB4LONG": dict(cfg={"n_tasks": 480}, ns="R7-EB4-LONG", n=10, name="E-B4 calib, n_tasks 480 (30,720 rows)"),
}

DEVIATIONS = [
    "D-R7-DEV-1 (declared at registration): the NEW arms derppL, replayLx and routeL are tuned on dev seeds 1000 and "
    "1001 (E-B4 calib) with exactly 8 configurations each (R5-DEC-1) at 2 MiB: derppL on the R5 DER++ grid "
    "(clr.baselines.grids GRIDS['derpp']); replayLx = replayL with MORE optimisation (steps_per_batch 8 / 16 x lr "
    "1e-3 / 3e-3 x replay_batch 64 / 128; R6's replayL selection sat at the most-steps corner of its grid); routeL on "
    "tau (0.5, 0.8, 1.1, 1.4) x RF scale (0.5, 1.0), lam 1.0 (R5's ridge and R6's ridgeL selections on E-B4 both "
    "chose lam 1.0). pooledL is NOT tuned: it is routeL's selected configuration with routing switched off and "
    "routeL's width (the routing ablation). replay / replayL / knnL / mech-layout reuse their R5 / R6 selections. "
    "The calib selections are reused unchanged on hard_cue and on the long stream (every arm alike). No tuning on "
    "sealed seeds.",
    "D-R7-DEV-2 (declared at registration): the learner child's PYTHONPATH is src + experiments/R6-PLAN/learners + "
    "experiments/R7-PLAN/learners (r6lb.py and r7lb.py; both sha256-pinned in dependencies, checked by drive7.py "
    "before every cell); isolation otherwise unchanged (as R6's D-R6-DEV-2).",
    "D-R7-DEV-3 (declared at registration): long-stream matched budget = 16 MiB, not 8 MiB: the only measurement "
    "before registration (unregistered dev-seed-7 probe, experiments/R7-PLAN/logs/probe_dev7_long_mech.txt) put "
    "mech-layout at 8,190 KiB, 2 KiB below 8 MiB, so 8 MiB would very likely be exceeded on some sealed seed. The "
    "1 MiB budget is added because it binds every buffer on this stream (replay / replayL / derppL / knnL hold "
    "about 25-35% of the 30,720 rows), which the calib stream never does (C-R6-7).",
    "D-R7-DEV-4 (declared at registration): diag-mech-norefit is a DIAGNOSTIC variant of the candidate built from "
    "existing MechConfig knobs only (struct=False, resplit=False, merge_every=1e9: no parent-set backfill, no re-split "
    "test, no periodic merge rounds), i.e. the archive-backed refits switched off; the archive itself is still "
    "stored and still used by the online window and the context association. A full archive ablation would need a "
    "change to src/clr/mech by its implementer and is not run.",
    "D-R7-DEV-5 (declared at registration): every arm runs once per seed at the stated budget only (calib and "
    "hard_cue: 2 MiB; R6 showed the buffer baselines' outputs are identical at 1 and 2 MiB on calib). fresh / joint "
    "references and the R5 / R6 controls are not rerun.",
]


def sha_file(rel: str) -> str:
    return hashlib.sha256(open(os.path.join(ROOT, rel), "rb").read()).hexdigest()


def r5cell(config: str) -> dict:
    m = json.load(open(os.path.join(ROOT, "experiments", "R5-SCREEN-EB4", "manifest.json")))
    for c in m["cells"]:
        if c["config"] == config:
            return copy.deepcopy(c)
    raise KeyError(config)


def common(exp_id: str, question: str, hyp: str, refut: str, arch: dict, seeds: dict, n_cells: int, cpu_s: float,
           deviations: list) -> dict:
    return {
        "exp_id": exp_id, "version": 1, "question": question, "hypothesis": hyp, "refutation": refut,
        "git_commit": GIT, "architecture": arch,
        "environment": {"generator": "clr.bench (BENCH, VERSION 1 of every family)",
                        "evaluator": "clr.evalx v1.4 (process-separated learner, uid isolation when root), driven by "
                                     "experiments/R7-PLAN/drive7.py (runner.run_one per cell)",
                        "threads": 1, "cpus": "48-55, 100-103 (CLR lane; at most 12 processes, 1 thread each)",
                        "learner_pycache": "read-only prefix /tmp/clr-pycache-r7 (CHANGELOG v1.4 item 8), results "
                                           "unaffected",
                        "learner_child_pythonpath": "src + experiments/R6-PLAN/learners + experiments/R7-PLAN/learners "
                                                    "(D-R7-DEV-2)"},
        "seeds": seeds,
        "budget": {"cells": n_cells, "est_cpu_hours": round(cpu_s / 3600.0, 2), "max_parallel_processes": 12,
                   "per_cell_timeout_s": 3600},
        "dependencies": {"python": "3.12", "numpy/scipy/torch": "/workspace/venvs/clr (torch 2.14.1+cpu)",
                         "evalx_digest_at_generation": evalx_digest(),
                         "r6_learner_sha256": sha_file(R6LB), "r7_learner_sha256": sha_file(R7LB),
                         "r7_predictions_sha256": sha_file(PRED) if os.path.exists(os.path.join(ROOT, PRED)) else None,
                         "selections_sha256": {p: sha_file(p) for p in (R5SEL, R6SEL)}},
        "train_command": "CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r7 "
                         "PYTHONPATH=src taskset -c <cpu> python experiments/R7-PLAN/drive7.py work --worker <k> "
                         "$(cat experiments/R7-PLAN/ORDER.txt)",
        "eval_command": "the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R7/make_report7.py",
        "expected_outputs": [f"results/{exp_id}/<config>__<seed>/ (R.npz, items.npz, metrics.json, checks.json, "
                             "curves.json, resources.json, env.json, cell.json, r7_env.json, DONE.json | FAILED.json)",
                             f"results/{exp_id}/SUMMARY.md", "reviews/R7/REPORT.md (generated)"],
        "status": "registered", "deviations": list(deviations),
    }


def eval_like_replay(B: int) -> dict:
    ev = r5cell("calib-replay")["eval"]
    ev["budget_bytes"] = B
    return ev


def lay_cell(var: str, arm: str, B: int, xl: str, ps: dict) -> tuple[dict, dict]:
    """A layout-given arm sized at budget B (sealed confirmation cell)."""
    cfg = VARIANTS[var]["cfg"]
    if arm in ("replayL", "knnL"):
        fac, kw = "r6lb:build", {"arm": arm, "x_layout": xl, **r6sizing.size_for_budget_L(ps, arm, B, xl)}
        tuned = {"path": R6SEL, "arm": f"calib/{arm}"}
    elif arm == "replayLx":
        fac, kw = "r6lb:build", {"arm": "replayL", "x_layout": xl, **r6sizing.size_for_budget_L(ps, "replayL", B, xl)}
        tuned = {"path": R7SEL, "arm": "calib/replayLx"}
    elif arm in ("derppL", "routeL"):
        fac, kw = "r7lb:build", {"arm": arm, "x_layout": xl, **r7sizing.size_for_budget_R7(ps, arm, B, xl)}
        tuned = {"path": R7SEL, "arm": f"calib/{arm}"}
    elif arm == "pooledL":
        fac, kw = "r7lb:build", {"arm": "pooledL", "x_layout": xl,
                                 **r7sizing.size_for_budget_R7(ps, "routeL", B, xl)}
        tuned = {"path": R7SEL, "arm": "calib/routeL"}
    else:
        raise KeyError(arm)
    c = {"config": f"{BL(B)}-{arm}", "episode": MM.episode("E-B4", cfg),
         "learner": {"factory": fac, "kwargs": kw, "seed_from_cell": True, "tuned_from": tuned},
         "eval": eval_like_replay(B), "thresholds": MM.L3,
         "role": f"layout-given {arm} sized at {BL(B)} (given only the public x_layout)"}
    doc = {"factory": fac, "fixed_kwargs": kw, "public_spec": ps, "budget_bytes": B, "group": "layout-given",
           "tuned_from": tuned}
    return c, doc


def sized_cell(var: str, arm: str, B: int, ps: dict) -> tuple[dict, dict]:
    c = r5cell(f"calib-{arm}")
    kw = {"arm": arm, **size_for_budget(ps, arm, B)}
    c["learner"]["kwargs"] = kw
    c["eval"]["budget_bytes"] = B
    c["episode"] = MM.episode("E-B4", VARIANTS[var]["cfg"])
    c["config"] = f"{BL(B)}-{arm}"
    c["role"] = f"baseline {arm} sized at {BL(B)} (byte rule clr.baselines.sizing; R5 selection {R5SEL})"
    doc = {"factory": c["learner"]["factory"], "fixed_kwargs": kw, "public_spec": ps, "budget_bytes": B,
           "group": "baseline", "tuned_from": c["learner"]["tuned_from"]}
    return c, doc


def cand_cell(var: str, name: str, flag: int, extra: dict) -> tuple[dict, dict]:
    c = r5cell("calib-mech-layout")
    c["learner"]["kwargs"] = {**c["learner"]["kwargs"], **extra}
    c["eval"]["budget_bytes"] = flag
    c["episode"] = MM.episode("E-B4", VARIANTS[var]["cfg"])
    c["config"] = name
    c["role"] = (f"{'candidate' if not extra else 'diagnostic variant of the candidate'} RES-E mech-layout: R5 cell "
                 f"R5-SCREEN-EB4/calib-mech-layout copied (learner, tuned_from, evaluation); evaluator budget flag "
                 f"{BL(flag)}" + (f"; fixed kwargs {extra} (D-R7-DEV-4)" if extra else ""))
    doc = {"factory": c["learner"]["factory"], "fixed_kwargs": c["learner"]["kwargs"], "budget_flag_bytes": flag,
           "group": "candidate" if not extra else "diagnostic", "tuned_from": c["learner"].get("tuned_from")}
    return c, doc


def build_tune() -> dict:
    xl, ps = MM.x_layout("E-B4", {})
    B = 2 * MIB
    cells, arms_doc = [], {}
    for arm, grid in NEW_GRIDS.items():
        base, _ = lay_cell("EB4", arm, B, xl, ps)
        kw = base["learner"]["kwargs"]
        fac = base["learner"]["factory"]
        arms_doc[f"calib/{arm}"] = {"factory": fac, "fixed_kwargs": kw, "public_spec": ps, "budget_bytes": B}
        for k, g in enumerate(grid):
            ev = MM.eval_cfg("EB4", "replay", True, B)
            cells.append({"config": f"calib-{arm}-cfg{k}", "episode": MM.episode("E-B4", {}),
                          "learner": {"factory": fac, "kwargs": {**kw, **g}, "seed_from_cell": True},
                          "eval": ev, "thresholds": MM.L3, "role": f"tuning of {arm}",
                          "tuning": {"variant": "calib", "arm": arm, "config_id": f"cfg{k}", "grid_kwargs": g}})
    arch = {"arms": arms_doc, "grids": NEW_GRIDS,
            "grid_source": "derppL <- clr.baselines.grids GRIDS['derpp']; replayLx, routeL: D-R7-DEV-1",
            "byte_rule": "experiments/R6-PLAN/r6sizing.py (replayLx) and experiments/R7-PLAN/r7sizing.py (derppL, "
                         "routeL), the R5 rule, at 2 MiB",
            "selection_rule": "per arm: argmax over the 8 configurations of the mean C.final_mean over dev seeds "
                              f"{TUNE_SEEDS} (failed = -inf; ties lowest index); written once by "
                              f"experiments/R7-PLAN/r7select.py to {R7SEL}",
            "role": "tuning only (dev seeds); never reported as a result"}
    q = ("R7 tuning (dev seeds only) of the new E-B4 arms derppL, replayLx, routeL (E-B4 calib, x_layout "
         f"{xl!r}) at 2 MiB, for R7-CONF-EB4 / -EB4H / -EB4LONG.")
    m = common("R7-TUNE-EB4X", q, "[HYP] none (tuning): selection by the declared rule.",
               "not applicable (tuning only; the selection rule is fixed above).", arch,
               {"dev": TUNE_SEEDS, "sealed": 0}, len(cells) * len(TUNE_SEEDS), 20.0 * len(cells) * len(TUNE_SEEDS),
               [DEVIATIONS[0], DEVIATIONS[1]])
    m["cells"] = cells
    return m


def build_conf(var: str) -> dict:
    d = VARIANTS[var]
    xl, ps = MM.x_layout("E-B4", d["cfg"])
    cells, arms_doc = [], {}

    def add(cd):
        c, doc = cd
        cells.append(c)
        arms_doc[c["config"]] = doc

    lay = ["replayL", "knnL", "derppL", "replayLx", "routeL", "pooledL"]
    if var in ("EB4", "EB4H"):
        B = 2 * MIB
        add(cand_cell(var, "cand-mech-layout", B, {}))
        if var == "EB4":
            add(cand_cell(var, "diag-mech-norefit", B, NOREFIT))
        add(sized_cell(var, "replay", B, ps))
        for arm in lay:
            add(lay_cell(var, arm, B, xl, ps))
        budgets = [B]
    else:
        budgets = [MIB, 16 * MIB]
        add(cand_cell(var, "cand-mech-layout", 16 * MIB, {}))
        for B in budgets:
            add(sized_cell(var, "replay", B, ps))
            for arm in ["replayL", "knnL", "derppL", "routeL"] + (["pooledL"] if B == MIB else []):
                add(lay_cell(var, arm, B, xl, ps))
    for c in cells:
        assert [x["config"] for x in cells].count(c["config"]) == 1, c["config"]
    pred = json.load(open(os.path.join(ROOT, PRED)))
    mine = [p for p in pred["predictions"] if p["family"] == var]
    arch = {
        "arms": arms_doc, "family_variant": f"{d['name']} {json.dumps(d['cfg'])} (x_layout {xl!r})",
        "budgets_bytes": budgets,
        "byte_rule": "sized baselines: clr.baselines.sizing (R5 rule); replayL / replayLx / knnL: "
                     "experiments/R6-PLAN/r6sizing.py; derppL / routeL: experiments/R7-PLAN/r7sizing.py; pooledL = "
                     "routeL's width; budget enforced as a flag by the evaluator at every row",
        "hyperparameters": f"replay: {R5SEL}; replayL / knnL: {R6SEL}; derppL / replayLx / routeL (and pooledL): "
                           f"{R7SEL} (R7-TUNE-EB4X, D-R7-DEV-1); mech-layout: {R5SEL} (R5 cell copied)",
        "primary_score": "final_mean (C.final_mean over learned capabilities, sealed split)",
        "verdict_rule": "reviews/R7/PLAN.md §5 (paired 95% t-interval over the sealed seeds; equivalence margin 0.02; "
                        "Holm across the primary predictions as an extra column)",
        "level3_thresholds": MM.L3,
        "frozen_predictions": [p["id"] for p in mine],
        "frozen_predictions_source": f"{PRED} (sha256 in dependencies.r7_predictions_sha256)",
        "pairing": f"sealed_seed_scope paired, sealed_namespace {d['ns']}: every cell with sealed index k runs on the "
                   "same episode; namespace disjoint from every R5 / R6 namespace (new HMAC inputs)",
    }
    q = (f"Round-7 E-B4 follow-up on {d['name']}: does mech-layout's residual advantage over the layout-given "
         "baselines replicate, and does it come from cue-routed per-mechanism (versioned) statistics, from the "
         "mechanism learner's archive-backed refits, or from more optimisation?")
    hyp = "[HYP] frozen predictions (reviews/R7/PREDICTIONS.json): " + "; ".join(
        f"{p['id']}: {p['statement']}" for p in mine)
    refut = ("Each prediction is judged by the registered verdict rule (PLAN.md §5): paired difference a - b over the "
             "sealed seeds, 95% t-interval [lo, hi]: advantage iff lo > 0; reversed iff hi < 0; tie-equivalent iff "
             "-0.02 <= lo and hi <= 0.02; else tie-inconclusive ('tie' predictions match either tie subtype). A "
             "predicted category that differs from the observed one refutes the prediction.")
    n = len(cells) * d["n"]
    cpu = (240.0 if var == "EB4LONG" else 30.0) * n
    devs = [DEVIATIONS[0], DEVIATIONS[1], DEVIATIONS[4]] + ([DEVIATIONS[3]] if var == "EB4" else []) + \
        ([DEVIATIONS[2]] if var == "EB4LONG" else [])
    m = common(f"R7-CONF-{var}", q, hyp, refut, arch, {"dev": [], "sealed": d["n"]}, n, cpu, devs)
    m["cells"] = cells
    m["sealed_seed_scope"] = "paired"
    m["sealed_namespace"] = d["ns"]
    return m


GIT = os.popen(f"git -C {ROOT} rev-parse HEAD").read().strip()


def main() -> None:
    out = [build_tune()] + [build_conf(v) for v in VARIANTS]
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
        print(m["exp_id"], len(m["cells"]), "cells x seeds", m["seeds"], "est cpu h", m["budget"]["est_cpu_hours"])


if __name__ == "__main__":
    main()
