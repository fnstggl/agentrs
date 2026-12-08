#!/usr/bin/env python
"""EVALX-VALIDATION comparison: separate-process evaluator (clr.evalx) vs in-process clr.core.run_stream (rerun now)
vs the session-1 stored runs (results/baselines_sanity/runs). Reads only raw result artefacts; writes
results/EVALX-VALIDATION/comparison.json and COMPARISON.md.

    cd research/continual_learning
    PYTHONPATH=src taskset -c 55 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        /workspace/venvs/clr/bin/python experiments/EVALX-VALIDATION/compare.py [--no-rerun]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))

from clr import BOUNDARIES, RunConfig, run_stream, streams  # noqa: E402
from clr.core import RunResult  # noqa: E402
from clr.evalx.learners import build  # noqa: E402
from clr.evalx.runner import _jsonable, write_json  # noqa: E402
from clr.metrics import diag_scores, summarize  # noqa: E402

RES = os.path.join(ROOT, "results", "EVALX-VALIDATION")
S1 = os.path.join(ROOT, "results", "baselines_sanity", "runs")
S1_LABEL = {"analytic-rf1024": "analytic-rf1024", "replay": "replay", "finetune-adam": "finetune-adam"}


def make_stream(sname: str, seed: int):
    if sname == "cls":
        return streams.gaussian_class_incremental(n_tasks=20, seed=seed), []
    return streams.split_heldout(streams.compositional_nonlinear(n_tasks=50, seed=seed))


def stored_session1(sname: str, lname: str, seed: int):
    p = os.path.join(S1, sname, f"{S1_LABEL[lname]}__s{seed}.json")
    if not os.path.exists(p):
        return None, None
    rec = json.load(open(p))
    d = dict(rec["result"])
    d["R"] = np.array(d["R"], float)
    return RunResult(**d), rec.get("heldout_scores")


def cmp(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(a - b)
    return {"max_abs": float(d.max()), "n_cells": int(d.size), "n_identical": int((a == b).sum()),
            "n_diff_gt_1e-12": int((d > 1e-12).sum()), "n_diff_gt_1e-6": int((d > 1e-6).sum()),
            "n_diff_gt_1e-3": int((d > 1e-3).sum())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-rerun", action="store_true", help="compare with session-1 stored runs only")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    man = json.load(open(os.path.join(HERE, "manifest.json")))
    out: dict = {"cells": {}, "generated": time.time(), "notes": []}
    for cell in man["cells"]:
        sname, lname = cell["config"].split("-", 1)
        for seed in man["seeds"]["dev"]:
            label = f"{cell['config']}__s{seed}"
            d = os.path.join(RES, label)
            if not os.path.exists(os.path.join(d, "DONE.json")):
                out["cells"][label] = {"status": "no DONE.json: not compared"}
                continue
            z = np.load(os.path.join(d, "R.npz"))
            met = json.load(open(os.path.join(d, "metrics.json")))
            chk = json.load(open(os.path.join(d, "checks.json")))
            Re = z["R_sealed"]
            rec: dict = {"status": "compared"}
            st, held = make_stream(sname, seed)
            T = len(st.tasks)
            rec["evalx"] = {"final_mean": met["C"]["final_mean"], "forgetting_mean": met["C"]["forgetting_mean"],
                            "forgetting_worst": met["C"]["forgetting_worst"], "bwt": met["C"]["bwt"],
                            "acquisition_mean": met["D"]["acquisition_mean"],
                            "novel_final_mean": met["G"].get("novel_final_mean"),
                            "persistence_bitwise": [p["outputs"]["bitwise_all"] for p in chk["persistence"]],
                            "batch_invariance": met["B"]["batch_invariance"],
                            "flags": {k: v for k, v in met["flags"].items() if v}}
            runs = {}
            if not a.no_rerun:
                kw = dict(cell["learner"]["kwargs"], seed=seed)
                L = build({"in_dim": st.in_dim, "out_dim": st.out_dim, "kind": st.kind}, **kw)
                t0 = time.time()
                rr = run_stream(L, st, BOUNDARIES, RunConfig(batch_size=16, epochs=5, seed=seed, curve_points=8))
                hs = [float(t.score(L.predict(t.x_test))) for t in held] if held else None
                runs["inproc_rerun"] = (rr, hs)
                rec["inproc_wall_s"] = time.time() - t0
            s1, s1h = stored_session1(sname, lname, seed)
            if s1 is not None:
                runs["session1_stored"] = (s1, s1h)
            for name, (rr, hs) in runs.items():
                sm = summarize(rr)
                r = {"R_vs_evalx": cmp(Re[:, :T], rr.R),
                     "summarize": {"acc_final": sm["acc_final"], "forgetting_mean": sm["forgetting_mean"],
                                   "forgetting_max": sm["forgetting_max"], "bwt": sm["bwt"],
                                   "learning_acc": sm["learning_acc"]},
                     "diag_minus_Rii_maxabs": float(np.max(np.abs(diag_scores(rr) - np.diag(rr.R))))}
                r["metric_deltas_vs_evalx"] = {
                    "acc_final - C.final_mean(trained)": sm["acc_final"] - float(np.mean(Re[-1, :T])),
                    "forgetting_mean - C.forgetting_mean": sm["forgetting_mean"] - (met["C"]["forgetting_mean"] or 0),
                    "forgetting_max - C.forgetting_worst": sm["forgetting_max"] - (met["C"]["forgetting_worst"] or 0),
                    "bwt - C.bwt": sm["bwt"] - (met["C"]["bwt"] or 0),
                    "learning_acc - D.acquisition_mean": sm["learning_acc"] - met["D"]["acquisition_mean"]}
                if hs is not None:
                    r["heldout_mean"] = float(np.mean(hs))
                    r["heldout_vs_evalx_final_maxabs"] = float(np.max(np.abs(np.array(hs) - Re[-1, T:])))
                rec[name] = r
            if "inproc_rerun" in runs and "session1_stored" in runs:
                rec["inproc_rerun_vs_session1"] = cmp(runs["inproc_rerun"][0].R, runs["session1_stored"][0].R)
            out["cells"][label] = rec
            print(label, json.dumps(_jsonable({k: rec.get(k, {}).get("R_vs_evalx") for k in runs})), flush=True)
    write_json(os.path.join(RES, "comparison.json"), out)
    write_md(out)
    return 0


def write_md(out: dict) -> None:
    L = ["# EVALX-VALIDATION — evaluator vs in-process run_stream vs session-1 stored runs",
         "", "Generated by `experiments/EVALX-VALIDATION/compare.py` from raw artefacts (`results/EVALX-VALIDATION/*/"
         "R.npz, metrics.json, checks.json`, `results/baselines_sanity/runs/*`). R columns = trained tasks only "
         "(held-out capabilities compared separately).", "",
         "| cell | R max abs diff vs in-proc rerun | cells >1e-12 / >1e-3 | vs session-1 stored | rerun vs session-1 "
         "| Δforgetting_max | Δbwt | Δlearning_acc | diag−R[i,i] max | held-out max diff | restart bitwise | "
         "single-vs-mixed rows bitwise |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, r in out["cells"].items():
        if r.get("status") != "compared":
            L.append(f"| {label} | {r.get('status')} |||||||||||")
            continue
        ip = r.get("inproc_rerun", {})
        s1 = r.get("session1_stored", {})
        cv = ip.get("R_vs_evalx", {})
        dl = ip.get("metric_deltas_vs_evalx", {})
        bi = r["evalx"]["batch_invariance"]
        L.append(f"| {label} | {cv.get('max_abs', float('nan')):.3g} | {cv.get('n_diff_gt_1e-12')} / "
                 f"{cv.get('n_diff_gt_1e-3')} | {s1.get('R_vs_evalx', {}).get('max_abs', float('nan')):.3g} | "
                 f"{r.get('inproc_rerun_vs_session1', {}).get('max_abs', float('nan')):.3g} | "
                 f"{dl.get('forgetting_max - C.forgetting_worst', float('nan')):.3g} | "
                 f"{dl.get('bwt - C.bwt', float('nan')):.3g} | {dl.get('learning_acc - D.acquisition_mean', float('nan')):.3g}"
                 f" | {ip.get('diag_minus_Rii_maxabs', float('nan')):.3g} | "
                 f"{ip.get('heldout_vs_evalx_final_maxabs', float('nan')) if 'heldout_vs_evalx_final_maxabs' in ip else 'n/a'}"
                 f" | {all(r['evalx']['persistence_bitwise'])} | {bi['rows_bitwise']}/{bi['rows']} |")
    with open(os.path.join(RES, "COMPARISON.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
