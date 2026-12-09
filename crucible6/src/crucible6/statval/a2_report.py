"""Round 2 report (docs/STAT_C6SCI3_A2.md section 7-8): rates, Clopper-Pearson classification, per-type verdict,
the vanish-test cells, multiplicity, bank structure and the compact evidence. A NEW code path (round 1's report is
imported for its helpers only)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

from .a2_eval import FULL_COMPONENTS, POOLS, cells_for, multiplicity
from .bank import TYPES
from .report import BAR_BOUNDARY, BAR_NULL, BAR_SECONDARY, _nanmean, _rate, classify, load_cell


def summarise(cell, sol, cols) -> dict:
    out = {"cell": cell.spec(), "solution": sol["solution"] if sol else None}
    if cols is None:
        s = (sol or {}).get("solution") or {}
        out["status"] = "INFEASIBLE" if sol and not s.get("feasible") else "NOT_RUN"
        return out
    out["n"] = n = len(cols["i"])
    if cell.rule == "vanish":
        out["quantity"] = "P(ablation vanish PASS) at the survival boundary (passive_set worlds)"
        out["primary"] = _rate(cols["abl"] == 2)
        out["fail"] = _rate(cols["abl"] == 0)
        out["inconclusive"] = _rate(cols["abl"] == 1)
        out["means"] = {k: _nanmean(cols[k]) for k in ("cand_mean", "abl_mean", "chance_mean")}
    elif cell.rule in ("repro", "gen_novel"):
        tgt = cell.target.split(":")[-1]
        out["quantity"] = f"P(LFC pass of {tgt})" + (", test-novel compare" if cell.rule == "gen_novel" else "")
        out["primary"] = _rate(cols[f"{tgt}:lfc"] == 1)
        out["bootstrap_only"] = _rate(cols[f"{tgt}:boot"] == 1)
    else:
        full = (cols["i"] < FULL_COMPONENTS) | (cell.name in POOLS)
        out["quantity"] = "P(VERIFIED), statistical rule (lab, OE, utility, novelty PASS)"
        out["primary"] = _rate(cols["verdict"] == 2)
        out["verdict_exact_with_lab"] = _rate(cols["verdict_exact"] == 2)
        out["inconclusive"] = _rate(cols["verdict"] == 1)
        out["components_scope"] = f"{int(full.sum())} subsamples with every check computed"
        out["components"] = {k: _rate(cols[c][full] == 2) for k, c in
                             (("reproducibility", "rep"), ("intervention", "intervention"),
                              ("ablation_vanish", "abl"), ("knockout_vanish", "ko"), ("generalization", "gen"),
                              ("lab_exact", "lab_exact"))}
        out["ablation_vanish_fail"] = _rate(cols["abl"][full] == 0)
        out["ablation_vanish_inconclusive"] = _rate(cols["abl"][full] == 1)
        d = ((sol or {}).get("solution") or {}).get("deltas")
        if d:
            b = min(d, key=d.get)
            out["binding_control"] = b
            out["binding_bootstrap_only"] = _rate(cols[f"{b}:boot"] == 1)
            out["binding_lfc"] = _rate(cols[f"{b}:lfc"] == 1)
    if cell.role in ("primary", "lfc", "stress", "bank"):
        bar = BAR_NULL if (cell.role == "primary" and cell.k == 0 and cell.rule == "full") else BAR_BOUNDARY
        p = out["primary"]
        out["bar"] = bar
        out["classification"] = classify(p["k"], p["n"], bar)
        if bar == BAR_BOUNDARY:
            out["secondary_3.75pct"] = classify(p["k"], p["n"], BAR_SECONDARY)
    return out


def bank_structure(path) -> dict:
    z = np.load(path)
    f = lambda a: float(np.asarray(a, np.float64).mean())           # noqa: E731
    r = np.asarray(z["R"], np.float64).mean((1, 2))
    out = {"n_worlds": int(len(r)), "random_rate": f(z["R"]), "random_worlds_zero": float(np.mean(r == 0)),
           "random_top_decile_share_of_mass": (float(np.sort(r)[-len(r) // 10:].sum() / r.sum()) if r.sum() > 0
                                               else None),
           "wait_rate": f(z["WT"]), "wait_worlds_any": float(np.mean(np.asarray(z["WT"]).max(1) > 0)),
           "lab_rates": [f(x) for x in np.asarray(z["LAB"]).T], "candidate_sources": "O" in z.files}
    if "O" in z.files:
        out.update({"obs_only": f(z["O"]), "obs_only_worlds_zero": float(np.mean(np.asarray(z["O"]).max(1) == 0)),
                    "obs_only_ablated": f(z["OA"]), "obs_only_novel": f(z["OV"]), "obs_only_nuisance": f(z["OU"]),
                    "replay_patterns": [f(x) for x in z["P"]]})
    if "RP" in z.files:
        out.update({"passive_random": f(z["RP"]), "passive_obs_only": f(z["OP"]),
                    "passive_obs_only_ablated": f(z["OPA"]), "passive_sitter": f(z["SP"]),
                    "passive_sitter_ablated": f(z["SPA"])})
    return out


def report(out_dir, evidence=None) -> dict:
    out = Path(out_dir)
    res = {"schema": "crucible6/statval-a2-report/v1", "development": True, "types": {}}
    for t in TYPES:
        bp = out / "a2bank" / f"bank_{t}.npz"
        if not bp.exists():
            continue
        cells = {}
        for c in cells_for(t):
            sol, cols = load_cell(out, t, c.name)
            cells[c.name] = summarise(c, sol, cols)
        prim = [v for v in cells.values() if v["cell"]["role"] in ("primary", "lfc") and "classification" in v]
        missing = [k for k, v in cells.items() if v["cell"]["role"] in ("primary", "lfc") and "classification" not in v
                   and v.get("status") != "INFEASIBLE"]
        cls = [v["classification"] for v in prim]
        verdict = ("FAILS" if "VIOLATED" in cls else
                   "VALIDATED" if cls and all(x == "HOLDS" for x in cls) and not missing else "NOT VALIDATED")
        res["types"][t] = {"verdict": verdict, "bank_structure": bank_structure(bp), "cells": cells,
                           "primary_missing": missing,
                           "infeasible": [k for k, v in cells.items() if v.get("status") == "INFEASIBLE"],
                           "unresolved": [k for k, v in cells.items() if v.get("classification") == "UNRESOLVED"],
                           "violated": [k for k, v in cells.items() if v.get("classification") == "VIOLATED"]}
    res["multiplicity"] = {}
    for model in ("A4", "C4"):
        try:
            res["multiplicity"][model] = multiplicity(out, model)
        except (KeyError, IndexError, FileNotFoundError, TypeError) as e:     # pools not complete
            res["multiplicity"][model] = {"status": f"not available: {type(e).__name__}: {e}"}
    vs = [v["verdict"] for v in res["types"].values()]
    res["overall"] = {"types": {t: v["verdict"] for t, v in res["types"].items()},
                      "all": ("FAILS" if "FAILS" in vs else "VALIDATED" if vs and all(v == "VALIDATED" for v in vs)
                              else "NOT VALIDATED")}
    d = out / "report"
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "a2_results.json.tmp"
    tmp.write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    os.replace(tmp, d / "a2_results.json")
    if evidence:
        export_evidence(out, Path(evidence))
    return res


COMPACT = ("i", "verdict", "verdict_exact", "short_circuit", "rep", "intervention", "abl", "ko", "gen", "lab_exact",
           "random:lfc", "frozen:lfc", "wait_only:lfc", "contingency_shuffled_replay:lfc", "random:boot",
           "wait_only:boot", "contingency_shuffled_replay:boot")


def export_evidence(out: Path, dest: Path) -> dict:
    """Banks (+ manifests), solutions, int8 records (P_claim as float16 for the pools), the report, SHA256SUMS."""
    dest.mkdir(parents=True, exist_ok=True)
    files = []
    for t in TYPES:
        for suf in (".npz", ".manifest.json"):
            p = out / "a2bank" / f"bank_{t}{suf}"
            if p.exists():
                shutil.copy2(p, dest / p.name)
                files.append(p.name)
        arrays, sols = {}, {}
        for c in cells_for(t):
            sol, cols = load_cell(out, t, c.name)
            if sol:
                sols[c.name] = sol
            if cols is None:
                continue
            for k in COMPACT:
                if k in cols:
                    arrays[f"{c.name}|{k}"] = np.nan_to_num(cols[k], nan=-9).astype(np.int32 if k == "i" else np.int8)
            if "p_claim" in cols and c.name in POOLS:
                arrays[f"{c.name}|p_claim"] = cols["p_claim"].astype(np.float32)
        dep = out / "dependence" / t
        if dep.exists():
            for fp in sorted(dep.glob("*.npz")):
                z = np.load(fp)
                for k in ("family", "checkpoint", "verdict"):
                    arrays[f"dep/{fp.stem}|{k}"] = z[k].astype(np.int16)
                arrays[f"dep/{fp.stem}|p_claim"] = z["p_claim"].astype(np.float32)
        if arrays:
            with open(dest / f"records_{t}.npz", "wb") as f:
                np.savez_compressed(f, **arrays)
            files.append(f"records_{t}.npz")
        if sols:
            (dest / f"solutions_{t}.json").write_text(json.dumps(sols, indent=1, sort_keys=True, default=str))
            files.append(f"solutions_{t}.json")
    p = out / "report" / "a2_results.json"
    if p.exists():
        shutil.copy2(p, dest / p.name)
        files.append(p.name)
    sums = {f: hashlib.sha256((dest / f).read_bytes()).hexdigest() for f in sorted(files)}
    (dest / "SHA256SUMS").write_text("".join(f"{h}  {f}\n" for f, h in sums.items()))
    return sums
