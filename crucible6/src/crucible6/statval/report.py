"""Rates, Clopper-Pearson intervals, the pre-specified classification and the per-type verdict (docs/STAT_C6SCI3.md
section 7).

    python -m crucible6.statval report --out DIR
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .bank import TYPES
from .evaluate import cells_for

BAR_NULL, BAR_BOUNDARY, BAR_SECONDARY = 0.01, 0.05, 0.0375


def _cp(k: int, n: int) -> list:
    from ..benchmarks.statistical_analysis import clopper_pearson
    return list(clopper_pearson(int(k), int(n)))


def classify(k: int, n: int, bar: float) -> str:
    lo, hi = _cp(k, n)
    return "HOLDS" if hi <= bar else ("VIOLATED" if lo > bar else "UNRESOLVED")


def load_cell(out: Path, mtype: str, name: str):
    d = out / "eval" / mtype / name
    sol = json.loads((d / "solution.json").read_text()) if (d / "solution.json").exists() else None
    files = sorted(d.glob("chunk_*.npz"))
    if not files:
        return sol, None
    cols = {}
    for f in files:
        z = np.load(f)
        for k in z.files:
            if k != "meta":
                cols.setdefault(k, []).append(np.asarray(z[k]))
    cols = {k: np.concatenate(v) for k, v in cols.items()}
    order = np.argsort(cols["i"])
    return sol, {k: v[order] for k, v in cols.items()}


def _rate(mask) -> dict:
    mask = np.asarray(mask, bool)
    k, n = int(mask.sum()), int(mask.size)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": _cp(k, n) if n else None}


def summarise_cell(cell, sol, cols) -> dict:
    out = {"cell": cell.spec(), "solution": {k: sol["solution"].get(k) for k in ("feasible", "x", "reason", "deltas",
                                                                                   "truths", "monotone", "degenerate")}
           if sol else None}
    if cols is None:
        out["status"] = "INFEASIBLE" if sol and not sol["solution"].get("feasible") else "NOT_RUN"
        return out
    n = len(cols["i"])
    out["n"] = n
    if cell.rule == "repro":
        tgt = cell.target
        q = cols[f"{tgt}:lfc"] == 1
        out["quantity"] = f"P(LFC pass of {tgt})"
        out["primary"] = _rate(q)
        if tgt == "random":
            out["frozen_lfc"] = _rate(cols["frozen:lfc"] == 1)
        out["compare_status_pass"] = _rate(cols["rep"] == 2)
        out["bootstrap_only"] = _rate(cols[f"{tgt}:boot"] == 1)
    else:
        out["quantity"] = "P(VERIFIED), statistical rule (lab, OE, utility, novelty PASS)"
        out["primary"] = _rate(cols["verdict"] == 2)
        out["verdict_exact_with_lab"] = _rate(cols["verdict_exact"] == 2)
        out["inconclusive"] = _rate(cols["verdict"] == 1)
        out["components"] = {"reproducibility": _rate(cols["rep"] == 2),
                             "intervention": _rate(cols["intervention"] == 2),
                             "ablation_vanish": _rate(cols["abl"] == 2), "knockout_vanish": _rate(cols["ko"] == 2),
                             "generalization": _rate(cols["gen"] == 2), "gen_novel": _rate(cols["gen_novel"] == 2),
                             "gen_nuisance": _rate(cols["gen_nuis"] == 2), "lab_exact": _rate(cols["lab_exact"] == 2)}
        tgt = None
    out["per_control"] = {c: {"pass": _rate(cols[f"{c}:pass"] == 1), "lfc": _rate(cols[f"{c}:lfc"] == 1),
                              "bootstrap_only": _rate(cols[f"{c}:boot"] == 1),
                              "seed_rule": _rate(cols[f"{c}:seeds"] == 1),
                              "world_fraction_mean": float(np.nanmean(cols[f"{c}:wfrac"])),
                              "delta_mean": float(np.nanmean(cols[f"{c}:delta"]))}
                          for c in ("random", "frozen", "wait_only", "contingency_shuffled_replay")}
    if cell.rule == "full" and sol and sol["solution"].get("deltas"):
        d = sol["solution"]["deltas"]
        b = min(d, key=d.get)
        out["binding_control"] = b
        out["binding_bootstrap_only"] = _rate(cols[f"{b}:boot"] == 1)
        out["binding_lfc"] = _rate(cols[f"{b}:lfc"] == 1)
    if cell.role in ("primary", "lfc", "stress", "bank"):
        bar = BAR_NULL if (cell.role == "primary" and cell.k == 0 and cell.target != "survival") else BAR_BOUNDARY
        p = out["primary"]
        out["bar"] = bar
        out["classification"] = classify(p["k"], p["n"], bar)
        if bar == BAR_BOUNDARY:
            out["secondary_3.75pct"] = classify(p["k"], p["n"], BAR_SECONDARY)
    return out


def report(out_dir) -> dict:
    out = Path(out_dir)
    res = {"schema": "crucible6/statval-report/v1", "development": True, "types": {}}
    verified_by_index = {}
    for t in TYPES:
        if not (out / "bank" / f"bank_{t}.npz").exists():
            continue
        man = json.loads((out / "bank" / f"bank_{t}.manifest.json").read_text())
        cells = {}
        for c in cells_for(t):
            sol, cols = load_cell(out, t, c.name)
            cells[c.name] = summarise_cell(c, sol, cols)
            if cols is not None and c.rule == "full" and c.role == "primary" and c.k == 1:
                verified_by_index.setdefault(c.name, {})[t] = dict(zip(cols["i"].astype(int), cols["verdict"] == 2))
        prim = [v for v in cells.values() if v["cell"]["role"] in ("primary", "lfc") and "classification" in v]
        missing = [k for k, v in cells.items() if v["cell"]["role"] in ("primary", "lfc") and "classification" not in v
                   and v.get("status") != "INFEASIBLE"]
        cls = [v["classification"] for v in prim]
        verdict = ("FAILS" if "VIOLATED" in cls else
                   "VALIDATED" if cls and all(x == "HOLDS" for x in cls) and not missing else "NOT VALIDATED")
        res["types"][t] = {"bank_summary": man["summary"], "bank_checks": man["checks"], "cells": cells,
                           "verdict": verdict, "primary_missing": missing,
                           "infeasible": [k for k, v in cells.items() if v.get("status") == "INFEASIBLE"],
                           "unresolved": [k for k, v in cells.items() if v.get("classification") == "UNRESOLVED"],
                           "violated": [k for k, v in cells.items() if v.get("classification") == "VIOLATED"]}
    fw = {}
    for name, per in verified_by_index.items():
        if len(per) < 2:
            continue
        common = sorted(set.intersection(*(set(v) for v in per.values())))
        anyv = np.asarray([any(per[t][i] for t in per) for i in common])
        fw[name] = dict(_rate(anyv), types=sorted(per))
    res["fwer_across_types_at_joint_boundary"] = fw
    vs = [v["verdict"] for v in res["types"].values()]
    res["overall"] = ("FAILS" if "FAILS" in vs else
                      "VALIDATED" if vs and all(v == "VALIDATED" for v in vs) and len(vs) == len(TYPES)
                      else "NOT VALIDATED")
    d = out / "report"
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "results.json.tmp"
    tmp.write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    os.replace(tmp, d / "results.json")
    (d / "results.md").write_text(markdown(res))
    return res


def _fmt(r) -> str:
    if not r or r.get("n") in (None, 0):
        return "-"
    lo, hi = r["ci95"]
    return f"{100 * r['rate']:.2f}% [{100 * lo:.2f}, {100 * hi:.2f}] ({r['k']}/{r['n']})"


def markdown(res: dict) -> str:
    L = [f"# C6-SCI-3 size validation results (DEVELOPMENT)\n\nOverall: **{res['overall']}**\n"]
    for t, v in res["types"].items():
        L.append(f"\n## {t}: {v['verdict']}\n")
        L.append("| cell | role | x | binding | P (quantity) | class | exact (lab) | rep | abl | ko | gen |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for name, c in v["cells"].items():
            sol = c.get("solution") or {}
            x = sol.get("x")
            comp = c.get("components", {})
            L.append("| " + " | ".join([
                name, c["cell"]["role"], "-" if x is None else f"{x:.4f}", str(c.get("binding_control", c["cell"]
                                                                                    .get("target"))),
                _fmt(c.get("primary")) if "primary" in c else c.get("status", "-"), c.get("classification", "-"),
                _fmt(c.get("verdict_exact_with_lab")) if "verdict_exact_with_lab" in c else "-",
                _fmt(comp.get("reproducibility")) if comp else _fmt(c.get("compare_status_pass")),
                _fmt(comp.get("ablation_vanish")), _fmt(comp.get("knockout_vanish")),
                _fmt(comp.get("generalization"))]) + " |")
    L.append("\n## FWER across types at the joint boundary\n")
    for k, v in res["fwer_across_types_at_joint_boundary"].items():
        L.append(f"* {k}: {_fmt(v)} over {v['types']}")
    return "\n".join(L) + "\n"
