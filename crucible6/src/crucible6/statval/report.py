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
from .evaluate import FULL_COMPONENTS, cells_for

BAR_NULL, BAR_BOUNDARY, BAR_SECONDARY = 0.01, 0.05, 0.0375


def _cp(k: int, n: int, alpha: float = 0.05) -> list:
    """Clopper-Pearson exact interval through the beta quantiles (equal to statistical_analysis.clopper_pearson,
    tested; that pure-Python bisection is too slow for thousands of intervals at n = 2,000)."""
    from scipy.stats import beta
    k, n = int(k), int(n)
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def classify(k: int, n: int, bar: float) -> str:
    lo, hi = _cp(k, n)
    return "HOLDS" if hi <= bar else ("VIOLATED" if lo > bar else "UNRESOLVED")


def load_cell(out: Path, mtype: str, name: str):
    d = out / "eval" / mtype / name
    sol = json.loads((d / "solution.json").read_text()) if (d / "solution.json").exists() else None
    files = sorted(d.glob("chunk_*.npz"))
    if not files:
        return sol, None
    chunks = []
    for f in files:
        z = np.load(f)
        chunks.append({k: np.asarray(z[k]) for k in z.files if k != "meta"})
    keys = sorted({k for c in chunks for k in c})
    # a column absent from a chunk (e.g. a check never computed in a short-cut chunk) is NaN there
    cols = {k: np.concatenate([c.get(k, np.full(len(c["i"]), np.nan)) for c in chunks]) for k in keys}
    order = np.argsort(cols["i"])
    return sol, {k: v[order] for k, v in cols.items()}


def _nanmean(x):
    x = np.asarray(x, np.float64)
    return float(np.nanmean(x)) if np.isfinite(x).any() else None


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
    if cell.rule in ("repro", "gen_novel"):
        tgt = cell.target.split(":")[-1]
        q = cols[f"{tgt}:lfc"] == 1
        out["quantity"] = (f"P(LFC pass of {tgt})" if cell.rule == "repro" else
                           f"P(LFC pass of {tgt}), test-novel generalization compare")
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
        # component rates over the subsamples where every check was computed (i < FULL_COMPONENTS: unconditional)
        full = cols["i"] < FULL_COMPONENTS
        out["components_scope"] = f"subsamples i < {FULL_COMPONENTS} (every check computed)"
        out["components"] = {"reproducibility": _rate(cols["rep"][full] == 2),
                             "intervention": _rate(cols["intervention"][full] == 2),
                             "ablation_vanish": _rate(cols["abl"][full] == 2),
                             "knockout_vanish": _rate(cols["ko"][full] == 2),
                             "generalization": _rate(cols["gen"][full] == 2),
                             "gen_novel": _rate(cols["gen_novel"][full] == 2),
                             "gen_nuisance": _rate(cols["gen_nuis"][full] == 2),
                             "lab_exact": _rate(cols["lab_exact"][full] == 2)}
        out["reproducibility_all"] = _rate(cols["rep"] == 2)
        tgt = None
    out["per_control"] = {c: {"pass": _rate(cols[f"{c}:pass"] == 1), "lfc": _rate(cols[f"{c}:lfc"] == 1),
                              "bootstrap_only": _rate(cols[f"{c}:boot"] == 1),
                              "seed_rule": _rate(cols[f"{c}:seeds"] == 1),
                              "world_fraction_mean": _nanmean(cols[f"{c}:wfrac"]),
                              "delta_mean": _nanmean(cols[f"{c}:delta"])}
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


def describe_bank(path) -> dict:
    """Layout-level structure of a real bank (descriptive): how concentrated chance is across worlds."""
    from .models import Bank
    b = Bank(path)
    n = b.N
    top = np.argsort(-b.r, kind="stable")[: int(round(0.1 * n))]
    out = {"n_worlds": n, "random_rate": float(b.r.mean()),
           "random_worlds_zero": float(np.mean(b.r == 0)),
           "random_top_decile_share_of_mass": float(b.r[top].sum() / b.r.sum()) if b.r.sum() > 0 else None,
           "random_world_rate_quantiles": [float(x) for x in np.quantile(b.r, [0.5, 0.9, 0.99, 1.0])],
           "wait_rate": float(b.wt.mean()), "wait_worlds_any": float(np.mean(b.wt > 0)),
           "chance_score_top_decile_mean": float(np.sort(b.score)[-len(top):].mean()),
           "obs_only_rate": float(b.o.mean()), "obs_only_worlds_zero": float(np.mean(b.o == 0)),
           "obs_only_ablated": float(b.oa.mean()), "obs_only_knockout": float(b.ok.mean()),
           "obs_only_novel": float(b.ov.mean()), "obs_only_nuisance": float(b.ou.mean()),
           "random_novel": float(b.rv.mean()), "random_ablated": float(b.ra.mean()),
           "replay_patterns": [float(x) for x in b.p_pat.mean(1)], "lab_rates": [float(x) for x in b.LAB.mean(0)],
           "random_between_world_sd": float(b.r.std()),
           "random_within_world_sd_per_seed": float(np.sqrt(np.mean(
               b.R.reshape(n, -1, 4, b.R.shape[-1]).astype(np.float64).mean((2, 3)).var(1))))}
    if b.has_sitter:
        out.update({"sitter_rate": float(b.si.mean()), "sitter_ablated": float(b.sia.mean()),
                    "sitter_knockout": float(b.sik.mean())})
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
                           "bank_structure": describe_bank(out / "bank" / f"bank_{t}.npz"),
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


COMPACT = ("i", "verdict", "verdict_exact", "short_circuit", "rep", "intervention", "abl", "ko", "gen", "gen_novel",
           "gen_nuis", "lab_exact", "random:lfc", "frozen:lfc", "wait_only:lfc", "contingency_shuffled_replay:lfc",
           "random:boot", "wait_only:boot", "contingency_shuffled_replay:boot", "random:seeds", "wait_only:seeds",
           "contingency_shuffled_replay:seeds")


def export_evidence(out_dir, dest) -> dict:
    """Copy the banks, manifests, per-cell solutions, the report and a compact per-subsample record (int8 columns,
    one npz per type) into ``dest`` and write SHA256SUMS. Full per-subsample chunks are regenerable from the banks
    (every draw and bootstrap stream is keyed by (type, cell, index))."""
    import hashlib
    import shutil
    out, dest = Path(out_dir), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    files = []
    for t in TYPES:
        for suf in (".npz", ".manifest.json"):
            p = out / "bank" / f"bank_{t}{suf}"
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
                    v = np.nan_to_num(cols[k], nan=-9)
                    arrays[f"{c.name}|{k}"] = v.astype(np.int32 if k == "i" else np.int8)
        if arrays:
            with open(dest / f"records_{t}.npz", "wb") as f:
                np.savez_compressed(f, **arrays)
            files.append(f"records_{t}.npz")
        if sols:
            (dest / f"solutions_{t}.json").write_text(json.dumps(sols, indent=1, sort_keys=True, default=str))
            files.append(f"solutions_{t}.json")
    for name in ("results.json", "results.md"):
        p = out / "report" / name
        if p.exists():
            shutil.copy2(p, dest / name)
            files.append(name)
    sums = {f: hashlib.sha256((dest / f).read_bytes()).hexdigest() for f in sorted(files)}
    (dest / "SHA256SUMS").write_text("".join(f"{h}  {f}\n" for f, h in sums.items()))
    return sums
