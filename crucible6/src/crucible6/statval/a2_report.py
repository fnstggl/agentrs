"""Round 2 report (docs/STAT_C6SCI3_A2.md section 7-8): rates, Clopper-Pearson classification, per-type verdict,
the vanish-test cells, multiplicity, bank structure and the compact evidence. A NEW code path (round 1's report is
imported for its helpers only)."""
from __future__ import annotations

import hashlib
import io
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


def _scope_from_chunks(out: Path) -> dict:
    """R5: the scope line, read from the evaluation chunks (rule sha, levels sha, family); W / S / E are per cell."""
    for f in sorted((out / "eval").rglob("chunk_*.npz")):
        m = json.loads(str(np.load(f)["meta"]))
        if "scope" in m:
            return {k: v for k, v in m["scope"].items() if k not in ("W", "S", "E_candidate", "E_controls", "E_frozen")}
    return {"status": "no evaluation chunk yet"}


def bank_structure(path) -> dict:
    z = np.load(path)
    f = lambda a: float(np.asarray(a, np.float64).mean())           # noqa: E731
    r = np.asarray(z["R"], np.float64).mean((1, 2))
    out = {"n_worlds": int(len(r)), "random_rate": f(z["R"]), "random_worlds_zero": float(np.mean(r == 0)),
           "random_top_decile_share_of_mass": (float(np.sort(r)[-len(r) // 10:].sum() / r.sum()) if r.sum() > 0
                                               else None),
           "wait_rate": f(z["WT"]), "wait_worlds_any": float(np.mean(np.asarray(z["WT"]).max(1) > 0)),
           "lab_rates": [f(x) for x in np.asarray(z["LAB"]).T],
           "candidate_sources": "reference v2 (R10)" if "O2" in z.files else ("reference v1" if "O" in z.files
                                                                              else "pending")}
    if "O" in z.files:
        out.update({"obs_only": f(z["O"]), "obs_only_worlds_zero": float(np.mean(np.asarray(z["O"]).max(1) == 0)),
                    "obs_only_ablated": f(z["OA"]), "obs_only_novel": f(z["OV"]), "obs_only_nuisance": f(z["OU"]),
                    "replay_patterns": [f(x) for x in z["P"]]})
    if "O2" in z.files:                                     # R10: reference-v2 candidate sources
        out.update({"ref2_obs_only": f(z["O2"]), "ref2_obs_only_novel": f(z["OV2"]),
                    "ref2_obs_only_nuisance": f(z["OU2"]), "ref2_obs_only_ablated": f(z["OA2"]),
                    "ref2_worlds_zero": float(np.mean(np.asarray(z["O2"]).max((1, 2)) == 0)),
                    "ref2_replay_patterns": [f(x) for x in z["P2"]]})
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
        cells, need_ext = {}, []
        for c in cells_for(t, (1, 2)):
            sol, cols = load_cell(out, t, c.name)
            e = summarise(c, sol, cols)
            e["tier"] = c.tier
            _, xcols = load_cell(out, t, c.name + "+ext")
            if xcols is not None:                       # R3: classified on the independent extension only
                e["first_n"] = {k: e.get(k) for k in ("primary", "classification", "secondary_3.75pct")}
                x = summarise(c, sol, xcols)
                e.update({k: x.get(k) for k in ("n", "primary", "classification", "secondary_3.75pct")})
                e["extension"] = "R3: independent stream, n 8,000; classified on these subsamples only"
            elif "classification" in e and e["cell"]["role"] in ("primary", "lfc"):
                lo, hi = e["primary"]["ci95"]
                if lo <= e["bar"] < hi:
                    need_ext.append(c.name)
            cells[c.name] = e
        req = {k: v for k, v in cells.items() if v["cell"]["role"] in ("primary", "lfc") and v["tier"] == 1}
        prim = [v for v in req.values() if "classification" in v]
        missing = [k for k, v in req.items() if "classification" not in v and v.get("status") != "INFEASIBLE"]
        cls = [v["classification"] for v in prim]
        verdict = ("FAILS" if "VIOLATED" in cls else
                   "VALIDATED" if cls and all(x == "HOLDS" for x in cls) and not missing else "NOT VALIDATED")
        infeasible = [k for k, v in cells.items() if v.get("status") == "INFEASIBLE"]
        if verdict == "VALIDATED" and infeasible:
            verdict = f"VALIDATED for the constructible cells; not constructible (R4): {', '.join(infeasible)}"
        bm = json.loads((out / "a2bank" / f"bank_{t}.manifest.json").read_text())
        by_design = {}
        for dz, S in (("A (W 64, S 5: Phase 3 scope)", 5), ("C (W 32, S 3: comparison)", 3)):
            rd = {k: v for k, v in req.items() if v["cell"]["S"] == S}
            cd = [v["classification"] for v in rd.values() if "classification" in v]
            md = [k for k, v in rd.items() if "classification" not in v and v.get("status") != "INFEASIBLE"]
            by_design[dz] = {"verdict": ("FAILS" if "VIOLATED" in cd else "VALIDATED" if cd and all(
                x == "HOLDS" for x in cd) and not md else "NOT VALIDATED"),
                "unresolved": [k for k, v in rd.items() if v.get("classification") == "UNRESOLVED"],
                "violated": [k for k, v in rd.items() if v.get("classification") == "VIOLATED"]}
        res["types"][t] = {"verdict": verdict, "verdict_by_design": by_design, "bank_structure": bank_structure(bp),
                           "cells": cells,
                           "needs_extension_R3": need_ext, "bank_disc_d3_v2_sha256": bm.get("disc_d3_v2_sha256"),
                           "tier2_not_run": [k for k, v in cells.items() if v["tier"] == 2 and v.get("n") is None
                                             and v.get("status") != "INFEASIBLE"],
                           "primary_missing": missing,
                           "infeasible": infeasible,
                           "unresolved": [k for k, v in cells.items() if v.get("classification") == "UNRESOLVED"],
                           "violated": [k for k, v in cells.items() if v.get("classification") == "VIOLATED"]}
    res["multiplicity"] = {}
    for model in ("A4", "C4"):
        try:
            res["multiplicity"][model] = multiplicity(out, model)
        except (KeyError, IndexError, FileNotFoundError, TypeError) as e:     # pools not complete
            res["multiplicity"][model] = {"status": f"not available: {type(e).__name__}: {e}"}
    res["scope"] = _scope_from_chunks(out)
    vs = [v["verdict"].split(" ")[0] for v in res["types"].values()]
    res["overall"] = {"types": {t: v["verdict"] for t, v in res["types"].items()},
                      "all": ("FAILS" if "FAILS" in vs else "VALIDATED" if vs and all(v == "VALIDATED" for v in vs)
                              else "NOT VALIDATED")}
    d = out / "report"
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "a2_results.json.tmp"
    tmp.write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    os.replace(tmp, d / "a2_results.json")
    (d / "a2_results.md").write_text(markdown(res))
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
    for name in ("a2_results.json", "a2_results.md"):
        p = out / "report" / name
        if p.exists():
            shutil.copy2(p, dest / p.name)
            files.append(p.name)
    sums = {f: hashlib.sha256((dest / f).read_bytes()).hexdigest() for f in sorted(files)}
    (dest / "SHA256SUMS").write_text("".join(f"{h}  {f}\n" for f, h in sums.items()))
    return sums


def export_extensions(out: Path, dest: Path) -> dict:
    """WS-REV's closure condition (REV_C6SCI3_A2): the full R3 extension records (<cell>+ext, n 8,000 each) as
    records_ext.npz (the COMPACT int8 columns, keys "<type>/<cell>+ext|<column>", plus each cell's first-chunk
    metadata as JSON), appended to SHA256SUMS. Every file already listed keeps its bytes; its hash is re-checked."""
    import zipfile
    sums_p = dest / "SHA256SUMS"
    listed = dict(reversed(line.split("  ", 1)) for line in sums_p.read_text().splitlines() if line.strip())
    for f, h in listed.items():
        if hashlib.sha256((dest / f).read_bytes()).hexdigest() != h:
            raise RuntimeError(f"{f} no longer matches SHA256SUMS")
    arrays, cells = {}, []
    for t in TYPES:
        for d in sorted((out / "eval" / t).glob("*+ext")):
            _, cols = load_cell(out, t, d.name)
            if cols is None:
                continue
            cells.append(f"{t}/{d.name}")
            for k in COMPACT:
                if k in cols:
                    arrays[f"{t}/{d.name}|{k}"] = np.nan_to_num(cols[k], nan=-9).astype(np.int32 if k == "i" else np.int8)
            first = sorted(d.glob("chunk_*.npz"))[0]
            arrays[f"{t}/{d.name}|meta"] = np.asarray(str(np.load(first)["meta"]))
    name = "records_ext.npz"
    with zipfile.ZipFile(dest / name, "w", zipfile.ZIP_DEFLATED) as z:      # fixed timestamps: reproducible bytes
        for k in sorted(arrays):
            buf = io.BytesIO()
            np.save(buf, arrays[k], allow_pickle=False)
            zi = zipfile.ZipInfo(k + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, buf.getvalue())
    listed[name] = hashlib.sha256((dest / name).read_bytes()).hexdigest()
    sums_p.write_text("".join(f"{listed[f]}  {f}\n" for f in sorted(listed)))
    return {"cells": cells, "n": {c: int(len(arrays[f"{c}|i"])) for c in cells}, "sha256": listed[name],
            "bytes": (dest / name).stat().st_size}


def _f(r) -> str:
    if not r or not r.get("n"):
        return "-"
    lo, hi = r["ci95"]
    return f"{100 * r['rate']:.2f} [{100 * lo:.2f}, {100 * hi:.2f}] ({r['k']}/{r['n']})"


def markdown(res: dict) -> str:
    """A compact results table per type (R5: the scope line first)."""
    L = ["# C6-SCI-3 round 2: DISC_D3 v3 on Family A v2 (DEVELOPMENT)", "",
         "Scope: " + json.dumps(res.get("scope", {}), sort_keys=True), "",
         f"Overall: **{res['overall']['all']}**", ""]
    for t, v in res["types"].items():
        L += [f"## {t}: {v['verdict']}", "",
              "By design: " + "; ".join(f"{k}: {d['verdict']}" for k, d in v.get("verdict_by_design", {}).items()),
              "", "| cell | tier | role | W | S | x | binding | P | class | sec 3.75% |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for name, c in v["cells"].items():
            sol = c.get("solution") or {}
            x = sol.get("x")
            cs = c["cell"]
            L.append("| " + " | ".join(str(z) for z in [
                name + (" (R3 ext)" if "extension" in c else ""), c.get("tier"), cs["role"], cs["W"], cs["S"],
                "-" if x is None else f"{x:.4f}", c.get("binding_control", cs.get("target")),
                _f(c.get("primary")) if "primary" in c else c.get("status", "-"), c.get("classification", "-"),
                c.get("secondary_3.75pct", "-")]) + " |")
        L.append("")
    for model, m in res.get("multiplicity", {}).items():
        if "global_null_K4" not in m:
            continue
        L += [f"## Multiplicity, model {model} (alpha_family {m['alpha_family']})", "",
              "| rule | global null K 4 | K 1 | shared worlds K 4 | 6 arms (upper) | draft structure (upper) |",
              "|---|---|---|---|---|---|"]
        for r in ("base", "holm", "confirm", "pertype"):
            a = m.get("arms", {}).get(r, {})
            L.append(f"| {r} | {_f(m['global_null_K4'].get(r))} | {_f(m['global_null_K1'].get(r))} | "
                     f"{_f(m.get('global_null_shared_K4', {}).get(r))} | "
                     f"{100 * a.get('six_arms_K_upper', float('nan')):.2f} | "
                     f"{100 * a.get('draft_structure_upper', float('nan')):.2f} |")
        L.append(f"\nAnalytic bound (draft): {json.dumps(m.get('arms', {}).get('analytic_bound_draft'))}\n")
    return "\n".join(L) + "\n"
