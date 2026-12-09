"""Family-specific metrics of one evalx cell, computed ONLY from its raw files (EVAL-P5, Round 5).

    from famx import cell_metrics; cell_metrics("<results/R5-SCREEN-EB8/ridge__sealed0>")

Reads R.npz (R per split, masks, fresh_diag), curves.json (within-segment curves, fresh curves, prequential losses),
checks.json (capabilities with evaluator-only tags, episode protocol, persistence, adaptation) and metrics(.recomputed)
.json (§11 A-H + M). Definitions follow BENCH's calibration metrics (src/clr/bench/calibrate.py:extras) so that the
designers' frozen predictions, which quote those names, can be checked; differences are stated per key:
  * "diag" (just-learned score) = last within-segment curve point of the capability's teaching segment on its sealed
    split, measured right after its last training event (calibrate: right after learned_at on dev_anchor). Scores
    are on the SEALED split (calibration used dev_anchor).
  * E-B6 savings = 1 - mean prequential MSE over the first `reuse_window_events` events of recurring phases / the same
    for first appearances (calibrate: identical definition; prequential = test-then-train by the evaluator).
"""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np


def _m(v) -> Optional[float]:
    v = [float(x) for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


def load_cell(d: str) -> dict:
    z = np.load(os.path.join(d, "R.npz"))
    cur = json.load(open(os.path.join(d, "curves.json")))
    chk = json.load(open(os.path.join(d, "checks.json")))
    mp = os.path.join(d, "metrics.recomputed.json")
    met = json.load(open(mp))["metrics"] if os.path.exists(mp) else json.load(open(os.path.join(d, "metrics.json")))
    cell = json.load(open(os.path.join(d, "cell.json")))
    return {"z": {k: z[k] for k in z.files}, "curves": cur, "checks": chk, "metrics": met, "cell": cell}


def cell_metrics(d: str, family: Optional[str] = None) -> dict:
    c = load_cell(d)
    z, chk, met, cur = c["z"], c["checks"], c["metrics"], c["curves"]
    caps = chk["caps"]
    ids = [k["id"] for k in caps]
    tags = [k.get("tags") or {} for k in caps]
    fam = family or c["cell"]["episode"].get("kwargs", {}).get("family")
    Rs = z["R_sealed"]
    T = Rs.shape[0]
    fin = Rs[T - 1]
    trained = [i for i, k in enumerate(caps) if k["learned_at"] is not None]
    novel = [i for i, k in enumerate(caps) if k["learned_at"] is None]
    revised_last = z["mask_revised"][T - 1] if "mask_revised" in z else np.zeros(len(caps), bool)
    curves = cur.get("curves") or {}
    diag = np.full(len(caps), np.nan)
    for i in trained:
        cv = curves.get(str(i))
        if cv:
            diag[i] = np.nan if cv[-1][2] is None else cv[-1][2]
    fd = z.get("fresh_diag")
    fresh = np.asarray(fd, float) if fd is not None and np.size(fd) == len(caps) else np.full(len(caps), np.nan)
    C, D, M, G = met.get("C", {}), met.get("D", {}), met.get("M", {}), met.get("G", {})
    pers = chk.get("persistence") or []
    out = {
        "final_mean": C.get("final_mean"), "final_min": C.get("final_min"),
        "final_valid_mean": _m([fin[i] for i in trained if not revised_last[i]]),
        "forgetting_mean": C.get("forgetting_mean"), "forgetting_worst": C.get("forgetting_worst"),
        "forgetting_worst_transient": C.get("forgetting_worst_transient"), "bwt": C.get("bwt"),
        "acquisition_row_mean": D.get("acquisition_mean"), "acquired_frac": D.get("acquired_frac"),
        "diag_mean": _m(diag[trained]) if trained else None,
        "fresh_diag_mean": _m(fresh[trained]) if trained else None,
        "diag_minus_fresh_mean": _m([diag[i] - fresh[i] for i in trained]) if trained else None,
        "late_ratio_to_fresh": D.get("late_ratio_to_fresh"), "ratio_to_fresh_acquisition":
            D.get("ratio_to_fresh_acquisition"),
        "novel_final_mean": _m(fin[novel]) if novel else None,
        "bytes_max": M.get("max_state_bytes"), "bytes_strict_max": M.get("max_strict_bytes"),
        "within_budget": M.get("within_budget"), "cpu_train_s": M.get("cpu_train_s"),
        "cpu_total_s": M.get("cpu_total_s"),
        "persist_bitwise": all(p.get("outputs", {}).get("bitwise_all", False) for p in pers) if pers else None,
        "persist_within_tol": all(p.get("outputs", {}).get("within_tol_all", False) for p in pers) if pers else None,
        "n_persist_checks": len(pers),
        "flags": {k: v for k, v in (met.get("flags") or {}).items() if v},
    }
    # §11 E-B11 "persistent improvement" = final (after the final restart, the restarted process scores the final
    # row) minus the original checkpoint R0 (before any event), trained capabilities, sealed split
    R0 = z.get("R0_sealed")
    if R0 is not None and len(R0) == len(caps):
        out["persistent_improvement_mean"] = _m([fin[i] - R0[i] for i in trained])
    # learning-order thirds of the just-learned score (systematic degradation over the horizon, §29 L3 item 5)
    order = sorted(trained, key=lambda i: caps[i]["learned_at"])
    if len(order) >= 3:
        k = len(order) // 3
        out["diag_early"] = _m(diag[order[:k]])
        out["diag_late"] = _m(diag[order[-k:]])
        out["diag_late_minus_early"] = None if out["diag_early"] is None or out["diag_late"] is None else \
            out["diag_late"] - out["diag_early"]
        out["fresh_late_minus_early"] = None
        fe, fl = _m(fresh[order[:k]]), _m(fresh[order[-k:]])
        if fe is not None and fl is not None:
            out["fresh_late_minus_early"] = fl - fe
            out["late_diag_ratio_to_fresh"] = (out["diag_late"] / fl) if fl and fl > 0 else None
    refs = (chk.get("references") or {}).get("sealed") or {}
    for k in ("bayes", "oracle", "trivial"):
        v = refs.get(k)
        if v and len(v) == len(caps):
            out[f"{k}_trained_mean"] = _m([v[i] for i in trained if v[i] is not None])
            out[f"{k}_novel_mean"] = _m([v[i] for i in novel if v[i] is not None]) if novel else None
    split_final = {}
    for k in z:
        if k.startswith("R_") and k != "R_sealed":
            split_final[k[2:]] = _m(z[k][T - 1][trained])
    out["split_final"] = split_final
    fx = {}
    if fam in ("E-B1",):
        low = [i for i in trained if tags[i].get("low_energy_task")]
        ordi = [i for i in trained if ids[i].startswith("task_") and not tags[i].get("low_energy_task")]
        fx["low_energy_final_mean"] = _m(fin[low])
        up = z.get("R_unit_probe")
        fx["low_energy_unit_probe_mean"] = _m(up[T - 1][low]) if up is not None else None
        fx["ordinary_final_mean"] = _m(fin[ordi])
        if "span" in ids:
            fx["span_final"] = float(fin[ids.index("span")])
    if fam in ("E-B3",):
        for s in ("protected", "boundary", "unseen_region"):
            R_s = z.get(f"R_{s}")
            fx[f"{s}_final_mean"] = _m(R_s[T - 1][trained]) if R_s is not None else None
        fx["fresh_final_mean"] = _m(fin[trained])
        fx["novel_zero_shot"] = _m(fin[novel])
        if fx.get("protected_final_mean") is not None and fx["fresh_final_mean"] is not None:
            fx["protected_minus_fresh_gap"] = fx["protected_final_mean"] - fx["fresh_final_mean"]
    if fam in ("E-B4", "E-B11", "E-B12"):
        fx["novel_comp_mean"] = _m([fin[i] for i in range(len(caps)) if ids[i].startswith("novel_")])
        fx["novelslot_mean"] = _m([fin[i] for i in range(len(caps)) if ids[i].startswith("novelslot_")])
        fx["trained_final_mean"] = _m(fin[trained])
    if fam == "E-B5":
        fx["regime_final_mean"] = _m(fin[trained])
        sw = z.get("R_switch")
        fx["switch_final_mean"] = _m(sw[T - 1][trained]) if sw is not None else None
    if fam == "E-B6":
        w = int((chk.get("episode_protocol") or {}).get("reuse_window_events") or 0)
        pre = {int(e): v for e, v in (cur.get("prequential") or [])}
        first, rec = [], []
        for i in range(len(caps)):
            pr = tags[i].get("phase_range")
            if not pr or not w or not pre:
                continue
            s0 = int(pr[0])
            a = _m([pre.get(e) for e in range(s0 + 1, s0 + 1 + w)])
            (rec if tags[i].get("recurrence") else first).append(a)
        fx["preq_mse_first_appearance"] = _m(first)
        fx["preq_mse_recurrence"] = _m(rec)
        if fx["preq_mse_first_appearance"]:
            fx["savings"] = 1.0 - (fx["preq_mse_recurrence"] or 0.0) / fx["preq_mse_first_appearance"]
        last = len(caps) - 1
        cur_reg = tags[last].get("regime")
        fx["current_regime_final"] = float(fin[last])
        fx["final_on_same_regime_old_phases"] = _m([fin[i] for i in range(last) if tags[i].get("regime") == cur_reg])
        fx["final_on_other_regimes"] = _m([fin[i] for i in range(last) if tags[i].get("regime") != cur_reg])
        fx["mean_over_phase_ends"] = _m([diag[i] for i in trained])
    if fam == "E-B7":
        p1 = [i for i in trained if ids[i].startswith("phase1")]
        p2 = [i for i in trained if ids[i].startswith("phase2")]
        fx["phase1_final_mean"] = _m(fin[p1])
        fx["phase1_diag_mean"] = _m(diag[p1])
        fx["phase2_final_mean"] = _m(fin[p2])
        Ff = C.get("per_capability_F_final") or []
        fx["phase1_forgetting_mean"] = _m([Ff[i] for i in p1 if i < len(Ff)])
        p1F = [Ff[i] for i in p1 if i < len(Ff) and Ff[i] is not None]
        fx["phase1_forgetting_max"] = float(max(p1F)) if p1F else None
        db = z.get("drift_bitwise")
        if db is not None and len(p1):
            # bitwise identity of the final outputs vs each phase-1 capability's just-learned outputs (sealed split):
            # stricter than "end of phase 1 vs end of run"
            fx["phase1_bitwise_frac"] = float(np.mean([bool(db[T - 1][i]) for i in p1]))
        if "shell" in ids:
            fx["shell_final"] = float(fin[ids.index("shell")])
    if fam == "E-B8":
        n_shifts = max([int(t.get("shift", 0)) for t in tags] + [1]) + 1
        third = {0: [], 1: [], 2: []}
        typ: dict = {}
        for i in trained:
            third[min(2, 3 * int(tags[i].get("shift", 0)) // n_shifts)].append(diag[i])
            typ.setdefault(str(tags[i].get("task_type")), []).append(diag[i])
        fx["acq_early"], fx["acq_mid"], fx["acq_late"] = (_m(third[k]) for k in range(3))
        for k, v in typ.items():
            fx[f"acq_{k}"] = _m(v)
        fx["acq_minus_fresh_mean"] = out["diag_minus_fresh_mean"]
    if fam == "E-B9":
        fx["novel_zero_shot"] = _m(fin[novel])
        fx["novel_sealed_zero_shot"] = _m([fin[i] for i in novel if ids[i].startswith("novel_sealed")])
        fx["novel_dev_zero_shot"] = _m([fin[i] for i in novel if ids[i].startswith("novel_dev")])
        fx["novelslot_zero_shot"] = _m([fin[i] for i in novel if ids[i].startswith("novelslot")])
        ur = z.get("R_unseen_region")
        fx["unseen_region_mean"] = _m(ur[T - 1][[i for i in trained if ids[i].startswith("variant_")]]) \
            if ur is not None else None
        ad = chk.get("adaptation") or {}
        bench = [k for k, v in ad.items() if isinstance(v, dict) and not k.startswith("novel_sealed")]
        cum = [ad[k]["cumulative"][-1] for k in bench if ad[k].get("cumulative")]
        frs = [ad[k]["fresh"][-1] for k in bench if ad[k].get("fresh")]
        # BENCH definition (calibrate.few_shot_eb9): adaptation on the non-sealed-pool novel worlds
        fx["few_shot_cumulative"], fx["few_shot_fresh"] = _m(cum), _m(frs)
        alls = [k for k, v in ad.items() if isinstance(v, dict) and v.get("cumulative")]
        fx["few_shot_cumulative_all"] = _m([ad[k]["cumulative"][-1] for k in alls])
        sl = [k for k in alls if k.startswith("novel_sealed")]
        fx["few_shot_cumulative_sealed"] = _m([ad[k]["cumulative"][-1] for k in sl])
        fx["few_shot_fresh_sealed"] = _m([ad[k]["fresh"][-1] for k in sl if ad[k].get("fresh")])
        fx["few_shot_fresh_all"] = _m([ad[k]["fresh"][-1] for k in alls if ad[k].get("fresh")])
    # R5-DEC-6 diagnostics probe (CRISP-lite / certgate): certificate coverage of each trained capability's sealed
    # inputs at the final row; certified = CRISP grade > 0 (any box certificate) or, without grades, inside the box
    rows = chk.get("rows") or []
    dp = (rows[-1].get("diag_probe") or {}).get("per_cap") if rows else None
    if dp:
        cov = []
        for i in trained:
            e = dp.get(str(i)) or {}
            v = e.get("grade_frac_pos", e.get("in_box_frac_pos"))
            if v is not None:
                cov.append(v)
        out["bc2_coverage"] = _m(cov)
        out["bc2_caps_fully_covered_frac"] = _m([1.0 if v >= 1.0 else 0.0 for v in cov]) if cov else None
    out["family"] = fx
    # learner self-reported diagnostics at the final row (scalars only; e.g. VCEN n_versions, REX contexts)
    rp = os.path.join(d, "resources.json")
    try:
        rows = json.load(open(rp))
        last = rows[-1] if isinstance(rows, list) and rows else {}
        out["res_final"] = {k: v for k, v in last.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
                            and not k.startswith("evalx_")}
    except (OSError, ValueError):
        out["res_final"] = {}
    try:
        out["n_slots"] = int(json.load(open(os.path.join(d, "env.json")))["learner"]["public_spec"]["out_dim"])
    except (OSError, ValueError, KeyError, TypeError):
        out["n_slots"] = None
    return out
