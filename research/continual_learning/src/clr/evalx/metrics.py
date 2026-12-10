"""§11 A-H metrics computed ONLY by the evaluator, from an evaluation record (clr.evalx.evaluator.Evaluator.run).

Conventions (PROTOCOL §5):
  * R[t, i] = score of capability i on its sealed split after evaluation row t (higher is better). Cells of
    not-yet-learned capabilities are evaluated (forward transfer) but never enter forgetting; "revised" cells (ground
    truth legitimately changed) are excluded from C and reported under F; failed cells are NaN and counted, never
    filled in.
  * C uses exactly F_i(t) = max(0, max_{k in [l_i, t]} R[k, i] - R[t, i]) with l_i the row at which i was learned —
    evaluation rows only. (clr.metrics.max_previous also includes the within-task curve end measured BEFORE end_task;
    for learners whose end_task changes predictions the two differ — see CHANGELOG / KB_ENTRIES.)
  * Scores of different kinds are never averaged together: an episode has one kind (accuracy in [0, 1] or R^2 clipped
    to [-1, 1]); the Level-3 milestones (mean <= 0.005, worst <= 0.02) are stated for [0, 1]-scaled scores.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

L3_MEAN, L3_WORST = 0.005, 0.02
TWELVE_NINES_TRIALS = 2.996e12      # -ln(0.05) / 1e-12: zero failures in this many iid trials -> p_fail < 1e-12 (95%)


def cp_upper(k: int, n: int, level: float = 0.95) -> Optional[float]:
    """One-sided Clopper-Pearson upper bound of a failure probability (k failures in n trials)."""
    if n <= 0:
        return None
    if k >= n:
        return 1.0
    from scipy import stats
    return float(stats.beta.ppf(level, k + 1, n - k))


def _q(v: np.ndarray, q: float) -> Optional[float]:
    return float(np.quantile(v, q)) if len(v) else None


def _mean(v) -> Optional[float]:
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    return float(v.mean()) if len(v) else None


def _auc(curve: Sequence) -> float:
    c = np.asarray([p[2] for p in curve], float)
    if len(c) < 2:
        return float(c[0]) if len(c) else float("nan")
    return float(np.trapezoid(c, dx=1.0 / (len(c) - 1)))


def _samples_to(curve: Sequence, frac: float = 0.9) -> Optional[int]:
    c = np.asarray([p[2] for p in curve], float)
    s = [p[1] for p in curve]
    if len(c) < 2 or not np.isfinite(c).all() or c[-1] <= c[0]:
        return None
    k = int(np.argmax(c - c[0] >= frac * (c[-1] - c[0])))
    return int(s[k])


def forgetting_table(R: np.ndarray, learned_row: np.ndarray, revised: np.ndarray) -> dict:
    """Per capability: F at the final row (NaN if that cell is revised / failed / never learned) and worst transient
    F over the run; running max restricted to valid (non-revised, finite) cells."""
    T, C = R.shape
    F_final = np.full(C, np.nan)
    F_trans = np.full(C, np.nan)
    F_all = np.full((T, C), np.nan)
    for i in range(C):
        l = learned_row[i]
        if l < 0:
            continue
        best = -np.inf
        for t in range(l, T):
            if revised[t, i] or not np.isfinite(R[t, i]):
                continue
            best = max(best, R[t, i])
            F_all[t, i] = max(0.0, best - R[t, i])
        if np.isfinite(F_all[:, i]).any():
            F_trans[i] = np.nanmax(F_all[:, i])
        F_final[i] = F_all[T - 1, i]
    return {"F_final": F_final, "F_transient": F_trans, "F": F_all}


def compute(rec: dict, thresholds: Optional[dict] = None) -> dict:
    th = {"L3_mean": L3_MEAN, "L3_worst": L3_WORST, "plasticity_ratio": 0.95, "acquired_frac": 0.5,
          "routing_purity": 0.9, "per_query_reg_rel": 0.01, "batch_rtol": 1e-4}
    th.update(thresholds or {})
    R = np.asarray(rec["R"]["sealed"], float)
    T, C = R.shape
    caps = rec["caps"]
    learned = np.asarray(rec["masks"]["learned"], bool)
    revised = np.asarray(rec["masks"]["revised"], bool)
    failed = np.asarray(rec["masks"]["failed"], bool)
    lrow = np.array([c["learned_row"] for c in caps])
    novel = np.array([c["novel"] for c in caps])
    chance = np.array([c["chance"] for c in caps])
    kind = caps[0]["kind"] if caps else None
    last = T - 1
    learned_caps = np.flatnonzero(lrow >= 0)
    old = np.array([i for i in learned_caps if lrow[i] < last], int)
    out: dict = {"kind": kind, "score": "accuracy" if kind == "classification" else "R2 clipped at -1",
                 "T_rows": T, "n_capabilities": C, "n_learned": int(len(learned_caps)), "n_old": int(len(old)),
                 "n_novel": int(novel.sum()), "n_failed_cells": int(failed.sum()),
                 "n_nan_cells": int((~np.isfinite(R)).sum()), "setting": rec.get("setting"),
                 "control": rec.get("control")}

    # ---------------- C: old-task generalisation ----------------
    ft = forgetting_table(R, lrow, revised)
    Ff = ft["F_final"][old] if len(old) else np.zeros(0)
    Ff = Ff[np.isfinite(Ff)]
    Ftr = ft["F_transient"][old] if len(old) else np.zeros(0)
    Ftr = Ftr[np.isfinite(Ftr)]
    acq = np.array([R[lrow[i], i] if lrow[i] >= 0 else np.nan for i in range(C)])
    fin = R[last]
    bwt = [fin[i] - acq[i] for i in old if np.isfinite(fin[i]) and np.isfinite(acq[i]) and not revised[last, i]]
    out["C"] = {
        "forgetting_mean": _mean(Ff), "forgetting_median": _q(Ff, 0.5), "forgetting_p95": _q(Ff, 0.95),
        "forgetting_p99": _q(Ff, 0.99) if len(Ff) >= 100 else None,
        "forgetting_worst": float(Ff.max()) if len(Ff) else None,
        "forgetting_worst_transient": float(Ftr.max()) if len(Ftr) else None,
        "bwt": _mean(bwt),
        "final_mean": _mean(fin[learned_caps]) if len(learned_caps) else None,
        "final_min": float(np.nanmin(fin[learned_caps])) if len(learned_caps) and np.isfinite(
            fin[learned_caps]).any() else None,
        "n_old_scored": int(len(Ff)),
        "per_capability_F_final": [None if not np.isfinite(x) else float(x) for x in ft["F_final"]],
        "per_capability_F_transient": [None if not np.isfinite(x) else float(x) for x in ft["F_transient"]],
        "definition": "F_i(t)=max(0, max_{k in [l_i,t]} R[k,i]-R[t,i]); rows only; revised/failed cells excluded",
    }
    for sname in rec["R"]:
        if sname == "sealed":
            continue
        Rd = np.asarray(rec["R"][sname], float)
        fd = forgetting_table(Rd, lrow, revised)["F_final"][old] if len(old) else np.zeros(0)
        fd = fd[np.isfinite(fd)]
        out["C"][f"{sname}:forgetting_mean"] = _mean(fd)
        out["C"][f"{sname}:forgetting_worst"] = float(fd.max()) if len(fd) else None

    # ---------------- D: learning and plasticity ----------------
    acq_lb = np.asarray(rec.get("acq_lower_bound", np.full(C, np.nan)), float)
    acquired = np.array([np.isfinite(acq_lb[i]) and acq_lb[i] > chance[i] for i in learned_caps], bool)
    curves = {int(k): v for k, v in (rec.get("curves") or {}).items()}
    order = sorted(learned_caps, key=lambda i: (lrow[i], i))
    thirds = np.array_split(np.array(order, int), 3) if len(order) >= 3 else [np.array(order, int)] * 3
    fresh = rec.get("fresh") or {}
    fdiag = np.asarray(fresh.get("diag", np.full(C, np.nan)), float)
    fpre = np.asarray(fresh.get("pre", np.full(C, np.nan)), float)
    fcurves = {int(k): v for k, v in (fresh.get("curves") or {}).items()}

    def ratio(a, b):
        """Ratio of means; undefined (None) when the reference mean is <= 0 (signed R^2 scores would invert it)."""
        a, b = _mean(a), _mean(b)
        return None if a is None or b is None or b <= 1e-12 else a / b

    def diff(a, b):
        a, b = _mean(a), _mean(b)
        return None if a is None or b is None else a - b

    auc = {i: _auc(curves[i]) for i in learned_caps if i in curves}
    fauc = {i: _auc(fcurves[i]) for i in learned_caps if i in fcurves}
    D = {
        "acquisition_mean": _mean(acq[learned_caps]),
        "acquired_frac": float(acquired.mean()) if len(acquired) else None,
        "acquired_rule": "one-sided 95% lower bound of the just-learned score > chance (majority-class rate / 0 R^2)",
        "curve_auc_mean": _mean(list(auc.values())),
        "samples_to_90pct_mean": _mean([_samples_to(curves[i]) for i in learned_caps if i in curves and
                                        _samples_to(curves[i]) is not None]),
        "ratio_to_fresh_acquisition": ratio(acq[learned_caps], fdiag[learned_caps]),
        "diff_to_fresh_acquisition": diff(acq[learned_caps], fdiag[learned_caps]),
        "ratio_to_fresh_auc": ratio([auc[i] for i in auc if i in fauc], [fauc[i] for i in auc if i in fauc]),
        "ratio_to_best_matched_baseline": None,
        "ratio_to_best_matched_baseline_note": "cross-run quantity: computed by the experiment's comparison script",
    }
    for name, idx in zip(("early", "middle", "late"), thirds):
        D[f"{name}_acquisition"] = _mean(acq[idx]) if len(idx) else None
        D[f"{name}_auc"] = _mean([auc[i] for i in idx if i in auc])
        D[f"{name}_ratio_to_fresh"] = ratio(acq[idx], fdiag[idx]) if len(idx) else None
        D[f"{name}_diff_to_fresh"] = diff(acq[idx], fdiag[idx]) if len(idx) else None
    # evalx v1.5: segment-end acquisition. `acquisition_*` above is R at the capability's learned ROW, which lags its
    # teaching segment by up to eval_every_segments - 1 segments (E-B14 evaluates every 50 of 1,000 segments), so it
    # mixes acquisition with forgetting. The last point of the within-segment curve is the score at the END of the
    # capability's own teaching segment (before its end_task call), directly comparable to the fresh learner's
    # end-of-segment score (fresh diag, taken after end_task).
    seg_end = np.array([curves[i][-1][2] if i in curves and curves[i] else np.nan for i in range(C)], float)
    lag = [int(rec["row_segment"][lrow[i]]) - int(caps[i].get("teach_segment", -1))
           for i in learned_caps if lrow[i] >= 0 and "row_segment" in rec and caps[i].get("teach_segment", -1) >= 0]
    D["learned_row_lag_segments_max"] = max(lag) if lag else None
    D["segment_end_acquisition"] = _mean(seg_end[learned_caps])
    D["segment_end_ratio_to_fresh"] = ratio(seg_end[learned_caps], fdiag[learned_caps])
    D["segment_end_diff_to_fresh"] = diff(seg_end[learned_caps], fdiag[learned_caps])
    for name, idx in zip(("early", "middle", "late"), thirds):
        D[f"{name}_segment_end_acquisition"] = _mean(seg_end[idx]) if len(idx) else None
        D[f"{name}_segment_end_ratio_to_fresh"] = ratio(seg_end[idx], fdiag[idx]) if len(idx) else None
        D[f"{name}_segment_end_diff_to_fresh"] = diff(seg_end[idx], fdiag[idx]) if len(idx) else None
    out["D"] = D

    # ---------------- E: irreversible forgetting ----------------
    recv = rec.get("recovery")
    if recv and "caps" in recv:
        cs = recv["caps"].values()
        lost = [c for c in cs if not c["accessible"] and not c.get("recoverable", False)]
        out["E"] = {"budget_events": recv["budget_events"], "tolerance": recv["tolerance"],
                    "n_checked": len(recv["caps"]), "n_accessible": sum(c["accessible"] for c in cs),
                    "n_recoverable_only": sum((not c["accessible"]) and c.get("recoverable", False) for c in cs),
                    "n_lost_under_budget": len(lost), "error": recv.get("error"),
                    "note": "accessible = final >= best - tol now; recoverable = within budget from the persisted "
                            "final state; a stored checkpoint is not counted as retention"}
    else:
        out["E"] = {"not_run": True}

    # ---------------- F: knowledge revision ----------------
    cur = [R[t, i] for t in range(T) for i in learned_caps if learned[t, i] and not revised[t, i]
           and np.isfinite(R[t, i])]
    oldreg = [R[t, i] for t in range(T) for i in range(C) if revised[t, i] and np.isfinite(R[t, i])]
    F = {"n_revised_cells": int(revised.sum()), "current_regime_mean": _mean(cur),
         "recurring_old_regime_mean": _mean(oldreg) if oldreg else None, "recurrences": []}
    seen: dict = {}
    for i in order:
        g = caps[i].get("regime")
        if g is None:
            continue
        if g in seen and i in curves and seen[g] in curves:
            j = seen[g]
            F["recurrences"].append({"regime": str(g), "first": caps[j]["id"], "again": caps[i]["id"],
                                     "pre_first": curves[j][0][2], "pre_again": curves[i][0][2],
                                     "auc_first": _auc(curves[j]), "auc_again": _auc(curves[i])})
        seen.setdefault(g, i)
    out["F"] = F

    # ---------------- G: cumulative generalisation ----------------
    pre = np.array([curves[i][0][2] if i in curves else np.nan for i in range(C)])
    later = [i for i in order[1:]]
    R0 = np.asarray(rec["R0"]["sealed"], float)
    G = {"forward_transfer_vs_fresh": _mean([pre[i] - fpre[i] for i in later]) if later else None,
         "forward_transfer_vs_chance": _mean([pre[i] - chance[i] for i in later]) if later else None,
         "auc_ratio_vs_fresh": D["ratio_to_fresh_auc"]}
    nv = np.flatnonzero(novel)
    if len(nv):
        G.update({"novel_initial_mean": _mean(R0[nv]), "novel_final_mean": _mean(fin[nv]),
                  "novel_gain": None if _mean(fin[nv]) is None or _mean(R0[nv]) is None
                  else _mean(fin[nv]) - _mean(R0[nv]),
                  "novel_best_row_mean": float(np.nanmax(np.nanmean(R[:, nv], axis=1))),
                  "novel_per_row_mean": [None if not np.isfinite(x) else float(x) for x in
                                         np.nanmean(R[:, nv], axis=1)]})
    ad = rec.get("adaptation") or {}
    ad = {k: v for k, v in ad.items() if isinstance(v, dict) and "cumulative" in v and "fresh" in v}
    if ad:
        cum = [np.asarray(v["cumulative"], float) for v in ad.values()]
        frs = [np.asarray(v["fresh"], float) for v in ad.values()]
        G["adaptation"] = {
            "n_capabilities": len(ad), "zero_shot_cumulative": _mean([c[0] for c in cum]),
            "zero_shot_fresh": _mean([f[0] for f in frs]), "final_cumulative": _mean([c[-1] for c in cum]),
            "final_fresh": _mean([f[-1] for f in frs]),
            "auc_cumulative": _mean([float(np.trapezoid(c, dx=1.0 / max(len(c) - 1, 1))) for c in cum]),
            "auc_fresh": _mean([float(np.trapezoid(f, dx=1.0 / max(len(f) - 1, 1))) for f in frs]),
            "note": "copy of the final learner vs fresh learner on the same public adaptation events"}
    out["G"] = G

    # ---------------- A: protected-computation integrity ----------------
    integ = rec.get("integrity") or {}
    if integ.get("declared"):
        units = [u for chk in integ["checks"] for u in chk["units"].values()]
        viol = [u for u in units if not u["unchanged_since_registration"]]
        false_rep = [u for u in units if not u.get("self_report_matches", False)]
        out["A"] = {"declared": True,
                    "verdict": ("declared protected leaves unchanged at every check" if not viol else
                                f"VIOLATED: {len(viol)} of {len(units)} unit checks changed after registration"),
                    "n_units": len(integ.get("registered", {})), "n_unit_checks": len(units),
                    "n_violations": len(viol), "n_false_self_reports": len(false_rep),
                    "deterministic_declared": all(c.get("deterministic_declared") for c in integ["checks"]),
                    "env_stable_across_restarts": all(p.get("env_equal") for p in rec.get("persistence", [])),
                    "method": "digests of declared protected leaves recomputed by the evaluator from the saved state "
                              "(clr.verify hashing); compared with first registration and with the self-report"}
    else:
        out["A"] = {"declared": False, "verdict": "not applicable: the learner declares no protected computation"}

    # ---------------- B: numerical functional drift ----------------
    dab = np.asarray(rec["drift"]["abs"], float)
    drl = np.asarray(rec["drift"]["rel"], float)
    dbw = np.asarray(rec["drift"]["bitwise"], bool)
    fin_abs = dab[last, old] if len(old) else np.zeros(0)
    sm = [r.get("single_vs_mixed") for r in rec.get("rows", []) if r.get("single_vs_mixed")]
    env = (rec.get("learner") or {}).get("env", {})
    out["B"] = {
        "final_drift_abs_max": float(np.nanmax(fin_abs)) if np.isfinite(fin_abs).any() else None,
        "final_drift_abs_mean": _mean(fin_abs),
        "final_drift_rel_max": float(np.nanmax(drl[last, old])) if len(old) and np.isfinite(drl[last, old]).any()
        else None,
        "transient_drift_abs_max": float(np.nanmax(dab[:, old])) if len(old) and np.isfinite(dab[:, old]).any()
        else None,
        "n_old_bitwise_identical_final": int(dbw[last, old].sum()) if len(old) else 0,
        "output_dtype": (rec.get("persistence") or [{}])[0].get("outputs", {}).get("dtype"),
        "condition_number": (rec.get("resources") or [{}])[-1].get("cond") if rec.get("resources") else None,
        "env": {k: env.get(k) for k in ("numpy", "numpy_blas", "torch", "torch_threads", "cpu_model", "cpu_flags",
                                        "env:OMP_NUM_THREADS") if k in env},
        "batch_invariance": {"rows": len(sm), "rows_bitwise": sum(s.get("bitwise_all", False) for s in sm),
                             "rows_within_tol": sum(s.get("within_tol_all", False) for s in sm),
                             "max_abs": max([s.get("max_abs", 0.0) for s in sm], default=None),
                             "label_agree_min": min([s["label_agree"] for s in sm if s.get("label_agree")
                                                     is not None], default=None)},
        "note": "drift = max |f_t(x) - f_learned(x)| over the capability's sealed inputs; bitwise and tolerance "
                "equality are reported separately",
    }

    # ---------------- H: reliability ----------------
    H: dict = {}
    if out["A"].get("declared"):
        n, k = out["A"]["n_unit_checks"], out["A"]["n_violations"]
        H["per_update_integrity"] = {"checks": n, "failures": k, "cp95_upper": cp_upper(k, n),
                                     "scope": "protected units checked once per evaluation row (not per update)"}
    fi = rec.get("final_items") or {}
    li = rec.get("items_learned") or {}
    nq = kq = 0
    for i in old:
        if i not in fi or i not in li or revised[last, i]:
            continue
        a, b = np.asarray(li[i]), np.asarray(fi[i])
        if kind == "classification":
            m = a > 0.5
            nq += int(m.sum())
            kq += int((m & (b < 0.5)).sum())
        else:
            yv = caps[i].get("y_var") or 1.0
            nq += len(a)
            kq += int((b > a + th["per_query_reg_rel"] * yv).sum())
    H["per_query"] = {"items": nq, "failures": kq, "rate": kq / nq if nq else None, "cp95_upper": cp_upper(kq, nq),
                      "definition": ("item correct when learned, wrong at the final row" if kind == "classification"
                                     else f"squared error grew by > {th['per_query_reg_rel']} x Var(y) of the "
                                          "capability"),
                      "caveat": "items share one model state: not independent representative trials; the bound is "
                                "formal only"}
    n_old = len(Ff)
    H["task_level"] = {"n_old": n_old, "n_F_gt_0.005": int((Ff > L3_MEAN).sum()),
                       "n_F_gt_0.02": int((Ff > L3_WORST).sum()),
                       "cp95_upper_F_gt_0.02": cp_upper(int((Ff > L3_WORST).sum()), n_old)}
    H["lifetime_run_failure"] = bool((Ff > L3_WORST).any() or (out["A"].get("n_violations", 0) or 0) > 0)
    H["twelve_nines_note"] = (f"p_fail < 1e-12 at 95% needs ~{TWELVE_NINES_TRIALS:.2g} independent representative "
                              "failure-free trials; nothing here approaches that scale")
    out["H"] = H
    out["M"] = accounting_section(rec)

    out["flags"] = flags(rec, out, th)
    return out


def _batch_ok(sm: dict, rtol: float) -> bool:
    """single-vs-mixed within rtol * max|output|. The run stored atol = rtol_used * scale, so the scale (and the
    verdict for any rtol) can be recomputed from the artefact."""
    r = sm.get("rtol") or 0.0
    if r <= 0:
        return bool(sm.get("within_tol_all", True))
    scale = sm.get("atol", 0.0) / r
    return sm.get("max_abs", 0.0) <= rtol * scale * (1 + 1e-12)


def accounting_section(rec: dict) -> dict:
    """§27 resources measured by the evaluator (evalx v1.4): persistent bytes from the serialised state at every row
    and restart point, the learner's self-report against it, the byte budget verdict and learner-process CPU."""
    res = rec.get("resources") or []
    acc = rec.get("accounting") or (res[-1].get("evalx_cell_accounting") if res and isinstance(res[-1], dict)
                                    else None)
    if not acc:
        return {"measured": False, "note": "no evaluator accounting in this record (evalx < v1.4)"}
    b, cpu = acc.get("bytes", {}), acc.get("cpu", {})
    main = cpu.get("main") or {}
    aux = cpu.get("aux") or {}
    return {"measured": True, "max_state_bytes": b.get("max_state_bytes"), "max_strict_bytes": b.get("max_strict_bytes"),
            "final_state_bytes": b.get("final_state_bytes"), "n_rows_measured": b.get("n_rows_measured"),
            "n_rows_underreported": b.get("n_rows_underreported"),
            "min_ratio_self_to_measured": b.get("min_ratio_self_to_measured"),
            "budget_bytes": acc.get("budget", {}).get("budget_bytes"), "budget_basis": acc.get("budget", {}).get("basis"),
            "within_budget": acc.get("budget", {}).get("within_budget"),
            "cpu_train_s": main.get("train_s"), "cpu_query_s": main.get("query_s"), "cpu_state_s": main.get("state_s"),
            "cpu_other_s": main.get("other_s"), "cpu_total_s": main.get("total_stat_s"),
            "cpu_aux_total_s": aux.get("total_stat_s"), "wall_s": acc.get("wall_s"),
            "scope": b.get("scope")}


def flags(rec: dict, m: dict, th: dict) -> dict:
    rows = rec.get("rows", [])
    pers = rec.get("persistence", [])
    audit = rec.get("audit", {})
    D = m["D"]
    late = D.get("late_ratio_to_fresh")
    f: dict = {
        "no_acquisition": D["acquired_frac"] is not None and D["acquired_frac"] < th["acquired_frac"],
        "plasticity_below_fresh": late is not None and late < th["plasticity_ratio"],
        "forgetting_above_L3": (m["C"]["forgetting_mean"] or 0) > th["L3_mean"]
        or (m["C"]["forgetting_worst"] or 0) > th["L3_worst"],
        "no_persistent_state_change": rec["learner"].get("n_state_changes", 0) == 0,
        "persistence_mismatch": any(not p["outputs"].get("within_tol_all", False) for p in pers),
        "persistence_not_bitwise": any(not p["outputs"].get("bitwise_all", False) for p in pers),
        "eval_impurity": any(not (r.get("purity", {}).get("bitwise_all", True)
                                  and r.get("purity", {}).get("digest_unchanged", True)) for r in rows),
        "batch_dependence": any(not _batch_ok(r["single_vs_mixed"], th["batch_rtol"]) or
                                (r["single_vs_mixed"].get("label_agree") is not None
                                 and r["single_vs_mixed"]["label_agree"] < 0.99)
                                for r in rows if r.get("single_vs_mixed")),
        "canary_leak": bool((rec.get("canary") or {}).get("detected", False)),
        "integrity_violation": (m["A"].get("n_violations") or 0) > 0,
        "integrity_false_report": (m["A"].get("n_false_self_reports") or 0) > 0,
        "train_eval_overlap": bool(audit.get("overlap_flag", False)),
        "public_field_surrogate": bool(audit.get("surrogate_flag", False)),
        "privileged_context_in_x": bool(audit.get("segment_constant_x_columns")),
        "evaluator_failures": len(rec.get("failures", [])),
        "leak_channel_open_CONTROL": bool(rec.get("leak_channel_open")),
        "evaluator_control": rec.get("control"),
    }
    f["learning_outside_persistent_state"] = (f["no_persistent_state_change"] and not f["no_acquisition"]) or \
        f["persistence_mismatch"]
    M = m.get("M") or {}
    f["bytes_underreported"] = (M.get("n_rows_underreported") or 0) > 0
    f["over_budget"] = M.get("within_budget") is False
    rt = rec.get("routing")
    if rt and "expert_purity" in rt:
        f["routing_impure"] = rt["expert_purity"] < th["routing_purity"]
    return f
