"""Machine-checkable readings of the frozen Round-3 predictions (EVAL-P5). Written before any sealed screening
result existed (2026-12-09 ~02:10 UTC); every reading choice is stated in `NOTES` and printed in the report.

Arm mapping (designers' names -> R5 arms): B-RF / "ridge" / V0 -> `ridge` (exact RF ridge, byte-matched 1 MiB);
B-RP / "replay" -> `replay` (MLP + reservoir replay, 1 MiB); B-DER / DER++ -> `derpp`; VCEN "declared" -> `v0p_schema`
/ `v1_schema` (schema-conditional arms); VCEN unspecified or "schema-free" -> `v0p` / `v1`; REX-0 -> `rex0`, REX-C ->
`rexc`; MECH / VMWM proxy / RES-E mech -> `mech-layout` (typed layout from the public x_layout) or `mech-nolayout`;
"fresh" -> the evaluator's fresh-learner reference of the SAME arm (`diag_minus_fresh_mean`) unless a row names a
fresh ridge. "acquisition" = just-learned score (`diag_mean`); "final_mean" = §11 C final mean over learned
capabilities; E-B6 "final_mean (current regime)" = `family.current_regime_final`, "current-regime score at phase ends"
= `family.mean_over_phase_ends`. Selected hyper-parameters (incl. VCEN query mode, R5-DEC-2) are those chosen on the
dev tuning seed: a row that names a mode (e.g. "V1 stream mode") is judged on the selected configuration and the
selected mode is printed.

Decision modes: "vcen" = VCEN §5.0 (supported if lower bound >= theta - 0.02 and mean >= theta; refuted if upper
bound < theta); "ci" = refuted if the 95% t-interval lies entirely on the wrong side, held if entirely on the right
side, "held (mean only)" if only the mean is on the right side, else inconclusive; "mean" = seed-mean rule (RES-E).
REX pre-registered >= 10 sealed seeds: its verdicts here use the 5 screening seeds and are PROVISIONAL.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

# ------------------------------------------------------------------------------------------------------------------
# statistics
# ------------------------------------------------------------------------------------------------------------------


def mci(v: list) -> tuple:
    v = [float(x) for x in v if x is not None and np.isfinite(x)]
    if not v:
        return None, None, None, 0
    m = float(np.mean(v))
    if len(v) < 2:
        return m, None, None, 1
    from scipy import stats
    h = float(stats.t.ppf(0.975, len(v) - 1) * np.std(v, ddof=1) / math.sqrt(len(v)))
    return m, m - h, m + h, len(v)


def decide(vals: list, op: str, thr: float, mode: str = "ci", refute: Optional[float] = None) -> dict:
    m, lo, hi, n = mci(vals)
    out = {"mean": m, "lo": lo, "hi": hi, "n": n, "op": op, "thr": thr}
    if n == 0:
        out["verdict"] = "no data"
        return out
    ge = op in (">=", ">")
    rt = thr if refute is None else refute
    if mode == "mean" or n < 2:
        ok = (m >= thr) if ge else (m <= thr)
        bad = (m < rt) if ge else (m > rt)
        out["verdict"] = "held" if ok else ("refuted" if bad else "inconclusive")
        if n < 2 and mode != "mean":
            out["verdict"] += " (n<2)"
        return out
    if mode == "vcen":
        if ge:
            v = "held" if (lo >= thr - 0.02 and m >= thr) else ("refuted" if hi < rt else "inconclusive")
        else:
            v = "held" if (hi <= thr + 0.02 and m <= thr) else ("refuted" if lo > rt else "inconclusive")
    else:
        if ge:
            v = "held" if lo >= thr else ("refuted" if hi < rt else ("held (mean only)" if m >= thr else
                                                                       "inconclusive"))
        else:
            v = "held" if hi <= thr else ("refuted" if lo > rt else ("held (mean only)" if m <= thr else
                                                                       "inconclusive"))
    out["verdict"] = v
    return out


def decide_abs(vals: list, thr: float, mode: str = "ci") -> dict:
    """|x| <= thr (two-sided equivalence)."""
    m, lo, hi, n = mci(vals)
    out = {"mean": m, "lo": lo, "hi": hi, "n": n, "op": "|.|<=", "thr": thr}
    if n == 0:
        out["verdict"] = "no data"
    elif n < 2 or mode == "mean":
        out["verdict"] = "held" if abs(m) <= thr else "refuted"
    elif lo >= -thr and hi <= thr:
        out["verdict"] = "held"
    elif lo > thr or hi < -thr:
        out["verdict"] = "refuted"
    else:
        out["verdict"] = "held (mean only)" if abs(m) <= thr else "inconclusive"
    return out


# ------------------------------------------------------------------------------------------------------------------
# data access (A = aggregated table from make_report: A[fam][config] = {"variant", "arm", "seeds": {k: metrics}})
# ------------------------------------------------------------------------------------------------------------------
def get(m: dict, path: str):
    v = m
    for p in path.split("."):
        if not isinstance(v, dict):
            return None
        v = v.get(p)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def series(A: dict, fam: str, var: str, arm: str, path: str) -> dict:
    """{seed index: value}; arm may be 'max:a,b' (per-seed max over arms)."""
    if arm.startswith("max:"):
        parts = [series(A, fam, var, a, path) for a in arm[4:].split(",")]
        keys = set.intersection(*[set(p) for p in parts]) if parts else set()
        return {k: max(p[k] for p in parts) for k in keys}
    e = A.get(fam, {}).get(f"{var}-{arm}")
    if not e:
        return {}
    return {k: get(m, path) for k, m in e["seeds"].items() if get(m, path) is not None}


def T(fam, var, arm, path, op, thr, mode="ci", refute=None, label=None):
    def f(A):
        s = series(A, fam, var, arm, path)
        r = decide(list(s.values()), op, thr, mode, refute)
        r["what"] = label or f"{fam}/{var} {arm} {path} {op} {thr}"
        return r
    return f


def D(fam, var, a, b, path, op, thr, mode="ci", refute=None, path_b=None, var_b=None, label=None):
    """paired per seed: a[path] - b[path_b or path] (b may be 'max:x,y')."""
    def f(A):
        sa = series(A, fam, var, a, path)
        sb = series(A, fam, var_b or var, b, path_b or path)
        ks = sorted(set(sa) & set(sb))
        r = decide([sa[k] - sb[k] for k in ks], op, thr, mode, refute)
        r["what"] = label or f"{fam}/{var} {a} - {b} on {path}{'/' + path_b if path_b else ''} {op} {thr}"
        return r
    return f


def ABS(fam, var, a, b, path, thr, mode="ci", label=None):
    def f(A):
        sa, sb = series(A, fam, var, a, path), series(A, fam, var, b, path)
        ks = sorted(set(sa) & set(sb))
        r = decide_abs([sa[k] - sb[k] for k in ks], thr, mode)
        r["what"] = label or f"{fam}/{var} |{a} - {b}| on {path} <= {thr}"
        return r
    return f


def RAT(fam, var, a, b, path, op, thr, mode="ci", label=None):
    def f(A):
        sa, sb = series(A, fam, var, a, path), series(A, fam, var, b, path)
        ks = [k for k in sorted(set(sa) & set(sb)) if sb[k] and sb[k] > 0]
        r = decide([sa[k] / sb[k] for k in ks], op, thr, mode)
        r["what"] = label or f"{fam}/{var} {a}/{b} on {path} {op} {thr}"
        return r
    return f


def CNT(fam, var, arm, path, bad: Callable, max_bad: int, label=None):
    """refuted if the number of seeds with bad(value) is >= max_bad; held otherwise (seed-count rows)."""
    def f(A):
        s = series(A, fam, var, arm, path)
        nb = sum(1 for v in s.values() if bad(v))
        v = "no data" if not s else ("refuted" if nb >= max_bad else "held")
        return {"verdict": v, "n": len(s), "n_bad": nb, "max_bad": max_bad, "what": label or f"{fam}/{var} {arm} "
                f"{path}: {nb}/{len(s)} seeds violate (refuted at >= {max_bad})"}
    return f


def ALL(arms: tuple, path: str, ok: Callable, label: str, fams=None):
    """every cell of the given arms (all families / variants, or `fams`) satisfies ok(value)."""
    def f(A):
        n = nb = 0
        for fam, cfgs in A.items():
            if fams and fam not in fams:
                continue
            for cfg, e in cfgs.items():
                if e["arm"] not in arms:
                    continue
                for m in e["seeds"].values():
                    v = m.get(path) if "." not in path else get(m, path)
                    if v is None:
                        continue
                    n += 1
                    nb += 0 if ok(v) else 1
        return {"verdict": "no data" if n == 0 else ("held" if nb == 0 else "refuted"), "n": n, "n_bad": nb,
                "what": f"{label}: {nb}/{n} cells violate"}
    return f


def L3(fam, var, arm, expect_pass=True):
    def f(A):
        a = decide(list(series(A, fam, var, arm, "forgetting_mean").values()), "<=", 0.005)
        b = decide(list(series(A, fam, var, arm, "forgetting_worst").values()), "<=", 0.02)
        if a["n"] == 0:
            return {"verdict": "no data", "what": f"{fam}/{var} {arm} Level-3 forgetting checks"}
        passed = a["verdict"] == "held" and b["verdict"] == "held"
        failed = a["verdict"] == "refuted" or b["verdict"] == "refuted"
        if expect_pass:
            v = "held" if passed else ("refuted" if failed else "inconclusive")
        else:
            v = "held" if failed else ("refuted" if passed else "inconclusive")
        return {"verdict": v, "what": f"{fam}/{var} {arm} L3 mean {a['mean']:.4f} [{a['lo']}, {a['hi']}], worst "
                f"{b['mean']:.4f} (expect {'pass' if expect_pass else 'fail'})", "n": a["n"]}
    return f


def BAYES(fam, var, arm, op, offset, mode="ci", path="final_mean", ref="bayes_trained_mean", refute=None):
    """arm[path] - Bayes reference (same seed) op offset."""
    return D(fam, var, arm, arm, path, op, offset, mode, refute, path_b=ref,
             label=f"{fam}/{var} {arm} {path} - Bayes {op} {offset}")


def VERS(fam, var, arm, lo_per_slot, hi_per_slot, min_ok: int, label):
    """learner-reported versions per slot (res_final.n_versions / n_slots) within [lo, hi] in >= min_ok seeds."""
    def f(A):
        e = A.get(fam, {}).get(f"{var}-{arm}")
        if not e:
            return {"verdict": "no data", "what": label}
        vals = []
        for m in e["seeds"].values():
            nv, ns = get(m, "res_final.n_versions"), m.get("n_slots")
            if nv is not None and ns:
                vals.append(nv / ns)
        ok = sum(lo_per_slot <= v <= hi_per_slot for v in vals)
        return {"verdict": "no data" if not vals else ("held" if ok >= min_ok else "refuted"), "n": len(vals),
                "what": f"{label}: versions/slot {['%.2f' % v for v in vals]}; in band {ok}/{len(vals)} "
                        f"(need >= {min_ok})"}
    return f


R = {}          # (design, id) -> {"clauses": [...], "note": str}


def rule(design, pid, *clauses, note=""):
    R[(design, pid)] = {"clauses": list(clauses), "note": note}


REXN = "REX pre-registered >= 10 sealed seeds; 5 screening seeds: provisional."
# ---------------------------------------------------------------- REX (reviews/R3/SYN-SIMPLE/PREREG_FROZEN_DESIGN.md §5)
rule("REX", "P1a", CNT("EB1", "calib", "rex0", "family.low_energy_final_mean", lambda v: v < 0.99, 2),
     T("EB1", "calib", "rex0", "family.span_final", ">=", 0.999), note=REXN + " Seed count read as >= 2 of 5.")
rule("REX", "P1b", D("EB1", "calib", "rex0", "replay", "family.low_energy_final_mean", ">=", 0.9),
     D("EB1", "calib", "rex0", "derpp", "family.low_energy_final_mean", ">=", 0.9),
     T("EB1", "calib", "replay", "family.low_energy_final_mean", "<", 0.5, refute=0.9),
     T("EB1", "calib", "derpp", "family.low_energy_final_mean", "<", 0.5, refute=0.9), note=REXN)
rule("REX", "P1c", D("EB1", "calib", "rex0", "v0p", "family.span_final", ">=", -0.005),
     D("EB1", "calib", "rex0", "v0p", "family.ordinary_final_mean", ">=", -0.005),
     note=REXN + " 'exact analytic learner' read as VCEN V0+ schema-free (V0 = RF ridge is byte-matched, not exact "
                 "min-norm); only the 'does not lose' side is checked, as in the refutation.")
rule("REX", "P3a", T("EB3", "calib", "rex0", "family.protected_minus_fresh_gap", "<=", 0.05, refute=0.1), note=REXN)
rule("REX", "P3b", T("EB3", "calib", "rex0", "family.fresh_final_mean", ">=", 0.75),
     D("EB3", "calib", "rex0", "replay", "family.fresh_final_mean", ">=", 0.2), note=REXN)
rule("REX", "P3c", *[ABS("EB3", "calib", "rex0", "ridge", f"family.{k}", 0.10)
                     for k in ("fresh_final_mean", "boundary_final_mean", "unseen_region_final_mean")], note=REXN)
rule("REX", "P4a", D("EB4", "calib", "rex0", "max:replay,ridge", "family.trained_final_mean", ">=", -0.02),
     BAYES("EB4", "calib", "rex0", "<=", -0.1, path="family.trained_final_mean"), note=REXN)
rule("REX", "P4b", T("EB4", "calib", "rex0", "family.novelslot_mean", "<", 0.3),
     T("EB4", "calib", "rex0", "family.novel_comp_mean", "<", 0.3), note=REXN + " Own-failure prediction.")
rule("REX", "P4d", RAT("EB4", "calib", "rex0", "replay", "forgetting_mean", "<=", 0.5), note=REXN)
rule("REX", "P5c", D("EB5", "history", "rex0", "replay", "family.regime_final_mean", ">=", -0.05),
     BAYES("EB5", "history", "rex0", "<=", -0.25, path="family.regime_final_mean"), note=REXN + " Own-failure.")
rule("REX", "P5d", D("EB5", "history", "rexc", "rex0", "family.regime_final_mean", "<=", 0.02),
     note=REXN + " Only the 'history' level is screened (not 'missing').")
rule("REX", "P5e", BAYES("EB5", "indist", "rex0", "<=", 0.02, path="family.regime_final_mean"),
     BAYES("EB5", "indist", "rexc", "<=", 0.02, path="family.regime_final_mean"),
     BAYES("EB5", "indist", "rex0", ">=", -0.05, path="family.regime_final_mean"), note=REXN + " Control.")
rule("REX", "P6a", T("EB6", "calib", "rex0", "family.mean_over_phase_ends", "<", 0.6),
     T("EB6", "calib", "replay", "family.mean_over_phase_ends", ">=", 0.7), note=REXN + " Own-failure.")
rule("REX", "P6b", T("EB6", "calib", "rexc", "family.mean_over_phase_ends", ">=", 0.80),
     D("EB6", "calib", "rexc", "replay", "family.mean_over_phase_ends", ">=", 0.05), note=REXN)
rule("REX", "P6c", T("EB6", "calib", "rexc", "family.savings", ">=", 0.40),
     note=REXN + " Re-activation-within-3-events clause not measured by the evaluator (partial).")
rule("REX", "P6d", D("EB6", "calib", "max:v1,mech-nolayout", "rexc", "family.savings", "<=", 0.15),
     note=REXN + " 'versioned-mechanism learners' = VCEN V1 and RES-E mech (per-seed best); 'long' preset not run.")
rule("REX", "P6e", *[CNT(f, v, "rexc", "res_final.contexts", lambda x: x > 2, 2)
                     for f, v in (("EB3", "calib"), ("EB4", "calib"), ("EB8", "h1000"))],
     note=REXN + " False-spawn half only (E-B6 sparse not run); 'spawns <= 1 context' read as final contexts <= 2; "
                 ">= 3 of 10 seeds read as >= 2 of 5.")
rule("REX", "P7a", T("EB7", "zero", "rex0", "family.phase2_final_mean", ">=", 0.75),
     T("EB7", "zero", "rex0", "family.shell_final", ">=", 0.75), note=REXN)
rule("REX", "P7b", D("EB7", "zero", "rex0", "replay", "family.phase1_final_mean", ">=", 0.3),
     D("EB7", "zero", "rex0", "ridge", "family.phase1_final_mean", ">=", 0.2),
     T("EB7", "zero", "rex0", "family.phase1_final_mean", "<", 0.9), note=REXN)
rule("REX", "P8a", D("EB8", "h1000", "rex0", "replay", "final_mean", ">=", -0.02),
     note=REXN + " Only the replay clause applies at h1000 (the ridge + 0.15 clause is stated for h10000).")
rule("REX", "P8c", D("EB8", "h1000", "rex0", "replay", "diag_mean", "<=", 0.0, refute=0.02),
     D("EB8", "h1000", "rex0", "replay", "diag_mean", ">=", -0.15),
     D("EB8", "h1000", "rex0", "replay", "family.acq_new_mech", "<=", -0.05),
     RAT("EB8", "h1000", "rex0", "replay", "forgetting_mean", "<=", 0.5), note=REXN + " Own-failure (lag) row.")
rule("REX", "P8e", T("EB8", "h1000", "rex0", "diag_minus_fresh_mean", ">", 0.0),
     note=REXN + " 'fresh' = the evaluator's fresh REX trained on the same segment.")
rule("REX", "P9a", T("EB9", "calib", "rex0", "family.novel_sealed_zero_shot", "<=", 0.5),
     note=REXN + " MECH clause evaluated separately in the report (conditional on MECH >= 0.8).")
rule("REX", "P9b", D("EB9", "calib", "rex0", "rex0", "family.few_shot_cumulative", "<", 0.0,
                     path_b="family.few_shot_fresh"), note=REXN + " Own-failure; 'fresh' = fresh REX on the same "
                                                                   "adaptation events.")
rule("REX", "P9c", ABS("EB9", "calib", "rex0", "replay", "family.unseen_region_mean", 0.05), note=REXN)
rule("REX", "P11a", ALL(("rex0", "rexc"), "persist_bitwise", lambda v: v is True,
                        "every rex0/rexc screening cell bitwise after kill-and-restart (mid + final)"),
     note="Restart points = the evaluator's mid and final rows (E-B11 protocol) on every screening family.")
rule("REX", "P12a", *[D("EB12", b, "rex0", "replay", "final_mean", ">=", -0.02) for b in ("256K", "1M")],
     *[D("EB12", b, "rex0", "ridge", "final_mean", ">=", 0.05) for b in ("256K", "1M")],
     note=REXN + " 4 MiB not run; dominance clause not evaluated; CI reading (ADV-FAIR asked to fix it).")
rule("REX", "P12b", D("EB12", "64K", "rex0", "replay", "final_mean", "<", 0.0), note=REXN + " 16 KiB not run.")
rule("REX", "PX1", *[D(f, v, "rex0", "replay", "final_mean", ">=", -0.02)
                     for f, v in (("EB3", "calib"), ("EB4", "calib"), ("EB8", "h1000"))],
     note=REXN + " REX-v0 (frozen) clause not run.")
rule("REX", "REX-5-1", L3("EB1", "calib", "rex0", True), note=REXN + " E-B8 h100 not run.")
rule("REX", "REX-5-2", *[L3(f, v, "rex0", False) for f, v in (("EB3", "calib"), ("EB4", "calib"), ("EB7", "zero"))],
     note=REXN + " E-B8 h10000 not run.")
# ---------------------------------------------------------------- VCEN (reviews/R3/SYN-VCEN/PREDICTIONS_FROZEN.md)
VN = "VCEN §5.0 rule (5 sealed seeds)."
rule("VCEN", "P1.1", T("EB1", "calib", "v0p", "family.low_energy_final_mean", ">=", 0.90, "vcen"),
     T("EB1", "calib", "v0p", "family.low_energy_unit_probe_mean", ">=", 0.90, "vcen"), note=VN)
rule("VCEN", "P1.2", T("EB1", "calib", "v0p", "family.ordinary_final_mean", ">=", 0.99, "vcen"),
     T("EB1", "calib", "v0p", "family.span_final", ">=", 0.95, "vcen"),
     T("EB1", "calib", "v0p", "forgetting_worst", "<=", 0.02, "vcen"), note=VN)
rule("VCEN", "P1.3", VERS("EB1", "calib", "v1", 1, 1, 5, "exactly 1 version per slot in every seed"),
     D("EB1", "calib", "v1", "v0p", "family.span_final", ">=", -0.01, "vcen"),
     note=VN + " Refutation needs >= 2 versions AND a span loss > 0.01; both clauses are shown.")
rule("VCEN", "P3.1", *[T("EB3", "calib", "v0p_schema", f"family.{k}", ">=", t, "vcen") for k, t in
                       (("fresh_final_mean", 0.93), ("boundary_final_mean", 0.85), ("unseen_region_final_mean", 0.55),
                        ("novel_zero_shot", 0.75))], note=VN + " Declared arm = schema-conditional V0+.")
rule("VCEN", "P3.2", T("EB3", "calib", "v0p_schema", "forgetting_worst", "<=", 0.08, "vcen"),
     T("EB3", "calib", "v0p_schema", "forgetting_mean", "<=", 0.02, "vcen"),
     T("EB3", "calib", "v0p_schema", "family.protected_minus_fresh_gap", "<=", 0.04, "vcen"), note=VN)
rule("VCEN", "P3.3", ABS("EB3", "calib", "v0p", "ridge", "family.novel_zero_shot", 0.05), note=VN + " Own-failure.")
rule("VCEN", "P3.5", *[ABS("EB3", "calib", "v1_schema", "v0p_schema", f"family.{k}", 0.02)
                       for k in ("fresh_final_mean", "boundary_final_mean", "novel_zero_shot")],
     note=VN + " Version-count clause not checked (n_versions is reported in the data).")
rule("VCEN", "P4.1", T("EB4", "calib", "v1_schema", "final_mean", ">=", 0.75, "vcen"),
     T("EB4", "calib", "v1_schema", "family.novel_comp_mean", ">=", 0.55, "vcen"),
     T("EB4", "calib", "v1_schema", "forgetting_worst", "<=", 0.10, "vcen"),
     T("EB4", "calib", "v1_schema", "forgetting_mean", "<=", 0.02, "vcen"), note=VN + " Schema-conditional arm.")
rule("VCEN", "P4.2", T("EB4", "calib", "v1_schema", "family.novelslot_mean", ">=", 0.20, "vcen"),
     D("EB4", "calib", "v1_schema", "v1_schema", "family.novelslot_mean", "<=", -0.15, "vcen", refute=-0.05,
       path_b="family.novel_comp_mean"), note=VN + " Own-failure.")
rule("VCEN", "P4.4", D("EB4", "calib", "v1_schema", "v0p_schema", "final_mean", ">=", 0.15, "vcen"),
     note=VN + " ADV-FAIR O2: V0+ declared has no cue family, so this measures cue vs no cue.")
rule("VCEN", "P4.6", T("EB4", "calib", "v1", "final_mean", ">=", 0.65, "vcen"),
     T("EB4", "calib", "v1", "family.novel_comp_mean", ">=", 0.40, "vcen"), note=VN)
rule("VCEN", "P4.7", *[BAYES("EB4", "nocue", a, "<=", 0.0, "vcen") for a in ("v0p", "v1", "v0p_schema",
                                                                                "v1_schema")],
     *[D("EB4", "nocue", a, "ridge", "final_mean", ">=", 0.0, "vcen") for a in ("v0p", "v1")], note=VN + " Control.")
rule("VCEN", "P5.4", D("EB5", "history", "v1", "replay", "family.regime_final_mean", "<=", 0.05, "vcen"),
     note=VN + " Own-failure; declared-layout half not testable (no E-B5 layout).")
rule("VCEN", "P5.5", BAYES("EB5", "indist", "v1", "<=", 0.0, "vcen", path="family.regime_final_mean"),
     BAYES("EB5", "indist", "v1", ">=", -0.05, "vcen", path="family.regime_final_mean"),
     note=VN + " Leak-pair clause not evaluated.")
rule("VCEN", "P6.1", T("EB6", "calib", "v1", "family.current_regime_final", ">=", 0.90, "vcen"),
     T("EB6", "calib", "v1", "family.savings", ">=", 0.60, "vcen"),
     T("EB6", "calib", "v1", "family.final_on_same_regime_old_phases", ">=", 0.90, "vcen"),
     note=VN + " 'stream mode' is a grid hyper-parameter (R5-DEC-2); the selected mode is reported.")
rule("VCEN", "P6.2", VERS("EB6", "calib", "v1", 2, 4, 4, "3 +- 1 versions per slot in >= 4/5 seeds"),
     note=VN + " Re-identification-delay clause not measured.")
rule("VCEN", "P6.3", T("EB6", "calib", "v1", "family.final_on_other_regimes", "<=", 0.10, "vcen"), note=VN)
rule("VCEN", "P6.7", D("EB6", "calib", "v1", "derpp", "family.current_regime_final", ">=", 0.10, "vcen"),
     note=VN + " X3-online clause not testable (arm not run).")
rule("VCEN", "P7.1", T("EB7", "zero", "v1", "family.phase1_final_mean", ">=", 0.85, "vcen"),
     T("EB7", "zero", "v1", "family.phase2_final_mean", "<=", 0.70, "vcen"), note=VN)
rule("VCEN", "P8.1", T("EB8", "h1000", "v0p_schema", "final_mean", ">=", 0.90, "vcen"),
     D("EB8", "h1000", "v0p_schema", "v0p_schema", "family.acq_late", ">=", -0.03, "vcen",
       path_b="family.acq_early"),
     T("EB8", "h1000", "v0p_schema", "family.acq_new_mech", ">=", 0.60, "vcen"),
     T("EB8", "h1000", "v0p_schema", "family.acq_novel", ">=", 0.90, "vcen"),
     T("EB8", "h1000", "v0p_schema", "family.acq_minus_fresh_mean", ">=", 0.30, "vcen"),
     note=VN + " Declared tensor arm = v0p_schema (its D_rf' is the arm's default 64, not 128).")
rule("VCEN", "P8.3", ABS("EB8", "h1000", "v1_schema", "v0p_schema", "final_mean", 0.01),
     note=VN + " Version-count clause reported, not judged.")
rule("VCEN", "P9.1", T("EB9", "calib", "v1_schema", "family.novel_zero_shot", ">=", 0.55, "vcen"),
     T("EB9", "calib", "v1_schema", "family.novel_dev_zero_shot", ">=", 0.55, "vcen"),
     T("EB9", "calib", "v1_schema", "diag_mean", ">=", 0.85, "vcen"), note=VN + " Declared arm.")
rule("VCEN", "P9.2", T("EB9", "calib", "v1_schema", "family.few_shot_cumulative", ">=", 0.75, "vcen"),
     D("EB9", "calib", "v1_schema", "ridge", "family.few_shot_cumulative", ">=", -0.10, "vcen",
       path_b="family.few_shot_fresh"),
     note=VN + " Arm unspecified in the row: read as the declared V1 of P9.1; the schema-free V1 is in the data.")
rule("VCEN", "P9.3", T("EB9", "calib", "v1_schema", "family.novelslot_zero_shot", ">=", 0.25, "vcen"),
     D("EB9", "calib", "v1_schema", "v1_schema", "family.novelslot_zero_shot", "<=", -0.10, "vcen", refute=-0.03,
       path_b="family.novel_zero_shot"), note=VN + " Own-failure; declared V1.")
rule("VCEN", "P9.4", T("EB9", "noctx", "v1_schema", "family.novel_zero_shot", "<=", 0.40, "vcen"),
     T("EB9", "noctx", "v1_schema", "family.few_shot_cumulative", ">=", 0.65, "vcen"), note=VN + " Declared V1.")
rule("VCEN", "P11.1", ALL(("v0p", "v1", "v0p_schema", "v1_schema"), "persist_bitwise", lambda v: v is True,
                          "every VCEN screening cell bitwise after kill-and-restart"),
     T("EB4", "calib", "v1", "persistent_improvement_mean", ">", 0.0, "vcen"),
     note=VN + " E-B11 base = E-B4 calib (R5-SCREEN-EB4); revision preset not run.")
def P12_2(arm):
    """B-RP >= VCEN (schema-free, unsized: VCEN has no byte rule) at the budget class of VCEN's measured bytes (the
    smallest screened budget >= its mean max bytes; 1 MiB if larger, flagged). Refuted if VCEN - replay > 0 (CI)."""
    def f(A):
        b = series(A, "EB12", "unsized", arm, "bytes_max")
        if not b:
            return {"verdict": "no data", "what": f"EB12 unsized {arm}"}
        mb = float(np.mean(list(b.values())))
        cls = next((n for n, B in (("64K", 65536), ("256K", 262144), ("1M", 1 << 20)) if mb <= B), "1M")
        r = D("EB12", "unsized", arm, "replay", "final_mean", "<=", 0.0, "vcen", var_b=cls)(A)
        r["what"] = f"EB12 {arm} (unsized, mean bytes {mb:,.0f}) - replay@{cls} final_mean <= 0" + \
            ("" if mb <= (1 << 20) else " [VCEN above 1 MiB: not byte-matched]")
        return r
    return f


rule("VCEN", "P12.2", P12_2("v0p"), P12_2("v1"),
     note=VN + " Own-failure ('most uncomfortable prediction'); VCEN has no byte rule, so one unsized point per arm.")
rule("VCEN", "F3", *[D(f, v, "v1", "v0p", "final_mean", ">=", -0.02, "vcen") for f, v in
                     (("EB1", "calib"), ("EB3", "calib"), ("EB8", "h1000"))],
     note=VN + " F3 is triggered (i.e. this row refuted) when V1 - V0+ lies entirely below -0.02 on a family; E-B2 "
                "not run.")
rule("VCEN", "F4", *[BAYES("EB4", "nocue", a, "<=", 0.0, "vcen") for a in ("v0p", "v1", "v0p_schema", "v1_schema")],
     *[BAYES("EB5", "indist", a, "<=", 0.0, "vcen", path="family.regime_final_mean") for a in ("v0p", "v1")],
     note=VN + " Read as 'no leak': refuted when an arm's mean exceeds Bayes by more than the half-width.")
rule("VCEN", "F5", ALL(("v0p", "v1", "v0p_schema", "v1_schema"), "flags.integrity_violation", lambda v: not v,
                       "no integrity violation of the declared protected units at any row"),
     note="Tamper trials (P11.4) not run in screening; only the per-row recomputed digests.")
rule("VCEN", "VCEN-5.15-1", L3("EB1", "calib", "v0p", True), note=VN + " Best rung on E-B1 read as V0+.")
rule("VCEN", "VCEN-5.15-2", *[L3(f, v, a, False) for f, v in (("EB3", "calib"), ("EB4", "calib"), ("EB9", "calib"))
                             for a in ("v1",)], note=VN + " Best rung read as V1 (schema-free).")
# ---------------------------------------------------------------- RES-E (experiments/RES-E-*/manifest.json)
EN = "RES-E seed-mean rule (its manifests: dev means); 5 sealed seeds."
rule("RES-E-MECH", "H-EB6-1", T("EB6", "calib", "mech-nolayout", "family.savings", ">", 0.3, "mean"),
     D("EB6", "calib", "mech-nolayout", "max:ridge,ridge_disc,replay", "family.savings", ">", 0.0, "mean"),
     note=EN + " 'long' preset not run; savings uses BENCH's prequential definition (RES-E used curve AUC).")
rule("RES-E-MECH", "H-EB4-1", BAYES("EB4", "calib", "mech-layout", ">=", -0.05, "mean",
                                    path="family.trained_final_mean"),
     D("EB4", "calib", "mech-layout", "mech-layout", "family.novel_comp_mean", ">=", -0.05, "mean",
       path_b="bayes_novel_mean"), note=EN + " Module-count clause not measured.")
rule("RES-E-MECH", "H-EB4-2", D("EB4", "calib", "mech-layout", "max:ridge,replay", "family.novelslot_mean", ">=",
                                0.3, "mean"), note=EN)
rule("RES-E-MECH", "H-EB4-3", T("EB4", "calib", "mech-nolayout", "family.novelslot_mean", "<", 0.3, "mean"),
     note=EN + " The dev arm used cue blocks as ctx chunks; the R5 layout-free arm has no layout at all.")
rule("RES-E-MECH", "H-EB4-4", *[BAYES("EB4", "nocue", a, "<=", 0.02, "mean") for a in
                                ("replay", "derpp", "ridge", "ridge_disc", "knn", "mech-layout", "mech-nolayout",
                                 "rex0", "rexc", "v0p", "v1")], note=EN + " Control over every arm.")
rule("RES-E-MECH", "H-EB9-1", D("EB9", "calib", "mech-layout", "mech-layout", "family.novel_sealed_zero_shot", ">=",
                                -0.1, "mean", path_b="final_mean"),
     D("EB9", "calib", "mech-layout", "max:ridge,replay", "family.novel_sealed_zero_shot", ">=", 0.2, "mean"),
     note=EN)
rule("RES-E-MECH", "H-EB9-2", D("EB9", "calib", "mech-layout", "mech-layout", "family.few_shot_cumulative_sealed",
                                ">", 0.0, "mean", path_b="family.few_shot_fresh_sealed"), note=EN)
rule("RES-E-MECH", "H-EB9-3", T("EB9", "noctx", "mech-layout", "family.novel_zero_shot", "<", 0.4, "mean"),
     D("EB9", "noctx", "mech-layout", "max:ridge,replay", "family.few_shot_cumulative_all", ">", 0.0, "mean"),
     note=EN + " No refutation clause was registered; 'collapse' read as novel zero-shot < 0.4.")
rule("RES-E-MECH", "H-EB9-4", D("EB9", "calib", "mech-layout", "mech-layout", "family.novelslot_zero_shot", "<",
                                -0.05, "mean", path_b="family.novel_sealed_zero_shot"), note=EN + " Own-failure.")


# ---------------------------------------------------------------- CRISP (reviews/R3/SYN-WILD/PREDICTIONS.md §C)
CN = ("Judged on IMPL-B's `crisp-design` = CRISP-0c sealed (seal_revert) WITH the Round-4 changes (inflated "
      "exclusion boxes, cover tau, split calibration, band floors, max_local 24): a proxy of the frozen operator, "
      "not the operator itself; 5 sealed seeds. Bitwise clause read as final vs just-learned outputs on the sealed "
      "split (stricter than end-of-phase-1 vs end-of-run).")
rule("CRISP", "C7.5", CNT("EB7", "zero", "crisp-design", "family.phase1_bitwise_frac", lambda v: v < 1.0, 1),
     CNT("EB7", "zero", "crisp-design", "family.phase1_forgetting_max", lambda v: v > 0.005, 1),
     T("EB7", "zero", "crisp-design", "family.phase2_final_mean", ">=", 0.60, "mean"), note=CN)
rule("CRISP", "C7.1", CNT("EB7", "zero", "crisp-design", "family.phase1_forgetting_max", lambda v: v > 0.005, 1),
     note=CN + " Sealed mode only (no banded arm built).")
rule("CRISP", "C7.2", CNT("EB7", "zero", "crisp-design", "family.phase1_bitwise_frac", lambda v: v < 1.0, 1),
     note=CN)
rule("CRISP", "C7.3", T("EB7", "zero", "crisp-design", "family.phase2_final_mean", ">=", 0.60, "mean"),
     T("EB7", "zero", "crisp-design", "family.shell_final", ">=", 0.55, "mean"), note=CN + " Sealed mode only.")
rule("CRISP", "C7.4", CNT("EB7", "zero", "crisp-design", "bytes_max", lambda v: v > 8.5e6, 1),
     note=CN + " Block-count clauses not measured by the evaluator (bytes clause only).")


rule("CRISP", "BC.2", T("EB3", "calib", "crisp-design", "bc2_coverage", ">=", 0.95, "mean"),
     T("EB7", "zero", "crisp-design", "bc2_coverage", ">=", 0.95, "mean"),
     note=CN + " Coverage = mean over trained capabilities of the fraction of their sealed inputs with a box "
               "certificate (grade > 0) at the final row (R5-DEC-6 probe); E-B8 not run for CRISP (R5-DEC-7).")
rule("CRISP", "A3.6", T("EB3", "calib", "crisp-design", "bc2_coverage", ">=", 0.95, "mean"),
     note=CN + " Sealed instead of dev_anchor inputs; CRISP-0 W2 proxied by CRISP-lite.")


def evaluate(A: dict, key: tuple) -> Optional[dict]:
    r = R.get(key)
    if r is None or not r["clauses"]:
        return None
    res = [c(A) for c in r["clauses"]]
    vs = [x["verdict"] for x in res]
    if any(v.startswith("refuted") for v in vs):
        v = "refuted"
    elif all(v == "no data" for v in vs):
        v = "not testable (no data yet)"
    elif any(v == "no data" for v in vs):
        v = "partial: " + ("held" if all(x.startswith("held") for x in vs if x != "no data") else "inconclusive")
    elif all(v == "held" for v in vs):
        v = "held"
    elif all(v.startswith("held") for v in vs):
        v = "held (mean only)"
    else:
        v = "inconclusive"
    return {"verdict": v, "clauses": res, "note": r["note"]}
