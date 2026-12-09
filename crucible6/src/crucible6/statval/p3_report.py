"""WS-STAT round 3 report (docs/STAT_PHASE3_CONTRASTS.md sections 3, 4 and 7): contrast size, false equivalence
under late learning, contrast power, the confirmation design at larger W, the FH multiplicity family, CPU accounting
and the compact evidence. EVALUATOR-SIDE, DEVELOPMENT DATA.

Readings of every contrast cell (verdicts recomputed from the stored statistics by `p3_contrast.decide_family`):
* "rule_without_floor": the directional and equivalence tests alone (Holm, CI side, seed rule; TOSTs). The floor only
  removes verdicts, so this reading bounds both error rates for every m*. Cells are CLASSIFIED on it.
* "m_star_0.15": the draft's provisional floor threshold.
* "m_star_measured": m*(t) = the effect at which the W-64 D3 per-claim power of round 2's A4 model reaches 80%
  (linear interpolation over k in {1, 2, 4} from round 2 and {5, 6} from round 3).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np

from . import p3_contrast as P
from .bank import TYPES
from .report import _cp, _rate, load_cell

BAR = 0.05
DIRECTIONAL = ("FASTER", "SLOWER", "FASTER_WITHIN", "SLOWER_WITHIN")
EQUIV = ("NO_DIFFERENT", "FASTER_WITHIN", "SLOWER_WITHIN")
MARGIN = 0.05
EXT_MAX = 3
DISCARDED_CPU_H = 0.057                       # the pre-tie-ruling runs at a91d7084f (pre-spec 3c)
# draft revision 2 section 4.4: the W-linear Phase 3 components (CPU-h at W 64)
COST_W64 = {"d3_scoring_expected": 74.1 + 10.6, "sealed_block_generation": 1.4,
            "d3_scoring_upper_extra": 794 - 433, "cam_confirmation_scoring": 133.0}
STAT_KEYS = ("p_two", "p_nd", "ci95_lo", "ci95_hi", "seeds_cam_above", "seeds_x_above") + tuple(
    f"k{k}:{a}_{f}" for k in range(1, 5) for a in ("cam", "x") for f in ("g", "lo"))


def _cls(r: dict, bar: float = BAR) -> str:
    if not r or not r.get("n"):
        return "NOT_RUN"
    lo, hi = r["ci95"]
    return "HOLDS" if hi <= bar else ("VIOLATED" if lo > bar else "UNRESOLVED")


def load_contrast(out: Path, t: str, name: str):
    d = out / "contrast" / t / name
    if not (d / "cell.json").exists():
        return None, None, 0.0
    spec = json.loads((d / "cell.json").read_text())
    fs = sorted(d.glob("chunk_*.npz"))
    if not fs:
        return spec, None, 0.0
    zs = [np.load(f) for f in fs]
    cpu = sum(json.loads(str(z["meta"]))["cpu_s"] for z in zs)
    keys = [k for k in zs[0].files if k != "meta"]
    cols = {k: np.concatenate([z[k] for z in zs]) for k in keys}
    order = np.lexsort((cols["j"], cols["i"]))
    return spec, {k: v[order] for k, v in cols.items()}, cpu


def verdicts(cols: dict, m_star) -> dict:
    """Per experiment i and contrast j: the verdict under m_star (None = without the floor)."""
    ii, jj = cols["i"].astype(int), cols["j"].astype(int)
    nj = int(jj.max()) + 1
    n = len(ii) // nj
    out = {"verdict": np.empty((n, nj), object), "dir": np.zeros((n, nj), bool), "eq": np.zeros((n, nj), bool),
           "floor": np.zeros((n, nj), bool)}
    for e in range(n):
        rows = range(e * nj, e * nj + nj)
        stats = {f"t/cam-vs-x{jj[r]}": {k: float(cols[k][r]) for k in STAT_KEYS} for r in rows}
        dec = P.decide_family(stats, -math.inf if m_star is None else m_star)
        for r in rows:
            d = dec[f"t/cam-vs-x{jj[r]}"]
            j = jj[r]
            if m_star is None:
                out["dir"][e, j], out["eq"][e, j] = d["directional_pass"], d["nd_pass"]
                out["verdict"][e, j] = ("FASTER" if d["directional_pass"] and cols["ci95_lo"][r] > 0 else
                                        "SLOWER" if d["directional_pass"] else
                                        "NO_DIFFERENT" if d["nd_pass"] else "INCONCLUSIVE")
            else:
                v = d["verdict"]
                out["verdict"][e, j], out["dir"][e, j], out["eq"][e, j] = v, v in DIRECTIONAL, v in EQUIV
                out["floor"][e, j] = v == "NOT_ANSWERED"
    return out


def summarise_cell(spec: dict, cols: dict, m_stars: dict) -> dict:
    cell = spec["cell"]
    res = {"cell": cell, "truth": spec["truth"], "competence": spec["competence"], "n": int(cols["i"].max()) + 1,
           "readings": {}}
    nj = int(cols["j"].max()) + 1
    j0 = cols["j"] == 0
    res["unadjusted_x0"] = {"p_two_lt_alpha": _rate(cols["p_two"][j0] < 0.05),
                            "p_nd_lt_alpha": _rate(cols["p_nd"][j0] < 0.05)}
    res["ci95_half_width_x0"] = float(np.mean((cols["ci95_hi"][j0] - cols["ci95_lo"][j0]) / 2))
    res["estimate_x0"] = {"auc": float(np.mean(cols["auc:est"][j0])),
                          "k": [float(np.mean(cols[f"k{k}:est"][j0])) for k in range(1, 5)]}
    for name, ms in m_stars.items():
        v = verdicts(cols, ms)
        rd = {"m_star": ms,
              "directional_x0": _rate(v["dir"][:, 0]), "equivalence_x0": _rate(v["eq"][:, 0]),
              "directional_family": _rate(v["dir"].any(1)), "equivalence_family": _rate(v["eq"].any(1)),
              "directional_pooled_mean": float(v["dir"].mean()), "equivalence_pooled_mean": float(v["eq"].mean()),
              "verdicts_x0": {k: int(np.sum(v["verdict"][:, 0] == k)) for k in P.VERDICTS},
              "faster_x0": _rate(np.isin(v["verdict"][:, 0], ("FASTER", "FASTER_WITHIN"))),
              "slower_x0": _rate(np.isin(v["verdict"][:, 0], ("SLOWER", "SLOWER_WITHIN"))),
              "not_answered_x0": _rate(v["verdict"][:, 0] == "NOT_ANSWERED"),
              "inconclusive_x0": _rate(v["verdict"][:, 0] == "INCONCLUSIVE")}
        if nj > 1:
            rd["not_answered_family_all"] = _rate((v["verdict"] == "NOT_ANSWERED").all(1))
        res["readings"][name] = rd
    bar_on = cell.get("bar_on")
    if cell["role"] in ("primary", "late") and bar_on:
        q = "directional" if bar_on == "directional" else "equivalence"
        rd = res["readings"]["rule_without_floor"]
        res["classified_on"] = f"rule_without_floor/{q}_family (bar {BAR})"
        res["class_family"] = _cls(rd[f"{q}_family"])
        res["class_x0"] = _cls(rd[f"{q}_x0"])
        for name in m_stars:
            res[f"class_family_{name}"] = _cls(res["readings"][name][f"{q}_family"])
    return res


def d3_power_curve(r2: Path, out: Path) -> dict:
    """W-64 D3 per-claim power of the A4 model per type and m*(t) (80% point), plus W 96 / 128 at k 2 and 4."""
    res = {}
    for t in TYPES:
        pts = {}
        for k in (1, 2, 4):
            _, c = load_cell(r2, t, f"A4_k{k}")
            if c is not None:
                pts[k] = _rate(c["verdict"] == 2)
        for k in (5, 6):
            _, c = load_cell(out, t, f"A4W64_k{k}")
            if c is not None:
                pts[k] = _rate(c["verdict"] == 2)
        ks = sorted(pts)
        m = None
        for a, b in zip(ks, ks[1:]):
            ra, rb = pts[a]["rate"], pts[b]["rate"]
            if ra < 0.8 <= rb:
                m = MARGIN * (a + (0.8 - ra) / (rb - ra) * (b - a))
                break
        if m is None and ks and pts[ks[0]]["rate"] >= 0.8:
            m = MARGIN * ks[0]
        wide = {}
        for W in (96, 128):
            for k in (2, 4):
                _, c = load_cell(out, t, f"A4W{W}_k{k}")
                if c is not None:
                    wide[f"W{W}_k{k}"] = _rate(c["verdict"] == 2)
        res[t] = {"W64_power_by_k": {str(k): v for k, v in pts.items()},
                  "m_star": m, "m_star_reached": m is not None,
                  "m_star_for_floor": m if m is not None else MARGIN * max(ks) if ks else None,
                  "wide": wide}
    return res


def confirmation_design(curve: dict, r2_results: dict) -> dict:
    """Per-type confirmed-discovery probability under the per-type fresh-seed rule: a type's first VERIFIED of 4
    checkpoints, confirmed by an independent replicate: (1 - (1 - pi)^4) pi with pi the per-claim power (an effect of
    k x margin at every checkpoint), at W 64 / 96 / 128; W 64 is checked against round 2's family recombination."""
    f = lambda p: (1 - (1 - p) ** 4) * p                                     # noqa: E731
    out = {"formula": "(1 - (1 - pi)^4) * pi", "types": {}, "phase3_cost_increment_cpu_h": {}}
    mult = r2_results.get("multiplicity", {}).get("A4", {})
    for t, c in curve.items():
        row = {}
        for k in (2, 4):
            p64 = c["W64_power_by_k"].get(str(k))
            rec = mult.get(f"power_k{k}_{t}", {}).get("pertype", {}).get("true")
            row[f"k{k}"] = {"W64": {"per_claim": p64["rate"] if p64 else None,
                                    "confirmed_formula": f(p64["rate"]) if p64 else None,
                                    "confirmed_ci95": [f(x) for x in p64["ci95"]] if p64 else None,
                                    "round2_recombination": rec["rate"] if rec else None}}
            for W in (96, 128):
                p = c["wide"].get(f"W{W}_k{k}")
                row[f"k{k}"][f"W{W}"] = ({"per_claim": p["rate"], "confirmed_formula": f(p["rate"]),
                                          "confirmed_ci95": [f(x) for x in p["ci95"]]} if p else None)
        out["types"][t] = row
    for W in (96, 128):
        s = W / 64 - 1
        out["phase3_cost_increment_cpu_h"][f"W{W}"] = {
            "expected": s * (COST_W64["d3_scoring_expected"] + COST_W64["sealed_block_generation"]),
            "upper_bound_primary": s * (COST_W64["d3_scoring_expected"] + COST_W64["d3_scoring_upper_extra"]
                                        + COST_W64["sealed_block_generation"]),
            "conditional_cam_confirmation_scoring": s * COST_W64["cam_confirmation_scoring"],
            "basis": "draft revision 2 section 4.4: D3 scoring and sealed-block generation scale linearly in W; "
                     "training does not change"}
    return out


def cpu_accounting(out: Path, dev_cpu_h: float) -> dict:
    total = 0.0
    parts = {"contrast": 0.0, "dpower": 0.0, "fh_family": 0.0}
    for f in (out / "contrast").glob("*/*/chunk_*.npz"):
        parts["contrast"] += json.loads(str(np.load(f)["meta"]))["cpu_s"]
    for f in (out / "eval").glob("*/*/chunk_*.npz"):
        parts["dpower"] += json.loads(str(np.load(f)["meta"]))["cpu_s"]
    for f in (out / "fh_family").glob("*/block_*.npz"):
        parts["fh_family"] += json.loads(str(np.load(f)["meta"]))["cpu_s"]
    parts["post_hoc_diagnostic"] = sum(json.loads(str(np.load(f)["meta"]))["cpu_s"]
                                       for f in (out / "remedy").glob("*/*.npz"))
    parts = {k: v / 3600 for k, v in parts.items()}
    total = sum(parts.values()) + DISCARDED_CPU_H + dev_cpu_h
    return {"runs_cpu_h": parts, "discarded_pre_tie_ruling_cpu_h": DISCARDED_CPU_H, "tests_dev_cpu_h": dev_cpu_h,
            "total_cpu_h": total, "estimate_cpu_h": 6.2, "hard_stop_cpu_h": 7.0}


def report(out: Path, r2: Path, evidence=None, dev_cpu_h: float = 0.35) -> dict:
    from . import a2_fh
    r2_results = json.loads((r2 / "report" / "a2_results.json").read_text())
    curve = d3_power_curve(r2, out)
    res = {"schema": "statval-p3-report/v1", "development": True, "api_version": P.API_VERSION,
           "scope": {"rule": "PHASE3_PREREG_DRAFT revision 2 section 1.4 primary contrast with the lead's tie ruling",
                     "design": "W 64, S 5, E 4; B 10,000; Holm within F1 (intake x 3) or the pair",
                     "banks": "round-2 Family A v2 banks (block 60000-63999), reference v2 competent outcomes"},
           "d3_power": curve, "cells": {}, "extensions": {}}
    for c in P.cells():
        spec, cols, _ = load_contrast(out, c.type, c.name)
        if cols is None:
            res["cells"][f"{c.type}/{c.name}"] = {"state": "not run" if spec is None else "infeasible or empty",
                                                  "spec": spec}
            continue
        ms = curve[c.type]["m_star_for_floor"]
        m_stars = {"rule_without_floor": None, "m_star_0.15": P.M_STAR_PROVISIONAL, "m_star_measured": ms}
        s = summarise_cell(spec, cols, m_stars)
        espec, ecols, _ = load_contrast(out, c.type, c.name + "+ext")
        if ecols is not None:
            e = summarise_cell(espec, ecols, m_stars)
            res["extensions"][f"{c.type}/{c.name}"] = e
            s["class_family_n1000"], s["class_family"] = s.get("class_family"), e.get("class_family")
            s["classified_on"] += " (extension, n 3,000)"
        res["cells"][f"{c.type}/{c.name}"] = s
    prim = {k: v for k, v in res["cells"].items() if "class_family" in v}
    unresolved = sorted(k for k, v in prim.items() if v["class_family"] == "UNRESOLVED")
    violated = sorted(k for k, v in prim.items() if v["class_family"] == "VIOLATED")
    need_ext = sorted(k for k, v in prim.items() if v["class_family"] == "UNRESOLVED" and k not in res["extensions"])
    res["overall"] = {"primary_cells": len(prim), "holds": sum(v["class_family"] == "HOLDS" for v in prim.values()),
                      "unresolved": unresolved, "violated": violated, "needs_extension": need_ext,
                      "extension_cap": EXT_MAX,
                      "verdict": ("VALIDATED" if prim and not unresolved and not violated else
                                  "NOT VALIDATED" if violated else "UNRESOLVED")}
    res["confirmation_design"] = confirmation_design(curve, r2_results)
    res["fh_family"] = a2_fh.outcomes(out)
    if (out / "remedy").exists():
        res["post_hoc_seed_level_diagnostic"] = remedy_summary(out)
    res["cpu"] = cpu_accounting(out, dev_cpu_h)
    rp = out / "report"
    rp.mkdir(parents=True, exist_ok=True)
    (rp / "p3_results.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    (rp / "p3_results.md").write_text(markdown(res))
    if evidence:
        res["evidence"] = export_evidence(out, Path(evidence))
    return res


# ------------------------------------------------------------------------------------------------ post-hoc diagnostic
REMEDY_VARIANTS = ("drafted", "drafted_5of5", "drafted_alpha_0.01", "perm", "perm_no_seed_rule", "welch",
                   "welch_no_seed_rule", "boot_corrected_approx")


def _holm_rows(p: np.ndarray, alpha: float) -> np.ndarray:
    """p [n, nj] -> Holm rejections within each row (one family per experiment)."""
    from ..evalx.l1a2 import holm
    out = np.zeros(p.shape, bool)
    for e in range(p.shape[0]):
        h = holm({f"c{j}": float(p[e, j]) for j in range(p.shape[1])}, alpha)
        out[e] = [h[f"c{j}"][1] for j in range(p.shape[1])]
    return out


def remedy_rows(cols: dict, rm: dict) -> dict:
    """POST-HOC DIAGNOSTIC (lead-approved, outside the pre-specification): directional decisions [n, nj] with sign
    (+1 FASTER, -1 SLOWER, 0 none) under the drafted rule and seed-level alternatives. Joined by (i, j); the
    regenerated AUC estimate must equal the stored one exactly."""
    from scipy import stats
    if not (np.array_equal(cols["i"], rm["i"]) and np.array_equal(cols["j"], rm["j"])):
        raise RuntimeError("remedy rows do not align with the stored contrast rows")
    if not np.array_equal(cols["auc:est"], rm["auc_est"]):
        raise RuntimeError("regenerated data differ from the stored experiment")
    nj = int(cols["j"].max()) + 1
    sh = (-1, nj)
    g = lambda a: np.asarray(a, float).reshape(sh)                          # noqa: E731
    sc, sx, lo, hi = g(cols["seeds_cam_above"]), g(cols["seeds_x_above"]), g(cols["ci95_lo"]), g(cols["ci95_hi"])
    d = g(rm["d_obs"])
    out = {}
    h = _holm_rows(g(cols["p_two"]), 0.05)
    out["drafted"] = np.where(h & (lo > 0) & (sc >= 4), 1, np.where(h & (hi < 0) & (sx >= 4), -1, 0))
    out["drafted_5of5"] = np.where(h & (lo > 0) & (sc >= 5), 1, np.where(h & (hi < 0) & (sx >= 5), -1, 0))
    h1 = _holm_rows(g(cols["p_two"]), 0.01)
    out["drafted_alpha_0.01"] = np.where(h1 & (lo > 0) & (sc >= 4), 1, np.where(h1 & (hi < 0) & (sx >= 4), -1, 0))
    ac = np.stack([rm[f"a_cam_s{s}"] for s in range(5)], 1)
    ax = np.stack([rm[f"a_x_s{s}"] for s in range(5)], 1)
    vc, vx = ac.var(1, ddof=1) / 5, ax.var(1, ddof=1) / 5
    df = np.where(vc + vx > 0, (vc + vx) ** 2 / np.maximum(vc ** 2 / 4 + vx ** 2 / 4, 1e-300), 8.0)
    se = (hi - lo).ravel() / (2 * 1.959964) * math.sqrt(5 / 4)                 # stored CI -> few-seed-corrected SE
    z = np.where(se > 0, np.asarray(cols["auc:est"]) / np.where(se > 0, se, 1), 0.0)
    p_corr = 2 * stats.t.sf(np.abs(z), df)
    for name, pv in (("perm", rm["p_perm"]), ("welch", rm["p_welch"]), ("boot_corrected_approx", p_corr)):
        hh = _holm_rows(g(pv), 0.05)
        out[name] = np.where(hh & (d > 0) & (sc >= 4), 1, np.where(hh & (d < 0) & (sx >= 4), -1, 0))
        if name != "boot_corrected_approx":
            out[f"{name}_no_seed_rule"] = np.where(hh & (d > 0), 1, np.where(hh & (d < 0), -1, 0))
    return out


def remedy_summary(out: Path) -> dict:
    res = {"label": "POST-HOC DIAGNOSTIC, outside the pre-specification (lead-approved); informs a redesign and "
                    "validates nothing", "variants": {
        "drafted": "draft 1.4.4 directional rule (Holm p_two, CI side, 4 of 5 seeds), without the floor",
        "drafted_5of5": "as drafted with 5 of 5 seeds", "drafted_alpha_0.01": "as drafted with Holm at alpha 0.01",
        "perm": "exact two-sided permutation test over the 252 seed re-assignments of the per-seed (world-averaged) "
                "AUC; Holm 0.05 in the family; direction from the estimate; 4 of 5 seeds",
        "perm_no_seed_rule": "perm without the seed rule",
        "welch": "Welch's t on the per-seed AUC (5 + 5); Holm 0.05; direction from the estimate; 4 of 5 seeds",
        "welch_no_seed_rule": "welch without the seed rule",
        "boot_corrected_approx": "APPROXIMATION from the stored CI: SE = half-width / 1.96 x sqrt(5/4), t with the "
                                 "Welch-Satterthwaite df of the seed values; Holm 0.05; 4 of 5 seeds"},
           "min_attainable": {"perm_two_sided": 2 / 252, "perm_holm_3_smallest_adjusted": 3 * 2 / 252}, "cells": {}}
    for f in sorted((out / "remedy").glob("*/*.npz")):
        t, name = f.parent.name, f.stem
        spec, cols, _ = load_contrast(out, t, name)
        if cols is None:
            continue
        z = np.load(f)
        rm = {k: z[k] for k in z.files if k != "meta"}
        order = np.lexsort((rm["j"], rm["i"]))
        rm = {k: v[order] for k, v in rm.items()}
        if len(rm["i"]) != len(cols["i"]):
            res["cells"][f"{t}/{name}"] = {"state": "incomplete"}
            continue
        dec = remedy_rows(cols, rm)
        row = {"truth_x0": spec["truth"]["x0"], "role": spec["cell"]["role"],
               "cpu_s": json.loads(str(z["meta"]))["cpu_s"]}
        for v, a in dec.items():
            row[v] = {"directional_family": _rate((a != 0).any(1)), "directional_x0": _rate(a[:, 0] != 0),
                      "faster_x0": _rate(a[:, 0] > 0), "slower_x0": _rate(a[:, 0] < 0)}
        res["cells"][f"{t}/{name}"] = row
    return res


# ------------------------------------------------------------------------------------------------ evidence
def _zip(path: Path, arrays: dict):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for k in sorted(arrays):
            buf = io.BytesIO()
            np.save(buf, arrays[k], allow_pickle=False)
            zi = zipfile.ZipInfo(k + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, buf.getvalue())


def compact(cols: dict, S: int = 5, W: int = 64) -> dict:
    """The fields the verdicts need, integer-coded: p-values as counts over B + 1, gains as numerators over 8 S W,
    the floor's and the CI's signs as bits; the CI bounds as float16 for information only."""
    scale = 8 * S * W
    flags = np.zeros(len(cols["i"]), np.uint16)
    bit = 0
    for k in range(1, 5):
        for a in ("cam", "x"):
            flags |= (cols[f"k{k}:{a}_lo"] > 0).astype(np.uint16) << bit
            bit += 1
    flags |= (cols["ci95_lo"] > 0).astype(np.uint16) << 8
    flags |= (cols["ci95_hi"] < 0).astype(np.uint16) << 9
    out = {"i": cols["i"].astype(np.int16), "j": cols["j"].astype(np.int8),
           "p_two_count": np.rint(cols["p_two"] * (P.B + 1)).astype(np.int16),
           "p_nd_count": np.rint(cols["p_nd"] * (P.B + 1)).astype(np.int16),
           "seeds": (cols["seeds_cam_above"] * 8 + cols["seeds_x_above"]).astype(np.uint8),
           "flags": flags, "ci95": np.stack([cols["ci95_lo"], cols["ci95_hi"]], 1).astype(np.float16)}
    for k in range(1, 5):
        for a in ("cam", "x"):
            g = cols[f"k{k}:{a}_g"] * scale
            if np.max(np.abs(g - np.rint(g))) > 1e-6:
                raise RuntimeError("gains are not on the 1 / (8 S W) lattice")
            out[f"k{k}:{a}_g_num"] = np.rint(g).astype(np.int16)
    return out


def expand(z: dict, S: int = 5, W: int = 64) -> dict:
    """compact -> the statistics decide_family reads (signs stand in for the lower bounds)."""
    scale = 8 * S * W
    f = z["flags"].astype(int)
    cols = {"i": z["i"].astype(float), "j": z["j"].astype(float),
            "p_two": z["p_two_count"] / (P.B + 1), "p_nd": z["p_nd_count"] / (P.B + 1),
            "seeds_cam_above": (z["seeds"] // 8).astype(float), "seeds_x_above": (z["seeds"] % 8).astype(float),
            "ci95_lo": np.where((f >> 8) & 1, 1.0, -1.0), "ci95_hi": np.where((f >> 9) & 1, -1.0, 1.0)}
    bit = 0
    for k in range(1, 5):
        for a in ("cam", "x"):
            cols[f"k{k}:{a}_g"] = z[f"k{k}:{a}_g_num"] / scale
            cols[f"k{k}:{a}_lo"] = np.where((f >> bit) & 1, 1.0, -1.0)
            bit += 1
    return cols


def export_evidence(out: Path, dest: Path) -> dict:
    """records_contrast.npz (every cell, compact), records_d3.npz (the (d) D3 cells, int8), records_fh.npz (the FH
    family), cell specs, the report, SHA256SUMS. Checks that the compact records reproduce every verdict."""
    from .a2_report import COMPACT
    dest.mkdir(parents=True, exist_ok=True)
    files, specs, arrays = [], {}, {}
    for c in P.cells():
        for name in (c.name, c.name + "+ext"):
            spec, cols, _ = load_contrast(out, c.type, name)
            if cols is None:
                continue
            specs[f"{c.type}/{name}"] = spec
            z = compact(cols)
            for m in (None, P.M_STAR_PROVISIONAL, 0.25):
                if not np.array_equal(verdicts(cols, m)["verdict"], verdicts(expand(z), m)["verdict"]):
                    raise RuntimeError(f"compact records do not reproduce {c.type}/{name} at m* {m}")
            for k, v in z.items():
                arrays[f"{c.type}/{name}|{k}"] = v
    _zip(dest / "records_contrast.npz", arrays)
    files.append("records_contrast.npz")
    d3 = {}
    for t in TYPES:
        for cell in P.dpower_cells(t):
            sol, cols = load_cell(out, t, cell.name)
            if cols is None:
                continue
            specs[f"{t}/{cell.name}"] = {"cell": cell.spec(), "solution": sol}
            for k in COMPACT:
                if k in cols:
                    d3[f"{t}/{cell.name}|{k}"] = np.nan_to_num(cols[k], nan=-9).astype(np.int32 if k == "i" else np.int8)
    _zip(dest / "records_d3.npz", d3)
    files.append("records_d3.npz")
    fh = {}
    for t in TYPES:
        for fp in sorted((out / "fh_family" / t).glob("block_*.npz")):
            z = np.load(fp)
            for k in ("family", "checkpoint", "verdict", "frozen:lfc", "short_circuit"):
                fh[f"{t}/{fp.stem}|{k}"] = np.nan_to_num(z[k], nan=-9).astype(np.int16 if k == "family" else np.int8)
            m = json.loads(str(z["meta"]))
            fh[f"{t}/{fp.stem}|cpu_s"] = np.asarray(m["cpu_s"], np.float32)
            if fp.stem == "block_00":                                      # the cell, solution and scope: once per type
                fh[f"{t}|meta"] = np.asarray(json.dumps({k: v for k, v in m.items() if k not in ("cpu_s", "wall_s")},
                                                        default=str))
    _zip(dest / "records_fh.npz", fh)
    files.append("records_fh.npz")
    rmd = {}
    for f in sorted((out / "remedy").glob("*/*.npz")):
        t, name = f.parent.name, f.stem
        _, cols, _ = load_contrast(out, t, name)
        z = np.load(f)
        rm = {k: z[k] for k in z.files if k != "meta"}
        order = np.lexsort((rm["j"], rm["i"]))
        rm = {k: v[order] for k, v in rm.items()}
        if cols is None or len(rm["i"]) != len(cols["i"]):
            continue
        for v, a in remedy_rows(cols, rm).items():
            rmd[f"{t}/{name}|decision:{v}"] = a.astype(np.int8)
        rmd[f"{t}/{name}|p_perm_count"] = np.rint(rm["p_perm"] * 252).astype(np.int16)
        rmd[f"{t}/{name}|p_welch"] = rm["p_welch"].astype(np.float32)
        rmd[f"{t}/{name}|meta"] = np.asarray(str(z["meta"]))
    if rmd:
        _zip(dest / "records_post_hoc_diagnostic.npz", rmd)
        files.append("records_post_hoc_diagnostic.npz")
    (dest / "cells.json").write_text(json.dumps(specs, indent=1, sort_keys=True, default=str))
    files.append("cells.json")
    for name in ("p3_results.json", "p3_results.md"):
        (dest / name).write_bytes((out / "report" / name).read_bytes())
        files.append(name)
    sums = {f: hashlib.sha256((dest / f).read_bytes()).hexdigest() for f in sorted(files)}
    (dest / "SHA256SUMS").write_text("".join(f"{h}  {f}\n" for f, h in sums.items()))
    return {"files": sums, "bytes": sum((dest / f).stat().st_size for f in files)}


# ------------------------------------------------------------------------------------------------ markdown
def _f(r) -> str:
    if not r or not r.get("n"):
        return "-"
    lo, hi = r["ci95"]
    return f"{100 * r['rate']:.2f} [{100 * lo:.2f}, {100 * hi:.2f}] ({r['k']}/{r['n']})"


def markdown(res: dict) -> str:
    L = ["# WS-STAT round 3: Phase 3 primary contrasts (DEVELOPMENT)", "",
         "Scope: " + json.dumps(res["scope"], sort_keys=True), "",
         f"Overall: **{res['overall']['verdict']}** ({res['overall']['holds']} of {res['overall']['primary_cells']} "
         f"primary cells HOLD; unresolved {res['overall']['unresolved']}; violated {res['overall']['violated']})", "",
         "## m* (W 64, A4 model: D3 per-claim power by k x margin)", "",
         "| type | k1 | k2 | k4 | k5 | k6 | m* |", "|---|---|---|---|---|---|---|"]
    for t, c in res["d3_power"].items():
        p = c["W64_power_by_k"]
        ms = f"{c['m_star']:.3f}" if c["m_star"] is not None else "not reached by k 6"
        L.append(f"| {t} | " + " | ".join(_f(p.get(str(k))) for k in (1, 2, 4, 5, 6)) + f" | {ms} |")
    L += ["", "## Contrast cells (rates in %, Clopper-Pearson 95%)", "",
          "| cell | truth AUC / k (x0) | no floor: directional family | no floor: equivalence family | m* 0.15: "
          "verdicts x0 | m* measured: verdicts x0 | class |", "|---|---|---|---|---|---|---|"]
    for k, v in res["cells"].items():
        if "readings" not in v:
            L.append(f"| {k} | {v.get('state')} | | | | | |")
            continue
        tr = v["truth"]["x0"]
        nf = v["readings"]["rule_without_floor"]
        vv = lambda r: ", ".join(f"{a}:{b}" for a, b in r["verdicts_x0"].items() if b)  # noqa: E731
        L.append(f"| {k} | {tr['auc']:.3f} / {[round(x, 3) for x in tr['k']]} | {_f(nf['directional_family'])} | "
                 f"{_f(nf['equivalence_family'])} | {vv(v['readings']['m_star_0.15'])} | "
                 f"{vv(v['readings']['m_star_measured'])} | {v.get('class_family', 'reported')} |")
    cd = res["confirmation_design"]
    L += ["", "## Confirmation design (per-type fresh-seed confirmed-discovery probability, %)", "",
          "| type | k | W 64 (round 2 recombination) | W 96 | W 128 |", "|---|---|---|---|---|"]
    for t, row in cd["types"].items():
        for kk, r in row.items():
            g = lambda x: f"{100 * x['confirmed_formula']:.1f} (pi {100 * x['per_claim']:.1f})" if x else "-"  # noqa
            rec = r["W64"]["round2_recombination"]
            L.append(f"| {t} | {kk} | {g(r['W64'])}{'' if rec is None else f'; r2 {100 * rec:.1f}'} | "
                     f"{g(r['W96'])} | {g(r['W128'])} |")
    L += ["", "Phase 3 cost increment: " + json.dumps(cd["phase3_cost_increment_cpu_h"]), "",
          "## FH multiplicity family", "", "```", json.dumps(res["fh_family"], indent=1, default=str)[:6000], "```",
          "", "## CPU", "", json.dumps(res["cpu"], default=str), ""]
    return "\n".join(L)
