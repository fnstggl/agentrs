"""WS-STAT round 5 report (docs/STAT_PHASE3_R5.md): (a) D3 size at S 6 (round 2's summariser and bars), (b) m* at
S 6, (c) per-type fresh-seed confirmation (A4 recombination as round 2's R9; the FH family), (d) the final contrast
rule end to end (round 4's verdict and classification code, the d3 floor at m*(S 6)), CPU, compact evidence.
EVALUATOR-SIDE, DEVELOPMENT DATA.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from . import p4_report as P4R
from . import p5_d3 as D
from . import p5_sim as SIM5
from .p4_sim import OTHER
from .report import _rate, load_cell

MARGIN = 0.05
NO_FLIP = -32768                      # compact sentinel: no checkpoint passes the sign-flip test


# ------------------------------------------------------------------------------------------------ (a)
def part_a(out: Path) -> dict:
    from . import a2_report as A2R
    res, need_ext = {}, []
    for t in D.TYPES:
        cells = {}
        for c in D.cells(t, "a"):
            sol, cols = load_cell(out, t, c.name)
            e = A2R.summarise(c, sol, cols)
            _, xcols = load_cell(out, t, c.name + "+ext")
            if xcols is not None:
                e["first_n"] = {k: e.get(k) for k in ("primary", "classification", "secondary_3.75pct")}
                x = A2R.summarise(c, sol, xcols)
                e.update({k: x.get(k) for k in ("n", "primary", "classification", "secondary_3.75pct")})
                e["extension"] = "independent ext/ stream, n 8,000; classified on these subsamples only"
            elif e.get("classification") == "UNRESOLVED":
                need_ext.append((t, c.name))
            cells[c.name] = e
        cls = [v.get("classification") for v in cells.values() if "classification" in v]
        res[t] = {"cells": cells, "verdict": ("FAILS" if "VIOLATED" in cls else
                                             "VALIDATED" if cls and all(x == "HOLDS" for x in cls) else
                                             "NOT VALIDATED (unresolved)")}
    return {"types": res, "needs_extension": need_ext}


# ------------------------------------------------------------------------------------------------ (b)
def m_star(out: Path) -> dict:
    res = {}
    for t in D.TYPES:
        pts = {}
        for k in (1, 2, 3, 4, 5, 6):
            _, c = load_cell(out, t, f"A4_k{k}-S{D.S}")
            if c is not None:
                pts[k] = _rate(c["verdict"] == 2)
        ks = sorted(pts)
        m = None
        if ks and pts[ks[0]]["rate"] >= 0.8:
            m = MARGIN * ks[0]
        for a, b in zip(ks, ks[1:]):
            ra, rb = pts[a]["rate"], pts[b]["rate"]
            if m is None and ra < 0.8 <= rb:
                m = MARGIN * (a + (0.8 - ra) / (rb - ra) * (b - a))
        res[t] = {"power_by_k": {str(k): v for k, v in pts.items()}, "m_star": m,
                  "m_star_for_floor": m if m is not None else 0.30, "reached": m is not None}
    return res


# ------------------------------------------------------------------------------------------------ (c)
def part_c(out: Path, K: int = 4, f_null: int = 250, f_power: int = 200) -> dict:
    from . import a2_eval as AE
    from . import a2_fh
    pools = {(t, k): load_cell(out, t, f"A4_k{k}-S{D.S}")[1] for t in D.TYPES for k in (1, 2, 4)}
    res = {"K": K}
    if all(pools[(t, 1)] is not None and len(pools[(t, 1)]["verdict"]) >= f_null * (K + 1) for t in D.TYPES):
        def claims_of(t, k, f, n_fam, true):
            c = pools[(t, k)]
            sl = slice(f * K, f * K + K)
            return ([(t, j, c["verdict"][sl][j] == 2, np.nan, true) for j in range(K)],
                    c["verdict"][n_fam * K + f] == 2)

        fam = []
        for f in range(f_null):
            cl, conf = [], {}
            for t in D.TYPES:
                c, cv = claims_of(t, 1, f, f_null, False)
                cl += c
                conf[t] = cv
            fam.append(AE.family_outcome(cl, conf))
        null = {r: _rate([x[f"{r}_any"] for x in fam]) for r in ("base", "pertype")}
        f6 = lambda x: 1 - (1 - x) ** 6                                     # noqa: E731
        res["A4_null"] = {**null, "pertype_six_arms_upper": f6(null["pertype"]["rate"]),
                          "pertype_six_arms_upper_ci95": [f6(x) for x in null["pertype"]["ci95"]]}
        for k in (2, 4):
            for tau in D.TYPES:
                if pools[(tau, k)] is None or len(pools[(tau, k)]["verdict"]) < f_power * (K + 1):
                    continue
                fam = []
                for f in range(f_power):
                    cl, conf = [], {}
                    for t in D.TYPES:
                        c, cv = claims_of(t, k, f, f_power, True) if t == tau else claims_of(t, 1, f, f_null, False)
                        cl += c
                        conf[t] = cv
                    fam.append(AE.family_outcome(cl, conf))
                res[f"A4_power_k{k}_{tau}"] = {r: {"true": _rate([x[f"{r}_true"] for x in fam]),
                                                   "false": _rate([x[f"{r}_false"] for x in fam])}
                                               for r in ("base", "pertype")}
    res["FH"] = a2_fh.outcomes(out / "fhfam")
    return res


# ------------------------------------------------------------------------------------------------ (d)
def with_floor(cols: dict, cell, mstar: dict) -> dict:
    """Adds cam_learns_d3 / x_learns_d3 from the stored per-checkpoint gains and sign-flip passes."""
    types = OTHER if cell["type"] == "f2" else (cell["type"],)
    m = np.asarray([mstar[types[int(t)]] for t in cols["t"]])
    out = dict(cols)
    for arm in ("cam", "x"):
        hit = np.zeros(len(m), bool)
        for k in range(1, 5):
            hit |= (cols[f"{arm}_flip{k}"] > 0) & (cols[f"{arm}_g{k}"] >= m)
        out[f"{arm}_learns_d3"] = hit.astype(float)
    return out


def summarise_d(spec: dict, cols: dict, mstar: dict) -> dict:
    cell = spec["cell"]
    c2 = with_floor(cols, cell, mstar)
    res = {"cell": cell, "n": int(cols["i"].max()) + 1, "readings": {}}
    for rd in ("d3", "none"):
        res["readings"][rd] = P4R.rates(P4R.verdicts(c2, rd, holm_over="all"))
    x0 = (cols["j"] == 0) & (cols["t"] == 0)
    res["truth_auc_x0"] = float(cols["truth_auc"][x0][0])
    res["miscoverage_x0"] = _rate(cols["covered"][x0] == 0)
    res["ci_condition_binding_x0"] = int(np.sum((cols["p_dir"][x0] < 0.05) & (
        ((cols["d"][x0] > 0) & (cols["ci_lo"][x0] <= 0)) | ((cols["d"][x0] < 0) & (cols["ci_hi"][x0] >= 0)))))
    sd = {a: cols[f"{a}_sd"][x0] for a in ("cam", "x")}
    res["seed_spread_x0"] = {a: {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
                                 "p90": float(np.percentile(v, 90))} for a, v in sd.items()}
    res["seed_spread_x0"]["ratio_cam_over_x_median"] = float(np.median(sd["cam"] / np.maximum(sd["x"], 1e-12)))
    cls = {}
    if cell["bar"] == "directional":
        cls["directional_family"] = P4R.classify(res["readings"]["d3"]["directional_family"])
    if cell["bar"] == "nd":
        cls["false_nd_x0"] = P4R.classify(res["readings"]["d3"]["equivalence_x0"])
        cls["false_nd_family"] = P4R.classify(res["readings"]["d3"]["equivalence_family"])
    res["classes"] = cls
    return res


def _q(s: dict, q: str) -> dict:
    r = s["readings"]["d3"]
    return {"directional_family": r["directional_family"], "false_nd_x0": r["equivalence_x0"],
            "false_nd_family": r["equivalence_family"]}[q]


def part_d(out: Path, mstar: dict) -> dict:
    res, need_ext, flags = {}, [], []
    for c in SIM5.cells():
        spec, cols, _ = P4R.load(out, c.name)
        if cols is None:
            res[c.name] = {"state": "not run"}
            continue
        s = summarise_d(spec, cols, mstar)
        espec, ecols, _ = P4R.load(out, c.name + "+ext")
        if ecols is not None:
            e = summarise_d(espec, ecols, mstar)
            s["extension"] = e
            s["classes_n_base"] = dict(s["classes"])
            for q, v in s["classes_n_base"].items():
                if v == "UNRESOLVED":
                    s["classes"][q] = e["classes"][q]
        else:
            need_ext += [c.name] if "UNRESOLVED" in s["classes"].values() else []
        for q in s["classes"]:
            src = s["extension"] if "extension" in s and s["classes_n_base"].get(q) == "UNRESOLVED" else s
            r = _q(src, q)
            if r["rate"] > 0.055:
                flags.append({"cell": c.name, "quantity": q, "rate": r["rate"], "ci95": r["ci95"], "n": r["n"],
                              "class": s["classes"][q]})
        res[c.name] = s
    return {"cells": res, "needs_extension": need_ext, "flags_point_above_5.5": flags}


def single_table(d: dict) -> list:
    """The registration's table: per cell, the final rule (d3 floor at m*(S 6)), x0 and per family."""
    rows = []
    for name, s in d["cells"].items():
        if "readings" not in s:
            continue
        src = s.get("extension") if s.get("extension") and "UNRESOLVED" in s.get("classes_n_base", {}).values() else s
        r = src["readings"]["d3"]
        v = r["verdicts_x0"]
        n = src["n"]
        rows.append({"cell": name, "part": s["cell"]["part"], "truth_auc_x0": s["truth_auc_x0"], "n": n,
                     "x0": {k: v[k] / n for k in v},
                     "family_directional": r["directional_family"]["rate"],
                     "family_no_different": r["equivalence_family"]["rate"],
                     "class": s["classes"], "seed_spread_x0": s["seed_spread_x0"],
                     "no_floor_family_directional": src["readings"]["none"]["directional_family"]["rate"]})
    return rows


# ------------------------------------------------------------------------------------------------ report
def cpu(out: Path) -> dict:
    parts = {"d3_a_b": 0.0, "fh_family": 0.0, "contrast_d": 0.0}
    for f in (out / "eval").glob("*/*/chunk_*.npz"):
        parts["d3_a_b"] += json.loads(str(np.load(f)["meta"]))["cpu_s"]
    for f in (out / "fhfam" / "fh_family").glob("*/block_*.npz"):
        parts["fh_family"] += json.loads(str(np.load(f)["meta"]))["cpu_s"]
    for f in (out / "cells").glob("*/chunk_*.npz"):
        parts["contrast_d"] += json.loads(str(np.load(f)["meta"]))["cpu_s"]
    return {k: v / 3600 for k, v in parts.items()}


def report(out: Path, evidence=None, dev_cpu_h: float = 0.3) -> dict:
    ms = m_star(out)
    mstar = {t: v["m_star_for_floor"] for t, v in ms.items()}
    res = {"schema": "statval-p5-report/v1", "development": True,
           "design": {"W": 64, "S": D.S, "E": 4, "rule": "DISC_D3 v3; contrast D6-108 + D6-109"},
           "a": part_a(out), "m_star_S6": ms, "c": part_c(out), "d": part_d(out, mstar)}
    res["single_table"] = single_table(res["d"])
    c = cpu(out)
    res["cpu"] = {"runs_cpu_h": c, "tests_dev_cpu_h": dev_cpu_h, "total_cpu_h": sum(c.values()) + dev_cpu_h}
    rp = out / "report"
    rp.mkdir(parents=True, exist_ok=True)
    (rp / "p5_results.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    if evidence:
        res["evidence"] = export_evidence(out, Path(evidence))
    return res


def _zip(path: Path, arrays: dict):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for k in sorted(arrays):
            buf = io.BytesIO()
            np.save(buf, arrays[k], allow_pickle=False)
            zi = zipfile.ZipInfo(k + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, buf.getvalue())


def export_evidence(out: Path, dest: Path) -> dict:
    """records_d3.npz: the (a)/(b) cells, round 2's int8 columns; records_fh.npz; records_contrast.npz: the (d) cells
    integer-coded (p counts over C(12, 6), gains as numerators over 8 S W, flags as bits, spreads as float16), checked
    to reproduce every verdict; cells.json; p5_results.json (minified); SHA256SUMS."""
    from .a2_report import COMPACT
    dest.mkdir(parents=True, exist_ok=True)
    specs = {}
    d3 = {}
    for t in D.TYPES:
        for part in ("a", "b"):
            for c in D.cells(t, part):
                for nm in (c.name, c.name + "+ext"):
                    sol, cols = load_cell(out, t, nm)
                    if cols is None:
                        continue
                    specs[f"{t}/{nm}"] = {"cell": c.spec(), "solution": sol}
                    for k in COMPACT:
                        if k in cols:
                            d3[f"{t}/{nm}|{k}"] = np.nan_to_num(cols[k], nan=-9).astype(np.int32 if k == "i" else np.int8)
    _zip(dest / "records_d3.npz", d3)
    fh = {}
    for t in D.TYPES:
        for fp in sorted((out / "fhfam" / "fh_family" / t).glob("block_*.npz")):
            z = np.load(fp)
            for k in ("family", "checkpoint", "verdict", "frozen:lfc", "short_circuit"):
                fh[f"{t}/{fp.stem}|{k}"] = np.nan_to_num(z[k], nan=-9).astype(np.int16 if k == "family" else np.int8)
            if fp.stem == "block_00":
                fh[f"{t}|meta"] = np.asarray(str(z["meta"]))
    _zip(dest / "records_fh.npz", fh)
    ms = {t: v["m_star_for_floor"] for t, v in m_star(out).items()}
    con = {}
    N = 924
    scale = 8 * SIM5.S6 * 64
    for c in SIM5.cells():
        for nm in (c.name, c.name + "+ext"):
            spec, cols, _ = P4R.load(out, nm)
            if cols is None:
                continue
            specs[nm] = spec
            F = len(cols["i"]) // (int(cols["i"].max()) + 1)
            bits = np.zeros(len(cols["i"]), np.uint8)
            for pos, flag in enumerate(((cols["d"] > 0), (cols["ci_lo"] > 0), (cols["ci_hi"] < 0), (cols["covered"] > 0))):
                bits |= flag.astype(np.uint8) << pos
            z = {"p_dir_count": np.minimum(np.rint(cols["p_dir"] * N), 255).astype(np.uint8),
                 "p_nd_count": np.minimum(np.rint(cols["p_nd"] * N), 255).astype(np.uint8), "bits": bits,
                 "shape": np.asarray([int(cols["i"].max()) + 1, F, N], np.int32)}
            for arm in ("cam", "x"):
                # the floor needs only the largest gain among checkpoints whose sign-flip test passes
                g = np.stack([cols[f"{arm}_g{k}"] for k in range(1, 5)], 1) * scale
                if np.max(np.abs(g - np.rint(g))) > 1e-6:
                    raise RuntimeError("gains are not on the 1 / (8 S W) lattice")
                ok = np.stack([cols[f"{arm}_flip{k}"] > 0 for k in range(1, 5)], 1)
                z[f"{arm}_gmax_flip_num"] = np.where(ok, np.rint(g), NO_FLIP).max(1).astype(np.int16)
            back = expand(z, scale)
            for rd in ("d3", "none"):
                a = P4R.verdicts(with_floor(cols, spec["cell"], ms), rd, holm_over="all")
                b = P4R.verdicts(with_floor(back, spec["cell"], ms), rd, holm_over="all")
                if not np.array_equal(a, b):
                    raise RuntimeError(f"compact records do not reproduce {nm} ({rd})")
            for k, v in z.items():
                con[f"{nm}|{k}"] = v
    _zip(dest / "records_contrast.npz", con)
    (dest / "cells.json").write_text(json.dumps(specs, indent=1, sort_keys=True, default=str))
    full = json.loads((out / "report" / "p5_results.json").read_text())
    (dest / "p5_results.json").write_text(json.dumps(full, sort_keys=True, separators=(",", ":"), default=str))
    files = ["records_d3.npz", "records_fh.npz", "records_contrast.npz", "cells.json", "p5_results.json"]
    sums = {f: hashlib.sha256((dest / f).read_bytes()).hexdigest() for f in sorted(files)}
    (dest / "SHA256SUMS").write_text("".join(f"{h}  {f}\n" for f, h in sums.items()))
    return {"files": sums, "bytes": sum((dest / f).stat().st_size for f in files)}


def expand(z: dict, scale: float) -> dict:
    """compact -> the fields `verdicts` and `with_floor` read (checkpoint 1 carries the largest passing gain)."""
    n, F, N = (int(x) for x in z["shape"])
    blocks = F // 3 if F >= 3 else 1
    per = 3 if F >= 3 else F
    b = z["bits"].astype(int)
    back = {"i": np.repeat(np.arange(n), F).astype(float),
            "t": np.tile(np.repeat(np.arange(blocks), per), n).astype(float),
            "j": np.tile(np.arange(per), n * blocks).astype(float),
            "p_dir": z["p_dir_count"] / N, "p_nd": z["p_nd_count"] / N,
            "d": np.where(b & 1, 1.0, -1.0), "ci_lo": np.where((b >> 1) & 1, 1.0, -1.0),
            "ci_hi": np.where((b >> 2) & 1, -1.0, 1.0), "covered": ((b >> 3) & 1).astype(float)}
    for arm in ("cam", "x"):
        gm = z[f"{arm}_gmax_flip_num"].astype(int)
        back[f"{arm}_flip1"] = (gm != NO_FLIP).astype(float)
        back[f"{arm}_g1"] = gm / scale
        for k in (2, 3, 4):
            back[f"{arm}_flip{k}"] = np.zeros(len(gm))
            back[f"{arm}_g{k}"] = np.zeros(len(gm))
    return back
