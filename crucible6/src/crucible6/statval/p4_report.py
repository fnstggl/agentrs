"""WS-STAT round 4 report (docs/STAT_PHASE3_R4.md sections 3, 4, 4a): verdicts recomputed per floor reading from the
stored per-contrast statistics; classification with the pre-declared tolerance; the >5.5% flags; CI coverage; the
(d) floor selection; the seed-count table; F2 under Holm over 12; CPU; compact evidence. EVALUATOR-SIDE.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from . import p4_rule as R4
from . import p4_sim as SIM
from .report import _cp, _rate

BAR, TOL_HI, FLAG = 0.05, 0.06, 0.055
DIRECTIONAL = ("FASTER", "SLOWER", "FASTER_WITHIN", "SLOWER_WITHIN")
EQUIV = ("NO_DIFFERENT", "FASTER_WITHIN", "SLOWER_WITHIN")
READINGS = ("none", "d3", "seed")
STAT_KEYS = ("p_dir", "p_nd", "d", "ci_lo", "ci_hi")


def classify(r: dict) -> str:
    if not r or not r.get("n"):
        return "NOT_RUN"
    lo, hi = r["ci95"]
    return "VIOLATED" if lo > BAR else ("HOLDS" if hi <= TOL_HI else "UNRESOLVED")


def load(out: Path, name: str):
    d = out / "cells" / name.replace("/", "__")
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
    order = np.lexsort((cols["j"], cols["t"], cols["i"]))
    return spec, {k: v[order] for k, v in cols.items()}, cpu


def verdicts(cols: dict, reading: str, holm_over: str = "type", p_nd_key: str = "p_nd") -> np.ndarray:
    """[n, F] verdicts (F = contrasts per experiment). holm_over: "type" (per type family of 3) or "all" (every
    contrast of the experiment: F2 under Holm over 12)."""
    ii, tt, jj = (cols[k].astype(int) for k in ("i", "t", "j"))
    F = len(ii) // (ii.max() + 1)
    n = len(ii) // F
    out = np.empty((n, F), object)
    for e in range(n):
        rows = range(e * F, e * F + F)
        groups = {}
        for r in rows:
            groups.setdefault(tt[r] if holm_over == "type" else 0, []).append(r)
        for g in groups.values():
            stats = {r: {**{k: float(cols[k][r]) for k in STAT_KEYS}, "p_nd": float(cols[p_nd_key][r])} for r in g}
            if reading == "none":
                learn = {r: (True, True) for r in g}
            else:
                learn = {r: (bool(cols[f"cam_learns_{reading}"][r]), bool(cols[f"x_learns_{reading}"][r])) for r in g}
            dec = R4.decide(stats, learn)
            for r in g:
                out[e, r - e * F] = dec[r]
    return out


def rates(v: np.ndarray) -> dict:
    """Per family (any contrast of the experiment, per type block) and for x0 (the first contrast)."""
    isdir, iseq = np.isin(v, DIRECTIONAL), np.isin(v, EQUIV)
    return {"directional_family": _rate(isdir.any(1)), "equivalence_family": _rate(iseq.any(1)),
            "directional_x0": _rate(isdir[:, 0]), "equivalence_x0": _rate(iseq[:, 0]),
            "faster_x0": _rate(np.isin(v[:, 0], ("FASTER", "FASTER_WITHIN"))),
            "slower_x0": _rate(np.isin(v[:, 0], ("SLOWER", "SLOWER_WITHIN"))),
            "not_answered_x0": _rate(v[:, 0] == "NOT_ANSWERED"), "inconclusive_x0": _rate(v[:, 0] == "INCONCLUSIVE"),
            "verdicts_x0": {k: int(np.sum(v[:, 0] == k)) for k in ("NOT_ANSWERED", "FASTER", "SLOWER", "FASTER_WITHIN",
                                                                    "SLOWER_WITHIN", "NO_DIFFERENT", "INCONCLUSIVE")}}


def summarise(spec: dict, cols: dict) -> dict:
    cell = spec["cell"]
    res = {"cell": cell, "n": int(cols["i"].max()) + 1, "readings": {}}
    x0 = (cols["j"] == 0) & (cols["t"] == 0)
    res["miscoverage_x0"] = _rate(cols["covered"][x0] == 0)
    res["ci_half_width_x0"] = float(np.mean((cols["ci_hi"][x0] - cols["ci_lo"][x0]) / 2))
    res["truth_auc_x0"] = float(cols["truth_auc"][x0][0])
    res["ci_condition_binding_x0"] = int(np.sum((cols["p_dir"][x0] < 0.05) & ((cols["d"][x0] > 0) & (cols["ci_lo"][x0] <= 0)
                                                                               | (cols["d"][x0] < 0) & (cols["ci_hi"][x0] >= 0))))
    for rd in READINGS:
        res["readings"][rd] = rates(verdicts(cols, rd))
        res["readings"][rd]["welch_comparator_equivalence_x0"] = rates(verdicts(cols, rd, p_nd_key="welch_p_nd"))[
            "equivalence_x0"]
    if cell["type"] == "f2":
        for rd in READINGS:
            res["readings"][rd]["holm12"] = rates_f2(verdicts(cols, rd, holm_over="all"))
            res["readings"][rd]["holm3_per_type"] = rates_f2(verdicts(cols, rd, holm_over="type"))
        res["holm12_attainable"] = bool(2 / _ncomb(cell["S"]) <= 0.05 / 12)
    # classification
    cls = {}
    if cell["bar"] == "directional":
        cls["directional_family_none"] = classify(res["readings"]["none"]["directional_family"])
    if cell["bar"] == "nd":
        for rd in READINGS:
            cls[f"false_nd_x0_{rd}"] = classify(res["readings"][rd]["equivalence_x0"])
            cls[f"false_nd_family_{rd}"] = classify(res["readings"][rd]["equivalence_family"])
    if cell["part"] in ("a", "c", "e-size"):
        cls["miscoverage_x0"] = classify(res["miscoverage_x0"])
    res["classes"] = cls
    return res


def rates_f2(v: np.ndarray) -> dict:
    isdir = np.isin(v, DIRECTIONAL)
    return {"directional_any_of_12": _rate(isdir.any(1)), "faster_per_contrast_mean": float(
        np.isin(v, ("FASTER", "FASTER_WITHIN")).mean()), "faster_x0": _rate(np.isin(v[:, 0], ("FASTER", "FASTER_WITHIN")))}


def _ncomb(S: int) -> int:
    import math
    return math.comb(2 * S, S)


def flags(cells: dict) -> list:
    """Amendment 4a: every classified quantity whose POINT estimate exceeds 5.5%, whatever its class."""
    out = []
    for name, s in cells.items():
        if "classes" not in s:
            continue
        for q in s["classes"]:
            src = s
            if "extension" in s and s.get("classes_n_base", {}).get(q) == "UNRESOLVED":
                src = s["extension"]                      # an extended quantity is reported on its extension
            r = quantity(src, q)
            if r["rate"] > FLAG:
                out.append({"cell": name, "quantity": q, "rate": r["rate"], "ci95": r["ci95"], "n": r["n"],
                            "class": s["classes"][q], "on_extension": src is not s})
    return out


def quantity(s: dict, q: str) -> dict:
    if q == "miscoverage_x0":
        return s["miscoverage_x0"]
    if q == "directional_family_none":
        return s["readings"]["none"]["directional_family"]
    kind, rd = q.rsplit("_", 1)
    return s["readings"][rd]["equivalence_x0" if "x0" in kind else "equivalence_family"]


def floor_selection(cells: dict) -> dict:
    """The lead's criterion (pre-declared, section 3 (d)), applied mechanically."""
    late = [k for k, s in cells.items() if s.get("cell", {}).get("late")]
    res = {"late_cells": late, "definitions": {}}
    for rd in ("d3", "seed"):
        fails = []
        for k in late:
            r = cells[k]["readings"][rd]["equivalence_x0"]
            if r["rate"] > 0.05 or classify(r) == "VIOLATED":
                fails.append({"cell": k, "rate": r["rate"], "ci95": r["ci95"]})
        p2 = cells.get("intake/d-C0.10", {}).get("readings", {}).get(rd, {}).get("faster_x0")
        p4 = cells.get("intake/d-C0.20", {}).get("readings", {}).get(rd, {}).get("faster_x0")
        res["definitions"][rd] = {"passes": not fails and bool(late), "fails": fails, "faster_2x": p2, "faster_4x": p4}
    ok = [rd for rd in ("d3", "seed") if res["definitions"][rd]["passes"]]
    if not ok:
        res["selected"] = None
        res["reason"] = "neither definition passes the false NO DIFFERENT criterion: no selection (the lead decides)"
    elif len(ok) == 1:
        res["selected"], res["reason"] = ok[0], "the only definition that passes"
    else:
        key = lambda rd: (res["definitions"][rd]["faster_2x"]["rate"], res["definitions"][rd]["faster_4x"]["rate"],  # noqa
                          1 if rd == "seed" else 0)
        res["selected"] = max(ok, key=key)
        res["reason"] = "both pass; higher P(FASTER) vs a non-learner at 2x (tie-break 4x, then seed)"
    return res


def seed_table(cells: dict) -> dict:
    """(e): size and power of the redesigned rule by S, F1 (intake); S 5 rows are the (a) and power cells."""
    rows = {}
    m = {5: {"a3": "intake/a3", "a4": "intake/a4", "a9": "intake/a9", "C0.10": "intake/d-C0.10",
             "C0.20": "intake/d-C0.20", "P1C0.10": "intake/pw-P1C0.10-k4", "P1C0.20": "intake/pw-P1C0.20-k4"}}
    for S in (6, 8):
        m[S] = {k: f"intake/{k}-S{S}" for k in ("a3", "a4", "a9", "C0.10", "C0.20", "P1C0.10", "P1C0.20")}
    for S, mm in m.items():
        row = {}
        for k, name in mm.items():
            s = cells.get(name)
            if not s or "readings" not in s:
                continue
            if k.startswith("a"):
                row[f"size_{k}"] = {rd: s["readings"][rd]["directional_family"] for rd in READINGS}
            else:
                row[f"power_{k}"] = {rd: s["readings"][rd]["faster_x0"] for rd in READINGS}
        f2 = {}
        for nm in ("null", "C0.10", "C0.20"):
            s = cells.get(f"f2/{nm}-S{S}")
            if s and "readings" in s:
                f2[nm] = {rd: {"holm12": s["readings"][rd]["holm12"], "holm3": s["readings"][rd]["holm3_per_type"]}
                          for rd in READINGS}
                f2["holm12_attainable"] = s["holm12_attainable"]
        row["f2"] = f2
        row["min_p_two_sided"] = 2 / _ncomb(S)
        rows[S] = row
    return rows


DIAG_TESTS = ("d6108", "studentized_perm", "welch")


def _subset(cols: dict, n: int) -> dict:
    m = cols["i"] < n
    return {k: v[m] for k, v in cols.items()}


def diag_decisions(cols: dict, dg: dict, test: str, reading: str) -> np.ndarray:
    """POST-HOC: [n, F] verdicts with the directional p of `test` (Holm per type family; direction from d; the
    floor from the stored learns flags). d6108 is the pre-specified rule recomputed on the same subset."""
    if test == "d6108":
        return verdicts(cols, reading)
    key = {"studentized_perm": "p_stud", "welch": "p_welch"}[test]
    ii, tt = cols["i"].astype(int), cols["t"].astype(int)
    F = len(ii) // (ii.max() + 1)
    n = len(ii) // F
    out = np.empty((n, F), object)
    for e in range(n):
        groups = {}
        for r in range(e * F, e * F + F):
            groups.setdefault(tt[r], []).append(r)
        for g in groups.values():
            stats = {r: {"p_dir": float(dg[key][r]), "p_nd": 1.0, "d": float(cols["d"][r])} for r in g}
            learn = ({r: (True, True) for r in g} if reading == "none" else
                     {r: (bool(cols[f"cam_learns_{reading}"][r]), bool(cols[f"x_learns_{reading}"][r])) for r in g})
            dec = R4.decide(stats, learn)
            for r in g:
                out[e, r - e * F] = dec[r]
    return out


def diag_summary(out: Path) -> dict:
    res = {"label": "POST-HOC DIAGNOSTIC (lead-approved; outside the pre-specification; validates nothing)",
           "cells": {}, "cpu_s": 0.0}
    for f in sorted((out / "diag").glob("*.npz")):
        name = f.stem.replace("__", "/")
        spec, cols, _ = load(out, name)
        z = np.load(f)
        res["cpu_s"] += json.loads(str(z["meta"]))["cpu_s"]
        dg = {k: z[k] for k in z.files if k != "meta"}
        o = np.lexsort((dg["j"], dg["t"], dg["i"]))
        dg = {k: v[o] for k, v in dg.items()}
        n = int(dg["i"].max()) + 1
        sub = _subset(cols, n)
        if not np.array_equal(sub["d"], dg["d"]):
            raise RuntimeError(f"{name}: regenerated estimates differ from the stored ones")
        row = {"n": n, "cell": spec["cell"]}
        for test in DIAG_TESTS:
            for rd in ("none", "d3"):
                v = diag_decisions(sub, dg, test, rd)
                isdir = np.isin(v, DIRECTIONAL)
                row[f"{test}|{rd}"] = {"directional_family": _rate(isdir.any(1)), "directional_x0": _rate(isdir[:, 0]),
                                       "faster_x0": _rate(np.isin(v[:, 0], ("FASTER", "FASTER_WITHIN"))),
                                       "slower_x0": _rate(np.isin(v[:, 0], ("SLOWER", "SLOWER_WITHIN")))}
        res["cells"][name] = row
    return res


def report(out: Path, evidence=None, dev_cpu_h: float = 0.3) -> dict:
    res = {"schema": "statval-p4-report/v1", "development": True, "cells": {}, "cpu_s": 0.0}
    for c in SIM.cells():
        for name in (c.name, c.name + "+ext"):
            spec, cols, cpu = load(out, name)
            res["cpu_s"] += cpu
            if cols is None:
                if name == c.name:
                    res["cells"][name] = {"state": "not run" if spec is None else "infeasible or empty"}
                continue
            s = summarise(spec, cols)
            if name.endswith("+ext"):
                base = res["cells"][c.name]
                base["extension"] = s
                base["classes_n_base"] = base["classes"]
                base["classes"] = {**base["classes"], **{k: v for k, v in s["classes"].items()
                                                         if base["classes_n_base"].get(k) == "UNRESOLVED"}}
            else:
                res["cells"][name] = s
    classified = {k: v for k, v in res["cells"].items() if v.get("classes")}
    bad = {k: {q: c for q, c in v["classes"].items() if c != "HOLDS"} for k, v in classified.items()}
    bad = {k: v for k, v in bad.items() if v}
    res["overall"] = {"classified_cells": len(classified), "not_holding": bad,
                      "needs_extension": sorted(k for k, v in bad.items() if "UNRESOLVED" in v.values()
                                                and "extension" not in res["cells"][k])}
    res["flags_point_above_5.5"] = flags(res["cells"])
    res["floor_selection"] = floor_selection(res["cells"])
    res["seed_table"] = seed_table(res["cells"])
    diag_cpu = 0.0
    if (out / "diag").exists():
        res["post_hoc_diagnostic"] = diag_summary(out)
        diag_cpu = res["post_hoc_diagnostic"].pop("cpu_s") / 3600
    res["cpu"] = {"runs_cpu_h": res.pop("cpu_s") / 3600, "post_hoc_diagnostic_cpu_h": diag_cpu,
                  "tests_dev_cpu_h": dev_cpu_h}
    res["cpu"]["total_cpu_h"] = res["cpu"]["runs_cpu_h"] + diag_cpu + dev_cpu_h
    rp = out / "report"
    rp.mkdir(parents=True, exist_ok=True)
    (rp / "p4_results.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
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


BITS = ("cam_learns_d3", "cam_learns_seed", "x_learns_d3", "x_learns_seed", "covered")


def expand(z: dict) -> dict:
    """compact -> the fields `verdicts` reads (signs stand in for d and the CI bounds)."""
    n, F, N = (int(x) for x in z["shape"])
    per = F // 3 if F > 3 else 1                      # F2 experiments: 4 types x 3 contrasts
    i = np.repeat(np.arange(n), F).astype(float)
    t = np.tile(np.repeat(np.arange(F // 3 if F >= 3 else 1), 3 if F >= 3 else F), n).astype(float)
    j = np.tile(np.arange(3 if F >= 3 else F), n * (F // 3 if F >= 3 else 1)).astype(float)
    del per
    b = z["bits"].astype(int)
    back = {"i": i, "t": t, "j": j, "p_dir": z["p_dir_count"] / N, "p_nd": z["p_nd_count"] / N,
            "d": np.where((b >> 5) & 1, 1.0, -1.0), "ci_lo": np.where((b >> 6) & 1, 1.0, -1.0),
            "ci_hi": np.where((b >> 7) & 1, -1.0, 1.0)}
    if "welch_p_nd" in z:
        back["welch_p_nd"] = z["welch_p_nd"].astype(float)
    for k, name in enumerate(BITS):
        back[name] = ((b >> k) & 1).astype(float)
    return back


def export_evidence(out: Path, dest: Path) -> dict:
    """Per cell: i, t, j; p-values as counts over |PI| (int16/int32); d, CI as float32; the flags (learns per floor,
    covered) as bits; the Welch comparator p_nd as float32. Checks that the records reproduce every verdict."""
    dest.mkdir(parents=True, exist_ok=True)
    arrays, specs = {}, {}
    for c in SIM.cells():
        N = _ncomb(c.S)
        for name in (c.name, c.name + "+ext"):
            spec, cols, _ = load(out, name)
            if cols is None:
                continue
            specs[name] = spec
            # rows are in (i, t, j) order with a fixed number per experiment: i, t and j are implicit.
            F = len(cols["i"]) // (int(cols["i"].max()) + 1)
            bits = np.zeros(len(cols["i"]), np.uint8)
            for b, k in enumerate(BITS):
                bits |= (cols[k] > 0).astype(np.uint8) << b
            bits |= (cols["d"] > 0).astype(np.uint8) << 5
            bits |= (cols["ci_lo"] > 0).astype(np.uint8) << 6
            bits |= (cols["ci_hi"] < 0).astype(np.uint8) << 7
            # p counts: lossless at the decision threshold (a count >= cap means p >= cap / N > 0.05)
            cap, dt = (255, np.uint8) if N <= 924 else (65535, np.uint16)
            z = {"p_dir_count": np.minimum(np.rint(cols["p_dir"] * N), cap).astype(dt),
                 "p_nd_count": np.minimum(np.rint(cols["p_nd"] * N), cap).astype(dt),
                 "bits": bits,
                 "shape": np.asarray([int(cols["i"].max()) + 1, F, N], np.int32)}
            if c.part == "c":                             # the Welch TOST comparator matters only for (c)
                z["welch_p_nd"] = cols["welch_p_nd"].astype(np.float16)
            back = expand(z)
            for rd in READINGS:
                for key in ("p_nd", "welch_p_nd") if c.part == "c" else ("p_nd",):
                    if not np.array_equal(verdicts(cols, rd, p_nd_key=key), verdicts(back, rd, p_nd_key=key)):
                        raise RuntimeError(f"compact records do not reproduce {name} ({rd}, {key})")
            for k, v in z.items():
                arrays[f"{name}|{k}"] = v
    _zip(dest / "records_p4.npz", arrays)
    (dest / "cells.json").write_text(json.dumps(specs, indent=1, sort_keys=True, default=str))
    full = json.loads((out / "report" / "p4_results.json").read_text())      # the same content, minified
    (dest / "p4_results.json").write_text(json.dumps(full, sort_keys=True, separators=(",", ":"), default=str))
    files = ["records_p4.npz", "cells.json", "p4_results.json"]
    sums = {f: hashlib.sha256((dest / f).read_bytes()).hexdigest() for f in sorted(files)}
    (dest / "SHA256SUMS").write_text("".join(f"{h}  {f}\n" for f, h in sums.items()))
    return {"files": sums, "bytes": sum((dest / f).stat().st_size for f in files)}
