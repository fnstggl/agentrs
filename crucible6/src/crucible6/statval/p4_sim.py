"""WS-STAT round 4 (docs/STAT_PHASE3_R4.md): cells, experiments and runs for the validation of the D6-108 seed-level
rule. The data model is round 3's (p3_contrast.arm_levels) with S as a parameter and fresh labels. EVALUATOR-SIDE,
DEVELOPMENT DATA.

    python -m crucible6.statval.p4_sim run --out DIR --bank-dir DIR [--cells name ...] [--ext]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import p3_contrast as P
from . import p4_rule as R4

Arm = P.Arm
TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
OTHER = TYPES[1:]
CHUNK = 500


@dataclasses.dataclass(frozen=True)
class Cell:
    name: str                       # unique (includes type and S where needed)
    type: str                       # a type, or "f2" (the four other types, CAM vs 3 competitors each)
    cam: Arm
    competitors: tuple
    n: int
    S: int = 5
    W: int = 64
    E: int = 4
    part: str = "a"                 # a | c | power | e-size | e-power | f2
    bar: str = ""                   # directional | nd | ""
    late: bool = False              # a late-learning cell of (c) (the (d) criterion)

    def spec(self) -> dict:
        return json.loads(json.dumps(dataclasses.asdict(self), default=str).replace("Infinity", '"inf"'))


def _fam(a: Arm, k: int = 3) -> tuple:
    return (a,) * k


def cells() -> list:
    inf = math.inf
    k4 = 4.0
    P2, P1, F0 = Arm("P2", k4), Arm("P1", k4), Arm("F0", k4)
    fh = Arm("P2", k4, 0.05, 4.0)
    out = []
    # (a) size and robustness, S 5, n 4,000
    out += [Cell("intake/a1", "intake", Arm("P1", inf), _fam(Arm("P1", inf)), 4000, bar="directional"),
            Cell("intake/a2", "intake", P1, _fam(P1), 4000, bar="directional"),
            Cell("intake/a5", "intake", fh, _fam(P2), 4000, bar="directional"),
            Cell("intake/a5x", "intake", P2, _fam(fh), 4000, bar="directional"),
            Cell("intake/a10", "intake", Arm("P2", 8.0), _fam(Arm("P2", 2.0)), 4000, bar="directional")]
    for t in TYPES:
        out += [Cell(f"{t}/a3", t, P2, _fam(P2), 4000, bar="directional"),
                Cell(f"{t}/a4", t, fh, _fam(fh), 4000, bar="directional"),
                Cell(f"{t}/a6", t, F0, _fam(F0), 4000, bar="directional"),
                Cell(f"{t}/a9", t, Arm("P2", 2.0), _fam(Arm("P2", 8.0)), 4000, bar="directional")]
    # (c) equivalence: late-learning pairs and margin-boundary families
    for d in (0.05, 0.10, 0.15, 0.20):
        out.append(Cell(f"intake/L3-{d:.2f}", "intake", Arm(f"L3:{d}", k4), (F0,), 4000, part="c", bar="nd",
                        late=True))
    out.append(Cell("intake/L2-0.10", "intake", Arm("L2:0.1", k4), (F0,), 4000, part="c", bar="nd", late=True))
    for d in (0.05, 0.10, 0.20):
        out.append(Cell(f"intake/P1L3-{d:.2f}", "intake", Arm(f"P1+L3:{d}", k4), (P1,), 4000, part="c", bar="nd",
                        late=True))
    for t in TYPES:
        out.append(Cell(f"{t}/a7", t, Arm("P2+C:0.05", k4), _fam(P2), 4000, part="c", bar="nd"))
    out += [Cell("intake/a8", "intake", Arm("P2+C:0.05", inf), _fam(Arm("P2", inf)), 4000, part="c", bar="nd"),
            Cell("intake/a7u", "intake", Arm("P2+C:0.05", 2.0), _fam(Arm("P2", 8.0)), 4000, part="c", bar="nd")]
    # power cells (S 5); d-C0.10 / d-C0.20 decide (d)
    for kap, kt in ((inf, "kinf"), (k4, "k4")):
        for d in (0.10, 0.20):
            nm = f"intake/d-C{d:.2f}" if kt == "k4" else f"intake/pw-C{d:.2f}-{kt}"
            out.append(Cell(nm, "intake", Arm(f"C:{d}", kap), _fam(Arm("F0", kap)), 2000 if kt == "k4" else 1000,
                            part="power"))
            out.append(Cell(f"intake/pw-P1C{d:.2f}-{kt}", "intake", Arm(f"P1+C:{d}", kap), _fam(Arm("P1", kap)),
                            1000, part="power"))
    for t in OTHER:
        for d in (0.10, 0.20):
            out.append(Cell(f"{t}/pw-C{d:.2f}-k4", t, Arm(f"C:{d}", k4), _fam(F0), 1000, part="power"))
    # (e) seed-count sensitivity
    for S in (6, 8):
        for nm, cam, x in (("a3", P2, P2), ("a4", fh, fh), ("a9", Arm("P2", 2.0), Arm("P2", 8.0))):
            out.append(Cell(f"intake/{nm}-S{S}", "intake", cam, _fam(x), 6000, S=S, part="e-size", bar="directional"))
        for d in (0.10, 0.20):
            out.append(Cell(f"intake/C{d:.2f}-S{S}", "intake", Arm(f"C:{d}", k4), _fam(F0), 1000, S=S,
                            part="e-power"))
            out.append(Cell(f"intake/P1C{d:.2f}-S{S}", "intake", Arm(f"P1+C:{d}", k4), _fam(P1), 1000, S=S,
                            part="e-power"))
    for S in (5, 6, 8):
        out += [Cell(f"f2/null-S{S}", "f2", P2, _fam(P2), 1000, S=S, part="f2"),
                Cell(f"f2/C0.10-S{S}", "f2", Arm("C:0.1", k4), _fam(F0), 1000, S=S, part="f2"),
                Cell(f"f2/C0.20-S{S}", "f2", Arm("C:0.2", k4), _fam(F0), 1000, S=S, part="f2")]
    return out


def cell_by_name(name: str) -> Cell:
    for c in cells():
        if c.name == name:
            return c
    raise KeyError(name)


def extension(cell: Cell) -> Cell:
    return dataclasses.replace(cell, name=cell.name + "+ext", n=12000)


def truth_auc(cam: Arm, x: Arm) -> float:
    return float(np.dot(P.LAMBDA, P.profile(cam.profile) - P.profile(x.profile)))


def welch_tost(a: np.ndarray, b: np.ndarray, delta: float = R4.DELTA) -> float:
    """Comparator only: Welch two one-sided t-tests at +-delta on the seed values."""
    from scipy import stats
    S1, S2 = len(a), len(b)
    va, vb = a.var(ddof=1) / S1, b.var(ddof=1) / S2
    d = a.mean() - b.mean()
    se = math.sqrt(va + vb)
    if se == 0:
        return 0.0 if abs(d) < delta else 1.0
    df = (va + vb) ** 2 / max(va ** 2 / (S1 - 1) + vb ** 2 / (S2 - 1), 1e-300)
    return float(max(stats.t.cdf((d - delta) / se, df), stats.t.sf((d + delta) / se, df)))


def family_rows(b, t: str, cam: Arm, comps: tuple, S: int, W: int, E: int, rng) -> list:
    """One family on one type: worlds shared by every arm; rows per contrast j (numeric fields only)."""
    idx = np.asarray(rng.choice(b.N, W, replace=True), np.int64)
    sv_cam = R4.seed_values(P.arm_levels(b, cam, idx, S, E, rng))
    ms = R4.M_STAR_D3[t]
    l_cam = {f: R4.learns(sv_cam, f, ms) for f in ("d3", "seed")}
    rows = []
    for j, a in enumerate(comps):
        sv_x = R4.seed_values(P.arm_levels(b, a, idx, S, E, rng))
        st = R4.contrast(sv_cam, sv_x, with_ci=True)
        st["welch_p_nd"] = max(welch_tost(sv_cam[q], sv_x[q]) for q in R4.QUANT)
        for f in ("d3", "seed"):
            st[f"cam_learns_{f}"] = float(l_cam[f])
            st[f"x_learns_{f}"] = float(R4.learns(sv_x, f, ms))
        truth = truth_auc(cam, a)
        st["truth_auc"] = truth
        st["covered"] = float(st["ci_lo"] <= truth <= st["ci_hi"])
        st["j"] = j
        rows.append(st)
    return rows


def experiment(banks: dict, cell: Cell, i: int, ext: bool = False) -> list:
    from .models import rng_for
    tag = cell.name.replace("+ext", "")
    rng = rng_for(f"crucible6/statval/p4/v1/{'ext/' if ext else ''}S{cell.S}/{tag}/{i}")
    rows = []
    types = OTHER if cell.type == "f2" else (cell.type,)
    for ti, t in enumerate(types):
        for r in family_rows(banks[t], t, cell.cam, cell.competitors, cell.S, cell.W, cell.E, rng):
            r.update({"i": i, "t": ti})
            rows.append(r)
    return rows


def feasible(banks: dict, cell: Cell) -> tuple:
    types = OTHER if cell.type == "f2" else (cell.type,)
    for t in types:
        for a in (cell.cam,) + tuple(cell.competitors):
            x = P.competences(banks[t], a)
            if np.any(x < 0) or np.any(x > 1):
                return False, f"{t}: profile {a.profile} needs competence {x.round(3).tolist()} outside [0, 1]"
    return True, ""


def run_cell(out: Path, banks: dict, cell: Cell, ext: bool = False, log=print) -> int:
    ok, why = feasible(banks, cell)
    d = out / "cells" / cell.name.replace("/", "__")
    d.mkdir(parents=True, exist_ok=True)
    (d / "cell.json").write_text(json.dumps({"cell": cell.spec(), "feasible": ok, "reason": why, "extension": ext},
                                            indent=1))
    if not ok:
        log(f"[p4 {cell.name}] INFEASIBLE: {why}")
        return 0
    done = 0
    for ch in range(math.ceil(cell.n / CHUNK)):
        dest = d / f"chunk_{ch:03d}.npz"
        if dest.exists():
            continue
        t0, c0 = time.time(), time.process_time()
        rows = [r for i in range(ch * CHUNK, min((ch + 1) * CHUNK, cell.n)) for r in experiment(banks, cell, i, ext)]
        keys = sorted({k for r in rows for k in r})
        meta = {"cpu_s": time.process_time() - c0, "wall_s": time.time() - t0,
                "code_commit": os.environ.get("STATVAL_CODE_COMMIT", "unrecorded"),
                "affinity": sorted(os.sched_getaffinity(0))}
        tmp = dest.with_name(dest.name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, meta=np.asarray(json.dumps(meta)),
                                **{k: np.asarray([r[k] for r in rows], np.float64) for k in keys})
        os.replace(tmp, dest)
        done += 1
        log(f"[p4 {cell.name} chunk {ch}] cpu {meta['cpu_s']:.0f}s")
    return done


def main():
    ap = argparse.ArgumentParser(prog="crucible6.statval.p4_sim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--bank-dir", required=True)
    r.add_argument("--cells", nargs="*", default=None)
    r.add_argument("--ext", action="store_true")
    a = ap.parse_args()
    from .a2_eval import A2Bank
    banks = {t: A2Bank(Path(a.bank_dir) / f"bank_{t}.npz") for t in TYPES}
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)        # noqa: E731
    sel = set(a.cells) if a.cells else None
    for c in cells():
        if sel is not None and c.name not in sel:
            continue
        if a.ext:
            c = extension(c)
        run_cell(Path(a.out), banks, c, ext=a.ext, log=log)


if __name__ == "__main__":
    main()
