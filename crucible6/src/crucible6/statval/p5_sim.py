"""WS-STAT round 5 (docs/STAT_PHASE3_R5.md section 4): the final contrast rule (D6-108 + D6-109) end to end at S = 6.
Round 4's data model and seed-level rule (p4_rule); each row stores, per arm and claim checkpoint, the mean gain and
the one-sided sign-flip pass, so that the d3 floor is applied afterwards with m*(type, S 6); and each arm's per-seed
AUC spread (D6-109 item 3). EVALUATOR-SIDE, DEVELOPMENT DATA.

    python -m crucible6.statval.p5_sim run --out DIR --bank-dir DIR [--cells name ...] [--ext]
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
from .p4_sim import OTHER, TYPES, Arm, Cell, _fam, feasible, truth_auc

S6 = 6
CHUNK = 500
LABEL = "crucible6/statval/p5/v1"


def cells() -> list:
    inf, k4 = math.inf, 4.0
    P2, P1, F0 = Arm("P2", k4), Arm("P1", k4), Arm("F0", k4)
    fh = Arm("P2", k4, 0.05, 4.0)
    u2, u8 = Arm("P2", 2.0), Arm("P2", 8.0)
    c = lambda *a, **k: Cell(*a, S=S6, **k)                                   # noqa: E731
    out = [c("intake/a3", "intake", P2, _fam(P2), 4000, bar="directional"),
           c("intake/a4", "intake", fh, _fam(fh), 4000, bar="directional"),
           c("intake/a5", "intake", fh, _fam(P2), 4000, bar="directional"),
           c("intake/a5x", "intake", P2, _fam(fh), 4000, bar="directional"),
           c("intake/a6", "intake", F0, _fam(F0), 4000, bar="directional"),
           c("intake/a9", "intake", u2, _fam(u8), 4000, bar="directional"),
           c("intake/a10", "intake", u8, _fam(u2), 4000, bar="directional"),
           c("f2/a3", "f2", P2, _fam(P2), 4000, bar="directional"),
           c("f2/a4", "f2", fh, _fam(fh), 4000, bar="directional"),
           c("f2/a9", "f2", u2, _fam(u8), 4000, bar="directional")]
    for d in (0.05, 0.10, 0.15, 0.20):
        out.append(c(f"intake/L3-{d:.2f}", "intake", Arm(f"L3:{d}", k4), (F0,), 4000, part="c", bar="nd", late=True))
    out.append(c("intake/L2-0.10", "intake", Arm("L2:0.1", k4), (F0,), 4000, part="c", bar="nd", late=True))
    for d in (0.05, 0.10, 0.20):
        out.append(c(f"intake/P1L3-{d:.2f}", "intake", Arm(f"P1+L3:{d}", k4), (P1,), 4000, part="c", bar="nd",
                     late=True))
    out += [c("intake/a7", "intake", Arm("P2+C:0.05", k4), _fam(P2), 4000, part="c", bar="nd"),
            c("intake/a7u", "intake", Arm("P2+C:0.05", 2.0), _fam(u8), 4000, part="c", bar="nd"),
            c("intake/a8", "intake", Arm("P2+C:0.05", inf), _fam(Arm("P2", inf)), 4000, part="c", bar="nd"),
            c("f2/a7", "f2", Arm("P2+C:0.05", k4), _fam(P2), 4000, part="c", bar="nd")]
    for scope in ("intake", "f2"):
        for d in (0.10, 0.20):
            out.append(c(f"{scope}/C{d:.2f}", scope, Arm(f"C:{d}", k4), _fam(F0), 2000, part="power"))
            out.append(c(f"{scope}/P1C{d:.2f}", scope, Arm(f"P1+C:{d}", k4), _fam(P1), 2000, part="power"))
    return out


def cell_by_name(name: str) -> Cell:
    for x in cells():
        if x.name == name:
            return x
    raise KeyError(name)


def extension(cell: Cell) -> Cell:
    return dataclasses.replace(cell, name=cell.name + "+ext", n=12000)


def _arm_fields(sv: dict, pre: str) -> dict:
    out = {f"{pre}_sd": float(np.std(sv["auc"], ddof=1))}
    for k in range(1, 5):
        g = sv[f"k{k}"]
        out[f"{pre}_g{k}"] = float(g.mean())
        out[f"{pre}_flip{k}"] = float(R4.p_signflip(g) < R4.ALPHA)
    return out


def family_rows(b, cam: Arm, comps: tuple, S: int, W: int, E: int, rng) -> list:
    idx = np.asarray(rng.choice(b.N, W, replace=True), np.int64)
    sv_cam = R4.seed_values(P.arm_levels(b, cam, idx, S, E, rng))
    cam_f = _arm_fields(sv_cam, "cam")
    rows = []
    for j, a in enumerate(comps):
        sv_x = R4.seed_values(P.arm_levels(b, a, idx, S, E, rng))
        st = R4.contrast(sv_cam, sv_x, with_ci=True)
        st.update(cam_f)
        st.update(_arm_fields(sv_x, "x"))
        tr = truth_auc(cam, a)
        st.update({"truth_auc": tr, "covered": float(st["ci_lo"] <= tr <= st["ci_hi"]), "j": j})
        rows.append(st)
    return rows


def experiment(banks: dict, cell: Cell, i: int, ext: bool = False) -> list:
    from .models import rng_for
    tag = cell.name.replace("+ext", "")
    rng = rng_for(f"{LABEL}/{'ext/' if ext else ''}S{cell.S}/{tag}/{i}")
    types = OTHER if cell.type == "f2" else (cell.type,)
    rows = []
    for ti, t in enumerate(types):
        for r in family_rows(banks[t], cell.cam, cell.competitors, cell.S, cell.W, cell.E, rng):
            r.update({"i": i, "t": ti})
            rows.append(r)
    return rows


def run_cell(out: Path, banks: dict, cell: Cell, ext: bool = False, log=print) -> int:
    ok, why = feasible(banks, cell)
    d = out / "cells" / cell.name.replace("/", "__")
    d.mkdir(parents=True, exist_ok=True)
    (d / "cell.json").write_text(json.dumps({"cell": cell.spec(), "feasible": ok, "reason": why, "extension": ext},
                                            indent=1))
    if not ok:
        log(f"[p5 {cell.name}] INFEASIBLE: {why}")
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
        log(f"[p5 {cell.name} chunk {ch}] cpu {meta['cpu_s']:.0f}s")
    return done


def main():
    ap = argparse.ArgumentParser(prog="crucible6.statval.p5_sim")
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
        run_cell(Path(a.out), banks, extension(c) if a.ext else c, ext=a.ext, log=log)


if __name__ == "__main__":
    main()
