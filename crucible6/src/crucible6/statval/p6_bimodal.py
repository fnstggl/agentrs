"""WS-STAT round 6 (docs/STAT_PHASE3_R6.md): bimodal-seed ("click") disclosure numbers on the Family A v2 banks with
the final registered rule (p3_contrast.evaluate_family, API v3), WS-REV2's click_family_sim.py construction.
EVALUATOR-SIDE, DEVELOPMENT DATA.

    python -m crucible6.statval.p6_bimodal run --out DIR --bank-dir DIR [--cells ...]
    python -m crucible6.statval.p6_bimodal report --out DIR [--evidence DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import p3_contrast as P

PROFILE = np.asarray([0.0, 0.5, 0.8, 1.0, 1.0])
CELLS = {   # name: (cam spec, competitor spec, scale, n)
    "control": (("h",), ("h",), 0.30, 4000),
    "cam_click_q1_3": (("click", 1 / 3, 3.0), ("h",), 0.30, 4000),
    "competitors_click_q1_3": (("h",), ("click", 1 / 3, 3.0), 0.30, 4000),
    "cam_click_q1_4_near_mstar": (("click", 1 / 4, 4.0), ("h",), 0.24, 4000),
}
M_STAR = {"intake": 0.233, "thermal": 0.162, "ignition": 0.165, "mixing": 0.225, "catalysis": 0.216}   # registered
COMPETITORS = ("ppo", "wm_dreamer", "ppo_icm")
DIRECTIONAL = ("FASTER", "SLOWER", "FASTER_WITHIN", "SLOWER_WITHIN")
S, W, E, CHUNK = 6, 64, 4, 500
LABEL = "crucible6/statval/p6/v1"


def competence(b, spec, scale: float, rng) -> tuple:
    o, r = P.bank_means(b)
    x = scale * PROFILE / (o - r)
    c = np.ones(S) if spec[0] == "h" else np.where(rng.random(S) < spec[1], spec[2], 0.0)
    comp = c[:, None] * x[None, :]
    if comp.max() > 1.0:
        raise ValueError(f"competence {comp.max():.3f} > 1")
    return comp, int((c > 0).sum())


def levels(b, comp: np.ndarray, idx: np.ndarray, rng) -> np.ndarray:
    """p3_contrast.arm_levels' generation step with a given per-seed competence matrix [S, 5]."""
    Er, K = b.O2.shape[2], b.R.shape[1]
    aa = np.arange(2)[None, None, None, :]
    y = np.zeros((S, len(idx), 5))
    for k in range(5):
        c = rng.random((S, len(idx), E, 2)) < comp[:, k][:, None, None, None]
        er = rng.integers(0, Er, (S, len(idx), E, 2))
        kr = rng.integers(0, K, (S, len(idx), E))
        o = b.O2[idx[None, :, None, None], aa, er].astype(np.float64)
        r = b.R[idx[None, :, None], kr].astype(np.float64)
        y[..., k] = np.where(c, o, r).mean((2, 3))
    return y


def experiment(b, name: str, i: int) -> dict:
    from .models import rng_for
    cam_spec, x_spec, scale, _ = CELLS[name]
    rng = rng_for(f"{LABEL}/{name}/{i}")
    idx = np.asarray(rng.choice(b.N, W, replace=True), np.int64)
    comp, kc = competence(b, cam_spec, scale, rng)
    y = {"cam": levels(b, comp, idx, rng)}
    kx = []
    for X in COMPETITORS:
        comp, k = competence(b, x_spec, scale, rng)
        y[X] = levels(b, comp, idx, rng)
        kx.append(k)
    res = P.evaluate_family({"intake": y}, M_STAR)
    v = [res[f"intake/cam-vs-{X}"]["verdict"] for X in COMPETITORS]
    return {"i": i, "kc": kc, "kx": kx, "verdicts": v, "family_directional": any(x in DIRECTIONAL for x in v)}


def run(out: Path, b, names, log=print) -> int:
    done = 0
    for name in names:
        n = CELLS[name][3]
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        for ch in range(math.ceil(n / CHUNK)):
            dest = d / f"chunk_{ch:03d}.json"
            if dest.exists():
                continue
            c0 = time.process_time()
            rows = [experiment(b, name, i) for i in range(ch * CHUNK, min((ch + 1) * CHUNK, n))]
            tmp = dest.with_name(dest.name + ".tmp")
            tmp.write_text(json.dumps({"rows": rows, "cpu_s": time.process_time() - c0,
                                       "code_commit": os.environ.get("STATVAL_CODE_COMMIT", "unrecorded"),
                                       "affinity": sorted(os.sched_getaffinity(0))}))
            os.replace(tmp, dest)
            done += 1
            log(f"[p6 {name} chunk {ch}] cpu {time.process_time() - c0:.0f}s")
    return done


def report(out: Path, evidence=None) -> dict:
    from .report import _rate
    res = {"schema": "statval-p6-report/v1", "rule": "p3_contrast.evaluate_family API v3; m* registered",
           "construction": "WS-REV2 click_family_sim.py on the intake bank (STAT_PHASE3_R6 section 2)", "cells": {},
           "cpu_s": 0.0}
    for name in CELLS:
        fs = sorted((out / name).glob("chunk_*.json"))
        if not fs:
            continue
        rows, cpu = [], 0.0
        for f in fs:
            z = json.loads(f.read_text())
            rows += z["rows"]
            cpu += z["cpu_s"]
        res["cpu_s"] += cpu
        fam = [r["family_directional"] for r in rows]
        x0 = {}
        for r in rows:
            x0[r["verdicts"][0]] = x0.get(r["verdicts"][0], 0) + 1
        by = {}
        key = "kc" if CELLS[name][0][0] == "click" else None
        for r in rows:
            if key:
                b = by.setdefault(str(r[key]), [0, 0])
                b[0] += 1
                b[1] += r["family_directional"]
        res["cells"][name] = {"spec": {"cam": CELLS[name][0], "competitors": CELLS[name][1], "scale": CELLS[name][2]},
                              "family_directional": _rate(fam), "x0_verdicts": x0,
                              "by_cam_clicking_seeds": {k: {"families": v[0], "family_directional": v[1]}
                                                        for k, v in sorted(by.items())}}
    res["cpu_h"] = res.pop("cpu_s") / 3600
    (out / "p6_results.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    if evidence:
        dest = Path(evidence)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "p6_results.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
        rec = {name: [[r["i"], r["kc"], *r["kx"], *[P.VERDICTS.index(v) for v in r["verdicts"]]]
                      for f in sorted((out / name).glob("chunk_*.json")) for r in json.loads(f.read_text())["rows"]]
               for name in CELLS if (out / name).exists()}
        (dest / "records_p6.json").write_text(json.dumps({"columns": ["i", "cam_clicking_seeds", "x_clicking_ppo",
                                                                      "x_clicking_wm_dreamer", "x_clicking_ppo_icm",
                                                                      "v_ppo", "v_wm_dreamer", "v_ppo_icm"],
                                                          "verdict_codes": list(P.VERDICTS), "cells": rec},
                                                         separators=(",", ":")))
        files = ["p6_results.json", "records_p6.json"]
        sums = {f: hashlib.sha256((dest / f).read_bytes()).hexdigest() for f in sorted(files)}
        (dest / "SHA256SUMS").write_text("".join(f"{h}  {f}\n" for f, h in sums.items()))
    return res


def main():
    ap = argparse.ArgumentParser(prog="crucible6.statval.p6_bimodal")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--bank-dir", required=True)
    r.add_argument("--cells", nargs="+", default=list(CELLS))
    rp = sub.add_parser("report")
    rp.add_argument("--out", required=True)
    rp.add_argument("--evidence", default=None)
    a = ap.parse_args()
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)        # noqa: E731
    if a.cmd == "run":
        from .a2_eval import A2Bank
        print(run(Path(a.out), A2Bank(Path(a.bank_dir) / "bank_intake.npz"), a.cells, log))
    else:
        print(json.dumps({k: v["family_directional"] for k, v in report(Path(a.out), a.evidence)["cells"].items()}))


if __name__ == "__main__":
    main()
