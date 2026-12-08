"""SYN-WILD feasibility check runner (pre-registered in reviews/R3/SYN-WILD/PREDICTIONS.md §A).

    cd research/continual_learning
    PYTHONPATH=src taskset -c 49 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        /workspace/venvs/clr/bin/python reviews/R3/SYN-WILD/checks/run_checks.py [cell-name-substring ...]

Dev seeds 0, 1, 2 only (same seeds as results/bench_calibration). In-process harness mirroring
clr.bench.calibrate.run_episode (same scoring, same summarize/extras), plus CRISP-specific diagnostics. One JSON per
cell in checks/out/ (temp + os.replace; finished cells are skipped). NOT the independent evaluator: feasibility only.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out_posthoc" if "--posthoc" in sys.argv else "out")
sys.path.insert(0, HERE)

from crisp0 import Crisp0  # noqa: E402
from crisp0b import Crisp0b  # noqa: E402
POSTHOC = "--posthoc" in sys.argv
from clr.bench import make  # noqa: E402
from clr.bench import calibrate as cal  # noqa: E402
from clr.bench.contract import score  # noqa: E402

SEEDS = (0, 1, 2)


def cells():
    out = []
    if POSTHOC:
        for pre in ("calib", "overlap"):
            for var in ("0b-banded", "0b-sealed", "0c-sealed"):
                for s in (0, 1, 2, 3, 4, 5):
                    out.append(("E-B7", pre, var, s))
        for s in SEEDS:
            out.append(("E-B3", "calib", "0b-tensor", s))
        return out
    for pre in ("calib", "overlap"):
        for var in ("W2-banded", "W2-sealed", "W1-banded"):
            for s in SEEDS:
                out.append(("E-B7", pre, var, s))
        for s in SEEDS:
            out.append(("E-B7", pre, "ridge1536", s))
    for var in ("W2-tensor", "W0-tensor", "W0-concat"):
        for s in SEEDS:
            out.append(("E-B3", "calib", var, s))
    return out


def build(fam, ep, var, seed):
    if var == "ridge1536":
        return cal.build_learner({"name": "ridge", "lam": 10.0, "D": 1536}, cal.dims_of(ep), seed)
    if fam == "E-B7" and (var.startswith("0b") or var.startswith("0c")):
        return Crisp0b(ep.in_dim, ep.out_dim, shared="affine", mode=var.split("-")[1], grow=True, certify=True,
                       seed=seed, seal_revert=var.startswith("0c"))
    if fam == "E-B7":
        mode = var.split("-")[1]
        return Crisp0(ep.in_dim, ep.out_dim, shared="affine", mode=mode, grow=var.startswith("W2"), certify=True,
                      seed=seed)
    import re
    d = int(re.match(r"\[x\((\d+)\)", ep.public_info["x_layout"]).group(1))     # public layout [x(d), e(M)]
    xc, ec = list(range(d)), list(range(d, ep.in_dim))
    if var == "0b-tensor":
        return Crisp0b(ep.in_dim, ep.out_dim, shared="tensor", mode="banded", grow=True, certify=True, seed=seed,
                       x_cols=xc, e_cols=ec)
    if var == "W2-tensor":
        return Crisp0(ep.in_dim, ep.out_dim, shared="tensor", mode="banded", grow=True, certify=True, seed=seed,
                      x_cols=xc, e_cols=ec)
    if var == "W0-tensor":
        return Crisp0(ep.in_dim, ep.out_dim, shared="tensor", grow=False, certify=False, seed=seed, x_cols=xc,
                      e_cols=ec)
    if var == "W0-concat":
        return Crisp0(ep.in_dim, ep.out_dim, shared="concat", grow=False, certify=False, seed=seed)
    raise ValueError(var)


def run(fam, pre, var, seed):
    from clr.bench import FAMILIES
    ep = make(fam, dict(FAMILIES[fam].PRESETS[pre]), seed)
    L = build(fam, ep, var, seed)
    caps = {c.capability_id: c for c in ep.capabilities}
    by_learned = defaultdict(list)
    for c in ep.capabilities:
        if c.learned_at is not None:
            by_learned[c.learned_at].append(c)
    evset = set(ep.eval_points)
    rows, diag = [], {}
    snap_at = None
    if fam == "E-B7":
        snap_at = ep.boundaries[ep.config["n_phase1"] - 1] - 1      # last phase-1 event
    p1_inputs = None
    snap = None
    evid = []
    t0 = time.time()
    for i, ev in enumerate(ep.train_events):
        L.observe(ev["x"], ev["y"])
        for c in by_learned.get(i, []):
            diag[c.capability_id] = cal._score(ep, c, L, "dev_anchor")
        if i in evset:
            row = {}
            for c in ep.capabilities:
                if c.learned_at is None or c.learned_at <= i:
                    row[c.capability_id] = cal._score(ep, c, L, "dev_anchor")
            rows.append([i, row])
        if snap_at is not None and i == snap_at:
            p1_inputs = np.concatenate([c.splits[s][0] for c in ep.capabilities if c.capability_id.startswith("phase1")
                                        for s in ("dev_anchor", "sealed")])
            snap = np.asarray(L.predict(p1_inputs)).copy()
            snap_info = L.resources() if hasattr(L, "regions") else {}
        if fam == "E-B3" and isinstance(L, Crisp0) and not L.certify and (i % 8 == 7 or i == len(ep.train_events) - 1):
            evid.append([i, L.log_evidence()])
    final = {cid: {s: cal._score(ep, c, L, s) for s in c.splits if s != "sealed"} for cid, c in caps.items()}
    res = {"rows": rows, "diag": diag, "final": final, "preq": [], "wall_s": time.time() - t0,
           "persistent_bytes": int(L.resources().get("persistent_bytes", 0)), "resources": cal._jsonable(L.resources())}
    out = {"family": fam, "preset": pre, "variant": var, "seed": seed, "wall_s": res["wall_s"],
           "summary": cal.summarize(ep, res), "extras": cal.extras(fam, ep, res, {"name": "ridge"}, seed),
           "resources": res["resources"], "final": final, "diag": diag}
    if fam == "E-B7":
        p1 = [c for c in caps if c.startswith("phase1")]
        out["phase1_forgetting"] = {c: max(0.0, max([diag[c]] + [r[c] for _, r in rows if c in r]) - final[c]["dev_anchor"])
                                    for c in p1}
        out["phase1_forgetting_max"] = max(out["phase1_forgetting"].values())
        now = np.asarray(L.predict(p1_inputs))
        out["phase1_bitwise_identical_frac"] = float(np.mean(np.all(now == snap, axis=1)))
        out["phase1_max_abs_change"] = float(np.max(np.abs(now - snap)))
        out["n_phase1_fresh_inputs"] = int(len(p1_inputs))
        out["resources_end_phase1"] = cal._jsonable(snap_info)
    if isinstance(L, Crisp0):
        out["log"] = cal._jsonable(L.log)
        if L.certify:
            cov = {}
            for cid, c in caps.items():
                if c.learned_at is not None:
                    cov[cid] = float(np.mean(L.coverage(c.splits["dev_anchor"][0])))
            out["coverage_dev_anchor"] = cov
            out["coverage_mean"] = float(np.mean(list(cov.values())))
            out["coverage_min"] = float(np.min(list(cov.values())))
            # band audit: realised sup |f_now - f_ref| on fresh in-region inputs vs eps, per certified region
            ratios = []
            for r in L.regions:
                if r.cert is None:
                    continue
                ratios.append(L._violation(r, L.W) / r.cert["eps"])
            out["cert_ratio_max"] = float(np.max(ratios)) if ratios else None
            out["n_regions_certified"] = len(ratios)
        if evid:
            out["log_evidence"] = evid
    if fam == "E-B3":
        tr = [c for c in caps if c.startswith("task_")]
        out["protected_minus_fresh_mean"] = float(np.mean([final[c]["protected"] - final[c]["dev_anchor"] for c in tr]))
    return out


def main(filters):
    os.makedirs(OUT, exist_ok=True)
    for fam, pre, var, seed in cells():
        name = f"{fam}_{pre}_{var}_s{seed}"
        if filters and not any(f in name for f in filters):
            continue
        path = os.path.join(OUT, name + ".json")
        if os.path.exists(path):
            continue
        t = time.time()
        try:
            res = run(fam, pre, var, seed)
        except Exception:
            tb = traceback.format_exc()
            with open(os.path.join(OUT, name + ".FAILED.txt"), "w") as fh:
                fh.write(tb)
            print("FAILED", name, tb.splitlines()[-1], flush=True)
            continue
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(cal._jsonable(res), fh, indent=1)
        os.replace(tmp, path)
        s = res["summary"]
        ex = res["extras"]
        print(f"{name}: {time.time() - t:.1f}s final_mean={s.get('final_mean')} forg_max={s.get('forgetting_max')} "
              f"p1forg={res.get('phase1_forgetting_max')} p2={ex.get('phase2_final_mean')} shell={ex.get('shell_final')} "
              f"bit={res.get('phase1_bitwise_identical_frac')} blocks={res['resources'].get('n_local_blocks')} "
              f"bytes={res['resources'].get('persistent_bytes')} novel={s.get('novel_mean')}", flush=True)


if __name__ == "__main__":
    import torch  # noqa: F401  (calibrate's replay import path expects torch available; not used here)
    torch.set_num_threads(1)
    main([a for a in sys.argv[1:] if a != "--posthoc"])
