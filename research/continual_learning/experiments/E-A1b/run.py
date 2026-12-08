"""E-A1b resumable runner (see MANIFEST.md). Run from research/continual_learning with PYTHONPATH=src.

  python experiments/E-A1b/run.py plan                       # list cells
  python experiments/E-A1b/run.py worker --stage F --wid 0 --nw 2
  python experiments/E-A1b/run.py worker --stage R2 --wid 1 --nw 2
  python experiments/E-A1b/run.py c08orig                    # rerun the unmodified THEORY check c08
  python experiments/E-A1b/run.py finalize                   # DONE.json iff every planned cell has a result

One JSON file per cell (atomic temp + os.replace). A crashed cell writes <cell>.FAILED.json with the traceback and is
retried once on the next worker pass; after two failures it is skipped and reported as failed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import rls_variants as RV  # noqa: E402

OUT = os.environ.get("EA1B_OUT", os.path.join(ROOT, "results", "E-A1b"))
NMAX = int(os.environ.get("EA1B_NMAX", "200000"))          # smoke tests override; the registered run uses 200000
LAMS = (1e-12, 1e-6, 1e-2, 1.0)
DTYPES = (np.float32, np.float64)
SEEDS = (0, 1, 2)
F_CHECKS = [c for c in (256, 1_000, 10_000, 100_000, 200_000) if c <= NMAX]
REGIMES = ["cs12_k1e2", "cs12_k1e4", "cs12_k1e8", "rot64_k1e2", "rot64_k1e4", "rot64_k1e8", "feat64"]


# ---------------------------------------------------------------------------------------------------------------------
# io helpers
# ---------------------------------------------------------------------------------------------------------------------
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if math.isfinite(f):
            return f
        return "nan" if math.isnan(f) else ("inf" if f > 0 else "-inf")
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def atomic_json(path, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(_clean(obj), f, indent=0)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_ea1_run():
    spec = importlib.util.spec_from_file_location("ea1_run", os.path.join(ROOT, "experiments", "E-A1", "run.py"))
    m = importlib.util.module_from_spec(spec)
    cwd = os.getcwd()
    os.chdir(ROOT)                               # E-A1 run.py inserts the relative path "src"
    try:
        spec.loader.exec_module(m)
    finally:
        os.chdir(cwd)
    return m


# ---------------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------------
def data_cs12(s: int, seed: int, n: int):
    """c08 section-B construction (d=12, column scales logspace(0,-s,12)), fresh stream."""
    r = np.random.default_rng([12, s, seed])
    d, k = 12, 2
    scale = np.logspace(0, -s, d)
    Z = r.normal(size=(n, d)) * scale
    Wt = r.normal(size=(d, k))
    Y = Z @ Wt / scale.mean() + 0.01 * r.normal(size=(n, k))
    Zte = r.normal(size=(1000, d)) * scale
    return Z, Y, Zte


def data_rot64(kappa: float, seed: int, n: int):
    """E-A1 `synth` (identical training rows: same RNG draw order), plus 1000 fresh test inputs drawn afterwards."""
    r = np.random.default_rng(seed)
    d = 64
    U = np.linalg.qr(r.standard_normal((d, d)))[0]
    s = np.geomspace(1.0, 1.0 / np.sqrt(kappa), d)
    Z = (r.standard_normal((n, d)) * s) @ U.T
    Wt = r.standard_normal((d, 3))
    Y = Z @ Wt + 0.01 * r.standard_normal((n, 3))
    Zte = (r.standard_normal((1000, d)) * s) @ U.T
    return Z, Y, Zte


def data_feat64(seed: int, n: int):
    """E-A1 `feat` (identical training rows), test inputs = the tasks' held-out x_test rows (1000 evenly spaced)."""
    from clr import streams
    from clr.analytic import FeatureMap
    d = 64
    s = streams.compositional_nonlinear(n_tasks=max(1, n // 64) + 1, n_train=64, n_test=1, seed=seed)
    X = np.concatenate([t.x_train for t in s.tasks])[:n]
    Y = np.concatenate([t.y_train for t in s.tasks])[:n]
    Xte = np.concatenate([t.x_test for t in s.tasks])
    Xte = Xte[np.linspace(0, len(Xte) - 1, 1000).astype(int)]
    fm = FeatureMap("relu", s.in_dim, d - 1, seed=seed)
    return fm(X), Y, fm(Xte)


def regime_data(regime: str, seed: int, n: int):
    if regime.startswith("cs12_k1e"):
        return data_cs12(int(regime[-1]) // 2, seed, n)
    if regime.startswith("rot64_k1e"):
        return data_rot64(10.0 ** int(regime[-1]), seed, n)
    if regime == "feat64":
        return data_feat64(seed, n)
    raise ValueError(regime)


# ---------------------------------------------------------------------------------------------------------------------
# generic streaming driver: arms x lambdas x dtypes on one stream, diagnostics at checkpoints
# ---------------------------------------------------------------------------------------------------------------------
def stream_cell(Z, Y, Zte, checks, lams=LAMS, dtypes=DTYPES, arm_filter=None, exact_ref=None):
    d, k = Z.shape[1], Y.shape[1]
    Z32 = Z.astype(np.float32).astype(np.float64)
    Y32 = Y.astype(np.float32).astype(np.float64)
    # references first (float64): data as given, and data rounded to float32
    ref, ref32 = RV.IncrementalRef(d, k), RV.IncrementalRef(d, k)
    refs = {}
    prev = 0
    for c in checks:
        ref.advance(Z[prev:c], Y[prev:c])
        ref32.advance(Z32[prev:c], Y32[prev:c])
        for lam in lams:
            r_ = ref.solve(lam)
            r32 = ref32.solve(lam)
            if exact_ref is not None:                 # R1: replace the primary reference by the 256-bit solution
                r_["Wq_float64qr"] = r_["Wq"]
                r_["Wq"] = exact_ref[(lam, c)]
            refs[(lam, c)] = (r_, r32)
        prev = c
    ref_rows = []
    for (lam, c), (r_, r32) in refs.items():
        row = {"lam": lam, "n": c, "kappaA": r_["kappaA"], "lam_min_A": r_["lam_min_A"], "lam_max_A": r_["lam_max_A"],
               "rho": r_["rho"], "chol_ref_failed": r_["chol_ref_failed"],
               "ref_disc_chol_qr": RV.rel(r_["Wc"], r_["Wq"]) if r_["Wc"] is not None else float("inf"),
               "ref_disc_32in": RV.rel(r32["Wq"], r_["Wq"])}
        if "Wq_float64qr" in r_:
            row["ref_disc_qr_exact"] = RV.rel(r_["Wq_float64qr"], r_["Wq"])
        ref_rows.append(row)
    Zp_src, Yp_src = Zte[:256], (Zte[:256] @ refs[(lams[0], checks[-1])][0]["Wq"])
    arms_out = []
    t_all = time.time()
    for lam in lams:
        for dt in dtypes:
            Zd, Yd = Z.astype(dt), Y.astype(dt)
            Zp, Yp = Zp_src.astype(dt), Yp_src.astype(dt)
            for arm in RV.make_arms(d, k, lam, dt):
                if arm_filter is not None and arm.kind not in arm_filter:
                    continue
                t0 = time.time()
                rec = {"arm": arm.kind, "lam": lam, "dtype": np.dtype(dt).name, "checkpoints": []}
                prev = 0
                for c in checks:
                    arm.advance(Zd[prev:c], Yd[prev:c])
                    prev = c
                    r_, r32 = refs[(lam, c)]
                    diag = RV.arm_diagnostics(arm, r_, r32, Zte, Zp, Yp, lam)
                    rec["checkpoints"].append(diag)
                rec["seconds"] = time.time() - t0
                arms_out.append(rec)
    return {"refs": ref_rows, "arms": arms_out, "seconds_arms": time.time() - t_all}


# ---------------------------------------------------------------------------------------------------------------------
# stage R1: THEORY c08
# ---------------------------------------------------------------------------------------------------------------------
def c08_data():
    """Bit-identical regeneration of c08 section-B data: rng(8), section A draws first (incl. the permutation)."""
    R = np.random.default_rng(8)
    N, d, k = 1500, 12, 2
    R.normal(size=(N, d)); R.normal(size=(d, k)); R.normal(size=(N, k))
    R.permutation(N)
    out = []
    for s in [1, 2, 3, 4, 5]:
        scale = np.logspace(0, -s, d)
        Zc = R.normal(size=(800, d)) * scale
        Yc = Zc @ R.normal(size=(d, k)) / scale.mean() + 0.01 * R.normal(size=(800, k))
        out.append((s, scale, Zc, Yc))
    return out


def exact_ridge_multi(Z, Y, lams, ns):
    """256-bit joint ridge (same construction as c08 exact_ridge) for several lambdas and prefixes."""
    import mpmath as mp
    mp.mp.prec = 256
    d, k = Z.shape[1], Y.shape[1]
    Zm = [[mp.mpf(float(v)) for v in row] for row in Z]
    Ym = [[mp.mpf(float(v)) for v in row] for row in Y]
    out = {}
    for n in ns:
        A0 = mp.matrix(d, d)
        B = mp.matrix(d, k)
        for i in range(d):
            for j in range(i, d):
                A0[i, j] = mp.fsum(Zm[t][i] * Zm[t][j] for t in range(n))
                A0[j, i] = A0[i, j]
            for j in range(k):
                B[i, j] = mp.fsum(Zm[t][i] * Ym[t][j] for t in range(n))
        for lam in lams:
            A = A0.copy()
            for i in range(d):
                A[i, i] = A0[i, i] + mp.mpf(lam)
            cols = [mp.lu_solve(A, mp.matrix([B[i, j] for i in range(d)])) for j in range(k)]
            out[(lam, n)] = np.array([[float(cols[j][i]) for j in range(k)] for i in range(d)])
    return out


def c08_recursion(Z, Y, lam, dt):
    """Verbatim copy of theory/checks/c08 m_rls (for the reproduction check)."""
    d = Z.shape[1]; P = (np.eye(d) / lam).astype(dt); W = np.zeros((d, Y.shape[1]), dt)
    for z, y in zip(Z.astype(dt), Y.astype(dt)):
        Pz = P @ z; g = Pz / (dt(1) + z @ Pz)
        W += np.outer(g, y - z @ W); P -= np.outer(g, Pz)
    return W


def cell_R1():
    data = c08_data()
    lams_bridge = list(LAMS)
    repro, bridge = [], []
    for s, scale, Zc, Yc in data:
        ex = exact_ridge_multi(Zc, Yc, lams_bridge, [100, 800])
        W_ex = ex[(1e-12, 800)]
        kap = float(np.linalg.cond(1e-12 * np.eye(12) + Zc.T @ Zc))
        row = {"s": s, "kappa": kap}
        for dt in (np.float64, np.float32):
            with np.errstate(all="ignore"):
                W = c08_recursion(Zc, Yc, 1e-12, dt).astype(np.float64)
            row[f"naiveRLS_{np.dtype(dt).name}_maxabs"] = float(np.abs(W - W_ex).max() / np.abs(W_ex).max())
        repro.append(row)
        # bridge: all arms x lambdas x dtypes on c08's exact data, 256-bit reference
        rt = np.random.default_rng([8, s, 99])
        Zte = rt.normal(size=(1000, 12)) * scale
        res = stream_cell(Zc, Yc, Zte, [100, 800], lams=lams_bridge, exact_ref=ex)
        res["s"], res["kappa_c08"] = s, kap
        bridge.append(res)
    return {"stage": "R1", "repro": repro, "bridge": bridge}


# ---------------------------------------------------------------------------------------------------------------------
# stage R2: E-A1
# ---------------------------------------------------------------------------------------------------------------------
EA1_CONFIGS = [("feat", 64, 1e-2, None), ("feat", 256, 1e-2, None), ("feat", 64, 1.0, None), ("feat", 256, 1.0, None),
               ("synth", 64, 1e-2, 1e2), ("synth", 64, 1e-2, 1e6), ("synth", 64, 1e-2, 1e10)]
EA1_CHECKS = [c for c in (1_000, 10_000, 50_000, 200_000) if c <= NMAX]


def cell_R2(cfg_idx: int, seed: int):
    from clr.analytic import RidgeStats, RLSInverse, ridge_joint
    ea1 = load_ea1_run()
    kind, d, lam, kappa = EA1_CONFIGS[cfg_idx]
    n = EA1_CHECKS[-1]
    Z, Y = ea1.feat(n, d, seed) if kind == "feat" else ea1.synth(n, d, kappa, seed)
    Zte = Z[np.random.default_rng(seed + 99).choice(n, 1000, replace=False)]
    k = Y.shape[1]
    methods = {"ridge_f64": RidgeStats(d, k, lam), "ridge_f32": RidgeStats(d, k, lam, dtype=np.float32),
               "rlsinv_f64": RLSInverse(d, k, lam), "rlsinv_f32": RLSInverse(d, k, lam, dtype=np.float32)}
    bridge_arms = {}
    if d == 64:
        for dt in (np.float32, np.float64):
            tag = "f32" if dt == np.float32 else "f64"
            bridge_arms[f"SM-sym_{tag}"] = RV.PForm(d, k, lam, dt, 1, False)     # = c08 recursion
            bridge_arms[f"SM+sym_{tag}"] = RV.PForm(d, k, lam, dt, 1, True)
            bridge_arms[f"W32-sym_{tag}"] = RV.PForm(d, k, lam, dt, 32, False)
            bridge_arms[f"W32+sym_{tag}"] = RV.PForm(d, k, lam, dt, 32, True)    # = E-A1 RLSInverse, own code path
            bridge_arms[f"Potter_{tag}"] = RV.Potter(d, k, lam, dt)
    rows = []
    done = 0
    for c in EA1_CHECKS:
        for m, obj in methods.items():
            for a in range(done, c, 32):
                obj.update(Z[a:min(a + 32, c)], Y[a:min(a + 32, c)])
        for m, arm in bridge_arms.items():
            arm.advance(Z[done:c].astype(arm.dt), Y[done:c].astype(arm.dt))
        done = c
        Wref = ridge_joint(Z[:c], Y[:c], lam)
        pref = Zte @ Wref
        row = {"kind": kind, "d": d, "lam": lam, "kappa_target": kappa, "seed": seed, "n": c}
        for m, obj in methods.items():
            try:
                W = np.asarray(obj.W, np.float64)
                ok = bool(np.all(np.isfinite(W)))
            except np.linalg.LinAlgError:
                W, ok = None, False
            row[f"{m}_failed"] = not ok
            row[f"{m}_relW"] = float(np.linalg.norm(W - Wref) / np.linalg.norm(Wref)) if ok else float("inf")
            row[f"{m}_relpred"] = (float(np.max(np.abs(Zte @ W - pref)) / np.max(np.abs(pref))) if ok
                                   else float("inf"))
            if m.startswith("rlsinv"):
                row[f"{m}_W_sha"] = __import__("hashlib").sha256(np.ascontiguousarray(obj.W).tobytes()).hexdigest()[:16]
        for m, arm in bridge_arms.items():
            W = arm.W64() if arm.dead_at is None else None
            row[f"bridge_{m}_relW"] = RV.rel(W, Wref)
            row[f"bridge_{m}_dead_at"] = arm.dead_at
            row[f"bridge_{m}_neg_quadform"] = arm.cnt["neg_quadform"]
            if isinstance(arm, RV.PForm) and arm.block == 32 and arm.sym:
                row[f"bridge_{m}_W_sha"] = __import__("hashlib").sha256(
                    np.ascontiguousarray(arm.W).tobytes()).hexdigest()[:16]
        rows.append(row)
    return {"stage": "R2", "config": EA1_CONFIGS[cfg_idx], "seed": seed, "rows": rows}


# ---------------------------------------------------------------------------------------------------------------------
# stage F
# ---------------------------------------------------------------------------------------------------------------------
def cell_F(regime: str, seed: int):
    t0 = time.time()
    Z, Y, Zte = regime_data(regime, seed, NMAX)
    res = stream_cell(Z, Y, Zte, F_CHECKS)
    res.update({"stage": "F", "regime": regime, "seed": seed, "d": Z.shape[1], "k": Y.shape[1], "nmax": NMAX,
                "checks": F_CHECKS, "mean_sq_norm_z": float(np.mean(np.sum(Z * Z, 1))), "seconds": time.time() - t0})
    return res


# ---------------------------------------------------------------------------------------------------------------------
# plan / worker
# ---------------------------------------------------------------------------------------------------------------------
def plan():
    cells = [("R1", "c08_bridge", cell_R1, ())]
    # order R2 so that the expensive d=256 cells are spread over workers
    for ci, cfg in enumerate(EA1_CONFIGS):
        for s in SEEDS:
            cid = f"{cfg[0]}{cfg[1]}_lam{cfg[2]:g}_k{cfg[3] if cfg[3] is None else f'{cfg[3]:g}'}_s{s}"
            cells.append(("R2", cid, cell_R2, (ci, s)))
    for reg in REGIMES:
        for s in SEEDS:
            cells.append(("F", f"{reg}_s{s}", cell_F, (reg, s)))
    return cells


def cell_path(stage, cid):
    return os.path.join(OUT, "raw", stage, f"{cid}.json")


def run_worker(stage: str, wid: int, nw: int) -> None:
    cells = [c for c in plan() if c[0] == stage]
    mine = [c for i, c in enumerate(cells) if i % nw == wid]
    for st, cid, fn, args in mine:
        path = cell_path(st, cid)
        fpath = path.replace(".json", ".FAILED.json")
        if os.path.exists(path):
            log(f"skip {st}/{cid} (done)")
            continue
        attempts = 0
        if os.path.exists(fpath):
            attempts = json.load(open(fpath)).get("attempts", 1)
            if attempts >= 2:
                log(f"skip {st}/{cid} (failed twice)")
                continue
        log(f"start {st}/{cid}")
        t0 = time.time()
        try:
            res = fn(*args)
            res["cell_id"], res["wall_seconds"] = cid, time.time() - t0
            res["nmax"] = res.get("nmax", NMAX)
            atomic_json(path, res)
            if os.path.exists(fpath):
                os.replace(fpath, fpath.replace(".FAILED.json", ".FAILED_then_ok.json"))
            log(f"done  {st}/{cid} {time.time() - t0:.1f}s")
        except Exception:
            tb = traceback.format_exc()
            atomic_json(fpath, {"cell_id": cid, "stage": st, "attempts": attempts + 1, "traceback": tb,
                                "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
            log(f"FAIL  {st}/{cid}\n{tb}")


def run_c08orig() -> None:
    os.makedirs(os.path.join(OUT, "repro"), exist_ok=True)
    t0 = time.time()
    p = subprocess.run([sys.executable, "c08_ridge_rls_numerics.py"], cwd=os.path.join(ROOT, "theory", "checks"),
                       capture_output=True, text=True)
    txt = p.stdout + ("\n--- stderr ---\n" + p.stderr if p.stderr else "") + f"\n# exit {p.returncode}, {time.time() - t0:.1f}s\n"
    tmp = os.path.join(OUT, "repro", "c08_original_stdout.txt.tmp")
    with open(tmp, "w") as f:
        f.write(txt)
    os.replace(tmp, os.path.join(OUT, "repro", "c08_original_stdout.txt"))
    log(f"c08 original exit {p.returncode} in {time.time() - t0:.1f}s")


def finalize() -> None:
    missing = [f"{st}/{cid}" for st, cid, _, _ in plan() if not os.path.exists(cell_path(st, cid))]
    failed = [f"{st}/{cid}" for st, cid, _, _ in plan()
              if os.path.exists(cell_path(st, cid).replace(".json", ".FAILED.json"))]
    c08 = os.path.exists(os.path.join(OUT, "repro", "c08_original_stdout.txt"))
    if missing or not c08:
        log(f"NOT DONE: missing {missing}, c08orig={c08}")
        sys.exit(1)
    atomic_json(os.path.join(OUT, "DONE.json"), {"exp_id": "E-A1b", "cells": len(plan()), "failed_cells": failed,
                                                 "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "nmax": NMAX})
    log("DONE.json written")


def write_env() -> None:
    from clr.verify import numerical_env
    atomic_json(os.path.join(OUT, "env.json"), numerical_env())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "worker", "c08orig", "finalize", "env"])
    ap.add_argument("--stage", default="F")
    ap.add_argument("--wid", type=int, default=0)
    ap.add_argument("--nw", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "plan":
        for st, cid, _, args in plan():
            print(st, cid, args)
    elif a.cmd == "worker":
        run_worker(a.stage, a.wid, a.nw)
    elif a.cmd == "c08orig":
        run_c08orig()
    elif a.cmd == "finalize":
        finalize()
    elif a.cmd == "env":
        write_env()
