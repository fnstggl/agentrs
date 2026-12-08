#!/usr/bin/env python
"""Runner for the ICL experiments registered in experiments/icl/MANIFEST.md.

Usage (from research/continual_learning):
  PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 taskset -c 48-55,96-103 \
      /workspace/venvs/clr/bin/python experiments/icl/run_icl.py E1 --seeds 0 1 2
Writes results/icl/<EXP>.json (raw per-seed numbers + aggregates) and results/icl/<EXP>.md (tables).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from clr import BOUNDARIES, TASK_FREE, RunConfig, run_stream  # noqa: E402
from clr.analytic import AnalyticLearner, FeatureMap, ridge_joint  # noqa: E402
from clr.core import nbytes_of  # noqa: E402
from clr.icl import (BrandISVD, DualCPCA, ICLLearner, ICLMatrixFactorization, ICLRegression,  # noqa: E402
                     ICLRegressionSpan, EvronProjection, ProductEncoder, ProjectionLearner, RelaxedICLLearner,
                     TolConfig, ogd_task, oja_step)
from clr.icl.linalg import joint_minnorm, orth_basis, orth_error, subspace_sin, unit_roundoff  # noqa: E402
from clr.icl.relaxed import chi2_slack  # noqa: E402
from clr.icl.streams import clr_tasks, cmf_tasks, lowrank_stream  # noqa: E402
from clr.metrics import diag_scores, mean_ci, pre_scores, summarize  # noqa: E402
from clr.streams import (compositional_nonlinear, linear_subspaces, mechanism_regression, random_facts,  # noqa: E402
                         split_heldout)

RES = os.path.join(ROOT, "results", "icl")
os.makedirs(RES, exist_ok=True)


# ---------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------
def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and not np.isfinite(o):
        return str(o)
    return o


def write(exp: str, payload: dict, md: list[str]) -> None:
    payload = {"experiment": exp, "git_rev": git_rev(), "python": platform.python_version(),
               "numpy": np.__version__, "date": time.strftime("%Y-%m-%d %H:%M:%S"), **payload}
    with open(os.path.join(RES, f"{exp}.json"), "w") as f:
        json.dump(jsonable(payload), f, indent=1)
    with open(os.path.join(RES, f"{exp}.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


def ci(vals) -> str:
    m, lo, hi = mean_ci([float(v) for v in vals])
    if not np.isfinite(m):
        return "nan"
    if abs(m) < 1e-3 and m != 0 or abs(m) >= 1e4:
        return f"{m:.2e} [{lo:.2e}, {hi:.2e}]"
    return f"{m:.4f} [{lo:.4f}, {hi:.4f}]"


def fmt(x) -> str:
    return f"{x:.2e}" if isinstance(x, float) else str(x)


class Probe:
    """Wraps a learner; after every end_task snapshots its predictions on that task's test inputs (and resources),
    so retention can be measured at full precision in output units (not only through the R^2 score)."""

    def __init__(self, learner, stream):
        self.inner, self.stream = learner, stream
        self.name = learner.name
        self.k = 0
        self.snap: list[np.ndarray] = []
        self.res_traj: list[dict] = []

    def observe(self, x, y, task_id=None):
        self.inner.observe(x, y, task_id)

    def end_task(self, task_id=None):
        self.inner.end_task(task_id)
        if self.k < len(self.stream.tasks):
            self.snap.append(np.asarray(self.inner.predict(self.stream.tasks[self.k].x_test), np.float64))
            r = self.inner.resources()
            self.res_traj.append({k: r[k] for k in ("rank", "n_params_total", "persistent_bytes") if k in r})
        self.k += 1

    def predict(self, x, task_id=None):
        return self.inner.predict(x, task_id)

    def state_dict(self):
        return self.inner.state_dict()

    def load_state_dict(self, sd):
        self.inner.load_state_dict(sd)

    def resources(self):
        return self.inner.resources()

    def pred_drift(self) -> float:
        """max_i max|f_final(x_i) - f_after_task_i(x_i)| / std(y_test_i): retention in output units."""
        worst = 0.0
        for i, p in enumerate(self.snap):
            t = self.stream.tasks[i]
            q = np.asarray(self.inner.predict(t.x_test), np.float64)
            worst = max(worst, float(np.max(np.abs(q - p)) / max(np.std(t.y_test), 1e-12)))
        return worst


def retention_gap(r) -> float:
    dg = diag_scores(r)
    worst = 0.0
    for k, t in enumerate(r.eval_rows):
        worst = max(worst, float(np.max(np.abs(r.R[k, : t + 1] - dg[: t + 1]))))
    return worst


def joint_scores(stream, fmap, lam: float) -> np.ndarray:
    Z = np.vstack([fmap(t.x_train) for t in stream.tasks])
    Y = np.vstack([np.asarray(t.y_train, np.float64).reshape(len(t.y_train), -1) for t in stream.tasks])
    W = ridge_joint(Z, Y, lam)
    return np.array([t.score(fmap(t.x_test) @ W) for t in stream.tasks]), W


def run_one(learner, stream, setting, cfg, joint=None, held=None) -> tuple[dict, object, Probe]:
    probe = Probe(learner, stream)
    r = run_stream(probe, stream, setting, cfg)
    sm = summarize(r, joint=joint)
    out = {k: sm[k] for k in ("acc_final", "acc_final_min", "learning_acc", "bwt", "forgetting_mean",
                              "forgetting_max", "forgetting_p95", "zero_shot_mean", "wall_s")}
    if joint is not None:
        out["gap_to_joint_mean"], out["gap_to_joint_max"] = sm["gap_to_joint_mean"], sm["gap_to_joint_max"]
    out["retention_gap_score"] = retention_gap(r)
    out["pred_drift"] = probe.pred_drift() if probe.snap else float("nan")
    res = r.resources[-1]
    out["resources"] = {k: v for k, v in res.items() if k != "notes"}
    if held:
        out["heldout_mean"] = float(np.mean([t.score(learner.predict(t.x_test)) for t in held]))
        out["heldout_min"] = float(np.min([t.score(learner.predict(t.x_test)) for t in held]))
    return out, r, probe


def all_data_bytes(stream) -> int:
    return int(sum(t.x_train.nbytes + np.asarray(t.y_train, np.float64).nbytes for t in stream.tasks))


def agg_table(rows: list[dict], keys: list[str], group: list[str]) -> list[str]:
    groups: dict = {}
    for r in rows:
        groups.setdefault(tuple(r[g] for g in group), []).append(r)
    md = ["| " + " | ".join(group + keys) + " |", "|" + "---|" * (len(group) + len(keys))]
    for gk, rs in groups.items():
        cells = []
        for k in keys:
            vals = [x[k] for x in rs if k in x and x[k] is not None and not (isinstance(x[k], float) and np.isnan(x[k]))]
            cells.append(ci(vals) if vals else "n/a")
        md.append("| " + " | ".join(str(g) for g in gk) + " | " + " | ".join(cells) + " |")
    return md


# ---------------------------------------------------------------------------------------------------------------------
# E1 — continual linear regression (paper §3.1.2) vs cumulative joint optimisation
# ---------------------------------------------------------------------------------------------------------------------
E1_VARIANTS = {
    "null-literal": lambda n, dt: ICLRegression(n, 1, dt, TolConfig(c_drift=0.0), null_method="svd"),
    "null-safe": lambda n, dt: ICLRegression(n, 1, dt, TolConfig(c_drift=32.0)),
    "span-literal": lambda n, dt: ICLRegressionSpan(n, 1, dt, TolConfig(c_drift=0.0)),
    "span-safe": lambda n, dt: ICLRegressionSpan(n, 1, dt, TolConfig(c_drift=8.0)),
}


def e1(seeds, T=1000, n=64):
    ckpts = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    ckpts = [c for c in ckpts if c <= T]
    rows, trajs = [], []
    for r_star in (16, 32, 64):
        for cond in (1.0, 1e3):
            for seed in seeds:
                d = clr_tasks(T, n, 1, r_star, 2, 4, cond=cond, seed=seed, n_test=8)
                refs = {c: joint_minnorm(d["X"][:c], d["Y"][:c]) for c in ckpts}
                for dt in (np.float64, np.float32):
                    u = unit_roundoff(dt)
                    for vname, mk in E1_VARIANTS.items():
                        core = mk(n, dt)
                        traj = []
                        t0 = time.time()
                        for t in range(T):
                            core.update(d["X"][t], d["Y"][t])
                            if t + 1 in refs:
                                J = refs[t + 1]
                                w = np.asarray(core.w, np.float64)
                                err = float(np.linalg.norm(w - J["W"]) / max(np.linalg.norm(J["W"]), 1e-300))
                                ret = max(float(np.linalg.norm(X @ w - Y) / np.linalg.norm(Y))
                                          for X, Y in zip(d["X"][: t + 1], d["Y"][: t + 1]))
                                Xte = np.vstack(d["Xte"][: t + 1])
                                pe = float(np.max(np.abs(Xte @ (w - J["W"]))) / np.max(np.abs(Xte @ J["W"])))
                                if hasattr(core, "K"):
                                    sinK = subspace_sin(np.asarray(core.K, np.float64), J["K"])
                                    oe = orth_error(core.K)
                                else:
                                    sinK = subspace_sin(np.asarray(core.U, np.float64), J["V"])
                                    oe = orth_error(core.U)
                                traj.append({"t": t + 1, "rank": core.rank, "rank_joint": J["rank"], "err_w": err,
                                             "pred_err": pe, "retention": ret, "sin_subspace": sinK, "orth": oe,
                                             "D": core.drift, "kappa_joint": J["kappa"],
                                             "ratio": err / (u * (core.drift + J["kappa"]))})
                        wall = time.time() - t0
                        fin = traj[-1]
                        rows.append({"variant": vname, "dtype": np.dtype(dt).name, "r_star": r_star, "cond": cond,
                                     "seed": seed, "rank_err": fin["rank"] - fin["rank_joint"],
                                     "spurious_any": int(any(x["rank"] > x["rank_joint"] for x in traj)),
                                     "missed_any": int(any(x["rank"] < x["rank_joint"] for x in traj)),
                                     "err_w": fin["err_w"], "pred_err": fin["pred_err"],
                                     "retention": max(x["retention"] for x in traj), "sin": fin["sin_subspace"],
                                     "orth": fin["orth"], "D": fin["D"], "kappa_joint": fin["kappa_joint"],
                                     "ratio": fin["ratio"], "bound_ok": int(fin["err_w"] <= n * u * (fin["D"] + fin["kappa_joint"])),
                                     "us_per_update": 1e6 * wall / T, "floats": core.n_floats()})
                        trajs.append({"variant": vname, "dtype": np.dtype(dt).name, "r_star": r_star, "cond": cond,
                                      "seed": seed, "traj": traj})
                    # Evron memoryless projection: forgetting on past training constraints
                    ev = EvronProjection(n, 1, dt)
                    ev_traj = []
                    for t in range(T):
                        ev.update(d["X"][t], d["Y"][t])
                        if t + 1 in refs:
                            w = np.asarray(ev.w, np.float64)
                            ev_traj.append(max(float(np.linalg.norm(X @ w - Y) / np.linalg.norm(Y))
                                               for X, Y in zip(d["X"][: t + 1], d["Y"][: t + 1])))
                    J = refs[ckpts[-1]]
                    rows.append({"variant": "evron-projection", "dtype": np.dtype(dt).name, "r_star": r_star,
                                 "cond": cond, "seed": seed, "retention": max(ev_traj),
                                 "err_w": float(np.linalg.norm(np.asarray(ev.w, np.float64) - J["W"]) / np.linalg.norm(J["W"])),
                                 "retention_traj": ev_traj})
                print(f"E1 r*={r_star} cond={cond} seed={seed} done", flush=True)
    # OGD (Prop. 6) on the first 100 tasks, float64, r*=32
    ogd = []
    for seed in seeds:
        d = clr_tasks(100, n, 1, 32, 2, 4, seed=seed)
        core = ICLRegression(n, 1, tol=TolConfig(c_drift=32.0))
        for X, Y in zip(d["X"], d["Y"]):
            wp, Kp = core.w.copy(), core.K.copy()
            info = core.update(X, Y)
            if not info["rho"]:
                continue
            _, dist = ogd_task(wp, Kp, X, Y, iters=20000, ref=core.w)
            hit = next((i + 1 for i, v in enumerate(dist) if v < 1e-8), None)
            ogd.append({"seed": seed, "t": info["t"], "iters_to_1e-8": hit, "final": dist[-1],
                        "kappa_step": info["kappa_step"]})
    # Prop. 4: multitask stationarity of the final ICL solution for random positive weights
    d = clr_tasks(T, n, 1, 32, 2, 4, seed=seeds[0])
    core = ICLRegressionSpan(n, 1, tol=TolConfig(c_drift=8.0))
    for X, Y in zip(d["X"], d["Y"]):
        core.update(X, Y)
    rng = np.random.default_rng(0)
    prop4 = []
    for _ in range(10):
        a = rng.uniform(0.01, 100, T)
        g = sum(ai * X.T @ (X @ core.w - Y) for ai, X, Y in zip(a, d["X"], d["Y"]))
        sc = sum(ai * np.linalg.norm(X) ** 2 for ai, X in zip(a, d["X"])) * np.linalg.norm(core.w)
        prop4.append(float(np.linalg.norm(g) / sc))
    # Example 1
    ex = ICLRegression(3, 1)
    X1 = np.array([[1.0, 0.0, 0.0]])
    ex.update(X1, np.array([[1.0]]))
    w1 = ex.w.copy()
    info = ex.update(X1, np.array([[2.0]]))
    example1 = {"w_unchanged": bool(np.allclose(ex.w, w1)), "gap": info["gap"], "nullity": ex.nullity}

    md = ["# E1 — continual linear regression (Peng et al. §3.1.2, Prop. 5) vs joint min-norm least squares", "",
          f"T={T} tasks, n={n}, m=4 samples/task of rank 2, seeds {seeds}. Final values after task {T}; `retention` ="
          " max over checkpoints and past tasks of ||X_i w - y_i|| / ||y_i||; `ratio` = err_w / (u (D_T + kappa_joint));"
          " bound_ok = fraction of runs with err_w <= n u (D + kappa_joint). spurious/missed = fraction of runs where"
          " the rank exceeded / fell below the joint rank at any checkpoint.", ""]
    md += ["| variant | dtype | r* | cond | spurious | missed | err_w (max) | pred_err (max) | retention (max) | sin (max) | ratio (max) | bound_ok | us/update |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    groups: dict = {}
    for r in rows:
        if r["variant"] == "evron-projection":
            continue
        groups.setdefault((r["variant"], r["dtype"], r["r_star"], r["cond"]), []).append(r)
    for (v, dt, rs, cd), g in groups.items():
        md.append(f"| {v} | {dt} | {rs} | {cd:g} | {np.mean([x['spurious_any'] for x in g]):.2f} | "
                  f"{np.mean([x['missed_any'] for x in g]):.2f} | {max(x['err_w'] for x in g):.2e} | "
                  f"{max(x['pred_err'] for x in g):.2e} | {max(x['retention'] for x in g):.2e} | "
                  f"{max(x['sin'] for x in g):.2e} | {max(x['ratio'] for x in g):.2e} | "
                  f"{np.mean([x['bound_ok'] for x in g]):.2f} | {np.mean([x['us_per_update'] for x in g]):.0f} |")
    md += ["", "Evron et al. memoryless projection (no K): max relative residual on past tasks (forgetting)", "",
           "| dtype | r* | cond | retention (mean over seeds) | err_w vs joint |", "|---|---|---|---|---|"]
    eg: dict = {}
    for r in rows:
        if r["variant"] == "evron-projection":
            eg.setdefault((r["dtype"], r["r_star"], r["cond"]), []).append(r)
    for (dt, rs, cd), g in eg.items():
        md.append(f"| {dt} | {rs} | {cd:g} | {np.mean([x['retention'] for x in g]):.3f} | {np.mean([x['err_w'] for x in g]):.3f} |")
    its = [o["iters_to_1e-8"] for o in ogd if o["iters_to_1e-8"]]
    md += ["", f"OGD (Prop. 6): {len(ogd)} task updates with rho>0 (first 100 tasks, seeds {seeds}); reached 1e-8 of the ICL"
           f" solution in {len(its)}/{len(ogd)}; iterations median {np.median(its) if its else 'n/a'}, max {max(its) if its else 'n/a'};"
           f" worst final distance {max(o['final'] for o in ogd):.1e}.",
           f"Prop. 4 (multitask stationarity, 10 random weightings): max relative gradient {max(prop4):.1e}.",
           f"Example 1 (parallel disjoint G_1, G_2): w unchanged = {example1['w_unchanged']}, gap certificate = {example1['gap']:.3f}."]
    write("E1", {"rows": rows, "trajectories": trajs, "ogd": ogd, "prop4": prop4, "example1": example1}, md)


# ---------------------------------------------------------------------------------------------------------------------
# E1b — long-horizon numerical drift when new directions keep arriving (late novelty)
# ---------------------------------------------------------------------------------------------------------------------
def e1b(seeds, T=1000, n=64):
    ckpts = [25, 50, 100, 200, 300, 500, 700, 1000]
    rows = []
    variants = {
        "span-literal": lambda dt: ICLRegressionSpan(n, 2, dt, TolConfig(c_drift=0.0)),
        "span-safe": lambda dt: ICLRegressionSpan(n, 2, dt, TolConfig(c_drift=8.0)),
        "null-safe": lambda dt: ICLRegression(n, 2, dt, TolConfig(c_drift=32.0)),
        "span-gram": lambda dt: ICLRegressionSpan(n, 2, dt, TolConfig(c_drift=8.0), anchor="gram"),
    }
    for r_star in (48, 60):
        for seed in seeds:
            d = clr_tasks(T, n, 2, r_star, 2, 16, late_novelty=True, seed=seed, n_test=16)
            E = d["Ustar"]
            refs = {c: joint_minnorm(d["X"][:c], d["Y"][:c]) for c in ckpts}
            for dt in (np.float64, np.float32):
                for vname, mk in variants.items():
                    core = mk(dt)
                    traj, logk = [], 0.0
                    t0 = time.time()
                    for t in range(T):
                        info = core.update(d["X"][t], d["Y"][t])
                        if info.get("rho"):
                            logk += float(np.log1p(info["kappa_step"]))
                        if t + 1 in refs:
                            J = refs[t + 1]
                            w = np.asarray(core.w, np.float64)
                            if hasattr(core, "U"):
                                U = np.asarray(core.U, np.float64)
                                ang = float(np.linalg.norm(U - E @ (E.T @ U), 2)) if U.shape[1] else 0.0
                            else:
                                K = np.asarray(core.K, np.float64)
                                ang = float(np.linalg.norm(E.T @ K, 2)) if K.shape[1] else 0.0
                            Xte = np.vstack(d["Xte"][: t + 1])
                            traj.append({"t": t + 1, "rank": core.rank, "rank_joint": J["rank"], "angle_out": ang,
                                         "sum_log1p_kappa": logk,
                                         "err_w": float(np.linalg.norm(w - J["W"]) / np.linalg.norm(J["W"])),
                                         "pred_err": float(np.max(np.abs(Xte @ (w - J["W"]))) / np.max(np.abs(Xte @ J["W"]))),
                                         "retention": max(float(np.linalg.norm(X @ w - Y) / np.linalg.norm(Y))
                                                          for X, Y in zip(d["X"][: t + 1], d["Y"][: t + 1]))})
                    rows.append({"variant": vname, "dtype": np.dtype(dt).name, "r_star": r_star, "seed": seed,
                                 "spurious_any": int(any(x["rank"] > x["rank_joint"] for x in traj)),
                                 "missed_final": int(traj[-1]["rank"] < traj[-1]["rank_joint"]),
                                 "angle_final": traj[-1]["angle_out"], "err_w": traj[-1]["err_w"],
                                 "pred_err": max(x["pred_err"] for x in traj),
                                 "retention": max(x["retention"] for x in traj),
                                 "us_per_update": 1e6 * (time.time() - t0) / T, "floats": core.n_floats(),
                                 "traj": traj})
            print(f"E1b r*={r_star} seed={seed} done", flush=True)
    # growth model fit (span-safe float64, before any spurious event): log(angle) vs sum log(1 + kappa)
    pts = []
    for r in rows:
        if r["variant"] == "span-safe" and r["dtype"] == "float64":
            for x in r["traj"]:
                if x["rank"] <= x["rank_joint"] and x["angle_out"] > 0:
                    pts.append((x["sum_log1p_kappa"], np.log(x["angle_out"])))
    fit = None
    if len(pts) > 3:
        A = np.array(pts)
        b, a = np.polyfit(A[:, 0], A[:, 1], 1)
        fit = {"slope": float(b), "intercept": float(a), "n": len(pts),
               "corr": float(np.corrcoef(A[:, 0], A[:, 1])[0, 1])}
    md = ["# E1b — long-horizon drift of a sequentially grown basis (late novelty: new directions until task T)", "",
          f"clr_tasks late_novelty, T={T}, n={n}, k=2, 16 samples/task of rank 2, r* in (48, 60); seeds {seeds}. "
          "angle_out = ||(I - E E^T) U||_2 (span forms) or ||E^T K||_2 (null form), E = true r*-dim input subspace: how "
          "far the learned span has drifted OUT of the true row space. spurious = rank ever exceeded the joint rank.", "",
          "| variant | dtype | r* | spurious | missed (final) | angle_out final (median / max) | err_w max | pred_err max | retention max | floats |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["variant"], r["dtype"], r["r_star"]), []).append(r)
    for (v, dt, rs), g in groups.items():
        md.append(f"| {v} | {dt} | {rs} | {np.mean([x['spurious_any'] for x in g]):.2f} | "
                  f"{np.mean([x['missed_final'] for x in g]):.2f} | {np.median([x['angle_final'] for x in g]):.1e} / "
                  f"{max(x['angle_final'] for x in g):.1e} | {max(x['err_w'] for x in g):.1e} | "
                  f"{max(x['pred_err'] for x in g):.1e} | {max(x['retention'] for x in g):.1e} | {g[0]['floats']} |")
    if fit:
        md += ["", f"Growth model (span-safe, float64, points before any spurious event): log(angle_out) = "
               f"{fit['intercept']:.1f} + {fit['slope']:.3f} * sum_s log(1 + kappa_s); corr {fit['corr']:.3f}, n={fit['n']}. "
               "A slope > 0 means multiplicative (compounding) error growth with the number of accepted directions."]
    md += ["", "angle_out trajectory, seed %d, float64 (t: span-literal / span-safe / null-safe / span-gram):" % seeds[0], ""]
    for rs in (48, 60):
        tr = {r["variant"]: r["traj"] for r in rows if r["seed"] == seeds[0] and r["dtype"] == "float64" and r["r_star"] == rs}
        line = [f"r*={rs}:"]
        for i, c in enumerate(ckpts):
            line.append(f"t={c}: " + " / ".join(f"{tr[v][i]['angle_out']:.0e}" for v in variants))
        md.append("- " + "; ".join(line))
    write("E1b", {"rows": rows, "fit": fit}, md)


# ---------------------------------------------------------------------------------------------------------------------
# E2 — continual matrix factorisation (§3.2.2), dual (App. G), Brand ISVD and Oja (App. F)
# ---------------------------------------------------------------------------------------------------------------------
def e2(seeds, T=1000, n=128):
    ckpts = [c for c in (1, 10, 100, 1000, 10000) if c <= T]
    rows = []
    for r_star in (16, 64):
        for seed in seeds:
            c = cmf_tasks(T, n, r_star, cols=5, seed=seed)
            refs = {}
            for k in ckpts:
                Ys = np.hstack(c["Y"][:k])
                refs[k] = orth_basis(Ys, max(Ys.shape) * np.finfo(float).eps * np.linalg.norm(Ys, 2))
            for dt in (np.float64, np.float32):
                u = unit_roundoff(dt)
                variants = {"cmf-literal": ICLMatrixFactorization(n, dt, TolConfig(c_drift=0.0), passes=1),
                            "cmf-safe": ICLMatrixFactorization(n, dt, TolConfig(c_drift=8.0), passes=2)}
                dual = DualCPCA(n, dt, TolConfig(c_drift=8.0))
                brand = BrandISVD(n, dt, TolConfig(c_drift=0.0))
                U_oja = np.linalg.qr(np.random.default_rng(seed + 54321).standard_normal((n, r_star)))[0].astype(dt)  # independent of the stream seed
                traj = {k: [] for k in list(variants) + ["dual", "brand", "oja"]}
                t0 = {k: 0.0 for k in traj}
                for t, Y in enumerate(c["Y"]):
                    for k, M in variants.items():
                        s0 = time.time(); M.update(Y); t0[k] += time.time() - s0
                    s0 = time.time(); dual.update(Y); t0["dual"] += time.time() - s0
                    s0 = time.time(); brand.update(Y); t0["brand"] += time.time() - s0
                    U_oja = oja_step(U_oja, Y.astype(dt), 1.0 / np.linalg.norm(Y, 2) ** 2)
                    if t + 1 in refs:
                        Kj = refs[t + 1]
                        past = c["Y"][: t + 1]

                        def resid(B):
                            B = np.asarray(B, np.float64)
                            return max(float(np.linalg.norm(Yi - B @ (B.T @ Yi)) / np.linalg.norm(Yi)) for Yi in past)
                        for k, M in variants.items():
                            traj[k].append({"t": t + 1, "rank": M.rank, "rank_joint": Kj.shape[1],
                                            "sin": subspace_sin(np.asarray(M.K, np.float64), Kj),
                                            "retention": resid(M.K), "orth": orth_error(M.K), "D": M.drift})
                        B = np.asarray(dual.B, np.float64)
                        traj["dual"].append({"t": t + 1, "rank": dual.rank, "rank_joint": Kj.shape[1],
                                             "sin": subspace_sin(B, np.linalg.svd(Kj, full_matrices=True)[0][:, Kj.shape[1]:]) if B.shape[1] == n - Kj.shape[1] else 1.0,
                                             "retention": max(float(np.linalg.norm(B.T @ Yi) / np.linalg.norm(Yi)) for Yi in past),
                                             "orth": orth_error(dual.B), "D": dual.drift})
                        traj["brand"].append({"t": t + 1, "rank": brand.rank, "rank_joint": Kj.shape[1],
                                              "sin": subspace_sin(np.linalg.qr(np.asarray(brand.U, np.float64))[0], Kj),
                                              "retention": resid(np.linalg.qr(np.asarray(brand.U, np.float64))[0]),
                                              "orth": orth_error(brand.U), "D": 0.0})
                        traj["oja"].append({"t": t + 1, "rank": r_star, "rank_joint": Kj.shape[1],
                                            "sin": subspace_sin(np.asarray(U_oja, np.float64), Kj),
                                            "retention": resid(U_oja), "orth": orth_error(U_oja), "D": 0.0})
                for k, tr in traj.items():
                    fin = tr[-1]
                    rows.append({"variant": k, "dtype": np.dtype(dt).name, "r_star": r_star, "seed": seed,
                                 "rank_err": fin["rank"] - fin["rank_joint"],
                                 "spurious_any": (int(any(x["rank"] > x["rank_joint"] for x in tr))
                                                  if k != "oja" else 0),
                                 "sin": fin["sin"], "retention": max(x["retention"] for x in tr),
                                 "orth": max(x["orth"] for x in tr), "D": fin["D"],
                                 "bound_ok": int(fin["sin"] <= n * u * (fin["D"] + 10)) if k.startswith("cmf") else None,
                                 "us_per_update": 1e6 * t0.get(k, 0.0) / T, "traj": tr})
            print(f"E2 r*={r_star} seed={seed} done", flush=True)
    # Brand's orthogonality claim: 10,000 updates (rank saturates at 16 after ~10 tasks; every later update is a
    # post-multiplication U <- [U Q] U_mid)
    long = []
    T_long = 10000
    for seed in seeds:
        c = cmf_tasks(T_long, n, 16, cols=5, seed=seed + 1000)
        for dt in (np.float64, np.float32):
            b = BrandISVD(n, dt, TolConfig(c_drift=0.0))
            lit = ICLMatrixFactorization(n, dt, TolConfig(c_drift=0.0), passes=1, record=False)
            safe = ICLMatrixFactorization(n, dt, TolConfig(c_drift=8.0), passes=2, record=False)
            tr = []
            for t, Y in enumerate(c["Y"]):
                b.update(Y); lit.update(Y); safe.update(Y)
                if t + 1 in (10, 100, 1000, 3000, 10000):
                    tr.append({"t": t + 1, "brand_orth": orth_error(b.U), "brand_rank": b.rank,
                               "lit_orth": orth_error(lit.K), "lit_rank": lit.rank,
                               "safe_orth": orth_error(safe.K), "safe_rank": safe.rank})
            long.append({"seed": seed, "dtype": np.dtype(dt).name, "traj": tr})
        print(f"E2 long seed={seed} done", flush=True)
    # noise: machine vs noise-calibrated threshold, subspace error vs joint PCA
    noisy = []
    for sig in (1e-3, 1e-2):
        for seed in seeds:
            c = cmf_tasks(T, n, 16, cols=5, noise=sig, seed=seed + 2000)
            Mm = ICLMatrixFactorization(n, tol=TolConfig(c_drift=8.0), passes=2)
            Mn = ICLMatrixFactorization(n, tol=TolConfig(mode="noise", sigma=sig, z=3.0, c_drift=8.0), passes=2)
            tr = []
            for t, Y in enumerate(c["Y"]):
                Mm.update(Y); Mn.update(Y)
                if t + 1 in (1, 10, 100, 1000):
                    Ys = np.hstack(c["Y"][: t + 1])
                    Uj = np.linalg.svd(Ys, full_matrices=False)[0][:, :16]
                    tr.append({"t": t + 1, "rank_machine": Mm.rank, "rank_noise": Mn.rank,
                               "sin_icl_noise": subspace_sin(Mn.K[:, :16], c["Ustar"]) if Mn.rank >= 16 else 1.0,
                               "sin_joint_pca": subspace_sin(Uj, c["Ustar"])})
            noisy.append({"sigma": sig, "seed": seed, "traj": tr})
    md = ["# E2 — continual matrix factorisation (Peng et al. §3.2.2), dual (App. G), Brand ISVD / Oja (App. F)", "",
          f"T={T}, n={n}, 5 columns per task in a random 1-3 dim subspace of an r*-dim U*; seeds {seeds}. "
          "`retention` = max over checkpoints and past tasks of ||(I - K K^T) Y_i||_F / ||Y_i||_F (dual: ||B^T Y_i|| / ||Y_i||).", ""]
    md += ["| variant | dtype | r* | spurious | final rank err (max abs) | sin to joint (max) | retention (max) | orth (max) | us/update |",
           "|---|---|---|---|---|---|---|---|---|"]
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["variant"], r["dtype"], r["r_star"]), []).append(r)
    for (v, dt, rs), g in groups.items():
        md.append(f"| {v} | {dt} | {rs} | {np.mean([x['spurious_any'] for x in g]):.2f} | "
                  f"{max(abs(x['rank_err']) for x in g)} | {max(x['sin'] for x in g):.2e} | "
                  f"{max(x['retention'] for x in g):.2e} | {max(x['orth'] for x in g):.2e} | "
                  f"{np.mean([x['us_per_update'] for x in g]):.0f} |")
    md += ["", f"Orthogonality over {T_long} updates (r*=16, n={n}): max over seeds of ||U^T U - I||", "",
           "| dtype | t | Brand ISVD | ICL literal (1 proj.) | ICL safe (2 proj.) | ranks (B/lit/safe, max) |",
           "|---|---|---|---|---|---|"]
    for dt in ("float64", "float32"):
        L = [x for x in long if x["dtype"] == dt]
        for i, t in enumerate(x["t"] for x in L[0]["traj"]):
            md.append(f"| {dt} | {t} | {max(x['traj'][i]['brand_orth'] for x in L):.2e} | "
                      f"{max(x['traj'][i]['lit_orth'] for x in L):.2e} | {max(x['traj'][i]['safe_orth'] for x in L):.2e} | "
                      f"{max(x['traj'][i]['brand_rank'] for x in L)}/{max(x['traj'][i]['lit_rank'] for x in L)}/"
                      f"{max(x['traj'][i]['safe_rank'] for x in L)} |")
    md += ["", "Noisy CMF (r*=16): rank with machine vs noise-calibrated threshold; subspace error sin(theta) to U* of"
           " ICL (noise threshold) vs joint PCA of all data so far (mean over seeds)", "",
           "| sigma | t | rank machine | rank noise-thr | sin ICL | sin joint PCA |", "|---|---|---|---|---|---|"]
    for sig in (1e-3, 1e-2):
        L = [x for x in noisy if x["sigma"] == sig]
        for i, t in enumerate(x["t"] for x in L[0]["traj"]):
            md.append(f"| {sig:g} | {t} | {np.mean([x['traj'][i]['rank_machine'] for x in L]):.1f} | "
                      f"{np.mean([x['traj'][i]['rank_noise'] for x in L]):.1f} | "
                      f"{np.mean([x['traj'][i]['sin_icl_noise'] for x in L]):.3f} | "
                      f"{np.mean([x['traj'][i]['sin_joint_pca'] for x in L]):.4f} |")
    write("E2", {"rows": rows, "long": long, "noisy": noisy}, md)


# ---------------------------------------------------------------------------------------------------------------------
# E3 — learners through run_stream on a compatible stream
# ---------------------------------------------------------------------------------------------------------------------
def e3(seeds, T=200):
    rows = []
    for seed in seeds:
        s = linear_subspaces(n_tasks=T, noise=0.0, seed=seed)
        fm = FeatureMap("identity", s.in_dim, s.in_dim)
        joint, _ = joint_scores(s, fm, 1e-6)
        makers = [
            ("ICL span (task)", BOUNDARIES, lambda: ICLLearner(fm, s.out_dim, form="span")),
            ("ICL null (task)", BOUNDARIES, lambda: ICLLearner(fm, s.out_dim, form="null")),
            ("ICL span (batch, task-free)", TASK_FREE, lambda: ICLLearner(fm, s.out_dim, granularity="batch")),
            ("ICL span float32", BOUNDARIES, lambda: ICLLearner(fm, s.out_dim, dtype=np.float32)),
            ("ridge lam=1e-6", BOUNDARIES, lambda: AnalyticLearner(fm, s.out_dim, lam=1e-6)),
            ("ridge lam=1", BOUNDARIES, lambda: AnalyticLearner(fm, s.out_dim, lam=1.0)),
            ("Evron projection", BOUNDARIES, lambda: ProjectionLearner(fm, s.out_dim)),
        ]
        for name, setting, mk in makers:
            out, r, probe = run_one(mk(), s, setting, RunConfig(seed=seed), joint=joint)
            out.update({"learner": name, "seed": seed, "all_data_bytes": all_data_bytes(s)})
            rows.append(out)
        print(f"E3 seed={seed} done", flush=True)
    keys = ["acc_final", "acc_final_min", "forgetting_max", "retention_gap_score", "pred_drift", "gap_to_joint_max",
            "zero_shot_mean", "wall_s"]
    for r in rows:
        r["bytes"] = r["resources"].get("persistent_bytes", 0)
    md = ["# E3 — ICL learners through run_stream: linear_subspaces (compatible, noise 0)", "",
          f"T={T}, d=65 (identity + bias), 64 train samples/task in a 4-dim subspace, BOUNDARIES unless noted; "
          f"seeds {seeds}; mean [95% CI].", ""]
    md += agg_table(rows, keys + ["bytes"], ["learner"])
    write("E3", {"rows": rows}, md)


# ---------------------------------------------------------------------------------------------------------------------
# E4 — parameter growth vs tasks vs intrinsic rank; long-horizon plasticity
# ---------------------------------------------------------------------------------------------------------------------
def fresh_diag(make, tasks) -> list[float]:
    out = []
    for t in tasks:
        L = make()
        L.observe(t.x_train, t.y_train)
        L.end_task()
        out.append(t.score(L.predict(t.x_test)))
    return out


def e4(seeds, T=1000):
    rows = []
    cfgs = [(8, False), (16, False), (32, False), (48, True)]
    for r_star, late in cfgs:
        for seed in seeds:
            s = lowrank_stream(T, n=64, k=2, intrinsic_rank=r_star, task_rank=2, n_train=16, n_test=32,
                               late_novelty=late, seed=seed)
            fm = FeatureMap("identity", s.in_dim, s.in_dim)
            for name, mk in (("ICL span", lambda: ICLLearner(fm, s.out_dim, form="span")),
                             ("ICL span-gram", lambda: ICLLearner(fm, s.out_dim, form="span", anchor="gram")),
                             ("ridge lam=1e-6", lambda: AnalyticLearner(fm, s.out_dim, lam=1e-6))):
                out, r, probe = run_one(mk(), s, BOUNDARIES, RunConfig(seed=seed, eval_every=50, curve_points=2))
                pre, dg = pre_scores(r), diag_scores(r)
                last = s.tasks[-100:]
                fr = fresh_diag(mk, last)
                ranks = [x.get("rank") for x in probe.res_traj]
                params = [x.get("n_params_total") for x in probe.res_traj]
                out.update({"learner": name, "seed": seed, "r_star": r_star, "late_novelty": late,
                            "final_rank": ranks[-1] if ranks and ranks[-1] is not None else None,
                            "rank_at": {str(t): ranks[t - 1] for t in (1, 10, 50, 100, 500, 1000) if t <= len(ranks)} if ranks[0] is not None else {},
                            "params_at": {str(t): params[t - 1] for t in (1, 10, 50, 100, 500, 1000) if t <= len(params)},
                            "late_pre_mean": float(np.mean(pre[-100:])), "late_diag_mean": float(np.mean(dg[-100:])),
                            "late_fresh_diag_mean": float(np.mean(fr)),
                            "late_plasticity_ratio": float(np.mean(dg[-100:]) / max(np.mean(fr), 1e-12)),
                            "late_new_info_tasks": int(np.sum(np.array(pre[-100:]) < 1 - 1e-6)),
                            "all_data_bytes": all_data_bytes(s)})
                rows.append(out)
            print(f"E4 r*={r_star} late={late} seed={seed} done", flush=True)
    for r in rows:
        r["bytes"] = r["resources"].get("persistent_bytes", 0)
        r["params"] = r["resources"].get("n_params_total", 0)
    md = ["# E4 — growth vs number of tasks vs intrinsic rank; long-horizon plasticity (T=1000, n=64+1, k=2)", "",
          "Streams: lowrank_stream (inputs of task t in a random 2-dim subspace of a fixed r*-dim subspace; 16 train "
          "samples; noise 0). late = the span available to task t grows linearly to r* at t=T (new directions until "
          "the end). late_* = last 100 tasks: pre = zero-shot score before training, diag = right after, fresh = a new "
          "learner trained on that task alone.", ""]
    md += agg_table(rows, ["final_rank", "params", "bytes", "acc_final_min", "forgetting_max", "pred_drift",
                           "late_pre_mean", "late_diag_mean", "late_plasticity_ratio", "late_new_info_tasks"],
                    ["learner", "r_star", "late_novelty"])
    md += ["", "Rank (= ICL width) after t tasks (seed 0):", ""]
    for r in rows:
        if r["learner"].startswith("ICL") and r["seed"] == seeds[0]:
            md.append(f"- {r['learner']} r*={r['r_star']} late={r['late_novelty']}: {r['rank_at']}  params {r['params_at']}")
    write("E4", {"rows": rows}, md)


# ---------------------------------------------------------------------------------------------------------------------
# E5 — noisy compatible streams: ICL vs relaxed ICL vs ridge vs joint
# ---------------------------------------------------------------------------------------------------------------------
def e5(seeds, T=100):
    rows = []
    for noise in (0.05, 0.2):
        for sub in (4, 8):
            for seed in seeds:
                s = linear_subspaces(n_tasks=T, noise=noise, sub_dim=sub, seed=seed)
                Wstar = np.random.default_rng(seed).standard_normal((s.in_dim, s.out_dim)) / np.sqrt(s.in_dim)
                fm = FeatureMap("identity", s.in_dim, s.in_dim)
                joint, Wj = joint_scores(s, fm, 1e-6)
                makers = [
                    ("ICL span (task)", BOUNDARIES, lambda: ICLLearner(fm, s.out_dim)),
                    ("ICL span (batch)", TASK_FREE, lambda: ICLLearner(fm, s.out_dim, granularity="batch")),
                    ("relaxed ICL (Def. 3)", BOUNDARIES, lambda: RelaxedICLLearner(fm, s.out_dim, sigma=noise)),
                    ("ridge lam=1e-6", BOUNDARIES, lambda: AnalyticLearner(fm, s.out_dim, lam=1e-6)),
                    ("ridge lam=1", BOUNDARIES, lambda: AnalyticLearner(fm, s.out_dim, lam=1.0)),
                ]
                for name, setting, mk in makers:
                    L = mk()
                    out, r, probe = run_one(L, s, setting, RunConfig(seed=seed, curve_points=1), joint=joint)
                    W = L.weights() if hasattr(L, "weights") else (L.w if hasattr(L, "w") else L.stats.W)
                    out["w_err"] = float(np.linalg.norm(np.asarray(W)[:-1] - Wstar) / np.linalg.norm(Wstar))
                    if isinstance(L, ICLLearner):
                        rk = [x.get("rank") for x in probe.res_traj] if probe.res_traj else []
                        out["saturation_task"] = next((i + 1 for i, v in enumerate(rk) if v == fm.dim), None)
                    if isinstance(L, RelaxedICLLearner):
                        out.update({"guarantee_" + k: v for k, v in L.guarantee_report().items()})
                    out.update({"learner": name, "seed": seed, "noise": noise, "sub_dim": sub,
                                "joint_w_err": float(np.linalg.norm(Wj[:-1] - Wstar) / np.linalg.norm(Wstar)),
                                "bytes": out["resources"].get("persistent_bytes", 0)})
                    rows.append(out)
                print(f"E5 noise={noise} sub={sub} seed={seed} done", flush=True)
    md = ["# E5 — noisy compatible streams (linear_subspaces, y noise), T=%d" % T, "",
          "w_err = ||W - W*|| / ||W*|| (bias row excluded); relaxed ICL uses the true noise sigma and the chi^2 slack "
          "(delta=0.05); guarantee_max_ratio = max_i (L_i(w) - c_i) / eps_i over all past tasks (<= 1: guarantee holds).", ""]
    md += agg_table(rows, ["acc_final", "acc_final_min", "forgetting_max", "w_err", "joint_w_err", "saturation_task",
                           "guarantee_max_ratio", "guarantee_inflation_max", "bytes", "wall_s"],
                    ["noise", "sub_dim", "learner"])
    write("E5", {"rows": rows}, md)


# ---------------------------------------------------------------------------------------------------------------------
# E6 — conflicting tasks
# ---------------------------------------------------------------------------------------------------------------------
def e6(seeds, T=100):
    rows = []
    noise = 0.05
    for context in ("none", "onehot"):
        for seed in seeds:
            s = mechanism_regression(n_tasks=T, in_dim=16, n_mech=5, context=context, noise=noise, seed=seed)
            fm = FeatureMap("identity", s.in_dim, s.in_dim)
            joints = {"identity": joint_scores(s, fm, 1e-6)[0]}
            makers = [("ICL null (identity)", "identity", lambda: ICLLearner(fm, s.out_dim, form="null")),
                      ("relaxed ICL (identity)", "identity", lambda: RelaxedICLLearner(fm, s.out_dim, sigma=noise)),
                      ("ridge lam=1e-6 (identity)", "identity", lambda: AnalyticLearner(fm, s.out_dim, lam=1e-6))]
            if context == "onehot":
                pe = ProductEncoder(16, 5, FeatureMap("identity", 16, 16))
                joints["product"] = joint_scores(s, pe, 1e-6)[0]
                makers += [("ICL null (product enc.)", "product", lambda: ICLLearner(pe, s.out_dim, form="null")),
                           ("ridge lam=1e-6 (product enc.)", "product", lambda: AnalyticLearner(pe, s.out_dim, lam=1e-6))]
            for name, enc, mk in makers:
                L = mk()
                out, r, probe = run_one(L, s, BOUNDARIES, RunConfig(seed=seed, curve_points=1), joint=joints[enc])
                if isinstance(L, ICLLearner) and L.form == "null":
                    flags = []
                    for i, lg in enumerate(L.core.log):
                        thr = chi2_slack(noise, lg["task_rank"] * s.out_dim, i + 1, 0.05)
                        flags.append(lg["gap"] > thr)
                    out["conflict_flag_frac"] = float(np.mean(flags))
                    out["first_flag_task"] = next((i for i, f in enumerate(flags) if f), None)
                if isinstance(L, RelaxedICLLearner):
                    rep = L.guarantee_report()
                    out["inflation_max"] = rep.get("inflation_max")
                    out["guarantee_max_ratio"] = rep.get("max_ratio")
                out.update({"learner": name, "seed": seed, "context": context,
                            "bytes": out["resources"].get("persistent_bytes", 0)})
                rows.append(out)
            print(f"E6 context={context} seed={seed} done", flush=True)
    md = ["# E6 — conflicting tasks (mechanism_regression, 5 recurring linear mechanisms, noise 0.05, T=%d)" % T, "",
          "context=none: identical input distributions, different mechanisms -> the shared-multitask-model assumption "
          "fails; context=onehot: the mechanism id is appended to x. conflict_flag_frac = fraction of tasks whose ICL "
          "certificate gap L_t(w_t) - c_t exceeds the chi^2 noise slack.", ""]
    md += agg_table(rows, ["acc_final", "acc_final_min", "forgetting_max", "learning_acc", "gap_to_joint_mean",
                           "conflict_flag_frac", "inflation_max", "guarantee_max_ratio", "bytes"], ["context", "learner"])
    write("E6", {"rows": rows}, md)


# ---------------------------------------------------------------------------------------------------------------------
# E7 — capacity / saturation / plasticity loss (random facts)
# ---------------------------------------------------------------------------------------------------------------------
def e7(seeds, T=100):
    rows = []
    for feat in ("identity", "relu256"):
        for seed in seeds:
            s = random_facts(n_tasks=T, facts_per_task=10, in_dim=64, seed=seed)
            fm = FeatureMap("identity", 64, 64) if feat == "identity" else FeatureMap("relu", 64, 256, seed=seed + 7)
            joint, _ = joint_scores(s, fm, 1e-6)
            makers = [("ICL span", lambda: ICLLearner(fm, s.out_dim)),
                      ("ridge lam=1e-6", lambda: AnalyticLearner(fm, s.out_dim, lam=1e-6)),
                      ("ridge lam=1", lambda: AnalyticLearner(fm, s.out_dim, lam=1.0)),
                      ("Evron projection", lambda: ProjectionLearner(fm, s.out_dim))]
            for name, mk in makers:
                L = mk()
                out, r, probe = run_one(L, s, BOUNDARIES, RunConfig(seed=seed, curve_points=1), joint=joint)
                fin, dg = r.R[-1], diag_scores(r)
                fr = fresh_diag(mk, s.tasks[-20:])
                out.update({"learner": name, "seed": seed, "features": feat, "d": fm.dim,
                            "frac_tasks_retained_099": float(np.mean(fin > 0.99)),
                            "late_diag_mean": float(np.mean(dg[-20:])), "late_fresh_diag": float(np.mean(fr)),
                            "late_plasticity_ratio": float(np.mean(dg[-20:]) / max(np.mean(fr), 1e-12)),
                            "first_task_final": float(fin[0]), "last_task_final": float(fin[-1])})
                if isinstance(L, ICLLearner):
                    rk = [x.get("rank") for x in probe.res_traj]
                    out["saturation_task"] = next((i + 1 for i, v in enumerate(rk) if v == fm.dim), None)
                rows.append(out)
            print(f"E7 feat={feat} seed={seed} done", flush=True)
    md = ["# E7 — capacity and saturation: random_facts (T=%d tasks x 10 facts, in_dim 64)" % T, "",
          "Test set = training set (a fact is retained or not); score = R^2 per task. late_* = last 20 tasks.", ""]
    md += agg_table(rows, ["acc_final", "acc_final_min", "frac_tasks_retained_099", "forgetting_max",
                           "first_task_final", "last_task_final", "late_diag_mean", "late_plasticity_ratio",
                           "saturation_task"], ["features", "learner"])
    write("E7", {"rows": rows}, md)


# ---------------------------------------------------------------------------------------------------------------------
# E8 — compositional generalisation with a fixed nonlinear encoder feeding an ICL layer
# ---------------------------------------------------------------------------------------------------------------------
def e8(seeds, T=100):
    rows = []
    for seed in seeds:
        full = compositional_nonlinear(n_tasks=T, n_heldout=20, seed=seed)
        s, held = split_heldout(full)
        encs = {"relu512[x,c]": FeatureMap("relu", s.in_dim, 512, seed=seed + 11),
                "product c(x)relu64(x)": ProductEncoder(8, 8, FeatureMap("relu", 8, 64, seed=seed + 11))}
        for ename, fm in encs.items():
            joint, Wj = joint_scores(s, fm, 1e-3)
            joint1, Wj1 = joint_scores(s, fm, 1.0)
            makers = [("ICL span machine", lambda: ICLLearner(fm, s.out_dim)),
                      ("ICL span-gram machine", lambda: ICLLearner(fm, s.out_dim, anchor="gram")),
                      ("ICL span rel=0.03", lambda: ICLLearner(fm, s.out_dim, tol=TolConfig(mode="relative", rel=0.03, c_drift=8.0))),
                      ("ICL span rel=0.1", lambda: ICLLearner(fm, s.out_dim, tol=TolConfig(mode="relative", rel=0.1, c_drift=8.0))),
                      ("ridge lam=1e-3", lambda: AnalyticLearner(fm, s.out_dim, lam=1e-3)),
                      ("ridge lam=1", lambda: AnalyticLearner(fm, s.out_dim, lam=1.0))]
            for name, mk in makers:
                L = mk()
                out, r, probe = run_one(L, s, BOUNDARIES, RunConfig(seed=seed, curve_points=2, eval_every=5),
                                        joint=joint1, held=held)
                if isinstance(L, ICLLearner):
                    rk = [x.get("rank") for x in probe.res_traj]
                    out["final_rank"] = rk[-1]
                    out["saturation_task"] = next((i + 1 for i, v in enumerate(rk) if v == fm.dim), None)
                out.update({"learner": name, "encoder": ename, "seed": seed, "d": fm.dim,
                            "joint_heldout_mean": float(np.mean([t.score(fm(t.x_test) @ Wj) for t in held])),
                            "joint1_heldout_mean": float(np.mean([t.score(fm(t.x_test) @ Wj1) for t in held])),
                            "joint1_acc": float(np.mean(joint1)),
                            "bytes": out["resources"].get("persistent_bytes", 0)})
                rows.append(out)
        print(f"E8 seed={seed} done", flush=True)
    md = ["# E8 — unseen combinations: compositional_nonlinear (T=%d train tasks + 20 held-out combos), fixed encoder + ICL layer" % T, "",
          "heldout = mean R^2 on held-out combinations (never trained) with the final model; joint1 / joint = joint "
          "ridge (lam=1 / 1e-3) on all training tasks (eval every 5 tasks). rel = energy threshold: only directions with singular value > rel*||Z_t|| "
          "become constraints (bounded-forgetting relaxation, DERIVATIONS §D5).", ""]
    md += agg_table(rows, ["acc_final", "acc_final_min", "forgetting_max", "heldout_mean", "joint1_acc",
                           "joint1_heldout_mean", "joint_heldout_mean", "final_rank", "saturation_task", "bytes",
                           "wall_s"], ["encoder", "learner"])
    write("E8", {"rows": rows}, md)


EXPS = {"E1": e1, "E1b": e1b, "E2": e2, "E3": e3, "E4": e4, "E5": e5, "E6": e6, "E7": e7, "E8": e8}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=sorted(EXPS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    t0 = time.time()
    EXPS[a.exp](a.seeds)
    print(f"[{a.exp}] wall {time.time() - t0:.1f}s")
