"""RES-G solver study (DIRECTIVE Part 5 §14 solver list): every solver of clr.components.solvers on E-B1 dev episodes,
E-A1-like conditioning and sparse / routed feature conditions; error vs a long-double-refined reference, cost, memory,
label (exact / exact-to-tol / approximate). Resumable: one JSON line per (condition, solver) in
results/RES-G/solvers/rows.jsonl; a condition already complete (marker line) is skipped.

Run (from research/continual_learning):
  PYTHONPATH=src taskset -c 48 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /workspace/venvs/clr/bin/python experiments/RES-G-SOLVERS/run.py
"""
import json
import os
import sys
import time
import traceback

import numpy as np

from clr.bench import make
from clr.components.solvers import SolverNotConverged, make_solver, reference_ridge

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "RES-G", "solvers")
ROWS = os.path.join(OUT, "rows.jsonl")


def solver_specs(d: int) -> list:
    q = max(4, d // 4)
    return [{"kind": "cholesky"}, {"kind": "incremental_qr"}, {"kind": "sqrt_rls_potter"},
            {"kind": "woodbury", "innovation": True, "per_sample": False, "symmetrize": True},
            {"kind": "woodbury", "innovation": True, "per_sample": False, "symmetrize": False},
            {"kind": "woodbury", "innovation": True, "per_sample": True, "symmetrize": True},
            {"kind": "woodbury", "innovation": True, "per_sample": True, "symmetrize": False},
            {"kind": "woodbury", "innovation": False, "per_sample": False, "symmetrize": True},
            {"kind": "woodbury", "innovation": False, "per_sample": False, "symmetrize": False},
            {"kind": "sparse_direct"}, {"kind": "pcg", "rtol": 1e-10},
            {"kind": "block_diagonal", "block": 16}, {"kind": "truncated_eig", "rank": q},
            {"kind": "nystrom", "m": q}, {"kind": "frequent_directions", "ell": q}]


# ---------------------------------------------------------------------------------------------------------------------
# Conditions: (key, chunks of (Z, Y), probes {name: Z}, extra)
# ---------------------------------------------------------------------------------------------------------------------
def eb1(preset_cfg: dict, seed: int):
    ep = make("E-B1", preset_cfg, seed)
    chunks = [(e["x"], e["y"]) for e in ep.train_events]
    low = [c for c in ep.capabilities if c.private.get("low_energy_task")]
    probes = {"span": ep.capability("span").splits["sealed"][0],
              "low_energy_unit": np.concatenate([c.splits["unit_probe"][0] for c in low]) if low else None}
    truth = {"span": ep.capability("span").private["oracle"]["sealed"],
             "low_energy_unit": np.concatenate([c.private["oracle"]["unit_probe"] for c in low]) if low else None}
    return chunks, probes, truth, {"d": ep.in_dim, "k": ep.out_dim, "n": ep.n_train_samples(),
                                   "total_rank": ep.private["total_rank"]}


def synth(n: int, d: int, kappa: float, seed: int, chunk: int = 32):
    r = np.random.default_rng(seed)
    U = np.linalg.qr(r.standard_normal((d, d)))[0]
    s = np.geomspace(1.0, 1.0 / np.sqrt(kappa), d)
    Z = (r.standard_normal((n, d)) * s) @ U.T
    Wt = r.standard_normal((d, 3))
    Y = Z @ Wt + 0.01 * r.standard_normal((n, 3))
    Zt = (r.standard_normal((1000, d)) * s) @ U.T
    chunks = [(Z[a:a + chunk], Y[a:a + chunk]) for a in range(0, n, chunk)]
    return chunks, {"heldout": Zt}, {"heldout": Zt @ Wt}, {"d": d, "k": 3, "n": n, "kappa_target": kappa}


def wta_features(X: np.ndarray, P: np.ndarray, k: int) -> np.ndarray:
    H = X @ P
    idx = np.argpartition(-H, k - 1, axis=1)[:, :k]
    Z = np.zeros_like(H)
    rows = np.arange(len(X))[:, None]
    Z[rows, idx] = 1.0
    return Z


def routed_features(X: np.ndarray, R: np.ndarray, Wb: np.ndarray, bb: np.ndarray) -> np.ndarray:
    bits = (X @ R > 0).astype(int)
    r = bits @ (1 << np.arange(R.shape[1]))
    phi = np.maximum(0.0, X @ Wb + bb)
    B, b = 2 ** R.shape[1], Wb.shape[1]
    Z = np.zeros((len(X), B * b))
    for i in range(len(X)):
        Z[i, r[i] * b:(r[i] + 1) * b] = phi[i]
    return Z


def sparse_cond(kind: str, seed: int):
    ep = make("E-B1", {}, seed)
    rs = np.random.default_rng(1000 + seed)
    X = np.concatenate([e["x"] for e in ep.train_events])
    Y = np.concatenate([e["y"] for e in ep.train_events])
    Xs = ep.capability("span").splits["sealed"][0]
    Xn = X / np.sqrt((X ** 2).mean())
    Xsn = Xs / np.sqrt((X ** 2).mean())
    if kind == "wta":
        P = rs.standard_normal((ep.in_dim, 512))
        f = lambda A: wta_features(A, P, 16)
    else:
        R = rs.standard_normal((ep.in_dim, 3))
        Wb = rs.standard_normal((ep.in_dim, 16)) / np.sqrt(ep.in_dim)
        bb = rs.standard_normal(16) * 0.5
        f = lambda A: routed_features(A, R, Wb, bb)
    Z, Zs = f(Xn), f(Xsn)
    chunks = [(Z[a:a + 16], Y[a:a + 16]) for a in range(0, len(Z), 16)]
    return chunks, {"span": Zs}, {"span": ep.capability("span").private["oracle"]["sealed"]}, {
        "d": Z.shape[1], "k": Y.shape[1], "n": len(Z), "feature": kind}


def conditions():
    out = []
    for seed in (0, 1):
        for lam in (1e-6, 1e-2):
            out.append((f"EB1-calib|s{seed}|lam{lam:g}", lambda s=seed: eb1({}, s), lam, {"seed": seed}))
    full = dict(d_in=256, out_dim=4, n_tasks=200, new_dims=1, reuse_dims=4, n_low_tasks=20, low_energy=1e-8,
                energy_spread=1e3, n_train=32)
    for lam in (1e-6, 1e-2):
        out.append((f"EB1-full|s0|lam{lam:g}", lambda: eb1(full, 0), lam, {"seed": 0}))
    for seed in (0, 1):
        for kappa in (1e2, 1e6, 1e10):
            for lam in (1e-2, 1.0):
                out.append((f"synth|d64|kappa{kappa:g}|s{seed}|lam{lam:g}",
                            lambda s=seed, kp=kappa: synth(20000, 64, kp, s), lam, {"seed": seed}))
    for kind in ("wta", "routed"):
        out.append((f"sparse-{kind}|s0|lam0.01", lambda kd=kind: sparse_cond(kd, 0), 1e-2, {"seed": 0}))
    return out


def done_keys() -> set:
    if not os.path.exists(ROWS):
        return set()
    keys = set()
    for line in open(ROWS):
        r = json.loads(line)
        if r.get("marker") == "condition_done":
            keys.add(r["condition"])
    return keys


def append(row: dict) -> None:
    with open(ROWS, "a") as f:
        f.write(json.dumps(row, default=float) + "\n")
        f.flush()
        os.fsync(f.fileno())


def score_r2(pred, y):
    y2 = y.reshape(len(y), -1)
    p2 = pred.reshape(len(pred), -1)
    return float(1 - ((p2 - y2) ** 2).mean() / max(((y2 - y2.mean(0)) ** 2).mean(), 1e-300))


def run_condition(key, builder, lam, meta):
    chunks, probes, truth, info = builder()
    d, k = info["d"], info["k"]
    Z = np.concatenate([c[0] for c in chunks])
    Y = np.concatenate([c[1] for c in chunks]).reshape(len(Z), -1)
    t = time.perf_counter()
    Wr, rinfo = reference_ridge(Z, Y, lam)
    t_ref = time.perf_counter() - t
    pr = {n: P @ Wr for n, P in probes.items() if P is not None}
    for spec in solver_specs(d):
        if spec["kind"] in ("truncated_eig", "nystrom") and d > 1024:
            continue
        row = {"condition": key, "lam": lam, **meta, **info, "reference": rinfo, "t_reference_s": t_ref,
               "solver_spec": spec}
        try:
            s = make_solver(spec, d, k, lam)
            row.update(solver=s.name, label=s.label)
            for zc, yc in chunks:
                s.update(zc, yc)
            W = s.solve()
            fin = bool(np.all(np.isfinite(W)))
            row.update(ok=fin, rel_err_W=float(np.linalg.norm(W - Wr) / max(np.linalg.norm(Wr), 1e-300)),
                       t_update_s=s.t_update, t_solve_s=s.t_solve, state_bytes=s.state_bytes(),
                       diagnostics=s.diagnostics())
            for n, P in probes.items():
                if P is None:
                    continue
                p = P @ W
                scale = max(float(np.abs(pr[n]).max()), 1e-300)
                row[f"probe_{n}_max_abs_err"] = float(np.abs(p - pr[n]).max())
                row[f"probe_{n}_rel_err"] = float(np.abs(p - pr[n]).max() / scale)
                row[f"probe_{n}_r2_vs_truth"] = score_r2(p, truth[n])
                row[f"probe_{n}_r2_reference"] = score_r2(pr[n], truth[n])
        except SolverNotConverged as e:
            row.update(ok=False, failure="SolverNotConverged", error=str(e)[:400])
        except Exception as e:  # noqa: BLE001 — recorded, never crashes the study
            row.update(ok=False, failure=type(e).__name__, error=str(e)[:400], tb=traceback.format_exc()[-1500:])
        append(row)
    append({"marker": "condition_done", "condition": key, "time": time.time()})


def main():
    os.makedirs(OUT, exist_ok=True)
    from clr.verify import numerical_env
    with open(os.path.join(OUT, "env.json.tmp"), "w") as f:
        json.dump(numerical_env(), f, indent=1)
    os.replace(os.path.join(OUT, "env.json.tmp"), os.path.join(OUT, "env.json"))
    done = done_keys()
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for key, builder, lam, meta in conditions():
        if key in done or (only and only not in key):
            continue
        t = time.time()
        run_condition(key, builder, lam, meta)
        print(f"[done] {key} {time.time() - t:.1f}s", flush=True)
    with open(os.path.join(OUT, "DONE.json"), "w") as f:
        json.dump({"time": time.time(), "conditions": len(conditions())}, f)


if __name__ == "__main__":
    main()
