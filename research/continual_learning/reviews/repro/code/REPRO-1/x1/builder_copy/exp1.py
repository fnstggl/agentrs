"""Exp1 (low-dimensional domain-incremental stream, 100 task shifts with recurrence).
2x2 factorial {dense, sparse} features x {SGD, exact} operator + MLP baselines (sequential, replay, joint).
Also: joint-ridge equivalence, task-order invariance and fresh-process restart checks for AEN-0.
Usage: exp1.py <seed>   (hyper-parameters fixed from dev_tune_exp1.py on dev seed 100)"""
import os
import subprocess
import sys
import time

import numpy as np

HERE = "/workspace/agentrs-wt-clr/research/continual_learning/proposals/X1/proto"  # REPRO-1: builder proto dir (imports, restart_check.py)
sys.path.insert(0, HERE)
from aen import AEN, TilingFamily, joint_ridge_reference  # noqa: E402
from baselines import MLPLearner, RFExact, RFSGD, TileSGD, train_joint_mlp  # noqa: E402
from common import eval_all, metrics, run_stream, save_json  # noqa: E402
from streams import stream_lowdim  # noqa: E402

seed = int(sys.argv[1])
only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
S = stream_lowdim(seed)
tasks, d = S["tasks"], S["d"]
T = len(tasks)
yvar = float(np.var(np.concatenate([t["ytr"] for t in tasks])))
X = np.concatenate([t["Xtr"] for t in tasks]); y = np.concatenate([t["ytr"] for t in tasks])
out = {"seed": seed, "yvar": yvar, "n_tasks": T, "n_train_total": int(len(y)), "methods": {}}
P = dict(widths_S=[0.5, 0.25, 0.125], widths_L=[0.5, 0.25, 0.125, 0.0625], L=4, lam=1.0,
         rf_ls=None, rf_lam=None, tile_eta=None, mlp_lr=1e-3, rfsgd_lr=None)
P.update(dict(rf_ls=float(os.environ.get("RF_LS", "0.2")), rf_lam=float(os.environ.get("RF_LAM", "1e-3")),
              tile_eta=float(os.environ.get("TILE_ETA", "1.0")), rfsgd_lr=float(os.environ.get("RFSGD_LR", "1e-2")),
              hat_widths=[float(v) for v in os.environ.get("HAT_WIDTHS", "0.5,0.25,0.125").split(",")],
              hat_lam=float(os.environ.get("HAT_LAM", "0.1"))))
out["hparams"] = P


def fam(widths, kind="tile"):
    return TilingFamily("base", np.eye(d), np.zeros(d), np.ones(d), widths, P["L"] if kind == "tile" else 1,
                        seed=seed * 101 + 1, kind=kind)


def record(name, learner, track=None):
    if only and name not in only:
        return None
    t0 = time.time()
    R, dt = run_stream(learner, tasks, after_task=track)
    m = metrics(R, yvar); m["sec"] = time.time() - t0
    if hasattr(learner, "memory"):
        m["memory"] = learner.memory()
    m["R"] = R
    out["methods"][name] = m
    print(name, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items() if k not in ("R",)}, flush=True)
    return learner


# ---- AEN-0 (sparse x exact), with growth tracking: tile (piecewise-constant) S/L and hat (multilinear) bases
for tag, widths, kind, lam in [("S", P["widths_S"], "tile", P["lam"]), ("L", P["widths_L"], "tile", P["lam"]),
                               ("hat", P["hat_widths"], "hat", P["hat_lam"])]:
    model = AEN([fam(widths, kind)], lam=lam, keep_log=True)
    growth = []
    record(f"AEN0_{tag}", model, track=lambda t, m=model, g=growth: g.append(
        (t, m.n_feat, int(m.memory()["A_nnz_upper"]), int(m.memory()["log_floats"]))))
    if f"AEN0_{tag}" not in out["methods"]:
        continue
    out["methods"][f"AEN0_{tag}"]["growth"] = growth
    # (a) equivalence with joint ridge on all data, computed by an independent path (batch design + LU)
    Xte = [t["Xte"] for t in tasks]
    ref, lsqr_info = joint_ridge_reference(model, X, y, Xte)
    inc = [model.predict(x) for x in Xte]
    diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ref, inc))
    scale = max(float(np.max(np.abs(a))) for a in ref)
    # (b) order invariance: same data, tasks presented in a random different order
    perm = np.random.default_rng(seed + 999).permutation(T)
    m2 = AEN([fam(widths, kind)], lam=lam)
    for i in perm:
        m2.observe(tasks[i]["Xtr"], tasks[i]["ytr"])
    diff_order = max(float(np.max(np.abs(m2.predict(x) - b))) for x, b in zip(Xte, inc))
    # (c) restart: save evidence, reload in a fresh process, re-derive weights, compare
    st = os.path.join(os.environ["REPRO_OUT"], f"exp1_aen0{tag}_state_seed{seed}.npz")
    pr = os.path.join(os.environ["REPRO_OUT"], f"exp1_aen0{tag}_probe_seed{seed}.npz")
    rc = os.path.join(os.environ["REPRO_OUT"], f"exp1_aen0{tag}_restart_seed{seed}.json")
    model.save(st)
    np.savez(pr, X=np.concatenate(Xte), pred=np.concatenate(inc), f=np.concatenate([t["fte"] for t in tasks]))
    subprocess.run([sys.executable, os.path.join(HERE, "restart_check.py"), st, pr, rc], check=True,
                   capture_output=True)
    import json
    restart = json.load(open(rc))
    os.remove(st); os.remove(pr)
    out["methods"][f"AEN0_{tag}"]["checks"] = {"joint_ridge_max_abs_diff": diff, "pred_scale": scale,
                                               "order_perm_max_abs_diff": diff_order, "restart": restart,
                                               "last_solve": model.last_solve_info,
                                               "lsqr": lsqr_info}
    print("checks", out["methods"][f"AEN0_{tag}"]["checks"], flush=True)

# ---- sparse x SGD
record("TileSGD_L", TileSGD([fam(P["widths_L"])], seed=seed, eta=P["tile_eta"]))
# ---- dense x exact (memory-matched to AEN0_S and AEN0_L evidence) and dense x SGD
for D in (675, 1478):
    record(f"RFExact_D{D}", RFExact(d, D, P["rf_ls"], P["rf_lam"], seed=seed))
record("RFSGD_D1478", RFSGD(d, 1478, P["rf_ls"], seed=seed, lr=P["rfsgd_lr"]))
# ---- dense learned features: MLP
record("MLP_seq", MLPLearner(d, seed=seed, lr=P["mlp_lr"]))
record("MLP_replay1k", MLPLearner(d, seed=seed, lr=P["mlp_lr"], replay_size=1000))
record("MLP_replayAll", MLPLearner(d, seed=seed, lr=P["mlp_lr"], replay_size=len(y)))
if not only or "MLP_joint" in only:
    t0 = time.time()
    pj = train_joint_mlp(d, X, y, seed=seed, steps=40000)
    e = eval_all(pj, tasks)
    out["methods"]["MLP_joint"] = {"final_mse_mean": float(np.mean(e)), "final_mse_worst": float(np.max(e)),
                                   "final_nmse_mean": float(np.mean(e) / yvar), "sec": time.time() - t0,
                                   "note": "offline joint training on all data (reference, not a CL method)"}
    print("MLP_joint", out["methods"]["MLP_joint"], flush=True)

save_json(out, os.path.join(os.environ["REPRO_OUT"], f"exp1_seed{seed}{'_' + '-'.join(only) if only else ''}.json"))
