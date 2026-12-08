"""E3 — generalisation, plasticity, transfer: PSM vs AnalyticLearner (random features) vs dense MLP + replay.

Streams (>= 100 task shifts):
  comp   compositional_nonlinear(T=200, held-out combinations evaluated zero-shot at the end)
  ci     gaussian_class_incremental(T=100 tasks x 2 classes = 200 classes, single head, task-agnostic)
  mech   mechanism_regression(T=200, K=5 recurring mechanisms, one-hot context)
Learners: psm_bitwise (grow), psm_none, psm_nullspace, analytic_m (bytes-matched), analytic_1k (d=1024),
          mlp_m (bytes-matched MLP+replay), mlp_f (active-FLOPs-matched MLP+replay); each also run 'fresh'.

usage: python exp_general.py --stream comp --learner psm_bitwise --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "..", "src")))

from slotmem import SlotMemLearner  # noqa: E402
from tracker import Tracked  # noqa: E402
from clr.analytic import AnalyticLearner, FeatureMap  # noqa: E402
from clr.core import BOUNDARIES, RunConfig, run_stream  # noqa: E402
from clr.metrics import summarize, diag_scores, pre_scores  # noqa: E402
from clr import streams as S  # noqa: E402

RES = os.path.join(_HERE, "results")

PSM_HP = {  # chosen on seed 100 with T=40/25 (tune_general.py, results/tune_*), never on evaluation seeds 0-2
    "comp": dict(n_sub=128, heads=8, k=8, tau=1.0, lam=1.0, refit_sweeps=2, verify_tol=0.25, protect_budget=8),
    "ci": dict(n_sub=64, heads=4, k=8, tau=0.1, lam=1e-2, refit_sweeps=2, verify_tol=0.0, protect_budget=4),
    "mech": dict(n_sub=128, heads=8, k=8, tau=1.0, lam=1.0, refit_sweeps=2, verify_tol=0.25, protect_budget=8),
}
EPOCHS = {"comp": 1, "ci": 1, "mech": 1}


def make_stream(name: str, seed: int, T: int = 0):
    if name == "comp":
        st = S.compositional_nonlinear(n_tasks=T or 200, in_dim=8, out_dim=2, n_mech=8, k_active=2, n_train=64,
                                       n_test=128, n_heldout=20, seed=seed)
        return S.split_heldout(st)
    if name == "ci":
        return S.gaussian_class_incremental(n_tasks=T or 100, classes_per_task=2, in_dim=32, seed=seed), []
    if name == "mech":
        return S.mechanism_regression(n_tasks=T or 100, in_dim=16, out_dim=2, n_mech=5, context="onehot", seed=seed), []
    raise ValueError(name)


def psm_factory(stream_name: str, st, seed: int, mode: str, hp_over: dict | None = None):
    hp = dict(PSM_HP[stream_name])
    if hp_over:
        hp.update(hp_over)
    cls = st.kind == "classification"
    return lambda: SlotMemLearner(st.in_dim, st.out_dim, classification=cls, mode=mode, grow=(mode == "bitwise"),
                                  rho_seal=0.5, max_banks=16, seed=seed, protect_policy="verified", **hp)


def psm_bytes(stream_name: str, st, seed: int) -> int:
    return psm_factory(stream_name, st, seed, "bitwise")().resources()["persistent_bytes"]


def make_learner(stream_name: str, st, lname: str, seed: int, match_bytes: int):
    cls = st.kind == "classification"
    if lname.startswith("psm_"):
        return psm_factory(stream_name, st, seed, lname[4:])
    if lname == "analytic_m":
        d = max(16, int((-st.out_dim + np.sqrt(st.out_dim ** 2 + 4 * match_bytes / 8.0)) / 2))
        d = min(d, 1536)          # compute cap (O(d^3) solves on a shared CPU lane); reported in the name
        return lambda: AnalyticLearner(FeatureMap("relu", st.in_dim, d - 1, seed=seed), st.out_dim, lam=1.0,
                                       classification=cls, name=f"analytic[relu{d},bytes-matched]")
    if lname == "analytic_1k":
        return lambda: AnalyticLearner(FeatureMap("relu", st.in_dim, 1023, seed=seed), st.out_dim, lam=1.0,
                                       classification=cls, name="analytic[relu1024]")
    from baselines import MLPReplay
    if lname == "mlp_m":
        h, buf = MLPReplay.size_for_bytes(st.in_dim, st.out_dim, match_bytes, classification=cls)
        return lambda: MLPReplay(st.in_dim, st.out_dim, classification=cls, hidden=h, buffer=buf, lr=1e-3, steps=4,
                                 seed=seed, name=f"MLP+replay[h={h},buf={buf},bytes-matched]")
    if lname == "mlp_f":
        # active FLOPs matched to PSM (query + key scoring + value read), buffer = same bytes budget minus params
        L = psm_factory(stream_name, st, seed, "bitwise")()
        target = L.resources()["active_flops"] / 2
        h = 8
        while st.in_dim * h + h * h + h * st.out_dim < target:
            h += 8
        n_p = st.in_dim * (h + 1) + h * (h + 1) + (h + 1) * st.out_dim
        buf = max(1, int((match_bytes - 12 * n_p) / (4 * (st.in_dim + (1 if cls else st.out_dim)))))
        return lambda: MLPReplay(st.in_dim, st.out_dim, classification=cls, hidden=h, buffer=buf, lr=1e-3, steps=4,
                                 seed=seed, name=f"MLP+replay[h={h},buf={buf},flops-matched]")
    raise ValueError(lname)


def psm_diagnostics(L: SlotMemLearner, st) -> dict:
    """certified fraction and routing mass on own-task slots, per task, on the final state."""
    cert, route = [], []
    N = L.banks[0].addr.N
    for i, task in enumerate(st.tasks):
        X = task.x_test
        cert.append(float(L.certified(X).mean()) if L.mode == "bitwise" else 0.0)
        if i < len(L.task_write_sets):
            W = L.task_write_sets[i]
            _, gates, addrs = L._forward(X, need_addr=True)
            mass = np.zeros(len(X))
            for bi, (idx, w, _) in enumerate(addrs):
                hit = np.isin(idx + bi * N, W)
                mass += gates[:, bi] * (w * hit).sum((1, 2))
            tot = sum(gates[:, bi] * L.heads for bi in range(len(addrs)))
            route.append(float((mass / np.maximum(tot, 1)).mean()))
    return {"certified_frac_mean": float(np.mean(cert)), "certified_frac_by_task_decile":
            [float(np.mean(c)) for c in np.array_split(np.array(cert), 10)],
            "routing_own_mass_mean": float(np.mean(route)) if route else None,
            "routing_own_mass_by_decile": [float(np.mean(c)) for c in np.array_split(np.array(route), 10)]
            if route else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", required=True)
    ap.add_argument("--learner", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_fresh", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--hp", default="", help="json overrides for PSM hyper-parameters (tuning only)")
    ap.add_argument("--T", type=int, default=0, help="override number of tasks (tuning only)")
    a = ap.parse_args()
    st, held = make_stream(a.stream, a.seed, a.T)
    mb = psm_bytes(a.stream, st, a.seed)
    hp_over = json.loads(a.hp) if a.hp else None
    if a.learner.startswith("psm_") and hp_over:
        fac = psm_factory(a.stream, st, a.seed, a.learner[4:], hp_over)
    else:
        fac = make_learner(a.stream, st, a.learner, a.seed, mb)
    cfg = RunConfig(epochs=EPOCHS[a.stream], eval_every=max(1, len(st.tasks) // 10), curve_points=4, seed=a.seed)
    L = fac()
    tr = Tracked(L, max_probes=5000, seed=a.seed)
    t0 = time.time()
    r = run_stream(tr, st, BOUNDARIES, cfg, on_row=lambda t, row: tr.check(t))
    fresh = None
    if not a.no_fresh:
        from baselines import Fresh
        fresh = run_stream(Fresh(fac), st, BOUNDARIES, cfg)
    s = summarize(r, fresh=fresh)
    out = {"args": vars(a), "stream": st.name, "learner": L.name, "match_bytes": mb,
           "summary": {k: v for k, v in s.items() if k != "resources_final"}, "resources": r.resources[-1],
           "probe_log": tr.log, "R": r.R.tolist(), "eval_rows": r.eval_rows,
           "diag": diag_scores(r).tolist(), "pre": pre_scores(r).tolist(), "wall_s": time.time() - t0}
    if fresh is not None:
        out["fresh_diag"] = diag_scores(fresh).tolist()
        out["fresh_pre"] = pre_scores(fresh).tolist()
    if held:
        out["heldout_scores"] = [float(t.score(L.predict(t.x_test))) for t in held]
        out["heldout_mean"] = float(np.mean(out["heldout_scores"]))
        # reference: same learner type trained jointly-in-order is what we have; also score a fresh learner
        # trained on the held-out task itself (upper reference for 'learning it directly')
        direct = []
        for t in held:
            Lf = fac()
            for xb, yb in t.train_batches(32, np.random.default_rng(a.seed), cfg.epochs):
                Lf.observe(xb, yb)
            direct.append(float(t.score(Lf.predict(t.x_test))))
        out["heldout_direct_fresh_mean"] = float(np.mean(direct))
    if isinstance(L, SlotMemLearner):
        out["psm"] = psm_diagnostics(L, st)
        out["psm_stats"] = {k: v for k, v in L.stats.items() if k not in ("blocked_by_task", "locked_frac_by_task")}
        out["blocked_by_task"] = L.stats["blocked_by_task"]
        out["locked_frac_by_task"] = L.stats["locked_frac_by_task"]
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, f"general_{a.stream}_{a.learner}_s{a.seed}{a.tag}.json")
    with open(path, "w") as f:
        json.dump(out, f, default=float)
    keys = ["acc_final", "acc_final_min", "learning_acc", "forgetting_mean", "forgetting_max", "zero_shot_mean",
            "plasticity_late_vs_fresh", "fwt_vs_fresh_zero_shot"]
    print("RESULT", a.stream, a.learner, a.seed, {k: round(s[k], 4) for k in keys if k in s},
          "heldout", out.get("heldout_mean"), "direct", out.get("heldout_direct_fresh_mean"),
          "bytes", r.resources[-1].get("persistent_bytes"), "probe", tr.log[-1] if tr.log else None,
          "psm", out.get("psm"), "wall", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
