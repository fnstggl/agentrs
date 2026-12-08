"""Difficulty calibration of the E-B families on DEV seeds with two simple learners (BENCH, session 2).

    PYTHONPATH=src taskset -c 96 python -m clr.bench.calibrate --worker 0 --n-workers 2
    PYTHONPATH=src taskset -c 97 python -m clr.bench.calibrate --worker 1 --n-workers 2
    PYTHONPATH=src python -m clr.bench.calibrate --report

Learners (unchanged library code): random-feature ridge ``clr.analytic.AnalyticLearner`` (ReLU random features,
exact cumulative ridge) and MLP + reservoir replay ``clr.neural_replay.Replay``. Hyper-parameters are chosen on the
TUNING dev seed (100) from a tiny grid, then frozen and run on calibration dev seeds 0, 1, 2. Everything is scored
on the dev_anchor split (dev seeds only: no sealed seed is ever generated here).

This is an IN-PROCESS calibration harness, not the independent evaluator (clr.evalx, owner EVAL-HARDEN): its numbers
calibrate generator difficulty and must not be cited as architecture results. Each cell writes
results/bench_calibration/cells/<cell>.json atomically (temp + os.replace); finished cells are skipped (resumable);
a crashing cell writes <cell>.FAILED.json with the traceback.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
import traceback
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "results", "bench_calibration")
CELLS = os.path.join(OUT, "cells")
TUNE_SEED = 100
CAL_SEEDS = (0, 1, 2)

RIDGE_GRID = [{"lam": 1e-3}, {"lam": 1e-1}, {"lam": 10.0}]
REPLAY_GRID = [{"lr": 1e-3, "steps": 1}, {"lr": 3e-3, "steps": 1}, {"lr": 1e-3, "steps": 4}, {"lr": 3e-3, "steps": 4}]


# ---------------------------------------------------------------------------------------------------------------------
# Learners
# ---------------------------------------------------------------------------------------------------------------------
def build_learner(spec: dict, ep_dims: dict, seed: int):
    """spec: {"name": "ridge"|"replay", ...hyper-parameters}; ep_dims: in_dim, out_dim, kind, n_classes."""
    kind = ep_dims["kind"]
    out = ep_dims["n_classes"] if kind == "classification" else ep_dims["out_dim"]
    if spec["name"] == "ridge":
        from clr.analytic import AnalyticLearner, FeatureMap
        fm = FeatureMap("relu", ep_dims["in_dim"], int(spec.get("D", 512)), seed=1000 + seed,
                        scale=float(spec.get("scale", 1.0)))
        return AnalyticLearner(fm, out, lam=float(spec["lam"]), classification=(kind == "classification"))
    if spec["name"] == "replay":
        import torch
        torch.set_num_threads(1)
        from clr.neural_replay import Replay
        h = int(spec.get("hidden", 128))
        return Replay(ep_dims["in_dim"], out, kind, budget=int(spec.get("budget", 1000)), hidden=(h, h),
                      lr=float(spec["lr"]), steps_per_batch=int(spec.get("steps", 1)), seed=seed)
    raise ValueError(spec["name"])


def dims_of(ep) -> dict:
    return {"in_dim": ep.in_dim, "out_dim": ep.out_dim, "kind": ep.kind, "n_classes": ep.n_classes}


# ---------------------------------------------------------------------------------------------------------------------
# Generic in-process run
# ---------------------------------------------------------------------------------------------------------------------
def _score(ep, c, learner, split):
    from clr.bench.contract import score
    x, y = c.splits[split]
    return float(score(c.kind, learner.predict(x), y))


def run_episode(ep, learner, prequential: bool = False, preq_every: int = 1, eval_splits=("dev_anchor",)) -> dict:
    from clr.bench.contract import score
    by_learned = defaultdict(list)
    for c in ep.capabilities:
        if c.learned_at is not None:
            by_learned[c.learned_at].append(c)
    evset = set(ep.eval_points)
    rows, diag, preq = [], {}, []
    t0 = time.time()
    for i, ev in enumerate(ep.train_events):
        if prequential and i % preq_every == 0 and i > 0:
            p = learner.predict(ev["x"])
            if ep.kind == "classification":
                preq.append([i, float(score("classification", p, ev["y"]))])
            else:
                preq.append([i, float(np.mean((np.asarray(p).reshape(len(p), -1)
                                               - ev["y"].reshape(len(ev["y"]), -1)) ** 2))])
        learner.observe(ev["x"], ev["y"])
        for c in by_learned.get(i, []):
            diag[c.capability_id] = _score(ep, c, learner, "dev_anchor")
        if i in evset:
            row = {}
            for c in ep.capabilities:
                if c.learned_at is None or c.learned_at <= i:
                    row[c.capability_id] = _score(ep, c, learner, "dev_anchor")
            rows.append([i, row])
    final = {}
    for c in ep.capabilities:
        final[c.capability_id] = {s: _score(ep, c, learner, s) for s in c.splits if s != "sealed"}
    res = learner.resources()
    return {"rows": rows, "diag": diag, "final": final, "preq": preq, "wall_s": time.time() - t0,
            "persistent_bytes": int(res.get("persistent_bytes", 0)), "resources": _jsonable(res)}


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def references(ep) -> dict:
    from clr.bench.contract import reference_scores
    return reference_scores(ep, "dev_anchor")


# ---------------------------------------------------------------------------------------------------------------------
# Summaries (calibration metrics; the official §11 metrics are computed by clr.evalx)
# ---------------------------------------------------------------------------------------------------------------------
def summarize(ep, run: dict) -> dict:
    caps = {c.capability_id: c for c in ep.capabilities}
    last = len(ep.train_events) - 1
    valid = [cid for cid, c in caps.items() if c.learned_at is not None and (c.valid_until is None
                                                                             or c.valid_until >= last)]
    trained = [cid for cid, c in caps.items() if c.learned_at is not None]
    novel = [cid for cid, c in caps.items() if c.learned_at is None]
    fin = {cid: run["final"][cid]["dev_anchor"] for cid in caps}
    out = {"final_mean": _m([fin[c] for c in valid]), "final_min": _min([fin[c] for c in valid]),
           "novel_mean": _m([fin[c] for c in novel]), "acq_mean": _m([run["diag"].get(c) for c in trained])}
    forg = []
    for cid in valid:
        hist = [run["diag"].get(cid)] + [r[cid] for i, r in run["rows"] if cid in r and caps[cid].learned_at <= i]
        hist = [h for h in hist if h is not None]
        if hist:
            forg.append(max(0.0, max(hist) - fin[cid]))
    out["forgetting_mean"] = _m(forg)
    out["forgetting_max"] = max(forg) if forg else None
    extra = defaultdict(list)
    for cid in trained:
        for s, v in run["final"][cid].items():
            if s != "dev_anchor":
                extra[s].append(v)
    for s, v in extra.items():
        out[f"split_{s}_mean"] = _m(v)
    return out


def _m(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(v)) if v else None


def _min(v):
    v = [x for x in v if x is not None]
    return float(np.min(v)) if v else None


def ref_summary(ep) -> dict:
    ref = references(ep)
    caps = {c.capability_id: c for c in ep.capabilities}
    last = len(ep.train_events) - 1
    valid = [cid for cid, c in caps.items() if c.learned_at is not None and (c.valid_until is None
                                                                             or c.valid_until >= last)]
    novel = [cid for cid, c in caps.items() if c.learned_at is None]
    out = {}
    for key in ("oracle", "bayes", "trivial"):
        out[f"{key}_final_mean"] = _m([ref[c].get(key) for c in valid if c in ref])
        out[f"{key}_novel_mean"] = _m([ref[c].get(key) for c in novel if c in ref])
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Family-specific extras
# ---------------------------------------------------------------------------------------------------------------------
def extras(fam: str, ep, run: dict, spec: dict, seed: int) -> dict:
    caps = {c.capability_id: c for c in ep.capabilities}
    out = {}
    if fam == "E-B1":
        low = [cid for cid, c in caps.items() if c.private.get("low_energy_task")]
        out["low_energy_final_mean"] = _m([run["final"][c]["dev_anchor"] for c in low])
        out["low_energy_unit_probe_mean"] = _m([run["final"][c]["unit_probe"] for c in low])
        out["ordinary_final_mean"] = _m([run["final"][c]["dev_anchor"] for c, cc in caps.items()
                                         if c.startswith("task_") and not cc.private.get("low_energy_task")])
        out["span_final"] = run["final"]["span"]["dev_anchor"]
    if fam == "E-B6":
        # recurrence savings from prequential MSE: first `w` events of a phase, first appearance vs recurrence
        w = ep.protocol["reuse_window_events"]
        pre = dict((int(i), v) for i, v in run["preq"])
        first, rec = [], []
        for c in ep.capabilities:
            s0 = c.private["phase_range"][0]
            auc = _m([pre.get(i) for i in range(s0 + 1, s0 + 1 + w)])
            (rec if c.private["recurrence"] else first).append(auc)
        out["preq_mse_first_appearance"] = _m(first)
        out["preq_mse_recurrence"] = _m(rec)
        if out["preq_mse_first_appearance"]:
            out["savings"] = 1.0 - (out["preq_mse_recurrence"] or 0) / out["preq_mse_first_appearance"]
        cur = ep.capabilities[-1].private["regime"]
        same = [c.capability_id for c in ep.capabilities[:-1] if c.private["regime"] == cur]
        other = [c.capability_id for c in ep.capabilities[:-1] if c.private["regime"] != cur]
        out["final_on_same_regime_old_phases"] = _m([run["final"][c]["dev_anchor"] for c in same])
        out["final_on_other_regimes"] = _m([run["final"][c]["dev_anchor"] for c in other])
    if fam == "E-B7":
        p1 = [c for c in caps if c.startswith("phase1")]
        p2 = [c for c in caps if c.startswith("phase2")]
        out["phase1_final_mean"] = _m([run["final"][c]["dev_anchor"] for c in p1])
        out["phase1_diag_mean"] = _m([run["diag"].get(c) for c in p1])
        out["phase2_final_mean"] = _m([run["final"][c]["dev_anchor"] for c in p2])
        out["shell_final"] = run["final"]["shell"]["dev_anchor"]
        out["f0_ceiling_phase2"] = ep.private["f0_ceiling_phase2_mean"]
    if fam == "E-B8":
        T = ep.config["n_shifts"]
        by_third = defaultdict(list)
        by_type = defaultdict(list)
        for c in ep.capabilities:
            d = run["diag"].get(c.capability_id)
            by_third[min(2, 3 * c.private["shift"] // T)].append(d)
            by_type[c.private["task_type"]].append(d)
        out["acq_early_mid_late"] = [_m(by_third[k]) for k in range(3)]
        out["acq_by_type"] = {k: _m(v) for k, v in by_type.items()}
        # matched fresh learner on the same events
        ratios = []
        for f in ep.protocol["fresh_tasks"]:
            c = caps[f"task_{f['task']}"]
            L = build_learner(spec, dims_of(ep), seed + 77)
            for ev in ep.train_events[f["events"][0]:f["events"][1]]:
                L.observe(ev["x"], ev["y"])
            fresh = _score(ep, c, L, "dev_anchor")
            ratios.append([run["diag"].get(c.capability_id), fresh])
        out["fresh_pairs"] = ratios
        out["acq_minus_fresh_mean"] = _m([a - b for a, b in ratios])
    if fam == "E-B9":
        out["novel_dev_zero_shot"] = _m([run["final"][c]["dev_anchor"] for c in caps if c.startswith("novel_dev")])
        out["novelslot_zero_shot"] = _m([run["final"][c]["dev_anchor"] for c in caps if c.startswith("novelslot")])
        out["unseen_region_mean"] = _m([run["final"][c]["unseen_region"] for c in caps
                                        if c.startswith("variant_")])
    if fam == "E-B4":
        out["novel_comp_mean"] = _m([run["final"][c]["dev_anchor"] for c in caps if c.startswith("novel_")])
        out["novelslot_mean"] = _m([run["final"][c]["dev_anchor"] for c in caps if c.startswith("novelslot_")])
    return out


def few_shot_eb9(ep, learner_trained, spec, seed) -> dict:
    """Copy the trained learner, feed each novel world's adaptation events, score; same for a fresh learner."""
    res = {"cumulative": [], "fresh": []}
    for c in ep.capabilities:
        if c.learned_at is not None or c.private.get("pool") == "sealed":
            continue
        L = copy.deepcopy(learner_trained)
        F = build_learner(spec, dims_of(ep), seed + 991)
        for ev in ep.adaptation[c.capability_id]:
            L.observe(ev["x"], ev["y"])
            F.observe(ev["x"], ev["y"])
        res["cumulative"].append(_score(ep, c, L, "dev_anchor"))
        res["fresh"].append(_score(ep, c, F, "dev_anchor"))
    return {"few_shot_cumulative": _m(res["cumulative"]), "few_shot_fresh": _m(res["fresh"])}


# ---------------------------------------------------------------------------------------------------------------------
# E-B11: save -> fresh interpreter -> load -> compare (calibration version of the evaluator's procedure)
# ---------------------------------------------------------------------------------------------------------------------
_CHILD = r"""
import os, sys, pickle, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, sys.argv[4])
from clr.bench.calibrate import build_learner
with open(sys.argv[1], "rb") as f:
    blob = pickle.load(f)
L = build_learner(blob["spec"], blob["dims"], blob["seed"])
L.load_state_dict(blob["state"])
X = np.load(sys.argv[2])["X"]
np.savez(sys.argv[3], P=np.asarray(L.predict(X), dtype=np.float64))
"""


def restart_check(ep, spec, seed, tmpdir) -> dict:
    os.makedirs(tmpdir, exist_ok=True)
    dims = dims_of(ep)
    L = build_learner(spec, dims, seed)
    orig = copy.deepcopy(L)
    sealed_caps = [c for c in ep.capabilities if c.learned_at is not None]
    X = np.concatenate([c.splits["dev_anchor"][0] for c in sealed_caps])
    r = ep.protocol["restart"]["restart_at"][0]
    for ev in ep.train_events[:r + 1]:
        L.observe(ev["x"], ev["y"])
    P_pre = np.asarray(L.predict(X), dtype=np.float64)
    tag = hashlib.sha1(f"{spec}{seed}".encode()).hexdigest()[:10]
    st = os.path.join(tmpdir, f"state_{tag}.pkl")
    xin = os.path.join(tmpdir, f"x_{tag}.npz")
    pout = os.path.join(tmpdir, f"p_{tag}.npz")
    with open(st, "wb") as f:
        pickle.dump({"spec": spec, "dims": dims, "seed": seed, "state": L.state_dict()}, f, protocol=5)
    np.savez(xin, X=X)
    nbytes = os.path.getsize(st)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "NUMEXPR_NUM_THREADS": "1"}
    cpu = os.sched_getaffinity(0)
    cmd = ["taskset", "-c", ",".join(str(c) for c in sorted(cpu)), sys.executable, "-c", _CHILD, st, xin, pout,
           os.path.join(ROOT, "src")]
    t0 = time.time()
    subprocess.run(cmd, check=True, env=env, timeout=600)
    P_post = np.load(pout)["P"]
    from clr.bench.contract import score
    def mean_score(learner_or_P, which):
        out = []
        k = 0
        for c in sealed_caps:
            n = len(c.splits["dev_anchor"][0])
            P = learner_or_P[k:k + n] if isinstance(learner_or_P, np.ndarray) else \
                learner_or_P.predict(c.splits["dev_anchor"][0])
            out.append(score(c.kind, P, c.splits["dev_anchor"][1]))
            k += n
        return float(np.mean(out))
    for p in (st, xin, pout):
        os.remove(p)
    return {"restart_at": r, "state_file_bytes": nbytes, "bitwise_equal": bool(np.array_equal(P_pre, P_post)),
            "max_abs_diff": float(np.max(np.abs(P_pre - P_post))), "child_wall_s": time.time() - t0,
            "score_before_kill": mean_score(P_pre, "pre"), "score_after_restart": mean_score(P_post, "post"),
            "score_original_checkpoint": mean_score(orig, "orig"),
            "retrieval_at_inference": False,
            "note": "neither calibration learner reads stored samples at inference (replay buffer is training-only)"}


# ---------------------------------------------------------------------------------------------------------------------
# E-B10 interactive smoke calibration (clr.planning reused unchanged)
# ---------------------------------------------------------------------------------------------------------------------
def interactive_cell(level: int, agent: str, seed: int) -> dict:
    from clr import planning as P
    from clr.analytic import FeatureMap
    from clr.bench import FAMILIES
    from clr.bench.eb10_continual_rl import control_stream
    cfg = {"level": level, "ctrl_tasks": 8, "n_unseen": 4, "n_tasks": 4, "n_train": 48, "n_eval": 32}
    ep = FAMILIES["E-B10"].make(cfg, seed)
    cs = control_stream(ep)
    f = cs.family
    inter = ep.protocol["interactive"]
    t0 = time.time()
    P.calibrate(cs, seed=seed)
    t_cal = time.time() - t0
    in_dim = f.n + f.m + (len(cs.tasks[0].ctx))
    if agent == "ridgewm":
        model = P.RidgeWM(FeatureMap("relu", in_dim, 512, seed=1000 + seed), f.n, lam=0.1)
        pb = inter["planning_budget"]
        ag = P.ModelBasedAgent(model, P.PlannerCfg(pop=pb["pop"], horizon=pb["horizon"], iters=pb["iters"]), f,
                               explore_std=0.2, seed=seed)
    elif agent == "random":
        ag = P.RandomAgent(f, seed=seed)
    else:
        raise ValueError(agent)
    res = P.run_control_stream(ag, cs, P.ControlCfg(train_rounds=inter["train_rounds"], n_par=inter["n_par"],
                                                    eval_every=4, seed=seed))
    sm = P.control_summary(res)
    n_valid = sum(1 for t in cs.tasks + cs.unseen if t.meta.get("valid"))
    return {"cell": f"E-B10__interactive_L{level}__{agent}__s{seed}", "level": level, "agent": agent,
            "summary_control": _jsonable(sm), "n_valid_tasks": n_valid, "n_tasks_total": len(cs.tasks + cs.unseen),
            "calibrate_wall_s": t_cal, "wall_s": time.time() - t0,
            "env_steps_per_task": inter["env_steps_per_task"], "planning_budget": inter["planning_budget"]}


# ---------------------------------------------------------------------------------------------------------------------
# E-B12: budget sweep
# ---------------------------------------------------------------------------------------------------------------------
def ridge_strict_bytes(D: int, in_dim: int, out: int) -> int:
    d = D + 1
    return 8 * (d * d + d * out) + 8 * (in_dim * D + D)


def replay_bytes_estimate(h: int, in_dim: int, out: int, M: int) -> int:
    P = in_dim * h + h + h * h + h + h * out + out
    return 4 * 3 * P + 4 * M * (in_dim + out)


def replay_buffer_for_budget(spec: dict, ep, seed: int, budget: int) -> int:
    """Measured sizing. clr.neural_base.ReservoirBuffer preallocates its full capacity at the first insertion, so
    persistent_bytes (after the first optimiser step, when Adam moments exist) is affine in the CAPACITY M: fit
    intercept and slope from two small capacities, then take the largest M whose bytes stay within the budget (1%
    safety margin). The bytes do not grow afterwards, so this bounds the maximum over the run."""
    pts = []
    for M in (16, 64):
        L = build_learner({**spec, "budget": M}, dims_of(ep), seed)
        L.observe(ep.train_events[0]["x"], ep.train_events[0]["y"])
        pts.append((M, L.resources()["persistent_bytes"]))
    (m1, b1), (m2, b2) = pts
    slope = (b2 - b1) / (m2 - m1)
    intercept = b1 - slope * m1
    return int((0.99 * budget - intercept) // max(slope, 1e-9))


def budget_specs(budget: int, in_dim: int, out: int) -> dict:
    Ds = [D for D in range(8, 4097, 8) if ridge_strict_bytes(D, in_dim, out) <= budget]
    ridge = {"name": "ridge", "D": max(Ds) if Ds else None}
    hs = [h for h in (8, 16, 32, 64, 128, 256, 512) if replay_bytes_estimate(h, in_dim, out, 0) <= budget / 2]
    h = max(hs) if hs else None
    M = int((budget - replay_bytes_estimate(h, in_dim, out, 0)) // (4 * (in_dim + out))) if h else 0
    return {"ridge": ridge, "replay": {"name": "replay", "hidden": h, "budget": max(M, 1)}}


# ---------------------------------------------------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------------------------------------------------
def plan() -> list:
    """(cell_id, family, config, learner, seed, mode). mode: 'tune' | 'cal' | 'restart' | 'budget'."""
    fam_cfgs = [
        ("E-B1", "calib", {}), ("E-B2", "calib", {}), ("E-B3", "calib", {}), ("E-B4", "calib", {}),
        ("E-B4", "no_cue", {"cue_mode": "none"}),
        ("E-B5", "observable", {"level": "observable"}), ("E-B5", "noisy", {"level": "noisy"}),
        ("E-B5", "missing", {"level": "missing"}), ("E-B5", "history", {"level": "history"}),
        ("E-B5", "indistinguishable", {"level": "indistinguishable"}),
        ("E-B6", "calib", {}), ("E-B6", "sparse", {"shift": "sparse", "out_dim": 3}),
        ("E-B7", "calib", {}), ("E-B7", "overlap", {"history_mode": "overlap"}),
        ("E-B8", "h100", {}), ("E-B8", "h1000", {"n_shifts": 1000, "n_new_mech": 8, "p_new": 0.01,
                                                  "delay_min": 100}),
        ("E-B9", "calib", {}),
        ("E-B8", "h10000", {"n_shifts": 10000, "n_new_mech": 16, "p_new": 0.002, "delay_min": 1000, "n_eval": 16}),
        ("E-B10", "L1", {"level": 1}), ("E-B10", "L2", {"level": 2}), ("E-B10", "L3", {"level": 3}),
        ("E-B10", "L4", {"level": 4}), ("E-B10", "L5", {"level": 5}),
    ]
    cells = []
    for fam, pre, cfg in fam_cfgs:
        for lname, grid in (("ridge", RIDGE_GRID), ("replay", REPLAY_GRID)):
            if pre != "h10000":       # h10000 re-uses the h1000 tuning (cost)
                for gi, hp in enumerate(grid):
                    cells.append((f"{fam}__{pre}__{lname}{gi}__tune", fam, cfg, {"name": lname, **hp}, TUNE_SEED,
                                  "tune"))
            extra = {"tuned_from": "E-B8__h1000"} if pre == "h10000" else {}
            for s in CAL_SEEDS:
                cells.append((f"{fam}__{pre}__{lname}__s{s}", fam, cfg, {"name": lname, "grid": lname, **extra}, s,
                              "cal"))
    for lname in ("ridge", "replay"):
        for s in CAL_SEEDS:
            cells.append((f"E-B11__calib__{lname}__s{s}", "E-B11", {}, {"name": lname, "grid": lname,
                                                                        "tuned_from": "E-B4__calib"}, s, "restart"))
    for B in (16384, 65536, 262144, 1048576, 4194304):
        for lname in ("ridge", "replay"):
            for s in CAL_SEEDS:
                cells.append((f"E-B12__B{B}__{lname}__s{s}", "E-B12", {"budget": B}, {"name": lname, "grid": lname,
                              "tuned_from": "E-B4__calib"}, s, "budget"))
    for level in (1, 3, 5):
        for agent in ("ridgewm", "random"):
            cells.append((f"E-B10__interactive_L{level}__{agent}__s0", "E-B10", {"level": level},
                          {"name": agent}, 0, "interactive"))
    return cells


def _atomic_write(path: str, obj) -> None:
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(_jsonable(obj), f)
    os.replace(tmp, path)


def tuned_spec(fam: str, pre: str, lname: str):
    """Best grid point on the tuning seed (by final_mean on dev_anchor); None while tuning cells are missing."""
    grid = RIDGE_GRID if lname == "ridge" else REPLAY_GRID
    best, best_v = None, -np.inf
    for gi, hp in enumerate(grid):
        p = os.path.join(CELLS, f"{fam}__{pre}__{lname}{gi}__tune.json")
        if not os.path.exists(p):
            return None
        v = json.load(open(p))["summary"].get("final_mean")
        v = -np.inf if v is None else v
        if v > best_v:
            best, best_v = {"name": lname, **hp}, v
    return best


def run_cell(cell) -> dict:
    cid, fam, cfg, spec, seed, mode = cell
    from clr.bench import FAMILIES
    _, pre = cid.split("__")[0], cid.split("__")[1]
    if mode in ("cal", "restart", "budget") and spec["name"] in ("ridge", "replay"):
        src = spec.get("tuned_from", f"{fam}__{pre}")
        sf, sp = src.split("__")
        ts = tuned_spec(sf, sp, spec["name"])
        if ts is None:
            raise RuntimeError(f"tuning cells for {src}/{spec['name']} missing")
        spec = ts
    if mode == "interactive":
        return interactive_cell(cfg["level"], spec["name"], seed)
    if mode == "restart":
        ep = FAMILIES["E-B11"].make({}, seed)
        return {"cell": cid, "spec": spec, "restart": restart_check(ep, spec, seed, os.path.join(OUT, "tmp"))}
    if mode == "budget":
        ep = FAMILIES["E-B12"].make({}, seed)
        bs = budget_specs(cfg["budget"], ep.in_dim, ep.out_dim)[spec["name"]]
        if bs.get("D") is None and spec["name"] == "ridge" or bs.get("hidden") is None and spec["name"] == "replay":
            return {"cell": cid, "spec": spec, "budget": cfg["budget"], "excluded": "no configuration fits"}
        full = {**spec, **{k: v for k, v in bs.items() if k != "name"}}
        if spec["name"] == "replay":
            full["budget"] = replay_buffer_for_budget(full, ep, seed, cfg["budget"])
            if full["budget"] < 1:
                return {"cell": cid, "spec": full, "budget": cfg["budget"], "excluded": "model alone exceeds budget"}
        L = build_learner(full, dims_of(ep), seed)
        run = run_episode(ep, L)
        strict = ridge_strict_bytes(full["D"], ep.in_dim, ep.out_dim) if spec["name"] == "ridge" \
            else run["persistent_bytes"]
        return {"cell": cid, "spec": full, "budget": cfg["budget"],
                "persistent_bytes_reported": run["persistent_bytes"],
                "persistent_bytes_strict": strict, "over_budget": bool(strict > cfg["budget"]),
                "summary": summarize(ep, run), "refs": ref_summary(ep)}
    ep = FAMILIES[fam].make(cfg, seed)
    L = build_learner(spec, dims_of(ep), seed)
    preq = bool(ep.protocol.get("prequential"))
    run = run_episode(ep, L, prequential=preq, preq_every=max(1, len(ep.train_events) // 2000))
    out = {"cell": cid, "family": fam, "preset": pre, "config": ep.config, "spec": spec, "seed": seed, "mode": mode,
           "n_events": len(ep.train_events), "n_caps": len(ep.capabilities), "wall_s": run["wall_s"],
           "persistent_bytes": run["persistent_bytes"], "summary": summarize(ep, run), "refs": ref_summary(ep),
           "extras": extras(fam, ep, run, spec, seed) if mode == "cal" else {},
           "rows": run["rows"] if mode == "cal" else None, "diag": run["diag"] if mode == "cal" else None,
           "preq": run["preq"] if mode == "cal" and fam in ("E-B6",) else None}
    if fam == "E-B9" and mode == "cal":
        out["extras"].update(few_shot_eb9(ep, L, spec, seed))
    return out


def worker(k: int, n: int) -> None:
    os.makedirs(CELLS, exist_ok=True)
    log = open(os.path.join(OUT, "logs", f"worker{k}.log"), "a")
    cells = plan()
    # tuning first (calibration cells depend on it); then the rest; spread by index
    order = [c for c in cells if c[5] == "tune"] + [c for c in cells if c[5] != "tune"]
    pending = [c for i, c in enumerate(order) if i % n == k]
    for attempt in range(240):
        left = []
        for c in pending:
            path = os.path.join(CELLS, c[0] + ".json")
            if os.path.exists(path):
                continue
            t0 = time.time()
            try:
                res = run_cell(c)
                _atomic_write(path, res)
                fp = os.path.join(CELLS, c[0] + ".FAILED.json")
                if os.path.exists(fp):
                    os.remove(fp)
                log.write(f"{time.strftime('%H:%M:%S')} done {c[0]} {time.time() - t0:.1f}s\n")
            except Exception as e:      # noqa: BLE001 - record and continue
                if "tuning cells" in str(e):
                    left.append(c)
                    continue
                _atomic_write(os.path.join(CELLS, c[0] + ".FAILED.json"),
                              {"cell": c[0], "error": repr(e), "traceback": traceback.format_exc()})
                log.write(f"{time.strftime('%H:%M:%S')} FAILED {c[0]} {e!r}\n")
            log.flush()
        if not left:
            break
        pending = left
        time.sleep(15)          # wait for the other worker's tuning cells
    log.write(f"{time.strftime('%H:%M:%S')} WORKER_DONE\n")
    log.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=1)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    if a.report:
        from clr.bench.calibration_report import report
        report()
    else:
        worker(a.worker, a.n_workers)
