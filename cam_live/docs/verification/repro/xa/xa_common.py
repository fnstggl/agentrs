"""XA common helpers: dataset loading (EU extract pickles + recorded decision logs), the workshop's evaluation-only
oracle (hidden mechanics, cooldown-aware, as eval.workshop.policy_quality), within-decision ranking metrics."""
from __future__ import annotations

import glob
import json
import math
import os
import pickle
import random
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

X = "/workspace/camlive/runs/cam_live/xa"
WS_RUNS = ("ws_runs7_B_s0", "ws_runs7_B_s1", "ws_runs7_B_s2", "ws_runs7_Cr2_s0", "ws_runs7_Cr2_s1",
           "ws_runs7_Cr2_s2", "ws_runs10_B_s0", "ws_runs10_Cr2_s0")
LIVE_DIRS = {"live_a5": "/workspace/camlive/runs/cam_live/live/discord-100-planning-20261129T131315Z",
             "live_a6s1": X + "/data/live/a6_snap1"}


def load_ds(name: str) -> Dict[str, Any]:
    return pickle.load(open(f"{X}/ds/{name}.pkl", "rb"))


def decision_logs(name: str) -> Dict[str, Dict[str, Any]]:
    """decision_id -> recorded decision (decisions.jsonl: candidates with extras / predictions, LA diagnostics)."""
    if name.startswith("ws_"):
        paths = sorted(glob.glob(f"{X}/data/la/{name[3:]}/obj*/decisions.jsonl"))
    else:
        paths = [LIVE_DIRS[name] + "/decisions.jsonl"]
    out = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            d = r.get("data", {}).get("decision")
            if d:
                out[d["decision_id"]] = d
    return out


def run_meta(name: str) -> Dict[str, Any]:
    return json.load(open(f"{X}/data/la/{name[3:]}/run.json"))


class Oracle:
    """Evaluation only (never given to a learner): the hidden expected units of each candidate / the world's best,
    0 for a read, an invalid run or a run its station's cooldown would refuse at that moment."""

    def __init__(self, world_seed: int, cooldown_s: float):
        from cam_live.eval.workshop import expected_units, mechanics
        self.mech = mechanics(world_seed)
        self.ev = {k: expected_units(m) for k, m in self.mech.items()}
        self.best = max(self.ev.values())
        self.cooldown = float(cooldown_s or 0.0)
        self.reset()

    def reset(self) -> None:
        self.last: Dict[str, float] = {}

    def value(self, op: str, args: Dict[str, Any], now: float) -> float:
        if op != "workshop.run":
            return 0.0
        st, rc = args.get("station"), args.get("recipe")
        if self.cooldown > 0 and st in self.last and now - self.last[st] < self.cooldown:
            return 0.0
        v = self.ev.get((st, rc))
        return 0.0 if v is None else v / self.best

    def feasible_best(self, now: float) -> float:
        return max(self.value("workshop.run", {"station": s, "recipe": r}, now) for (s, r) in self.ev)

    def observe(self, row: Dict[str, Any], now: float) -> None:
        a = row["chosen"]
        if a["operation"] == "workshop.run" and row["status"] in ("ok", "failed"):
            self.last[a["arguments"].get("station")] = now


def _rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x), dtype=float)
    for v in np.unique(x):                      # average ranks of ties
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(_rank(a), _rank(b))[0, 1])


def pairwise(sig: Sequence[float], ora: Sequence[float], tol: float = 1e-9) -> Optional[tuple]:
    """(correct, total) over candidate pairs with different oracle values; a tie in the signal counts 1/2."""
    n, c = 0, 0.0
    for i in range(len(sig)):
        for j in range(i + 1, len(sig)):
            d = ora[i] - ora[j]
            if abs(d) <= 1e-6:
                continue
            n += 1
            s = sig[i] - sig[j]
            if abs(s) <= tol:
                c += 0.5
            elif (s > 0) == (d > 0):
                c += 1.0
    return (c, n) if n else None


def boot_mean(xs: Sequence[float], n: int = 1000, seed: int = 0) -> Dict[str, Any]:
    xs = np.array([x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if len(xs) == 0:
        return {"mean": None, "ci95": [None, None], "n": 0}
    rng = np.random.default_rng(seed)
    m = np.sort(xs[rng.integers(0, len(xs), size=(n, len(xs)))].mean(1))
    return {"mean": float(xs.mean()), "ci95": [float(m[int(0.025 * n)]), float(m[int(0.975 * n) - 1])], "n": int(len(xs))}


def rank_summary(per_dec: List[tuple]) -> Dict[str, Any]:
    """per_dec: list of (signal list, oracle list) -> pooled pairwise accuracy (decision-bootstrap CI), mean
    within-decision Spearman."""
    accs, sps, C, N = [], [], 0.0, 0
    for sig, ora in per_dec:
        pw = pairwise(sig, ora)
        if pw:
            C += pw[0]
            N += pw[1]
            accs.append(pw[0] / pw[1])
        sp = spearman(sig, ora)
        if sp is not None:
            sps.append(sp)
    return {"pairwise_acc_pooled": (C / N) if N else None, "pairs": N,
            "pairwise_acc_by_decision": boot_mean(accs), "spearman": boot_mean(sps)}
