"""CAM-REHAB-VC3 (reviewer code, registered after VC1's results were read; follow-up, not a pre-registered primary):
on recurring, is mech's advantage over the regime-pooling controls due to VERSIONED, re-activated mechanism statistics,
or merely to tracking the most recent regime? Same MechAgent planner (goal parse, scorer, alpha 4) with recency-window
dynamics models: pknnw = vc_agents.KNNDyn restricted to the newest W = 150 stored transitions (about one learning
block of 30 episodes); pridgew = ridge refit on the newest W = 150 transitions. Also run on delayed (stationary) as a
check that the window costs little where nothing changes. Seeds / evaluator / schedule exactly as CAM-REHAB-VC1, so
cells pair with VC1's mech / pknn / pridge / retrieval cells.
usage: vc3_run.py [--seeds 100-119]"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from vc_common import OUT_ROOT, InprocHandle, run_cell  # noqa: E402

torch.set_num_threads(1)
from rehab_c.tasks import eval_regimes, learning_schedule, make_evaluator  # noqa: E402

from vc_agents import COLS, KNNDyn, PlannerAgent, RidgeDyn  # noqa: E402

EXP = "CAM-REHAB-VC3"
TASK_INDEX = {"markov": 0, "recurring": 1, "delayed": 2}
W = 150
LOG = os.path.join(HERE, "logs", "vc3_run.log")


class KNNWin(KNNDyn):
    def predict(self, X):
        K, V = self.K, self.V
        self.K, self.V = K[-W:], V[-W:]
        try:
            return super().predict(X)
        finally:
            self.K, self.V = K, V


class RidgeWin(RidgeDyn):
    def __init__(self, lam: float = 0.1):
        super().__init__(lam)
        self.F, self.Y = [], []

    def observe(self, X, Y):
        F = self._f(X)
        Y = np.asarray(Y, float).reshape(-1, 4)
        for f, y in zip(F, Y):
            if self.n:
                self.pq.update(y - f @ self.W)
            self.F.append(f)
            self.Y.append(y)
            self.F, self.Y = self.F[-W:], self.Y[-W:]
            Fa, Ya = np.stack(self.F), np.stack(self.Y)
            self.n += 1
            self.W = np.linalg.solve(self.lam * np.eye(len(COLS) + 1) + Fa.T @ Fa, Fa.T @ Ya)


class PlannerW(PlannerAgent):
    def __init__(self, arm: str, seed: int = 0):
        super().__init__("pknn", seed=seed)
        self.arm = arm
        mk = {"pknnw": KNNWin, "pridgew": RidgeWin}[arm]
        self.ml, self.ml_init = mk(), mk()


def log(msg):
    line = f"{time.strftime('%H:%M:%SZ', time.gmtime())} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def cell_fn(task, arm, seed):
    def fn(d):
        np.random.seed(12345)
        random.seed(12345)
        torch.manual_seed(12345)
        ev = make_evaluator(task, 9_700_000 + 10_000 * TASK_INDEX[task] + seed, family_offset=seed - 60)
        h = InprocHandle(PlannerW(arm, seed))
        out = {"exp": EXP, "task": task, "arm": arm, "seed": seed, "family_offset": seed - 60,
               "sealed_hash": ev.sealed_hash(), "train": [], "eval": {}, "window": W}
        h.call("begin_run", {"run_id": "run0", "family": ev.labels[0]})
        for r in learning_schedule(task, 120, 30):
            ev.set_regime(r)
            out["train"] += ev.run_block(h, 0, 30, stream="train")
        regs = eval_regimes(task)
        for pol in ("ordinary", "param_init"):
            for r in regs:
                out["eval"][f"{pol}/r{r}"] = ev.heldout_eval(h, 0, 48 // len(regs), key="eval", policy=pol, regime=r)
        out["diag"] = h.call("diagnostics", {})
        return out
    return fn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="100-119")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    log(f"start seeds {lo}-{hi} pid={os.getpid()} affinity={sorted(os.sched_getaffinity(0))}")
    for s in range(lo, hi + 1):
        for t in ("recurring", "delayed"):
            for arm in ("pknnw", "pridgew"):
                run_cell(os.path.join(OUT_ROOT, EXP, t, arm, f"seed{s}"), cell_fn(t, arm, s), log=log)
    log("end")
