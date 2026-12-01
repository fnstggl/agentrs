"""Reference policies on ServiceLab (evaluation references, never learners and never sources of training data).

* ``uniform``: uniform over the 32 actions (Path B's "random" reference).
* ``scripted``: a hand-written experimenter that uses only what the observations show (documentation lists
  prerequisites; an install fails with "dependency error" or "incompatible"; the acceptance reading moves when a
  required component becomes healthy) plus the public naming convention that a feature's name refers to one
  component. It gives a calibrated reference for how much of the objective is achievable from the visible
  information in 20 decisions, with (``memory=True``) or without memory across the objectives of a lifetime.
  It is NOT a hidden-parameter oracle (it never reads ``World``), and it is used for evaluation only.

usage: python -m cam_numerical.baselines --worlds 0-15
"""
from __future__ import annotations

import argparse
import json
import random
from typing import Dict, List, Optional, Set

import numpy as np

from . import HOME  # noqa: F401
from cam_reuse.envs.servicelab import ServiceLabTask, TRAIN_FEATURES, FEATURES  # noqa: E402
import lc_env  # type: ignore  # noqa: E402

FEATURE_COMPONENT = dict(lc_env.FEATURES)     # public naming: "page caching" -> "cache"


def _cand(task: ServiceLabTask, op: str, c: str, v: Optional[str] = None):
    for x in task.candidates():
        if x.op == op and x.args.get("component") == c and (v is None or x.args.get("variant") == v):
            return x
    raise KeyError((op, c, v))


class Scripted:
    """Observation-only experimenter. Knowledge (when ``memory``) persists across objectives of one world."""

    def __init__(self, memory: bool = True, seed: int = 0):
        self.memory = memory
        self.rng = random.Random(seed)
        self.new_world()

    def new_world(self) -> None:
        self.good: Dict[str, str] = {}
        self.bad: Dict[str, Set[str]] = {c: set() for c in lc_env.NAMES}
        self.prereq: Dict[str, List[str]] = {}
        self.feature_other: Dict[str, str] = {}
        self.not_required: Dict[str, Set[str]] = {}

    def run(self, task: ServiceLabTask) -> List[float]:
        if not self.memory:
            self.new_world()
        feat = task.feature
        named = FEATURE_COMPONENT[feat]
        installed: Set[str] = set()
        rewards: List[float] = []
        reading = 0
        tried_other: Set[str] = set(self.not_required.get(feat, set()))

        def act(cand) -> str:
            nonlocal reading
            r = task.step(cand)
            rewards.append(r.reward)
            obs = r.obs
            if cand.op == "inspect":
                rest = obs.split(" documentation: ", 1)[1]
                self.prereq[cand.args["component"]] = rest[len("requires "):].split(" and ") \
                    if rest.startswith("requires ") else []
            elif "installed; health check passed" in obs or "already installed" in obs:
                c = cand.args["component"]
                installed.add(c)
                self.good[c] = cand.args["variant"] if "health check passed" in obs else self.good.get(c, "")
                if "tests pass" in obs:
                    k = int(obs.split("acceptance check")[1].split(": ")[1].split(" of")[0])
                    if k > reading and c != named:
                        self.feature_other[feat] = c
                    reading = k
                elif c != named:
                    self.not_required.setdefault(feat, set()).add(c)
            elif "incompatible" in obs:
                self.bad[cand.args["component"]].add(cand.args["variant"])
            return obs

        def ensure(c: str, depth: int = 0) -> bool:
            """Install c (and its prerequisites). Returns False when the budget ran out."""
            if c in installed:
                return True
            if depth > 8 or task.done:
                return False
            if c not in self.prereq:
                if task.done:
                    return False
                act(_cand(task, "inspect", c))
            for p in self.prereq.get(c, []):
                if not ensure(p, depth + 1):
                    return False
            variants = [self.good[c]] if self.good.get(c) else [v for v in lc_env.VARIANTS[c] if v not in self.bad[c]]
            for v in variants:
                if task.done:
                    return False
                act(_cand(task, "install", c, v))
                if c in installed:
                    return True
            return c in installed

        ensure(named)
        if not task.done and feat in self.feature_other:
            ensure(self.feature_other[feat])
        others = [c for c in lc_env.NAMES if c != named]
        self.rng.shuffle(others)
        # prefer components whose prerequisites are already known to be cheap
        for c in others:
            if task.done:
                break
            if c in installed or c in tried_other:
                continue
            tried_other.add(c)
            ensure(c)
        return rewards


def realised(rewards: List[float], gamma: float = 0.9) -> float:
    return float(sum(gamma ** k * r for k, r in enumerate(rewards)))


def evaluate(policy: str, worlds: List[int], seeds: int = 1, lifetime: bool = True) -> List[dict]:
    order = list(TRAIN_FEATURES) + [f for f in FEATURES if f not in TRAIN_FEATURES]
    rows = []
    for s in range(seeds):
        for w in worlds:
            sc = Scripted(memory=lifetime, seed=1000 * s + w)
            rng = random.Random(1000 * s + w)
            for j, f in enumerate(order):
                task = ServiceLabTask(w, f, 20)
                if policy == "uniform":
                    rewards = []
                    while not task.done:
                        r = task.step(rng.choice(task.candidates()))
                        rewards.append(r.reward)
                else:
                    rewards = sc.run(task)
                rows.append({"policy": policy, "lifetime": lifetime, "world": w, "attempt": j, "feature": f,
                             "seed": s, "achieved": task.ep.pass_share() >= 1.0, "return": realised(rewards),
                             "decisions": len(rewards)})
    return rows


def summary(rows: List[dict]) -> dict:
    test = set(FEATURES) - set(TRAIN_FEATURES)
    out = {}
    for name, sel in (("all", rows), ("train_feat", [r for r in rows if r["feature"] not in test]),
                      ("test_feat", [r for r in rows if r["feature"] in test])):
        out[name] = {"achieved": f"{sum(r['achieved'] for r in sel)}/{len(sel)}",
                     "rate": round(float(np.mean([r["achieved"] for r in sel])), 3),
                     "return": round(float(np.mean([r["return"] for r in sel])), 3)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="0-15")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    lo, hi = map(int, a.worlds.split("-"))
    worlds = list(range(lo, hi + 1))
    res = {}
    for pol, life in (("uniform", False), ("scripted", False), ("scripted", True)):
        rows = evaluate(pol, worlds, a.seeds, life)
        res[f"{pol}{'_memory' if life else ''}"] = summary(rows)
    print(json.dumps(res, indent=1))
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=1))
