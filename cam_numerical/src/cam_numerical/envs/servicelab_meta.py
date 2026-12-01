"""ServiceLab as a gymnasium meta-RL environment for sequence learners (AMAGO; later LightZero / Dreamer adapters).

One gym episode is one *lifetime* in one hidden world: ``k`` objective attempts in sequence, each a fresh
``cam_reuse.envs.servicelab.ServiceLabTask`` (empty installation, 20-decision budget), exactly as CAM Reuse's
lifetimes and Path B's evaluation lifetimes run. With ``k = 1`` it is the single-objective episode Path B trained on.

Observation (dict, all float32 so AMAGO can store it):
  ``obs_id``   row of the latest observation text in the representation tables (``cam_numerical.reps``)
  ``goal_id``  row of the current objective text
  ``aux``      [decision index in the attempt / budget, attempt index / k, 1 at the first decision of an attempt]
Actions: index into ServiceLab's fixed 32-action set (8 inspect + 24 install), offered at every decision, as CAM
Live's schema walker offers it. Reward: the environment's verified reward (0.5 per required component installed).

Nothing here encodes a strategy, and no hidden world parameter reaches the observation. Evaluation-only oracle
quantities (``ServiceLabTask.oracle``) are written to the result records, never to the observation.
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np

from .. import HOME  # noqa: F401  (sys.path for cam_reuse / cam_live)
from ..reps import TextIndex
from cam_reuse.envs.servicelab import ServiceLabTask, TRAIN_FEATURES, FEATURES  # noqa: E402

GAMMA_EVAL = 0.9            # LC's realised_return discount (cam_live.predict.lc), evaluation only


def realised_return(rewards: Sequence[float], gamma: float = GAMMA_EVAL) -> float:
    return float(sum(gamma ** k * r for k, r in enumerate(rewards)))


class ServiceLabMeta(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, worlds: Sequence[int], features: Sequence[str] = TRAIN_FEATURES, k: int = 1,
                 budget: int = 20, informative: bool = False, tasks: Optional[List[Tuple[int, List[str]]]] = None,
                 record: Optional[str] = None, seed: Optional[int] = None, index: Optional[TextIndex] = None,
                 record_once: bool = True):
        """``tasks``: fixed evaluation lifetimes [(world, [feature, ...]), ...] cycled in order instead of sampling.
        ``record``: jsonl path; every finished attempt is appended with its rewards and evaluation-only oracle data."""
        super().__init__()
        self.worlds, self.features, self.k = list(worlds), list(features), int(k)
        self.budget, self.informative = int(budget), bool(informative)
        self.tasks, self.record, self.record_once = tasks, record, record_once
        self._task_i = 0
        self._recorded_lifetimes = 0
        self.rng = random.Random(seed if seed is not None else int.from_bytes(os.urandom(4), "little"))
        self.index = index or TextIndex()
        n_text = len(self.index.texts)
        self.observation_space = gym.spaces.Dict({
            "obs_id": gym.spaces.Box(0, n_text, shape=(1,), dtype=np.float32),
            "goal_id": gym.spaces.Box(0, n_text, shape=(1,), dtype=np.float32),
            "aux": gym.spaces.Box(0.0, 1.0, shape=(3,), dtype=np.float32),
        })
        probe = ServiceLabTask(0, FEATURES[0], budget)
        self.cands = probe.candidates()
        self.action_space = gym.spaces.Discrete(len(self.cands))

    # ------------------------------------------------------------------ helpers
    def _obs(self, text: str, first: bool) -> Dict[str, np.ndarray]:
        return {"obs_id": np.array([self.index(text)], np.float32),
                "goal_id": np.array([self.index(self.task.objective)], np.float32),
                "aux": np.array([self.task.ep.t / self.budget, self.j / max(self.k, 1), float(first)], np.float32)}

    def _start_attempt(self) -> Dict[str, np.ndarray]:
        self.task = ServiceLabTask(self.world, self.seq[self.j], self.budget, informative=self.informative)
        self.rewards: List[float] = []
        self.actions: List[str] = []
        self.progress: List[bool] = []
        return self._obs(self.task.initial_obs(), True)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng.seed(seed)
        if self.tasks:
            self.world, seq = self.tasks[self._task_i % len(self.tasks)]
            self._task_i += 1
            self.seq = list(seq)
            self.k = len(self.seq)
        else:
            self.world = self.rng.choice(self.worlds)
            self.seq = [self.rng.choice(self.features) for _ in range(self.k)]
        self.j = 0
        self.lifetime_id = f"{self.world}-{time.time_ns()}"
        return self._start_attempt(), {}

    def step(self, action):
        a = int(np.asarray(action).reshape(-1)[0])
        cand = self.cands[a]
        good = self.task.oracle()["good"][a]          # evaluation only: recorded, never observed
        r = self.task.step(cand)
        self.rewards.append(r.reward)
        self.actions.append(cand.text)
        self.progress.append(bool(good))
        info: Dict[str, float] = {}
        terminated = False
        if r.done:
            achieved = bool(r.achieved)
            info["AMAGO_LOG_METRIC achieved"] = float(achieved)
            info["AMAGO_LOG_METRIC attempt_return"] = realised_return(self.rewards)
            self._write(achieved)
            self.j += 1
            if self.j >= self.k:
                terminated = True
                self._recorded_lifetimes += 1
                obs = self._obs(r.obs, False)
            else:
                obs = self._start_attempt()
        else:
            obs = self._obs(r.obs, False)
        return obs, float(r.reward), terminated, False, info

    def _write(self, achieved: bool) -> None:
        if not self.record or (self.record_once and self.tasks and self._task_i > len(self.tasks)):
            return                      # each fixed evaluation task is recorded once (envs auto-reset after it)
        rec = {"world": self.world, "attempt": self.j, "feature": self.seq[self.j], "achieved": achieved,
               "return": realised_return(self.rewards), "decisions": len(self.rewards),
               "chosen_progress": float(np.mean(self.progress)) if self.progress else 0.0,
               "actions": self.actions, "rewards": self.rewards, "lifetime": self.lifetime_id}
        with open(self.record, "a") as f:
            f.write(json.dumps(rec) + "\n")


def eval_tasks(worlds: Sequence[int], order: Sequence[str] = tuple(TRAIN_FEATURES) + tuple(
        f for f in FEATURES if f not in TRAIN_FEATURES)) -> List[Tuple[int, List[str]]]:
    """CAM Reuse's evaluation lifetimes: every world works through the 4 train features, then the 4 held-out
    features (``lifetime_objectives('all1')``)."""
    return [(w, list(order)) for w in worlds]
