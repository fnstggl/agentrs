"""Crucible 4.0 hidden-mechanism tasks (``crucible.research.envs.MechVecEnv``, unchanged) as a gymnasium environment
for AMAGO (N6): continuous, multivariable, nonlinear, delayed and noisy consequences, opaque gauge / lever names and
seeded slot order, a different hidden mechanism every episode.

* Observation: Crucible's own 61-d numeric observation (symlog gauges + mask, settings in force + mask, last reward,
  revenue, cost, funds ratio, t / horizon) — nothing added, no hidden parameters.
* Action: 12 continuous lever values in [-1, 1] (Crucible maps them onto each lever's range; unused slots ignored).
* Reward: Crucible's default per-tick net income / (endowment / 20).
* Training worlds: ``train_stream`` over the training families (training seed range, unvalidated). Evaluation:
  validated tasks from the public validation range at a fresh offset; Crucible's normalised score (0 = levers left
  at defaults, 1 = the reference policy found by search on the true mechanism) comes from ``MechVecEnv.drain()``.
  The sealed test families / sets are never touched (``research/sealed.py``).
"""
from __future__ import annotations

import json
import os
import random
from typing import Iterator, List, Optional, Sequence

import gymnasium as gym
import numpy as np

from crucible.research.envs import MechVecEnv
from crucible.research.tasks import Task, families_by, train_stream


class CrucibleMech(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, families: Optional[Sequence[str]] = None, tasks: Optional[List[Task]] = None,
                 start: Optional[int] = None, record: Optional[str] = None, record_once: bool = True):
        super().__init__()
        self.tasks = list(tasks) if tasks else None
        self._ti = 0
        self.record, self.record_once = record, record_once
        if self.tasks is None:
            fams = list(families or families_by("train"))
            s = start if start is not None else random.randrange(0, 900_000)
            self.stream: Optional[Iterator[Task]] = train_stream(fams, start=s, shuffle_seed=s)
            first = next(self.stream)
        else:
            self.stream = None
            first = self.tasks[0]
        self.env = MechVecEnv([first])
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(self.env.spec.obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(self.env.spec.max_levers,), dtype=np.float32)
        self._next = first

    def reset(self, *, seed=None, options=None):
        if self.tasks is not None:
            task = self.tasks[self._ti % len(self.tasks)]
            self._ti += 1
        else:
            task = self._next if self._next is not None else next(self.stream)
            self._next = None
        obs = self.env.reset(which=[0], tasks=[task])
        return obs[0].astype(np.float32), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32).reshape(1, -1), -1.0, 1.0)
        obs, rew, done, _ = self.env.step(a)
        info = {}
        if bool(done[0]):
            recs = self.env.drain()
            if recs:
                r = recs[-1]
                if r.get("score") is not None and self.tasks is not None:
                    info["AMAGO_LOG_METRIC score"] = float(r["score"])
                self._write(r)
        return obs[0].astype(np.float32), float(rew[0]), False, bool(done[0]), info

    def _write(self, r: dict) -> None:
        if not self.record or (self.record_once and self.tasks and self._ti > len(self.tasks)):
            return
        keep = {k: v for k, v in r.items() if isinstance(v, (int, float, str, bool)) or v is None}
        with open(self.record, "a") as f:
            f.write(json.dumps(keep) + "\n")
