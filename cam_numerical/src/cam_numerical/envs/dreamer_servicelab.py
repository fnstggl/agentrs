"""ServiceLab in dreamerv3-torch's environment API (old gym: ``reset() -> obs``, ``step(a) -> obs, r, done, info``;
dict observations with ``is_first`` / ``is_last`` / ``is_terminal``), around the same ``ServiceLabMeta`` lifetimes the
AMAGO arms use. The observation ``vector`` is the frozen-table representation of the latest observation text and of
the objective (``cam_numerical.reps``) plus the three ``aux`` features, i.e. exactly the information the AMAGO table
encoder receives (AMAGO additionally feeds the previous action and reward; Dreamer's RSSM receives the previous action
as its input and predicts the reward, so the information is the same).

Termination: an attempt that achieves its objective on the lifetime's last attempt is terminal; running out of the
decision budget is a time limit (``is_last`` without ``is_terminal``).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import gym
import numpy as np

from .servicelab_meta import ServiceLabMeta
from ..reps import OUT as REPS


# upstream ``tools.simulate`` reads ``cache[...]["image"]`` for video logging unconditionally; a 1x1 placeholder
# satisfies it. ``cnn_keys: '$^'`` matches no key, so the encoder never sees it.
_IMG = np.zeros((1, 1, 3), np.uint8)


class DreamerServiceLab:
    def __init__(self, rep: str, worlds: Sequence[int], features: Sequence[str], k: int = 1,
                 tasks: Optional[List[Tuple[int, List[str]]]] = None, record: Optional[str] = None, seed: int = 0):
        tab = np.load(REPS / f"{rep}.npz", allow_pickle=True)
        self.obs_t = np.asarray(tab["obs"], np.float32)
        self.goal_t = np.asarray(tab["goal"], np.float32)
        self.env = ServiceLabMeta(worlds, features, k=k, tasks=tasks, record=record, seed=seed)
        self.dim = self.obs_t.shape[1] + self.goal_t.shape[1] + 3

    @property
    def observation_space(self):
        return gym.spaces.Dict({
            "vector": gym.spaces.Box(-np.inf, np.inf, (self.dim,), dtype=np.float32),
            "image": gym.spaces.Box(0, 255, (1, 1, 3), dtype=np.uint8),
            "is_first": gym.spaces.Box(0, 1, (), dtype=bool),
            "is_last": gym.spaces.Box(0, 1, (), dtype=bool),
            "is_terminal": gym.spaces.Box(0, 1, (), dtype=bool),
        })

    @property
    def action_space(self):
        space = gym.spaces.Discrete(self.env.action_space.n)
        space.discrete = True
        return space

    def _vec(self, o) -> np.ndarray:
        return np.concatenate([self.obs_t[int(o["obs_id"][0])], self.goal_t[int(o["goal_id"][0])],
                               o["aux"]]).astype(np.float32)

    def reset(self):
        o, _ = self.env.reset()
        return {"vector": self._vec(o), "image": _IMG, "is_first": True, "is_last": False, "is_terminal": False}

    def step(self, action):
        a = int(action)
        o, r, term, trunc, info = self.env.step(a)
        done = bool(term or trunc)
        achieved_last = done and bool(info.get("AMAGO_LOG_METRIC achieved", 0.0))
        obs = {"vector": self._vec(o), "image": _IMG, "is_first": False, "is_last": done, "is_terminal": achieved_last}
        return obs, float(r), done, {"discount": np.array(0.0 if achieved_last else 1.0, np.float32)}

    def close(self):
        pass
