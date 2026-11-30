"""Lifetimes: one persistent learner acting through a sequence of objectives, every step recorded in the common
experience store, with CAM Live LC's evaluation measures (so the numbers are directly comparable with
``cam_live/docs/LC.md``): achievement, discounted verified return (gamma 0.9, ``cam_live.predict.lc.
realised_return``), decisions to achievement, and the executed distribution's mass on the oracle's progress
actions (``mass_good``; evaluation only, never given to a learner).

A learner implements the small ``Agent`` protocol below; the numerical core (Path B), the language-model policy
(Path A / frozen Ornith) and simple controls all run through :func:`run_objective`.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence

import numpy as np

import cam_reuse  # noqa: F401
from cam_live.predict.lc import realised_return  # CAM Live's metric, reused

from .envs.servicelab import ServiceLabTask
from .experience import Behaviour, ExperienceStore, Step

GAMMA_EVAL = 0.9


class Agent(Protocol):
    name: str

    def begin_episode(self, goal_text: str, obs_text: str, cand_texts: Sequence[str]) -> None: ...

    def act(self, cand_texts: Sequence[str], rng: np.random.Generator) -> tuple: ...   # (index, Behaviour)

    def observe(self, action_text: str, obs_text: str, rew: float, achieved: bool,
                next_cand_texts: Sequence[str]) -> None: ...

    def end_episode(self, summary: Dict[str, Any]) -> None: ...


@dataclass
class EpisodeSummary:
    lifetime: str
    episode: str
    index: int
    world: int
    feature: str
    agent: str
    achieved: bool
    t_achieved: Optional[int]
    decisions: int
    verified_return: float
    pass_share: float
    mass_good: float
    chose_good: float
    seconds: float
    extra: Dict[str, Any] = field(default_factory=dict)


def run_objective(agent: Agent, task: ServiceLabTask, *, lifetime: str, index: int, rng: np.random.Generator,
                  store: Optional[ExperienceStore] = None, model_info: Optional[Dict[str, str]] = None
                  ) -> EpisodeSummary:
    t0 = time.time()
    episode = f"{lifetime}/o{index:03d}"
    cands = task.candidates()
    texts = [c.text for c in cands]
    obs = task.initial_obs()
    agent.begin_episode(task.objective, obs, texts)
    rewards: List[float] = []
    mass_good: List[float] = []
    chose_good: List[float] = []
    t_ach = None
    t = 0
    while not task.done:
        good = task.oracle()["good"]                       # evaluation only
        idx, beh = agent.act(texts, rng)
        if beh.probs:
            mass_good.append(float(sum(p for p, g in zip(beh.probs, good) if g)))
        chose_good.append(float(good[idx]))
        res = task.step(cands[idx])
        rewards.append(res.reward)
        if res.achieved:
            t_ach = t
        if store is not None:
            store.append(Step(lifetime=lifetime, episode=episode, t=t, objective=task.objective, env=task.env_id,
                              obs=obs, candidates=cands, action=idx, behaviour=beh, next_obs=res.obs,
                              status=res.status, failure_class=res.failure_class, reward=res.reward, done=res.done,
                              achieved=res.achieved, authorization="servicelab:offline-simulated",
                              model=dict(model_info or {}),
                              extra={"world": task.world_seed, "feature": task.feature}))
        agent.observe(texts[idx], res.obs, res.reward, res.achieved, texts)
        obs = res.obs
        t += 1
    s = EpisodeSummary(lifetime=lifetime, episode=episode, index=index, world=task.world_seed, feature=task.feature,
                       agent=agent.name, achieved=t_ach is not None, t_achieved=t_ach, decisions=t,
                       verified_return=realised_return(0, rewards, t_ach, GAMMA_EVAL), pass_share=task.pass_share(),
                       mass_good=float(np.mean(mass_good)) if mass_good else float("nan"),
                       chose_good=float(np.mean(chose_good)) if chose_good else 0.0, seconds=time.time() - t0)
    agent.end_episode(asdict(s))
    return s


def write_jsonl(path: str | Path, rows: Sequence[Dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, default=str) + "\n")


# ------------------------------------------------------------------------------------------------ simple controls
class UniformAgent:
    """Uniformly random over the candidate set (the floor; LC: 2.5 % achievement)."""
    name = "uniform"

    def begin_episode(self, goal_text, obs_text, cand_texts):
        pass

    def act(self, cand_texts, rng):
        k = len(cand_texts)
        i = int(rng.integers(k))
        return i, Behaviour(policy="uniform", probs=[1.0 / k] * k)

    def observe(self, *a, **k):
        pass

    def end_episode(self, summary):
        pass


class ArrowAgent:
    """Adapter: :class:`cam_reuse.path_b.arrow_agent.ArrowLearner` as an :class:`Agent` (samples its policy)."""

    def __init__(self, learner, name: str = "arrow"):
        self.learner, self.name = learner, name

    def begin_episode(self, goal_text, obs_text, cand_texts):
        self.learner.begin_episode(goal_text, obs_text, cand_texts)

    def act(self, cand_texts, rng):
        p = self.learner.policy(cand_texts).astype(np.float64)
        p = p / p.sum()
        i = int(rng.choice(len(p), p=p))
        return i, Behaviour(policy=self.name, version=f"u{self.learner.n_updates}", probs=[float(x) for x in p],
                            temperature=1.0)

    def observe(self, action_text, obs_text, rew, achieved, next_cand_texts):
        self.learner.observe(action_text, obs_text, rew, achieved, next_cand_texts)

    def end_episode(self, summary):
        pass
