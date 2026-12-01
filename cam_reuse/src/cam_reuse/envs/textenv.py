"""A minimal text-and-tools task interface for CAM Reuse learners across environment families, and an episode runner
for Ornith on any of them (several episodes in lockstep, one batched generate per step).

A task exposes native tool definitions, an objective text, an initial observation and ``act(call)`` for a parsed
native tool call (``None`` = no parseable call). Rewards are the environment's *verified progress* (a change of an
independently computed measure toward the objective) and ``achieved`` is the verified objective check; the
episode's return is CAM Live's ``realised_return`` (gamma 0.9), as in ServiceLab. Every decision is stored in the
experience contract (``source = real``); open-ended actions are recorded as a single proposed candidate.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

import cam_reuse  # noqa: F401
from cam_live.predict.lc import realised_return

from ..experience import Behaviour, Candidate, ExperienceStore, Step

GAMMA = 0.9


@dataclass
class StepOut:
    obs: str
    reward: float = 0.0               # verified progress toward the objective at this step
    achieved: bool = False
    failure_class: str = "none"       # none | invalid | failed | noop | info
    action_text: str = ""
    info: Dict[str, Any] = field(default_factory=dict)


class TextTask:
    family = "base"
    budget = 12
    show_budget = True              # remaining actions in every observation (a budgeted agent knows its budget)

    def __init__(self):
        self.t = 0
        self.done = False
        self.history: List[tuple] = []

    # to implement
    objective: str = ""
    env_id: str = ""
    tools: List[Dict[str, Any]] = []

    def initial_obs(self) -> str:
        raise NotImplementedError

    def _act(self, name: str, args: Dict[str, Any]) -> StepOut:
        raise NotImplementedError

    def act(self, call: Optional[Dict[str, Any]]) -> StepOut:
        if self.done:
            raise RuntimeError("episode finished")
        names = {t["function"]["name"] for t in self.tools}
        if not call:
            out = StepOut("invalid action: no tool call; nothing changed", failure_class="invalid",
                          action_text="(no tool call)", info={"invalid": "no_call"})
        elif call.get("name") not in names:
            out = StepOut(f"invalid action: unknown tool {call.get('name')!r}; nothing changed", failure_class="invalid",
                          action_text=f"{call.get('name')}(?)", info={"invalid": "unknown_tool"})
        else:
            out = self._act(str(call["name"]), dict(call.get("arguments") or {}))
        self.t += 1
        if out.achieved or self.t >= self.budget:
            self.done = True
        if self.show_budget and not self.done:
            out.obs += f" [{self.budget - self.t} actions left]"
        self.history.append((out.action_text, out.obs))
        return out


@dataclass
class EpisodeOut:
    task: TextTask
    rewards: List[float] = field(default_factory=list)
    t_ach: Optional[int] = None
    invalid: int = 0
    repeats_after_failure: int = 0
    seconds: float = 0.0

    def summary(self) -> Dict[str, Any]:
        t = self.task
        return {"family": t.family, "env": t.env_id, "achieved": self.t_ach is not None, "t_achieved": self.t_ach,
                "decisions": len(self.rewards), "return": realised_return(0, self.rewards, self.t_ach, GAMMA),
                "progress": float(sum(self.rewards)), "invalid": self.invalid,
                "repeats_after_failure": self.repeats_after_failure, "seconds": self.seconds}


def run_episodes(policy, tasks: Sequence[TextTask], *, adapter: bool, temperature: float = 1.0,
                 max_new_tokens: int = 128, seed: int = 0, store: Optional[ExperienceStore] = None,
                 lifetime: str = "run", on_decision: Optional[Callable] = None,
                 adapter_names: Optional[Sequence[str]] = None, logprobs: bool = True,
                 extra_context: Optional[Sequence[str]] = None,
                 episode_ids: Optional[Sequence[str]] = None) -> List[EpisodeOut]:
    from ..path_a.ornith_policy import parse_call
    eps = [EpisodeOut(t) for t in tasks]
    hist: List[List[tuple]] = [[] for _ in tasks]            # (call dict, response) for the prompt
    obs = [t.initial_obs() for t in tasks]
    t0 = time.time()
    step = 0
    while True:
        live = [i for i, t in enumerate(tasks) if not t.done]
        if not live:
            break
        prompts = [policy.render(policy.messages(tasks[i].objective, hist[i], obs[i],
                                                 extra_context[i] if extra_context else ""), tasks[i].tools)
                   for i in live]
        gens = policy.generate(prompts, max_new_tokens=max_new_tokens, temperature=temperature,
                               seed=seed * 100003 + step, adapter=adapter, logprobs=logprobs,
                               adapter_names=[adapter_names[i] for i in live] if adapter_names else None)
        for i, pr, g in zip(live, prompts, gens):
            task, ep = tasks[i], eps[i]
            if on_decision is not None:
                on_decision(i, pr, g)
            call = parse_call(g.text)
            prev = task.history[-1] if task.history else None
            out = task.act(call)
            if out.failure_class == "invalid":
                ep.invalid += 1
            if prev is not None and prev[0] == out.action_text and str(prev[1]).startswith(("invalid", "failed")):
                ep.repeats_after_failure += 1
            ep.rewards.append(float(out.reward))
            if out.achieved and ep.t_ach is None:
                ep.t_ach = task.t - 1
            if store is not None:
                store.append(Step(
                    lifetime=lifetime, episode=f"{lifetime}/" + (episode_ids[i] if episode_ids else
                                                                  f"{task.env_id}/{i}-s{seed}"),
                    t=task.t - 1, objective=task.objective,
                    env=task.env_id, obs=obs[i],
                    candidates=[Candidate(text=out.action_text or g.text[-200:], op=(call or {}).get("name", "none"),
                                          args={k: str(v) for k, v in ((call or {}).get("arguments") or {}).items()},
                                          provenance="ornith")], action=0,
                    behaviour=Behaviour(policy="ornith", version=(adapter_names or [""] * len(tasks))[i] if
                                        adapter_names else ("adapter" if adapter else "frozen"), generated=g.text,
                                        token_logprobs=g.token_logprobs, temperature=temperature,
                                        prompt_sha256=hashlib.sha256(pr.encode()).hexdigest()),
                    next_obs=out.obs, status="failed" if out.failure_class in ("invalid", "failed") else "ok",
                    failure_class=out.failure_class, reward=float(out.reward), done=task.done,
                    achieved=bool(out.achieved), authorization=f"{task.family}:offline-simulated",
                    extra={"family": task.family, "call": call, "prompt_tokens": g.prompt_tokens,
                           **{k: v for k, v in out.info.items() if k != "hidden"}}))
            c = call if call and call.get("name") in {x["function"]["name"] for x in task.tools} else \
                {"name": (call or {}).get("name", "none"), "arguments": (call or {}).get("arguments", {})}
            hist[i].append((c, out.obs))
            obs[i] = out.obs
        step += 1
    for ep in eps:
        ep.seconds = time.time() - t0
    return eps


def tool(name: str, description: str, props: Dict[str, Any], required: Sequence[str]) -> Dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": props,
                                                            "required": list(required)}}}
