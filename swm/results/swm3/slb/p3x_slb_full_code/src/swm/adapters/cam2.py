"""CAM 2.0 bridge: run the SWM agent/learner on any CAM2 ``EnvironmentAdapter`` (agentrs/src/agentrs/cam2/envs).

Import cost: only ``agentrs.cam2.envs.base`` and ``agentrs.cam2.tools`` (stdlib dataclasses; no torch). Put
``src`` (the agentRS package root) on PYTHONPATH.

Mapping
  CAM2 ToolSpec(name, args: element|enum|text|json)  ->  OpenAI function schema (element -> string eid, enum -> enum,
                                                          text -> string, json -> object)
  swm execute(name, args)                            ->  ToolCall(tool, element, enum, text) -> adapter.step()
  CAM2 Observation(goal, elements, text)             ->  text observation (elements listed as "[eid] role: text")
  CAM2 evaluate() -> EvalResult(success, score)      ->  swm Outcome (the benchmark's own evaluator, unchanged)
Tools whose ``effect`` is ``external`` are refused here exactly as CAM2's ToolGate refuses them.

The reverse direction (SWM -> CAM training data) is ``export_bc_jsonl``: successful SWM-agent episodes become
ToolCall sequences per TaskRef, the format CAM2's ``training/bc.py`` warm start consumes after conversion to
``Transition(Source.TEACHER)`` on the CAM side (that conversion needs torch and lives in agentrs, not here).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentrs.cam2.envs.base import EnvironmentAdapter, TaskRef
from agentrs.cam2.tools import Observation, ToolCall, ToolSpec

from ..agent import Episode, Task
from ..learner import Outcome


def tool_schema(spec: ToolSpec) -> dict[str, Any]:
    props: dict[str, Any] = {}
    req = []
    for a in spec.args:
        if a.type == "element":
            p: dict[str, Any] = {"type": "string", "description": f"element id from the observation. {a.description}"}
        elif a.type == "enum":
            p = {"type": "string", "enum": [str(o) for o in a.options], "description": a.description}
        elif a.type == "json":
            p = {"type": "object", "description": a.description}
        else:
            p = {"type": "string", "description": a.description}
        props[a.name] = p
        if a.required:
            req.append(a.name)
    return {"type": "function", "function": {"name": spec.name, "description": spec.description,
                                             "parameters": {"type": "object", "properties": props, "required": req}}}


def render_obs(obs: Observation, limit: int = 60) -> str:
    els = "\n".join(f"[{e.eid}] {e.role}: {e.text}" for e in obs.elements[:limit] if e.targetable)
    more = f"\n... ({len(obs.elements) - limit} more elements)" if len(obs.elements) > limit else ""
    fb = f"\nfeedback: {obs.text}" if obs.text else ""
    return f"{els}{more}{fb}".strip() or "(empty observation)"


class CAM2Env:
    """swm ToolEnvironment over one reset CAM2 adapter."""

    def __init__(self, adapter: EnvironmentAdapter, ref: TaskRef) -> None:
        self.adapter = adapter
        self.ref = ref
        self.first_obs = adapter.reset(ref)
        self.specs = {t.name: t for t in adapter.available_tools() if t.effect != "external"}
        self.done = False

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [tool_schema(s) for s in self.specs.values()]

    def execute(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        spec = self.specs.get(name)
        if spec is None:
            return False, f"unknown or refused tool {name!r}"
        if self.done:
            return False, "the task has already ended"
        call = ToolCall(tool=name)
        for a in spec.args:
            v = args.get(a.name)
            if v is None:
                continue
            if a.type == "element":
                call.element = str(v)
            elif a.type == "enum":
                call.enum = str(v)
            else:
                call.text = v if isinstance(v, str) else json.dumps(v)
        res = self.adapter.step(call)
        self.done = res.terminated or res.truncated
        ok = not res.obs.text.startswith("invalid action")
        tail = " (episode ended)" if self.done else ""
        return ok, render_obs(res.obs) + tail


class CAM2Adapter:
    """swm harness Adapter over a CAM2 EnvironmentAdapter factory and a list of TaskRefs."""

    obs_limit = 6000

    def __init__(self, make_adapter, name: str = "cam2") -> None:
        self.make_adapter = make_adapter
        self.name = name

    def make(self, ref: TaskRef) -> tuple[CAM2Env, Task]:
        env = CAM2Env(self.make_adapter(), ref)
        o = env.first_obs
        task = Task(id=ref.key(), instruction=f"{o.goal}\n\nCurrent screen:\n{render_obs(o)}", domain=ref.env)
        return env, task

    def evaluate(self, ref: TaskRef, env: CAM2Env, ep: Episode) -> Outcome:
        r = env.adapter.evaluate()
        return Outcome(bool(r.success), float(r.score))

    def feedback(self, ref: TaskRef, outcome: Outcome) -> Outcome:
        return Outcome(outcome.success, outcome.score,
                       "The task was completed successfully." if outcome.success else
                       f"The task was not completed (score {outcome.score:.2f}).")

    def action_descriptions(self) -> dict[str, str]:
        return {t.name: t.doc() for t in self.make_adapter().available_tools()}


def export_bc_jsonl(episodes: list[tuple[TaskRef, Episode, Outcome]], path: str | Path) -> int:
    """Write successful episodes as {task, calls: [ToolCall fields...]} lines for CAM2 behaviour cloning."""
    n = 0
    with Path(path).open("w") as f:
        for ref, ep, out in episodes:
            if not out.success:
                continue
            calls = [{"tool": s.name, **{k: v for k, v in s.args.items()}} for s in ep.steps if s.kind == "action"]
            f.write(json.dumps({"task": ref.key(), "env": ref.env, "family": ref.family, "seed": ref.seed,
                                "instance": ref.instance, "calls": calls, "source": "swm_teacher"}) + "\n")
            n += 1
    return n
