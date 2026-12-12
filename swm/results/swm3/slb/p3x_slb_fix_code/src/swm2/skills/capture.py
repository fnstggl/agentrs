"""Stage 1, capture: full primitive traces as the agent saw them (diagnosis §4.2 stage 1).

Sources:
* a live ``swm2.runtime`` episode (``Episode2`` + its ``Transition``s; observations untruncated, the agent's
  reasoning text per turn taken from the conversation);
* v1 pilot trajectories on disk (``results/<run>/trajectories/*.json``; observations stored up to the v1 adapter's
  12,000-character limit), for the offline tests.

A trace holds only what an agent sees: actions, arguments, success flags, observations, the task text and the scalar
feedback the protocol gives after the task. It never holds simulator state, rubric or assertions.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Iterable


@dataclasses.dataclass
class TraceStep:
    i: int
    action: str
    args: dict[str, Any]
    ok: bool
    obs: str
    source: str = "llm"           # "llm" | "skill:<name>" | "probe:<x>"
    turn: int = -1
    reasoning: str = ""           # the agent's text for the turn that issued this action (first step of a turn)


@dataclasses.dataclass
class Trace:
    trace_id: str
    env: str
    instance_ref: str             # the environment instance (AB: the dev task name)
    instruction: str
    steps: list[TraceStep]
    outcome: dict[str, Any] = dataclasses.field(default_factory=dict)   # scalar feedback only: success, score
    origin: str = ""              # "episode2" | "v1-trajectory"
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def success(self) -> bool:
        return bool(self.outcome.get("success"))

    def step(self, i: int) -> TraceStep:
        return self.steps[i]

    def ref(self, i: int | None = None) -> str:
        return f"trace:{self.trace_id}" + (f"#{i}" if i is not None else "")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Trace":
        d = dict(d)
        d["steps"] = [TraceStep(**s) for s in d.get("steps") or []]
        return cls(**d)


def _reasoning_by_turn(messages: list[dict[str, Any]]) -> dict[int, str]:
    out: dict[int, str] = {}
    turn = -1
    for m in messages or []:
        if m.get("role") == "assistant":
            turn += 1
            txt = (m.get("content") or "").strip()
            rc = (m.get("reasoning_content") or "").strip()
            out[turn] = (txt + ("\n" + rc if rc else "")).strip()
    return out


def from_episode(ep: Any, *, env_name: str = "", feedback: dict[str, Any] | None = None,
                 trace_id: str | None = None) -> Trace:
    """Trace from a ``swm2.runtime.Episode2``. ``feedback``: the scalar outcome the protocol allows the learner."""
    reasons = _reasoning_by_turn(getattr(ep, "messages", []) or [])
    steps: list[TraceStep] = []
    seen_turns: set[int] = set()
    for tr in ep.transitions:
        first = tr.turn not in seen_turns
        seen_turns.add(tr.turn)
        steps.append(TraceStep(tr.step, tr.action, dict(tr.args), bool(tr.ok), str(tr.observation), tr.source,
                               tr.turn, reasons.get(tr.turn, "") if first else ""))
    task = ep.task
    instr = task.instruction if not getattr(task, "context", "") else f"{task.context}\n\n{task.instruction}"
    tid = trace_id or f"{env_name or (steps[0].action if steps else 'env')}:{task.id}:{int(ep.wall_s * 1000) % 100000}"
    return Trace(tid, env_name or (ep.transitions[0].env if ep.transitions else ""), task.id, instr, steps,
                 dict(feedback or {}), "episode2", {"stopped": ep.stopped, "turns": ep.n_turns})


def from_v1_trajectory(path: str | Path, *, env_name: str = "automationbench", run: str = "") -> Trace:
    """Trace from a v1 harness trajectory file (results/<run>/trajectories/<name>.json)."""
    p = Path(path)
    d = json.loads(p.read_text())
    steps = []
    for s in d.get("steps", []):
        if s.get("kind") != "action":
            continue
        steps.append(TraceStep(int(s["i"]), s["name"], dict(s.get("args") or {}), bool(s.get("ok")), str(s.get("obs", "")),
                               "llm"))
    out = d.get("outcome") or {}
    run = run or p.parent.parent.name
    return Trace(f"{run}/{p.stem}", env_name, d["task"]["id"], d["task"].get("instruction", ""), steps,
                 {"success": bool(out.get("success")), "score": out.get("score")}, "v1-trajectory",
                 {"file": str(p)})


class TraceStore:
    """In-memory set of traces with JSONL persistence."""

    def __init__(self, traces: Iterable[Trace] = ()):
        self.traces: dict[str, Trace] = {}
        for t in traces:
            self.add(t)

    def add(self, t: Trace) -> Trace:
        self.traces[t.trace_id] = t
        return t

    def get(self, trace_id: str) -> Trace:
        return self.traces[trace_id]

    def all(self) -> list[Trace]:
        return list(self.traces.values())

    def by_instance(self, ref: str) -> list[Trace]:
        return [t for t in self.traces.values() if t.instance_ref == ref]

    def save(self, path: str | Path) -> None:
        with Path(path).open("w") as f:
            for t in self.traces.values():
                f.write(json.dumps(t.to_dict()) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "TraceStore":
        return cls(Trace.from_dict(json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip())


__all__ = ["TraceStep", "Trace", "TraceStore", "from_episode", "from_v1_trajectory"]
