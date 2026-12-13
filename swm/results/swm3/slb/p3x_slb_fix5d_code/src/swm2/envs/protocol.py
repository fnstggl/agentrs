"""The contract between SWM v2 and a step-level development environment, and the scalar feedback protocol.

A *development environment* (``DevEnvironment``) hands out task instances and grades them on the evaluator side:

* ``make(ref, t)`` -> (step env, ``swm.agent.Task``). The step env is v1's ``ToolEnvironment`` (``tool_schemas()``,
  ``execute(name, args) -> (ok, observation)``), so the runtime loop drives it one primitive action at a time.
* ``evaluate(ref, env, episode)`` -> ``Feedback``. Grading may read the environment's private state (that is what
  an evaluator does); the learner never sees anything but the returned scalar feedback.
* ``action_key(name, args)`` -> (world-model action key, world-model args): how a primitive call is named for the
  world model (identity for environments whose tools are already actions; method + normalised route for REST).
* ``scope(task)`` -> the knowledge-repository scope path of a task (``domain/job``).

Feedback protocol (identical for every condition, every environment): after a learning-stream task the learner may
see ``success`` (bool), ``score`` (partial credit in [0, 1]) and the fixed sentence ``feedback_text`` builds from
them -- nothing else (no rubric, no assertions, no expected end state).
"""
from __future__ import annotations

import dataclasses
from typing import Any, Protocol

from swm.agent import Task


@dataclasses.dataclass
class Feedback:
    success: bool
    score: float
    text: str

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @property
    def reward(self) -> float:
        """The scalar the world model receives as the ``reward`` target of the decision transition."""
        return 1.0 if self.success else 0.0


def feedback_text(success: bool, score: float) -> str:
    """Same wording as the v1 AutomationBench adapter (swm/adapters/automationbench.py ``feedback``)."""
    if success:
        return "The reviewer checked the end state of the systems: the task was completed correctly."
    return ("The reviewer checked the end state of the systems: the task was NOT completed correctly "
            f"(partial credit {score:.2f} of the required end-state checks passed).")


def scalar_feedback(success: bool, score: float) -> Feedback:
    score = max(0.0, min(1.0, float(score)))
    return Feedback(bool(success), round(score, 4), feedback_text(bool(success), score))


class StepEnv(Protocol):
    def tool_schemas(self) -> list[dict[str, Any]]: ...
    def execute(self, name: str, args: dict[str, Any]) -> tuple[bool, str]: ...


class DevEnvironment(Protocol):
    name: str

    def task_refs(self) -> list[str]: ...
    def make(self, ref: str, t: int = 0) -> tuple[StepEnv, Task]: ...
    def evaluate(self, ref: str, env: StepEnv, episode: Any) -> Feedback: ...
    def action_key(self, name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]: ...
    def scope(self, task: Task) -> str: ...
