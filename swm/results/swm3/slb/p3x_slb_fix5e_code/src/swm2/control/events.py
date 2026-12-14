"""Typed runtime events and a small in-process bus (``SWMConfig.online_context``).

The executor loop (``swm2.runtime.loop``) publishes the primary events -- ``ObservationReceived`` (every tool result),
``ActionExecuted`` (every primitive environment action, after the plugins' ``after_action`` hooks) and
``TaskCompleted``. Subscribers derive the others: the fast learner (``swm2.control.overlay``) publishes
``TransitionObserved``, ``ConstraintDiscovered``, ``NovelStateDiscovered`` and ``ProcedureRepeated``; the controller
publishes ``PredictionFailed`` when an action that a shown item recommended fails.

Delivery is synchronous and in publication order; an event published from inside a handler is queued and delivered
after the current one (no re-entrancy). A handler that raises never breaks the task: the error is kept in
``EventBus.errors``. Every event gets an id ``ev<n>`` unique in its bus (one bus per task)."""
from __future__ import annotations

import dataclasses
from typing import Any, Callable


@dataclasses.dataclass
class Event:
    id: str = dataclasses.field(default="", init=False)
    action_index: int = -1  # index of the primitive action the event belongs to (-1: before the first action)
    turn: int = -1

    @property
    def kind(self) -> str:
        return type(self).__name__

    def as_dict(self) -> dict[str, Any]:
        return {"event": self.kind, **dataclasses.asdict(self)}


@dataclasses.dataclass
class ObservationReceived(Event):
    tool: str = ""
    ok: bool = True
    chars: int = 0
    primitive: bool = True  # False: a plugin tool or a call that never reached the environment


@dataclasses.dataclass
class ActionExecuted(Event):
    action: str = ""
    args: dict[str, Any] = dataclasses.field(default_factory=dict)
    ok: bool = True
    observation: str = ""
    source: str = "llm"


@dataclasses.dataclass
class TransitionObserved(Event):
    key: str = ""
    service: str = ""
    ok: bool = True
    error: str = ""
    new_entities: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class PredictionFailed(Event):
    item: str = ""       # the shown item (or overlay entry) whose expectation failed
    key: str = ""
    expected: str = ""
    observed: str = ""


@dataclasses.dataclass
class ConstraintDiscovered(Event):
    constraint: str = ""  # service_not_connected | requires_field | endpoint_missing | works_with_fields
    subject: dict[str, Any] = dataclasses.field(default_factory=dict)
    status: str = "observed"  # observed (the environment said so) | provisional (inferred)
    overlay_id: str = ""


@dataclasses.dataclass
class NovelStateDiscovered(Event):
    what: str = ""  # "operation" | "service"
    name: str = ""


@dataclasses.dataclass
class ProcedureRepeated(Event):
    what: str = ""  # "identical_call" | "sequence"
    keys: list[str] = dataclasses.field(default_factory=list)
    count: int = 0


@dataclasses.dataclass
class TaskCompleted(Event):
    stopped: str = ""
    turns: int = 0
    actions: int = 0


EVENT_TYPES = (ObservationReceived, ActionExecuted, TransitionObserved, PredictionFailed, ConstraintDiscovered,
               NovelStateDiscovered, ProcedureRepeated, TaskCompleted)


class EventBus:
    def __init__(self, keep: int = 2000) -> None:
        self._subs: list[tuple[type | None, Callable[[Event], Any]]] = []
        self._queue: list[Event] = []
        self._busy = False
        self.n = 0
        self.keep = keep
        self.log: list[dict[str, Any]] = []   # compact record of every event (observations are not copied)
        self.errors: list[dict[str, Any]] = []

    def subscribe(self, kind: type | None, handler: Callable[[Event], Any]) -> None:
        """``kind=None`` subscribes to every event."""
        self._subs.append((kind, handler))

    def publish(self, ev: Event) -> Event:
        self.n += 1
        ev.id = f"ev{self.n}"
        if len(self.log) < self.keep:
            d = ev.as_dict()
            if "observation" in d:
                d["observation"] = str(d["observation"])[:200]
            self.log.append(d)
        self._queue.append(ev)
        if self._busy:
            return ev
        self._busy = True
        try:
            while self._queue:
                cur = self._queue.pop(0)
                for kind, h in list(self._subs):
                    if kind is None or isinstance(cur, kind):
                        try:
                            h(cur)
                        except Exception as ex:  # noqa: BLE001 -- a subscriber bug must not end the task
                            self.errors.append({"event": cur.id, "kind": cur.kind,
                                                "error": f"{type(ex).__name__}: {ex}"[:300]})
        finally:
            self._busy = False
        return ev

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for d in self.log:
            out[d["event"]] = out.get(d["event"], 0) + 1
        return out


__all__ = ["Event", "EventBus", "EVENT_TYPES", "ObservationReceived", "ActionExecuted", "TransitionObserved",
           "PredictionFailed", "ConstraintDiscovered", "NovelStateDiscovered", "ProcedureRepeated", "TaskCompleted"]
