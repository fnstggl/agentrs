"""Step-level executor loop for SWM v2, with plugin hooks (ARCHITECTURE_V2 §2, §4, §8).

The loop owns the conversation with the executor LLM and the environment. Everything the world model does at
run time goes through *plugins*, so the loop knows nothing about knowledge, world-model or skill internals:

* ``brief(task)``            -> text appended to the system prompt (bounded by the plugin);
* ``tools(task)``            -> extra executor tools (``swm_search``, ``wm_predict``, ``skill_<name>`` ...);
* ``before_action(ctx, a)``  -> called before every primitive environment action (L0: record a prediction);
* ``after_action(ctx, t)``   -> called after it with the ``Transition``; may return an *in-task note* that is
                                appended to the observation the executor sees next (L0/L1, criterion E);
* ``on_task_end(ctx, ep)``   -> post-task hook (L2 learning happens there, outside the executor's budget);
* ``before_turn(ctx)``       -> optional, only with ``online_context=True``: called at every decision boundary (before
                                each executor turn); may return a short note of dynamic context. Notes are APPENDED
                                to the conversation (to the newest, not yet sent message, or as a message of their
                                own with ``context_role``); the system prompt and everything already sent are never
                                rewritten, so a provider's prompt cache keeps hitting.

Runtime events (``swm2.control.events``): when a plugin carries an event bus (attribute ``bus``) or one is passed to
``run_task``, the loop publishes ``ObservationReceived`` for every tool result, ``ActionExecuted`` for every
primitive action (after the ``after_action`` hooks, so plugin state is current) and ``TaskCompleted``.

Every primitive action -- whether the LLM issued it or a skill did -- goes through ``RunContext.execute``, so
the transition log, the System-1 accounting (actions by source) and the plugin hooks see all of them. The
transition record holds only what an agent observes: action, arguments, success flag, observation text.

The environment protocol is v1's ``ToolEnvironment`` (``tool_schemas()``, ``execute(name, args)``), so the
v1 adapters (AutomationBench, ...) plug in unchanged.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from typing import Any, Callable, Protocol, runtime_checkable

from swm.agent import Task, ToolEnvironment
from swm.llm import Usage

SYSTEM_BASE = (
    "You are an agent operating software through tools. Use the tools to complete the task; when the task is "
    "complete (or impossible), reply with a final message and no tool call."
)
NOTE_HEADER = "[note from your world model]"
CONTEXT_HEADER = "[context update]"
BUDGET_HEADER = "[budget]"


def budget_line(turns_used: int, max_turns: int, actions_used: int, max_actions: int | None, *,
                final_turn_executes: bool = True) -> str:
    """The remaining executor budget, as shown after every tool result when ``show_budget`` is on (R2.0)."""
    left = max(0, max_turns - turns_used)
    tail = "" if final_turn_executes else " (tool calls in the last turn are not executed)"
    acts = (f"{actions_used} actions used, no action cap" if not max_actions
            else f"{max(0, max_actions - actions_used)} of {max_actions} actions left")
    return f"{BUDGET_HEADER} {left} of {max_turns} turns left{tail}; {acts}."


@dataclasses.dataclass
class Transition:
    """One primitive environment action as the agent observed it (ARCHITECTURE_V2 §3.1)."""
    env: str
    task_id: str
    step: int  # index in this task's transition log
    action: str
    args: dict[str, Any]
    ok: bool
    observation: str
    source: str = "llm"  # "llm" | "skill:<name>" | "probe:<plugin>"
    turn: int = -1  # executor turn that caused it
    t: float = 0.0

    @property
    def obs_digest(self) -> str:
        return hashlib.sha1(self.observation.encode()).hexdigest()[:12]

    def as_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["obs_digest"] = self.obs_digest
        return d


@dataclasses.dataclass
class ToolResult:
    ok: bool
    observation: str


@dataclasses.dataclass
class ToolSpec:
    """An executor tool provided by a plugin. ``handler(ctx, args)`` runs it; primitive actions it needs go
    through ``ctx.execute(..., source=...)``."""
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[["RunContext", dict[str, Any]], ToolResult]
    plugin: str = ""

    def schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


@runtime_checkable
class Plugin(Protocol):
    name: str

    def brief(self, task: Task) -> str: ...
    def tools(self, task: Task) -> list[ToolSpec]: ...
    def before_action(self, ctx: "RunContext", action: str, args: dict[str, Any]) -> None: ...
    def after_action(self, ctx: "RunContext", tr: Transition) -> str | None: ...
    def on_task_end(self, ctx: "RunContext", episode: "Episode2") -> None: ...


class BasePlugin:
    """No-op defaults, so a plugin implements only the hooks it needs."""
    name = "base"

    def brief(self, task: Task) -> str:
        return ""

    def tools(self, task: Task) -> list[ToolSpec]:
        return []

    def before_action(self, ctx: "RunContext", action: str, args: dict[str, Any]) -> None:
        return None

    def after_action(self, ctx: "RunContext", tr: Transition) -> str | None:
        return None

    def on_task_end(self, ctx: "RunContext", episode: "Episode2") -> None:
        return None

    def before_turn(self, ctx: "RunContext") -> str | None:
        return None


@dataclasses.dataclass
class NoteEvent:
    turn: int
    step: int  # transition index the note followed
    plugin: str
    text: str


class RunContext:
    """Per-task state shared by the loop and the plugins."""

    def __init__(self, env: ToolEnvironment, task: Task, plugins: list[Plugin], *, env_name: str = "",
                 obs_limit: int = 3000, max_actions: int | None = 200) -> None:
        self.env = env
        self.task = task
        self.plugins = plugins
        self.env_name = env_name or type(env).__name__
        self.obs_limit = obs_limit
        self.max_actions = max_actions or None  # None or 0: no cap on primitive actions
        self.max_turns = 0  # set by run_task
        self.transitions: list[Transition] = []
        self.notes: list[NoteEvent] = []
        self.turn = -1
        self._pending_notes: list[tuple[str, str]] = []
        self.scratch: dict[str, Any] = {}  # per-task plugin state (keyed by plugin name by convention)
        self.events: list[dict[str, Any]] = []  # free-form plugin events for the trace bundle
        self.bus: Any = None  # swm2.control.events.EventBus when a plugin (or the caller) provides one
        self.context_notes: list[NoteEvent] = []  # notes injected at decision boundaries (online_context)

    def emit(self, kind: str, **data: Any) -> None:
        """Publish a typed runtime event on the task's bus (no-op without a bus)."""
        if self.bus is None:
            return
        from swm2.control import events as _ev  # noqa: PLC0415 -- only when a bus exists
        self.bus.publish(getattr(_ev, kind)(action_index=len(self.transitions) - 1, turn=self.turn, **data))

    def execute(self, action: str, args: dict[str, Any], *, source: str = "llm") -> tuple[bool, str]:
        """Run one primitive environment action, record it and fire the plugin hooks."""
        if self.max_actions is not None and len(self.transitions) >= self.max_actions:
            return False, f"action budget of {self.max_actions} primitive actions exhausted"
        if source == "llm":   # a plugin may veto the agent's OWN action before it reaches the environment
            for p in self.plugins:   # (``veto(ctx, action, args) -> message | None``; nothing is executed or recorded)
                veto = getattr(p, "veto", None)
                msg = veto(self, action, args) if callable(veto) else None
                if msg:
                    return False, str(msg)
        for p in self.plugins:
            p.before_action(self, action, args)
        ok, obs = self.env.execute(action, args)
        tr = Transition(self.env_name, self.task.id, len(self.transitions), action, dict(args), bool(ok),
                        str(obs), source, self.turn, time.time())
        self.transitions.append(tr)
        for p in self.plugins:
            note = p.after_action(self, tr)
            if note:
                self._pending_notes.append((p.name, note))
                self.notes.append(NoteEvent(self.turn, tr.step, p.name, note))
        self.emit("ActionExecuted", action=action, args=dict(args), ok=tr.ok, observation=tr.observation,
                  source=source)
        return tr.ok, tr.observation

    def log(self, plugin: str, kind: str, **data: Any) -> None:
        self.events.append({"plugin": plugin, "kind": kind, "turn": self.turn,
                            "step": len(self.transitions) - 1, **data})

    def take_notes(self) -> str:
        if not self._pending_notes:
            return ""
        txt = "\n".join(f"{NOTE_HEADER} {n}" for _, n in self._pending_notes)
        self._pending_notes.clear()
        return txt


@dataclasses.dataclass
class Episode2:
    task: Task
    transitions: list[Transition]
    final: str
    stopped: str  # "final" | "max_turns" | "error"
    usage: Usage
    n_turns: int
    tool_calls: list[dict[str, Any]]  # every executor tool call: {turn, name, plugin, ok}
    notes: list[NoteEvent]
    events: list[dict[str, Any]]
    brief_chars: int
    wall_s: float
    messages: list[dict[str, Any]] = dataclasses.field(default_factory=list, repr=False)

    def actions_by_source(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.transitions:
            k = t.source.split(":", 1)[0]
            out[k] = out.get(k, 0) + 1
        return out

    def summary(self) -> dict[str, Any]:
        return {"task": self.task.id, "stopped": self.stopped, "turns": self.n_turns,
                "actions": len(self.transitions), "actions_by_source": self.actions_by_source(),
                "plugin_tool_calls": sum(1 for c in self.tool_calls if c["plugin"]),
                "notes": len(self.notes), "usage": self.usage.as_dict(), "brief_chars": self.brief_chars,
                "wall_s": round(self.wall_s, 2)}

    def as_dict(self) -> dict[str, Any]:
        return {**self.summary(), "final": self.final,
                "transitions": [t.as_dict() for t in self.transitions],
                "tool_calls": self.tool_calls, "notes": [dataclasses.asdict(n) for n in self.notes],
                "events": self.events}


class ChatModel(Protocol):
    def chat(self, messages: list[dict[str, Any]], *, purpose: str, tools: list[dict[str, Any]] | None = None,
             max_tokens: int = 4096, meta: dict[str, Any] | None = None, **kw: Any) -> Any: ...


def run_task(llm: ChatModel, env: ToolEnvironment, task: Task, plugins: list[Plugin] | None = None, *,
             env_name: str = "", system: str | None = None, max_turns: int = 30, max_actions: int | None = 200,
             obs_limit: int = 3000, max_tokens: int = 4096, call_end_hooks: bool = True,
             execute_final_turn: bool = True, show_budget: bool = False, online_context: bool = False,
             context_role: str = "tool", bus: Any = None) -> tuple[Episode2, RunContext]:
    """Run one task with the executor LLM. Returns the episode record and the context (for the trace bundle).

    Plugin tools are dispatched by name; any other tool name goes to the environment as a primitive action.

    Budget (R2.0): ``max_turns`` counts executor responses (one response may carry several parallel tool calls,
    all executed); ``max_actions`` caps primitive environment actions (``None`` or 0: no cap).
    ``execute_final_turn=False`` follows ``verifiers.MultiTurnEnv``: the rollout stops once ``max_turns`` responses
    exist, so tool calls in the last allowed response are not executed. ``show_budget`` appends the remaining
    turn and action budget to every tool result (``budget_line``).

    ``online_context`` (default off): before every executor turn each plugin's ``before_turn(ctx)`` may return a
    short note; the notes are appended under ``CONTEXT_HEADER`` -- ``context_role="tool"`` (default) to the newest
    message, which the executor has not seen yet (the last tool result; the user message before the first turn),
    else as a separate message of that role (``"system"`` / ``"user"``). Nothing already sent is changed.
    ``bus``: event bus for the typed runtime events (default: the first plugin attribute ``bus`` that is set).
    """
    plugins = list(plugins or [])
    t0 = time.time()
    ctx = RunContext(env, task, plugins, env_name=env_name, obs_limit=obs_limit, max_actions=max_actions)
    ctx.max_turns = max_turns
    ctx.bus = bus if bus is not None else next((b for b in (getattr(p, "bus", None) for p in plugins)
                                                if b is not None), None)
    sys_txt = system or task.meta.get("system") or SYSTEM_BASE
    briefs = [b for b in (p.brief(task) for p in plugins) if b]
    brief = "\n\n".join(briefs)
    if brief:
        sys_txt += "\n\n" + brief
    user = task.instruction if not task.context else f"{task.context}\n\n{task.instruction}"
    messages: list[dict[str, Any]] = [{"role": "system", "content": sys_txt}, {"role": "user", "content": user}]
    plugin_tools: dict[str, ToolSpec] = {}
    for p in plugins:
        for ts in p.tools(task):
            ts.plugin = ts.plugin or p.name
            plugin_tools[ts.name] = ts
    env_schemas = list(env.tool_schemas())
    env_names = {s["function"]["name"] for s in env_schemas}
    clash = env_names & set(plugin_tools)
    if clash:
        raise ValueError(f"plugin tools shadow environment actions: {sorted(clash)}")
    tools = env_schemas + [ts.schema() for ts in plugin_tools.values()]

    usage = Usage()
    calls: list[dict[str, Any]] = []
    final, stopped, n_turns = "", "max_turns", 0
    for turn in range(max_turns):
        ctx.turn = turn
        n_turns = turn + 1
        if online_context:
            fresh = []
            for p in plugins:
                hook = getattr(p, "before_turn", None)
                try:
                    note = hook(ctx) if callable(hook) else None
                except Exception as e:  # noqa: BLE001 -- a plugin bug costs its note, not the task
                    note = None
                    ctx.log(getattr(p, "name", "?"), "before_turn_exception", error=str(e)[:500])
                if note:
                    fresh.append(NoteEvent(turn, len(ctx.transitions) - 1, p.name, str(note)))
            if fresh:
                text = "\n".join(f"{CONTEXT_HEADER} {n.text}" for n in fresh)
                if context_role == "tool":
                    messages[-1] = {**messages[-1], "content": f"{messages[-1].get('content') or ''}\n\n{text}"}
                else:
                    messages.append({"role": context_role, "content": text})
                ctx.context_notes += fresh
                ctx.notes += fresh
        try:
            res = llm.chat(messages, purpose="act", tools=tools or None, max_tokens=max_tokens,
                           meta={"task": task.id, "turn": turn})
        except Exception as e:  # noqa: BLE001 -- API failure ends the task; it is recorded, never hidden
            stopped, final = "error", f"[agent error: {e}]"
            break
        usage.add(res.usage)
        if not res.tool_calls:
            final, stopped = res.text, "final"
            break
        if not execute_final_turn and turn == max_turns - 1:
            ctx.log("loop", "final_turn_calls_not_executed", n=len(res.tool_calls))
            break
        msg = res.raw.get("choices", [{}])[0].get("message", {}) if isinstance(res.raw, dict) else {}
        am: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or res.text or "",
                              "tool_calls": res.tool_calls}
        if msg.get("reasoning_content"):
            am["reasoning_content"] = msg["reasoning_content"]
        messages.append(am)
        for tc in res.tool_calls:
            fn = tc.get("function", {})
            name = fn.get("name", "")
            try:
                args = json.loads(fn.get("arguments") or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be a JSON object")
            except (json.JSONDecodeError, ValueError) as e:
                obs, ok, plugin = f"invalid JSON arguments: {e}", False, ""
            else:
                if name in plugin_tools:
                    ts = plugin_tools[name]
                    plugin = ts.plugin
                    try:
                        r = ts.handler(ctx, args)
                        ok, obs = r.ok, r.observation
                    except Exception as e:  # noqa: BLE001 -- a plugin bug is an observation, not a crash
                        ok, obs = False, f"tool {name} failed: {type(e).__name__}: {e}"
                        ctx.log(plugin, "tool_exception", tool=name, error=str(e)[:500])
                else:
                    plugin = ""
                    ok, obs = ctx.execute(name, args, source="llm")
            calls.append({"turn": turn, "name": name, "plugin": plugin, "ok": ok})
            ctx.emit("ObservationReceived", tool=name, ok=bool(ok), chars=len(str(obs)), primitive=not plugin)
            content = str(obs)[:obs_limit]
            notes = ctx.take_notes()
            if notes:
                content += "\n\n" + notes
            if show_budget:
                content += "\n\n" + budget_line(turn + 1, max_turns, len(ctx.transitions), ctx.max_actions,
                                                  final_turn_executes=execute_final_turn)
            messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": content})
    ctx.emit("TaskCompleted", stopped=stopped, turns=n_turns, actions=len(ctx.transitions))
    ep = Episode2(task, ctx.transitions, final, stopped, usage, n_turns, calls, ctx.notes, ctx.events,
                  len(brief), time.time() - t0, messages)
    if call_end_hooks:
        for p in plugins:
            p.on_task_end(ctx, ep)
    return ep, ctx
