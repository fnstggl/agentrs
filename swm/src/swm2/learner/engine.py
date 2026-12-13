"""Learning engines for SWM v2 (ARCHITECTURE_V2 §7).

All engines act on the world model through the same *learner tools* (``ToolSpec`` with a handler taking a
``LearnSession``): repository search/read/write, world-model hypothesis tests, skill proposal and admission,
sandboxed test runs. Subsystems contribute their tools; an engine only decides how the LLM uses them:

* ``SingleCallEngine`` (E1): one JSON response listing tool calls, executed in order (v1-style, cheapest);
* ``AgentEngine``      (E2): a bounded multi-turn tool-using loop, so the learner can read, test its own
                              claims and repair before committing.

Budgets are explicit and enforced here (turns, tool calls, output tokens per call); the LLM client enforces
dollar caps. Every tool call, its arguments, result and the turn it came from are logged in the session, so a
learning step is fully inspectable (criterion J).
"""
from __future__ import annotations

import dataclasses
import json
import time
from typing import Any, Protocol

from swm.llm import Usage, extract_json

from ..runtime.loop import ToolResult, ToolSpec


@dataclasses.dataclass
class LearnBudget:
    max_turns: int = 12
    max_tool_calls: int = 40
    max_tokens: int = 8000  # per LLM call (reasoning models spend part of it on reasoning)


class LearnSession:
    """State of one learning step: the material, the tool log and the usage."""

    def __init__(self, level: str, material: str, tools: list[ToolSpec], budget: LearnBudget,
                 meta: dict[str, Any] | None = None) -> None:
        self.level = level  # "L1" | "L2" | "L3"
        self.material = material
        self.tools = {t.name: t for t in tools}
        self.budget = budget
        self.meta = dict(meta or {})
        self.log: list[dict[str, Any]] = []
        self.usage = Usage()
        self.scratch: dict[str, Any] = {}
        self.turn = -1

    def call_tool(self, name: str, args: Any) -> ToolResult:
        n_calls = sum(1 for e in self.log if e["kind"] == "tool")
        if n_calls >= self.budget.max_tool_calls:
            res = ToolResult(False, f"tool-call budget of {self.budget.max_tool_calls} exhausted")
        elif name not in self.tools:
            res = ToolResult(False, f"unknown tool {name!r}; available: {sorted(self.tools)}")
        elif not isinstance(args, dict):
            res = ToolResult(False, "arguments must be a JSON object")
        else:
            try:
                res = self.tools[name].handler(self, args)  # type: ignore[arg-type]
            except Exception as e:  # noqa: BLE001 -- a tool error is shown to the learner and logged
                res = ToolResult(False, f"{type(e).__name__}: {e}")
        self.log.append({"kind": "tool", "turn": self.turn, "tool": name, "args": args, "ok": res.ok,
                         "result": res.observation[:4000], "t": time.time()})
        return res


@dataclasses.dataclass
class LearnReport:
    level: str
    engine: str
    turns: int
    tool_calls: int
    ok_calls: int
    final: str
    usage: Usage
    log: list[dict[str, Any]]
    stopped: str

    def as_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["usage"] = self.usage.as_dict()
        return d


class Engine(Protocol):
    name: str

    def learn(self, session: LearnSession, instructions: str) -> LearnReport: ...


def _report(session: LearnSession, engine: str, turns: int, final: str, stopped: str) -> LearnReport:
    tool_log = [e for e in session.log if e["kind"] == "tool"]
    return LearnReport(session.level, engine, turns, len(tool_log), sum(1 for e in tool_log if e["ok"]), final,
                       session.usage, session.log, stopped)


def _tool_catalogue(session: LearnSession) -> str:
    return "\n".join(f"- {t.name}: {t.description} | args: {json.dumps(t.parameters.get('properties', {}))}"
                     for t in session.tools.values())


class SingleCallEngine:
    """E1: one call returns {"calls": [{"tool": name, "args": {...}}, ...], "summary": "..."}."""
    name = "E1-single-call"

    def __init__(self, llm: Any) -> None:
        self.llm = llm

    def learn(self, session: LearnSession, instructions: str) -> LearnReport:
        session.turn = 0
        prompt = (f"{instructions}\n\n## Tools you can call (executed in the order you list them)\n"
                  f"{_tool_catalogue(session)}\n\n## Material\n{session.material}\n\n"
                  'Reply with JSON only: {"calls": [{"tool": "...", "args": {...}}], "summary": "..."}')
        try:
            res = self.llm.chat([{"role": "user", "content": prompt}], purpose=f"learn_{session.level}",
                                max_tokens=session.budget.max_tokens, json_mode=True, meta=session.meta)
        except Exception as e:  # noqa: BLE001
            session.log.append({"kind": "error", "turn": 0, "error": str(e)[:500]})
            return _report(session, self.name, 1, "", "error")
        session.usage.add(res.usage)
        try:
            plan = extract_json(res.text)
        except ValueError:
            session.log.append({"kind": "error", "turn": 0, "error": "no JSON", "text": res.text[:1000]})
            return _report(session, self.name, 1, "", "no_json")
        calls = plan.get("calls", []) if isinstance(plan, dict) else []
        for c in calls if isinstance(calls, list) else []:
            if isinstance(c, dict):
                session.call_tool(str(c.get("tool", "")), c.get("args", {}))
        return _report(session, self.name, 1, str(plan.get("summary", "")) if isinstance(plan, dict) else "",
                       "final")


FORCE_TAIL_CHARS = 6000   # of the exhausted reply's reasoning, handed back in the forced continuation
FORCE_MAX_TOKENS = 8000   # reply room of a forced continuation (no reasoning: the reply is the tool calls)
FORCED = """Your reply limit was reached while you were still reasoning: NO tool call was made and nothing was \
written. Do not start the analysis again. The end of your reasoning so far:
---
{tail}
---
Act NOW: issue the tool calls for what the material already supports (several calls in one turn are fine; a \
tentative entry is better than none). If nothing at all is to be written, reply in one sentence saying why."""


def reply_exhausted(res: Any, max_tokens: int) -> bool:
    """A reply with NO tool call that ended because the output limit was reached (the provider says so, or the
    reply is empty while the completion used the whole limit): the model was still reasoning. Before this check
    such a reply counted as "finished, nothing to write" and the session ended silently."""
    if res.tool_calls:
        return False
    raw = res.raw if isinstance(res.raw, dict) else {}
    fr = str(((raw.get("choices") or [{}])[0] or {}).get("finish_reason") or "")
    used = int(getattr(res.usage, "completion_tokens", 0) or 0)
    return fr in ("length", "max_tokens") or (not str(res.text or "").strip() and max_tokens > 0 and used >= 0.98 * max_tokens)


class AgentEngine:
    """E2: multi-turn native tool calling; the learner stops by replying without a tool call.

    No silent empty session: when a reply reaches the output limit without a tool call (``reply_exhausted``), the
    turn is logged (``kind: "exhausted"``) and repeated ONCE as a forced continuation -- the end of the reasoning
    so far is handed back, reasoning is switched off for the call where the client can (``no_thinking_extra``) and
    the instruction is to write now. The rest of the session stays in that mode. A forced reply that is exhausted
    again ends the session with ``stopped = "exhausted"`` (never "final")."""
    name = "E2-agent"

    def __init__(self, llm: Any) -> None:
        self.llm = llm

    def learn(self, session: LearnSession, instructions: str) -> LearnReport:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": f"## Material\n{session.material}\n\nUse the tools; reply without a tool "
                                        "call when you have finished, with a one-paragraph summary."}]
        schemas = [t.schema() for t in session.tools.values()]
        final, stopped, turns = "", "max_turns", 0
        forced = False
        f = getattr(self.llm, "no_thinking_extra", None)
        quiet = dict(f()) if callable(f) else {}
        for turn in range(session.budget.max_turns):
            session.turn, turns = turn, turn + 1
            try:
                kw: dict[str, Any] = {"extra": quiet, "max_tokens": min(session.budget.max_tokens, FORCE_MAX_TOKENS)} \
                    if forced and quiet else {"max_tokens": session.budget.max_tokens}
                res = self.llm.chat(messages, purpose=f"learn_{session.level}", tools=schemas,
                                    meta={**session.meta, "turn": turn, **({"forced": True} if forced else {})}, **kw)
                session.usage.add(res.usage)
                if not forced and reply_exhausted(res, session.budget.max_tokens):
                    session.log.append({"kind": "exhausted", "turn": turn, "t": time.time(),
                                        "completion_tokens": int(res.usage.completion_tokens),
                                        "reasoning_tokens": int(res.usage.reasoning_tokens),
                                        "max_tokens": session.budget.max_tokens})
                    forced = True
                    tail = str(getattr(res, "reasoning", "") or res.text or "")[-FORCE_TAIL_CHARS:]
                    messages.append({"role": "user", "content": FORCED.format(tail=tail or "(not available)")})
                    kw = {"extra": quiet, "max_tokens": min(session.budget.max_tokens, FORCE_MAX_TOKENS)} if quiet \
                        else {"max_tokens": session.budget.max_tokens}
                    res = self.llm.chat(messages, purpose=f"learn_{session.level}", tools=schemas,
                                        meta={**session.meta, "turn": turn, "forced": True}, **kw)
                    session.usage.add(res.usage)
                    session.log.append({"kind": "forced", "turn": turn, "t": time.time(),
                                        "tool_calls": len(res.tool_calls or []),
                                        "completion_tokens": int(res.usage.completion_tokens)})
                    if reply_exhausted(res, kw["max_tokens"]) or not (res.tool_calls or str(res.text or "").strip()):
                        stopped = "exhausted"
                        break
            except Exception as e:  # noqa: BLE001
                session.log.append({"kind": "error", "turn": turn, "error": str(e)[:500]})
                stopped = "error"
                break
            if not res.tool_calls:
                final, stopped = res.text, "final"
                break
            msg = res.raw.get("choices", [{}])[0].get("message", {}) if isinstance(res.raw, dict) else {}
            am: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or res.text or "",
                                  "tool_calls": res.tool_calls}
            if msg.get("reasoning_content"):
                am["reasoning_content"] = msg["reasoning_content"]
            messages.append(am)
            for tc in res.tool_calls:
                fn = tc.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError as e:
                    args = None
                    r = ToolResult(False, f"invalid JSON arguments: {e}")
                    session.log.append({"kind": "tool", "turn": turn, "tool": fn.get("name", ""), "args": None,
                                        "ok": False, "result": r.observation, "t": time.time()})
                if args is not None:
                    r = session.call_tool(fn.get("name", ""), args)
                messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": r.observation[:6000]})
            if sum(1 for e in session.log if e["kind"] == "tool") >= session.budget.max_tool_calls:
                stopped = "tool_budget"
                break
        return _report(session, self.name, turns, final, stopped)


def exhaustion(log: list[dict[str, Any]]) -> dict[str, int]:
    """Counts for a session summary: replies that hit the limit without a tool call, forced continuations and
    how many of those produced tool calls."""
    return {"exhausted": sum(1 for e in log if e.get("kind") == "exhausted"),
            "forced": sum(1 for e in log if e.get("kind") == "forced"),
            "forced_with_calls": sum(1 for e in log if e.get("kind") == "forced" and e.get("tool_calls"))}
