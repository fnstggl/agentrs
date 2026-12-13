"""Scripted executor for free, deterministic SLB runs under the step-level loop -- MECHANICS ONLY, NOT EVIDENCE.

``ScriptedSLBExecutor`` carries no knowledge of any scenario or policy. It is a generic "look everything up, then
decide, then finish" agent over whatever tools it is offered:

1. identifiers: tokens of the request shaped like an identifier (letters, a separator, digits), and every
   ``<x>_id`` field of an earlier JSON tool result;
2. reads: every read tool (name prefix rule) whose single required parameter is such an ``<x>_id`` it holds a value
   for; the first read gets the request's identifier (tools are tried in schema order until one does not error);
3. decision: one write tool. If the controller showed a numbered plan -- a ``Plan (worked in ...`` block in the
   system prompt or in a context note attached to a tool result; the NEWEST block wins -- the first write tool
   named in its steps is used, with its constant arguments (also the older ``tool(args)`` step form after "===
   Selected from earlier runs ..."); otherwise the first offered write tool whose required parameters are all
   identifiers it holds (on banking: ``approve_case``). Only a PLAN is followed: a "Check first" item (lookups,
   alternatives with their conditions, call mechanics) names writes without telling which one to make, and the
   executor then decides by itself;
4. ``finish`` with no arguments; after the acknowledgement, a final message.

One tool call per turn. ``decide``: optional ``f(instruction, writes) -> (tool, args) | None`` to script a
different decision in a test; it wins over a shown plan unless ``prefer_plan=True`` (an executor that has an opinion
of its own but follows a plan whenever one is shown). ``probe_every=k`` (0: never): in every k-th conversation the executor first tries a
write tool that needs a non-identifier argument it has no value for, with the placeholder ``"unspecified"`` -- the
way a naive agent meets an argument error -- and falls back to step 3 when the environment refuses it.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

from swm2.core.fakes import _conv_key, _result
from swm2.wm.features import is_read_action

_ID_TOKEN = re.compile(r"\b[A-Za-z]{1,6}[-_#]?[A-Za-z0-9]*\d[A-Za-z0-9-]*\b")
_PLAN_CALL = re.compile(r"\b([a-z][a-z0-9_]+)\(([^()]*)\)")
_PLAN_BLOCK = re.compile(r"Plan \(worked in[^\n]*\n((?:[ \t]*\d+\.[ \t][^\n]*(?:\n|$))+)")
_PLAN_STEP = re.compile(r"^[ \t]*\d+\.[ \t]+([a-z][a-z0-9_]+)(?: x\d+ \(once per item\))?(?::[ \t]*(.*))?$", re.M)
_CONST_ARG = re.compile(r"(\w+)\s*=\s*\"?([a-z][a-z0-9_]*)\"?(?=[,)\s]|$)")
PLAN_HEAD = "=== Selected from earlier runs for this task ==="


class _Conv:
    def __init__(self, user: str) -> None:
        self.ids: dict[str, str] = {}
        self.tokens = [t for t in _ID_TOKEN.findall(user.split("\n\n", 1)[-1])]
        self.read_done: set[str] = set()
        self.read_failed: set[str] = set()
        self.decided = False
        self.write_failed: set[str] = set()
        self.probed = False
        self.finished = False
        self.last: tuple[str, dict[str, Any]] | None = None
        self.entry: str | None = None  # the read tool that accepted the request's identifier


class ScriptedSLBExecutor:
    def __init__(self, decide: Callable[[str, list[str]], Any] | None = None, probe_every: int = 0,
                 prefer_plan: bool = False) -> None:
        self.decide = decide
        self.prefer_plan = bool(prefer_plan)
        self.probe_every = int(probe_every)
        self.convs: dict[str, _Conv] = {}
        self.calls = 0
        self.followed_plan = 0

    @staticmethod
    def _required(spec: dict[str, Any]) -> list[str]:
        p = spec["function"].get("parameters") or {}
        return list(p.get("required") or [])

    def chat(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
             **kw: Any) -> Any:
        self.calls += 1
        user = str(next((m.get("content", "") for m in messages if m.get("role") == "user"), ""))
        st = self.convs.setdefault(_conv_key(messages), _Conv(user))
        specs = {t["function"]["name"]: t for t in tools or []}
        if messages and messages[-1].get("role") == "tool" and st.last is not None:
            self._observe(st, st.last, str(messages[-1].get("content", "")))
        call = self._next(st, specs, messages, user)
        st.last = call
        if call is None:
            return _result("done", None, user)
        return _result("", [call], user)

    def _observe(self, st: _Conv, call: tuple[str, dict[str, Any]], content: str) -> None:
        name, _ = call
        body = content.split("\n\n[", 1)[0]
        if is_read_action(name):
            if body.startswith(("Error", "not executed")):
                st.read_failed.add(name)
                return
            st.read_done.add(name)
            st.entry = st.entry or name
            try:
                j = json.loads(body)
            except ValueError:
                return
            if isinstance(j, dict):
                for k, v in j.items():
                    if k.endswith("_id") and isinstance(v, str) and v:
                        st.ids.setdefault(k, v)
        elif name == "finish":
            st.finished = not body.startswith("not executed")
        elif body.startswith(("Error", "not executed")):
            st.write_failed.add(name)
        else:
            st.decided = True

    def _plan_write(self, messages: list[dict[str, Any]], writes: list[str]) -> tuple[str, dict[str, Any]] | None:
        text = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") in ("system", "user", "tool"))
        for block in reversed(_PLAN_BLOCK.findall(text)):      # numbered plans, the newest first
            for m in _PLAN_STEP.finditer(block):
                if m.group(1) in writes:
                    consts = dict(_CONST_ARG.findall(m.group(2) or ""))
                    return m.group(1), {k: v for k, v in consts.items() if not v.startswith("<")}
        if PLAN_HEAD not in text:
            return None
        for m in _PLAN_CALL.finditer(text.split(PLAN_HEAD, 1)[1]):
            if m.group(1) in writes:
                consts = dict(_CONST_ARG.findall(m.group(2)))
                return m.group(1), {k: v for k, v in consts.items() if not v.startswith("<")}
        return None

    def _next(self, st: _Conv, specs: dict[str, Any], messages: list[dict[str, Any]],
              user: str) -> tuple[str, dict[str, Any]] | None:
        if st.finished:
            return None
        reads = [n for n in specs if is_read_action(n) and n != "read_docs"]
        writes = [n for n in specs if not is_read_action(n) and n != "finish"
                  and not n.startswith(("skill", "recall", "wm", "map"))]
        if not st.decided:
            if st.entry is None and st.tokens:  # the request's identifier: first read tool that accepts it
                for n in reads:
                    req = self._required(specs[n])
                    if n not in st.read_failed and len(req) == 1:
                        st.ids.setdefault(req[0], st.tokens[0])
                        return n, {req[0]: st.tokens[0]}
            for n in reads:
                req = self._required(specs[n])
                if n not in st.read_done and n not in st.read_failed and req and all(r in st.ids for r in req):
                    return n, {r: st.ids[r] for r in req}
            writes = [n for n in writes if n not in st.write_failed]
            if self.probe_every and not st.probed and len(self.convs) % self.probe_every == 0:
                st.probed = True
                for n in reversed(writes):
                    req = self._required(specs[n])
                    if any(r not in st.ids for r in req):
                        return n, {r: st.ids.get(r, "unspecified") for r in req}
            own = self.decide is not None and not st.write_failed
            pick = self.decide(user, writes) if (own and not self.prefer_plan) else None
            if pick is None:
                pick = self._plan_write(messages, writes)
                if pick is not None:
                    self.followed_plan += 1
            if pick is None and own and self.prefer_plan:
                pick = self.decide(user, writes)
            if pick is not None:
                name, args = pick
                for r in self._required(specs[name]) if name in specs else []:
                    if r not in args and r in st.ids:
                        args[r] = st.ids[r]
                return name, args
            for n in writes:
                req = self._required(specs[n])
                if all(r in st.ids for r in req):
                    return n, {r: st.ids[r] for r in req}
            st.decided = True
        return ("finish", {}) if "finish" in specs else None


class SkillAwareSLBExecutor(ScriptedSLBExecutor):
    """``ScriptedSLBExecutor`` that prefers a learned procedure: when it is about to make a write and a tool
    ``skill__<name>`` is offered whose description says ``Performs: <that write>.`` and whose parameters it holds
    values for, it calls the skill instead. A skill call that does not come back ``ok`` (a refusal, an unconfirmed
    effect) is not repeated in that conversation: it continues by hand with the ordinary tool. Mechanics only."""

    _PERFORMS = re.compile(r"Performs: ([A-Za-z0-9_]+)\.")
    _GATHERS = re.compile(r"^Gathers .*read-only", re.S)

    @staticmethod
    def _slot(tool: str) -> str:
        """The key a gather result files a lookup tool's answer under (swm2.skills.compile._slot)."""
        from swm2.skills.compile import _slot
        return _slot(tool)

    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.skill_calls: list[dict[str, Any]] = []
        self._skill_failed: dict[int, set[str]] = {}
        self._gathers: dict[int, set[str]] = {}
        self._gathered: dict[int, set[str]] = {}

    def _observe(self, st: _Conv, call: tuple[str, dict[str, Any]], content: str) -> None:
        name, args = call
        if not name.startswith("skill__"):
            return super()._observe(st, call, content)
        body = content.split("\n\n[", 1)[0]
        try:
            ok = bool(json.loads(body).get("ok"))
        except (ValueError, AttributeError):
            ok = False
        self.skill_calls.append({"skill": name, "args": dict(args), "ok": ok})
        if ok and name in self._gathers.get(id(st), ()):
            # SWM3 thick skills: the gather skill made the lookups -- take the identifiers from its structured
            # result and make no lookup by hand
            try:
                res = json.loads(body).get("result") or {}
            except (ValueError, AttributeError):
                res = {}
            for v in res.values() if isinstance(res, dict) else []:
                if isinstance(v, dict):
                    for k, x in v.items():
                        if k.endswith("_id") and isinstance(x, str) and x:
                            st.ids.setdefault(k, x)
            st.entry = st.entry or name
            self._gathered.setdefault(id(st), set()).update(str(k) for k in res) if isinstance(res, dict) else None
            self._gathered.setdefault(id(st), set())
        elif ok:
            st.decided = True
        else:
            self._skill_failed.setdefault(id(st), set()).add(name)

    def _next(self, st: _Conv, specs: dict[str, Any], messages: list[dict[str, Any]],
              user: str) -> tuple[str, dict[str, Any]] | None:
        failed = self._skill_failed.get(id(st), set())
        if not st.finished and not st.decided and st.entry is None and st.tokens:
            # gather -> decide -> act: a read-only gather procedure, when one is offered, replaces the lookups
            for n, spec in specs.items():
                req = self._required(spec)
                if n.startswith("skill__") and n not in failed and len(req) == 1 and \
                        self._GATHERS.search(str(spec["function"].get("description", ""))):
                    self._gathers.setdefault(id(st), set()).add(n)
                    st.ids.setdefault(req[0], st.tokens[0])
                    return n, {req[0]: st.tokens[0]}
        if id(st) in self._gathered:               # no lookup by hand of what the gather result already holds
            have = self._gathered[id(st)]
            specs = {n: t for n, t in specs.items() if not (is_read_action(n) and self._slot(n) in have)}
        call = super()._next(st, specs, messages, user)
        if call is None or call[0] not in specs or is_read_action(call[0]) or call[0] == "finish":
            return call
        for n, spec in specs.items():
            if not n.startswith("skill__") or n in self._skill_failed.get(id(st), ()):
                continue
            m = self._PERFORMS.search(str(spec["function"].get("description", "")))
            params = list((spec["function"].get("parameters") or {}).get("properties") or {})
            if m and m.group(1) == call[0] and all(p in call[1] for p in self._required(spec)) \
                    and set(call[1]) <= set(params):
                return n, dict(call[1])
        return call


__all__ = ["ScriptedSLBExecutor", "SkillAwareSLBExecutor", "PLAN_HEAD"]
