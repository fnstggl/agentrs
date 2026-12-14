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



class ObedientSLBExecutor:
    """Scripted stand-in for the executor in the ZERO-COST exploration loop -- mechanics only, not evidence.

    (a) Lookups: the request's identifier goes to the first lookup that accepts it; every ``<x>_id`` value found
        anywhere in a JSON answer (also inside lists: the payee of every leg / line) is looked up with the lookup
        whose single required parameter has that name; a lookup by name and zip is filled from the request text;
        in the first conversations it also reads every document section the system prompt lists.
    (b) Decision: a FIXED DEFAULT, not the documents' policy (parsing that generically is not possible): the
        decision tool the request names by a word of its own name, else the one named after the looked-up
        ``status``, else the first decision tool it can fill; a request with a list of parts takes the tool with a
        matching index argument for part 1, or one entry per part with the default action. Object arguments are
        filled from the ids it holds and from id-shaped tokens of the request.
    (c) It OBEYS the guard: a hold that names lookups makes exactly those calls; "Make this decision instead: X"
        makes X; after "the system made the decision itself" it closes the request.
    """
    _FIRST = re.compile(r"Make exactly these calls first: (.*?)\. Then decide again", re.S)
    _INSTEAD = re.compile(r"Make this decision instead: ([a-z_]+)\(([^)]*)\)")
    _SECTIONS = re.compile(r"^\s*-?\s*(policy|workflow):\s*([a-z0-9_, -]+)$", re.M)

    def __init__(self, docs_convs: int = 2, default_action: str = "approve") -> None:
        self.convs: dict[str, dict[str, Any]] = {}
        self.docs_convs, self.default_action = int(docs_convs), default_action
        self.calls = 0

    def chat(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None, **kw: Any) -> Any:
        self.calls += 1
        user = str(next((m.get("content", "") for m in messages if m.get("role") == "user"), ""))
        key = _conv_key(messages)
        if key not in self.convs:
            sysm = str(next((m.get("content", "") for m in messages if m.get("role") == "system"), ""))
            docs = []
            if len(self.convs) < self.docs_convs or len(self.convs) % 15 == 0:
                for d, secs in self._SECTIONS.findall(sysm):
                    docs += [("read_docs", {"doc": d, "section": x.strip()}) for x in secs.split(",") if x.strip()]
            self.convs[key] = {"queue": docs, "done": set(), "ids": {}, "facts": {}, "lists": {}, "decided": False,
                               "finished": False, "last": None, "forced": None, "entry": False}
        st = self.convs[key]
        specs = {t["function"]["name"]: t["function"] for t in tools or []}
        if messages and messages[-1].get("role") == "tool" and st["last"] is not None:
            self._observe(st, st["last"], str(messages[-1].get("content", "")), specs)
        call = self._next(st, specs, _STAMP.sub("", user))
        st["last"] = call
        return _result("done", None, user) if call is None else _result("", [call], user)

    @staticmethod
    def _req(spec: dict[str, Any]) -> list[str]:
        return list((spec.get("parameters") or {}).get("required") or [])

    def _observe(self, st: dict[str, Any], call: tuple[str, dict[str, Any]], content: str,
                 specs: dict[str, Any]) -> None:
        name, args = call
        body = content.split("\n\n[", 1)[0]
        if "the system made the decision itself" in content:
            st["decided"] = True
            return
        m = self._FIRST.search(content)
        if m:
            for part in re.findall(r"([a-z_]+)\((\{.*?\})\)", m.group(1)):
                try:
                    st["queue"].append((part[0], json.loads(part[1])))
                except ValueError:
                    pass
            return
        m = self._INSTEAD.search(content)
        if m:
            st["forced"] = (m.group(1), dict(x.split("=", 1) for x in m.group(2).split(", ") if "=" in x))
            return
        if name == "finish":
            st["finished"] = not body.startswith(("not executed", "Error")) and "Not executed" not in body
            return
        if not is_read_action(name):
            if not body.startswith(("Error", "not executed", "Not executed")):
                st["decided"] = True
            else:
                st.setdefault("failed", set()).add(name)
            return
        if body.startswith(("Error", "not executed")):
            return
        try:
            j = json.loads(body)
        except ValueError:
            if name.startswith("find_") and body.strip() and len(body.strip()) < 60:
                p = next((k for k in specs if k.startswith("get_user")), None)
                if p:
                    st["ids"].setdefault(self._req(specs[p])[0], body.strip().strip('"'))
                    st["queue"].append((p, {self._req(specs[p])[0]: body.strip().strip('"')}))
            return
        if isinstance(j, str) and name.startswith("find_"):
            p = next((k for k in specs if k.startswith("get_user")), None)
            if p:
                st["ids"].setdefault(self._req(specs[p])[0], j)
                st["queue"].append((p, {self._req(specs[p])[0]: j}))
            return
        if not isinstance(j, dict):
            return
        if not st["entry"]:
            st["entry"] = True
            st["facts"] = {k: v for k, v in j.items() if not isinstance(v, (dict, list))}
            st["lists"] = {k: v for k, v in j.items() if isinstance(v, list) and v and all(isinstance(x, dict) for x in v)}
        readers = {self._req(sp)[0]: n for n, sp in specs.items()
                   if is_read_action(n) and n != "read_docs" and len(self._req(sp)) == 1}

        def walk(x: Any) -> None:
            if isinstance(x, dict):
                for k, v in x.items():
                    if isinstance(k, str) and k.endswith("_id") and isinstance(v, str) and v:
                        st["ids"].setdefault(k, v)
                        if k in readers:
                            st["queue"].append((readers[k], {k: v}))
                    else:
                        walk(v)
            elif isinstance(x, list):
                for y in x:
                    walk(y)
        walk(j)

    def _fill(self, name: str, spec: dict[str, Any], st: dict[str, Any], text: str, given: dict[str, Any]
              ) -> dict[str, Any] | None:
        props = (spec.get("parameters") or {}).get("properties") or {}
        out = dict(given)
        ten = re.findall(r"(?<!\d)\d{10}(?!\d)", text)
        for a in self._req(spec):
            if a in out:
                continue
            p = props.get(a) or {}
            if a in st["ids"]:
                out[a] = st["ids"][a]
            elif p.get("type") == "array" and "new" in a and len(ten) >= 2:
                out[a] = ten[1:2]
            elif p.get("type") == "array" and ten and a.endswith("_ids"):
                out[a] = ten[:1]
            elif a == "payment_method_id":
                m = re.search(r"\b((?:credit_card|gift_card|paypal)_\d+)\b", text)
                if not m:
                    return None
                out[a] = m.group(1)
            elif a == "reason":
                m = re.search(r"no longer needed|ordered by mistake", text, re.I)
                out[a] = m.group(0).lower() if m else "no longer needed"
            elif p.get("type") == "integer":
                out[a] = 1
            elif p.get("type") == "array" and st["lists"]:
                member = next(iter(st["lists"].values()))
                idx = next((k for k, v in member[0].items() if isinstance(v, int) and not isinstance(v, bool)
                            and v == 1), None)
                out[a] = [{idx or "line": (m_.get(idx) if idx else i), "action": self.default_action}
                          for i, m_ in enumerate(member, 1)]
            else:
                return None
        return out

    def _decision(self, st: dict[str, Any], specs: dict[str, Any], text: str) -> tuple[str, dict[str, Any]] | None:
        writes = [n for n in specs if not is_read_action(n) and n != "finish"
                  and not n.startswith(("skill", "recall", "wm", "map")) and n not in st.get("failed", set())]
        if st["forced"] is not None:
            name, given = st["forced"]
            st["forced"] = None
            if name in specs:
                args = self._fill(name, specs[name], st, text, given)
                if args is not None:
                    return name, args
        words = {w[:5] for w in re.findall(r"[a-z]{4,}", text.lower())}
        status = str(st["facts"].get("status") or "")
        two = len(re.findall(r"(?<!\d)\d{10}(?!\d)", text)) >= 2

        tk: dict[str, int] = {}
        for n in writes:
            for t in set(n.split("_")):
                tk[t] = tk.get(t, 0) + 1

        def score(n: str) -> tuple[int, int, int]:
            toks = n.split("_")
            props = (specs[n].get("parameters") or {}).get("properties") or {}
            return (2 * int(any(tk[t] == 1 and t[:5] in words for t in toks if len(t) >= 5))
                    + int(two == ("new_item_ids" in props)), int(bool(status) and status in toks), -writes.index(n))
        if st["lists"]:
            member = next(iter(st["lists"]))
            for n in writes:
                props = (specs[n].get("parameters") or {}).get("properties") or {}
                if any((a == member[:-1] and (p or {}).get("type") == "integer")
                       or ((p or {}).get("type") == "array" and "items" not in (p or {}))
                       for a, p in props.items() if a in self._req(specs[n])) \
                        and (member[:-1] in props or member not in ("legs",)):
                    args = self._fill(n, specs[n], st, text, {})
                    if args is not None and (member[:-1] in props) == (member[:-1] in args):
                        return n, args
        for n in sorted(writes, key=score, reverse=True):
            if any(((specs[n].get("parameters") or {}).get("properties") or {}).get(a, {}).get("type") in
                   ("integer",) for a in self._req(specs[n])):
                continue
            if st["lists"] is None:
                continue
            args = self._fill(n, specs[n], st, text, {})
            if args is not None and not any(isinstance(v, list) and v and isinstance(v[0], dict) for v in args.values()):
                return n, args
        return None

    def _next(self, st: dict[str, Any], specs: dict[str, Any], text: str) -> tuple[str, dict[str, Any]] | None:
        if st["finished"]:
            return None
        if not st["decided"]:
            if not st["entry"] and not st.get("started"):
                st["started"] = True
                fz = next((n for n in specs if n.startswith("find_")), None)
                m = re.search(r"Customer:\s*(\S+)\s+(\S+)\s*\(zip\s*(\d+)\)", text)
                if fz and m:
                    st["queue"].append((fz, dict(zip(self._req(specs[fz]), m.groups()))))
                toks = re.findall(r"#W\d+", text) or _ID_TOKEN.findall(text)
                for n, sp in specs.items():
                    if is_read_action(n) and n != "read_docs" and len(self._req(sp)) == 1 and toks and \
                            not n.startswith(("get_user", "get_product", "find_")):
                        a = self._req(sp)[0]   # the entry lookup: every id-shaped token until one is accepted
                        st["entry_try"] = [(n, a, t) for t in toks if (a == "order_id") == t.startswith("#W")]
                        break
            if not st["entry"] and st.get("entry_try") and not any(c[0] == "read_docs" or c[0].startswith("find_")
                                                                   for c in st["queue"]):
                n, a, t = st["entry_try"].pop(0)
                st["ids"][a] = t
                return n, {a: t}
            while st["queue"]:
                call = st["queue"].pop(0)
                k = json.dumps(call, sort_keys=True)
                if k not in st["done"] and call[0] in specs:
                    st["done"].add(k)
                    return call
            d = self._decision(st, specs, text)
            if d is not None and st.get("attempts", 0) < 6:
                st["attempts"] = st.get("attempts", 0) + 1
                return d
            st["decided"] = True
        return ("finish", {}) if "finish" in specs else None


_STAMP = re.compile(r"^\s*Current timestamp:\s*\d+\s*", re.I)

__all__ = ["ObedientSLBExecutor", "ScriptedSLBExecutor", "SkillAwareSLBExecutor", "PLAN_HEAD"]
