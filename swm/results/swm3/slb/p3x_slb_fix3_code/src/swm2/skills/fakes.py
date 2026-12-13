"""Scripted stand-ins for the skills loop -- MECHANICS ONLY, NOT EVIDENCE.

They let the integrated SWMv2 loop run the whole skills path for free and deterministically: discovery -> a learner
tool call -> synthesis -> static gate -> L1 -> L2 -> admitted -> the executor uses the skill on an unseen instance ->
settle. Nothing they produce can count as learned: ``llmlog.origin_of`` marks every call they answer "fake", the
library accepts such records only with ``allow_fake=True``, and ``SkillsComponent.evidence_report`` counts only
ledger-verified live calls. Skill code reaches the library ONLY as the answer of a logged ``skill_synthesize`` call
(``synthesis.call_logged``), with its call id in the record's provenance.

* ``TemplateSkillWriter`` -- answers a synthesis prompt with a generic template, from what the prompt shows:
  - a unit: one parameter per argument of the write step; for a plain-tool environment, a read-back through a
    ``get_<x>`` tool listed in the action contract when the write has an ``<x>_id`` argument (read before and after
    the write, ``check`` that the read changed); no literal from the instance;
  - a composite: one parameter per component argument (suffix ``_<k>``) and one call per component, in order.
  The doc starts with ``Performs: <action> then <action>.`` (read by ``SkillAwareToyExecutor``). It knows no
  environment: only the prompt's text.
* ``ScriptedSkillLearner`` -- ``core.fakes.ScriptedL2`` plus a multi-turn skills routine over the L2 learner tools:
  ``skill_candidates`` -> ``skill_synthesize`` (a ready composite sequence first, else the top unit whose key was
  seen in >= ``min_traces`` traces and has no skill past candidate; a key whose candidate failed is retried once
  from another unit) -> ``skill_admit`` -> summary. One synthesis per session.
* ``SkillAwareToyExecutor`` -- a generic check-then-act agent for request lists ("order <id>: ... $<amount>"): it
  inspects every item first (look-up, ``wm_predict`` when offered), plans one write per item, then acts. Where the
  world model predicts the planned write succeeds, it calls a ``skill_*`` tool whose ``Performs:`` list matches the
  next planned write(s) (a composite for consecutive items), else the primitive tool; after a failed primary write it
  tries the untried alternative once (primitive).
"""
from __future__ import annotations

import json
import re
from typing import Any

from swm2.core.fakes import NOTE_MARK, ScriptedL2, _conv_key, _result, find_json  # noqa: F401

_UNIT_RE = re.compile(r"UNIT to turn into a skill: the write at step (\d+) \(([^)]*)\)")
_STEP_RE = re.compile(r"^\[step (\d+)\] (\S+) (.*)$", re.M)
_TOOLS_RE = re.compile(r"the tools are: ([^.]+)\.")
_ORDER_RE = re.compile(r"order (\S+?): .*?\$([0-9.]+)")
_PERFORMS_RE = re.compile(r"Performs: ([A-Za-z0-9_ ]+?)\.")


def _ann(v: Any) -> str:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "str"
    return "list" if isinstance(v, list) else "dict"


def _ident(s: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", s.lower()).strip("_")[:40] or "x"


class TemplateSkillWriter:
    """Fake synthesis model (see module docstring). ``origin_of`` -> "fake"."""
    alias = "fake-template-writer"

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages: list[dict[str, Any]], *, purpose: str = "", max_tokens: int = 0,
             meta: dict[str, Any] | None = None, **kw: Any) -> Any:
        self.calls += 1
        user = str(next((m.get("content", "") for m in messages if m.get("role") == "user"), ""))
        comps = find_json(user, "COMPONENTS_JSON: ")
        ans = self._composite(comps) if isinstance(comps, list) and comps else self._unit(user)
        text = json.dumps(ans) if ans else "I cannot write a skill for this."
        res = _result(text, None, user)
        res.raw.setdefault("choices", [{}])[0]["finish_reason"] = "stop"
        return res

    @staticmethod
    def _unit(user: str) -> dict[str, Any] | None:
        m = _UNIT_RE.search(user)
        if not m:
            return None
        n, cid = int(m.group(1)), m.group(2)
        steps = {}
        for sm in _STEP_RE.finditer(user):
            try:
                steps[int(sm.group(1))] = (sm.group(2), json.loads(sm.group(3)))
            except json.JSONDecodeError:
                continue
        if n not in steps:
            return None
        action, args = steps[n]
        if not isinstance(args, dict) or not args or not all(re.fullmatch(r"[A-Za-z_]\w*", k) for k in args):
            return None
        tools = [t.strip() for t in (_TOOLS_RE.search(user).group(1).split(",") if _TOOLS_RE.search(user) else [])]
        read = None
        for k in args:
            got = next((t for t in (f"get_{k[:-3]}", f"get_{k[:-3]}_details") if k.endswith("_id") and t in tools),
                       None)
            if got:
                read = (got, k)
                break
        params = ", ".join(f"{k}: {_ann(v)}" for k, v in args.items())
        kwargs = ", ".join(f"{k}={k}" for k in args)
        name = f"do_{_ident(cid.split(':')[-1])}"
        doc = (f"Performs: {action}. Does one {action} with the given arguments"
               + (f" and reads the result back through {read[0]}" if read else "") + ".")
        lines = [f"def {name}({params}) -> dict:", f'    """{doc}"""']
        if read:
            lines.append(f'    before = call("{read[0]}", {read[1]}={read[1]})')
        lines.append(f'    result = call("{action}", {kwargs})')
        if read:
            lines += [f'    after = call("{read[0]}", {read[1]}={read[1]})',
                      f'    check(after != before, "the write is visible through {read[0]}")',
                      '    return {"result": result, "after": after}']
        else:
            lines.append('    return {"result": result}')
        return {"name": name, "doc": doc, "code": "\n".join(lines) + "\n", "replay_args": args,
                "arg_provenance": {k: f"step {n}" for k in args}}

    @staticmethod
    def _composite(comps: list[dict[str, Any]]) -> dict[str, Any] | None:
        params, calls, replay, acts = [], [], {}, []
        for k, c in enumerate(comps):
            skill, args = str(c.get("skill", "")), c.get("args") or {}
            if not re.fullmatch(r"[A-Za-z_]\w*", skill) or not isinstance(args, dict):
                return None
            acts.append(skill[3:] if skill.startswith("do_") else skill)
            kw = []
            for p in c.get("params") or list(args):
                if p not in args:
                    continue
                params.append(f"{p}_{k}: {_ann(args[p])}")
                replay[f"{p}_{k}"] = args[p]
                kw.append(f"{p}={p}_{k}")
            calls.append(f"    r{k} = {skill}({', '.join(kw)})")
        name = "seq_" + "_".join(_ident(a) for a in acts)
        doc = f"Performs: {' then '.join(acts)}. Calls the admitted skills {', '.join(c['skill'] for c in comps)} in order."
        code = "\n".join([f"def {name}({', '.join(params)}) -> dict:", f'    """{doc}"""'] + calls
                         + [f"    return {{\"steps\": [{', '.join(f'r{k}' for k in range(len(comps)))}]}}"]) + "\n"
        return {"name": name, "doc": doc, "code": code, "replay_args": replay,
                "arg_provenance": {k: "component arguments" for k in replay}}


class ScriptedSkillLearner(ScriptedL2):
    """``ScriptedL2`` + the skills routine (see module docstring). Tool-calling engine (E2) only."""

    def __init__(self, *a: Any, min_traces: int = 3, k: int = 12, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.min_traces = min_traces
        self.k = k
        self.stage: dict[str, str] = {}
        self.tried: set[str] = set()
        self.log: list[dict[str, Any]] = []

    @staticmethod
    def _tool_json(messages: list[dict[str, Any]], key: str) -> Any:
        for m in reversed(messages):
            if m.get("role") != "tool":
                continue
            try:
                d = json.loads(m.get("content", ""))
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(d, dict) and key in d:
                return d
        return None

    def chat(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
             json_mode: bool = False, **kw: Any) -> Any:
        names = {t["function"]["name"] for t in tools or []}
        if json_mode or "skill_candidates" not in names:
            return super().chat(messages, tools=tools, json_mode=json_mode, **kw)
        key = _conv_key(messages)
        turn = self.sessions.get(key, 0)
        if turn == 0:
            res = super().chat(messages, tools=tools, json_mode=json_mode, **kw)
            calls = [(tc["function"]["name"], json.loads(tc["function"]["arguments"])) for tc in res.tool_calls or []]
            self.stage[key] = "candidates"
            return _result("", calls + [("skill_candidates", {"k": self.k})], "skills")
        self.sessions[key] = turn + 1
        stage = self.stage.get(key, "")
        if stage == "candidates":
            d = self._tool_json(messages, "units") or {}
            pick = self._pick(d)
            self.log.append({"session": key[:12], "stage": stage, "pick": pick})
            if pick:
                self.stage[key] = "synth"
                return _result("", [("skill_synthesize", {"unit_id": pick})], "skills")
        elif stage == "synth":
            d = self._tool_json(messages, "ok") or {}
            if d.get("ok") and d.get("name"):
                self.stage[key] = "admit"
                return _result("", [("skill_admit", {"name": d["name"]})], "skills")
        self.stage[key] = "done"
        return _result("Recorded the episode; skills: candidates reviewed, at most one synthesised and validated.")

    def _open(self, skills: list[dict[str, Any]], unit_id: str) -> bool:
        """May the learner (re)try this unit? Not if a skill for its key is past candidate, if two candidates
        exist already, or if this very unit (or one it already tried) was the source of one."""
        if any(s.get("status") != "candidate" for s in skills) or len(skills) >= 2:
            return False
        return unit_id not in self.tried and all(s.get("unit") != unit_id for s in skills)

    def _pick(self, d: dict[str, Any]) -> str | None:
        for s in d.get("sequences") or []:
            for sid in [s.get("seq_id")] + list(s.get("occurrences") or []):
                if sid and s.get("ready") and int(s.get("traces_with_sequence", 0)) >= self.min_traces \
                        and self._open(s.get("skill") or [], str(sid)):
                    self.tried.add(str(sid))
                    return str(sid)
        for u in d.get("units") or []:
            if int(u.get("traces_with_key", 0)) >= self.min_traces and self._open(u.get("skills") or [],
                                                                                  str(u["unit_id"])):
                self.tried.add(str(u["unit_id"]))
                return str(u["unit_id"])
        return None


class SkillAwareToyExecutor:
    """Generic inspect-plan-act agent for request lists (see module docstring). Mechanics only."""

    def __init__(self, write_tools: tuple[str, ...] = ("refund", "escalate"), trust: float = 0.8) -> None:
        self.primary, self.alternative = write_tools[0], write_tools[1]
        self.trust = trust
        self.convs: dict[str, dict[str, Any]] = {}
        self.decisions: list[dict[str, Any]] = []
        self.skill_calls: list[dict[str, Any]] = []

    # ---------------------------------------------------------------------------------------------- helpers
    @staticmethod
    def _top(p: dict[str, Any] | None) -> tuple[str, float]:
        dist = (p or {}).get("outcome_dist") or {}
        if not dist:
            return "", 0.0
        k = max(dist, key=lambda x: (dist[x], str(x)))
        return str(k), float(dist[k])

    def _bad(self, p: dict[str, Any] | None) -> bool:
        top, pr = self._top(p)
        if top.startswith("err") and pr >= self.trust:
            return True
        return bool(p and p.get("feedback") == 0.0 and float(p.get("confidence") or 0) >= self.trust)

    @staticmethod
    def _skills(tools: list[dict[str, Any]] | None) -> list[tuple[str, list[str], list[str]]]:
        out = []
        for t in tools or []:
            f = t.get("function", {})
            if not str(f.get("name", "")).startswith("skill_"):
                continue
            m = _PERFORMS_RE.search(str(f.get("description", "")))
            if not m:
                continue
            acts = [a.strip() for a in m.group(1).split(" then ") if a.strip()]
            out.append((f["name"], acts, list((f.get("parameters") or {}).get("properties", {}))))
        return sorted(out, key=lambda x: -len(x[1]))          # longest (composite) first

    # ---------------------------------------------------------------------------------------------- chat
    def chat(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None, **kw: Any) -> Any:
        key = _conv_key(messages)
        user = str(next((m.get("content", "") for m in messages if m.get("role") == "user"), ""))
        st = self.convs.setdefault(key, {"orders": [(o, float(a)) for o, a in _ORDER_RE.findall(user)], "i": 0,
                                         "phase": "inspect", "fetched": False, "pred": None, "pred_alt": None,
                                         "plan": [], "j": 0, "queue": [], "pending": None})
        names = {t["function"]["name"] for t in tools or []}
        if messages and messages[-1].get("role") == "tool" and st["pending"] is not None:
            self._handle(st, st["pending"], str(messages[-1].get("content", "")))
        call = self._next(st, names, self._skills(tools))
        st["pending"] = call
        prompt = json.dumps(messages[-1:], default=str)
        return _result("done", None, prompt) if call is None else _result("", [call[:2]], prompt)

    def _handle(self, st: dict[str, Any], call: tuple, content: str) -> None:
        name, args, info = call[0], call[1], call[2]
        content = content.split("\n\n" + NOTE_MARK)[0]
        if info["kind"] == "get":
            st["fetched"] = True
        elif info["kind"] == "pred":
            try:
                p = json.loads(content)
            except json.JSONDecodeError:
                p = {}
            st["pred" if info["which"] == "primary" else "pred_alt"] = p
        elif info["kind"] == "write":
            if name.startswith("skill_"):
                try:
                    ok = bool(json.loads(content).get("ok"))
                except (json.JSONDecodeError, AttributeError):
                    ok = False
                self.skill_calls.append({"skill": name, "args": args, "ok": ok, "orders": info["orders"]})
            else:
                ok = not content.startswith("Error")
            if not ok and len(info["orders"]) == 1 and info["action"] == self.primary and \
                    info["source"] in ("default", "predicted ok"):
                oid, amt = info["orders"][0]
                st["queue"].insert(0, (oid, amt, self.alternative, "retry"))

    def _next(self, st: dict[str, Any], names: set[str], skills: list) -> tuple | None:
        while st["phase"] == "inspect" and st["i"] < len(st["orders"]):
            oid, amt = st["orders"][st["i"]]
            args = {"order_id": oid, "amount": amt}
            if not st["fetched"]:
                return "get_order", {"order_id": oid}, {"kind": "get"}
            if "wm_predict" in names and st["pred"] is None:
                return "wm_predict", {"action": self.primary, "args": args}, {"kind": "pred", "which": "primary"}
            action, source = self.primary, "default"
            top, pr = self._top(st["pred"])
            if top == "ok" and pr >= self.trust:
                source = "predicted ok"
            if self._bad(st["pred"]):
                action, source = "skip", "predicted error"
                if "wm_predict" in names:
                    if st["pred_alt"] is None:
                        return "wm_predict", {"action": self.alternative, "args": args}, {"kind": "pred",
                                                                                         "which": "alt"}
                    top, _ = self._top(st["pred_alt"])
                    if not self._bad(st["pred_alt"]) and top == "ok" and st["pred_alt"].get("feedback") == 1.0:
                        action, source = self.alternative, "predicted ok"
            st["plan"].append((oid, amt, action, source))
            self.decisions.append({"order": oid, "action": action, "why": source})
            st["i"] += 1
            st.update(fetched=False, pred=None, pred_alt=None)
        st["phase"] = "act"
        if st["queue"]:
            oid, amt, action, source = st["queue"].pop(0)
            return self._write(names, skills, [(oid, amt, action)], source, single=True)
        plan = [p for p in st["plan"] if p[2] != "skip"]
        if st["j"] >= len(plan):
            return None
        rest = plan[st["j"]:]
        # a learned procedure is used only where the world model predicts the write succeeds
        for sk, acts, params in skills:
            n = len(acts)
            if n > 1 and len(rest) >= n and [p[2] for p in rest[:n]] == acts and \
                    all(p[3] == "predicted ok" for p in rest[:n]):
                st["j"] += n
                return self._write(names, skills, [(p[0], p[1], p[2]) for p in rest[:n]], rest[0][3],
                                   tool=(sk, params))
        st["j"] += 1
        return self._write(names, skills, [(rest[0][0], rest[0][1], rest[0][2])], rest[0][3],
                           single=rest[0][3] == "predicted ok")

    def _write(self, names: set[str], skills: list, items: list, source: str, *, tool: tuple | None = None,
               single: bool = False) -> tuple:
        info = {"kind": "write", "orders": [(o, a) for o, a, _ in items], "action": items[0][2], "source": source}
        if tool is None and single:              # single=True: a unit skill may be used for this write
            tool = next(((sk, params) for sk, acts, params in skills if acts == [items[0][2]]), None)
        if tool is not None:
            sk, params = tool
            if len(items) == 1:
                a = {"order_id": items[0][0], "amount": items[0][1]}
            else:
                a = {f"{p}_{k}": v for k, (o, amt, _) in enumerate(items)
                     for p, v in (("order_id", o), ("amount", amt))}
            a = {k: v for k, v in a.items() if k in params}
            if set(a) == set(params):
                return sk, a, info
        oid, amt, action = items[0]
        if len(items) > 1:                                  # no composite tool after all: first item only
            info["orders"] = info["orders"][:1]
        return action, {"order_id": oid, "amount": amt}, info


__all__ = ["TemplateSkillWriter", "ScriptedSkillLearner", "SkillAwareToyExecutor"]
