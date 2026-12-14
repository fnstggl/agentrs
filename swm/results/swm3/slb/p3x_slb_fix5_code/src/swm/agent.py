"""Generic tool-calling agent loop with an optional symbolic world model.

The loop is benchmark-agnostic: an adapter supplies the task, the primitive tools (OpenAI function schemas)
and an ``execute(name, args) -> (ok, observation)`` function. When an SWM is attached, three things change:

1. the system prompt carries a compact, token-bounded digest of the SWM (relevant map entries, retrieved
   rules, available skills);
2. validated/candidate skills are exposed as extra tools ``skill__<name>`` executed by ``SkillRuntime``,
   so one model step can run many primitive actions (the System-2 -> System-1 shift is measurable as
   ``n_reasoned_actions`` vs ``n_skill_calls``);
3. every primitive action is checked against the map (known error modes) and every skill run against its
   pre/postconditions; mismatches are recorded as *surprises* -- the signal the learner consumes.

Nothing here calls an LLM except the acting model; learning happens in ``learner.py`` after the episode.
"""
from __future__ import annotations

import dataclasses
import json
import time
from typing import Any, Callable, Protocol

from .llm import LLMClient, Usage
from .skills import SkillRuntime
from .store import SWM, approx_tokens


@dataclasses.dataclass
class Task:
    id: str
    instruction: str
    domain: str = ""
    context: str = ""  # extra situational text from the benchmark (customer profile, date, ...)
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)


class ToolEnvironment(Protocol):
    def tool_schemas(self) -> list[dict[str, Any]]: ...  # OpenAI "tools" entries (type=function)
    def execute(self, name: str, args: dict[str, Any]) -> tuple[bool, str]: ...


@dataclasses.dataclass
class Step:
    i: int
    kind: str  # "action" | "skill" | "final" | "invalid"
    name: str
    args: dict[str, Any]
    ok: bool
    obs: str
    surprise: str = ""
    skill_actions: int = 0
    t: float = 0.0


@dataclasses.dataclass
class Episode:
    task: Task
    steps: list[Step]
    final: str
    usage: Usage
    n_reasoned_actions: int
    n_skill_calls: int
    n_skill_actions: int
    surprises: list[str]
    prompt_swm_tokens: int
    wall_s: float
    stopped: str  # "final" | "max_steps" | "error"
    messages: list[dict[str, Any]] = dataclasses.field(default_factory=list)

    def summary_text(self, max_obs: int = 300) -> str:
        lines = [f"TASK {self.task.id}: {self.task.instruction}"]
        if self.task.context:
            lines.append(f"CONTEXT: {self.task.context[:1500]}")
        for s in self.steps:
            a = json.dumps(s.args, default=str)[:300]
            tag = "SKILL" if s.kind == "skill" else s.kind.upper()
            lines.append(f"[{s.i}] {tag} {s.name}({a}) -> {'ok' if s.ok else 'ERROR'}: {s.obs[:max_obs]}")
            if s.surprise:
                lines.append(f"     SURPRISE: {s.surprise}")
        lines.append(f"FINAL ANSWER/RESPONSE: {self.final[:1500]}")
        return "\n".join(lines)


SYSTEM_BASE = """You are an agent doing a job inside a software environment. Use the tools to complete the task.
Call tools when you need information or to change state. When the task is complete, reply with your final
answer/response to the requester as plain text (no tool call)."""


def render_swm(swm: SWM, task: Task, *, max_rules: int = 15, max_map: int = 40, token_budget: int = 6000,
               include_map: bool = True, include_rules: bool = True, include_skills: bool = True) -> str:
    parts: list[str] = []
    if include_rules:
        rules = swm.retrieve_rules(task.instruction + " " + task.context, k=max_rules, domain=task.domain or None)
        if rules:
            parts.append("## Learned job knowledge (from your own past experience; follow it unless the "
                         "situation clearly differs)")
            for r in rules:
                tag = f"{r.kind}, {r.status}, conf {r.confidence:.2f}"
                parts.append(f"- [{r.id}] ({tag}) {r.text()}")
    if include_map and swm.map:
        parts.append("## Map of the environment (what actions do, learned from use)")
        entries = sorted(swm.map.values(), key=lambda m: -m.n_calls)[:max_map]
        for m in entries:
            bits = [m.summary]
            if m.args:
                bits.append("args: " + "; ".join(f"{k}: {v}" for k, v in list(m.args.items())[:6]))
            if m.preconditions:
                bits.append("pre: " + "; ".join(m.preconditions[:3]))
            if m.effects:
                bits.append("effects: " + "; ".join(m.effects[:3]))
            if m.errors:
                bits.append("errors: " + "; ".join(f"{e.get('pattern','')} => {e.get('fix','')}" for e in m.errors[:3]))
            parts.append(f"- {m.action}: " + " | ".join(b for b in bits if b))
    if include_skills:
        sk = swm.active_skills(task.domain or None)
        if sk:
            parts.append("## Your skills (tested procedures; call them as tools named skill__<name>; prefer them "
                         "over step-by-step actions when they fit)")
            for s in sorted(sk, key=lambda s: (-s.n_ok, s.name)):
                parts.append(f"- skill__{s.name}{s.signature[s.signature.find('('):] if '(' in s.signature else ''}: "
                             f"{s.doc.splitlines()[0] if s.doc else ''} [{s.status}, {s.n_ok}/{s.n_runs} ok]")
    text = "\n".join(parts)
    # hard token bound: trim from the end of the map section first
    while approx_tokens(text) > token_budget and parts:
        parts.pop(len(parts) // 2)
        text = "\n".join(parts)
    return text


def skill_tool_schemas(swm: SWM, domain: str | None) -> list[dict[str, Any]]:
    out = []
    for s in swm.active_skills(domain):
        props = {p: {"type": "string" if "str" in d or not d else
                     ("number" if any(t in d for t in ("float", "int", "number")) else
                      ("array" if "list" in d else ("object" if "dict" in d else "string"))),
                     "description": d}
                 for p, d in s.params.items()}
        for p, spec in props.items():
            if spec["type"] == "array":
                spec["items"] = {}
        out.append({"type": "function", "function": {
            "name": f"skill__{s.name}", "description": (s.doc or s.name)[:900],
            "parameters": {"type": "object", "properties": props, "required": list(props)}}})
    return out


def _coerce_skill_args(swm: SWM, name: str, args: dict[str, Any]) -> dict[str, Any]:
    s = swm.skills.get(name)
    if not s:
        return args
    out = {}
    for k, v in args.items():
        d = s.params.get(k, "")
        if isinstance(v, str) and "int" in d and v.strip().lstrip("-").isdigit():
            v = int(v)
        elif isinstance(v, str) and "float" in d:
            try:
                v = float(v)
            except ValueError:
                pass
        out[k] = v
    return out


def run_episode(
    llm: LLMClient,
    env: ToolEnvironment,
    task: Task,
    *,
    swm: SWM | None = None,
    extra_system: str = "",
    max_steps: int = 30,
    use_skills: bool = True,
    use_map: bool = True,
    use_rules: bool = True,
    swm_token_budget: int = 6000,
    on_step: Callable[[Step], None] | None = None,
    user_turns: list[dict[str, Any]] | None = None,
    obs_limit: int = 3000,
    skills_as_markdown: bool = False,
    action_key: Callable[[str, dict[str, Any]], str] | None = None,
) -> Episode:
    """``obs_limit``: max characters of each tool observation fed back to the model (the same for every
    condition). ``skills_as_markdown``: ablation R5 -- skills are shown as readable procedures in the prompt
    but are NOT executable tools."""
    t0 = time.time()
    system = task.meta.get("system") or SYSTEM_BASE
    swm_text = ""
    if swm is not None:
        swm_text = render_swm(swm, task, include_map=use_map, include_rules=use_rules,
                              include_skills=use_skills and not skills_as_markdown, token_budget=swm_token_budget)
        if use_skills and skills_as_markdown:
            sk = swm.active_skills(task.domain or None)
            if sk:
                swm_text += ("\n## Procedures you wrote for recurring work (follow them step by step with the "
                             "tools; they are not callable)\n" + "\n\n".join(
                                 f"### {s.name}\n{s.doc}\n```python\n{s.code}\n```" for s in sk))
        if swm_text:
            system += "\n\n" + swm_text
    if extra_system:
        system += "\n\n" + extra_system
    user = task.instruction if not task.context else f"{task.context}\n\n{task.instruction}"
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if user_turns:
        messages.extend(user_turns)
    tools = list(env.tool_schemas())
    exec_skills = swm is not None and use_skills and not skills_as_markdown
    if exec_skills:
        tools += skill_tool_schemas(swm, task.domain or None)
    runtime = None
    if exec_skills:
        runtime = SkillRuntime(env.execute, {s.name: s.code for s in swm.active_skills(task.domain or None)})

    usage = Usage()
    steps: list[Step] = []
    surprises: list[str] = []
    final = ""
    stopped = "max_steps"
    n_actions = n_skills = n_skill_actions = 0
    for _ in range(max_steps):
        try:
            res = llm.chat(messages, purpose="act", tools=tools or None, max_tokens=4096,
                           meta={"task": task.id})
        except Exception as e:  # API failure: record and stop
            stopped = "error"
            final = f"[agent error: {e}]"
            break
        usage.add(res.usage)
        msg = res.raw["choices"][0]["message"]
        if not res.tool_calls:
            final = res.text
            stopped = "final"
            steps.append(Step(len(steps), "final", "final", {}, True, final[:2000]))
            break
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or "",
                                         "tool_calls": res.tool_calls}
        if msg.get("reasoning_content"):
            assistant_msg["reasoning_content"] = msg["reasoning_content"]
        messages.append(assistant_msg)
        for tc in res.tool_calls:
            fn = tc.get("function", {})
            name = fn.get("name", "")
            try:
                args = json.loads(fn.get("arguments") or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be an object")
            except (json.JSONDecodeError, ValueError) as e:
                obs = f"invalid JSON arguments: {e}"
                steps.append(Step(len(steps), "invalid", name, {}, False, obs))
                messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": obs})
                continue
            if name.startswith("skill__") and runtime is not None and swm is not None:
                sname = name[len("skill__"):]
                run = runtime.run(sname, _coerce_skill_args(swm, sname, args))
                n_skills += 1
                n_skill_actions += len(run.actions)
                ok = run.ok
                obs = json.dumps({"ok": run.ok, "result": run.result, "error": run.error,
                                  "actions_executed": [a["action"] for a in run.actions]}, default=str)[:obs_limit]
                surprise = "" if run.ok else f"skill {sname} failed ({run.error_type}): {run.error[:300]}"
                st = Step(len(steps), "skill", sname, args, ok, obs, surprise, len(run.actions))
                st_actions = run.actions
                _record_skill_stats(swm, sname, run.ok, run.error)
                steps.append(st)
                setattr(st, "_actions", st_actions)
            else:
                ok, obs = env.execute(name, args)
                n_actions += 1
                key = action_key(name, args) if action_key else name
                surprise = _map_surprise(swm, key, ok, obs) if swm is not None else ""
                st = Step(len(steps), "action", name, args, ok, str(obs)[:obs_limit], surprise)
                steps.append(st)
            if surprise:
                surprises.append(f"step {st.i}: {surprise}")
            if on_step:
                on_step(st)
            messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": st.obs})
    return Episode(task=task, steps=steps, final=final, usage=usage, n_reasoned_actions=n_actions,
                   n_skill_calls=n_skills, n_skill_actions=n_skill_actions, surprises=surprises,
                   prompt_swm_tokens=approx_tokens(swm_text) if swm_text else 0, wall_s=time.time() - t0,
                   stopped=stopped, messages=messages)


def _record_skill_stats(swm: SWM, name: str, ok: bool, err: str) -> None:
    s = swm.skills.get(name)
    if not s:
        return
    s.n_runs += 1
    if ok:
        s.n_ok += 1
    else:
        s.n_fail += 1
        s.last_error = err[:300]


def _map_surprise(swm: SWM, action: str, ok: bool, obs: str) -> str:
    """Rule-based prediction check against the map (no LLM): an action unknown to the map is novel; an error
    that matches no recorded error pattern is a surprise; a recorded error pattern recurring is expected."""
    m = swm.map.get(action)
    if m is None:
        return f"novel action {action}" + ("" if ok else f" errored: {str(obs)[:200]}")
    if not ok:
        o = str(obs).lower()
        if any(e.get("pattern", "").lower() and e["pattern"].lower() in o for e in m.errors):
            return ""
        return f"unexpected error from {action}: {str(obs)[:200]}"
    return ""
