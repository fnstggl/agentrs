"""Executable skills: validation and sandboxed execution of LLM-written procedures.

A skill is a single Python function written in a restricted dialect:

    def cancel_pending_order(order_id: str, reason: str) -> dict:
        \"\"\"Cancel an order that has not shipped.
        PRE: order exists and status == 'pending'
        POST: order status == 'cancelled'
        \"\"\"
        order = call("get_order_details", order_id=order_id)
        require(order.get("status") == "pending", "order is not pending")
        res = call("cancel_pending_order", order_id=order_id, reason=reason)
        check(call("get_order_details", order_id=order_id).get("status") == "cancelled", "not cancelled")
        return res

Capabilities granted to skill code (nothing else is reachable):
  call(action, **args)  -> runs one environment action through the adapter (counted, budgeted)
  require(cond, msg)    -> precondition; raises PreconditionFailed (the skill did not act)
  check(cond, msg)      -> postcondition; raises PostconditionFailed
  other skills by name  -> composition (each nested call is counted)
  a whitelist of pure builtins.

The AST is validated before execution: no imports, no dunder attribute access, no global/nonlocal, no
class definitions, no access to names outside the whitelist + parameters + locals. Execution is bounded by
a per-run action budget and a line-count budget (sys.settrace), so a buggy skill cannot loop forever.
This is a capability sandbox for benchmark environments, not a security boundary against a hostile
model; benchmark environments are themselves simulated.
"""
from __future__ import annotations

import ast
import builtins
import json
import sys
from dataclasses import dataclass, field
from typing import Any, Callable

SAFE_BUILTINS = {
    n: getattr(builtins, n)
    for n in (
        "abs all any bool dict enumerate filter float int isinstance len list map max min range reversed round "
        "set sorted str sum tuple zip Exception ValueError KeyError TypeError True False None".split()
    )
}

FORBIDDEN_NAMES = {
    "eval", "exec", "compile", "open", "__import__", "globals", "locals", "vars", "getattr", "setattr",
    "delattr", "input", "breakpoint", "help", "memoryview", "object", "type", "super", "classmethod",
    "staticmethod", "property", "exit", "quit",
}


class SkillError(Exception):
    pass


class SkillValidationError(SkillError):
    pass


class PreconditionFailed(SkillError):
    pass


class PostconditionFailed(SkillError):
    pass


class ActionBudgetExceeded(SkillError):
    pass


class ToolError(SkillError):
    """Raised inside skill code when an environment action returns an error."""


@dataclass
class SkillRun:
    skill: str
    args: dict[str, Any]
    ok: bool
    result: Any = None
    error: str = ""
    error_type: str = ""
    actions: list[dict[str, Any]] = field(default_factory=list)  # primitive actions executed
    nested_skills: list[str] = field(default_factory=list)


def validate_skill_source(code: str, name: str | None = None) -> tuple[str, list[str]]:
    """Check the restricted dialect. Returns (function_name, parameter names)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise SkillValidationError(f"syntax error: {e}") from e
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    others = [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.Expr))]
    if len(funcs) != 1 or others:
        raise SkillValidationError("source must contain exactly one top-level function and nothing else")
    fn = funcs[0]
    if name and fn.name != name:
        raise SkillValidationError(f"function name {fn.name!r} != expected {name!r}")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef,
                             ast.Await, ast.Yield, ast.YieldFrom)):
            raise SkillValidationError(f"forbidden construct: {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise SkillValidationError(f"forbidden attribute: {node.attr}")
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            raise SkillValidationError(f"forbidden name: {node.id}")
    params = [a.arg for a in fn.args.args + fn.args.kwonlyargs]
    return fn.name, params


class SkillRuntime:
    """Executes skills against an action function ``act(name, args) -> (ok, observation)``."""

    def __init__(
        self,
        act: Callable[[str, dict[str, Any]], tuple[bool, Any]],
        skills_source: dict[str, str],
        *,
        max_actions: int = 40,
        max_lines: int = 200_000,
    ) -> None:
        self._act = act
        self.sources = dict(skills_source)
        self.max_actions = max_actions
        self.max_lines = max_lines

    def run(self, skill: str, args: dict[str, Any]) -> SkillRun:
        trace = SkillRun(skill=skill, args=dict(args), ok=False)
        counter = {"actions": 0, "lines": 0}
        compiled: dict[str, Callable[..., Any]] = {}
        env: dict[str, Any] = {"__builtins__": SAFE_BUILTINS}

        def call(_action_name: str, /, **kw: Any) -> Any:  # positional-only: tools may take an "action" arg
            if counter["actions"] >= self.max_actions:
                raise ActionBudgetExceeded(f"skill exceeded {self.max_actions} actions")
            counter["actions"] += 1
            ok, obs = self._act(_action_name, kw)
            trace.actions.append({"action": _action_name, "args": kw, "ok": ok, "obs": _short(obs)})
            if not ok:
                raise ToolError(f"{_action_name} failed: {_short(obs, 400)}")
            return _maybe_json(obs)

        def require(cond: Any, msg: str = "precondition failed") -> None:
            if not cond:
                raise PreconditionFailed(msg)

        def check(cond: Any, msg: str = "postcondition failed") -> None:
            if not cond:
                raise PostconditionFailed(msg)

        env.update({"call": call, "require": require, "check": check, "SkillError": SkillError,
                    "ToolError": ToolError, "json_loads": json.loads})

        def make_lazy(name: str) -> Callable[..., Any]:
            def _nested(*a: Any, **kw: Any) -> Any:
                trace.nested_skills.append(name)
                return compiled[name](*a, **kw)
            return _nested

        for name, src in self.sources.items():
            try:
                validate_skill_source(src, name)
            except SkillValidationError:
                continue
            env[name] = make_lazy(name)
        for name, src in self.sources.items():
            try:
                validate_skill_source(src, name)
                ns: dict[str, Any] = {}
                exec(compile(src, f"<skill {name}>", "exec"), env, ns)  # noqa: S102 - validated dialect
                compiled[name] = ns[name]
                env[name] = make_lazy(name)
            except Exception:  # invalid skills are simply unavailable
                env.pop(name, None)
        if skill not in compiled:
            trace.error = f"skill {skill!r} not available (invalid or unknown)"
            trace.error_type = "SkillValidationError"
            return trace

        def tracer(frame: Any, event: str, arg: Any) -> Any:
            if frame.f_code.co_filename.startswith("<skill "):
                counter["lines"] += 1
                if counter["lines"] > self.max_lines:
                    raise SkillError("line budget exceeded (possible infinite loop)")
                return tracer
            return None

        old = sys.gettrace()
        sys.settrace(tracer)
        try:
            trace.result = _short(compiled[skill](**args), 4000)
            trace.ok = True
        except TypeError as e:
            trace.error, trace.error_type = f"bad arguments or type error: {e}", "TypeError"
        except SkillError as e:
            trace.error, trace.error_type = str(e), type(e).__name__
        except Exception as e:  # skill bug
            trace.error, trace.error_type = f"{type(e).__name__}: {e}", type(e).__name__
        finally:
            sys.settrace(old)
        return trace


def _maybe_json(obs: Any) -> Any:
    if isinstance(obs, str):
        s = obs.strip()
        if s[:1] in "{[":
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return obs
    return obs


def _short(x: Any, n: int = 1500) -> Any:
    if isinstance(x, (dict, list)):
        s = json.dumps(x, default=str)
        return x if len(s) <= n else s[:n] + "...[truncated]"
    if isinstance(x, str) and len(x) > n:
        return x[:n] + "...[truncated]"
    return x
