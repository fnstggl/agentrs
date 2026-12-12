"""Checkable procedural rules (ARCHITECTURE_V2 §14 R2.1): learned procedures whose trigger L0 evaluates, without an
LLM, over the running action trace.

A *procedure* is a knowledge entry (kind ``procedure``) written only by the learner (``kn_write_procedure``). Its
payload carries

* ``trigger``: an expression in the small DSL below, evaluated after every primitive action;
* ``expect`` (optional): an expression checked after the next ``k`` actions, to log whether the agent complied;
* ``k`` (default 3): the compliance window, in actions.

When a trigger first becomes true, the plugin injects the procedure's own text (its brief, written by the learner)
as a note, and the log records whether the next ``k`` actions complied. The system checks rules; it never writes
one, and with no procedure retrieved it adds nothing.

DSL: one Python-syntax expression, parsed with ``ast`` and evaluated by a whitelist walker (no ``eval``, no calls,
no attributes, no subscripts). Allowed: numbers, ``True``/``False``, the variables in ``VARIABLES``, ``and or not``,
``< <= > >= == !=`` (chains allowed), ``+ - * /`` and unary minus. At most 300 characters and 64 nodes.
"""
from __future__ import annotations

import ast
import dataclasses
import json
import re
from typing import Any, Callable, Iterable

from .loop import BasePlugin

MAX_EXPR_CHARS = 300
MAX_NODES = 64
PAYLOAD_TYPE = "swm2.procedure/1"
NOTE_PREFIX = "Learned procedure"

VARIABLES: dict[str, str] = {
    "actions": "primitive actions taken so far",
    "reads": "actions classified as reads (the environment's read/write rule)",
    "writes": "actions classified as writes",
    "ok_writes": "writes that succeeded",
    "errors": "actions that failed",
    "consecutive_errors": "failures in a row, ending at the latest action",
    "repeats": "how many times in a row the latest action key was called with the same arguments",
    "reads_since_write": "reads after the latest write (all reads if there was no write)",
    "first_write_step": "step index of the first write, -1 if none",
    "last_ok": "1 if the latest action succeeded, else 0",
    "last_is_write": "1 if the latest action was a write, else 0",
    "turns_used": "executor turns used so far",
    "turns_left": "executor turns left",
    "max_turns": "the executor's turn budget",
    "budget_used": "turns_used / max_turns, from 0 to 1",
    "actions_left": "actions left under the action cap (1000000 if there is no cap)",
    "named_values": "values named in the instruction (quoted strings, emails, URLs, numbers, dates)",
    "missing_values": "named values that appear in no write's arguments yet",
    "missing_frac": "missing_values / named_values (0 if none are named)",
}
WINDOW_VARIABLES: dict[str, str] = {
    "w_actions": "actions since the procedure fired",
    "w_reads": "reads since it fired",
    "w_writes": "writes since it fired",
    "w_ok_writes": "successful writes since it fired",
    "w_errors": "failures since it fired",
}
NO_CAP = 1_000_000

_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b if b else 0.0}
_CMP = {ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b,
        ast.GtE: lambda a, b: a >= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}


class DSLError(ValueError):
    pass


@dataclasses.dataclass(frozen=True)
class Expr:
    text: str
    tree: ast.AST
    names: frozenset[str]


def compile_expr(text: Any, *, window: bool = False) -> Expr:
    """Parse and check one DSL expression. ``window=True`` also allows the ``w_*`` compliance variables."""
    if not isinstance(text, str) or not text.strip():
        raise DSLError("an expression is required")
    text = " ".join(text.split())
    if len(text) > MAX_EXPR_CHARS:
        raise DSLError(f"expression longer than {MAX_EXPR_CHARS} characters")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as e:
        raise DSLError(f"syntax error: {e.msg}") from None
    allowed = set(VARIABLES) | (set(WINDOW_VARIABLES) if window else set())
    names: set[str] = set()
    n = 0
    for node in ast.walk(tree):
        n += 1
        if n > MAX_NODES:
            raise DSLError(f"expression has more than {MAX_NODES} nodes")
        if isinstance(node, (ast.Expression, ast.Load, ast.And, ast.Or, ast.Not, ast.USub)):
            continue
        if isinstance(node, (ast.BoolOp, ast.UnaryOp)):
            if isinstance(node, ast.UnaryOp) and not isinstance(node.op, (ast.Not, ast.USub)):
                raise DSLError("only 'not' and unary '-' are allowed")
            continue
        if isinstance(node, ast.BinOp):
            if type(node.op) not in _BIN:
                raise DSLError("only + - * / are allowed")
            continue
        if type(node) in _BIN:
            continue
        if isinstance(node, ast.Compare):
            if any(type(o) not in _CMP for o in node.ops):
                raise DSLError("only < <= > >= == != comparisons are allowed")
            continue
        if type(node) in _CMP:
            continue
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or (isinstance(node.value, (int, float))):
                continue
            raise DSLError("only numeric and boolean constants are allowed")
        if isinstance(node, ast.Name):
            if node.id not in allowed:
                raise DSLError(f"unknown variable {node.id!r} (known: {', '.join(sorted(allowed))})")
            names.add(node.id)
            continue
        raise DSLError(f"{type(node).__name__} is not allowed in a procedure expression")
    return Expr(text, tree, frozenset(names))


def evaluate(expr: Expr, env: dict[str, float]) -> bool:
    return bool(_ev(expr.tree.body, env))  # type: ignore[attr-defined]


def _ev(node: ast.AST, env: dict[str, float]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.BoolOp):
        vals = (_ev(v, env) for v in node.values)
        return all(vals) if isinstance(node.op, ast.And) else any(vals)
    if isinstance(node, ast.UnaryOp):
        v = _ev(node.operand, env)
        return (not v) if isinstance(node.op, ast.Not) else -v
    if isinstance(node, ast.BinOp):
        return _BIN[type(node.op)](_ev(node.left, env), _ev(node.right, env))
    if isinstance(node, ast.Compare):
        left = _ev(node.left, env)
        for op, comp in zip(node.ops, node.comparators):
            right = _ev(comp, env)
            if not _CMP[type(op)](left, right):
                return False
            left = right
        return True
    raise DSLError(f"cannot evaluate {type(node).__name__}")


# ------------------------------------------------------------------------------------------------ trace variables
_QUOTED = re.compile(r"\"([^\"\n]{2,80})\"|“([^”\n]{2,80})”|(?<![A-Za-z])'([^'\n]{2,80})'(?![A-Za-z])")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"https?://[^\s\"'<>)]+")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2})?\b")
_NUM = re.compile(r"(?<![\w.])[$€£]?\d[\d,]*(?:\.\d+)?%?(?![\w])")


def instruction_values(text: str) -> list[str]:
    """Values the instruction names literally: quoted strings, emails, URLs, ISO dates, and numbers of two or more
    digits. A generic extractor (no environment vocabulary); the learner decides whether a procedure uses it."""
    text = str(text or "")
    out: list[str] = []
    for m in _QUOTED.finditer(text):
        out.append(next(g for g in m.groups() if g))
    out += _EMAIL.findall(text) + [u.rstrip(".,;:!?") for u in _URL.findall(text)] + _DATE.findall(text)
    rest = _DATE.sub(" ", _URL.sub(" ", _EMAIL.sub(" ", text)))  # numbers inside those are not separate values
    for m in _NUM.finditer(rest):
        v = m.group(0)
        if sum(c.isdigit() for c in v) >= 2:
            out.append(v)
    seen: dict[str, str] = {}
    for v in out:
        k = _norm_value(v)
        if k and k not in seen:
            seen[k] = v
    return list(seen.values())


def _norm_value(v: str) -> str:
    v = v.strip().lower()
    if _NUM.fullmatch(v):
        v = v.strip("$€£%").replace(",", "")
    return v


@dataclasses.dataclass
class _Act:
    key: str
    args_json: str
    ok: bool
    write: bool
    step: int


def trace_variables(acts: list[_Act], *, turns_used: int, max_turns: int, max_actions: int | None,
                    values: list[str], written: str) -> dict[str, float]:
    n = len(acts)
    reads = sum(1 for a in acts if not a.write)
    writes = sum(1 for a in acts if a.write)
    last_w = max((i for i, a in enumerate(acts) if a.write), default=-1)
    ce = 0
    for a in reversed(acts):
        if a.ok:
            break
        ce += 1
    rep = 0
    if acts:
        last = acts[-1]
        for a in reversed(acts):
            if a.key == last.key and a.args_json == last.args_json:
                rep += 1
            else:
                break
    missing = sum(1 for v in values if _norm_value(v) not in written)
    first_w = next((a.step for a in acts if a.write), -1)
    return {
        "actions": n, "reads": reads, "writes": writes, "ok_writes": sum(1 for a in acts if a.write and a.ok),
        "errors": sum(1 for a in acts if not a.ok), "consecutive_errors": ce, "repeats": rep,
        "reads_since_write": sum(1 for a in acts[last_w + 1:] if not a.write), "first_write_step": first_w,
        "last_ok": 1 if acts and acts[-1].ok else 0, "last_is_write": 1 if acts and acts[-1].write else 0,
        "turns_used": turns_used, "turns_left": max(0, max_turns - turns_used), "max_turns": max_turns,
        "budget_used": (turns_used / max_turns) if max_turns else 0.0,
        "actions_left": (max(0, max_actions - n) if max_actions else NO_CAP),
        "named_values": len(values), "missing_values": missing,
        "missing_frac": (missing / len(values)) if values else 0.0,
    }


# ------------------------------------------------------------------------------------------------ plugin
@dataclasses.dataclass
class Procedure:
    id: str
    text: str  # the learner's own rule text (the entry's brief), shown verbatim when the trigger fires
    trigger: Expr
    expect: Expr | None = None
    k: int = 3

    @classmethod
    def from_entry(cls, entry_id: str, brief: str, payload: Any) -> "Procedure":
        if not isinstance(payload, dict):
            raise DSLError("a procedure payload must be an object")
        k = payload.get("k", 3)
        if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 20:
            raise DSLError("k must be an integer from 1 to 20")
        exp = payload.get("expect")
        return cls(entry_id, str(brief), compile_expr(payload.get("trigger")),
                   compile_expr(exp, window=True) if exp not in (None, "") else None, k)


class ProcedurePlugin(BasePlugin):
    """L0 for learned procedures: after every primitive action, evaluate the triggers of the procedures retrieved
    for this task; on the first firing of one, return its text as a note; ``k`` actions later, log whether the
    ``expect`` expression held. Read-only: it holds procedures, not the repository."""

    name = "procedures"

    def __init__(self, procedures: Iterable[Procedure], *, is_write: Callable[[str, dict[str, Any]], bool],
                 instruction: str = "", trace: dict[str, Any] | None = None, max_fires: int = 1) -> None:
        self.procedures = list(procedures)
        self.is_write = is_write
        self.values = instruction_values(instruction)
        self.max_fires = max_fires
        self.trace = trace if trace is not None else {}
        self.trace.setdefault("retrieved", [p.id for p in self.procedures])
        self.trace.setdefault("named_values", len(self.values))
        for k in ("fired", "compliance", "errors"):
            self.trace.setdefault(k, [])
        self._acts: list[_Act] = []
        self._written = ""
        self._fires: dict[str, int] = {}
        self._open: list[dict[str, Any]] = []

    def after_action(self, ctx: Any, tr: Any) -> str | None:
        if not self.procedures:
            return None
        key = str(tr.action)
        w = bool(self.is_write(key, dict(tr.args or {})))
        args_json = json.dumps(tr.args, sort_keys=True, default=str)
        self._acts.append(_Act(key, args_json, bool(tr.ok), w, int(tr.step)))
        if w:
            self._written += " " + _norm_args(tr.args)
        env = trace_variables(self._acts, turns_used=int(ctx.turn) + 1, max_turns=int(getattr(ctx, "max_turns", 0)),
                              max_actions=getattr(ctx, "max_actions", None), values=self.values,
                              written=self._written)
        self._check_open(env, final=False)
        notes = []
        for p in self.procedures:
            if self._fires.get(p.id, 0) >= self.max_fires:
                continue
            try:
                hit = evaluate(p.trigger, env)
            except Exception as e:  # noqa: BLE001 -- a bad learned rule is logged and skipped, never fatal
                self.trace["errors"].append({"id": p.id, "step": tr.step, "error": f"{type(e).__name__}: {e}"[:200]})
                self._fires[p.id] = self.max_fires
                continue
            if not hit:
                continue
            self._fires[p.id] = self._fires.get(p.id, 0) + 1
            rec = {"id": p.id, "step": tr.step, "turn": ctx.turn, "trigger": p.trigger.text,
                   "vars": {n: env[n] for n in sorted(p.trigger.names)}, "k": p.k,
                   "expect": p.expect.text if p.expect else None}
            self.trace["fired"].append(rec)
            ctx.log(self.name, "fired", id=p.id, trigger=p.trigger.text)
            self._open.append({"id": p.id, "fire_index": len(self._acts), "k": p.k, "expect": p.expect,
                               "base": {"reads": env["reads"], "writes": env["writes"],
                                        "ok_writes": env["ok_writes"], "errors": env["errors"]}})
            notes.append(f"{NOTE_PREFIX} [{p.id}]: {p.text}")
        return " ".join(notes) or None

    def on_task_end(self, ctx: Any, episode: Any) -> None:
        if self._acts:
            env = trace_variables(self._acts, turns_used=int(ctx.turn) + 1,
                                  max_turns=int(getattr(ctx, "max_turns", 0)),
                                  max_actions=getattr(ctx, "max_actions", None), values=self.values,
                                  written=self._written)
            self._check_open(env, final=True)

    def _check_open(self, env: dict[str, float], *, final: bool) -> None:
        keep = []
        for o in self._open:
            done = len(self._acts) - o["fire_index"]
            if done < o["k"] and not final:
                keep.append(o)
                continue
            b = o["base"]
            wenv = {**env, "w_actions": done, "w_reads": env["reads"] - b["reads"],
                    "w_writes": env["writes"] - b["writes"], "w_ok_writes": env["ok_writes"] - b["ok_writes"],
                    "w_errors": env["errors"] - b["errors"]}
            if o["expect"] is None:
                complied = None
            else:
                try:
                    complied = evaluate(o["expect"], wenv)
                except Exception:  # noqa: BLE001
                    complied = None
            self.trace["compliance"].append({"id": o["id"], "window": done, "window_complete": done >= o["k"],
                                             "complied": complied,
                                             "window_vars": {k: wenv[k] for k in WINDOW_VARIABLES}})
        self._open = keep


def _norm_args(args: Any) -> str:
    s = json.dumps(args, sort_keys=True, default=str, ensure_ascii=False).lower()
    return s + " " + re.sub(r"[,$€£%]", "", s)


__all__ = ["DSLError", "Expr", "NOTE_PREFIX", "PAYLOAD_TYPE", "Procedure", "ProcedurePlugin", "VARIABLES",
           "WINDOW_VARIABLES", "compile_expr", "evaluate", "instruction_values", "trace_variables"]
