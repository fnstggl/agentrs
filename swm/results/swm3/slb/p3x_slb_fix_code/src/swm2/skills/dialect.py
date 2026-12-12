"""The swm2 skill dialect: the runtime namespace, static name resolution, effect extraction, literals, body shapes.

The dialect is v1's (``swm.skills``: one top-level function; ``call(action, **args)``, ``require(cond, msg)``,
``check(cond, msg)``, other skills by name; no imports, no dunder attributes) with the defects of the pilot fixed
(diagnosis §1.5, §4.5 amendment 6):

* the runtime namespace is ONE list (``RUNTIME_NAMES``), used both by the sandbox child that executes skills and by
  the static name resolver, so a name the gate accepts always exists at run time (v1: the validator did not
  resolve names and ``next`` was missing at run time -> ``NameError`` in ``draft_intercom_auto_responses``);
* ``next``, ``iter``, ``json_dumps``, ``IndexError`` and ``StopIteration`` (and a few other pure builtins) are
  provided;
* request bodies and query parameters are dicts by contract (the environment serialises them); JSON built by string
  concatenation breaks on a quote or newline (P1) and is rejected for swm2 synthesis, flagged for v1 imports, and
  can be rewritten mechanically by ``dictify_bodies`` when every hole sits inside a JSON string.

Effect extraction folds URL expressions to templates (string literals kept, parameters and other dynamic parts ->
``{}`` within one path segment; single-assignment locals folded), after the diagnosis PoC
(archaeology/raw/P2_skills/capability_broker_poc.py ``extract_effects``). A call whose tool, method or host cannot
be resolved statically cannot be granted, so the gate rejects it.

The validator here is a static filter, not a security boundary: skills always run inside swm2.sandbox behind a
broker (sandbox_exec.py).
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import json
import re
from typing import Any, Iterable

from swm.skills import SAFE_BUILTINS as V1_SAFE_BUILTINS
from swm.skills import SkillValidationError, validate_skill_source

DIALECT_HELPERS = ("call", "require", "check", "SkillError", "ToolError", "json_loads", "json_dumps")
SWM2_EXTRA_BUILTINS = ("next", "iter", "IndexError", "StopIteration", "AttributeError", "ZeroDivisionError",
                       "RuntimeError", "frozenset", "divmod", "ord", "chr")
SWM2_BUILTINS = tuple(sorted(set(V1_SAFE_BUILTINS) | set(SWM2_EXTRA_BUILTINS)))
RUNTIME_NAMES = frozenset(SWM2_BUILTINS) | frozenset(DIALECT_HELPERS)
# v1's runtime (swm/skills.py SkillRuntime): no next/iter/json_dumps/IndexError/StopIteration
V1_RUNTIME_NAMES = frozenset(V1_SAFE_BUILTINS) | frozenset(("call", "require", "check", "SkillError", "ToolError",
                                                            "json_loads"))
NAMESPACES = {"swm2": RUNTIME_NAMES, "v1": V1_RUNTIME_NAMES}

FETCH_ARGS = ("method", "url", "params", "body")
HTTP_WRITE_METHODS = ("POST", "PUT", "PATCH", "DELETE")


class DialectError(ValueError):
    pass


@dataclasses.dataclass
class CallSite:
    tool: str | None              # None: the tool name is not a literal
    node: ast.Call
    lineno: int
    kwargs: dict[str, ast.expr]


@dataclasses.dataclass
class ExtractedEffect:
    key: str                      # "METHOD host/template" or tool name
    tool: str
    method: str = ""
    url_template: str = ""
    body_kind: str = "none"       # "dict" | "string" | "none" | "unknown"
    params_kind: str = "none"
    body_fields: list[str] = dataclasses.field(default_factory=list)
    lineno: int = 0
    col: int = -1                 # column of the ``call(`` node: (lineno, col) identifies the call site (review 2)


@dataclasses.dataclass
class Extraction:
    effects: list[ExtractedEffect]
    unresolved: list[str]         # calls that cannot be granted statically (dynamic tool, method, host or url)
    skill_calls: list[str]        # names called that are not runtime names or locals (composition candidates)
    requires: list[str]
    checks: list[str]
    check_lines: list[int]
    read_lines: list[int]


# ----------------------------------------------------------------------------------------------- parsing helpers
def parse_function(code: str, name: str | None = None) -> ast.FunctionDef:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise DialectError(f"syntax error: {e}") from e
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(fns) != 1:
        raise DialectError("source must contain exactly one top-level function")
    if name and fns[0].name != name:
        raise DialectError(f"function name {fns[0].name!r} != expected {name!r}")
    return fns[0]


def v1_check(code: str, name: str | None = None) -> tuple[str, list[str]]:
    """v1's AST validator (imported from the frozen baseline, unchanged)."""
    try:
        return validate_skill_source(code, name)
    except SkillValidationError as e:
        raise DialectError(str(e)) from e


def bound_names(fn: ast.FunctionDef) -> set[str]:
    """Every name the function binds anywhere (parameters, assignments, loop and comprehension targets, with/except
    names, nested defs and lambda parameters). Deliberately scope-insensitive: a name bound anywhere counts."""
    out = {a.arg for a in fn.args.args + fn.args.kwonlyargs + fn.args.posonlyargs}
    if fn.args.vararg:
        out.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        out.add(fn.args.kwarg.arg)
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            out.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.Lambda)) and n is not fn:
            if isinstance(n, ast.FunctionDef):
                out.add(n.name)
            out |= {a.arg for a in n.args.args + n.args.kwonlyargs + n.args.posonlyargs}
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
    return out


def unresolved_names(code: str, available: set[str] | frozenset[str], name: str | None = None) -> list[tuple[str, int]]:
    """Names read by the function that are neither bound in it nor in ``available`` (runtime names plus the
    callable skill names). Each with its first line."""
    fn = parse_function(code, name)
    bound = bound_names(fn)
    seen: dict[str, int] = {}
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in bound and n.id not in available:
            seen.setdefault(n.id, n.lineno)
    return sorted(seen.items(), key=lambda kv: kv[1])


FRAME_ATTRS = frozenset(("gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "ag_frame", "ag_code",
                         "f_back", "f_locals", "f_globals", "f_builtins", "f_code", "f_lasti", "tb_frame", "tb_next",
                         "__traceback__", "__context__", "__cause__"))


def helper_misuse(code: str, name: str | None = None, helpers: Iterable[str] = ("call", "require", "check")) -> list[str]:
    """Review 3 (R1), a cheap pre-filter in front of the broker's runtime contract: a dialect helper used other than
    as the direct callee of a call (``post = call``; passed as a value; rebound), and attribute access to frame,
    generator or traceback internals (the frame walks of G3d and R3). The runtime contract is the defence; this only
    rejects early what static extraction cannot see."""
    fn = parse_function(code, name)
    hs = set(helpers)
    callees = {id(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)}
    out = []
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and n.id in hs:
            if not isinstance(n.ctx, ast.Load):
                out.append(f"line {n.lineno}: {n.id!r} is rebound")
            elif id(n) not in callees:
                out.append(f"line {n.lineno}: {n.id!r} used as a value (only direct calls {n.id}(...) are allowed)")
        elif isinstance(n, (ast.FunctionDef, ast.Lambda)) and n is not fn:
            args = n.args.args + n.args.kwonlyargs + n.args.posonlyargs
            if (isinstance(n, ast.FunctionDef) and n.name in hs) or any(a.arg in hs for a in args):
                out.append(f"line {n.lineno}: a dialect helper is shadowed")
        elif isinstance(n, ast.Attribute) and n.attr in FRAME_ATTRS:
            out.append(f"line {n.lineno}: access to interpreter internals .{n.attr}")
    if any(a.arg in hs for a in fn.args.args + fn.args.kwonlyargs + fn.args.posonlyargs):
        out.append("a parameter shadows a dialect helper")
    return out


def call_sites(fn: ast.FunctionDef) -> list[CallSite]:
    out = []
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "call":
            tool = n.args[0].value if (n.args and isinstance(n.args[0], ast.Constant)
                                       and isinstance(n.args[0].value, str)) else None
            kw = {k.arg: k.value for k in n.keywords if k.arg}
            out.append(CallSite(tool, n, n.lineno, kw))
    return sorted(out, key=lambda c: (c.lineno, c.node.col_offset))


def _single_assignments(fn: ast.FunctionDef) -> dict[str, ast.expr]:
    assigns: dict[str, list[ast.expr]] = {}
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    assigns.setdefault(t.id, []).append(n.value)
                else:
                    for x in ast.walk(t):
                        if isinstance(x, ast.Name):
                            assigns.setdefault(x.id, []).extend([None, None])  # tuple targets: not foldable
        elif isinstance(n, (ast.AugAssign, ast.AnnAssign, ast.For, ast.comprehension, ast.NamedExpr)):
            tgt = getattr(n, "target", None)
            for x in ast.walk(tgt) if tgt is not None else []:
                if isinstance(x, ast.Name):
                    assigns.setdefault(x.id, []).extend([None, None])
    return {k: v[0] for k, v in assigns.items() if len(v) == 1 and v[0] is not None}


# ----------------------------------------------------------------------------------------------- folding
def fold_template(node: ast.expr, consts: dict[str, str]) -> str:
    """Fold a string expression to a template: literals kept, anything dynamic -> '{}'."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return consts.get(node.id, "{}")
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return fold_template(node.left, consts) + fold_template(node.right, consts)
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "str" and node.args:
        return fold_template(node.args[0], consts)
    return "{}"


def _const_strings(fn: ast.FunctionDef) -> dict[str, str]:
    assigns = _single_assignments(fn)
    consts: dict[str, str] = {}
    params = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    for _ in range(3):
        for var, val in assigns.items():
            if var in params:
                continue
            if isinstance(val, (ast.Constant, ast.BinOp, ast.JoinedStr)):
                t = fold_template(val, consts)
                if t.replace("{}", ""):
                    consts[var] = t
    return consts


def norm_url_template(url: str) -> str:
    url = url.split("?")[0]
    url = re.sub(r"^https?://", "", url)
    return re.sub(r"(\{\})+", "{}", url)


def template_regex(t: str) -> re.Pattern[str]:
    return re.compile("".join("[^/]+" if part == "{}" else re.escape(part) for part in re.split(r"(\{\})", t)))


def url_key(method: str, url: str) -> str:
    return f"{method.upper()} {re.sub(r'^https?://', '', str(url).split('?')[0])}"


def _resolve_str(node: ast.expr | None, assigns: dict[str, ast.expr]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in assigns:
        return _resolve_str(assigns[node.id], assigns)
    return None


def body_kind(node: ast.expr | None, assigns: dict[str, ast.expr]) -> str:
    """'dict' (a dict/list value), 'string' (JSON text), 'none', or 'unknown'."""
    if node is None:
        return "none"
    if isinstance(node, ast.Constant) and node.value is None:
        return "none"
    if isinstance(node, (ast.Dict, ast.List, ast.DictComp, ast.ListComp)):
        return "dict"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("dict", "list"):
        return "dict"
    if isinstance(node, (ast.JoinedStr,)) or (isinstance(node, ast.Constant) and isinstance(node.value, str)):
        return "string"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        if _is_stringish(node):
            return "string"
        return "unknown"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("json_dumps", "str"):
        return "string"
    if isinstance(node, ast.Name) and node.id in assigns:
        return body_kind(assigns[node.id], {k: v for k, v in assigns.items() if k != node.id})
    return "unknown"


def _is_stringish(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return True
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _is_stringish(node.left) or _is_stringish(node.right)
    return False


def _dict_keys(node: ast.expr | None, assigns: dict[str, ast.expr]) -> list[str]:
    if isinstance(node, ast.Name) and node.id in assigns:
        return _dict_keys(assigns[node.id], {k: v for k, v in assigns.items() if k != node.id})
    if isinstance(node, ast.Dict):
        return [k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)]
    if node is not None and body_kind(node, assigns) == "string":
        parts = string_template_parts(node, assigns)
        if parts:
            val = _parse_template_json(parts)
            if isinstance(val, dict):
                return [k for k in val if isinstance(k, str) and "\u0001" not in k]
    return []


def extract_effects(code: str, name: str | None = None, *, fetch_tool: str = "api_fetch",
                    skill_names: set[str] | frozenset[str] = frozenset()) -> Extraction:
    """Static effect extraction (see module docstring). ``skill_names``: names of other skills (composition)."""
    fn = parse_function(code, name)
    consts = _const_strings(fn)
    assigns = _single_assignments(fn)
    effects: list[ExtractedEffect] = []
    unresolved: list[str] = []
    read_lines: list[int] = []
    for cs in call_sites(fn):
        if cs.tool is None:
            unresolved.append(f"line {cs.lineno}: dynamic tool name in {ast.unparse(cs.node)[:100]}")
            continue
        if cs.tool != fetch_tool:
            effects.append(ExtractedEffect(cs.tool, cs.tool, lineno=cs.lineno, col=cs.node.col_offset))
            continue
        method = _resolve_str(cs.kwargs.get("method"), assigns)
        url_node = cs.kwargs.get("url")
        url = norm_url_template(fold_template(url_node, consts)) if url_node is not None else None
        host = (url or "").split("/")[0]
        if method is None or url is None or not host or "{}" in host:
            unresolved.append(f"line {cs.lineno}: dynamic method, host or url in {ast.unparse(cs.node)[:100]}")
            continue
        method = method.upper()
        ek = ExtractedEffect(f"{method} {url}", cs.tool, method, url, body_kind(cs.kwargs.get("body"), assigns),
                             body_kind(cs.kwargs.get("params"), assigns),
                             _dict_keys(cs.kwargs.get("body"), assigns), cs.lineno, cs.node.col_offset)
        effects.append(ek)
        if method == "GET":
            read_lines.append(cs.lineno)
    called = set()
    requires, checks, check_lines = [], [], []
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            if n.func.id in skill_names:
                called.add(n.func.id)
            if n.func.id in ("require", "check") and n.args:
                msg = n.args[1] if len(n.args) > 1 else next((k.value for k in n.keywords if k.arg == "msg"), None)
                txt = msg.value if isinstance(msg, ast.Constant) and isinstance(msg.value, str) else \
                    ast.unparse(n.args[0])
                (requires if n.func.id == "require" else checks).append(str(txt)[:200])
                if n.func.id == "check":
                    check_lines.append(n.lineno)
    return Extraction(effects, unresolved, sorted(called), requires, checks, sorted(check_lines), sorted(read_lines))


@dataclasses.dataclass
class PostAnalysis:
    """What the skill's own ``check(...)`` post-conditions verify (review fix 7)."""
    vacuous: list[int]                    # lines of checks whose condition reads nothing (constants only)
    readback: list[int]                   # lines of checks that depend on a READ action made after a write
    response_only: list[int]              # other checks (e.g. on the write's own response)
    writes: list[int]                     # lines of write calls
    uncovered_writes: list[int]           # writes no read-back check follows (by line order)


def _cond_of(call_node: ast.Call) -> ast.expr | None:
    if call_node.args:
        return call_node.args[0]
    return next((k.value for k in call_node.keywords if k.arg in ("cond", "condition")), None)


_PURE_FUNCS = (RUNTIME_NAMES | V1_RUNTIME_NAMES) - {"call", "require", "check"}
_ID_ARG_RE = re.compile(r"^(id|gid|.*_id|.*Id|.*_gid|.*_ids|.*Ids)$")


def _params(fn: ast.FunctionDef) -> set[str]:
    a = fn.args
    out = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}
    out |= {x.arg for x in (a.vararg, a.kwarg) if x is not None}
    return out


def _reads_runtime(e: ast.AST, params: set[str], assigned: set[str], assigns: dict[str, ast.expr],
                   seen: frozenset[str] = frozenset()) -> bool:
    """Does expression ``e`` depend on anything known only at run time (review 2 fix 5)? A parameter, a name with a
    non-constant value, ``call(...)``, or a call of anything but a builtin does; a builtin applied to constants
    (``len("sent")``), a method of a constant (``"x".upper()``) and a name bound once to a constant do not."""
    funcs = {id(x.func) for x in ast.walk(e) if isinstance(x, ast.Call)}
    for x in ast.walk(e):
        if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id not in _PURE_FUNCS:
            return True                       # call(...), another skill, a local function: reads the environment
        if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load) and id(x) not in funcs:
            if x.id in params:
                return True
            if x.id in assigned:
                v = assigns.get(x.id)
                if v is None or x.id in seen or _reads_runtime(v, params, assigned, assigns, seen | {x.id}):
                    return True
    return False


def post_analysis(code: str, name: str | None, is_write_key, *, fetch_tool: str = "api_fetch") -> PostAnalysis:
    """Classify every ``check`` of a skill.

    * **vacuous**: the condition reads no run-time value (``check(True)``, ``check(1 == 1)``, and, since review 2
      fix 5, a call on constants such as ``check(len("sent") > 0)``: calls of builtins are folded).
    * **read-back** for a write W (review 2 fix 5): the condition contains a comparison one side of which is the
      result of a READ R of the *written object*, and the other side either a value that went into W's request
      data (``==`` / ``in`` / ``is``) or a read B of the same object made BEFORE W (``!=`` / ``is not``: the state
      changed); or (absence, e.g. after a delete) the comparison ``!=`` / ``not in`` / ``is not`` of a value read
      after W with an id argument of W (``p["playlist_id"] != playlist_id`` over a later list read). R reads the written object when its request uses an id W returned, or the same variable as W in an
      id argument (``order_id=order_id``), or the same URL expression. A read after the write that does not
      identify the written object, or a check that does not compare it with what was written (``isinstance(got,
      dict)``, N10b), is not a read-back. Data flow is by assignment (and ``x.append(v)``-style mutation),
      flow-insensitive; reads and writes are ordered by source line.
    * **response-only**: any other check.

    ``is_write_key(key)``: does an action key (tool name, or "METHOD host/template") write? Unresolvable calls count
    as writes."""
    fn = parse_function(code, name)
    consts = _const_strings(fn)
    assigns = _single_assignments(fn)
    params = _params(fn)

    def kind(n: ast.Call) -> str | None:
        if not (isinstance(n.func, ast.Name) and n.func.id == "call"):
            return None
        tool = n.args[0].value if (n.args and isinstance(n.args[0], ast.Constant) and
                                   isinstance(n.args[0].value, str)) else None
        if tool is None:
            return "write"
        kw = {k.arg: k.value for k in n.keywords if k.arg}
        if tool != fetch_tool:
            return "write" if is_write_key(tool) else "read"
        method = _resolve_str(kw.get("method"), assigns)
        url = norm_url_template(fold_template(kw["url"], consts)) if kw.get("url") is not None else None
        if method is None or url is None:
            return "write"
        if method.upper() == "GET":
            return "read"
        return "write" if is_write_key(f"{method.upper()} {url}") else "read"

    calls = [(n.lineno, n.col_offset, n, kind(n)) for n in ast.walk(fn) if isinstance(n, ast.Call)]
    ckind = {id(n): k for _, _, n, k in calls if k}
    write_calls = [(ln, n) for ln, _, n, k in calls if k == "write"]
    read_calls = [(ln, n) for ln, _, n, k in calls if k == "read"]
    write_lines = sorted({ln for ln, _ in write_calls})

    # flow-insensitive dependencies of names: ("call", id(node)) for an environment call's RESULT, ("name", x)
    stmts: list[tuple[list[str], ast.AST]] = []
    assigned: set[str] = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign):
            tg, val = [x.id for t in n.targets for x in ast.walk(t) if isinstance(x, ast.Name)], n.value
        elif isinstance(n, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            if n.value is None:
                continue
            tg, val = [x.id for x in ast.walk(n.target) if isinstance(x, ast.Name)], n.value
        elif isinstance(n, (ast.For, ast.comprehension)):
            tg, val = [x.id for x in ast.walk(n.target) if isinstance(x, ast.Name)], n.iter
        elif isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute) \
                and isinstance(n.value.func.value, ast.Name):
            tg, val = [n.value.func.value.id], n.value          # headers.append(v): headers depends on v
        else:
            continue
        assigned |= set(tg)
        stmts.append((tg, val))
    val_deps: dict[str, set] = {}             # value flow: stops at an environment call (its result is a source)
    data_deps: dict[str, set] = {}            # data flow: also through the arguments of environment calls

    def srcs(e: ast.AST | None, deps: dict[str, set], through_calls: bool) -> set:
        out: set = set()
        if e is None:
            return out
        todo = [e]
        while todo:
            x = todo.pop()
            if isinstance(x, ast.Call) and id(x) in ckind:
                out.add(("call", id(x)))
                if not through_calls:
                    continue
            if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load):
                out.add(("name", x.id))
                out |= deps.get(x.id, set())
            todo.extend(ast.iter_child_nodes(x))
        return out

    for deps, through in ((val_deps, False), (data_deps, True)):
        for _ in range(len(stmts) + 1):
            changed = False
            for tg, val in stmts:
                d = srcs(val, deps, through)
                for t in tg:
                    old = deps.get(t, set())
                    if not d <= old:
                        deps[t] = old | d
                        changed = True
            if not changed:
                break

    def call_args(n: ast.Call) -> list[ast.expr]:
        return list(n.args[1:]) + [k.value for k in n.keywords if k.arg != "method"]

    def id_args(n: ast.Call) -> set[str]:
        out = set()
        for k in n.keywords:
            if k.arg and _ID_ARG_RE.match(k.arg):
                out.add(f"{k.arg}={ast.unparse(k.value)}")
        return out

    def url_expr(n: ast.Call) -> str:
        u = next((k.value for k in n.keywords if k.arg == "url"), None)
        return ast.unparse(u) if u is not None and any(isinstance(x, ast.Name) for x in ast.walk(u)) else ""

    def same_object(r: ast.Call, w: ast.Call) -> bool:
        """Does read ``r`` identify the object write ``w`` wrote (without using w's response)?"""
        if id_args(r) & id_args(w):
            return True
        ur, uw = url_expr(r), url_expr(w)
        return bool(ur) and ur == uw

    def data_names(w: ast.Call) -> set[str]:
        """Names whose values reach w's request DATA (not its id arguments and not its URL)."""
        out: set[str] = set()
        for k in w.keywords:
            if k.arg in ("method", "url") or (k.arg and _ID_ARG_RE.match(k.arg)):
                continue
            out |= {s[1] for s in srcs(k.value, data_deps, True) if s[0] == "name"}
        return out

    def id_names(w: ast.Call) -> set:
        """Names whose values reach w's id arguments (``playlist_id=playlist_id``)."""
        out: set = set()
        for k in w.keywords:
            if k.arg and _ID_ARG_RE.match(k.arg):
                out |= {s for s in srcs(k.value, val_deps, False) if s[0] == "name"}
        return out

    # id(write) -> (reads of the written object after it, reads of it before, data names, any read after, id names)
    readers: dict[int, tuple[set, set, set, set, set]] = {}
    for wl, w in write_calls:
        after, before, any_after = set(), set(), set()
        for rl, r in read_calls:
            rsrc = set().union(*[srcs(a, val_deps, False) for a in call_args(r)]) if call_args(r) else set()
            uses_w = ("call", id(w)) in rsrc
            if rl > wl:
                any_after.add(("call", id(r)))
            if rl > wl and (uses_w or same_object(r, w)):
                after.add(("call", id(r)))
            elif rl < wl and same_object(r, w):
                before.add(("call", id(r)))
        readers[id(w)] = (after, before, {("name", x) for x in data_names(w)}, any_after, id_names(w))

    def compares(cond: ast.AST) -> list[tuple[ast.cmpop, ast.expr, ast.expr]]:
        out = []
        todo, seen = [cond], set()
        while todo:
            e = todo.pop()
            for x in ast.walk(e):
                if isinstance(x, ast.Compare):
                    left = x.left
                    for op, right in zip(x.ops, x.comparators):
                        out.append((op, left, right))
                        left = right
                elif isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load) and x.id in assigns \
                        and x.id not in seen:
                    seen.add(x.id)
                    todo.append(assigns[x.id])
        return out

    vacuous, readback, resp = [], [], []
    covered: set[int] = set()
    for ln, _, n, _k in calls:
        if not (isinstance(n.func, ast.Name) and n.func.id == "check"):
            continue
        cond = _cond_of(n)
        if cond is None or not _reads_runtime(cond, params, assigned, assigns):
            vacuous.append(ln)
            continue
        cmps = [(op, srcs(a, val_deps, False), srcs(b, val_deps, False)) for op, a, b in compares(cond)]

        def confirms(w: ast.Call) -> bool:
            after, before, data, any_after, ids = readers[id(w)]
            for op, sa, sb in cmps:
                for x, y in ((sa, sb), (sb, sa)):
                    if x & after:
                        if isinstance(op, (ast.Eq, ast.In, ast.Is)) and y & data and not y & after:
                            return True           # the read-back equals what was written
                        if isinstance(op, (ast.NotEq, ast.IsNot)) and y & before:
                            return True           # the object changed between a read before and after the write
                    if x & any_after and isinstance(op, (ast.NotEq, ast.NotIn, ast.IsNot)) and y & ids \
                            and not y & any_after:
                        return True               # absence: the written object's id is not in a later read
            return False
        hits = [wl for wl, w in write_calls if confirms(w)]
        if hits:
            covered.update(hits)
            readback.append(ln)
        else:
            resp.append(ln)
    uncovered = [w for w in write_lines if w not in covered]
    return PostAnalysis(sorted(vacuous), sorted(readback), sorted(resp), write_lines, uncovered)


def capability_matches(capability: str, key: str) -> bool:
    """Does an actual action key ("METHOD host/path" or tool name) fall under a declared capability?"""
    if " " not in capability:
        return capability == key
    cm, cu = capability.split(" ", 1)
    if " " not in key:
        return False
    km, ku = key.split(" ", 1)
    return cm == km and bool(template_regex(cu).fullmatch(ku))


# ----------------------------------------------------------------------------------------------- literals
@dataclasses.dataclass
class Literal:
    value: str
    context: str                  # "value" | "key" | "message" | "url" | "method"
    lineno: int


def extract_literals(code: str, name: str | None = None, min_len: int = 4) -> list[Literal]:
    """String constants of the function body with their syntactic role (docstring excluded)."""
    fn = parse_function(code, name)
    roles: dict[int, str] = {}
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        roles[id(body[0].value)] = "docstring"
    for n in ast.walk(fn):
        if isinstance(n, ast.Return) and isinstance(n.value, ast.Dict):
            for k in n.value.keys:               # names of the skill's own result fields (not inputs, not effects)
                if k is not None:
                    roles.setdefault(id(k), "return-key")
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            if n.func.id in ("require", "check"):
                for a in n.args[1:]:
                    for x in ast.walk(a):
                        roles[id(x)] = "message"
                for k in n.keywords:
                    for x in ast.walk(k.value):
                        roles[id(x)] = "message"
            if n.func.id == "call":
                if n.args:
                    roles[id(n.args[0])] = "tool"
                for k in n.keywords:
                    if k.arg in ("url", "method"):
                        for x in ast.walk(k.value):
                            roles.setdefault(id(x), k.arg)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("get", "pop", "setdefault") \
                and n.args:
            roles.setdefault(id(n.args[0]), "key")
        if isinstance(n, ast.Subscript):
            roles.setdefault(id(n.slice), "key")
        if isinstance(n, ast.Dict):
            for k in n.keys:
                if k is not None:
                    roles.setdefault(id(k), "key")
    out = []
    for n in ast.walk(fn):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            role = roles.get(id(n), "value")
            if role in ("docstring", "tool"):
                continue
            if len(n.value.strip()) >= min_len:
                out.append(Literal(n.value, role, n.lineno))
    # review 3 (R6): constant text split into pieces is one literal -- adjacent string constants of a "+" chain
    # ("sarah.oconnor" + "@" + "industrialco.com") and "sep".join of a list or tuple of string constants are folded
    have = {(x.value, x.lineno) for x in out}
    for text, first in _folded_strings(fn):
        role = roles.get(id(first), "value")
        if role in ("docstring", "tool") or len(text.strip()) < min_len or (text, first.lineno) in have:
            continue
        have.add((text, first.lineno))
        out.append(Literal(text, role, first.lineno))
    return out


def _is_str(n: ast.AST) -> bool:
    return isinstance(n, ast.Constant) and isinstance(n.value, str)


def _folded_strings(fn: ast.FunctionDef) -> list[tuple[str, ast.Constant]]:
    """(folded text, its first constant) for every run of >= 2 adjacent string constants in a "+" chain, and every
    constant-only ``"sep".join([...])``."""
    adds = [n for n in ast.walk(fn) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add)]
    inner = {id(c) for n in adds for c in (n.left, n.right) if isinstance(c, ast.BinOp) and isinstance(c.op, ast.Add)}

    def flat(n: ast.expr) -> list[ast.expr]:
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            return flat(n.left) + flat(n.right)
        return [n]
    out: list[tuple[str, ast.Constant]] = []
    for n in adds:
        if id(n) in inner:
            continue
        run: list[ast.Constant] = []
        for x in flat(n) + [None]:
            if x is not None and _is_str(x):
                run.append(x)
                continue
            if len(run) >= 2:
                out.append(("".join(c.value for c in run), run[0]))
            run = []
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "join" \
                and _is_str(n.func.value) and len(n.args) == 1 and isinstance(n.args[0], (ast.List, ast.Tuple)) \
                and n.args[0].elts and all(_is_str(e) for e in n.args[0].elts):
            out.append((n.func.value.value.join(e.value for e in n.args[0].elts), n.args[0].elts[0]))
    return out


# ----------------------------------------------------------------------------------------------- dict bodies
_HOLE = "\u0001H{}\u0001"
_RAW = "\u0001R{}\u0001"
_HOLE_RE = re.compile("\u0001([HR])(\\d+)\u0001")


def string_template_parts(node: ast.expr, assigns: dict[str, ast.expr] | None = None) -> list | None:
    """[str | ast.expr, ...] for a string built by concatenation / f-string, else None."""
    assigns = assigns or {}
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        out: list = []
        for v in node.values:
            if isinstance(v, ast.Constant):
                out.append(v.value)
            elif isinstance(v, ast.FormattedValue) and v.conversion == -1 and v.format_spec is None:
                out.append(v.value)
            else:
                return None
        return out
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add) and _is_stringish(node):
        left = string_template_parts(node.left, assigns)
        right = string_template_parts(node.right, assigns)
        left = left if left is not None else [node.left]
        right = right if right is not None else [node.right]
        return left + right
    return None


def _template_text(parts: list) -> tuple[str, list[ast.expr]]:
    text, holes, in_str, esc = "", [], False, False
    for p in parts:
        if isinstance(p, str):
            for ch in p:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = not in_str
            text += p
        else:
            text += (_HOLE if in_str else '"' + _RAW + '"').format(len(holes))
            holes.append(p)
    return text, holes


def _parse_template_json(parts: list) -> Any:
    text, _ = _template_text(parts)
    try:
        return json.loads(text, strict=False)   # placeholders are control characters
    except ValueError:
        return None


def _to_ast(value: Any, holes: list[ast.expr]) -> ast.expr:
    if isinstance(value, dict):
        return ast.Dict(keys=[_to_ast(k, holes) for k in value], values=[_to_ast(v, holes) for v in value.values()])
    if isinstance(value, list):
        return ast.List(elts=[_to_ast(v, holes) for v in value], ctx=ast.Load())
    if isinstance(value, str) and "\u0001" in value:
        pieces: list[ast.expr] = []
        pos = 0
        for m in _HOLE_RE.finditer(value):
            if m.group(1) == "R":
                raise DialectError("raw JSON fragment hole")
            if m.start() > pos:
                pieces.append(ast.Constant(value[pos:m.start()]))
            pieces.append(copy.deepcopy(holes[int(m.group(2))]))
            pos = m.end()
        if pos < len(value):
            pieces.append(ast.Constant(value[pos:]))
        node = pieces[0]
        for p in pieces[1:]:
            node = ast.BinOp(left=node, op=ast.Add(), right=p)
        return node
    return ast.Constant(value)


def _dictify_expr(node: ast.expr) -> ast.expr | None:
    parts = string_template_parts(node)
    if parts is None:
        return None
    text, holes = _template_text(parts)
    try:
        value = json.loads(text, strict=False)   # placeholders are control characters
    except ValueError:
        return None
    if not isinstance(value, (dict, list)):
        return None
    try:
        return _to_ast(value, holes)
    except DialectError:
        return None


def dictify_bodies(code: str, *, fetch_tool: str = "api_fetch") -> tuple[str, list[str], list[str]]:
    """Mechanical, LLM-free rewrite of JSON built by string concatenation into dict literals, for the ``body`` and
    ``params`` of fetch calls (directly, or through a local assigned once). Only when every hole sits inside a JSON
    string (so the value of the hole becomes the value of that string, exactly as before, minus the quoting bug).
    Returns (new code, rewritten sites, sites left as they were)."""
    tree = ast.parse(code)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    assigns_nodes: dict[str, list[ast.Assign]] = {}
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            assigns_nodes.setdefault(n.targets[0].id, []).append(n)
    done, left = [], []
    for cs in call_sites(fn):
        if cs.tool != fetch_tool:
            continue
        for kw in cs.node.keywords:
            if kw.arg not in ("body", "params"):
                continue
            if isinstance(kw.value, ast.Name) and len(assigns_nodes.get(kw.value.id, [])) == 1:
                asg = assigns_nodes[kw.value.id][0]
                new = _dictify_expr(asg.value)
                if new is not None:
                    asg.value = new
                    done.append(f"line {cs.lineno}: {kw.arg} via {kw.value.id}")
                elif _is_stringish(asg.value):
                    left.append(f"line {cs.lineno}: {kw.arg} via {kw.value.id} (not a JSON template with "
                                "string-only holes)")
                continue
            new = _dictify_expr(kw.value)
            if new is not None:
                kw.value = new
                done.append(f"line {cs.lineno}: {kw.arg}")
            elif _is_stringish(kw.value):
                left.append(f"line {cs.lineno}: {kw.arg} (not a JSON template with string-only holes)")
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n", done, left


__all__ = ["PostAnalysis", "post_analysis", "RUNTIME_NAMES", "V1_RUNTIME_NAMES", "NAMESPACES", "SWM2_BUILTINS", "DIALECT_HELPERS", "DialectError", "helper_misuse", "FRAME_ATTRS",
           "Extraction", "ExtractedEffect", "Literal", "parse_function", "v1_check", "bound_names",
           "unresolved_names", "call_sites", "fold_template", "norm_url_template", "template_regex", "url_key",
           "body_kind", "extract_effects", "capability_matches", "extract_literals", "dictify_bodies",
           "string_template_parts", "HTTP_WRITE_METHODS"]
