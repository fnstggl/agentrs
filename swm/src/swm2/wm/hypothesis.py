"""Hypotheses: falsifiable, executable claims about one outcome field.

Two representations share one interface (``applies(q)``, ``predict(q)``, ``dl()``, ``to_dict()``):

* **Rule** -- a conjunction of typed literals over the flat feature view (action, ``args.*``, state paths, ``t``)
  and a prediction that is a constant or a copy of a feature. Rules are what the LLM-free inducers produce; they
  are JSON-serialisable, auditable and cheap to evaluate. A literal on ``t`` is a *dated validity* condition
  (``t > 120`` = "valid from 120"), so policy drift is represented by ordinary, scorable hypotheses.
* **Program** -- restricted Python with ``applies(state, action, args)`` and ``predict(state, action, args)``,
  as an LLM would write it (ARCHITECTURE_V2 §5.2). The source is checked here by an AST whitelist (no imports, no
  dunders, no loops other than comprehensions, no item/attribute assignment, no attribute access outside a small
  non-mutating method whitelist, size and nesting caps). That is a *validity* filter, not a security boundary, and
  this process never executes a program: ``WorldModel`` evaluates programs in ``swm2.sandbox`` workers
  (``swm2.wm.programs``), so ``applies``/``predict`` raise ``ProgramError`` for them.

A hypothesis that does not apply is *silent* (it neither supports nor contradicts). Hypothesis ids are content
hashes of the canonical form, so re-proposing the same hypothesis is idempotent.
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import math
from typing import Any

from .records import MISSING, Query, vkey

LIT_OPS = ("eq", "ne", "le", "gt", "has", "hasnt", "eqp", "nep", "lep", "gtp")
_NUM = (int, float)


def _is_num(v: Any) -> bool:
    return isinstance(v, _NUM) and not isinstance(v, bool)


def same(a: Any, b: Any) -> bool:
    """Equality that does not conflate True with 1."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return a == b


@dataclasses.dataclass(frozen=True)
class Lit:
    """One literal. For ``*p`` ops ``value`` is the other feature path (a relation between two features)."""

    op: str
    path: str
    value: Any = None

    def holds(self, x: dict[str, Any]) -> bool:
        op = self.op
        if op == "has":
            return self.path in x
        if op == "hasnt":
            return self.path not in x
        if self.path not in x:
            return False
        v = x[self.path]
        if op == "eq":
            return same(v, self.value)
        if op == "ne":
            return not same(v, self.value)
        if op == "le":
            return _is_num(v) and v <= self.value
        if op == "gt":
            return _is_num(v) and v > self.value
        if self.value not in x:
            return False
        w = x[self.value]
        if op == "eqp":
            return same(v, w)
        if op == "nep":
            return not same(v, w)
        if op == "lep":
            return _is_num(v) and _is_num(w) and v <= w
        if op == "gtp":
            return _is_num(v) and _is_num(w) and v > w
        raise ValueError(op)

    @property
    def temporal(self) -> bool:
        return self.path == "t"

    @property
    def is_scope(self) -> bool:
        """Literals that select the action signature (action name, categorical arguments)."""
        return self.op == "eq" and (self.path == "action" or self.path.startswith("args."))

    def dl(self) -> float:
        if self.path == "action":
            return 0.25
        if self.is_scope:
            return 0.5
        base = {"eq": 1.0, "ne": 1.2, "le": 1.0, "gt": 1.0, "has": 0.8, "hasnt": 0.8,
                "eqp": 1.5, "nep": 1.7, "lep": 1.5, "gtp": 1.5}[self.op]
        if self.op in ("le", "gt"):
            base += 0.1 * _sig_digits(self.value)
        if self.temporal:
            base += 0.5
        return base

    def key(self) -> tuple[str, str, str]:
        return (self.path, self.op, vkey(self.value))

    def text(self) -> str:
        sym = {"eq": "=", "ne": "!=", "le": "<=", "gt": ">", "eqp": "=", "nep": "!=", "lep": "<=", "gtp": ">"}
        if self.op == "has":
            return f"has({self.path})"
        if self.op == "hasnt":
            return f"missing({self.path})"
        if self.op.endswith("p"):
            return f"{self.path} {sym[self.op]} {self.value}"
        return f"{self.path} {sym[self.op]} {json.dumps(self.value, default=str)}"

    def to_list(self) -> list[Any]:
        return [self.op, self.path, self.value]

    @classmethod
    def from_list(cls, x: list[Any]) -> "Lit":
        op, path, value = (list(x) + [None])[:3]
        if op not in LIT_OPS:
            raise ValueError(f"unknown literal op {op!r}")
        return cls(op, str(path), value)


def _sig_digits(x: Any) -> int:
    if not _is_num(x):
        return 0
    s = f"{abs(x):.6g}".replace(".", "").lstrip("0").rstrip("0")
    return max(1, len(s))


def simplest_in(lo: float, hi: float, constants: list[float] | tuple[float, ...] = ()) -> float | None:
    """A number c with lo <= c < hi of minimal description length; known (documented) constants first."""
    if not (hi > lo):
        return None
    inside = sorted((c for c in constants if lo <= c < hi), key=lambda c: (_sig_digits(c), c))
    if inside:
        return inside[0]
    for k in range(7, -4, -1):
        step = 10.0 ** k
        for mult in (1, 5, 2):  # 1-, 5-, 2-multiples of the power, roughly in order of "roundness"
            s = step * mult
            c = math.ceil(lo / s - 1e-12) * s
            if lo <= c < hi:
                return int(c) if float(c).is_integer() and abs(c) < 1e15 else round(c, 6)
    return lo


# ---------------------------------------------------------------------------------------------- program dialect
# Program hypotheses are LLM-written code. This process only VALIDATES them (a small, pure dialect: no imports,
# loops, dunders, mutation or unsafe calls); it never executes them. They run only inside swm2.sandbox, through
# ``swm2.wm.programs.ProgramSandbox`` (driven by ``WorldModel``), whose child (``program_child.py``) uses the same
# builtin names (``SAFE_BUILTIN_NAMES``) and a bounded ``range``.
_ALLOWED_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.If, ast.IfExp, ast.Assign, ast.AugAssign,
    ast.Compare, ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Name, ast.Load, ast.Store, ast.Constant, ast.Subscript,
    ast.Slice, ast.Call, ast.keyword, ast.Attribute, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.ListComp,
    ast.SetComp, ast.GeneratorExp, ast.DictComp, ast.comprehension, ast.Pass, ast.Expr, ast.And, ast.Or, ast.Not,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot, ast.Add, ast.Sub,
    ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.USub, ast.UAdd,
)  # no Pow (9**9**9), no loops, lambdas, with/try, imports, global/nonlocal, del, yield, await, f-strings
_ALLOWED_ATTRS = {"get", "keys", "values", "items", "lower", "upper", "startswith", "endswith", "strip", "split",
                  "count", "index"}  # all non-mutating
SAFE_BUILTIN_NAMES = ("len", "min", "max", "abs", "round", "float", "int", "str", "bool", "sum", "any", "all", "set",
                      "tuple", "list", "sorted", "isinstance", "dict", "range", "enumerate", "zip")
_CONST_NAMES = ("True", "False", "None")
MAX_PROGRAM_CHARS = 6000
MAX_PROGRAM_NODES = 1500
MAX_PROGRAM_DEPTH = 40


class ProgramError(ValueError):
    pass


def _depth(node: ast.AST, d: int = 0) -> int:
    kids = list(ast.iter_child_nodes(node))
    if d > MAX_PROGRAM_DEPTH:
        return d
    return max([_depth(k, d + 1) for k in kids], default=d)


def validate_program(src: str) -> ast.Module:
    """Check a program against the dialect; raise ``ProgramError`` if it is outside it. Never executes it."""
    if not isinstance(src, str):
        raise ProgramError("program source must be a string")
    if len(src) > MAX_PROGRAM_CHARS:
        raise ProgramError(f"program longer than {MAX_PROGRAM_CHARS} characters")
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        raise ProgramError(f"syntax: {e}") from e
    except (ValueError, RecursionError, MemoryError) as e:  # null bytes, absurd nesting
        raise ProgramError(f"unparseable: {type(e).__name__}") from e
    if _depth(tree) > MAX_PROGRAM_DEPTH:
        raise ProgramError(f"nesting deeper than {MAX_PROGRAM_DEPTH}")
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_PROGRAM_NODES:
        raise ProgramError(f"more than {MAX_PROGRAM_NODES} syntax nodes")
    names = set()
    for node in nodes:
        if not isinstance(node, _ALLOWED_NODES):
            raise ProgramError(f"disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ProgramError("names starting with '_' are not allowed")
        if isinstance(node, ast.arg) and node.arg.startswith("_"):
            raise ProgramError("names starting with '_' are not allowed")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr not in _ALLOWED_ATTRS):
            raise ProgramError(f"attribute .{node.attr} not allowed")
        if isinstance(node, ast.Assign) and not all(isinstance(t, ast.Name) for t in node.targets):
            raise ProgramError("only plain names can be assigned (no item or attribute assignment)")
        if isinstance(node, ast.AugAssign) and not isinstance(node.target, ast.Name):
            raise ProgramError("only plain names can be assigned (no item or attribute assignment)")
        if isinstance(node, ast.comprehension) and (node.is_async or not isinstance(node.target, (ast.Name, ast.Tuple))):
            raise ProgramError("comprehension targets must be names")
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in SAFE_BUILTIN_NAMES + _CONST_NAMES:
            raise ProgramError(f"cannot rebind builtin {node.id}")
        if isinstance(node, ast.FunctionDef):
            if node.decorator_list or node.returns is not None:
                raise ProgramError("decorators and annotations not allowed")
            a = node.args
            if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults or a.kw_defaults \
                    or any(x.annotation is not None for x in a.args):
                raise ProgramError("only plain positional parameters are allowed")
            names.add(node.name)
    for node in nodes:  # only call our own functions, safe builtins, or whitelisted methods
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in names and node.func.id not in SAFE_BUILTIN_NAMES:
                    raise ProgramError(f"call to {node.func.id}() not allowed")
            elif not isinstance(node.func, ast.Attribute):
                raise ProgramError("only named functions and whitelisted methods can be called")
    if not {"applies", "predict"} <= names:
        raise ProgramError("program must define applies(state, action, args) and predict(state, action, args)")
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            continue
        if isinstance(node, ast.Assign):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # docstring
        raise ProgramError("only function definitions, constants and docstrings at top level")
    return tree


# ---------------------------------------------------------------------------------------------- hypothesis
@dataclasses.dataclass
class Hypothesis:
    target: str
    lits: tuple[Lit, ...] = ()
    pred: dict[str, Any] = dataclasses.field(default_factory=dict)  # {"const": v} | {"copy": path} (rules)
    kind: str = "rule"  # rule | program
    code: str = ""  # program source (kind == "program")
    scope_actions: tuple[str, ...] = ()  # optional action scope for programs (indexing only)
    proposer: str = ""
    rationale: str = ""
    parents: tuple[str, ...] = ()  # hypotheses this one refines or supersedes
    created_n: int = 0  # store size when proposed
    created_t: float | None = None
    status: str = "candidate"  # candidate | live | supported | refuted | retired
    retired_reason: str = ""
    retired_at: int | None = None  # outcome arrivals scored before retirement (a reloaded model re-scores up to it)
    id: str = ""

    def __post_init__(self) -> None:
        self.lits = tuple(sorted(self.lits, key=lambda l: (l.path != "action", not l.is_scope, l.key())))
        if self.kind == "program":
            validate_program(self.code)  # validated here, executed only in the sandbox (``WorldModel``)
        else:
            if not ("const" in self.pred or "copy" in self.pred):
                raise ValueError("rule hypotheses need pred={'const': v} or {'copy': path}")
        if not self.id:
            self.id = self.make_id()

    # ---------------------------------------------------------------- identity
    def canonical(self) -> str:
        if self.kind == "program":
            body = ast.dump(ast.parse(self.code))
            return json.dumps(["program", self.target, list(self.scope_actions), body])
        return json.dumps(["rule", self.target, [l.to_list() for l in self.lits], self.pred], sort_keys=True,
                          default=str)

    def make_id(self) -> str:
        return ("P-" if self.kind == "program" else "H-") + hashlib.sha1(self.canonical().encode()).hexdigest()[:10]

    # ---------------------------------------------------------------- semantics
    @property
    def action(self) -> str | None:
        for l in self.lits:
            if l.path == "action" and l.op == "eq":
                return str(l.value)
        if len(self.scope_actions) == 1:
            return self.scope_actions[0]
        return None

    @property
    def temporal(self) -> bool:
        return any(l.temporal for l in self.lits)

    @property
    def open_future(self) -> bool:
        """True if a time literal makes this hypothesis apply to all future times (``t > c``)."""
        return any(l.temporal and l.op == "gt" for l in self.lits)

    def applies(self, q: Query) -> bool:
        """Rule semantics. Program hypotheses are never run in this process: ``WorldModel`` evaluates them in
        ``swm2.sandbox`` (``WorldModel.evaluate_program``)."""
        if self.kind == "program":
            raise ProgramError("program hypotheses run only in the sandbox: use WorldModel.evaluate_program")
        x = q.view
        return all(l.holds(x) for l in self.lits)

    def predict(self, q: Query) -> Any:
        if self.kind == "program":
            raise ProgramError("program hypotheses run only in the sandbox: use WorldModel.evaluate_program")
        if "const" in self.pred:
            return self.pred["const"]
        return q.view.get(self.pred["copy"], MISSING)

    @property
    def const_vk(self) -> str | None:
        """Value key of a constant prediction (cached; None for copy rules and programs)."""
        vk = self.__dict__.get("_const_vk", MISSING)
        if vk is MISSING:
            vk = vkey(self.pred["const"]) if self.kind == "rule" and "const" in self.pred else None
            self.__dict__["_const_vk"] = vk
        return vk

    def dl(self) -> float:
        """Description length (prior cost): literal costs, or AST size for programs."""
        if self.kind == "program":
            n = sum(1 for _ in ast.walk(ast.parse(self.code)))
            return 1.0 + 0.04 * n
        return sum(l.dl() for l in self.lits) + (0.0 if "const" in self.pred else 0.7)

    def valid_interval(self) -> tuple[float | None, float | None]:
        lo = hi = None
        for l in self.lits:
            if l.temporal and l.op == "gt":
                lo = l.value if lo is None else max(lo, l.value)
            if l.temporal and l.op == "le":
                hi = l.value if hi is None else min(hi, l.value)
        return lo, hi

    def keys(self) -> set[str]:
        """Retrieval keys: target, action, feature paths, entity types and categorical values it mentions."""
        ks = {f"target:{self.target}"}
        if self.action:
            ks.add(f"action:{self.action}")
        for l in self.lits:
            ks.add(f"path:{l.path}")
            if "." in l.path:
                ks.add(f"entity:{l.path.split('.')[0] if not l.path.startswith('arg') else l.path.split('.')[1]}")
            if l.op in ("eq", "ne") and isinstance(l.value, str):
                ks.add(f"value:{l.value}")
            if l.op.endswith("p"):
                ks.add(f"path:{l.value}")
        if self.temporal:
            ks.add("temporal")
        return ks

    def text(self) -> str:
        if self.kind == "program":
            first = self.rationale or self.code.strip().splitlines()[0]
            return f"[program {self.id}] {self.target}: {first[:160]}"
        cond = " AND ".join(l.text() for l in self.lits) or "always"
        then = (f"{self.target} = {json.dumps(self.pred['const'], default=str)}" if "const" in self.pred
                else f"{self.target} = value of {self.pred['copy']}")
        return f"IF {cond} THEN {then}"

    # ---------------------------------------------------------------- serialisation
    def to_dict(self) -> dict[str, Any]:
        d = {"id": self.id, "target": self.target, "kind": self.kind, "status": self.status,
             "proposer": self.proposer, "rationale": self.rationale, "parents": list(self.parents),
             "created_n": self.created_n, "created_t": self.created_t, "retired_reason": self.retired_reason}
        if self.retired_at is not None:
            d["retired_at"] = self.retired_at
        if self.kind == "program":
            d.update(code=self.code, scope_actions=list(self.scope_actions))
        else:
            d.update(lits=[l.to_list() for l in self.lits], pred=self.pred)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Hypothesis":
        h = cls(target=d["target"], lits=tuple(Lit.from_list(x) for x in d.get("lits", [])),
                pred=d.get("pred") or {}, kind=d.get("kind", "rule"), code=d.get("code", ""),
                scope_actions=tuple(d.get("scope_actions", ())), proposer=d.get("proposer", ""),
                rationale=d.get("rationale", ""), parents=tuple(d.get("parents", ())),
                created_n=d.get("created_n", 0), created_t=d.get("created_t"), status=d.get("status", "candidate"),
                retired_reason=d.get("retired_reason", ""), retired_at=d.get("retired_at"))
        if d.get("id") and d["id"] != h.id:
            raise ValueError(f"hypothesis id mismatch: stored {d['id']} vs recomputed {h.id}")
        return h


def rule(target: str, when: list[tuple] | list[list], then: Any = MISSING, *, copy: str | None = None,
         **kw: Any) -> Hypothesis:
    """Convenience constructor: ``rule("reward", [("eq","action","refund"),("gt","args.amount",200)], 0.0)``."""
    pred = {"copy": copy} if copy else {"const": then}
    return Hypothesis(target=target, lits=tuple(Lit(*w) for w in when), pred=pred, **kw)


def program(target: str, code: str, *, actions: tuple[str, ...] | list[str] = (), **kw: Any) -> Hypothesis:
    return Hypothesis(target=target, kind="program", code=code, scope_actions=tuple(actions), **kw)
