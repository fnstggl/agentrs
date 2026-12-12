"""A tree-walking interpreter for the skill dialect (backend ``interp`` of sandbox_exec.run_sandboxed).

Why: the other backend (``nsbox``) runs skill source with ``exec`` inside a Linux namespace sandbox; the dialect is
"full Python minus a denylist" and is escapable under ``exec`` (a generator frame walk reaches the real builtins), so
without the namespace sandbox (macOS, containers without user namespaces) ``exec`` in-process is not acceptable.
This module NEVER calls ``exec`` / ``eval`` / ``compile`` on skill source: it parses with ``ast.parse`` and walks
the tree itself.

What it enforces (all inside this module; the broker stays outside, in the caller):

* a node whitelist (``check_source``); anything else is a validation error naming the node and its line;
* values are plain data only -- None, bool, int, float, str, list, dict, tuple, set, frozenset -- plus four opaque
  interpreter objects (closures of nested ``def`` / ``lambda``, the dialect's exception types and values, lazy
  iterators, builtin functions). There is no attribute access: ``x.name`` is only legal as the callee of a method
  call, and the method must be in the per-type whitelist below (no ``str.format`` / ``format_map``, nothing that
  returns a non-plain object). No host object other than those types is ever handed to skill code;
* tuples, sets and frozensets are the interpreter's own objects (``ITuple``, ``ISet``, ``IFrozen``), never the host's:
  a tuple / frozenset records its nesting depth, its size and its hash when it is built (``_tup`` / ``_setd`` are the
  only constructors), so no host operation hashes recursively and no call site has to remember a depth check
  (audit INT2-1); sets keep insertion order, so iteration order does not depend on the hash seed of the process
  (audit INT2-5a: the same skill gives the same result in every process of every interpreter backend);
* every builtin, method and operator has a declared cost model (``BUILTIN_COST`` / ``METHOD_COST`` / ``OP_COST``,
  checked against the dispatch tables at import): the fuel for the work it does on its operands is charged before
  it runs and the bytes of a new result are charged to the allocation budget by the dispatcher (audit INT2-3/4);
* builtins are re-implemented with size caps; no builtin receives a skill closure through a host function;
* the names of the runtime (helpers, builtins, exception types: ``RESERVED_NAMES``) are reserved: a source that binds
  one in any position, and a skill loaded under one, is refused, and a runtime name always resolves to the runtime;
* resource limits: fuel (one unit per node evaluated and per item iterated, plus the pre-computed cost of every
  host operation: one unit per HOST_BYTES_PER_FUEL bytes it touches, small amounts accumulating -- a deterministic
  bound on work, the same count on every host), call depth, string / collection size, int bit length, nesting
  depth (tuples / frozensets when they are built; every value where a host operation walks it), the size and
  depth of the parsed source, a cumulative allocation budget in bytes, a wall-clock deadline and a CPU-time limit
  (both checked every 256 fuel units, after large host operations and at the end of the run).
  Everything that enters (arguments, observations, ``json_loads``) gets the same caps. Each raises its own
  ``ResourceError`` subclass; none can be caught by skill code;
* ``call(action, **kw)`` goes to the ``handle`` function given (``EffectBroker.handle``): capabilities, action
  budget, dry run and the effect contract are enforced there, outside the skill. A refusal aborts the run (it is
  not catchable). A failed ``check`` is recorded by the interpreter before the exception is raised, so a skill
  that swallows it in ``try/except`` still fails (the semantics of ``_child.py``);
* ``try/except`` catches only the dialect's own exceptions (``SkillError``, ``ToolError`` and the data errors
  raised by interpreted operations); ``finally`` blocks do not run when the run is aborted.

What it does NOT provide: operating-system isolation. It runs in the caller's process (backend ``interp``) or in a
child process (backend ``interp-proc``, see ``_interp_child.py``); the limits are cooperative (checked between
nodes): a single host operation is bounded by the cost computed from its operands before it starts (``_work``).

Stdlib only and importable by file path (the ``interp-proc`` child loads it without the ``swm2`` package).
"""
from __future__ import annotations

import ast
import json
import operator
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable

INTERP_VERSION = "interp/1"
MAX_SOURCE_CHARS = 200_000
MAX_NESTING = 100               # nesting depth of any value a host operation walks recursively (compare, hash, sort,
#                                 str, repr, JSON, call args, result) and of everything that enters the interpreter
MAX_HASH_NESTING = 64           # nesting depth of tuples / frozensets, RECORDED on the value when it is built
#                                 (audit INT-1 / INT2-1: see ITuple)
MAX_AST_NODES = 60_000          # nodes of one parsed source (audit INT2-8)
MAX_AST_DEPTH = 150             # nesting depth of one parsed source: every recursive walk of it stays far below
#                                 the host recursion limit (audit INT2-8)
HOST_BYTES_PER_FUEL = 4096      # one fuel unit pays for this many bytes scanned by one host operation (audit INT-3)
PY_STEP = 512                   # work units of one step of a Python-level loop inside a host operation (about an
#                                 eighth of a fuel unit; audit INT2-4)
HOST_BYTES_PER_SECOND = 1 << 30 # pessimistic host throughput: an operation that would overrun at it never starts


# ----------------------------------------------------------------------------------------------- errors (host side)
class InterpError(Exception):
    """Base of every error skill code can never catch. ``error_type`` is what the run reports."""
    error_type = "InterpreterError"


class UnsupportedSyntax(InterpError):
    """The source is outside the interpretable dialect (reasons name the node type and the line)."""
    error_type = "SkillValidationError"


class ResourceError(InterpError):
    error_type = "ResourceError"


class FuelExhausted(ResourceError):
    error_type = "FuelExhausted"


class DepthExceeded(ResourceError):
    error_type = "DepthExceeded"


class SizeExceeded(ResourceError):
    error_type = "SizeExceeded"


class IntTooLarge(ResourceError):
    error_type = "IntTooLarge"


class DeadlineExceeded(ResourceError):
    error_type = "DeadlineExceeded"


class CpuTimeExceeded(DeadlineExceeded):
    """The CPU-time limit (InterpLimits.cpu_s) of the interpreting thread was reached: reported like the wall
    clock (``DeadlineExceeded``, timed out), identically under interp and interp-proc (audit INT2-5b)."""


class HostCallTimeout(DeadlineExceeded):
    """One host operation whose pre-computed cost cannot finish before the wall-clock deadline: it is not started.
    Reported as a timeout; under ``interp-proc`` the parent kills the child that reports it (it is the wall clock)."""
    error_type = "Timeout"


class ActionRefusedAbort(InterpError):
    """The broker refused a request (capability, contract, budget, dry run, malformed): the run stops here."""
    error_type = "ActionRefused"


class NonPlainResult(InterpError):
    error_type = "NonPlainResult"


class _BrokerRaised(InterpError):
    """An exception raised by the broker / environment itself: re-raised to the caller unchanged."""

    def __init__(self, original: BaseException):
        super().__init__(str(original))
        self.original = original


class SkillRaise(Exception):
    """Carrier of a skill-level exception (the only thing ``try/except`` in a skill can catch)."""

    def __init__(self, value: "ExcValue"):
        super().__init__(value.type.name)
        self.value = value


# ----------------------------------------------------------------------------------------------- interpreter objects
class ExcType:
    __slots__ = ("name", "base")

    def __init__(self, name: str, base: "ExcType | None"):
        self.name, self.base = name, base

    def issub(self, other: "ExcType") -> bool:
        t: ExcType | None = self
        while t is not None:
            if t is other:
                return True
            t = t.base
        return False

    def __repr__(self) -> str:
        return f"<class '{self.name}'>"


class ExcValue:
    __slots__ = ("type", "args")

    def __init__(self, type_: ExcType, args: tuple):
        self.type, self.args = type_, args

    def __str__(self) -> str:
        if not self.args:
            return ""
        if len(self.args) == 1:
            return repr(self.args[0]) if self.type.name == "KeyError" else str(self.args[0])
        return str(self.args)

    def __repr__(self) -> str:
        return f"{self.type.name}({', '.join(repr(a) for a in self.args)})"


class Closure:
    # ``defaults is None``: not evaluated yet (a top-level skill function: evaluated at its first call, inside the
    # guarded run; audit INT2-2)
    __slots__ = ("name", "node", "scope", "defaults", "kw_defaults", "locals", "is_lambda")

    def __init__(self, name, node, scope, defaults, kw_defaults, locals_, is_lambda):
        self.name, self.node, self.scope = name, node, scope
        self.defaults, self.kw_defaults, self.locals, self.is_lambda = defaults, kw_defaults, locals_, is_lambda

    def __repr__(self) -> str:
        return f"<function {self.name}>"


class BuiltinFn:
    __slots__ = ("name", "fn", "pytypes", "work", "fresh")

    def __init__(self, name: str, fn: Callable, pytypes: tuple = ()):
        self.name, self.fn, self.pytypes = name, fn, pytypes
        # audit INT2-3 / INT2-4: a builtin without a declared cost model cannot be built (import fails)
        assert name in BUILTIN_COST, f"builtin {name!r} has no cost model (BUILTIN_COST)"
        self.work, self.fresh = BUILTIN_COST[name]

    def __repr__(self) -> str:
        return f"<class '{self.name}'>" if self.pytypes else f"<built-in function {self.name}>"


class ITuple:
    """The interpreter's tuple (audit INT2-1). Depth-bounding is a property of the VALUE REPRESENTATION: every
    tuple skill code can hold is this object, built only by ``Interpreter._tup``, which records on it -- in one
    pass over its direct children, each of which carries its own record --

    * ``t``:  the host tuple of the elements,
    * ``hd``: its nesting depth through tuples / frozensets (never above MAX_HASH_NESTING: building a deeper one
      raises DepthExceeded),
    * ``hn``: its size in units, nested tuples / frozensets included (aliased children count every time: what a
      comparison would walk). ``_key`` and ``_measure`` refuse a value above ``max_deep`` units by reading it,
    * ``hh``: its hash, computed ONCE from the cached hashes of its children (or, for a tuple that holds an
      unhashable value, the text of the TypeError).

    ``hash()`` returns the cached value: no host operation -- dict / set insertion, lookup, update, ``|=``,
    whatever the call site -- recurses on the C stack through a nested key, and no call site has to remember a
    check. Comparison and repr go through the methods below (Python frames: a RecursionError at worst, and the
    depth is bounded anyway). A plain host ``tuple`` is never a value of the interpreter: ``_out`` converts the
    ones host operations return, ``_tup`` and ``_key`` refuse them."""
    __slots__ = ("t", "hd", "hn", "hh")

    def __hash__(self):
        h = self.hh
        if type(h) is not int:
            raise TypeError(h)
        return h

    def __len__(self):
        return len(self.t)

    def __iter__(self):
        return iter(self.t)

    def __getitem__(self, i):
        return self.t[i]

    def __contains__(self, x):
        return x in self.t

    def __eq__(self, o):
        return self.t == o.t if type(o) is ITuple else NotImplemented

    def __ne__(self, o):
        return self.t != o.t if type(o) is ITuple else NotImplemented

    def __lt__(self, o):
        return self.t < o.t if type(o) is ITuple else NotImplemented

    def __le__(self, o):
        return self.t <= o.t if type(o) is ITuple else NotImplemented

    def __gt__(self, o):
        return self.t > o.t if type(o) is ITuple else NotImplemented

    def __ge__(self, o):
        return self.t >= o.t if type(o) is ITuple else NotImplemented

    def __repr__(self):
        return repr(self.t)


class _SetBase:
    """Sets of the interpreter (audit INT2-5a): insertion-ordered (the keys of a dict), so iteration order,
    ``list(s)`` and ``s.pop()`` are the same in every process whatever the hash seed. Only the comparison
    protocol and ``repr`` live here (host containers that hold a set call them); every other operation is done by
    the interpreter (``_set_binop``, the method table)."""
    __slots__ = ("d",)

    def __len__(self):
        return len(self.d)

    def __iter__(self):
        return iter(self.d)

    def __contains__(self, x):
        return x in self.d

    def __eq__(self, o):
        return self.d.keys() == o.d.keys() if isinstance(o, _SetBase) else NotImplemented

    def __ne__(self, o):
        return self.d.keys() != o.d.keys() if isinstance(o, _SetBase) else NotImplemented

    def __le__(self, o):
        return self.d.keys() <= o.d.keys() if isinstance(o, _SetBase) else NotImplemented

    def __lt__(self, o):
        return self.d.keys() < o.d.keys() if isinstance(o, _SetBase) else NotImplemented

    def __ge__(self, o):
        return self.d.keys() >= o.d.keys() if isinstance(o, _SetBase) else NotImplemented

    def __gt__(self, o):
        return self.d.keys() > o.d.keys() if isinstance(o, _SetBase) else NotImplemented

    def __repr__(self):
        body = ", ".join([repr(x) for x in self.d])
        if type(self) is ISet:
            return "{" + body + "}" if self.d else "set()"
        return "frozenset({" + body + "})" if self.d else "frozenset()"


class ISet(_SetBase):
    __slots__ = ()
    __hash__ = None


class IFrozen(_SetBase):
    """Immutable; ``hd`` / ``hn`` / ``hh`` as on ITuple (the hash does not depend on the order)."""
    __slots__ = ("hd", "hn", "hh")

    def __hash__(self):
        return self.hh


ITuple.__name__ = ITuple.__qualname__ = "tuple"         # what error messages and repr() show
ISet.__name__ = ISet.__qualname__ = "set"
IFrozen.__name__ = IFrozen.__qualname__ = "frozenset"


class LazyIter:
    """An iterator skill code can hold (``iter``, ``enumerate``, ``zip``, ``map``, ``filter``, ``reversed``, a
    generator expression). Every item costs fuel, also when a host function consumes it."""
    __slots__ = ("it", "interp")

    def __init__(self, it, interp: "Interpreter", cost: int = 160):
        self.it, self.interp = it, interp
        interp._alloc(cost)                             # the iterator object itself (a generator: its frame too)

    def __iter__(self):
        return self

    def __next__(self):
        self.interp._tick()
        v = next(self.it)
        if type(v) is tuple:                            # zip / enumerate build tuples in the host
            v = self.interp._tup(v)
        return v

    def __repr__(self) -> str:
        return "<iterator>"


class _Scope:
    __slots__ = ("vars", "parent", "locals")

    def __init__(self, vars_: dict, parent: "_Scope | None", locals_: frozenset):
        self.vars, self.parent, self.locals = vars_, parent, locals_


class _Ret:
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


_cpu_now = getattr(time, "thread_time", time.process_time)

_BREAK = object()
_CONTINUE = object()
_MISSING = object()
NoneType = type(None)

_SCALARS = frozenset((NoneType, bool, int, float, str))
_CONTAINERS = frozenset((list, ITuple, dict, ISet, IFrozen))
_HASHED = frozenset((ITuple, IFrozen))                  # carry hd / hn / hh
_SETS = frozenset((ISet, IFrozen))
_RAW = frozenset((tuple, set, frozenset))               # host containers that are never a value of the interpreter
_INTERP_TYPES = frozenset((Closure, BuiltinFn, ExcType, ExcValue, LazyIter))
_SELF_CHARGED = _INTERP_TYPES | frozenset((ITuple, ISet, IFrozen))      # capped and charged where they are built
_HOST_ERRORS = (ArithmeticError, LookupError, ValueError, TypeError, AttributeError, StopIteration, RuntimeError,
                MemoryError)

# exception hierarchy of the dialect: name -> base
_EXC_TREE = (("Exception", None), ("SkillError", "Exception"), ("PreconditionFailed", "SkillError"),
             ("PostconditionFailed", "SkillError"), ("ToolError", "SkillError"),
             ("ArithmeticError", "Exception"), ("ZeroDivisionError", "ArithmeticError"),
             ("OverflowError", "ArithmeticError"), ("LookupError", "Exception"), ("KeyError", "LookupError"),
             ("IndexError", "LookupError"), ("ValueError", "Exception"), ("TypeError", "Exception"),
             ("AttributeError", "Exception"), ("RuntimeError", "Exception"), ("StopIteration", "Exception"),
             ("AssertionError", "Exception"), ("NameError", "Exception"), ("UnboundLocalError", "NameError"))
# exception names a skill can write (the rest exist only as what interpreted operations raise)
NAMEABLE_EXCEPTIONS = ("Exception", "SkillError", "ToolError", "ZeroDivisionError", "KeyError", "IndexError",
                       "ValueError", "TypeError", "AttributeError", "RuntimeError", "StopIteration")


# ----------------------------------------------------------------------------------------------- limits
@dataclass
class InterpLimits:
    fuel: int = 2_000_000           # nodes evaluated + items iterated
    max_depth: int = 40             # nested skill-level calls
    max_str: int = 1_000_000        # characters of one string (and of any serialised value)
    max_collection: int = 100_000   # elements of one list / dict / tuple / set
    max_int_bits: int = 4096
    # cumulative allocation budget in BYTES (never refunded): the real size of every string (1 byte per ASCII
    # character, 4 otherwise), big int and collection slot a host operation or a literal creates. Worst-case memory
    # of one run: max_alloc (accounted) + about 100 bytes per fuel unit for the small objects one evaluation step
    # can keep alive (unaccounted: small ints and floats made by operators, scopes) + transient copies of single
    # values (each bounded by max_str / max_collection) -- under 512 MB with the defaults (tested). Every builtin
    # and method result is accounted (cost models; audit INT2-3).
    max_alloc: int = 64_000_000
    max_deep: int = 1_000_000       # units of a nested value that is compared, hashed or sorted
    max_wire: int = (1 << 20) - 4096  # bytes of ASCII JSON of the result and of one call() request: the same under
    #                                   interp and interp-proc (whose pipe carries at most SkillLimits.max_line_bytes)
    wall_s: float = 20.0
    # CPU seconds of the interpreting thread, the time spent inside the broker / environment excluded (0 = no CPU
    # limit). Checked where the wall clock is checked, so "interp" and "interp-proc" give the same verdict (audit
    # INT2-5b); under interp-proc RLIMIT_CPU (cpu_s + 2) is only the kernel's backstop.
    cpu_s: float = 0.0


# ----------------------------------------------------------------------------------------------- static check
_STR_SIMPLE = frozenset("capitalize casefold count endswith find index isalnum isalpha isascii isdecimal isdigit "
                        "isidentifier islower isnumeric isprintable isspace istitle isupper lower lstrip partition "
                        "removeprefix removesuffix rfind rindex rpartition rsplit rstrip split splitlines startswith "
                        "strip swapcase title upper".split())
_STR_SPECIAL = frozenset("center ljust rjust zfill replace join".split())
_LIST_METHODS = frozenset("append extend insert pop remove index count sort reverse copy clear".split())
_DICT_METHODS = frozenset("get keys values items pop popitem setdefault update copy clear".split())
_SET_METHODS = frozenset("add remove discard pop clear copy update union intersection difference "
                         "symmetric_difference issubset issuperset isdisjoint".split())
_FROZENSET_METHODS = frozenset("copy union intersection difference symmetric_difference issubset issuperset "
                               "isdisjoint".split())
_TUPLE_METHODS = frozenset(("count", "index"))
_FLOAT_METHODS = frozenset(("is_integer",))
_INT_METHODS = frozenset(("bit_length",))
METHODS: dict[type, frozenset] = {str: _STR_SIMPLE | _STR_SPECIAL, list: _LIST_METHODS, dict: _DICT_METHODS,
                                  ISet: _SET_METHODS, IFrozen: _FROZENSET_METHODS, ITuple: _TUPLE_METHODS,
                                  float: _FLOAT_METHODS, int: _INT_METHODS, bool: _INT_METHODS}
ALL_METHODS = frozenset().union(*METHODS.values())

_ALLOWED_NODES = frozenset((
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.keyword, ast.Return, ast.Assign, ast.AugAssign,
    ast.AnnAssign, ast.For, ast.While, ast.If, ast.Try, ast.ExceptHandler, ast.Raise, ast.Assert, ast.Expr,
    ast.Pass, ast.Break, ast.Continue, ast.Delete, ast.Constant, ast.Name, ast.Load, ast.Store, ast.Del,
    ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.LShift, ast.RShift,
    ast.BitOr, ast.BitAnd, ast.BitXor, ast.UnaryOp, ast.Not, ast.USub, ast.UAdd, ast.Invert, ast.BoolOp, ast.And,
    ast.Or, ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot, ast.In, ast.NotIn,
    ast.IfExp, ast.Call, ast.Attribute, ast.Subscript, ast.Slice, ast.Starred, ast.Dict, ast.List, ast.Tuple,
    ast.Set, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension, ast.JoinedStr,
    ast.FormattedValue, ast.Lambda))

_HINTS = {
    "Import": "imports are not available; use call(...) for every effect",
    "ImportFrom": "imports are not available; use call(...) for every effect",
    "With": "there are no context managers; call the steps directly",
    "ClassDef": "classes are not available; use dicts and nested functions",
    "Global": "assign to local variables and return values instead",
    "Nonlocal": "return the value from the nested function instead (or mutate a list / dict of the outer function)",
    "Yield": "build a list and return it",
    "YieldFrom": "build a list and return it",
    "NamedExpr": "assign on its own line first",
    "Match": "use if / elif",
    "AsyncFunctionDef": "skills are synchronous",
    "Await": "skills are synchronous",
    "TryStar": "use try / except",
    "MatMult": "the @ operator is not available",
}
_METHOD_HINTS = {
    "format": "use an f-string",
    "format_map": "use an f-string",
    "encode": "bytes are not available; keep text as str",
    "decode": "bytes are not available; keep text as str",
    "translate": "use replace()",
    "fromkeys": "use a dict comprehension",
}
_FORMAT_SPEC_RE = re.compile(r"(?:.?[<>=^])?[+\- ]?z?#?0?(\d{1,4})?[,_]?(?:\.(\d{1,4}))?[bcdeEfFgGnosxX%]?\Z")
_PERCENT_RE = re.compile(r"%(?:\((\w+)\))?[-+ #0]*(\d{0,4})(?:\.(\d{0,4}))?([sdrifgeEGxX%])")
_STR_QUADRATIC = frozenset("rfind rindex rpartition rsplit strip lstrip rstrip".split())   # worst case len * len(arg)
_KW_METHODS = {(list, "sort"): frozenset(("key", "reverse")), (str, "replace"): frozenset(("count",)),
               (dict, "update"): None}                                   # the only methods that take keywords
_SLOT = {list: 8, ITuple: 8, dict: 80, ISet: 96, IFrozen: 96}             # bytes per element charged to the budget
_BASE = {list: 56, ITuple: 112, dict: 64, ISet: 280, IFrozen: 320}        # bytes of the empty container (an ITuple:
#                                                                           the record and the host tuple)
_SMALL_INT = 1 << 62


# ----------------------------------------------------------------------------------------------- cost models
# Audit INT2-3 / INT2-4. EVERY callable the interpreter exposes -- each builtin, each method, each operator -- has an
# entry in one of the three tables below: ``(work, fresh)``.
#
#   work    what the dispatcher charges BEFORE the host operation runs, in work units (HOST_BYTES_PER_FUEL units are
#           one fuel unit; fractions accumulate, nothing is rounded away): a function of the operands, or
#             O1      constant work whatever the operands hold;
#             INSIDE  the implementation charges its own work from what it finds: per item through _tick (iteration
#                     of lazy iterators, comprehensions), or through _work / _measure / _scan / _order_cost.
#   fresh   True when the result is a NEW value: the dispatcher (_fresh) then makes sure that at least its real
#           shallow size was charged to the allocation budget during the call and that it is inside the size caps,
#           whatever the implementation did. False: None / bool / an index, or a value that already existed (an
#           element, a default).
#
# Bytes charged to the allocation budget also count as work (_alloc). ``_check_cost_models`` compares the dispatch
# tables with these at import: a builtin, a method or an operator without a cost model makes ``import interp`` fail.
O1 = "O(1)"
INSIDE = "charged inside the implementation"


def _sz(x) -> int:
    """Bytes one C-level pass over ``x`` touches (shallow)."""
    t = type(x)
    if t is str:
        return len(x)
    if t is int:
        return x.bit_length() >> 3
    if t in _CONTAINERS:
        return 8 * len(x)
    return 0


def _w_c(a) -> int:
    """A C-level operation that is linear in its operands."""
    return sum(map(_sz, a))


def _w_py(a) -> int:
    """An operation with a Python-level step per element of its operands (PY_STEP per 8-byte slot)."""
    return (PY_STEP >> 3) * sum(map(_sz, a))


def _w_first(a) -> int:
    return _sz(a[0]) if a else 0


def _w_args(a) -> int:
    """A method that copies its arguments into the receiver (amortised: the receiver itself is not copied)."""
    return sum(map(_sz, a[1:]))


def _w_py_args(a) -> int:
    return (PY_STEP >> 3) * sum(map(_sz, a[1:]))


def _w_scan(a) -> int:
    """list / tuple count, index, remove: one comparison per element (more for long strings: _scan)."""
    return 2 * _sz(a[0]) if a else 0


def _w_key(a) -> int:
    """dict / set operation on one key: the hash is cached on the value; an equal key is compared once."""
    if len(a) < 2:
        return 0
    k = a[1]
    t = type(k)
    if t is str:
        return len(k)
    if t in _HASHED:
        return 16 * k.hn
    return 0


def _w_lpop(a) -> int:
    """list.pop(i): the elements after ``i`` move (pop() from the end: none)."""
    if len(a) < 2 or type(a[1]) is not int:
        return 0
    n, i = len(a[0]), a[1]
    return 8 * max(0, min(n, n - i if i >= 0 else -i))


def _w_isinstance(a) -> int:
    """isinstance(v, spec): every type of a (nested) tuple spec is visited."""
    spec = a[1] if len(a) > 1 else None
    return PY_STEP * spec.hn if type(spec) is ITuple else 0


BUILTIN_COST: dict[str, tuple] = {
    "str": (INSIDE, True), "int": (_w_c, True), "float": (_w_c, True), "bool": (O1, False),
    "list": (_w_c, True), "tuple": (_w_c, True), "set": (_w_py, True), "frozenset": (_w_py, True),
    "dict": (_w_py, True), "len": (O1, False), "range": (INSIDE, True),
    "enumerate": (O1, True), "zip": (O1, True), "map": (O1, True), "filter": (O1, True),
    "reversed": (O1, True), "iter": (O1, True), "next": (INSIDE, False),
    "sorted": (_w_py, True), "min": (_w_py, False), "max": (_w_py, False), "sum": (_w_py, True),
    "any": (INSIDE, False), "all": (INSIDE, False),
    "abs": (_w_c, True), "round": (_w_c, True), "divmod": (_w_c, True), "chr": (O1, True), "ord": (O1, False),
    "isinstance": (_w_isinstance, False),
    "call": (INSIDE, True), "require": (O1, False), "check": (INSIDE, False),
    "json_loads": (_w_py, True), "json_dumps": (_w_c, True),
}
METHOD_COST: dict[tuple, tuple] = {(str, _n): (INSIDE, True) for _n in _STR_SIMPLE}
METHOD_COST.update({
    (str, "center"): (_w_c, True), (str, "ljust"): (_w_c, True), (str, "rjust"): (_w_c, True),
    (str, "zfill"): (_w_c, True), (str, "replace"): (_w_c, True), (str, "join"): (_w_c, True),
    (list, "append"): (O1, False), (list, "extend"): (_w_args, False), (list, "insert"): (_w_first, False),
    (list, "pop"): (_w_lpop, False), (list, "remove"): (_w_scan, False), (list, "index"): (_w_scan, False),
    (list, "count"): (_w_scan, False), (list, "sort"): (_w_py, False), (list, "reverse"): (_w_first, False),
    (list, "copy"): (_w_first, True), (list, "clear"): (_w_first, False),
    (dict, "get"): (_w_key, False), (dict, "keys"): (_w_first, True), (dict, "values"): (_w_first, True),
    (dict, "items"): (_w_py, True), (dict, "pop"): (_w_key, False), (dict, "popitem"): (O1, True),
    (dict, "setdefault"): (_w_key, False), (dict, "update"): (_w_py_args, False), (dict, "copy"): (_w_py, True),
    (dict, "clear"): (_w_first, False),
    (ISet, "add"): (_w_key, False), (ISet, "remove"): (_w_key, False), (ISet, "discard"): (_w_key, False),
    (ISet, "pop"): (O1, False), (ISet, "clear"): (_w_first, False), (ISet, "copy"): (_w_py, True),
    (ISet, "update"): (_w_py_args, False),
    (ITuple, "count"): (_w_scan, False), (ITuple, "index"): (_w_scan, False),
    (float, "is_integer"): (O1, False), (int, "bit_length"): (O1, False),
})
for _t in (ISet, IFrozen):
    for _n in ("union", "intersection", "difference", "symmetric_difference"):
        METHOD_COST[(_t, _n)] = (_w_py, True)
    for _n in ("issubset", "issuperset", "isdisjoint"):
        METHOD_COST[(_t, _n)] = (_w_py, False)
METHOD_COST[(IFrozen, "copy")] = (O1, False)
OP_COST: dict[type, tuple] = {
    ast.Add: (_w_c, True), ast.Sub: (_w_c, True), ast.Mult: (_w_c, True), ast.Div: (_w_c, True),
    ast.FloorDiv: (_w_c, True), ast.Mod: (_w_c, True), ast.Pow: (_w_c, True), ast.LShift: (_w_c, True),
    ast.RShift: (_w_c, True), ast.BitOr: (_w_c, True), ast.BitAnd: (_w_c, True), ast.BitXor: (_w_c, True),
    ast.USub: (_w_c, True), ast.UAdd: (_w_c, True), ast.Invert: (_w_c, True), ast.Not: (O1, False),
    ast.And: (O1, False), ast.Or: (O1, False), ast.Is: (O1, False), ast.IsNot: (O1, False),
    ast.Eq: (INSIDE, False), ast.NotEq: (INSIDE, False), ast.Lt: (INSIDE, False), ast.LtE: (INSIDE, False),
    ast.Gt: (INSIDE, False), ast.GtE: (INSIDE, False), ast.In: (INSIDE, False), ast.NotIn: (INSIDE, False),
}


def _ast_bounds(tree: ast.AST) -> None:
    """Audit INT2-8: the size and the nesting depth of a parsed source are bounded once, iteratively, so that no
    later recursive walk of it (check_source, the static gate's extractors, the interpreter) meets a tree it
    cannot finish."""
    nodes = 0
    stack = [(tree, 1)]
    while stack:
        node, d = stack.pop()
        nodes += 1
        if nodes > MAX_AST_NODES:
            raise UnsupportedSyntax(f"the source has more than {MAX_AST_NODES} syntax nodes")
        if d > MAX_AST_DEPTH:
            raise UnsupportedSyntax(f"the source is nested deeper than {MAX_AST_DEPTH} levels (line "
                                    f"{getattr(node, 'lineno', 0)}): split the expression")
        for child in ast.iter_child_nodes(node):
            stack.append((child, d + 1))


def _parse(code: str) -> ast.Module:
    if not isinstance(code, str):
        raise UnsupportedSyntax("the source is not a string")
    if len(code) > MAX_SOURCE_CHARS:
        raise UnsupportedSyntax(f"the source is longer than {MAX_SOURCE_CHARS} characters")
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise UnsupportedSyntax(f"syntax error: {e}") from None
    except (RecursionError, MemoryError, ValueError) as e:
        raise UnsupportedSyntax(f"the source cannot be parsed ({type(e).__name__}): too deeply nested") from None
    _ast_bounds(tree)
    return tree


def _bound_names(fn: ast.AST) -> set[str]:
    """Every name bound anywhere inside ``fn`` (scope-insensitive, like dialect.bound_names)."""
    out: set[str] = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            out.add(n.id)
        elif isinstance(n, ast.FunctionDef):
            out.add(n.name)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
    return out


def check_source(code: str, name: str | None = None, *, names: Iterable[str] | None = None,
                 skills: Iterable[str] = ()) -> list[str]:
    """Reasons why ``code`` cannot be run by this interpreter (empty = interpretable). Each reason names the
    construct and its line, and says what to write instead where there is an obvious rewrite. ``names``: the
    runtime namespace (``dialect.NAMESPACES[...]``); when given, a name that is read but neither bound in the
    function, nor in ``names``, nor in ``skills`` (composable skill names) is reported too."""
    try:
        tree = _parse(code)
    except UnsupportedSyntax as e:
        return [str(e)]
    out: list[str] = []
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            continue
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            continue                                    # a module docstring
        out.append(f"line {n.lineno}: a top-level {type(n).__name__} statement is not supported (the source must "
                   "be one function definition)")
    if len(fns) != 1:
        out.append("the source must contain exactly one top-level function")
    elif name and fns[0].name != name:
        out.append(f"function name {fns[0].name!r} != expected {name!r}")

    def visit(node: ast.AST, parent: ast.AST | None) -> None:
        t = type(node)
        ln = getattr(node, "lineno", 0)
        if t not in _ALLOWED_NODES:
            hint = _HINTS.get(t.__name__, "")
            out.append(f"line {ln}: {t.__name__} is not supported by the skill interpreter"
                       + (f" ({hint})" if hint else ""))
            return
        if t is ast.FunctionDef:
            if node.decorator_list:
                out.append(f"line {ln}: decorators are not supported by the skill interpreter")
            visit(node.args, node)
            for s in node.body:
                visit(s, node)
            return                                      # annotations (returns) are never evaluated: not checked
        if t is ast.arg:
            return                                      # the annotation is never evaluated
        if t is ast.AnnAssign:
            if not isinstance(node.target, ast.Name):
                out.append(f"line {ln}: an annotated assignment to anything but a plain name is not supported")
            if node.value is not None:
                visit(node.value, node)
            return
        if t is ast.Attribute:
            is_callee = isinstance(parent, ast.Call) and parent.func is node
            if not isinstance(node.ctx, ast.Load):
                out.append(f"line {ln}: assigning or deleting the attribute .{node.attr} is not supported (values "
                           "are plain data; use a dict key)")
            elif node.attr.startswith("_"):
                out.append(f"line {ln}: access to the private / dunder attribute .{node.attr} is not supported")
            elif not is_callee:
                out.append(f"line {ln}: attribute access .{node.attr} is not supported (plain data only: "
                           "method calls like x.get(k) and x[\"key\"])")
            elif node.attr not in ALL_METHODS:
                hint = _METHOD_HINTS.get(node.attr, "")
                out.append(f"line {ln}: method .{node.attr}() is not available in the skill interpreter"
                           + (f" ({hint})" if hint else ""))
        elif t is ast.Name:
            if node.id.startswith("__"):
                out.append(f"line {ln}: the name {node.id!r} is not available")
        elif t is ast.Slice:
            if not (isinstance(parent, ast.Subscript) and parent.slice is node):
                out.append(f"line {ln}: a slice is only supported directly inside [...] (one slice per subscript)")
        elif t is ast.Constant:
            if type(node.value) not in _SCALARS:
                out.append(f"line {ln}: a {type(node.value).__name__} literal is not supported (plain data only: "
                           "None, bool, int, float, str)")
        elif t is ast.comprehension:
            if node.is_async:
                out.append(f"line {getattr(node.target, 'lineno', 0)}: async comprehensions are not supported")
        elif t in (ast.Assign, ast.For, ast.AugAssign, ast.Delete):
            targets = node.targets if t in (ast.Assign, ast.Delete) else [node.target]
            for tg in targets:
                _check_target(tg, t, out)
        elif t is ast.Starred:
            if not isinstance(parent, (ast.Call, ast.List, ast.Tuple, ast.Set)):
                out.append(f"line {ln}: a starred expression is not supported here")
        for child in ast.iter_child_nodes(node):
            visit(child, node)

    try:
        for n in tree.body:
            visit(n, tree)
    except RecursionError:
        out.append("the source is too deeply nested")
    out.extend(_reserved_bindings(tree, RESERVED_NAMES | (set(names) if names is not None else set())))
    if names is not None and len(fns) == 1:
        avail = set(names) | set(skills) | _bound_names(fns[0]) | {fns[0].name}
        seen: dict[str, int] = {}
        for n in ast.walk(fns[0]):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in avail:
                seen.setdefault(n.id, n.lineno)
        for nm, ln in sorted(seen.items(), key=lambda kv: kv[1]):
            out.append(f"line {ln}: the name {nm!r} is not defined in the skill runtime")
        missing = sorted((set(names) & {n.id for n in ast.walk(fns[0]) if isinstance(n, ast.Name)})
                         - IMPLEMENTED_NAMES - _bound_names(fns[0]))
        for nm in missing:
            out.append(f"the runtime name {nm!r} is not implemented by the skill interpreter")
    return out


def _reserved_bindings(tree: ast.AST, reserved) -> list[str]:
    """Audit INT-2: the names of the skill runtime (helpers, builtins, exception types) are reserved. Binding one
    in ANY position -- the skill's own name, a nested def, a parameter (def or lambda), an assignment / augmented /
    annotated / for / comprehension / starred target, ``except ... as`` -- is refused, so ``check`` / ``call`` /
    ``len`` always mean the runtime's (identifiers are NFKC-normalised by the parser, so lookalikes are the same
    name). ``del name`` binds nothing: it stays a run-time NameError."""
    out: list[str] = []

    def bad(nm: str, ln: int, what: str) -> None:
        out.append(f"line {ln}: {nm!r} is a name of the skill runtime and cannot be used as {what} (rename it)")
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            if isinstance(n.ctx, ast.Store) and n.id in reserved:
                bad(n.id, n.lineno, "a variable")
        elif isinstance(n, ast.FunctionDef):
            if n.name in reserved:
                bad(n.name, n.lineno, "a function or skill name")
        elif isinstance(n, ast.arg):
            if n.arg in reserved:
                bad(n.arg, getattr(n, "lineno", 0), "a parameter")
        elif isinstance(n, ast.ExceptHandler):
            if n.name and n.name in reserved:
                bad(n.name, n.lineno, "an exception variable")
    return out


def _check_target(tg: ast.AST, stmt: type, out: list[str]) -> None:
    ln = getattr(tg, "lineno", 0)
    if isinstance(tg, (ast.Name, ast.Subscript)):
        return
    if isinstance(tg, (ast.Tuple, ast.List)) and stmt is not ast.AugAssign:
        if stmt is ast.Delete:
            out.append(f"line {ln}: del of a tuple of targets is not supported (delete them one by one)")
            return
        if sum(isinstance(e, ast.Starred) for e in tg.elts) > 1:
            out.append(f"line {ln}: more than one starred target")
        for e in tg.elts:
            _check_target(e.value if isinstance(e, ast.Starred) else e, stmt, out)
        return
    if isinstance(tg, ast.Attribute):
        return                                          # reported by the Attribute rule (ctx is Store / Del)
    out.append(f"line {ln}: a {type(tg).__name__} assignment target is not supported")


def _locals_of(fn: ast.AST) -> frozenset:
    """Names local to one function (parameters and everything it binds outside nested functions, lambdas and
    comprehensions)."""
    out: set[str] = set()
    a = fn.args
    for x in a.posonlyargs + a.args + a.kwonlyargs:
        out.add(x.arg)
    if a.vararg:
        out.add(a.vararg.arg)
    if a.kwarg:
        out.add(a.kwarg.arg)
    if isinstance(fn, ast.Lambda):
        return frozenset(out)
    todo = list(fn.body)
    while todo:
        n = todo.pop()
        if isinstance(n, ast.FunctionDef):
            out.add(n.name)
            todo.extend(n.args.defaults)
            todo.extend(d for d in n.args.kw_defaults if d is not None)
            continue
        if isinstance(n, ast.Lambda):
            continue
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            continue
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            out.add(n.id)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
        todo.extend(ast.iter_child_nodes(n))
    return frozenset(out)


def _maybe_json(obs):
    if isinstance(obs, str):
        s = obs.strip()
        if s[:1] in ("{", "["):
            try:
                return json.loads(s)
            except (ValueError, RecursionError):
                return obs
    return obs


_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.LShift: operator.lshift,
        ast.RShift: operator.rshift, ast.BitOr: operator.or_, ast.BitAnd: operator.and_, ast.BitXor: operator.xor}
_IBIN = {ast.Add: operator.iadd, ast.Sub: operator.isub, ast.Mult: operator.imul, ast.Div: operator.itruediv,
         ast.FloorDiv: operator.ifloordiv, ast.Mod: operator.imod, ast.Pow: operator.ipow,
         ast.LShift: operator.ilshift, ast.RShift: operator.irshift, ast.BitOr: operator.ior,
         ast.BitAnd: operator.iand, ast.BitXor: operator.ixor}
_CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
        ast.Gt: operator.gt, ast.GtE: operator.ge}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Invert: operator.invert}
_BOXED = frozenset((ITuple, ISet, IFrozen))
_SET_OPS = frozenset((ast.BitOr, ast.BitAnd, ast.Sub, ast.BitXor))
_OP_SYMBOL = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//", ast.Mod: "%",
              ast.Pow: "**", ast.LShift: "<<", ast.RShift: ">>", ast.BitOr: "|", ast.BitAnd: "&", ast.BitXor: "^"}


# ----------------------------------------------------------------------------------------------- the interpreter
class Interpreter:
    def __init__(self, handle: Callable[[Any, Any], dict], *, names: Iterable[str] | None = None,
                 limits: InterpLimits | None = None, on_check_failed: Callable[[str], None] | None = None):
        self.handle = handle
        self.limits = lim = limits or InterpLimits()
        self.fuel = int(lim.fuel)
        self.max_str, self.max_coll, self.max_bits = int(lim.max_str), int(lim.max_collection), int(lim.max_int_bits)
        self.max_deep = int(lim.max_deep)
        self.alloc_left = int(lim.max_alloc)
        self.depth = 0
        self._heavy = False                             # a pre-charged host operation ran: look at the clock after
        self._wacc = 0                                  # work units not yet turned into fuel (< HOST_BYTES_PER_FUEL)
        self.deadline = time.monotonic() + float(lim.wall_s)
        self.cpu_limit = float(getattr(lim, "cpu_s", 0.0) or 0.0)
        self._cpu0 = _cpu_now()                         # moved forward by the time spent inside the broker
        self._ticks = 0
        self.check_failures: list[str] = []
        self.on_check_failed = on_check_failed
        self.globals: dict[str, Any] = {}
        self._handling: ExcValue | None = None
        self._locals_cache: dict[int, tuple] = {}
        self.exc: dict[str, ExcType] = {}
        for nm, base in _EXC_TREE:
            self.exc[nm] = ExcType(nm, self.exc[base] if base else None)
        self._all = allb = self._make_builtins()                  # dict() is reached by dict.update even if hidden
        allowed = None if names is None else set(names)
        self.builtins = allb if allowed is None else {k: v for k, v in allb.items() if k in allowed}
        self._ev = {
            ast.Constant: self._e_constant, ast.Name: self._e_name, ast.BinOp: self._e_binop,
            ast.UnaryOp: self._e_unary, ast.BoolOp: self._e_boolop, ast.Compare: self._e_compare,
            ast.IfExp: self._e_ifexp, ast.Call: self._e_call, ast.Subscript: self._e_subscript,
            ast.Dict: self._e_dict, ast.List: self._e_list, ast.Tuple: self._e_tuple, ast.Set: self._e_set,
            ast.ListComp: self._e_listcomp, ast.SetComp: self._e_setcomp, ast.DictComp: self._e_dictcomp,
            ast.GeneratorExp: self._e_genexp, ast.JoinedStr: self._e_joined, ast.Lambda: self._e_lambda,
            ast.Attribute: self._e_attribute, ast.Slice: self._e_slice, ast.FormattedValue: self._e_formatted,
        }
        self._st = {
            ast.Expr: self._s_expr, ast.Assign: self._s_assign, ast.AugAssign: self._s_augassign,
            ast.AnnAssign: self._s_annassign, ast.If: self._s_if, ast.For: self._s_for, ast.While: self._s_while,
            ast.Return: self._s_return, ast.Try: self._s_try, ast.Raise: self._s_raise, ast.Assert: self._s_assert,
            ast.Pass: self._s_pass, ast.Break: self._s_break, ast.Continue: self._s_continue,
            ast.FunctionDef: self._s_def, ast.Delete: self._s_delete,
        }

    # ------------------------------------------------------------------------------------------ plumbing
    def _tick(self) -> None:
        self.fuel -= 1
        if self.fuel < 0:
            raise FuelExhausted(f"fuel exhausted ({self.limits.fuel} evaluation steps): the skill loops too long")
        self._ticks += 1
        if not self._ticks & 255:
            self._check_deadline()

    def _check_deadline(self) -> None:
        if time.monotonic() > self.deadline:
            raise DeadlineExceeded(f"wall-clock limit of {self.limits.wall_s}s reached")
        if self.cpu_limit and _cpu_now() - self._cpu0 > self.cpu_limit:
            raise CpuTimeExceeded(f"CPU-time limit of {self.limits.cpu_s}s reached")

    def _alloc(self, n: int) -> None:
        self.alloc_left -= n
        if self.alloc_left < 0:
            raise SizeExceeded(f"cumulative allocation budget of {self.limits.max_alloc} bytes exhausted")
        w = self._wacc + n                              # the bytes an operation writes are work too (INT2-4)
        if w >= HOST_BYTES_PER_FUEL:
            self.fuel -= w // HOST_BYTES_PER_FUEL
            w %= HOST_BYTES_PER_FUEL
            if self.fuel < 0:
                raise FuelExhausted(f"fuel exhausted ({self.limits.fuel} evaluation steps)")
        self._wacc = w
        if n >= 32768:                                  # a large host operation: look at the clock now
            self._check_deadline()

    def _big(self, v) -> None:
        """Before a host operation that scans ``v`` without allocating (count, find, index, in): large operands
        make the clock check immediate instead of every 256 steps, and again right after the operation."""
        t = type(v)
        if (t is str and len(v) >= 32768) or (t in _CONTAINERS and len(v) >= 4096):
            self._check_deadline()
            self._heavy = True

    def _work(self, units: int) -> None:
        """Audit INT-3 / INT2-4: BEFORE one host operation that touches up to ``units`` bytes. The cost is bounded
        by the operand sizes and paid in fuel, one unit per HOST_BYTES_PER_FUEL bytes; smaller amounts accumulate
        (``_wacc``), so a loop of small host operations pays exactly as much as one large one and fuel is a
        deterministic bound on work. An operation that could not finish before the deadline even at
        HOST_BYTES_PER_SECOND is not started at all; the clock is looked at again right after a large one."""
        if units >= HOST_BYTES_PER_FUEL:
            left = self.deadline - time.monotonic()
            if units > left * HOST_BYTES_PER_SECOND:
                if left <= 0:
                    raise DeadlineExceeded(f"wall-clock limit of {self.limits.wall_s}s reached")
                raise HostCallTimeout(f"one host operation over about {units} bytes cannot finish within the "
                                      f"wall-clock limit of {self.limits.wall_s}s: not started")
            self._heavy = True
        w = self._wacc + units
        if w >= HOST_BYTES_PER_FUEL:
            self.fuel -= w // HOST_BYTES_PER_FUEL
            self._wacc = w % HOST_BYTES_PER_FUEL
            if self.fuel < 0:
                raise FuelExhausted(f"fuel exhausted ({self.limits.fuel} evaluation steps): one host operation "
                                    f"over about {units} bytes costs more than what is left")
        else:
            self._wacc = w

    def _after(self) -> None:
        """Right after a host operation: one that was pre-charged or had large operands must not have overrun."""
        if self._heavy:
            self._heavy = False
            self._check_deadline()

    def _tup(self, items) -> ITuple:
        """The ONLY constructor of a tuple skill code can hold (audit INT-1 / INT2-1): size cap, allocation,
        and the recorded depth / units / hash of ITuple, in one pass over the direct children (each child that is
        a tuple / frozenset carries its own). Hashing recurses on the C stack without a recursion check, so a
        hashable value nested 100,000 deep kills the process when it is hashed; here such a value cannot be built
        (lists / dicts / sets are not hashable and cut the chain), and the hash of what is built is cached."""
        raw = items if type(items) is tuple else tuple(items)
        n = len(raw)
        if n > self.max_coll:
            raise SizeExceeded(f"tuple of {n} elements exceeds the limit of {self.max_coll}")
        self._alloc(_BASE[ITuple] + 8 * n)
        d, units = 1, 1 + n
        for x in raw:
            tx = type(x)
            if tx is str:
                units += len(x) >> 6
            elif tx in _HASHED:
                if x.hd >= d:
                    d = x.hd + 1
                units += x.hn
            elif tx in _RAW:
                raise InterpError(f"a host {tx.__name__} was about to be nested in a tuple (interpreter defect)")
        if d > MAX_HASH_NESTING:
            raise DepthExceeded(f"tuple / frozenset nested deeper than {MAX_HASH_NESTING} levels")
        if n > 4:
            self._work(n * (PY_STEP >> 2))
        t = ITuple()
        t.t, t.hd, t.hn = raw, d, units
        try:
            t.hh = hash(raw)                            # one level: every element returns its cached hash
        except TypeError as e:                          # holds a list / dict / set: usable, not hashable
            t.hh = str(e)
        return t

    def _setd(self, d: dict, frozen: bool = False):
        """The ONLY constructor of a set / frozenset: ``d`` is a NEW dict whose keys are the elements, in order
        (they were hashed when it was built: O(1) each, see ITuple)."""
        n = len(d)
        kind = IFrozen if frozen else ISet
        if n > self.max_coll:
            raise SizeExceeded(f"{kind.__name__} of {n} elements exceeds the limit of {self.max_coll}")
        self._alloc(_BASE[kind] + _SLOT[kind] * n)
        s = kind()
        s.d = d
        if not frozen:
            return s
        depth, units = 1, 1 + n
        for x in d:
            tx = type(x)
            if tx is str:
                units += len(x) >> 6
            elif tx in _HASHED:
                if x.hd >= depth:
                    depth = x.hd + 1
                units += x.hn
        if depth > MAX_HASH_NESTING:
            raise DepthExceeded(f"tuple / frozenset nested deeper than {MAX_HASH_NESTING} levels")
        self._work(n * PY_STEP)
        s.hd, s.hn = depth, units
        s.hh = hash(frozenset(d))                       # one level: every element returns its cached hash
        return s

    def _set(self, items, frozen: bool = False):
        for x in items:
            self._key(x)
        return self._setd(dict.fromkeys(items), frozen)

    def _err(self, kind: str, msg: Any) -> SkillRaise:
        return SkillRaise(ExcValue(self.exc[kind], (msg,)))

    def _conv(self, e: BaseException) -> Exception:
        """A host exception raised by an operation on plain data -> the skill-level exception (or a resource
        error for RecursionError / MemoryError)."""
        if isinstance(e, RecursionError):
            return DepthExceeded("recursion too deep (a value nested too deeply, or calls nested too deeply)")
        if isinstance(e, MemoryError):
            return SizeExceeded("out of memory")
        for k in type(e).__mro__:
            t = self.exc.get(k.__name__)
            if t is not None and k.__name__ not in ("SkillError", "ToolError", "PreconditionFailed",
                                                    "PostconditionFailed"):
                if k is KeyError and len(e.args) == 1 and type(e.args[0]) in _SCALARS:
                    return SkillRaise(ExcValue(t, (e.args[0],)))
                return SkillRaise(ExcValue(t, (str(e)[:500],)))
        return SkillRaise(ExcValue(self.exc["Exception"], (f"{type(e).__name__}: {e}"[:500],)))

    def _out(self, v):
        """Every value produced by a host operation passes here: type whitelist, size caps, allocation budget."""
        t = type(v)
        if t is bool or t is NoneType or t is float:
            return v
        if t is str:
            n = len(v)
            if n > self.max_str:
                raise SizeExceeded(f"string of {n} characters exceeds the limit of {self.max_str}")
            if n:
                self._alloc(48 + (n if v.isascii() else 4 * n))         # real bytes, not characters (audit INT-4)
            return v
        if t is int:
            n = v.bit_length()
            if n > self.max_bits:
                raise IntTooLarge(f"integer of {n} bits exceeds the limit of {self.max_bits}")
            if n > 64:
                self._alloc(28 + (n >> 3))
            return v
        if t is list or t is dict:
            n = len(v)
            if n > self.max_coll:
                raise SizeExceeded(f"{t.__name__} of {n} elements exceeds the limit of {self.max_coll}")
            self._alloc(_BASE[t] + _SLOT[t] * n)
            return v
        if t in _SELF_CHARGED:                          # built (capped, charged, depth recorded) by its constructor
            return v
        if t is tuple:                                  # a tuple made by a host operation (slice, partition)
            return self._tup(v)
        if t in _RAW:
            raise InterpError(f"a host {t.__name__} reached the skill (interpreter defect)")
        raise self._err("TypeError", f"the operation produced a {t.__name__}, which the skill runtime does not "
                                     "support (plain data only)")

    def _fresh(self, r, a0: int):
        """After a builtin / method whose cost model says its result is NEW (audit INT2-3): the size caps, and at
        least the real shallow size of the result charged since the call started (``a0``: the budget before it),
        whatever the implementation did or forgot. Returns the result (a host tuple becomes an ITuple)."""
        t = type(r)
        if t is str:
            n = len(r)
            if n > self.max_str:
                raise SizeExceeded(f"string of {n} characters exceeds the limit of {self.max_str}")
            need = 48 + (n if r.isascii() else 4 * n)
        elif t is int:
            n = r.bit_length()
            if n > self.max_bits:
                raise IntTooLarge(f"integer of {n} bits exceeds the limit of {self.max_bits}")
            need = 28 + (n >> 3)
        elif t is float:
            need = 24
        elif t is list or t is dict:
            n = len(r)
            if n > self.max_coll:
                raise SizeExceeded(f"{t.__name__} of {n} elements exceeds the limit of {self.max_coll}")
            need = _BASE[t] + _SLOT[t] * n
        elif t is bool or t is NoneType or t in _SELF_CHARGED:
            return r
        else:                                           # a host tuple -> ITuple; anything else: TypeError
            return self._out(r)
        need -= a0 - self.alloc_left
        if need > 0:
            self._alloc(need)
        return r

    def _measure(self, v, serialize: bool = False) -> tuple[int, int]:
        """Size of a nested value in units (iterative; aliased sub-values are counted every time they are
        reached, a cycle never ends): raises SizeExceeded past the limit. Bounds every host operation that walks a
        value recursively (==, <, sort, repr, JSON): its size AND its nesting depth (MAX_NESTING), whatever the
        operation (audit INT-1). A hashable tuple / frozenset is not walked: its units and depth were recorded
        when it was built. Values nested through MUTABLE containers can be built top-down through aliases, so no
        recorded depth of a list / dict could be trusted: those are measured here, where they are walked, and the
        walk itself is paid in fuel (audit INT2-4). When serialising, a big int counts its digits."""
        limit = self.max_str if serialize else self.max_deep
        n = 0
        deepest = 0
        steps = 0
        stack = [(v, 0)]
        while stack:
            x, d = stack.pop()
            t = type(x)
            n += 1
            steps += 1
            if t is str:
                n += len(x) if serialize else len(x) >> 6
            elif t is int:
                if serialize and x.bit_length() > 64:
                    n += x.bit_length() * 309 >> 10
            elif t in _HASHED and not serialize and type(x.hh) is int:
                if d + x.hd > MAX_NESTING:
                    raise DepthExceeded(f"value nested deeper than {MAX_NESTING} levels (or cyclic): too deep to "
                                        "compare, hash or sort")
                if d + x.hd > deepest:
                    deepest = d + x.hd
                n += x.hn
            elif t in _CONTAINERS or t is ExcValue:
                if d >= MAX_NESTING:
                    if serialize:
                        raise SizeExceeded(f"value nested deeper than {MAX_NESTING} levels (or cyclic)")
                    raise DepthExceeded(f"value nested deeper than {MAX_NESTING} levels (or cyclic): too deep to "
                                        "compare, hash or sort")
                if d + 1 > deepest:
                    deepest = d + 1
                if t is dict:
                    n += 2 * len(x)
                    if n <= limit:
                        for k, val in x.items():
                            stack.append((k, d + 1))
                            stack.append((val, d + 1))
                else:
                    items = x.args if t is ExcValue else x
                    n += len(items)
                    if n <= limit:
                        stack.extend([(y, d + 1) for y in items])
            if n > limit:
                raise SizeExceeded(f"nested value larger than {limit} units (or cyclic): too large to "
                                   + ("serialise" if serialize else "compare, hash or sort"))
        self._work(steps * PY_STEP)
        if n >= 4096:
            self._check_deadline()
        return n, deepest

    def _key(self, k) -> None:
        """Before ``k`` is used as a dict key / set element. Hashing itself needs no guard (a tuple / frozenset
        returns its cached hash, see ITuple); this turns the unhashable cases into the skill's TypeError, bounds
        the recorded size (O(1)) and fails closed on anything that is not a value of the interpreter."""
        t = type(k)
        if t in _SCALARS:
            return
        if t in _HASHED:
            if type(k.hh) is not int:
                raise self._err("TypeError", k.hh)
            if k.hn > self.max_deep:                    # comparing it with an equal key would walk that much
                raise SizeExceeded(f"nested value larger than {self.max_deep} units: too large to compare, hash "
                                   "or sort")
        elif t is list or t is dict or t is ISet:
            raise self._err("TypeError", f"unhashable type: '{t.__name__}'")
        elif t is slice:                                # hashable on Python >= 3.12; never a key here (INT-5)
            raise self._err("TypeError", "unhashable type: 'slice'")
        elif t in _RAW:
            raise InterpError(f"a host {t.__name__} reached a hash site (interpreter defect)")

    def _cmp_guard(self, a, b) -> None:
        ta, tb = type(a), type(b)
        if ta in _SCALARS or tb in _SCALARS:
            if ta is str and tb is str:                 # compared byte by byte
                self._work(len(a) if len(a) < len(b) else len(b))
            return
        self._work(min(self._measure(a)[0], self._measure(b)[0]) << 8)

    def _scan(self, container, x) -> None:
        """Before ``x in container`` / count / index / remove on a list or tuple: the cost of comparing ``x`` with
        every element (a str needle is compared byte by byte with every str of the same length)."""
        t = type(x)
        self._work(16 * len(container))
        if t is str:
            n = len(x)
            if n >= 256 and n * len(container) >= 1 << 22:
                same = 0
                for e in container:
                    if type(e) is str and len(e) == n:
                        same += 1
                self._work(4 * n * same)
        elif t not in _SCALARS:
            self._measure(x)
            self._work(self._measure(container)[0] << 8)

    def _admit(self, v):
        """Audit INT-6: everything that ENTERS the interpreter from outside (the caller's arguments, the
        observations ``call`` returns, ``json_loads`` results) gets the caps of a value built inside: JSON-plain
        types only, max_str / max_collection / max_int_bits per value, MAX_NESTING, max_deep units in total, and
        its real size is charged to the allocation budget."""
        cost = units = 0
        stack = [(v, 0)]
        while stack:
            x, d = stack.pop()
            t = type(x)
            units += 1
            if t is str:
                n = len(x)
                if n > self.max_str:
                    raise SizeExceeded(f"string of {n} characters exceeds the limit of {self.max_str}")
                cost += 56 + (n if x.isascii() else 4 * n)
                units += n >> 6
            elif t is int:
                if x.bit_length() > self.max_bits:
                    raise IntTooLarge(f"integer of {x.bit_length()} bits exceeds the limit of {self.max_bits}")
                cost += 32
            elif t is float:
                cost += 24
            elif t is list or t is dict:
                n = len(x)
                if n > self.max_coll:
                    raise SizeExceeded(f"{t.__name__} of {n} elements exceeds the limit of {self.max_coll}")
                if d >= MAX_NESTING:
                    raise SizeExceeded(f"value nested deeper than {MAX_NESTING} levels")
                cost += 56 + _SLOT[t] * n
                units += n
                if t is dict:
                    for k, val in x.items():
                        if type(k) is not str:
                            raise self._err("TypeError", "only JSON data can enter the skill runtime (dict keys "
                                                         "must be strings)")
                        cost += 56 + (len(k) if k.isascii() else 4 * len(k))
                        stack.append((val, d + 1))
                else:
                    stack.extend((y, d + 1) for y in x)
            elif t is not bool and t is not NoneType:
                raise self._err("TypeError", f"only JSON data can enter the skill runtime, not a {t.__name__}")
            if units > self.max_deep:
                raise SizeExceeded(f"value larger than {self.max_deep} units")
        self._work(units * (PY_STEP >> 1))
        self._alloc(cost)
        return v

    def _grow(self, c, n: int = 1) -> None:
        if len(c) + n > self.max_coll:
            raise SizeExceeded(f"{type(c).__name__} would exceed the limit of {self.max_coll} elements")
        self._alloc(_SLOT[type(c)] * n)

    def truth(self, v) -> bool:
        return bool(v)

    def sstr(self, v) -> str:
        t = type(v)
        if t is str:
            return v
        if t not in _SCALARS:
            self._measure(v, True)
        try:
            return self._out(str(v))                    # a NEW string, also for an int / float (audit INT2-3)
        except _HOST_ERRORS as e:
            raise self._conv(e) from None

    def srepr(self, v) -> str:
        if type(v) not in _SCALARS:
            self._measure(v, True)
        try:
            return self._out(repr(v))
        except _HOST_ERRORS as e:
            raise self._conv(e) from None

    # ------------------------------------------------------------------------------------------ iteration
    def _iter(self, v):
        t = type(v)
        if t is LazyIter:
            return v
        if t is str or t in _CONTAINERS:
            return iter(v)
        raise self._err("TypeError", f"'{_tname(v)}' object is not iterable")

    def _each(self, v):
        it = self._iter(v)
        while True:
            try:
                item = next(it)
            except StopIteration:
                return
            except RuntimeError as e:                   # "changed size during iteration"; RecursionError
                raise self._conv(e) from None
            self._tick()
            yield item

    def _mat(self, v) -> list:
        """A new host list of the items of an iterable skill value (bounded)."""
        t = type(v)
        if t is str:                                    # one new str object per non-ASCII character
            self._alloc(8 * len(v) if v.isascii() else 88 * len(v))
            return list(v)
        if t in _CONTAINERS:
            self._alloc(8 * len(v))
            return list(v)
        out: list = []
        for item in self._each(v):
            if len(out) >= self.max_coll:
                raise SizeExceeded(f"iterable longer than the limit of {self.max_coll} elements")
            out.append(item)
        self._alloc(8 * len(out))
        return out

    # ------------------------------------------------------------------------------------------ loading
    def load(self, name: str, code: str) -> None:
        """Validate one skill source and define its function as a global (callable by the other skills)."""
        # syntax / method whitelist only: an undefined name stays a run-time NameError where it is reached, as
        # under exec (the static gate's "names" check rejects it at S; parity with v1 / nsbox on the actions made
        # before the name is reached)
        if not isinstance(name, str) or name in RESERVED_NAMES:        # audit INT-2: never under a runtime name
            raise UnsupportedSyntax(f"{name!r} is a name of the skill runtime: a skill cannot be loaded under it")
        problems = check_source(code, name)
        if problems:
            raise UnsupportedSyntax("; ".join(problems[:6]))
        tree = _parse(code)
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
        root = _Scope({}, None, frozenset())
        # audit INT2-2: loading evaluates NOTHING the skill wrote -- the default-argument expressions of the
        # top-level function are evaluated at its first call, inside the guarded run
        root.vars[fn.name] = self.globals[name] = self._closure(fn, root, fn.name, False, lazy=True)

    def run(self, entry: str, args: dict) -> Any:
        fn = self.globals[entry]
        return self._call_closure(fn, [], dict(args))

    # ------------------------------------------------------------------------------------------ statements
    def block(self, stmts: list, sc: _Scope):
        st = self._st
        for s in stmts:
            self._tick()
            h = st.get(type(s))
            if h is None:
                raise UnsupportedSyntax(f"line {getattr(s, 'lineno', 0)}: {type(s).__name__} is not supported")
            sig = h(s, sc)
            if sig is not None:
                return sig
        return None

    def _s_expr(self, node, sc):
        self.ev(node.value, sc)

    def _s_pass(self, node, sc):
        return None

    def _s_break(self, node, sc):
        return _BREAK

    def _s_continue(self, node, sc):
        return _CONTINUE

    def _s_return(self, node, sc):
        return _Ret(None if node.value is None else self.ev(node.value, sc))

    def _s_assign(self, node, sc):
        v = self.ev(node.value, sc)
        for tg in node.targets:
            self._assign(tg, v, sc)

    def _s_annassign(self, node, sc):
        if node.value is not None:
            self._assign(node.target, self.ev(node.value, sc), sc)

    def _s_augassign(self, node, sc):
        tg = node.target
        if type(tg) is ast.Name:
            cur = self._lookup(tg.id, sc)
            sc.vars[tg.id] = self._binop(node.op, cur, self.ev(node.value, sc), True)
        elif type(tg) is ast.Subscript:
            obj = self.ev(tg.value, sc)
            key = self.ev(tg.slice, sc)
            cur = self._getitem(obj, key)
            self._setitem(obj, key, self._binop(node.op, cur, self.ev(node.value, sc), True))
        else:
            raise UnsupportedSyntax(f"line {node.lineno}: augmented assignment to a {type(tg).__name__}")

    def _s_if(self, node, sc):
        return self.block(node.body if self.ev(node.test, sc) else node.orelse, sc)

    def _s_for(self, node, sc):
        for item in self._each(self.ev(node.iter, sc)):
            self._assign(node.target, item, sc)
            sig = self.block(node.body, sc)
            if sig is not None:
                if sig is _BREAK:
                    return None
                if sig is not _CONTINUE:
                    return sig
        return self.block(node.orelse, sc) if node.orelse else None

    def _s_while(self, node, sc):
        while self.ev(node.test, sc):
            self._tick()
            sig = self.block(node.body, sc)
            if sig is not None:
                if sig is _BREAK:
                    return None
                if sig is not _CONTINUE:
                    return sig
        return self.block(node.orelse, sc) if node.orelse else None

    def _s_try(self, node, sc):
        # InterpError (resource limits, refusals, validation) passes through untouched: no handler, no finally
        pending: SkillRaise | None = None
        sig = None
        try:
            sig = self.block(node.body, sc)
        except SkillRaise as sr:
            pending = sr
        if pending is not None:
            exc = pending.value
            try:
                for h in node.handlers:
                    if self._handler_matches(h, exc, sc):
                        pending = None
                        if h.name:
                            sc.vars[h.name] = exc
                        prev, self._handling = self._handling, exc
                        try:
                            sig = self.block(h.body, sc)
                        finally:
                            self._handling = prev
                            if h.name:
                                sc.vars.pop(h.name, None)
                        break
            except SkillRaise as sr:
                pending = sr
        elif node.orelse and sig is None:
            try:
                sig = self.block(node.orelse, sc)
            except SkillRaise as sr:
                pending = sr
        if node.finalbody:
            fsig = self.block(node.finalbody, sc)
            if fsig is not None:
                return fsig
        if pending is not None:
            raise pending
        return sig

    def _handler_matches(self, h, exc: ExcValue, sc) -> bool:
        if h.type is None:
            return True                                 # bare except: every SKILL-level exception, nothing else
        spec = self.ev(h.type, sc)
        types = spec if type(spec) is ITuple else (spec,)
        for t in types:
            if type(t) is not ExcType:
                raise self._err("TypeError", "catching anything but the skill runtime's exception types is not "
                                             "allowed")
            if exc.type.issub(t):
                return True
        return False

    def _s_raise(self, node, sc):
        if node.exc is None:
            if self._handling is None:
                raise self._err("RuntimeError", "No active exception to re-raise")
            raise SkillRaise(self._handling)
        v = self.ev(node.exc, sc)
        if type(v) is ExcType:
            v = ExcValue(v, ())
        if type(v) is not ExcValue:
            raise self._err("TypeError", "exceptions must be one of the skill runtime's exception types")
        raise SkillRaise(v)

    def _s_assert(self, node, sc):
        if not self.ev(node.test, sc):
            msg = () if node.msg is None else (self.ev(node.msg, sc),)
            raise SkillRaise(ExcValue(self.exc["AssertionError"], msg))

    def _s_def(self, node, sc):
        sc.vars[node.name] = self._closure(node, sc, node.name, False)

    def _s_delete(self, node, sc):
        for tg in node.targets:
            if type(tg) is ast.Name:
                if tg.id not in sc.vars:
                    raise self._err("NameError", f"name '{tg.id}' is not defined")
                del sc.vars[tg.id]
            elif type(tg) is ast.Subscript:
                obj = self.ev(tg.value, sc)
                key = self.ev(tg.slice, sc)
                if type(obj) not in (list, dict):
                    raise self._err("TypeError", f"'{_tname(obj)}' object does not support item deletion")
                if type(obj) is dict:
                    self._key(key)
                else:
                    self._work(8 * len(obj))            # the elements after it move
                try:
                    del obj[key]
                except _HOST_ERRORS as e:
                    raise self._conv(e) from None
            else:
                raise UnsupportedSyntax(f"line {node.lineno}: del of a {type(tg).__name__}")

    def _closure(self, node, sc, name: str, is_lambda: bool, lazy: bool = False) -> Closure:
        hit = self._locals_cache.get(id(node))
        if hit is None:                                 # the node is kept with its entry: its id is never reused
            hit = self._locals_cache[id(node)] = (node, _locals_of(node))
        loc = hit[1]
        c = Closure(name, node, sc, None, None, loc, is_lambda)
        self._alloc(200 + 16 * len(sc.vars))                            # the closure and the scope it keeps alive
        if not lazy:
            self._defaults(c)
        return c

    def _defaults(self, c: Closure) -> None:
        a = c.node.args
        defaults = [self.ev(d, c.scope) for d in a.defaults]
        kw_defaults = [None if d is None else (self.ev(d, c.scope),) for d in a.kw_defaults]
        self._alloc(16 * (len(defaults) + len(kw_defaults)))
        c.defaults, c.kw_defaults = defaults, kw_defaults

    # ------------------------------------------------------------------------------------------ assignment
    def _assign(self, tg, v, sc) -> None:
        t = type(tg)
        if t is ast.Name:
            sc.vars[tg.id] = v
        elif t is ast.Subscript:
            self._setitem(self.ev(tg.value, sc), self.ev(tg.slice, sc), v)
        elif t is ast.Tuple or t is ast.List:
            items = self._mat(v) if type(v) is not str else list(v)
            elts = tg.elts
            star = next((i for i, e in enumerate(elts) if type(e) is ast.Starred), None)
            if star is None:
                if len(items) != len(elts):
                    raise self._err("ValueError", f"cannot unpack {len(items)} value(s) into {len(elts)} target(s)")
                for e, x in zip(elts, items):
                    self._assign(e, x, sc)
            else:
                after = len(elts) - star - 1
                if len(items) < len(elts) - 1:
                    raise self._err("ValueError", f"not enough values to unpack (expected at least "
                                                  f"{len(elts) - 1}, got {len(items)})")
                for e, x in zip(elts[:star], items[:star]):
                    self._assign(e, x, sc)
                self._assign(elts[star].value, items[star:len(items) - after], sc)
                for e, x in zip(elts[star + 1:], items[len(items) - after:]):
                    self._assign(e, x, sc)
        else:
            raise UnsupportedSyntax(f"line {getattr(tg, 'lineno', 0)}: assignment to a {t.__name__}")

    def _setitem(self, obj, key, v) -> None:
        t = type(obj)
        try:
            if t is dict:
                self._key(key)
                if key not in obj:
                    self._grow(obj)
                obj[key] = v
            elif t is list:
                if type(key) is slice:
                    items = self._mat(v)
                    self._work(8 * len(obj))            # the elements after it move
                    obj[key] = items
                    if len(obj) > self.max_coll:
                        del obj[self.max_coll:]
                        raise SizeExceeded(f"list would exceed the limit of {self.max_coll} elements")
                else:
                    obj[key] = v
            else:
                raise self._err("TypeError", f"'{_tname(obj)}' object does not support item assignment")
        except _HOST_ERRORS as e:
            raise self._conv(e) from None

    def _getitem(self, obj, key):
        t = type(obj)
        try:
            if t is dict:
                self._key(key)
                return obj[key]
            if t is list or t is ITuple or t is str:
                r = obj[key]
                return self._out(r) if type(key) is slice else r
        except _HOST_ERRORS as e:
            raise self._conv(e) from None
        raise self._err("TypeError", f"'{_tname(obj)}' object is not subscriptable")

    def _lookup(self, name: str, sc: _Scope | None):
        v = self.builtins.get(name, _MISSING)           # audit INT-2: runtime names resolve to the runtime FIRST,
        if v is not _MISSING:                           # whatever the scopes hold (load refuses to bind them)
            return v
        s = sc
        while s is not None:
            v = s.vars.get(name, _MISSING)
            if v is not _MISSING:
                return v
            if name in s.locals:
                raise self._err("UnboundLocalError", f"local variable '{name}' is read before it is assigned")
            s = s.parent
        v = self.globals.get(name, _MISSING)
        if v is not _MISSING:
            return v
        raise self._err("NameError", f"name '{name}' is not defined in the skill runtime")

    # ------------------------------------------------------------------------------------------ expressions
    def ev(self, node, sc):
        self._tick()
        h = self._ev.get(type(node))
        if h is None:
            raise UnsupportedSyntax(f"line {getattr(node, 'lineno', 0)}: {type(node).__name__} is not supported")
        return h(node, sc)

    def _e_constant(self, node, sc):
        v = node.value
        if type(v) not in _SCALARS:
            raise UnsupportedSyntax(f"line {node.lineno}: a {type(v).__name__} literal is not supported")
        return v

    def _e_name(self, node, sc):
        return self._lookup(node.id, sc)

    def _e_attribute(self, node, sc):
        raise UnsupportedSyntax(f"line {node.lineno}: attribute access .{node.attr} is not supported (only method "
                                "calls)")

    def _e_ifexp(self, node, sc):
        return self.ev(node.body if self.ev(node.test, sc) else node.orelse, sc)

    def _e_boolop(self, node, sc):
        is_and = type(node.op) is ast.And
        v = None
        for x in node.values:
            v = self.ev(x, sc)
            if bool(v) is not is_and:
                return v
        return v

    def _e_unary(self, node, sc):
        v = self.ev(node.operand, sc)
        if type(node.op) is ast.Not:
            return not v
        if type(v) is int and not -_SMALL_INT < v < _SMALL_INT:
            self._work(OP_COST[type(node.op)][0]((v,)))
        try:
            return self._out(_UNARY[type(node.op)](v))
        except _HOST_ERRORS as e:
            raise self._conv(e) from None

    def _e_binop(self, node, sc):
        return self._binop(node.op, self.ev(node.left, sc), self.ev(node.right, sc), False)

    def _binop(self, op, a, b, inplace: bool):
        opt = type(op)
        ta, tb = type(a), type(b)
        ints = (ta is int or ta is bool) and (tb is int or tb is bool)
        if opt is ast.Mult:
            if ints:
                if a.bit_length() + b.bit_length() > self.max_bits:
                    raise IntTooLarge(f"integer product would exceed the limit of {self.max_bits} bits")
            else:
                seq, n = (a, b) if (tb is int or tb is bool) else ((b, a) if (ta is int or ta is bool) else (None, 0))
                if seq is not None and type(seq) in (str, list, ITuple):
                    cap = self.max_str if type(seq) is str else self.max_coll
                    if n > 0 and len(seq) * n > cap:
                        raise SizeExceeded(f"repeating a {type(seq).__name__} of {len(seq)} element(s) {n} times "
                                           f"exceeds the limit of {cap}")
        elif opt is ast.Pow:
            if ints and b > 0 and abs(a) > 1 and a.bit_length() * b > self.max_bits:
                raise IntTooLarge(f"integer power would exceed the limit of {self.max_bits} bits")
        elif opt is ast.LShift:
            if ints and a and b > self.max_bits:
                raise IntTooLarge(f"integer shift would exceed the limit of {self.max_bits} bits")
        elif opt is ast.Add:
            if ta is tb and (ta is str or ta is list or ta is ITuple):
                cap = self.max_str if ta is str else self.max_coll
                if len(a) + len(b) > cap:
                    raise SizeExceeded(f"{ta.__name__} concatenation exceeds the limit of {cap}")
        elif opt is ast.Mod and ta is str:
            return self._percent(a, b)
        fn = (_IBIN if inplace else _BIN).get(opt)
        if fn is None:
            raise UnsupportedSyntax(f"operator {opt.__name__} is not supported")
        if not (ints and -_SMALL_INT < a < _SMALL_INT and -_SMALL_INT < b < _SMALL_INT):
            if ta is float and tb is float:
                pass
            elif (ta in _BOXED or tb in _BOXED) and not (inplace and ta is list and opt is ast.Add):
                return self._boxed_binop(opt, a, b, inplace)    # tuples and sets: never a host operator
            elif ta is dict and opt is ast.BitOr and tb is not dict:
                if not inplace:
                    raise self._err("TypeError", f"unsupported operand type(s) for |: 'dict' and '{_tname(b)}'")
                try:                                    # d |= pairs: the checked dict.update (audit INT2-1b)
                    _d_update(self, a, b)
                except _HOST_ERRORS as e:
                    raise self._conv(e) from None
                return a
            elif inplace and ta is list and opt is ast.Add:
                self._work(_sz(b))                      # extends in place: only the new elements are copied
            else:
                self._work(OP_COST[opt][0]((a, b)))
        if inplace and ta is list and opt is ast.Add:
            b = self._mat(b) if type(b) is not list else b      # host list.__iadd__ never sees a lazy iterator
            if len(a) + len(b) > self.max_coll:
                raise SizeExceeded(f"list would exceed the limit of {self.max_coll} elements")
        try:
            return self._out(fn(a, b))
        except _HOST_ERRORS as e:
            raise self._conv(e) from None

    def _boxed_binop(self, opt, a, b, inplace: bool):
        """Operators on the interpreter's own containers (ITuple: + and *; ISet / IFrozen: | & - ^). The result
        is built by ``_tup`` / ``_setd`` (caps, allocation, recorded depth); sets keep the insertion order of the
        left operand, then of the right one."""
        ta, tb = type(a), type(b)
        try:
            if ta is ITuple and tb is ITuple and opt is ast.Add:
                return self._tup(a.t + b.t)
            if opt is ast.Mult and (ta is ITuple or tb is ITuple):
                seq, n = (a, b) if ta is ITuple else (b, a)
                if type(n) is int or type(n) is bool:
                    return self._tup(seq.t * n)         # the size was bounded by _binop before
            if ta in _SETS and tb in _SETS and opt in _SET_OPS:
                x, y = a.d, b.d
                self._work((len(x) + len(y)) * PY_STEP)
                if opt is ast.BitOr:
                    d = dict(x)
                    d.update(y)
                elif opt is ast.BitAnd:
                    d = {k: None for k in x if k in y}
                elif opt is ast.Sub:
                    d = {k: None for k in x if k not in y}
                else:
                    d = {k: None for k in x if k not in y}
                    d.update({k: None for k in y if k not in x})
                if inplace and ta is ISet:
                    if len(d) > len(x):
                        self._grow(a, len(d) - len(x))
                    a.d = d
                    return a
                return self._setd(d, ta is IFrozen)
        except _HOST_ERRORS as e:
            raise self._conv(e) from None
        sym = _OP_SYMBOL.get(opt, opt.__name__)
        raise self._err("TypeError", f"unsupported operand type(s) for {sym}: '{_tname(a)}' and '{_tname(b)}'")

    def _percent(self, fmt: str, arg):
        self._work(len(fmt) << 8)                       # the format itself is scanned twice by the host
        if len(fmt) >= 1024:
            self._check_deadline()
        rest = _PERCENT_RE.sub("", fmt)
        if "%" in rest:
            raise self._err("ValueError", "unsupported %-format (only %s %d %r %i %f %g %e %x with small widths; "
                                          "use an f-string)")
        self._measure(arg, True)
        # audit INT-4: the size of the result is bounded BEFORE the host formats anything
        bound = len(fmt)
        vals = arg.t if type(arg) is ITuple else (arg,)
        i = 0
        for m in _PERCENT_RE.finditer(fmt):
            key, width, prec, conv = m.groups()
            if conv == "%":
                continue
            if key is not None:
                x = arg.get(key, _MISSING) if type(arg) is dict else _MISSING
            else:
                x = vals[i] if i < len(vals) else _MISSING
                i += 1
            if x is _MISSING:
                continue                                # the host raises the TypeError / KeyError
            tx = type(x)
            if tx is int or tx is bool:
                n = (x.bit_length() * 309 >> 10) + 4
            elif tx is float:
                n = 336
            elif conv not in "sr":
                n = 0                                   # a number conversion of a non-number: the host raises
            elif tx is str and conv == "s":
                n = len(x)
            else:
                n = len(self.srepr(x) if conv == "r" or tx is str else self.sstr(x))
            if prec:
                n = min(n, int(prec)) if conv in "sr" else n + int(prec)
            bound += max(n, int(width or 0))
        if bound > self.max_str:
            raise SizeExceeded(f"%-format result of up to {bound} characters exceeds the limit of {self.max_str}")
        try:
            return self._out(fmt % (arg.t if type(arg) is ITuple else arg))
        except _HOST_ERRORS as e:
            raise self._conv(e) from None

    def _e_compare(self, node, sc):
        left = self.ev(node.left, sc)
        for op, rn in zip(node.ops, node.comparators):
            right = self.ev(rn, sc)
            ot = type(op)
            try:
                if ot is ast.Is:
                    r = left is right
                elif ot is ast.IsNot:
                    r = left is not right
                elif ot is ast.In or ot is ast.NotIn:
                    r = self._contains(right, left)
                    if ot is ast.NotIn:
                        r = not r
                else:
                    self._cmp_guard(left, right)
                    r = bool(_CMP[ot](left, right))
            except _HOST_ERRORS as e:
                raise self._conv(e) from None
            self._after()
            if not r:
                return False
            left = right
        return True

    def _contains(self, container, x) -> bool:
        t = type(container)
        self._big(container)
        if t is dict or t in _SETS:
            self._key(x)
            self._work(_w_key((container, x)))
            return x in container
        if t is list or t is ITuple:
            self._scan(container, x)
            return x in container
        if t is str:
            if type(x) is not str:
                raise self._err("TypeError", f"'in <string>' requires string as left operand, not {_tname(x)}")
            self._work(len(container) * min(max(len(x), 1), 128))
            return x in container
        if t is LazyIter:
            for item in self._each(container):
                self._cmp_guard(item, x)
                if item is x or item == x:
                    return True
            return False
        raise self._err("TypeError", f"argument of type '{_tname(container)}' is not iterable")

    def _e_slice(self, node, sc):
        parts = [None if n is None else self.ev(n, sc) for n in (node.lower, node.upper, node.step)]
        for x in parts:                                 # a slice never carries anything but ints (audit INT-5)
            if x is not None and type(x) is not int and type(x) is not bool:
                raise self._err("TypeError", "slice indices must be integers or None")
        return slice(*parts)

    def _e_subscript(self, node, sc):
        return self._getitem(self.ev(node.value, sc), self.ev(node.slice, sc))

    def _seq(self, elts, sc) -> list:
        out: list = []
        for e in elts:
            if type(e) is ast.Starred:
                out.extend(self._mat(self.ev(e.value, sc)))
            else:
                out.append(self.ev(e, sc))
            if len(out) > self.max_coll:
                raise SizeExceeded(f"collection literal exceeds the limit of {self.max_coll} elements")
        return out

    def _e_list(self, node, sc):
        return self._out(self._seq(node.elts, sc))

    def _e_tuple(self, node, sc):
        return self._tup(self._seq(node.elts, sc))

    def _e_set(self, node, sc):
        items = self._seq(node.elts, sc)
        try:
            return self._set(items)
        except _HOST_ERRORS as e:
            raise self._conv(e) from None

    def _e_dict(self, node, sc):
        out: dict = {}
        try:
            for k, v in zip(node.keys, node.values):
                if k is None:                           # {**other}
                    other = self.ev(v, sc)
                    if type(other) is not dict:
                        raise self._err("TypeError", f"'{_tname(other)}' object is not a mapping")
                    out.update(other)
                else:
                    key = self.ev(k, sc)
                    self._key(key)
                    out[key] = self.ev(v, sc)
                if len(out) > self.max_coll:
                    raise SizeExceeded(f"dict literal exceeds the limit of {self.max_coll} elements")
        except _HOST_ERRORS as e:
            raise self._conv(e) from None
        return self._out(out)

    # comprehensions: one host generator runs the nested for / if clauses and yields once per innermost iteration
    def _comp(self, gens, i, sc):
        g = gens[i]
        for item in self._each(self.ev(g.iter, sc)):
            self._assign(g.target, item, sc)
            ok = True
            for cond in g.ifs:
                if not self.ev(cond, sc):
                    ok = False
                    break
            if ok:
                if i + 1 < len(gens):
                    yield from self._comp(gens, i + 1, sc)
                else:
                    yield None

    def _e_listcomp(self, node, sc):
        csc = _Scope({}, sc, frozenset())
        out: list = []
        for _ in self._comp(node.generators, 0, csc):
            if len(out) >= self.max_coll:
                raise SizeExceeded(f"list comprehension exceeds the limit of {self.max_coll} elements")
            out.append(self.ev(node.elt, csc))
        return self._out(out)

    def _e_setcomp(self, node, sc):
        csc = _Scope({}, sc, frozenset())
        out: dict = {}
        try:
            for _ in self._comp(node.generators, 0, csc):
                if len(out) >= self.max_coll:
                    raise SizeExceeded(f"set comprehension exceeds the limit of {self.max_coll} elements")
                x = self.ev(node.elt, csc)
                self._key(x)
                out[x] = None
        except _HOST_ERRORS as e:
            raise self._conv(e) from None
        return self._setd(out)

    def _e_dictcomp(self, node, sc):
        csc = _Scope({}, sc, frozenset())
        out: dict = {}
        try:
            for _ in self._comp(node.generators, 0, csc):
                if len(out) >= self.max_coll:
                    raise SizeExceeded(f"dict comprehension exceeds the limit of {self.max_coll} elements")
                k = self.ev(node.key, csc)
                self._key(k)
                out[k] = self.ev(node.value, csc)
        except _HOST_ERRORS as e:
            raise self._conv(e) from None
        return self._out(out)

    def _e_genexp(self, node, sc):
        csc = _Scope({}, sc, frozenset())

        def gen():
            for _ in self._comp(node.generators, 0, csc):
                yield self.ev(node.elt, csc)
        return LazyIter(gen(), self, 1024)

    def _e_lambda(self, node, sc):
        return self._closure(node, sc, "<lambda>", True)

    def _e_joined(self, node, sc):
        parts: list[str] = []
        total = 0
        for p in node.values:
            s = p.value if type(p) is ast.Constant else self._e_formatted(p, sc)
            if type(s) is not str:
                raise UnsupportedSyntax(f"line {node.lineno}: unsupported f-string part")
            total += len(s)
            if total > self.max_str:
                raise SizeExceeded(f"f-string result exceeds the limit of {self.max_str} characters")
            parts.append(s)
        return self._out("".join(parts))

    def _e_formatted(self, node, sc):
        v = self.ev(node.value, sc)
        conv = node.conversion
        if conv == 115:
            v = self.sstr(v)
        elif conv == 114:
            v = self.srepr(v)
        elif conv == 97:
            v = self._out(self.srepr(v).encode("ascii", "backslashreplace").decode("ascii"))
        spec = ""
        if node.format_spec is not None:
            spec = self.ev(node.format_spec, sc)
        if spec == "":
            return self.sstr(v)
        if type(spec) is not str or not _FORMAT_SPEC_RE.match(spec):
            raise self._err("ValueError", f"unsupported format spec {str(spec)[:40]!r} (fill/align, sign, width "
                                          "<= 9999, ',', .precision and a type letter are supported)")
        if type(v) not in (int, float, str, bool):
            raise self._err("TypeError", f"a format spec is only supported for int, float and str values, not "
                                         f"{_tname(v)}")
        try:
            return self._out(format(v, spec))
        except _HOST_ERRORS as e:
            raise self._conv(e) from None

    # ------------------------------------------------------------------------------------------ calls
    def _args(self, node, sc) -> tuple[list, dict]:
        args: list = []
        for a in node.args:
            if type(a) is ast.Starred:
                args.extend(self._mat(self.ev(a.value, sc)))
            else:
                args.append(self.ev(a, sc))
        kwargs: dict = {}
        for kw in node.keywords:
            v = self.ev(kw.value, sc)
            if kw.arg is None:
                if type(v) is not dict:
                    raise self._err("TypeError", f"argument after ** must be a dict, not {_tname(v)}")
                self._alloc(_SLOT[dict] * len(v))       # the keyword dict the host builds (and **kwargs keeps)
                self._work(len(v) << 8)
                for k, x in v.items():
                    if type(k) is not str:
                        raise self._err("TypeError", "keywords must be strings")
                    if k in kwargs:
                        raise self._err("TypeError", f"got multiple values for keyword argument '{k}'")
                    kwargs[k] = x
            else:
                if kw.arg in kwargs:
                    raise self._err("TypeError", f"got multiple values for keyword argument '{kw.arg}'")
                kwargs[kw.arg] = v
        return args, kwargs

    def _e_call(self, node, sc):
        f = node.func
        if type(f) is ast.Attribute:
            obj = self.ev(f.value, sc)
            args, kwargs = self._args(node, sc)
            return self._method(obj, f.attr, args, kwargs)
        fn = self.ev(f, sc)
        args, kwargs = self._args(node, sc)
        return self.call_value(fn, args, kwargs)

    def call_value(self, fn, args: list, kwargs: dict):
        t = type(fn)
        if t is Closure:
            return self._call_closure(fn, args, kwargs)
        if t is BuiltinFn:
            # the cost model of the builtin (BUILTIN_COST): work before, the result's allocation after
            a0 = self.alloc_left
            w = fn.work
            try:
                if type(w) is not str:
                    self._work(w(args))
                r = fn.fn(*args, **kwargs)
                if fn.fresh and not (len(args) == 1 and r is args[0]):     # str(s) / int(i): the same object
                    r = self._fresh(r, a0)
            except _HOST_ERRORS as e:
                raise self._conv(e) from None
            self._after()
            return r
        if t is ExcType:
            if kwargs:
                raise self._err("TypeError", f"{fn.name}() takes no keyword arguments")
            self._alloc(104 + 8 * len(args))
            return ExcValue(fn, tuple(args))
        raise self._err("TypeError", f"'{_tname(fn)}' object is not callable")

    def _call_closure(self, c: Closure, args: list, kwargs: dict):
        if self.depth >= self.limits.max_depth:
            raise DepthExceeded(f"calls nested deeper than {self.limits.max_depth} levels")
        self.depth += 1
        try:
            sc = _Scope(self._bind(c, args, kwargs), c.scope, c.locals)
            if c.is_lambda:
                return self.ev(c.node.body, sc)
            sig = self.block(c.node.body, sc)
            return sig.value if type(sig) is _Ret else None
        except RecursionError:
            raise DepthExceeded("recursion too deep") from None
        finally:
            self.depth -= 1

    def _bind(self, c: Closure, args: list, kwargs: dict) -> dict:
        a = c.node.args
        if c.defaults is None:                          # a top-level skill function called for the first time
            self._defaults(c)
        pos = a.posonlyargs + a.args
        out: dict = {}
        if len(args) > len(pos) and a.vararg is None:
            raise self._err("TypeError", f"{c.name}() takes {len(pos)} positional argument(s) but {len(args)} "
                                         "were given")
        for p, v in zip(pos, args):
            out[p.arg] = v
        if a.vararg is not None:
            out[a.vararg.arg] = self._tup(args[len(pos):])
        posonly = {p.arg for p in a.posonlyargs}
        named = {p.arg for p in a.args + a.kwonlyargs}
        extra: dict = {}
        for k, v in kwargs.items():
            if k in named and k not in posonly:
                if k in out:
                    raise self._err("TypeError", f"{c.name}() got multiple values for argument '{k}'")
                out[k] = v
            elif a.kwarg is not None:
                extra[k] = v
            else:
                raise self._err("TypeError", f"{c.name}() got an unexpected keyword argument '{k}'")
        if a.kwarg is not None:
            out[a.kwarg.arg] = extra
        nd = len(c.defaults)
        for i, p in enumerate(pos):
            if p.arg not in out:
                j = i - (len(pos) - nd)
                if j < 0:
                    raise self._err("TypeError", f"{c.name}() missing required argument '{p.arg}'")
                out[p.arg] = c.defaults[j]
        for p, d in zip(a.kwonlyargs, c.kw_defaults):
            if p.arg not in out:
                if d is None:
                    raise self._err("TypeError", f"{c.name}() missing required keyword-only argument '{p.arg}'")
                out[p.arg] = d[0]
        return out

    # ------------------------------------------------------------------------------------------ methods
    def _method(self, obj, name: str, args: list, kwargs: dict):
        t = type(obj)
        allowed = METHODS.get(t)
        if allowed is None or name not in allowed:
            raise self._err("AttributeError", f"'{_tname(obj)}' object has no method '{name}' in the skill runtime")
        self._big(obj)
        a0 = self.alloc_left
        try:
            if t is str and name in _STR_SIMPLE:
                n = len(obj)
                m = extra = 0
                boxed = False
                for x in args:
                    m, extra = self._scalar_arg(x, n, m, extra)
                    boxed = boxed or type(x) is ITuple
                for x in kwargs.values():
                    m, extra = self._scalar_arg(x, n, m, extra)
                # the scan is paid before it runs (audit INT-3), whatever the size (INT2-4: small ones accumulate)
                self._work(n * (max(m, 1) if name in _STR_QUADRATIC else min(max(m, 1), 128)) + extra)
                if boxed:                               # startswith / endswith take a host tuple of str
                    args = [x.t if type(x) is ITuple else x for x in args]
                r = getattr(obj, name)(*args, **kwargs)
                if type(r) is list or type(r) is tuple:     # split / partition: one new str per element
                    self._alloc(48 * len(r) + (n if obj.isascii() else 4 * n))
                r = self._out(r)
            else:
                key = (t if t is not bool else int, name)
                if kwargs:                              # keywords never reach an implementation's own parameters
                    ok = _KW_METHODS.get(key, frozenset())
                    if ok is not None and not ok.issuperset(kwargs):
                        raise self._err("TypeError", f"{name}() got an unexpected keyword argument")
                w, fresh = METHOD_COST[key]             # the cost model of the method: work before, result after
                if type(w) is not str:
                    self._work(w([obj] + args))
                r = _METHOD_IMPL[key](self, obj, *args, **kwargs)
                if fresh:
                    r = self._fresh(r, a0)
        except _HOST_ERRORS as e:
            raise self._conv(e) from None
        self._after()
        return r

    def _scalar_arg(self, x, n: int, m: int, extra: int) -> tuple[int, int]:
        """Type check of one argument of a str method on a str of ``n`` characters -> (longest str argument,
        bytes compared for a tuple of prefixes / suffixes)."""
        t = type(x)
        if t is str:
            return (len(x) if len(x) > m else m), extra
        if t is int or t is NoneType or t is bool:
            return m, extra
        if t is ITuple and all(type(y) is str for y in x):
            return m, extra + 4 * min(sum(map(len, x)), n * len(x))
        raise self._err("TypeError", f"unsupported argument of type {_tname(x)} for a str method")

    def _sorted(self, items: list, key, reverse) -> list:
        if type(reverse) not in (bool, int):
            raise self._err("TypeError", "reverse must be a bool")
        keys = items if key is None else [self.call_value(key, [x], {}) for x in items]
        self._order_cost(keys, max(1, len(keys).bit_length()))
        self._alloc(8 * len(items))
        self.fuel -= len(items)
        if self.fuel < 0:
            raise FuelExhausted(f"fuel exhausted ({self.limits.fuel} evaluation steps)")
        order = sorted(range(len(items)), key=keys.__getitem__, reverse=bool(reverse))
        return [items[i] for i in order]

    def _order_cost(self, keys: list, passes: int) -> None:
        """Before the host orders ``keys`` (sort: about log2(n) passes; min / max: one): every pass can compare
        every key with another one byte by byte."""
        chars = 0
        plain = True
        for k in keys:
            t = type(k)
            if t is str:
                chars += len(k)
            elif t not in _SCALARS:
                plain = False
                break
        if plain:
            self._work(4 * chars * passes)
        else:
            self._work((self._measure(keys)[0] << 7) * passes)

    def _hashables(self, it) -> list:
        xs = self._mat(it)
        for x in xs:
            self._key(x)
        return xs

    # ------------------------------------------------------------------------------------------ plain JSON
    def plain_json(self, v, what: str, hard: bool):
        """Deep-check that ``v`` is JSON-plain (None, bool, int, float, str, list, tuple, dict with scalar keys)
        and return a detached copy (a JSON round trip: nothing the skill holds aliases what leaves the
        interpreter). ``hard``: a violation is a NonPlainResult (not catchable); else a skill TypeError."""
        self._measure(v, True)
        stack = [v]
        while stack:
            x = stack.pop()
            t = type(x)
            if t in _SCALARS:
                continue
            if t is list or t is ITuple:
                stack.extend(x)
            elif t is dict:
                for k, val in x.items():
                    if type(k) not in _SCALARS:
                        stack.append(k)
                    stack.append(val)
            else:
                msg = f"{what} must be plain JSON data (None, bool, int, float, str, list, dict); got a {_tname(x)}"
                if hard:
                    raise NonPlainResult(msg)
                raise self._err("TypeError", msg)
        try:
            # what leaves must be strict JSON: inf / nan are refused, not sent on as Infinity / NaN -- in a result
            # (audit INT-12) and in the arguments of call() alike (audit INT2-6a)
            text = json.dumps(v, allow_nan=False, default=_json_default)
            if len(text) > self.limits.max_wire:        # the same limit under interp and interp-proc (audit INT-9)
                raise SizeExceeded(f"{what}: {len(text)} bytes of JSON exceed the limit of {self.limits.max_wire}")
            out = json.loads(text)
            if "\\ud" in text:                          # a \udXXX escape: maybe a lone surrogate (audit INT2-6b)
                try:
                    json.dumps(out, ensure_ascii=False).encode("utf-8")
                except UnicodeEncodeError:
                    raise ValueError("a string holds a lone surrogate code point (not encodable as UTF-8)") \
                        from None
            return out
        except RecursionError:
            raise DepthExceeded(f"{what} is nested too deeply") from None
        except (TypeError, ValueError) as e:
            if hard:
                raise NonPlainResult(f"{what} is not JSON-serialisable: {e}") from None
            raise self._err("TypeError", f"{what} is not JSON-serialisable: {e}") from None

    # ------------------------------------------------------------------------------------------ builtins
    def _make_builtins(self) -> dict[str, Any]:
        I = self                                                         # noqa: E741
        exc = self.exc

        def b_call(*a, **kw):
            if len(a) != 1:
                raise TypeError("call() takes exactly one positional argument: the action name")
            I._check_deadline()
            wire = I.plain_json({"action": a[0], "args": kw}, "the arguments of call()", False)
            c0 = _cpu_now()
            try:
                reply = I.handle(wire["action"], wire["args"])
            except RecursionError:
                raise DepthExceeded(f"{a[0]}: the host stack was exhausted under the broker") from None
            except BaseException as e:                                   # noqa: BLE001 -- the caller's exception
                raise _BrokerRaised(e) from None
            finally:
                I._cpu0 += _cpu_now() - c0                               # the broker's CPU time is not the skill's
            try:
                reply = json.loads(json.dumps(reply, default=str))       # detached, plain (as over the pipe)
            except (TypeError, ValueError, RecursionError) as e:
                raise ActionRefusedAbort(f"{a[0]}: unusable broker reply ({type(e).__name__})") from None
            if not isinstance(reply, dict):
                raise ActionRefusedAbort(f"{a[0]}: unusable broker reply")
            if "refused" in reply:
                raise ActionRefusedAbort(f"{a[0]}: {reply['refused']}")
            if not reply.get("ok"):
                raise I._err("ToolError", f"{a[0]} failed: {str(reply.get('obs'))[:400]}")
            return I._admit(_maybe_json(reply.get("obs")))         # the caps of any value (audit INT-6)

        def b_require(cond, msg="precondition failed"):
            if not cond:
                raise SkillRaise(ExcValue(exc["PreconditionFailed"], (msg,)))

        def b_check(cond, msg="postcondition failed"):
            if not cond:
                try:
                    text = _utf8(I.sstr(msg)[:500])
                except ResourceError:
                    text = "postcondition failed"
                I.check_failures.append(text)                            # recorded BEFORE the raise: not swallowable
                if I.on_check_failed is not None:
                    I.on_check_failed(text)
                raise SkillRaise(ExcValue(exc["PostconditionFailed"], (msg,)))

        def b_json_loads(s):
            if type(s) is not str:
                raise TypeError(f"json_loads() needs a str, not {_tname(s)}")
            return I._admit(json.loads(s))                          # the caps of any value (audit INT-6)

        def b_json_dumps(obj, indent=None, sort_keys=False):
            if indent is not None and (type(indent) is not int or not 0 <= indent <= 8):
                raise TypeError("json_dumps() indent must be None or an int between 0 and 8")
            units, deepest = I._measure(obj, True)
            if indent and units * (1 + indent * deepest) > 4 * I.max_str:
                raise SizeExceeded("json_dumps() output would exceed the size limit")
            return I._out(json.dumps(obj, indent=indent, sort_keys=bool(sort_keys), ensure_ascii=False,
                                     default=_json_default))

        def b_str(*a):
            if len(a) > 1:
                raise TypeError("str() takes at most 1 argument in the skill runtime")
            return I.sstr(a[0]) if a else ""

        def b_int(*a):
            if not a:
                return 0
            x = a[0]
            if type(x) not in (str, int, float, bool) or len(a) > 2 or (len(a) == 2 and type(a[1]) is not int):
                raise TypeError(f"int() argument must be a string or a number, not '{_tname(x)}'")
            if len(a) == 2 and type(x) is not str:
                raise TypeError("int() can't convert non-string with explicit base")
            return I._out(int(*a))

        def b_float(*a):
            if not a:
                return 0.0
            if len(a) != 1 or type(a[0]) not in (str, int, float, bool):
                raise TypeError(f"float() argument must be a string or a number, not '{_tname(a[0])}'")
            return float(a[0])

        def b_bool(*a):
            if len(a) > 1:
                raise TypeError("bool() takes at most 1 argument")
            return bool(a[0]) if a else False

        def b_list(*a):
            if len(a) > 1:
                raise TypeError("list() takes at most 1 argument")
            return I._out(I._mat(a[0])) if a else []

        def b_tuple(*a):
            if len(a) > 1:
                raise TypeError("tuple() takes at most 1 argument")
            return I._tup(I._mat(a[0]) if a else ())

        def b_set(*a):
            if len(a) > 1:
                raise TypeError("set() takes at most 1 argument")
            return I._set(I._mat(a[0])) if a else I._setd({})

        def b_frozenset(*a):
            if len(a) > 1:
                raise TypeError("frozenset() takes at most 1 argument")
            return I._set(I._mat(a[0]), True) if a else I._setd({}, True)

        def b_dict(*a, **kw):
            if len(a) > 1:
                raise TypeError("dict() takes at most 1 positional argument")
            out: dict = {}
            if a:
                if type(a[0]) is dict:
                    out.update(a[0])
                else:
                    for pair in I._mat(a[0]):
                        if type(pair) not in (list, ITuple) or len(pair) != 2:
                            raise ValueError("dict() needs an iterable of (key, value) pairs")
                        I._key(pair[0])
                        out[pair[0]] = pair[1]
            out.update(kw)
            return I._out(out)

        def b_len(x):
            if type(x) is not str and type(x) not in _CONTAINERS:
                raise TypeError(f"object of type '{_tname(x)}' has no len()")
            return len(x)

        def b_range(*a):
            if not 1 <= len(a) <= 3 or any(type(x) not in (int, bool) for x in a):
                raise TypeError("range() needs 1 to 3 int arguments")
            r = range(*a)
            if len(r) > I.max_coll:
                raise SizeExceeded(f"range of {len(r)} elements exceeds the limit of {I.max_coll}")
            I._alloc(32 * len(r))                                    # one int object per element
            return I._out(list(r))

        def b_enumerate(it, start=0):
            if type(start) not in (int, bool):
                raise TypeError("enumerate() start must be an int")
            return LazyIter(enumerate(I._iter(it), start), I)

        def b_zip(*its):
            return LazyIter(zip(*[I._iter(x) for x in its]), I)

        def b_map(f, *its):
            if not its:
                raise TypeError("map() must have at least two arguments")
            iters = [I._iter(x) for x in its]

            def gen():
                for xs in zip(*iters):
                    yield I.call_value(f, list(xs), {})
            return LazyIter(gen(), I, 768)

        def b_filter(f, it):
            src = I._iter(it)

            def gen():
                for x in src:
                    if (x if f is None else I.call_value(f, [x], {})):
                        yield x
            return LazyIter(gen(), I, 768)

        def b_reversed(seq):
            if type(seq) not in (list, ITuple, str):
                raise TypeError(f"'{_tname(seq)}' object is not reversible")
            return LazyIter(reversed(seq.t if type(seq) is ITuple else seq), I)

        def b_iter(x):
            return x if type(x) is LazyIter else LazyIter(I._iter(x), I)

        def b_next(it, *default):
            if type(it) is not LazyIter:
                raise TypeError(f"'{_tname(it)}' object is not an iterator")
            if len(default) > 1:
                raise TypeError("next() takes at most 2 arguments")
            try:
                return next(it)
            except StopIteration:
                if default:
                    return default[0]
                raise SkillRaise(ExcValue(exc["StopIteration"], ())) from None

        def b_sorted(it, *, key=None, reverse=False):
            return I._out(I._sorted(I._mat(it), key, reverse))

        def _extreme(name, pick, a, key, default):
            if not a:
                raise TypeError(f"{name}() expects at least one argument")
            items = I._mat(a[0]) if len(a) == 1 else list(a)
            if not items:
                if default is _MISSING:
                    raise ValueError(f"{name}() arg is an empty sequence")
                return default
            keys = items if key is None else [I.call_value(key, [x], {}) for x in items]
            I._order_cost(keys, 1)
            return items[pick(range(len(items)), key=keys.__getitem__)]

        def b_min(*a, key=None, default=_MISSING):
            return _extreme("min", min, a, key, default)

        def b_max(*a, key=None, default=_MISSING):
            return _extreme("max", max, a, key, default)

        def b_sum(it, start=0):
            xs = I._mat(it)
            if type(start) not in (int, float, bool) or any(type(x) not in (int, float, bool) for x in xs):
                raise TypeError("sum() supports numbers only in the skill runtime")
            return I._out(sum(xs, start))

        def b_any(it):
            for x in I._each(it):
                if x:
                    return True
            return False

        def b_all(it):
            for x in I._each(it):
                if not x:
                    return False
            return True

        def _num(name, *xs):
            for x in xs:
                if type(x) not in (int, float, bool):
                    raise TypeError(f"{name}() needs numbers, not '{_tname(x)}'")

        def b_abs(x):
            _num("abs", x)
            return I._out(abs(x))                                    # a NEW number (audit INT2-3)

        def b_round(x, ndigits=None):
            _num("round", x)
            if ndigits is not None and (type(ndigits) not in (int, bool) or abs(ndigits) > 400):
                raise TypeError("round() ndigits must be an int between -400 and 400")
            return I._out(round(x, ndigits))

        def b_divmod(a, b):
            _num("divmod", a, b)
            q, r = divmod(a, b)
            return I._tup((I._out(q), I._out(r)))                    # two NEW numbers and their pair (INT2-3)

        def b_chr(i):
            if type(i) not in (int, bool):
                raise TypeError("chr() needs an int")
            return I._out(chr(i))

        def b_ord(c):
            if type(c) is not str:
                raise TypeError(f"ord() expected a string, but {_tname(c)} found")
            return ord(c)

        def b_isinstance(v, spec):
            todo = [spec]
            while todo:
                s = todo.pop()
                if type(s) is ITuple:
                    todo.extend(s)
                elif type(s) is BuiltinFn and s.pytypes:
                    if isinstance(v, s.pytypes):
                        return True
                elif type(s) is ExcType:
                    if type(v) is ExcValue and v.type.issub(s):
                        return True
                else:
                    raise TypeError("isinstance() arg 2 must be a type or a tuple of types of the skill runtime")
            return False

        out: dict[str, Any] = {}
        for nm, fn, types in (
                ("str", b_str, (str,)), ("int", b_int, (int,)), ("float", b_float, (float,)),
                ("bool", b_bool, (bool,)), ("list", b_list, (list,)), ("tuple", b_tuple, (ITuple,)),
                ("set", b_set, (ISet,)), ("frozenset", b_frozenset, (IFrozen,)), ("dict", b_dict, (dict,)),
                ("len", b_len, ()), ("range", b_range, ()), ("enumerate", b_enumerate, ()), ("zip", b_zip, ()),
                ("map", b_map, ()), ("filter", b_filter, ()), ("reversed", b_reversed, ()), ("iter", b_iter, ()),
                ("next", b_next, ()), ("sorted", b_sorted, ()), ("min", b_min, ()), ("max", b_max, ()),
                ("sum", b_sum, ()), ("any", b_any, ()), ("all", b_all, ()), ("abs", b_abs, ()),
                ("round", b_round, ()), ("divmod", b_divmod, ()), ("chr", b_chr, ()), ("ord", b_ord, ()),
                ("isinstance", b_isinstance, ()), ("call", b_call, ()), ("require", b_require, ()),
                ("check", b_check, ()), ("json_loads", b_json_loads, ()), ("json_dumps", b_json_dumps, ())):
            out[nm] = BuiltinFn(nm, fn, types)
        for nm in NAMEABLE_EXCEPTIONS:
            out[nm] = exc[nm]
        out["True"], out["False"], out["None"] = True, False, None
        return out


def _json_default(o):
    if type(o) is ITuple:
        return o.t
    raise TypeError(f"Object of type {_tname(o)} is not JSON serializable")


def _utf8(text: str) -> str:
    """Text that leaves the interpreter (an error message, a failed check) is always encodable (audit INT2-6b)."""
    return text if text.isascii() else text.encode("utf-8", "backslashreplace").decode("utf-8")


def _tname(v) -> str:
    t = type(v)
    if t is Closure or t is BuiltinFn:
        return "function"
    if t is ExcValue:
        return v.type.name
    if t is ExcType:
        return "type"
    if t is LazyIter:
        return "iterator"
    return t.__name__


# ----------------------------------------------------------------------------------------------- method bodies
def _width(I: Interpreter, w) -> None:
    if type(w) not in (int, bool):
        raise TypeError("width must be an int")
    if w > I.max_str:
        raise SizeExceeded(f"padding to {w} characters exceeds the limit of {I.max_str}")


def _fill(I: Interpreter, f) -> None:
    if f and (type(f[0]) is not str or len(f) > 1):
        raise TypeError("the fill character must be a str")


def _s_center(I, o, w, *f):
    _width(I, w); _fill(I, f)                                            # noqa: E702
    return I._out(o.center(w, *f))


def _s_ljust(I, o, w, *f):
    _width(I, w); _fill(I, f)                                            # noqa: E702
    return I._out(o.ljust(w, *f))


def _s_rjust(I, o, w, *f):
    _width(I, w); _fill(I, f)                                            # noqa: E702
    return I._out(o.rjust(w, *f))


def _s_zfill(I, o, w):
    _width(I, w)
    return I._out(o.zfill(w))


def _s_replace(I, o, old, new, /, count=-1):
    if type(old) is not str or type(new) is not str or type(count) not in (int, bool):
        raise TypeError("replace() needs (str, str[, int])")
    if len(o) >= 1024:
        I._work(len(o) * min(max(len(old), 1), 128))
    if len(new) > len(old):
        n = o.count(old)
        if count >= 0:
            n = min(n, count)
        if len(o) + n * (len(new) - len(old)) > I.max_str:
            raise SizeExceeded(f"replace() result exceeds the limit of {I.max_str} characters")
    return I._out(o.replace(old, new, count))


def _s_join(I, o, it):
    xs = I._mat(it)
    total = 0
    for x in xs:
        if type(x) is not str:
            raise TypeError(f"join() needs strings, found {_tname(x)}")
        total += len(x)
    if total + len(o) * max(0, len(xs) - 1) > I.max_str:
        raise SizeExceeded(f"join() result exceeds the limit of {I.max_str} characters")
    return I._out(o.join(xs))


def _l_append(I, o, x):
    I._grow(o)
    o.append(x)


def _l_extend(I, o, it):
    xs = I._mat(it)
    I._grow(o, len(xs))
    o.extend(xs)


def _l_insert(I, o, i, x):
    I._grow(o)
    o.insert(i, x)


def _l_pop(I, o, *i):
    return o.pop(*i)


def _l_remove(I, o, x):
    I._scan(o, x)
    o.remove(x)


def _l_index(I, o, x, *rest):
    I._scan(o, x)
    return o.index(x, *rest)


def _l_count(I, o, x):
    I._scan(o, x)
    return o.count(x)


def _l_sort(I, o, /, *, key=None, reverse=False):
    o[:] = I._sorted(list(o), key, reverse)


def _l_reverse(I, o):
    o.reverse()


def _copy(I, o):
    return I._out(o.copy())


def _clear(I, o):
    o.clear()


def _d_get(I, o, k, d=None):
    I._key(k)
    return o.get(k, d)


def _d_keys(I, o):
    return I._out(list(o))


def _d_values(I, o):
    return I._out(list(o.values()))


def _d_items(I, o):
    return I._out([I._tup(p) for p in o.items()])                        # one recorded pair per item (INT2-1a)


def _d_pop(I, o, k, *d):
    I._key(k)
    return o.pop(k, *d)


def _d_popitem(I, o):
    return I._tup(o.popitem())                                           # a recorded pair (audit INT2-1a)


def _d_setdefault(I, o, k, d=None):
    I._key(k)
    if k not in o:
        I._grow(o)
    return o.setdefault(k, d)


def _d_update(I, o, /, *a, **kw):
    new = I._all["dict"].fn(*a, **kw)
    if len(o) + len(new) > I.max_coll:
        raise SizeExceeded(f"dict would exceed the limit of {I.max_coll} elements")
    o.update(new)


def _t_count(I, o, x):
    I._scan(o, x)
    return o.t.count(x)


def _t_index(I, o, x, *rest):
    I._scan(o, x)
    return o.t.index(x, *rest)


# sets: the elements are the keys of ``o.d`` (insertion order; audit INT2-5a)
def _set_add(I, o, x):
    I._key(x)
    if x not in o.d:
        I._grow(o)
    o.d[x] = None


def _set_remove(I, o, x):
    I._key(x)
    del o.d[x]


def _set_discard(I, o, x):
    I._key(x)
    o.d.pop(x, None)


def _set_pop(I, o):
    if not o.d:
        raise KeyError("pop from an empty set")
    return o.d.popitem()[0]                                              # the element added last: deterministic


def _set_clear(I, o):
    o.d.clear()


def _set_copy(I, o):
    return I._setd(dict(o.d))


def _set_update(I, o, *its):
    for it in its:
        xs = I._hashables(it)
        new = dict.fromkeys(xs)
        grow = sum(1 for x in new if x not in o.d)
        if grow:
            I._grow(o, grow)
        o.d.update(new)


_SET_TESTS = {"issubset": "__le__", "issuperset": "__ge__", "isdisjoint": "isdisjoint"}


def _set_op(name):
    def op(I, o, *its):
        x = o.d
        if name in _SET_TESTS:
            if len(its) != 1:
                raise TypeError(f"{name}() takes exactly one argument")
            y = dict.fromkeys(I._hashables(its[0]))
            # the set-like protocol of dict key views; ``name`` is bound from the literal tuple below at import
            return bool(getattr(x.keys(), _SET_TESTS[name])(y.keys()))
        d = dict(x)
        I._alloc(_SLOT[ISet] * len(d))
        for it in its:
            y = dict.fromkeys(I._hashables(it))
            if name == "union":
                d.update(y)
            elif name == "intersection":
                d = {k: None for k in d if k in y}
            elif name == "difference":
                d = {k: None for k in d if k not in y}
            else:
                new = {k: None for k in d if k not in y}
                new.update({k: None for k in y if k not in d})
                d = new
            if len(d) > I.max_coll:
                raise SizeExceeded(f"set would exceed the limit of {I.max_coll} elements")
        return I._setd(d, type(o) is IFrozen)
    return op


_METHOD_IMPL: dict[tuple[type, str], Callable] = {
    (str, "center"): _s_center, (str, "ljust"): _s_ljust, (str, "rjust"): _s_rjust, (str, "zfill"): _s_zfill,
    (str, "replace"): _s_replace, (str, "join"): _s_join,
    (list, "append"): _l_append, (list, "extend"): _l_extend, (list, "insert"): _l_insert, (list, "pop"): _l_pop,
    (list, "remove"): _l_remove, (list, "index"): _l_index, (list, "count"): _l_count, (list, "sort"): _l_sort,
    (list, "reverse"): _l_reverse, (list, "copy"): _copy, (list, "clear"): _clear,
    (dict, "get"): _d_get, (dict, "keys"): _d_keys, (dict, "values"): _d_values, (dict, "items"): _d_items,
    (dict, "pop"): _d_pop, (dict, "popitem"): _d_popitem, (dict, "setdefault"): _d_setdefault,
    (dict, "update"): _d_update, (dict, "copy"): _copy, (dict, "clear"): _clear,
    (ISet, "add"): _set_add, (ISet, "remove"): _set_remove, (ISet, "discard"): _set_discard,
    (ISet, "pop"): _set_pop, (ISet, "clear"): _set_clear, (ISet, "copy"): _set_copy, (ISet, "update"): _set_update,
    (ITuple, "count"): _t_count, (ITuple, "index"): _t_index,
    (float, "is_integer"): lambda I, o: o.is_integer(),
    (int, "bit_length"): lambda I, o: o.bit_length(),
}
for _t in (ISet, IFrozen):
    for _n in ("union", "intersection", "difference", "symmetric_difference", "issubset", "issuperset",
               "isdisjoint"):
        _METHOD_IMPL[(_t, _n)] = _set_op(_n)
_METHOD_IMPL[(IFrozen, "copy")] = lambda I, o: o


def _check_cost_models(builtins: dict | None = None) -> None:
    """Audit INT2-3 / INT2-4: every dispatch entry -- builtin, method, operator -- has an explicit cost model, and
    every method has an implementation. Run at import: a future addition without one cannot be loaded."""
    missing: list[str] = []
    for t, names in METHODS.items():
        for n in names:
            key = (t if t is not bool else int, n)
            if key not in METHOD_COST:
                missing.append(f"method {t.__name__}.{n}: no cost model")
            if not (t is str and n in _STR_SIMPLE) and key not in _METHOD_IMPL:
                missing.append(f"method {t.__name__}.{n}: no implementation")
    for (t, n) in _METHOD_IMPL:
        if (t, n) not in METHOD_COST:
            missing.append(f"method {t.__name__}.{n}: no cost model")
        if n not in METHODS.get(t, ()):
            missing.append(f"method {t.__name__}.{n}: implemented but not in METHODS")
    for op in (*_BIN, *_IBIN, *_CMP, *_UNARY, ast.In, ast.NotIn, ast.Is, ast.IsNot, ast.Not, ast.And, ast.Or):
        if op not in OP_COST:
            missing.append(f"operator {op.__name__}: no cost model")
    for nm, v in (builtins or {}).items():
        if type(v) is BuiltinFn and (nm not in BUILTIN_COST or (v.work, v.fresh) != BUILTIN_COST[nm]):
            missing.append(f"builtin {nm}: no cost model")
    for table in (BUILTIN_COST, METHOD_COST, OP_COST):
        for key, model in table.items():
            if not (type(model) is tuple and len(model) == 2 and type(model[1]) is bool
                    and (model[0] in (O1, INSIDE) if type(model[0]) is str else callable(model[0]))):
                missing.append(f"{key}: malformed cost model {model!r}")
    assert not missing, "interp.py: dispatch entries without a cost model: " + "; ".join(missing)


_probe = Interpreter(lambda a, k: {"refused": "no broker"})
_check_cost_models(_probe._all)
IMPLEMENTED_NAMES = frozenset(_probe._all)
del _probe
# audit INT-2: every name of the runtime is reserved -- never bound by skill code, never the name of a skill
RESERVED_NAMES = IMPLEMENTED_NAMES


# ----------------------------------------------------------------------------------------------- one run
FRAMES_PER_CALL = 16            # host frames one nested skill-level call can take (measured: up to 14)
FRAMES_FOR_BROKER = 300         # left for the broker / environment under the deepest skill call


def _reserve_stack(max_depth: int) -> None:
    """Make sure ``max_depth`` nested skill calls fit under the host recursion limit from where we are now, with
    room left for the broker, so that the interpreter's own depth limit (DepthExceeded) is what fires -- not a
    RecursionError inside the environment. The limit is only ever raised, by a bounded amount, never restored
    (lowering it under a concurrent run would fail that run)."""
    f, here = sys._getframe(), 0
    while f is not None:
        here += 1
        f = f.f_back
    need = here + max_depth * FRAMES_PER_CALL + FRAMES_FOR_BROKER
    if need > sys.getrecursionlimit():
        sys.setrecursionlimit(need)


def run_interp(sources: dict[str, str], entry: str, args: dict, handle: Callable[[Any, Any], dict], *,
               names: Iterable[str] | None = None, limits: InterpLimits | None = None,
               on_check_failed: Callable[[str], None] | None = None) -> dict:
    """Run ``entry`` of ``sources`` with JSON ``args``; every ``call`` goes to ``handle(action, args) -> reply``
    (``{"ok", "obs"}`` or ``{"refused": reason}``). Returns ``{"ok", "result", "error_type", "error",
    "check_failed": [...], "timed_out", "fuel_used"}``. Never raises for anything the skill does; an exception
    raised by ``handle`` itself (the broker / environment) propagates unchanged, as it does for the other backend."""
    lim = limits or InterpLimits()
    it = Interpreter(handle, names=names, limits=lim, on_check_failed=on_check_failed)
    _reserve_stack(int(lim.max_depth))

    def done(ok, result=None, error_type="", error=""):
        return {"ok": ok, "result": result, "error_type": error_type, "error": _utf8(str(error)[:500]),
                "check_failed": list(it.check_failures),
                "timed_out": error_type in ("DeadlineExceeded", "Timeout"),
                "fuel_used": int(lim.fuel) - max(it.fuel, 0)}

    if entry not in sources:
        return done(False, None, "SkillValidationError", f"skill {entry!r} not in the sources")
    try:
        try:
            # audit INT2-2: loading is inside the guard too (it evaluates nothing the skill wrote -- defaults are
            # evaluated at the first call -- but it parses, allocates and may hit a limit)
            for name, src in sources.items():
                try:
                    it.load(name, src)
                except UnsupportedSyntax as e:
                    if name == entry:                   # a component that does not load is simply not callable
                        return done(False, None, "SkillValidationError", f"not interpretable: {e}")
                except RecursionError:
                    if name == entry:
                        return done(False, None, "SkillValidationError", "not interpretable: too deeply nested")
            if not isinstance(args, dict) or not all(isinstance(k, str) for k in args):
                return done(False, None, "TypeError", "bad arguments or type error: arguments must be a dict "
                                                      "with string keys")
            try:                                        # detached from the caller's objects; strict: a non-JSON
                call_args = json.loads(json.dumps(args))    # value is refused, never stringified (audit INT-11b)
            except (TypeError, ValueError, RecursionError) as e:
                return done(False, None, "TypeError", f"bad arguments or type error: arguments must be plain JSON "
                                                      f"data ({type(e).__name__}: {e})")
            it._admit(call_args)
            result = it.run(entry, call_args)
            it._check_deadline()                        # an overrun inside the last host call fails the run (INT-3)
            result = it.plain_json(result, "the value the skill returns", True)
            return done(True, result)
        except SkillRaise as sr:
            v = sr.value
            try:
                msg = it.sstr(v)
            except InterpError:
                msg = ""
            if v.type.issub(it.exc["SkillError"]):
                return done(False, None, v.type.name, msg)
            if v.type.name == "TypeError":
                return done(False, None, "TypeError", f"bad arguments or type error: {msg}")
            return done(False, None, v.type.name, f"{v.type.name}: {msg}")
        except RecursionError:
            raise DepthExceeded("recursion too deep") from None
        except MemoryError:
            raise SizeExceeded("out of memory") from None
    except _BrokerRaised as b:
        raise b.original from None
    except ActionRefusedAbort as e:
        return done(False, None, e.error_type, str(e))               # the wording of _child.py's ActionRefused
    except InterpError as e:
        return done(False, None, e.error_type, f"{e.error_type}: {e}")
    except Exception as e:                                               # noqa: BLE001 -- an interpreter bug: closed
        return done(False, None, "InterpreterError", f"InterpreterError: {type(e).__name__}: {e}")


__all__ = ["INTERP_VERSION", "InterpLimits", "Interpreter", "run_interp", "check_source", "InterpError",
           "UnsupportedSyntax", "ResourceError", "FuelExhausted", "DepthExceeded", "SizeExceeded", "IntTooLarge",
           "DeadlineExceeded", "HostCallTimeout", "ActionRefusedAbort", "NonPlainResult", "METHODS", "ALL_METHODS",
           "IMPLEMENTED_NAMES", "RESERVED_NAMES", "NAMEABLE_EXCEPTIONS"]
