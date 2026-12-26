"""Primitive invention, sandbox side: specification, static and dynamic validation of LLM-proposed primitives,
guarded execution, the adoption gate, failure clustering and fork-isolated parallel execution.

SANDBOX SIDE ONLY. Every function here that executes a proposed primitive (dynamic check, gate searches, wakes,
dreams, compression probes, evaluation) is meant to run inside the namespace sandbox the driver starts
(swm2.sandbox.runner: no network, read-only file system except the run's box directory, no secrets in the
environment, rlimits, seccomp). The trusted teacher (swm2.ws.teacher) never imports this module.

Layers (defence in depth; the sandbox is the security boundary):
  1. static check (`check_source`): an AST whitelist on the proposed source: exactly one plain `def`, no imports,
     try/except, with, class, global, yield, `**`, `<<`, f-strings; no forbidden names (open, exec, eval, compile,
     __import__, getattr, ...); no name or attribute starting with `_`; no attribute stores; no dangerous attribute
     names (tofile, dump, load, ctypes, view, ...); bounded constants and source length;
  2. restricted execution: the source is exec'd into a fresh globals dict whose builtins are a small safe subset
     (range is size-capped, no pow), `np` is a whitelist namespace with size-capped constructors, `math` a small
     subset, plus `bg_of`, `objects` (copies of segmentation objects) and `EvalError`. Exec only creates the
     function object (no defaults/decorators/annotations, so no proposed code runs at definition time);
  3. guarded calls (`make_callable`): arguments are type-checked and copied, every call runs under a CPU-time
     interval timer (SIGPROF -> CallTimeout, an EvalError), any exception becomes an EvalError, the return value
     must be a valid G/C/I value; a primitive that times out 3 times in a process is disabled in that process;
  4. fork isolation (`forkmap`): searches, the dynamic check and evaluations run in forked children with a hard
     wall-clock timeout (SIGKILL) and an address-space limit, so even an uninterruptible C-level call costs at most
     one task.

Invented primitives are named n0, n1, ... (group "llm_invented"; library abstractions are group "invented") and are
installed into the process's DSL table (`dsl.PRIMS`, `dsl.INNATE_LOGW`), so every Registry built afterwards (the
learner's, the library's, the recognizer's vocabulary) includes them exactly like hand-written primitives. They are
persisted as source text + signature + doc + provenance, never as code objects.
"""
from __future__ import annotations

import ast
import builtins
import gzip
import hashlib
import math
import os
import pickle
import resource
import select
import signal
import statistics
import threading
import time
import types
from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np

from . import dsl
from .grid import MAXS, EvalError, bg_of, gkey, segment

GROUP = "llm_invented"
ARG_TYPES = ("G", "C", "I", "D")
RET_TYPES = ("G", "C", "I")
MAX_ARGS = 3
MAX_SRC = 4000
MAX_NODES = 1500
MAX_INT_CONST = 10 ** 6
MAX_STR_CONST = 32
MAX_DOC = 500
CAP = 100_000                    # elements of any array / range a primitive may create
PROBATION_CAP = 64
FIT_CAP = 4000                   # parameter assignments tried by the exhaustive direct-fit check
I_RANGE = (0, MAXS * MAXS)       # valid I return values

# ----------------------------------------------------------------------------------------------- static check

FORBIDDEN_NAMES = frozenset((
    "open exec eval compile __import__ getattr setattr delattr hasattr globals locals vars input breakpoint help "
    "dir type object super memoryview bytearray bytes classmethod staticmethod property print exit quit id hash "
    "format repr ascii pow os sys subprocess socket importlib builtins signal resource ctypes pickle marshal "
    "shutil pathlib io threading multiprocessing gc inspect code codeop runpy").split())
FORBIDDEN_ATTRS = frozenset((
    "tofile dump dumps load loads save savez savez_compressed savetxt loadtxt genfromtxt fromfile fromregex "
    "frombuffer fromstring memmap ctypes ctypeslib lib f2py testing distutils os sys system popen setflags base "
    "data view getfield setfield format format_map mro modules builtins open exec eval compile gi_frame gi_code "
    "f_globals f_locals f_back f_builtins cr_frame tb_frame func_globals func_code load_library random linalg fft "
    "ma polynomial char rec emath exceptions resize itemset put").split())

_ALLOWED = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign, ast.For,
            ast.While, ast.If, ast.Break, ast.Continue, ast.Pass, ast.Expr, ast.Raise, ast.Assert, ast.Delete,
            ast.Compare, ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.IfExp, ast.Call, ast.keyword, ast.Name,
            ast.Constant, ast.Attribute, ast.Subscript, ast.Slice, ast.Tuple, ast.List, ast.Dict, ast.Set,
            ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension, ast.Starred, ast.Lambda,
            ast.NamedExpr, ast.Load, ast.Store, ast.Del, ast.And, ast.Or, ast.Add, ast.Sub, ast.Mult, ast.MatMult,
            ast.Div, ast.FloorDiv, ast.Mod, ast.RShift, ast.BitOr, ast.BitXor, ast.BitAnd, ast.Invert, ast.Not,
            ast.UAdd, ast.USub, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot, ast.In,
            ast.NotIn)
_ALLOWED_SET = frozenset(_ALLOWED)


def _tag(s: str) -> str:
    """A rule tag safe to put in a verdict (the trusted side validates verdict reasons by regex)."""
    s = str(s)
    return s if (0 < len(s) <= 24 and all(ch.isascii() and (ch.isalnum() or ch == "_") for ch in s)) else "other"


def _bad_ident(s: str) -> str | None:
    if s == "_":                                       # the throw-away name alone is a plain local (allowed)
        return None
    if s.startswith("_"):
        return "underscore"
    if s in FORBIDDEN_NAMES:
        return "forbidden"
    return None


def check_source(src, fn_name, nargs: int) -> str | None:
    """Static check of a proposed primitive. Returns None if it passes, else a short rule tag (e.g. 'name:open',
    'node:import', 'attr:load', 'underscore', 'arity'). Parsing only: nothing is compiled or executed here."""
    if not isinstance(src, str) or not isinstance(fn_name, str):
        return "type"
    if len(src) > MAX_SRC:
        return "too_long"
    if "\x00" in src:
        return "nul"
    if not fn_name.isidentifier() or fn_name.startswith("_") or fn_name in FORBIDDEN_NAMES:
        return "fn_name"
    try:
        tree = ast.parse(src, mode="exec")
    except (SyntaxError, ValueError, RecursionError, MemoryError, OverflowError):
        return "syntax"
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return "not_single_def"
    top = tree.body[0]
    if top.name != fn_name:
        return "name_mismatch"
    docs = set()                                      # docstrings may be longer than other string constants
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.body and isinstance(node.body[0], ast.Expr) and \
                isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
            docs.add(id(node.body[0].value))
    n = 0
    for node in ast.walk(tree):
        n += 1
        if n > MAX_NODES:
            return "too_big"
        if type(node) not in _ALLOWED_SET:
            return "node:" + _tag(type(node).__name__.lower())
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            a = node.args
            if a.defaults or a.kw_defaults or a.kwonlyargs or a.vararg or a.kwarg or a.posonlyargs:
                return "def:extended_args"
            if isinstance(node, ast.FunctionDef):
                if node.decorator_list or node.returns is not None or getattr(node, "type_params", None):
                    return "def:decorated"
                why = _bad_ident(node.name)
                if why:
                    return "name:underscore" if why == "underscore" else f"name:{_tag(node.name)}"
            for arg in a.args:
                if arg.annotation is not None:
                    return "def:annotation"
        elif isinstance(node, ast.arg):
            why = _bad_ident(node.arg)
            if why:
                return "name:underscore" if why == "underscore" else f"name:{_tag(node.arg)}"
        elif isinstance(node, ast.Name):
            why = _bad_ident(node.id)
            if why:
                return "name:underscore" if why == "underscore" else f"name:{_tag(node.id)}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                return "attr:underscore"
            if node.attr in FORBIDDEN_ATTRS:
                return f"attr:{_tag(node.attr)}"
            if not isinstance(node.ctx, ast.Load):
                return "attr:store"
        elif isinstance(node, ast.keyword):
            if node.arg is not None and node.arg.startswith("_"):
                return "kw:underscore"
        elif isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, (bytes, complex)):
                return "const:type"
            if isinstance(v, str) and len(v) > (MAX_DOC if id(node) in docs else MAX_STR_CONST):
                return "const:long_str"
            if isinstance(v, int) and not isinstance(v, bool) and abs(v) > MAX_INT_CONST:
                return "const:big_int"
    if len(top.args.args) != nargs:
        return "arity"
    return None


# ----------------------------------------------------------------------------------------------- restricted env


def _shape_size(shape) -> int:
    if isinstance(shape, (int, np.integer)):
        dims = [int(shape)]
    else:
        dims = [int(s) for s in shape]
    if any(d < 0 for d in dims) or len(dims) > 4:
        raise EvalError("bad shape")
    n = 1
    for d in dims:
        n *= d
        if n > CAP:
            raise EvalError("size cap")
    return n


def _capped(fn, size_of):
    def wrapped(*a, **k):
        if size_of(*a, **k) > CAP:
            raise EvalError("size cap")
        out = fn(*a, **k)
        if isinstance(out, np.ndarray) and out.size > CAP:
            raise EvalError("size cap")
        return out
    return wrapped


def _post_capped(fn):
    def wrapped(*a, **k):
        out = fn(*a, **k)
        if isinstance(out, np.ndarray) and out.size > CAP:
            raise EvalError("size cap")
        return out
    return wrapped


def safe_range(*a):
    r = range(*a)
    if len(r) > CAP:
        raise EvalError("range cap")
    return r


def _np_namespace() -> types.SimpleNamespace:
    def sz_shape(shape, *a, **k):
        return _shape_size(shape)

    def sz_arange(*a, **k):
        vals = [float(x) for x in a[:3]]
        if len(vals) == 1:
            n = vals[0]
        elif len(vals) == 2:
            n = vals[1] - vals[0]
        else:
            n = (vals[1] - vals[0]) / vals[2] if vals[2] else CAP + 1
        return 0 if n != n else max(0, int(math.ceil(n)))

    def sz_tile(A, reps, **k):
        r = [int(reps)] if isinstance(reps, (int, np.integer)) else [int(x) for x in reps]
        return int(np.asarray(A).size) * _shape_size(r)

    def sz_eye(N, M=None, *a, **k):
        return _shape_size((N, N if M is None else M))

    def sz_outer(a, b, *x, **k):
        return int(np.asarray(a).size) * int(np.asarray(b).size)

    f = {}
    for name in ("array asarray copy where unique nonzero argwhere flatnonzero count_nonzero sum max min amax amin "
                 "argmax argmin any all abs absolute sign minimum maximum clip rot90 flip fliplr flipud transpose "
                 "roll concatenate stack hstack vstack column_stack sort argsort cumsum diff isin array_equal "
                 "logical_and logical_or logical_not logical_xor mean median round floor ceil diag diagonal triu "
                 "tril lexsort searchsorted zeros_like ones_like full_like squeeze expand_dims moveaxis swapaxes "
                 "atleast_2d equal not_equal greater greater_equal less less_equal add subtract multiply "
                 "floor_divide mod remainder bincount nanmax nanmin ravel reshape take put_along_axis "
                 "take_along_axis delete insert append split array_split hsplit vsplit trim_zeros nditer "
                 "ndindex prod cumprod").split():
        if hasattr(np, name):
            f[name] = getattr(np, name)
    for name in ("repeat", "pad", "kron", "broadcast_to", "meshgrid"):
        f[name] = _post_capped(getattr(np, name))
    f["zeros"] = _capped(np.zeros, sz_shape)
    f["ones"] = _capped(np.ones, sz_shape)
    f["full"] = _capped(np.full, sz_shape)
    f["indices"] = _capped(np.indices, sz_shape)
    f["arange"] = _capped(np.arange, sz_arange)
    f["tile"] = _capped(np.tile, sz_tile)
    f["eye"] = _capped(np.eye, sz_eye)
    f["identity"] = _capped(np.identity, lambda n, *a, **k: _shape_size((n, n)))
    f["outer"] = _capped(np.outer, sz_outer)
    for t in ("int8 int16 int32 int64 uint8 bool_ float64 newaxis inf").split():
        f[t] = getattr(np, t)
    f["bool"] = np.bool_
    f["int"] = np.int64
    return types.SimpleNamespace(**f)


def _math_namespace() -> types.SimpleNamespace:
    return types.SimpleNamespace(floor=math.floor, ceil=math.ceil, gcd=math.gcd, sqrt=math.sqrt, isqrt=math.isqrt,
                                 hypot=math.hypot, inf=math.inf)


SAFE_BUILTIN_NAMES = ("abs all any bool dict enumerate filter float int isinstance len list map max min reversed "
                      "round set sorted sum tuple zip divmod frozenset slice next iter callable").split()


class ObjView:
    """A COPY of one segmentation object handed to proposed code (mutating it cannot corrupt the shared cache)."""
    __slots__ = ("rows", "cols", "colors", "size", "color", "top", "left", "bottom", "right", "height", "width",
                 "mask", "patch")

    def __init__(self, o):
        self.rows, self.cols, self.colors = o.rows.copy(), o.cols.copy(), o.colors.astype(np.int64)
        self.size, self.color = int(o.size), int(o.color)
        self.top, self.left, self.bottom, self.right = int(o.r0), int(o.c0), int(o.r1), int(o.c1)
        self.height, self.width = int(o.h), int(o.w)
        self.mask = o.mask().copy()
        self.patch = o.patch(-1).astype(np.int64)


OBJ_MODES = ("cc4", "cc8", "mc4", "mc8", "col")


def objects(g, mode="cc4"):
    """Objects of grid g (background cells excluded). mode: 'cc4'/'cc8' same-colour 4/8-connected components,
    'mc4'/'mc8' multicolour components, 'col' one object per colour. Returns fresh ObjView copies."""
    if mode not in OBJ_MODES:
        raise EvalError("objects mode")
    g = np.asarray(g, dtype=np.int8)
    if g.ndim != 2 or not (1 <= g.shape[0] <= MAXS and 1 <= g.shape[1] <= MAXS):
        raise EvalError("objects grid")
    return [ObjView(o) for o in segment(np.ascontiguousarray(g), mode).objs]


def _bg_of(g):
    g = np.asarray(g)
    if g.ndim != 2 or g.size == 0 or g.size > CAP:
        raise EvalError("bg_of grid")
    return bg_of(g.astype(np.int8))


def restricted_globals() -> dict:
    """A fresh globals dict for one proposed primitive (nothing shared between primitives)."""
    b = {n: getattr(builtins, n) for n in SAFE_BUILTIN_NAMES}
    b["range"] = safe_range
    for e in ("ValueError", "IndexError", "KeyError", "ZeroDivisionError", "Exception"):
        b[e] = getattr(builtins, e)
    b["True"], b["False"], b["None"] = True, False, None
    return {"__builtins__": b, "np": _np_namespace(), "math": _math_namespace(), "EvalError": EvalError,
            "bg_of": _bg_of, "objects": objects}


def compile_primitive(src: str, fn_name: str, nargs: int):
    """Static check, then exec the single `def` into a fresh restricted namespace; returns the raw function.
    Raises ValueError(rule) if the static check fails. Executes no proposed code beyond creating the function
    object (the static check forbids default arguments, decorators and annotations)."""
    why = check_source(src, fn_name, nargs)
    if why:
        raise ValueError(why)
    g = restricted_globals()
    code = compile(src, "<invented>", "exec", dont_inherit=True, optimize=0)
    exec(code, g)                                    # noqa: S102 - static check above; sandboxed process
    fn = g.get(fn_name)
    if not isinstance(fn, types.FunctionType):
        raise ValueError("not_function")
    return fn


# ----------------------------------------------------------------------------------------------- guarded calls


class CallTimeout(EvalError):
    """A guarded call exceeded its CPU-time limit."""


class BadReturn(EvalError):
    """A guarded call returned a value that is not a valid G/C/I value."""


class Undefined(EvalError):
    """A guarded call raised (the primitive is undefined on these arguments)."""


class _GuardState:
    def __init__(self):
        self.active = False
        self.limit = 0.5                 # CPU seconds per call
        self.max_timeouts = 3
        self.timeouts: Counter = Counter()
        self.disabled: set = set()
        self.installed = False


GUARD = _GuardState()


def _on_prof(signum, frame):
    if GUARD.active:
        GUARD.active = False
        raise CallTimeout("call exceeded its CPU-time limit")


def _ensure_handler() -> bool:
    if GUARD.installed:
        return True
    if threading.current_thread() is not threading.main_thread():
        return False
    signal.signal(signal.SIGPROF, _on_prof)
    GUARD.installed = True
    return True


def guard_stats() -> dict:
    return {"timeouts": dict(GUARD.timeouts), "disabled": sorted(GUARD.disabled)}


def reset_guard_stats() -> None:
    GUARD.timeouts.clear()
    GUARD.disabled.clear()


def _conv_arg(t, v):
    if t == "G":
        if not isinstance(v, np.ndarray) or v.ndim != 2:
            raise EvalError("G arg")
        return v.copy()
    if t == "C":
        v = int(v)
        if not 0 <= v <= 9:
            raise EvalError("C arg")        # c_own (-1) is only meaningful inside actions
        return v
    if t == "I":
        return int(v)
    if t == "D":
        return (int(v[0]), int(v[1]))
    raise EvalError("arg type")


def check_return(out, ret):
    if ret == "G":
        if isinstance(out, list):
            try:
                out = np.array(out)
            except Exception:
                raise BadReturn("G")
        if not isinstance(out, np.ndarray) or out.ndim != 2:
            raise BadReturn("G")
        if not (1 <= out.shape[0] <= MAXS and 1 <= out.shape[1] <= MAXS):
            raise BadReturn("G size")
        if out.dtype.kind not in "iub":
            raise BadReturn("G dtype")
        if out.size and (int(out.min()) < 0 or int(out.max()) > 9):
            raise BadReturn("G values")
        return np.ascontiguousarray(out.astype(np.int8))
    if isinstance(out, (bool, np.bool_)) or not isinstance(out, (int, np.integer)):
        raise BadReturn(ret)
    v = int(out)
    if ret == "C" and not 0 <= v <= 9:
        raise BadReturn("C range")
    if ret == "I" and not I_RANGE[0] <= v <= I_RANGE[1]:
        raise BadReturn("I range")
    return v


def make_callable(raw, name: str, args: tuple, ret: str):
    """Wrap a raw proposed function: typed, copied arguments; CPU-time guard; any exception -> EvalError;
    validated return value."""
    args = tuple(args)

    def fn(*vals):
        if name in GUARD.disabled:
            raise EvalError("disabled")
        if len(vals) != len(args):
            raise EvalError("arity")
        conv = [_conv_arg(t, v) for t, v in zip(args, vals)]
        if GUARD.active or not _ensure_handler():
            try:
                out = raw(*conv)
            except EvalError:
                raise
            except Exception as e:                    # noqa: BLE001
                raise Undefined(type(e).__name__)
            return check_return(out, ret)
        GUARD.active = True
        signal.setitimer(signal.ITIMER_PROF, GUARD.limit)
        try:
            out = raw(*conv)
        except CallTimeout:
            GUARD.timeouts[name] += 1
            if GUARD.timeouts[name] >= GUARD.max_timeouts:
                GUARD.disabled.add(name)
            raise
        except EvalError:
            raise
        except Exception as e:                        # noqa: BLE001 - RecursionError, MemoryError, NameError ...
            raise Undefined(type(e).__name__)
        finally:
            GUARD.active = False
            signal.setitimer(signal.ITIMER_PROF, 0)
        return check_return(out, ret)
    fn.invented_name = name
    return fn


# ----------------------------------------------------------------------------------------------- inventions


def median_innate(ret: str) -> float:
    """Median innate log-weight of the BASE productions returning `ret` (colour literals counted once, as the
    shared LIT production; 'x' counted for G)."""
    ws = [dsl.INNATE_LOGW.get("x", 0.0)] if ret == "G" else []
    lit = False
    for n in dsl.BASE_NAMES:
        p = dsl.PRIMS[n]
        if p.ret != ret:
            continue
        if dsl.is_color_lit(n):
            lit = True
            continue
        ws.append(dsl.INNATE_LOGW.get(n, 0.0))
    if lit:
        ws.append(dsl.INNATE_LOGW.get("LIT", 0.0))
    return float(statistics.median(ws)) if ws else 0.0


def install(name: str, args, ret: str, fn, doc: str = "") -> None:
    """Add a primitive to this process's DSL table (every Registry built afterwards includes it)."""
    if not (name.startswith("n") and name[1:].isdigit()):
        raise ValueError("invented names are n<k>")
    if name in dsl.BASE_NAMES:
        raise ValueError("name clash")
    dsl.PRIMS[name] = dsl.Prim(name, tuple(args), ret, fn, GROUP, doc)
    dsl.INNATE_LOGW[name] = median_innate(ret)


def uninstall(name: str) -> None:
    p = dsl.PRIMS.get(name)
    if p is not None and p.group == GROUP:
        del dsl.PRIMS[name]
        dsl.INNATE_LOGW.pop(name, None)


def uninstall_all() -> None:
    for n in [n for n, p in dsl.PRIMS.items() if p.group == GROUP]:
        uninstall(n)


def installed() -> list:
    return [n for n, p in dsl.PRIMS.items() if p.group == GROUP]


def src_hash(src: str) -> str:
    norm = "\n".join(l.rstrip() for l in src.strip().splitlines() if l.strip() and not l.strip().startswith("#"))
    return hashlib.sha256(norm.encode()).hexdigest()[:16]


@dataclass
class Invention:
    name: str
    args: tuple
    ret: str
    doc: str
    fn_name: str
    source: str
    pid: str = ""
    round: int = 0
    E: int = 0
    motivating: list = field(default_factory=list)
    verified: list = field(default_factory=list)
    gate: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["args"] = list(self.args)
        return d

    @staticmethod
    def from_dict(d: dict) -> "Invention":
        return Invention(d["name"], tuple(d["args"]), d["ret"], d.get("doc", ""), d["fn_name"], d["source"],
                         d.get("pid", ""), d.get("round", 0), d.get("E", 0), list(d.get("motivating", [])),
                         list(d.get("verified", [])), dict(d.get("gate", {})))


class InventionSet:
    """Adopted primitives (source text, never code objects, in the persisted form) + bookkeeping of proposals."""

    def __init__(self):
        self.items: list[Invention] = []
        self.seen: dict = {}            # source hash -> pid of the first proposal with that source
        self.log: list[dict] = []       # every verdict
        self.probation: list[dict] = []  # candidates verified on exactly 1 failed task (FIFO, PROBATION_CAP)

    def next_name(self) -> str:
        return f"n{len(self.items)}"

    def by_name(self) -> dict:
        return {i.name: i for i in self.items}

    def install_all(self) -> None:
        for inv in self.items:
            raw = compile_primitive(inv.source, inv.fn_name, len(inv.args))
            install(inv.name, inv.args, inv.ret, make_callable(raw, inv.name, inv.args, inv.ret), inv.doc)

    def add(self, inv: Invention) -> None:
        self.items.append(inv)

    def to_dict(self) -> dict:
        return {"items": [i.to_dict() for i in self.items], "seen": dict(self.seen), "log": list(self.log),
                "probation": [dict(p) for p in self.probation]}

    def add_probation(self, entry: dict) -> dict | None:
        """Append; returns the evicted (oldest) entry when the pool is full."""
        self.probation.append(entry)
        return self.probation.pop(0) if len(self.probation) > PROBATION_CAP else None

    @staticmethod
    def from_dict(d: dict) -> "InventionSet":
        s = InventionSet()
        s.items = [Invention.from_dict(x) for x in d.get("items", [])]
        s.seen = dict(d.get("seen", {}))
        s.log = list(d.get("log", []))
        s.probation = [dict(p) for p in d.get("probation", [])]
        return s


def reset_registry_cache(L) -> None:
    """Drop the learner's cached registries so the next access sees the current DSL table."""
    for attr in ("_reg", "_base_reg"):
        if hasattr(L, attr):
            setattr(L, attr, None)


def save_ckpt(path, L, invset: InventionSet, extra: dict | None = None) -> None:
    """Sandbox-written pickle (only ever loaded by sandboxed processes)."""
    tmp = str(path) + ".tmp"
    with gzip.open(tmp, "wb") as f:
        pickle.dump({"learner": L.state(), "inventions": invset.to_dict(), "extra": extra or {}}, f, protocol=4)
    os.replace(tmp, path)


def load_ckpt(path, **overrides):
    """Load a sandbox-written checkpoint IN A SANDBOXED PROCESS: re-check, compile and install its inventions."""
    from .learner import WakeSleepLearner
    with gzip.open(path, "rb") as f:
        st = pickle.load(f)                          # noqa: S301 - written by a sandboxed process, read by one
    uninstall_all()
    inv = InventionSet.from_dict(st.get("inventions", {}))
    inv.install_all()
    L = WakeSleepLearner.from_state(st["learner"], **overrides)
    reset_registry_cache(L)
    return L, inv, st.get("extra", {})


# ----------------------------------------------------------------------------------------------- fork isolation


def _vm_kb() -> int:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmSize:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def forkmap(fn, items, workers: int = 3, timeout: float = 900.0, extra_as_mb: int | None = 3072) -> list:
    """Run fn(item) for every item in forked children (<= workers at once). Each child has a hard wall-clock
    timeout (SIGKILL) and an address-space limit (its size at fork + extra_as_mb). Returns, in input order,
    ("ok", result) or ("err", message) ('timeout', 'died', or the exception). Results come back pickled through a
    pipe (child and parent are both sandboxed processes)."""
    n = len(items)
    results: list = [None] * n
    todo = list(range(n))[::-1]
    running: dict = {}
    while todo or running:
        while todo and len(running) < max(1, workers):
            i = todo.pop()
            r, w = os.pipe()
            pid = os.fork()
            if pid == 0:                             # child
                try:
                    os.close(r)
                    if extra_as_mb:
                        lim = (_vm_kb() // 1024 + extra_as_mb) * 1024 * 1024
                        try:
                            resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
                        except (ValueError, OSError):
                            pass
                    try:
                        out = ("ok", fn(items[i]))
                    except BaseException as e:      # noqa: BLE001
                        out = ("err", f"{type(e).__name__}: {e}"[:300])
                    try:
                        data = pickle.dumps(out, protocol=4)
                    except Exception as e:           # noqa: BLE001
                        data = pickle.dumps(("err", f"unpicklable: {type(e).__name__}"), protocol=4)
                    view = memoryview(data)
                    while view:
                        k = os.write(w, view)
                        view = view[k:]
                    os.close(w)
                finally:
                    os._exit(0)
            os.close(w)
            running[r] = [i, pid, [], time.monotonic()]
        if not running:
            continue
        ready, _, _ = select.select(list(running), [], [], 0.25)
        for fd in ready:
            chunk = os.read(fd, 1 << 20)
            if chunk:
                running[fd][2].append(chunk)
                continue
            i, pid, chunks, _ = running.pop(fd)
            os.close(fd)
            os.waitpid(pid, 0)
            try:
                results[i] = pickle.loads(b"".join(chunks))   # noqa: S301 - sandboxed child -> sandboxed parent
            except Exception:                                 # noqa: BLE001
                results[i] = ("err", "died")
        now = time.monotonic()
        for fd, (i, pid, chunks, t0) in list(running.items()):
            if now - t0 > timeout:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                os.waitpid(pid, 0)
                os.close(fd)
                running.pop(fd)
                results[i] = ("err", "timeout")
    return results


# ----------------------------------------------------------------------------------------------- dynamic check


def digest(g) -> str | None:
    if g is None or not isinstance(g, np.ndarray):
        return None
    return hashlib.sha256(gkey(g)).hexdigest()


def _same(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape
                and bool((a == b).all()))
    return a is not None and b is not None and a == b


def probe_args(pairs, args, draws: int, seed: int) -> list:
    """Typed probe arguments: G from real (input, output) grid pairs of the learner's memory (a second G argument
    takes the paired output, a third the input again), C from the grid's colours (sometimes any colour), I in
    0..4, D one of the 8 directions."""
    rng = np.random.default_rng(seed)
    dirs = list(dsl.DIRS.values())
    out = []
    for gi, go in pairs:
        cols = sorted(set(np.unique(gi).tolist()) | set(np.unique(go).tolist()))
        for _ in range(draws):
            a, ng = [], 0
            for t in args:
                if t == "G":
                    a.append((gi, go, gi)[ng % 3])
                    ng += 1
                elif t == "C":
                    a.append(int(rng.choice(cols)) if rng.random() < 0.8 else int(rng.integers(10)))
                elif t == "I":
                    a.append(int(rng.integers(0, 5)))
                else:
                    a.append(dirs[int(rng.integers(len(dirs)))])
            out.append(tuple(a))
    return out


def dynamic_check(fn, args, ret, probes, existing: dict, max_mean_ms=10.0, max_call_ms=200.0) -> dict:
    """Run the candidate twice on every probe (CPU time per call measured). existing: {name: fn} of primitives
    with the same signature (alias check). Returns stats with 'reason' None (pass) or a rule tag."""
    stats = {"n_probes": len(probes), "n_defined": 0, "n_bad_return": 0, "n_undefined": 0, "n_timeout": 0,
             "n_nondet": 0, "n_distinct": 0, "mean_ms": 0.0, "max_ms": 0.0, "alias_of": None, "reason": None}
    outs, times = [], []
    for p in probes:
        res = []
        for _ in range(2):
            t0 = time.process_time()
            try:
                v = fn(*p)
            except CallTimeout:
                v = "timeout"
            except BadReturn:
                v = "bad"
            except EvalError:
                v = None
            times.append(time.process_time() - t0)
            res.append(v)
        a, b = res
        if isinstance(a, str) or isinstance(b, str):
            stats["n_timeout" if "timeout" in (a, b) else "n_bad_return"] += 1
            outs.append(None)
            continue
        if (a is None) != (b is None) or (a is not None and not _same(a, b)):
            stats["n_nondet"] += 1
        if a is None:
            stats["n_undefined"] += 1
        else:
            stats["n_defined"] += 1
        outs.append(a)
    if times:
        stats["mean_ms"] = 1000.0 * float(np.mean(times))
        stats["max_ms"] = 1000.0 * float(np.max(times))
    defined = [o for o in outs if o is not None]
    keys = set()
    for o in defined:
        keys.add(gkey(o) if isinstance(o, np.ndarray) else ("v", o))
    stats["n_distinct"] = len(keys)
    if stats["n_timeout"]:
        stats["reason"] = "slow"
    elif stats["n_bad_return"]:
        stats["reason"] = "bad_return"
    elif stats["n_nondet"]:
        stats["reason"] = "nondeterministic"
    elif stats["mean_ms"] > max_mean_ms or stats["max_ms"] > max_call_ms:
        stats["reason"] = "slow"
    elif stats["n_defined"] < 2:
        stats["reason"] = "never_defined"
    elif stats["n_distinct"] < 2:
        stats["reason"] = "constant"
    if stats["reason"]:
        return stats
    if ret == "G" and "G" in args:                   # identity on its first grid argument
        gi = list(args).index("G")
        if all(o is None or _same(o, p[gi]) for o, p in zip(outs, probes)):
            stats["reason"] = "identity"
            return stats
    for name, efn in sorted(existing.items()):
        agree, differ = 0, False
        for o, p in zip(outs, probes):
            try:
                e = efn(*p)
            except Exception:                          # noqa: BLE001
                e = None
            if o is None and e is None:
                continue
            if _same(o, e):
                agree += 1
            else:
                differ = True
                break
        if not differ and agree > 0:
            stats["alias_of"] = name
            stats["reason"] = "alias"
            return stats
    return stats


# ----------------------------------------------------------------------------------------------- clustering


def zfeats(memory) -> np.ndarray:
    X = np.stack([np.asarray(m["feats"], dtype=float) for m in memory])
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-6] = 1.0
    return (X - mu) / sd


def pick_clusters(Z: np.ndarray, cand: list, R: int = 3, k: int = 2, pool: list | None = None) -> list:
    """Up to R disjoint clusters of failed tasks (indices into memory). Seeds come from `cand` (the failures since
    the last round): the first is the densest (sum of distances to its k nearest neighbours in the pool), later ones
    the candidate farthest from every task already clustered. Each seed takes its k nearest unclustered failures
    from `pool` (default: `cand`; v2: every still-failed task seen so far). Deterministic (ties by index)."""
    cand = sorted(set(cand))
    pool_all = sorted(set(pool) | set(cand)) if pool is not None else cand
    clusters: list = []
    used: set = set()

    def dist(i, j):
        return float(np.linalg.norm(Z[i] - Z[j]))
    for _ in range(R):
        seeds = [c for c in cand if c not in used]
        nbp = [c for c in pool_all if c not in used]
        if not seeds:
            break
        if not clusters:
            def dens(i):
                ds = sorted(dist(i, j) for j in nbp if j != i)
                return (sum(ds[:k]) if ds else 0.0, i)
            seed = min(seeds, key=dens)
        else:
            members = [j for cl in clusters for j in cl]
            seed = max(seeds, key=lambda i: (min(dist(i, j) for j in members), -i))
        nb = sorted((j for j in nbp if j != seed), key=lambda j: (dist(seed, j), j))[:k]
        cl = [seed] + nb
        used |= set(cl)
        clusters.append(cl)
    return clusters


def nearest(Z: np.ndarray, centre_idx: list, cand: list, n: int) -> list:
    c = Z[centre_idx].mean(0)
    return sorted(cand, key=lambda j: (float(np.linalg.norm(Z[j] - c)), j))[:n]


# ----------------------------------------------------------------------------------------------- gate


@dataclass
class GateCfg:
    budget: int = 20000             # search budget on the motivating tasks (the wake budget)
    wide_budget: int = 20000        # search budget on the wider window
    wide_n: int = 24                # nearest other still-failed tasks searched when >= 1 motivating task verifies
    min_tasks: int = 2              # adopt iff >= min_tasks distinct failed tasks become verified-solved
    n_probe_pairs: int = 24
    draws: int = 2
    max_mean_ms: float = 10.0
    max_call_ms: float = 200.0
    dyn_timeout: float = 180.0
    task_timeout: float = 900.0
    workers: int = 3


def wake_record(L, task, budget: int) -> dict:
    """One wake (learn=False) reduced to what the stream log / memory need, plus digests of the selected
    program's test predictions (scoring happens on the trusted side) and guard statistics."""
    reset_guard_stats()
    rec = L.wake(task, learn=False, budget=budget)
    preds = rec.get("_preds") or []
    rec["sel_digests"] = [digest(p) for p in preds[0]] if preds else []
    rec["found_digests"] = [[digest(p) for p in ps] for ps in preds]
    sel = rec.get("selected")
    inv_names = set(installed())
    rec["invented_used"] = sorted({n for n in _names_of(sel, L) if n in inv_names}) if sel else []
    rec["guard"] = guard_stats()
    for k in [k for k in rec if k.startswith("_")]:
        rec.pop(k)
    return rec


def _names_of(text, L=None):
    """Production names of a program; with a learner, library abstractions are inlined first (an abstraction
    whose body calls an invented primitive counts as using it)."""
    from .library import inline
    from .program import names, parse
    try:
        e = parse(text)
        if L is not None and getattr(L.cfg, "use_library", True):
            e = inline(e, L.library.by_name())
        return names(e)
    except Exception:                                  # noqa: BLE001
        return []


def uses(text, name) -> bool:
    return bool(text) and name in _names_of(text)


# ----------------------------------------------------------------------------------------------- direct fit


def param_domains(args, task, i_max: int = 9) -> list:
    """Typed domains of the non-first arguments for the exhaustive direct-fit check: C = the task's colours,
    I = 0..i_max, D = the 8 directions, G = the input grid ('x')."""
    cols = sorted(int(c) for c in task.colors())
    dom = {"G": ["x"], "C": cols, "I": list(range(i_max + 1)), "D": list(dsl.DIRS.values())}
    return [dom[a] for a in args[1:]]


def _apply(fn, x, combo):
    return fn(x, *[x if (isinstance(c, str) and c == "x") else c for c in combo])


def _match(v, y) -> bool:
    return isinstance(v, np.ndarray) and v.shape == y.shape and bool((v == y).all())


def direct_usable(args, ret) -> bool:
    return bool(args) and args[0] == "G" and ret == "G"


def direct_fit_all(fn, args, ret, task, cap: int = FIT_CAP) -> bool:
    """Some assignment of the non-grid arguments maps EVERY demo input to its output (early exit per pair)."""
    import itertools
    if not direct_usable(args, ret):
        return False
    pairs = list(zip(task.demo_in, task.demo_out))
    for combo in itertools.islice(itertools.product(*param_domains(args, task)), cap):
        ok = True
        for x, y in pairs:
            try:
                v = _apply(fn, x, combo)
            except EvalError:
                ok = False
                break
            if not _match(v, y):
                ok = False
                break
        if ok:
            return True
    return False


def best_fit_count(fn, args, ret, task, cap: int = FIT_CAP) -> int:
    """Max over assignments of the non-grid arguments of the number of demo pairs reproduced."""
    import itertools
    if not direct_usable(args, ret):
        return 0
    pairs = list(zip(task.demo_in, task.demo_out))
    best = 0
    for combo in itertools.islice(itertools.product(*param_domains(args, task)), cap):
        k = 0
        for x, y in pairs:
            try:
                k += _match(_apply(fn, x, combo), y)
            except EvalError:
                pass
        best = max(best, k)
        if best == len(pairs):
            break
    return best


# ----------------------------------------------------------------------------------------------- feedback

ERR_TOKENS = frozenset(("EvalError timeout bad_return bad_params no_params not_direct IndexError ValueError "
                        "TypeError KeyError ZeroDivisionError AttributeError NameError UnboundLocalError "
                        "RecursionError MemoryError AssertionError OverflowError StopIteration RuntimeError "
                        "other").split())
NODE_TOKENS = frozenset(("import importfrom try trystar with asyncwith classdef global nonlocal yield yieldfrom "
                         "pow lshift joinedstr formattedvalue asyncfunctiondef await asyncfor match").split())
STATIC_TOKENS = frozenset(("syntax not_single_def name_mismatch arity too_long too_big fn_name nul type "
                           "def:extended_args def:decorated def:annotation attr:store attr:underscore kw:underscore "
                           "const:type const:long_str const:big_int name:forbidden name:underscore attr:forbidden "
                           "node:other "
                           "compile_error not_function").split()) | frozenset("node:" + t for t in NODE_TOKENS)


def static_token(rule: str) -> str:
    """Map a static-check rule to a FIXED token (no identifier taken from the proposal crosses the boundary)."""
    if rule in STATIC_TOKENS:
        return rule
    if rule.startswith("name:"):
        return "name:forbidden"
    if rule.startswith("attr:"):
        return "attr:forbidden"
    if rule.startswith("node:"):
        return rule if rule in STATIC_TOKENS else "node:other"
    return "syntax" if rule == "syntax" else "type"


def _conv_inst(args, inst):
    """Typed parameter values stated by the proposal (JSON) -> call arguments (the grid 'x' stays symbolic)."""
    if not isinstance(inst, list) or len(inst) != len(args) - 1:
        raise ValueError("bad_params")
    out = []
    for t, v in zip(args[1:], inst):
        if t == "G":
            if v != "x":
                raise ValueError("bad_params")
            out.append("x")
        elif t in ("C", "I"):
            if not isinstance(v, int) or isinstance(v, bool) or not (0 <= v <= (9 if t == "C" else 30)):
                raise ValueError("bad_params")
            out.append(int(v))
        else:
            if not (isinstance(v, list) and len(v) == 2 and tuple(v) in set(dsl.DIRS.values())):
                raise ValueError("bad_params")
            out.append(tuple(v))
    return out


def feedback_item(item: dict, tasks: dict) -> dict:
    """Run a proposal with its STATED parameters on the TRAIN inputs of each shown task. Per demo pair: the produced
    grid, or a fixed error token. Per task: the best demo-match count over all parameter assignments."""
    out = {"key": item.get("key"), "static": None, "tasks": []}
    args, ret = tuple(item.get("args") or ()), item.get("ret")
    try:
        if not args or any(a not in ARG_TYPES for a in args) or ret not in RET_TYPES or len(args) > MAX_ARGS:
            raise ValueError("type")
        raw = compile_primitive(item["source"], item["fn_name"], len(args))
    except ValueError as e:
        out["static"] = static_token(str(e))
        return out
    except Exception:                                  # noqa: BLE001
        out["static"] = "compile_error"
        return out
    fn = make_callable(raw, "nfb", args, ret)
    direct = direct_usable(args, ret)
    for uid in item.get("uids", []):
        t = tasks[uid]
        inst = (item.get("inst") or {}).get(uid)
        try:
            vals = None if inst is None else _conv_inst(args, inst)
            bad = False
        except ValueError:
            vals, bad = None, True
        pairs = []
        for x in t.demo_in:
            if not direct:
                pairs.append({"grid": None, "err": "not_direct"})
                continue
            if vals is None:
                pairs.append({"grid": None, "err": "bad_params" if bad else "no_params"})
                continue
            try:
                v = _apply(fn, x, vals)
                pairs.append({"grid": v.tolist(), "err": None})
            except CallTimeout:
                pairs.append({"grid": None, "err": "timeout"})
            except BadReturn:
                pairs.append({"grid": None, "err": "bad_return"})
            except Undefined as e:
                pairs.append({"grid": None, "err": str(e) if str(e) in ERR_TOKENS else "other"})
            except EvalError:
                pairs.append({"grid": None, "err": "EvalError"})
        out["tasks"].append({"uid": uid, "pairs": pairs, "best": best_fit_count(fn, args, ret, t) if direct else 0,
                             "n": len(t.demo_in)})
    return out


# ----------------------------------------------------------------------------------------------- gate


def _prep_candidate(prop, invset, check_dup=True):
    """Validate fields, dedupe, static check, compile. Returns (args, ret, src, fn_name, raw) or a reason str."""
    args, ret, src, fn_name = prop.get("args"), prop.get("ret"), prop.get("source"), prop.get("fn_name")
    if (not isinstance(args, list) or not 1 <= len(args) <= MAX_ARGS or any(a not in ARG_TYPES for a in args)
            or ret not in RET_TYPES or not isinstance(src, str) or not isinstance(fn_name, str)):
        return "static:signature"
    if check_dup:
        h = src_hash(src)
        if h in invset.seen:
            return "duplicate"
        invset.seen[h] = str(prop.get("pid", ""))
    try:
        raw = compile_primitive(src, fn_name, len(args))
    except ValueError as e:
        return "static:" + str(e)
    except Exception as e:                             # noqa: BLE001 - compile errors
        return "static:compile_" + _tag(type(e).__name__.lower())
    return tuple(args), ret, src, fn_name, raw


def utility_search(L, name, args, ret, fn, doc, idx: list, budget: int, gcfg: GateCfg, stats: dict,
                   tasks: dict) -> tuple:
    """Install the candidate (prior refit) and wake every task in idx (forked children). Returns
    ({memory index: record} of tasks whose corpus program is verified AND uses the candidate, children CPU, old
    prior). The candidate stays installed; the caller adopts or calls `restore`."""
    old_logw = dict(L.logw)
    install(name, args, ret, fn, str(doc or "")[:300])
    reset_registry_cache(L)
    L.refit_prior()
    mem = L.memory
    out = forkmap(lambda i: wake_record(L, tasks[mem[i]["uid"]], budget), list(idx), workers=gcfg.workers,
                  timeout=gcfg.task_timeout)
    new, cpu = {}, 0.0
    stats["tried"] += len(idx)
    for i, (s, r) in zip(idx, out):
        if s != "ok":
            continue
        cpu += float(r.get("cpu") or 0.0)
        stats["consistent"] += int(bool(r["solved"]))
        stats["verified"] += int(bool(r["corpus"]))
        if r["corpus"] and uses(r["corpus"], name):
            stats["verified_with"] += 1
            new[i] = r
    return new, cpu, old_logw


def restore(L, name, old_logw) -> None:
    uninstall(name)
    reset_registry_cache(L)
    L.logw = old_logw


def gate_proposal(L, invset: InventionSet, prop: dict, cluster_idx: list, tasks: dict, Z: np.ndarray,
                  gcfg: GateCfg, round_: int, E: int, log=print, probation: bool = False,
                  wide_pool: list | None = None) -> tuple:
    """Run the adoption gate for one proposal. Returns (verdict dict, {memory index: new wake record} for the tasks
    that become verified-solved by the adopted primitive (empty unless adopted)). On adoption the primitive stays
    installed and is added to invset; otherwise the process state is restored exactly. With probation=True a
    candidate verified on exactly 1 failed task enters the probation pool (verdict 'probation'). wide_pool: the
    memory indices the wide stage may search (default None: all of memory, the stream design; the practice mode of
    the Level D protocol passes the practice tasks only)."""
    t0, w0 = time.process_time(), time.time()
    v = {"pid": str(prop.get("pid", "")), "verdict": "rejected", "reason": "", "name": None,
         "args": list(prop.get("args") or []), "ret": prop.get("ret"), "dyn": None,
         "stage1": {"tried": 0, "consistent": 0, "verified": 0, "verified_with": 0},
         "stage2": {"tried": 0, "consistent": 0, "verified": 0, "verified_with": 0},
         "gate_cpu": 0.0, "gate_wall": 0.0}

    def done(reason, new=None):
        v["reason"] = reason
        v["gate_cpu"] = round(time.process_time() - t0 + v["gate_cpu"], 3)
        v["gate_wall"] = round(time.time() - w0, 3)
        invset.log.append(dict(v, round=round_, E=E))
        return v, (new or {})

    if prop.get("status") != "ok":
        return done("teacher:" + _tag(prop.get("fail_reason") or "failed"))
    prep = _prep_candidate(prop, invset)
    if isinstance(prep, str):
        return done(prep)
    args, ret, src, fn_name, raw = prep
    name = invset.next_name()
    v["name"] = name
    fn = make_callable(raw, name, args, ret)

    # ---- dynamic check, in a forked child (hard timeout)
    mem = L.memory
    order = list(cluster_idx) + [i for i in range(len(mem)) if i not in set(cluster_idx)]
    pairs = []
    for i in order:
        for x, y in zip(mem[i]["demo_in"], mem[i]["demo_out"]):
            pairs.append((x, y))
            break
        if len(pairs) >= gcfg.n_probe_pairs:
            break
    for i in cluster_idx:                              # every demo pair of the motivating tasks
        for x, y in list(zip(mem[i]["demo_in"], mem[i]["demo_out"]))[1:]:
            pairs.append((x, y))
    probes = probe_args(pairs, args, gcfg.draws, seed=1000 * round_ + len(invset.log))
    existing = {n: p.fn for n, p in L.reg.prims.items() if p.args == args and p.ret == ret}

    def _dyn(_):
        c0 = time.process_time()
        s = dynamic_check(fn, args, ret, probes, existing, gcfg.max_mean_ms, gcfg.max_call_ms)
        s["cpu"] = time.process_time() - c0
        return s
    st, res = forkmap(_dyn, [0], workers=1, timeout=gcfg.dyn_timeout)[0]
    if st != "ok":
        v["dyn"] = {"error": "timeout" if res == "timeout" else "error"}
        return done("dynamic:" + ("slow" if res == "timeout" else "crash"))
    v["dyn"] = {k: (round(x, 3) if isinstance(x, float) else x) for k, x in res.items()}
    cpu = float(res.get("cpu") or 0.0)
    v["gate_cpu"] = cpu
    if res["reason"]:
        return done("dynamic:" + res["reason"] + (":" + _tag(res["alias_of"]) if res["alias_of"] else ""))

    # ---- utility: searches with the candidate installed (forked children)
    doc = str(prop.get("doc") or "")[:300]
    jobs = [i for i in cluster_idx if not mem[i]["solved"]]
    new, c1, old_logw = utility_search(L, name, args, ret, fn, doc, jobs, gcfg.budget, gcfg, v["stage1"],
                                      tasks)
    cpu += c1
    if new:
        failed = [i for i in (range(len(mem)) if wide_pool is None else wide_pool)
                  if not mem[i]["solved"] and i not in set(cluster_idx)]
        wide = nearest(Z, list(cluster_idx), failed, gcfg.wide_n)
        out = forkmap(lambda i: wake_record(L, tasks[mem[i]["uid"]], gcfg.wide_budget), wide, workers=gcfg.workers,
                      timeout=gcfg.task_timeout)
        v["stage2"]["tried"] = len(wide)
        for i, (s, r) in zip(wide, out):
            if s != "ok":
                continue
            cpu += float(r.get("cpu") or 0.0)
            v["stage2"]["consistent"] += int(bool(r["solved"]))
            v["stage2"]["verified"] += int(bool(r["corpus"]))
            if r["corpus"] and uses(r["corpus"], name):
                v["stage2"]["verified_with"] += 1
                new[i] = r
    v["gate_cpu"] = cpu
    n_ok = len(new)
    tried = v["stage1"]["tried"] + v["stage2"]["tried"]
    if n_ok >= gcfg.min_tasks:
        inv = Invention(name, args, ret, doc, fn_name, src, v["pid"], round_, E,
                        [mem[i]["uid"] for i in cluster_idx], [mem[i]["uid"] for i in sorted(new)],
                        {"stage1": v["stage1"], "stage2": v["stage2"], "dyn": v["dyn"]})
        invset.add(inv)
        v["verdict"] = "adopted"
        log(f"  ADOPT {name}{args}->{ret} verified {n_ok}/{tried}")
        return done(f"utility:{n_ok}/{tried}", new)
    restore(L, name, old_logw)
    if probation and n_ok == 1:
        (i,) = list(new)
        ev = invset.add_probation({"pid": v["pid"], "args": list(args), "ret": ret, "doc": doc, "fn_name": fn_name,
                                   "source": src, "uid": mem[i]["uid"], "round": round_, "E": E})
        v["verdict"] = "probation"
        v["evicted"] = ev["pid"] if ev else None
        log(f"  PROBATION {v['pid']} verified on 1 task")
    return done(f"utility:{n_ok}/{tried}")


def probation_round(L, invset: InventionSet, failed: list, tasks: dict, gcfg: GateCfg, round_: int, E: int,
                    log=print) -> list:
    """Before any model call of a round: test every probation primitive by direct application with exhaustive
    typed-parameter enumeration on the still-failed tasks in `failed` (v3: every still-failed experience task seen so
    far; v2: the round's new failures); run the full search only on hits (plus the task the candidate was verified on
    when it entered probation); adopt as soon as >= gcfg.min_tasks distinct tasks are verified with it.

    A direct fit depends only on the primitive and the task's demos, so each (entry, task) pair is checked once
    (entry["checked"] remembers the uids); re-checking every round would give the same answer. The fits of all
    entries run in parallel forked children; the searches on hits then run entry by entry (oldest first), skipping
    tasks solved meanwhile. Returns event dicts (with "new": {memory index: record} for adoptions)."""
    mem = L.memory
    uid_idx = {m["uid"]: i for i, m in enumerate(mem)}
    entries = list(invset.probation)
    jobs, events = [], {}
    for entry in entries:
        done_uids = set(entry.get("checked", []))
        todo = [i for i in failed if not mem[i]["solved"] and mem[i]["uid"] not in done_uids
                and mem[i]["uid"] != entry["uid"]]
        events[entry["pid"]] = {"type": "probation_check", "pid": entry["pid"], "round": round_, "E": E,
                                "checked": len(todo), "hits": 0, "verdict": "kept", "name": None, "verified": 0,
                                "entered_round": entry["round"], "entered_E": entry["E"], "cpu": 0.0}
        jobs.append((entry, todo))

    def _fit(job):
        entry, todo = job
        prep = _prep_candidate(entry, invset, check_dup=False)
        if isinstance(prep, str):
            return None
        args, ret, _, _, raw = prep
        fcheck = make_callable(raw, "nprobe", args, ret)
        c0 = time.process_time()
        hits = [i for i in todo if direct_fit_all(fcheck, args, ret, tasks[mem[i]["uid"]])]
        return hits, time.process_time() - c0
    fits = forkmap(_fit, [j for j in jobs], workers=gcfg.workers, timeout=max(gcfg.dyn_timeout, 1800.0))
    out = []
    for (entry, todo), (st, res) in zip(jobs, fits):
        ev = events[entry["pid"]]
        if st != "ok" or res is None:
            if res is None and st == "ok":              # cannot happen for an entry that passed the gate
                invset.probation.remove(entry)
                ev["verdict"] = "dropped"
            else:
                ev["verdict"] = "kept"                   # fit timed out / crashed: not marked checked
            out.append(ev)
            continue
        hits, c0 = res
        entry["checked"] = sorted(set(entry.get("checked", [])) | {mem[i]["uid"] for i in todo})
        hits = [i for i in hits if not mem[i]["solved"]]
        ev["hits"], ev["cpu"] = len(hits), c0
        if not hits:
            out.append(ev)
            continue
        prep = _prep_candidate(entry, invset, check_dup=False)
        args, ret, src, fn_name, raw = prep
        name = invset.next_name()
        fn = make_callable(raw, name, args, ret)
        idx = list(hits) + ([uid_idx[entry["uid"]]] if entry["uid"] in uid_idx else [])
        stats = {"tried": 0, "consistent": 0, "verified": 0, "verified_with": 0}
        new, c1, old_logw = utility_search(L, name, args, ret, fn, entry["doc"], idx, gcfg.budget, gcfg, stats,
                                              tasks)
        ev["cpu"] += c1
        ev["verified"] = len(new)
        ev["search"] = stats
        if len(new) >= gcfg.min_tasks:
            inv = Invention(name, args, ret, entry["doc"], fn_name, src, entry["pid"], round_, E, [entry["uid"]],
                            [mem[i]["uid"] for i in sorted(new)],
                            {"via": "probation", "entered_round": entry["round"], "entered_E": entry["E"],
                             "search": stats})
            invset.add(inv)
            invset.probation.remove(entry)
            new_unsolved = {i: r for i, r in new.items() if not mem[i]["solved"]}
            for i, r in new_unsolved.items():           # later entries see these tasks as solved
                mem[i] = {**{kk: x for kk, x in r.items() if kk not in ("found_digests", "sel_digests", "guard")},
                          "inv_round": round_, "inv_name": name}
            L.refit_prior()
            ev.update(verdict="adopted", name=name, new=new_unsolved)
            log(f"  ADOPT from probation {entry['pid']} as {name}: verified {len(new)}/{len(idx)} "
                f"(entered E={entry['E']}, adopted E={E})")
        else:
            restore(L, name, old_logw)
        out.append(ev)
    return out


__all__ = ["GROUP", "ARG_TYPES", "RET_TYPES", "check_source", "compile_primitive", "make_callable", "install",
           "uninstall", "uninstall_all", "installed", "Invention", "InventionSet", "GateCfg", "gate_proposal",
           "dynamic_check", "probe_args", "forkmap", "pick_clusters", "nearest", "zfeats", "wake_record",
           "save_ckpt", "load_ckpt", "digest", "median_innate", "objects", "GUARD", "CallTimeout", "BadReturn",
           "reset_registry_cache", "guard_stats", "reset_guard_stats", "uses", "src_hash", "feedback_item",
           "probation_round", "direct_fit_all", "best_fit_count", "static_token", "ERR_TOKENS", "STATIC_TOKENS",
           "PROBATION_CAP"]
