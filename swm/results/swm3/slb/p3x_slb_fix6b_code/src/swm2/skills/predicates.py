"""SWM3: a small typed, serialisable predicate language over OBSERVABLE state, with three-valued evaluation.

Grammar (every node is plain JSON: ``{"pred": <name>, ...fields}``; ``parse`` checks the types, ``Pred.to_dict``
gives the JSON back)::

    pred   := EntityExists(entity)
            | FieldEquals(entity, field: path, value: expr)
            | FieldIn(entity, field: path, values: [expr])
            | FieldMatches(entity, field: path, pattern: regex)
            | OperationAvailable(op: str, via?: read)        -- service connected / operation known and not failing
            | HasCapability(cap: str)
            | ParamType(name, type)  | ParamNonEmpty(name) | ParamMatches(name, pattern: regex)
            | ParamIn(name, values: [expr]) | ParamCompare(name, cmp: == != < <= > >=, value: expr)
            | StateChanged(entity, field: path, frm?: expr, to?: expr)
            | EntityCountChanged(collection: entity, path, delta: int)
            | ResponseHas(op: str, path)                     -- a successful logged response of ``op`` has the path
            | WritesWithin(ops: [str]) | WriteCountAtMost(n: int, op?: str)      -- invariants over the broker log
            | And(items: [pred]) | Or(items: [pred]) | Not(item: pred)
    entity := {"type": str, "action": str, "args": {name: expr}}   -- an entity IS the agent-visible read that shows it
    read   := {"action": str, "args": {name: expr}}
    expr   := {"lit": json} | {"param": name} | {"response": {"op": str, "path": path}}
            | {"fmt": "text {} text", "args": [expr]} | {"obj": {name: expr}} | {"list": [expr]} | {"any": true}
    path   := dotted keys with "[n]" and "[*]" (every element), "" = the whole value
    type   := string | integer | number | boolean | array | object | null

Evaluation (``evaluate(pred, ctx)``) returns a ``Verdict``: TRUE / FALSE / UNKNOWN (Kleene logic), a reason, and the
evidence used. The ONLY inputs are the fields of ``EvalContext``:

* ``log``           the broker log of this run (requests made, responses received; sandbox_exec.EffectBroker.log);
* ``probe``         a ``ReadProbe``: read-only calls issued through an ``EffectBroker`` (never a write; capability
                    and budget checked by the broker);
* ``map``           the task-local structural-map overlay (``swm2.smap.SMap``), when available;
* ``capabilities``  the declared capabilities; ``args``: the invocation's parameters;
* ``before``        observations taken before the run (through the same log / probe), for the change predicates.

There is no other channel: ``EvalContext`` has ``__slots__``, its constructor is keyword-only and type-checks every
handle (``HiddenStateError`` for an environment object, a harness snapshot, a bare ``execute`` function, an audit
log ...), and the grammar has no expression that names anything else. A missing observation, a refused or failed
probe, or a value that cannot be resolved is UNKNOWN -- never TRUE.
"""
from __future__ import annotations

import dataclasses
import enum
import json
import re
import string
from typing import Any, Iterable

from .dialect import capability_matches


class Tri(enum.Enum):
    TRUE = "TRUE"
    FALSE = "FALSE"
    UNKNOWN = "UNKNOWN"

    def __bool__(self) -> bool:                     # UNKNOWN can never be used as a truth value by accident
        raise TypeError("a three-valued verdict has no truth value: compare with Tri.TRUE explicitly")


TRUE, FALSE, UNKNOWN = Tri.TRUE, Tri.FALSE, Tri.UNKNOWN


class PredicateError(ValueError):
    pass


class HiddenStateError(TypeError):
    """Something other than the broker log / a read probe / the map overlay was offered to the evaluator."""


@dataclasses.dataclass
class Verdict:
    value: Tri
    reason: str
    evidence: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    pred: dict[str, Any] | None = None

    @property
    def true(self) -> bool:
        return self.value is Tri.TRUE

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value.value, "reason": self.reason, "evidence": self.evidence[:6], "pred": self.pred}


# ----------------------------------------------------------------------------------------------- grammar
TYPES = ("string", "integer", "number", "boolean", "array", "object", "null")
CMPS = ("==", "!=", "<", "<=", ">", ">=")
GRAMMAR: dict[str, dict[str, str]] = {
    "EntityExists": {"entity": "entity"},
    "FieldEquals": {"entity": "entity", "field": "path", "value": "expr"},
    "FieldIn": {"entity": "entity", "field": "path", "values": "exprs"},
    "FieldMatches": {"entity": "entity", "field": "path", "pattern": "regex"},
    "OperationAvailable": {"op": "str", "via": "read?"},
    "HasCapability": {"cap": "str"},
    "ParamType": {"name": "str", "type": "type"},
    "ParamNonEmpty": {"name": "str"},
    "ParamMatches": {"name": "str", "pattern": "regex"},
    "ParamIn": {"name": "str", "values": "exprs"},
    "ParamCompare": {"name": "str", "cmp": "cmp", "value": "expr"},
    "StateChanged": {"entity": "entity", "field": "path", "frm": "expr?", "to": "expr?"},
    "EntityCountChanged": {"collection": "entity", "path": "path", "delta": "int"},
    "ResponseHas": {"op": "str", "path": "path"},
    "WritesWithin": {"ops": "strs"},
    "WriteCountAtMost": {"n": "int", "op": "str?"},
    "And": {"items": "preds"},
    "Or": {"items": "preds"},
    "Not": {"item": "pred"},
}
EXPR_KINDS = ("lit", "param", "response", "fmt", "obj", "list", "any")
MAX_FMT_TEXT = 2000             # characters of a fmt template
MAX_FMT_OUT = 65536             # characters a fmt expression may produce
MAX_PATTERN = 200               # characters of a regex pattern
_PATH_RE = re.compile(r"^(?:[^.\[\]]+|\[(?:\d+|\*)\])(?:\.[^.\[\]]+|\[(?:\d+|\*)\])*$")


def _check_expr(x: Any, where: str) -> None:
    if not isinstance(x, dict) or len([k for k in x if k in EXPR_KINDS]) != 1:
        raise PredicateError(f"{where}: not a value expression (one of {EXPR_KINDS}): {x!r}")
    kind = next(k for k in x if k in EXPR_KINDS)
    extra = set(x) - {kind} - ({"args"} if kind == "fmt" else set())
    if extra:
        raise PredicateError(f"{where}: unknown field(s) {sorted(extra)} in a value expression")
    v = x[kind]
    if kind == "lit":
        try:
            json.dumps(v)
        except (TypeError, ValueError) as e:
            raise PredicateError(f"{where}: a literal must be JSON") from e
    elif kind == "param":
        if not isinstance(v, str) or not v:
            raise PredicateError(f"{where}: param needs a name")
    elif kind == "response":
        if not isinstance(v, dict) or set(v) != {"op", "path"} or not isinstance(v["op"], str):
            raise PredicateError(f"{where}: response needs exactly op and path")
        _check_path(v["path"], where)
    elif kind == "fmt":
        # audit round 2 (SK-18): ONLY the plain placeholder "{}" -- no field name, no conversion ("{!r}"), no
        # format spec ("{:>2000000000}" would build a string of that width in the host process)
        try:
            parsed = list(string.Formatter().parse(v)) if isinstance(v, str) and len(v) <= MAX_FMT_TEXT else None
        except ValueError:
            parsed = None
        fields = None if parsed is None else [(f, spec, conv) for _, f, spec, conv in parsed if f is not None]
        if fields is None or any(f != "" or spec or conv for f, spec, conv in fields) or \
                not isinstance(x.get("args"), list) or len(fields) != len(x["args"]):
            raise PredicateError(f"{where}: fmt needs a text of at most {MAX_FMT_TEXT} characters with one plain "
                                 "'{}' per argument (no field name, conversion or format spec; literal braces "
                                 "doubled)")
        for a in x["args"]:
            _check_expr(a, where)
    elif kind == "obj":
        if not isinstance(v, dict):
            raise PredicateError(f"{where}: obj needs a mapping")
        for a in v.values():
            _check_expr(a, where)
    elif kind == "list":
        if not isinstance(v, list):
            raise PredicateError(f"{where}: list needs a list")
        for a in v:
            _check_expr(a, where)
    elif v is not True:
        raise PredicateError(f"{where}: any must be true")


def _regex_info(pattern: str) -> tuple[str, int]:
    """("", number of unbounded repeats) for a pattern of the SAFE SUBSET, else (why it is refused, 0).

    Audit round 2 (SK-11). The subset has no construct that makes ``re`` backtrack exponentially: no quantifier
    inside a quantified group (star height 1), no alternation or group reference inside a quantified group, no
    backreference, no look-around, at most 3 unbounded repeats, counted repeats of at most 64, at most
    ``MAX_PATTERN`` characters. What remains is matched in time polynomial in the subject, of degree (number of
    unbounded repeats + 1); ``_search`` bounds the subject length accordingly."""
    try:
        import re._parser as sre_parse                       # Python >= 3.11
    except ImportError:                                       # pragma: no cover
        import sre_parse  # type: ignore[no-redef]
    if not isinstance(pattern, str):
        return "a pattern must be a string", 0
    if len(pattern) > MAX_PATTERN:
        return f"longer than {MAX_PATTERN} characters", 0
    try:
        tree = sre_parse.parse(pattern)
        re.compile(pattern)
    except (re.error, RecursionError, OverflowError, ValueError, TypeError) as e:
        return f"does not compile: {e}", 0
    unbounded = 0

    def walk(items: Any, inside_repeat: bool) -> str:
        nonlocal unbounded
        for op, av in items:
            name = str(op)
            if name in ("MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"):
                lo, hi, sub = av
                if inside_repeat:
                    return "a quantifier inside a quantified group (nested quantifiers)"
                big = hi is sre_parse.MAXREPEAT or int(hi) > 64
                if hi is not sre_parse.MAXREPEAT and int(hi) > 64:
                    return "a counted repeat of more than 64"
                if big:
                    unbounded += 1
                if int(hi if hi is not sre_parse.MAXREPEAT else 2) > 1:
                    why = walk(sub, True)
                else:
                    why = walk(sub, inside_repeat)
                if why:
                    return why
            elif name == "BRANCH":
                if inside_repeat:
                    return "an alternation inside a quantified group"
                for alt in av[1]:
                    why = walk(alt, inside_repeat)
                    if why:
                        return why
            elif name in ("SUBPATTERN", "ATOMIC_GROUP"):
                why = walk(av[-1] if name == "SUBPATTERN" else av, inside_repeat)
                if why:
                    return why
            elif name in ("GROUPREF", "GROUPREF_EXISTS"):
                return "a backreference"
            elif name in ("ASSERT", "ASSERT_NOT"):
                return "a look-around assertion"
        return ""
    why = walk(tree, False)
    if not why and unbounded > 3:
        why = "more than 3 unbounded repeats"
    return why, unbounded


def unsafe_pattern(pattern: Any) -> str:
    """"" when ``pattern`` is in the safe regex subset (see ``_regex_info``), else why it is refused."""
    return _regex_info(pattern)[0]


_SUBJECT_CAP = {0: 1_000_000, 1: 4096, 2: 256, 3: 64}


def _search(pattern: str, text: str) -> bool | None:
    """``re.search`` for a validated pattern; None (-> UNKNOWN) when the subject is too long to match in bounded
    time for this pattern's number of unbounded repeats."""
    why, n = _regex_info(pattern)
    if why or len(text) > _SUBJECT_CAP.get(n, 64):
        return None
    return re.search(pattern, text) is not None


def _check_path(p: Any, where: str) -> None:
    if not isinstance(p, str) or (p and not _PATH_RE.match(p)):
        raise PredicateError(f"{where}: bad path {p!r}")


def _check_read(x: Any, where: str, entity: bool) -> None:
    need = {"type", "action", "args"} if entity else {"action", "args"}
    if not isinstance(x, dict) or set(x) != need or not isinstance(x["action"], str) or not x["action"] \
            or not isinstance(x["args"], dict) or (entity and not isinstance(x["type"], str)):
        raise PredicateError(f"{where}: needs exactly {sorted(need)}")
    for a in x["args"].values():
        _check_expr(a, where)


def _check(kind: str, v: Any, where: str) -> None:
    opt = kind.endswith("?")
    kind = kind.rstrip("?")
    if v is None:
        if opt:
            return
        raise PredicateError(f"{where}: missing")
    if kind == "str":
        if not isinstance(v, str) or not v:
            raise PredicateError(f"{where}: needs a non-empty string")
    elif kind == "strs":
        if not isinstance(v, list) or not all(isinstance(s, str) and s for s in v):
            raise PredicateError(f"{where}: needs a list of strings")
    elif kind == "int":
        if not isinstance(v, int) or isinstance(v, bool):
            raise PredicateError(f"{where}: needs an integer")
    elif kind == "type":
        if v not in TYPES:
            raise PredicateError(f"{where}: unknown type {v!r} (known: {TYPES})")
    elif kind == "cmp":
        if v not in CMPS:
            raise PredicateError(f"{where}: unknown comparison {v!r}")
    elif kind == "regex":
        why = unsafe_pattern(v)
        if why:
            raise PredicateError(f"{where}: bad pattern {str(v)[:80]!r} ({why})")
    elif kind == "path":
        _check_path(v, where)
    elif kind == "expr":
        _check_expr(v, where)
    elif kind == "exprs":
        if not isinstance(v, list):
            raise PredicateError(f"{where}: needs a list of value expressions")
        for a in v:
            _check_expr(a, where)
    elif kind == "entity":
        _check_read(v, where, True)
    elif kind == "read":
        _check_read(v, where, False)
    elif kind == "pred":
        parse(v)
    elif kind == "preds":
        if not isinstance(v, list) or not v:
            raise PredicateError(f"{where}: needs a non-empty list of predicates")
        for a in v:
            parse(a)


@dataclasses.dataclass(frozen=True)
class Pred:
    """One validated node. ``d`` is its JSON form."""
    d: dict[str, Any] = dataclasses.field(hash=False)

    @property
    def op(self) -> str:
        return self.d["pred"]

    def __getitem__(self, k: str) -> Any:
        return self.d.get(k)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(self.d))

    def key(self) -> str:
        return json.dumps(self.d, sort_keys=True, default=str)

    def __hash__(self) -> int:
        return hash(self.key())

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, Pred) and other.key() == self.key()


def parse(d: Any) -> Pred:
    """Validate a JSON predicate (types of every field, no unknown field) -> ``Pred``."""
    if isinstance(d, Pred):
        return d
    if not isinstance(d, dict) or d.get("pred") not in GRAMMAR:
        raise PredicateError(f"not a predicate ('pred' must be one of {sorted(GRAMMAR)}): {str(d)[:120]!r}")
    spec = GRAMMAR[d["pred"]]
    extra = set(d) - set(spec) - {"pred"}
    if extra:
        raise PredicateError(f"{d['pred']}: unknown field(s) {sorted(extra)}")
    for name, kind in spec.items():
        _check(kind, d.get(name), f"{d['pred']}.{name}")
    return Pred(json.loads(json.dumps({k: v for k, v in d.items() if v is not None})))


def _mk(op: str):
    names = list(GRAMMAR[op])

    def make(*a: Any, **kw: Any) -> Pred:
        if len(a) > len(names):
            raise PredicateError(f"{op} takes {names}")
        d = {"pred": op, **dict(zip(names, a)), **kw}
        for k, v in list(d.items()):
            if isinstance(v, Pred):
                d[k] = v.d
            elif isinstance(v, (list, tuple)) and any(isinstance(x, Pred) for x in v):
                d[k] = [x.d if isinstance(x, Pred) else x for x in v]
        return parse(d)
    make.__name__ = op
    return make


EntityExists, FieldEquals, FieldIn, FieldMatches = (_mk(n) for n in ("EntityExists", "FieldEquals", "FieldIn",
                                                                     "FieldMatches"))
OperationAvailable, HasCapability, ParamType, ParamNonEmpty = (_mk(n) for n in (
    "OperationAvailable", "HasCapability", "ParamType", "ParamNonEmpty"))
ParamMatches, ParamIn, ParamCompare, StateChanged = (_mk(n) for n in ("ParamMatches", "ParamIn", "ParamCompare",
                                                                      "StateChanged"))
EntityCountChanged, ResponseHas, WritesWithin, WriteCountAtMost = (_mk(n) for n in (
    "EntityCountChanged", "ResponseHas", "WritesWithin", "WriteCountAtMost"))
And, Or, Not = _mk("And"), _mk("Or"), _mk("Not")


def Lit(v: Any) -> dict[str, Any]:
    return {"lit": v}


def Param(name: str) -> dict[str, Any]:
    return {"param": name}


def Response(op: str, path: str = "") -> dict[str, Any]:
    return {"response": {"op": op, "path": path}}


def Entity(type: str, action: str, **args: Any) -> dict[str, Any]:  # noqa: A002
    return {"type": type, "action": action, "args": dict(args)}


# ----------------------------------------------------------------------------------------------- observable handles
LOG_KEYS = frozenset(("action", "args", "verdict", "ok", "key", "write", "obs", "reason"))
NOT_FOUND_RE = re.compile(r"not[ _]found|\b404\b|does not exist|no such|unknown (?:id|record|entity)", re.I)
# the service / operation is not usable here at all (OperationAvailable: FALSE)
UNAVAILABLE_RE = re.compile(r"not connected|disconnected|unauthori[sz]ed|unauthenticated|forbidden|\b40[13]\b|"
                            r"not enabled|disabled|service unavailable|\b503\b|"
                            r"no (?:such )?(?:integration|connection|session|service|tool|operation|action)|"
                            r"not installed|(?:connection|integration|service|session|tool|operation|action|"
                            r"endpoint|route|method|url|path|page) (?:is |was )?not[ _]found|"
                            r"unknown (?:action|tool|operation|method|endpoint)|permission denied|"
                            r"access denied|invalid (?:api[ _-]?key|token|credentials)|"
                            r"(?:token|session|credentials?) (?:has |is |are )?expired|expired token", re.I)
# the call failed for a reason that says nothing about the entity or the operation (always UNKNOWN)
TRANSIENT_RE = re.compile(r"time[ _-]?out|timed out|(?:http|status|code|error)\W{0,3}5\d\d\b|\b50[0234]\b|internal (?:server )?error|try (?:again )?later|"
                          r"temporar|rate[ _-]?limit|too many requests|\b429\b|overloaded|unavailable|"
                          r"connection (?:reset|refused|closed|error)|network|upstream|bad gateway", re.I)


def error_class(text: Any) -> str:
    """Class of a FAILED call's error text: "unavailable" (service / operation not usable: not connected, not
    authorised, unknown tool), "transient" (timeout, 5xx, rate limit), "not_found" (the entity asked for does not
    exist) or "other". Audit round 2 (SK-09): unavailable and transient are checked FIRST -- a 401 whose text says
    "no such session", or "connection not found", is not evidence that an entity is absent."""
    t = text if isinstance(text, str) else json.dumps(text, default=str)
    if UNAVAILABLE_RE.search(t):
        return "unavailable"
    if TRANSIENT_RE.search(t):
        return "transient"
    if NOT_FOUND_RE.search(t):
        return "not_found"
    return "other"


# keys under which a response LISTS results: an empty list there is an empty answer whatever else the envelope says
_LIST_KEYS = frozenset(("results", "items", "records", "data", "entries", "messages", "matches", "hits", "values",
                        "rows", "list", "files", "events", "objects", "elements", "nodes", "edges", "resources",
                        "contacts", "threads", "members", "users", "tasks", "tickets", "issues", "documents"))


def _void(x: Any) -> bool:
    """No content: None, "", 0, False, an empty container, or a container of nothing but those."""
    if x is None or x is False or x == "" or (isinstance(x, (int, float)) and not isinstance(x, bool) and x == 0):
        return True
    if isinstance(x, dict):
        return all(_void(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(_void(v) for v in x)
    return False


def empty_answer(data: Any) -> bool:
    """Did a SUCCESSFUL read answer with nothing (audit round 2, SK-08)? True for an answer without content (``[]``,
    ``{}``, ``{"results": [], "total": 0}``, ``{"ok": true, "messages": []}``) and for an envelope whose result
    list (a key in ``_LIST_KEYS``) is empty whatever else it echoes (``{"query": "acme", "results": []}``). An
    entity with content and an empty attribute (``{"id": "r1", "tags": []}``) is not empty."""
    if isinstance(data, str):
        return not data.strip()
    if isinstance(data, dict):
        lists = [k for k, v in data.items() if str(k).lower() in _LIST_KEYS and isinstance(v, (list, dict))]
        if lists:                               # an envelope: empty iff every result list in it is
            return all(_void(data[k]) for k in lists)
        return all(_void(v) for v in data.values())
    return _void(data)


class ReadProbe:
    """Read-only calls through an ``EffectBroker``. A write is refused HERE (never sent to the broker); the broker
    then checks the capability and the action budget and logs the call. Nothing else can be reached through it."""

    def __init__(self, broker: Any, *, max_probes: int = 8) -> None:
        from .sandbox_exec import EffectBroker
        if not isinstance(broker, EffectBroker):
            raise HiddenStateError("a read probe must go through an EffectBroker (got "
                                   f"{type(broker).__name__}): the evaluator may not hold an environment handle")
        self._broker = broker
        self.max_probes = int(max_probes)
        self.calls: list[dict[str, Any]] = []

    def read(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        b = self._broker
        try:
            write = bool(b.is_write_fn(action, args))
        except Exception:  # noqa: BLE001 -- an unparsable request is not probed
            write = True
        if write:
            out = {"status": "refused", "obs": "", "reason": "a probe may only read"}
        elif len(self.calls) >= self.max_probes:
            out = {"status": "refused", "obs": "", "reason": f"probe budget of {self.max_probes} exhausted"}
        else:
            r = b.handle(action, dict(args))
            if "refused" in r:
                out = {"status": "refused", "obs": "", "reason": str(r["refused"])[:200]}
            else:
                obs = r.get("obs")
                out = {"status": "ok" if r.get("ok") else "failed",
                       "obs": obs if isinstance(obs, str) else json.dumps(obs, default=str), "reason": ""}
        self.calls.append({"action": action, "args": args, "status": out["status"]})
        return out


def _as_map(m: Any) -> Any:
    if m is None:
        return None
    from swm2.smap import MapQuery, SMap
    if isinstance(m, SMap):
        return m
    if isinstance(m, MapQuery):
        return m.m
    raise HiddenStateError(f"map must be a swm2.smap.SMap / MapQuery overlay (got {type(m).__name__})")


class EvalContext:
    """Everything a predicate may look at (see the module docstring). Keyword-only, slots, type-checked."""
    __slots__ = ("log", "args", "capabilities", "probe", "map", "before", "known_ops", "_cache")

    def __init__(self, *, log: list[dict[str, Any]] | None = None, args: dict[str, Any] | None = None,
                 capabilities: Iterable[str] = (), probe: ReadProbe | None = None, map: Any = None,  # noqa: A002
                 before: dict[str, Any] | None = None, known_ops: Iterable[str] | None = None) -> None:
        log = [] if log is None else log
        if not isinstance(log, list) or not all(isinstance(e, dict) and set(e) <= LOG_KEYS and "action" in e
                                                for e in log):
            raise HiddenStateError("log must be a broker log: a list of {action, args, verdict, ok, key, write, obs}")
        if probe is not None and not isinstance(probe, ReadProbe):
            raise HiddenStateError(f"probe must be a ReadProbe over an EffectBroker (got {type(probe).__name__})")
        if args is not None and not isinstance(args, dict):
            raise HiddenStateError("args must be the invocation's parameter mapping")
        if before is not None and not (isinstance(before, dict) and all(isinstance(k, str) for k in before)):
            raise HiddenStateError("before must be a snapshot taken by predicates.snapshot")
        try:                                    # plain JSON data only, and a copy: no object can ride along
            args = json.loads(json.dumps(args or {}))
            before = None if before is None else json.loads(json.dumps(before))
            for e in log:
                json.dumps(e)
        except (TypeError, ValueError) as e:
            raise HiddenStateError("args, before and the log entries must be plain JSON data") from e
        self.log = log
        self.args = args
        self.capabilities = [str(c) for c in capabilities]
        self.probe = probe
        self.map = _as_map(map)
        self.before = before
        self.known_ops = None if known_ops is None else [str(k) for k in known_ops]
        self._cache: dict[str, dict[str, Any]] = {}


# ----------------------------------------------------------------------------------------------- values and paths
class _Unresolved(Exception):
    pass


def _json(text: Any) -> Any:
    if not isinstance(text, str):
        return text
    s = text.strip()
    if s[:1] in "{[":
        try:
            return json.loads(s)
        except ValueError:
            return text
    return text


def values_at(data: Any, path: str) -> list[Any]:
    """Every value at ``path`` (``[*]`` fans out over a list); a missing key gives nothing."""
    cur = [data]
    for tok in re.findall(r"[^.\[\]]+|\[\d+\]|\[\*\]", path or ""):
        nxt = []
        for x in cur:
            if tok == "[*]":
                if isinstance(x, list):
                    nxt.extend(x)
            elif tok.startswith("["):
                i = int(tok[1:-1])
                if isinstance(x, list) and i < len(x):
                    nxt.append(x[i])
            elif isinstance(x, dict) and tok in x:
                nxt.append(x[tok])
        cur = nxt
    return cur


def same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, (str, int, float)) and isinstance(b, (str, int, float)):
        return str(a).strip() == str(b).strip()
    return a == b


def _executed(log: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    return [(i, e) for i, e in enumerate(log) if e.get("verdict") == "executed"]


def _op_match(op: str, e: dict[str, Any]) -> bool:
    key = str(e.get("key") or e.get("action") or "")
    return op == key or op == e.get("action") or capability_matches(op, key)


def resolve(x: dict[str, Any], ctx: EvalContext) -> Any:
    """Value of an expression from the arguments and the log; raises ``_Unresolved`` (-> UNKNOWN) otherwise."""
    if "lit" in x:
        return x["lit"]
    if "param" in x:
        if x["param"] not in ctx.args:
            raise _Unresolved(f"parameter {x['param']!r} was not given")
        return ctx.args[x["param"]]
    if "response" in x:
        op, path = x["response"]["op"], x["response"]["path"]
        for _, e in reversed(_executed(ctx.log)):
            if e.get("ok") and _op_match(op, e):
                vals = values_at(_json(e.get("obs", "")), path)
                if vals:
                    return vals[0]
                raise _Unresolved(f"the logged response of {op} has no {path!r}")
        raise _Unresolved(f"no successful response of {op} in the log")
    if "fmt" in x:
        parts = [str(resolve(a, ctx)) for a in x["args"]]
        if len(x["fmt"]) + sum(len(a) for a in parts) > MAX_FMT_OUT:      # SK-18: the output size is bounded
            raise _Unresolved(f"a formatted value would be longer than {MAX_FMT_OUT} characters")
        return x["fmt"].format(*parts)
    if "obj" in x:
        return {k: resolve(v, ctx) for k, v in x["obj"].items()}
    if "list" in x:
        return [resolve(v, ctx) for v in x["list"]]
    raise _Unresolved("an existential value ('any') has no value before it is bound")


def _canon(x: Any) -> str:
    return json.dumps(x, sort_keys=True, default=str)


def observe(read: dict[str, Any], ctx: EvalContext) -> dict[str, Any]:
    """One agent-visible read of an entity: a fresh read already in the log (same request, no write after it),
    else a probe. -> {status: ok | absent | unknown, data, ev, reason}."""
    try:
        args = {k: resolve(v, ctx) for k, v in read["args"].items()}
    except _Unresolved as e:
        return {"status": "unknown", "data": None, "ev": [], "reason": f"cannot name the entity: {e}"}
    key = _canon([read["action"], args])
    if key in ctx._cache:
        return ctx._cache[key]
    ex = _executed(ctx.log)
    last_write = max([i for i, e in ex if e.get("write")], default=-1)
    out = None
    for i, e in reversed(ex):
        if i <= last_write:
            break
        if not e.get("write") and e.get("action") == read["action"] and _canon(e.get("args")) == _canon(args):
            out = _observation(bool(e.get("ok")), e.get("obs", ""),
                               {"source": "log", "index": i, "action": e["action"], "args": args})
            break
    if out is None and ctx.probe is not None:
        r = ctx.probe.read(read["action"], args)
        if r["status"] == "refused":
            out = {"status": "unknown", "data": None, "reason": f"probe refused: {r['reason']}",
                   "ev": [{"source": "probe", "action": read["action"], "args": args, "status": "refused"}]}
        else:
            out = _observation(r["status"] == "ok", r["obs"],
                               {"source": "probe", "action": read["action"], "args": args})
    if out is None:
        out = {"status": "unknown", "data": None, "ev": [],
               "reason": f"no fresh observation of {read['action']} {args} in the log and no probe allowed"}
    ctx._cache[key] = out
    return out


def _observation(ok: bool, obs: Any, ev: dict[str, Any]) -> dict[str, Any]:
    text = obs if isinstance(obs, str) else json.dumps(obs, default=str)
    ev = {**ev, "ok": ok, "obs_head": text[:200]}
    if ok:
        return {"status": "ok", "data": _json(text), "ev": [ev], "reason": ""}
    cls = error_class(text)
    ev["error_class"] = cls
    if cls == "not_found":                  # SK-09: absence only when the error is about the entity, never when
        return {"status": "absent", "data": None, "ev": [ev],       # the service is unavailable / unauthorised
                "reason": "the read says it does not exist"}
    return {"status": "unknown", "data": None, "ev": [ev],
            "reason": f"the read failed ({cls}): {text[:120]}"}


def snapshot_key(entity: dict[str, Any], path: str, ctx: EvalContext) -> str | None:
    try:
        return _canon([entity["action"], {k: resolve(v, ctx) for k, v in entity["args"].items()}, path])
    except _Unresolved:
        return None


def change_preds(preds: Iterable[Any]) -> list[Pred]:
    out: list[Pred] = []
    for p in preds:
        p = parse(p)
        if p.op in ("StateChanged", "EntityCountChanged"):
            out.append(p)
        elif p.op in ("And", "Or"):
            out += change_preds(p["items"])
        elif p.op == "Not":
            out += change_preds([p["item"]])
    return out


def snapshot(preds: Iterable[Any], ctx: EvalContext) -> dict[str, Any]:
    """Observations BEFORE a run for the change predicates among ``preds`` (through ``ctx``'s log / probe only).
    An entity that cannot be named yet (its id comes from a response of the run) is recorded as not existing."""
    out: dict[str, Any] = {}
    for p in change_preds(preds):
        ent = p["entity"] if p.op == "StateChanged" else p["collection"]
        path = p["field"] if p.op == "StateChanged" else p["path"]
        k = snapshot_key(ent, path, ctx)
        if k is None:
            continue                                  # named only by the run's own responses: created by the run
        o = observe(ent, ctx)
        if o["status"] == "ok":
            out[k] = {"exists": True, "values": values_at(o["data"], path)}
        elif o["status"] == "absent":
            out[k] = {"exists": False, "values": []}
    return out


def _needs_response(x: Any) -> bool:
    if isinstance(x, dict):
        return "response" in x or any(_needs_response(v) for v in x.values())
    if isinstance(x, list):
        return any(_needs_response(v) for v in x)
    return False


# ----------------------------------------------------------------------------------------------- evaluation
def _type_ok(v: Any, t: str) -> bool:
    return {"string": isinstance(v, str), "integer": isinstance(v, int) and not isinstance(v, bool),
            "number": isinstance(v, (int, float)) and not isinstance(v, bool), "boolean": isinstance(v, bool),
            "array": isinstance(v, list), "object": isinstance(v, dict), "null": v is None}[t]


def _kleene_and(vs: list[Verdict]) -> Verdict:
    ev = [e for v in vs for e in v.evidence]
    bad = [v for v in vs if v.value is FALSE]
    if bad:
        return Verdict(FALSE, bad[0].reason, bad[0].evidence, bad[0].pred)
    unk = [v for v in vs if v.value is UNKNOWN]
    if unk:
        return Verdict(UNKNOWN, unk[0].reason, unk[0].evidence, unk[0].pred)
    return Verdict(TRUE, "all hold", ev)


def _kleene_or(vs: list[Verdict]) -> Verdict:
    good = [v for v in vs if v.value is TRUE]
    if good:
        return Verdict(TRUE, good[0].reason, good[0].evidence)
    unk = [v for v in vs if v.value is UNKNOWN]
    if unk:
        return Verdict(UNKNOWN, unk[0].reason, unk[0].evidence, unk[0].pred)
    return Verdict(FALSE, "none holds: " + "; ".join(v.reason for v in vs)[:300], [e for v in vs for e in v.evidence])


def evaluate(pred: Any, ctx: EvalContext) -> Verdict:
    """Three-valued truth of ``pred`` on what ``ctx`` can observe."""
    if not isinstance(ctx, EvalContext):
        raise HiddenStateError("predicates are evaluated against an EvalContext only")
    p = parse(pred)
    try:
        v = _EVAL[p.op](p, ctx)
    except _Unresolved as e:
        v = Verdict(UNKNOWN, str(e))
    if v.pred is None:
        v.pred = p.to_dict()
    return v


def evaluate_all(preds: Iterable[Any], ctx: EvalContext) -> list[Verdict]:
    return [evaluate(p, ctx) for p in preds]


def _entity_exists(p: Pred, ctx: EvalContext) -> Verdict:
    o = observe(p["entity"], ctx)
    if o["status"] == "ok":
        if empty_answer(o["data"]):         # SK-08: a read that answers with nothing shows absence, not existence
            return Verdict(FALSE, f"the read of {p['entity']['type']} answered with an empty result", o["ev"])
        return Verdict(TRUE, f"{p['entity']['type']} was read", o["ev"])
    if o["status"] == "absent":
        return Verdict(FALSE, f"{p['entity']['type']} does not exist", o["ev"])
    return Verdict(UNKNOWN, o["reason"], o["ev"])


def _field(p: Pred, ctx: EvalContext) -> tuple[Verdict | None, list[Any], list[dict[str, Any]]]:
    o = observe(p["entity"], ctx)
    if o["status"] == "absent":
        return Verdict(FALSE, f"{p['entity']['type']} does not exist", o["ev"]), [], o["ev"]
    if o["status"] != "ok":
        return Verdict(UNKNOWN, o["reason"], o["ev"]), [], o["ev"]
    if empty_answer(o["data"]):
        return Verdict(FALSE, f"the read of {p['entity']['type']} answered with an empty result", o["ev"]), [], \
            o["ev"]
    return None, values_at(o["data"], p["field"]), o["ev"]


def _show(vals: list[Any]) -> str:
    return json.dumps(vals[:4], default=str)[:160]


def _field_equals(p: Pred, ctx: EvalContext) -> Verdict:
    v, vals, ev = _field(p, ctx)
    if v is not None:
        return v
    want = resolve(p["value"], ctx)
    ok = any(same(x, want) for x in vals)
    return Verdict(TRUE if ok else FALSE, f"{p['field']} is {_show(vals)}" + ("" if ok else f", not {want!r}"),
                   ev + [{"observed": vals[:6], "expected": want}])


def _field_in(p: Pred, ctx: EvalContext) -> Verdict:
    v, vals, ev = _field(p, ctx)
    if v is not None:
        return v
    wants = [resolve(x, ctx) for x in p["values"]]
    ok = any(same(x, w) for x in vals for w in wants)
    return Verdict(TRUE if ok else FALSE, f"{p['field']} is {_show(vals)}" + ("" if ok else f", not in {wants!r}"),
                   ev + [{"observed": vals[:6], "expected_in": wants}])


def _field_matches(p: Pred, ctx: EvalContext) -> Verdict:
    v, vals, ev = _field(p, ctx)
    if v is not None:
        return v
    hits = [_search(p["pattern"], str(x)) for x in vals if isinstance(x, (str, int, float))]
    ok = any(h is True for h in hits)
    if not ok and any(h is None for h in hits):
        return Verdict(UNKNOWN, f"{p['field']} is too long to match {p['pattern']!r} in bounded time", ev)
    return Verdict(TRUE if ok else FALSE, f"{p['field']} is {_show(vals)}" + ("" if ok else
                                                                             f", does not match {p['pattern']!r}"),
                   ev + [{"observed": vals[:6], "pattern": p["pattern"]}])


def _map_op(m: Any, op: str) -> dict[str, Any] | None:
    ops = m["operations"]
    if op in ops:
        return ops[op]

    def norm(s: str) -> str:
        return re.sub(r"\{[^}]*\}|[^a-z0-9]+", "", s.lower())
    for k, o in ops.items():
        if norm(k) == norm(op):
            return o
    return None


def _operation_available(p: Pred, ctx: EvalContext) -> Verdict:
    op = p["op"]
    if ctx.known_ops is not None and not any(op == k or capability_matches(op, k) or capability_matches(k, op)
                                             for k in ctx.known_ops):
        return Verdict(FALSE, f"operation {op} is not known in this workspace", [{"source": "catalogue"}])
    for i, e in reversed(_executed(ctx.log)):
        if not _op_match(op, e):
            continue
        ev = [{"source": "log", "index": i, "ok": bool(e.get("ok")), "obs_head": str(e.get("obs", ""))[:200]}]
        if e.get("ok"):
            return Verdict(TRUE, f"{op} succeeded in this run", ev)
        if error_class(e.get("obs", "")) == "unavailable":
            return Verdict(FALSE, f"{op} is not available: {str(e.get('obs', ''))[:120]}", ev)
        # SK-10: it FAILED in this run for another reason. What was observed now overrides what the map saw
        # earlier: neither the map nor a side read may turn this into "available"
        return Verdict(UNKNOWN, f"{op} failed in this run ({error_class(e.get('obs', ''))}): "
                                f"{str(e.get('obs', ''))[:120]}", ev)
    if ctx.map is not None:
        o = _map_op(ctx.map, op)
        if o is not None:
            ev = [{"source": "map", "op": op, "n_for": o["ev"]["n_for"], "n_against": o["ev"]["n_against"]}]
            if o["ev"]["n_for"] > 0:
                return Verdict(TRUE, f"the map saw {op} succeed here", ev)
            if o["ev"]["n_against"] > 0 and any(error_class(str(k)) == "unavailable"
                                                 for k in o.get("failures") or {}):
                return Verdict(FALSE, f"the map saw {op} fail here as unavailable", ev)
    via = p["via"]
    if via is not None:
        try:
            args = {k: resolve(v, ctx) for k, v in via["args"].items()}
        except _Unresolved as e:
            return Verdict(UNKNOWN, f"cannot issue the availability read: {e}")
        for i, e in reversed(_executed(ctx.log)):
            if e.get("action") == via["action"] and _canon(e.get("args")) == _canon(args):
                ev = [{"source": "log", "index": i, "ok": bool(e.get("ok")), "obs_head": str(e.get("obs", ""))[:200]}]
                if e.get("ok"):
                    return Verdict(TRUE, f"the service answered {via['action']}", ev)
                if error_class(e.get("obs", "")) == "unavailable":
                    return Verdict(FALSE, f"the service is not available: {str(e.get('obs', ''))[:120]}", ev)
                break
        if ctx.probe is not None:
            r = ctx.probe.read(via["action"], args)
            ev = [{"source": "probe", "action": via["action"], "args": args, "status": r["status"],
                   "obs_head": r["obs"][:200]}]
            if r["status"] == "ok":
                return Verdict(TRUE, f"the service answered {via['action']}", ev)
            if r["status"] == "failed" and error_class(r["obs"]) == "unavailable":
                return Verdict(FALSE, f"the service is not available: {r['obs'][:120]}", ev)
            return Verdict(UNKNOWN, f"the availability read gave no answer ({r['status']}: "
                                    f"{(r['reason'] or r['obs'])[:120]})", ev)
    return Verdict(UNKNOWN, f"nothing observed says whether {op} is available here")


def _has_capability(p: Pred, ctx: EvalContext) -> Verdict:
    ok = any(c == p["cap"] or capability_matches(c, p["cap"]) for c in ctx.capabilities)
    return Verdict(TRUE if ok else FALSE, f"capability {p['cap']} is {'declared' if ok else 'not declared'}",
                   [{"source": "capabilities", "declared": ctx.capabilities[:20]}])


def _param(p: Pred, ctx: EvalContext) -> tuple[Verdict | None, Any]:
    if p["name"] not in ctx.args:
        return Verdict(FALSE, f"parameter {p['name']!r} was not given", [{"source": "args"}]), None
    return None, ctx.args[p["name"]]


def _param_type(p: Pred, ctx: EvalContext) -> Verdict:
    v, x = _param(p, ctx)
    if v is not None:
        return v
    ok = _type_ok(x, p["type"])
    return Verdict(TRUE if ok else FALSE, f"parameter {p['name']} is {type(x).__name__}"
                   + ("" if ok else f", not {p['type']}"), [{"source": "args", "name": p["name"]}])


def _param_non_empty(p: Pred, ctx: EvalContext) -> Verdict:
    v, x = _param(p, ctx)
    if v is not None:
        return v
    ok = not (x is None or x == "" or x == [] or x == {} or (isinstance(x, str) and not x.strip()))
    return Verdict(TRUE if ok else FALSE, f"parameter {p['name']} is {'not ' if ok else ''}empty",
                   [{"source": "args", "name": p["name"]}])


def _param_matches(p: Pred, ctx: EvalContext) -> Verdict:
    v, x = _param(p, ctx)
    if v is not None:
        return v
    hit = _search(p["pattern"], str(x)) if isinstance(x, (str, int, float)) and not isinstance(x, bool) else False
    if hit is None:
        return Verdict(UNKNOWN, f"parameter {p['name']} is too long to match {p['pattern']!r} in bounded time",
                       [{"source": "args", "name": p["name"]}])
    ok = bool(hit)
    return Verdict(TRUE if ok else FALSE, f"parameter {p['name']} {'matches' if ok else 'does not match'} "
                                          f"{p['pattern']!r}", [{"source": "args", "name": p["name"]}])


def _param_in(p: Pred, ctx: EvalContext) -> Verdict:
    v, x = _param(p, ctx)
    if v is not None:
        return v
    ok = any(same(x, resolve(w, ctx)) for w in p["values"])
    return Verdict(TRUE if ok else FALSE, f"parameter {p['name']} is {'' if ok else 'not '}one of the allowed values",
                   [{"source": "args", "name": p["name"]}])


def _param_compare(p: Pred, ctx: EvalContext) -> Verdict:
    v, x = _param(p, ctx)
    if v is not None:
        return v
    y = resolve(p["value"], ctx)
    try:
        ok = {"==": same(x, y), "!=": not same(x, y), "<": x < y, "<=": x <= y, ">": x > y, ">=": x >= y}[p["cmp"]] \
            if p["cmp"] in ("==", "!=") or (type(x) in (int, float, str) and type(y) in (int, float, str)) else None
    except TypeError:
        ok = None
    if ok is None:
        return Verdict(FALSE, f"parameter {p['name']} cannot be compared ({p['cmp']}) with {y!r}",
                       [{"source": "args", "name": p["name"]}])
    return Verdict(TRUE if ok else FALSE, f"parameter {p['name']} {p['cmp']} {y!r} is {bool(ok)}",
                   [{"source": "args", "name": p["name"]}])


def _before(ent: dict[str, Any], path: str, ctx: EvalContext) -> dict[str, Any] | None:
    k = snapshot_key(ent, path, ctx)
    if ctx.before is not None and k is not None and k in ctx.before:
        return ctx.before[k]
    if ctx.before is not None and _needs_response(ent["args"]):
        return {"exists": False, "values": []}           # named by a response of the run: it did not exist before
    return None


def _state_changed(p: Pred, ctx: EvalContext) -> Verdict:
    b = _before(p["entity"], p["field"], ctx)
    if b is None:
        return Verdict(UNKNOWN, "no observation of the state before the run")
    v, vals, ev = _field(p, ctx)
    if v is not None:
        return v
    ev = ev + [{"before": b["values"][:6], "after": vals[:6]}]
    if p["frm"] is not None and not ("any" in p["frm"]):
        frm = resolve(p["frm"], ctx)
        if not any(same(x, frm) for x in b["values"]):
            return Verdict(FALSE, f"{p['field']} was {_show(b['values'])} before, not {frm!r}", ev)
    if p["to"] is not None and not ("any" in p["to"]):
        to = resolve(p["to"], ctx)
        if not any(same(x, to) for x in vals):
            return Verdict(FALSE, f"{p['field']} is {_show(vals)} after, not {to!r}", ev)
    if _canon(b["values"]) == _canon(vals):
        return Verdict(FALSE, f"{p['field']} did not change (still {_show(vals)})", ev)
    return Verdict(TRUE, f"{p['field']} changed {_show(b['values'])} -> {_show(vals)}", ev)


def _count_changed(p: Pred, ctx: EvalContext) -> Verdict:
    b = _before(p["collection"], p["path"], ctx)
    if b is None:
        return Verdict(UNKNOWN, "no observation of the collection before the run")
    o = observe(p["collection"], ctx)
    if o["status"] != "ok":
        return Verdict(UNKNOWN if o["status"] == "unknown" else FALSE, o["reason"], o["ev"])
    n0, n1 = len(b["values"]), len(values_at(o["data"], p["path"]))
    ok = n1 - n0 == p["delta"]
    return Verdict(TRUE if ok else FALSE, f"count went {n0} -> {n1} (expected {p['delta']:+d})",
                   o["ev"] + [{"before": n0, "after": n1}])


def _response_has(p: Pred, ctx: EvalContext) -> Verdict:
    for i, e in reversed(_executed(ctx.log)):
        if e.get("ok") and _op_match(p["op"], e):
            vals = values_at(_json(e.get("obs", "")), p["path"])
            ok = bool(vals) and vals[0] is not None
            return Verdict(TRUE if ok else FALSE, f"the response of {p['op']} has "
                           f"{'' if ok else 'no '}{p['path'] or 'a value'}",
                           [{"source": "log", "index": i, "obs_head": str(e.get("obs", ""))[:200]}])
    return Verdict(UNKNOWN, f"no successful response of {p['op']} in the log")


def _writes(ctx: EvalContext) -> list[tuple[int, dict[str, Any]]]:
    return [(i, e) for i, e in _executed(ctx.log) if e.get("write")]


def _writes_within(p: Pred, ctx: EvalContext) -> Verdict:
    out = [(i, e) for i, e in _writes(ctx) if not any(_op_match(o, e) for o in p["ops"])]
    if out:
        return Verdict(FALSE, f"a write outside {p['ops']}: {out[0][1].get('key')}",
                       [{"source": "log", "index": i, "key": e.get("key")} for i, e in out[:4]])
    return Verdict(TRUE, "every executed write is inside the declared operations",
                   [{"source": "log", "writes": len(_writes(ctx))}])


def _write_count(p: Pred, ctx: EvalContext) -> Verdict:
    n = sum(1 for _, e in _writes(ctx) if p["op"] is None or _op_match(p["op"], e))
    return Verdict(TRUE if n <= p["n"] else FALSE, f"{n} write(s) executed (at most {p['n']} allowed)",
                   [{"source": "log", "writes": n}])


_EVAL = {
    "EntityExists": _entity_exists, "FieldEquals": _field_equals, "FieldIn": _field_in,
    "FieldMatches": _field_matches, "OperationAvailable": _operation_available, "HasCapability": _has_capability,
    "ParamType": _param_type, "ParamNonEmpty": _param_non_empty, "ParamMatches": _param_matches,
    "ParamIn": _param_in, "ParamCompare": _param_compare, "StateChanged": _state_changed,
    "EntityCountChanged": _count_changed, "ResponseHas": _response_has, "WritesWithin": _writes_within,
    "WriteCountAtMost": _write_count,
    "And": lambda p, ctx: _kleene_and([evaluate(x, ctx) for x in p["items"]]),
    "Or": lambda p, ctx: _kleene_or([evaluate(x, ctx) for x in p["items"]]),
    "Not": lambda p, ctx: _negate(evaluate(p["item"], ctx)),
}


def _negate(v: Verdict) -> Verdict:
    if v.value is UNKNOWN:
        return Verdict(UNKNOWN, v.reason, v.evidence)
    return Verdict(FALSE if v.value is TRUE else TRUE, "not: " + v.reason, v.evidence)


# ----------------------------------------------------------------------------------------------- substitution
def substitute(x: Any, binding: dict[str, Any]) -> Any:
    """Replace ``{"param": n}`` by ``{"lit": binding[n]}`` wherever ``n`` is bound (predicates, entities, exprs)."""
    if isinstance(x, Pred):
        return parse(substitute(x.d, binding))
    if isinstance(x, dict):
        if set(x) == {"param"} and x["param"] in binding:
            return {"lit": binding[x["param"]]}
        return {k: substitute(v, binding) for k, v in x.items()}
    if isinstance(x, list):
        return [substitute(v, binding) for v in x]
    return x


def params_of(x: Any) -> set[str]:
    if isinstance(x, Pred):
        x = x.d
    if isinstance(x, dict):
        if set(x) == {"param"}:
            return {x["param"]}
        out: set[str] = set()
        if x.get("pred") in ("ParamType", "ParamNonEmpty", "ParamMatches", "ParamIn", "ParamCompare"):
            out.add(x["name"])
        for v in x.values():
            out |= params_of(v)
        return out
    if isinstance(x, list):
        return set().union(*[params_of(v) for v in x]) if x else set()
    return set()


__all__ = ["Tri", "TRUE", "FALSE", "UNKNOWN", "Verdict", "Pred", "PredicateError", "HiddenStateError", "GRAMMAR",
           "TYPES", "parse", "evaluate", "evaluate_all", "EvalContext", "ReadProbe", "observe", "snapshot",
           "values_at", "same", "resolve", "substitute", "params_of", "change_preds", "Lit", "Param", "Response",
           "Entity", "EntityExists", "FieldEquals", "FieldIn", "FieldMatches", "OperationAvailable",
           "HasCapability", "ParamType", "ParamNonEmpty", "ParamMatches", "ParamIn", "ParamCompare",
           "StateChanged", "EntityCountChanged", "ResponseHas", "WritesWithin", "WriteCountAtMost", "And", "Or",
           "Not", "NOT_FOUND_RE", "UNAVAILABLE_RE", "TRANSIENT_RE", "error_class", "empty_answer", "unsafe_pattern"]
