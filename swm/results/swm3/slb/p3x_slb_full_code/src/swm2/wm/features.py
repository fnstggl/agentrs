"""Observable-state tracking for JSON tool/API environments (LLM-free, environment-agnostic).

``EpisodeState`` is the observable-state tracker of ARCHITECTURE_V2 §5.1: an entity store built only from what tool
calls returned in the current episode. It turns each step into a :class:`~swm2.wm.records.Transition`:

* entity type and id are inferred from the call and the returned object (``get_case_details`` -> ``case``; a write
  action that returns an order JSON is recognised as the known ``order`` entity by its ``order_id``);
* the *pre-state features* of a step are the flattened scalar attributes of the most recently observed entity of
  each type (``case.amount``, ``account.standing``), entity counts (``#payee``), plus **dereferenced argument
  features**: when an argument value names an object seen earlier (``leg=2`` -> the ``legs`` element with
  ``leg == 2``; ``item_ids=[X]`` -> the variant keyed ``X``), that object's scalars become ``arg.<name>.<attr>``, and
  one more hop follows ``*_id`` fields to known entities (``arg.leg.payee.jurisdiction``);
* outcome fields: ``status`` (ok / masked error class), ``shape`` (return shape), and ``effect:<entity>.<attr>``
  when a returned object shows a known entity changed.

Nothing here knows any benchmark's rules; the only conventions used are generic API naming (``get_``/``_details``,
``*_id`` keys). They are documented in ``P2_predictive_wm.md`` as adapter assumptions.
"""
from __future__ import annotations

import datetime as _dt
import json
import re
from typing import Any, Callable

from .records import Query, flatten_args

READ_PREFIXES = ("get_", "find_", "list_", "search_", "read_", "lookup_", "fetch_", "view_", "show_", "check_",
                 "query_", "count_", "describe_")
_STRIP_SUFFIX = ("_details", "_detail", "_info", "_record", "_data", "_profile")
_DATE_RE = re.compile(r"^\d{4}-\d{2}(-\d{2})?([T ]\d{2}:\d{2}(:\d{2})?)?")
_NUM_TOKEN = re.compile(r"^[-+]?\$?\d[\d,]*(\.\d+)?%?$")
_HAS_DIGIT = re.compile(r"\d")


def is_read_action(action: str) -> bool:
    """Default read-vs-write rule, by action-name prefix (SLB-style tool names). Environments whose action keys do
    not follow it (AppWorld ``app.api`` keys) pass their own classifier: ``WorldModel(is_read=...)``,
    ``WMPlugin(is_read=...)``, ``EpisodeState(is_read=...)``."""
    return action.startswith(READ_PREFIXES) or action in ("read_docs",)


def value_kind(v: Any) -> str:
    """Shape-level kind of a scalar: num | bool | null | cat | id | date | text."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "num"
    if isinstance(v, str):
        if _DATE_RE.match(v):
            return "date"
        if _HAS_DIGIT.search(v):
            return "id"
        if len(v) > 32 or " " in v.strip():
            return "text"
        return "cat"
    return "text"


def date_ordinal(v: str) -> int | None:
    m = _DATE_RE.match(v)
    if not m:
        return None
    s = m.group(0)[:10]
    try:
        if len(s) == 7:
            return _dt.date.fromisoformat(s + "-01").toordinal()
        return _dt.date.fromisoformat(s).toordinal()
    except ValueError:
        return None


def flatten(obj: Any, prefix: str = "", out: dict[str, Any] | None = None, depth: int = 0,
            max_depth: int = 3) -> dict[str, Any]:
    """Flatten JSON into scalar features. Lists -> ``#len``; id-keyed dicts -> ``#n``; dates -> extra ``#day``."""
    out = {} if out is None else out
    if isinstance(obj, dict):
        if depth >= max_depth:
            return out
        if obj and len(obj) >= 2 and all(_HAS_DIGIT.search(str(k)) for k in obj):  # e.g. variants keyed by id
            out[(prefix or "_") + "#n"] = len(obj)
            return out
        for k, v in obj.items():
            flatten(v, f"{prefix}.{k}" if prefix else str(k), out, depth + 1, max_depth)
    elif isinstance(obj, list):
        out[(prefix or "_") + "#len"] = len(obj)
    else:
        out[prefix or "_"] = obj
        if isinstance(obj, str) and _DATE_RE.match(obj):
            d = date_ordinal(obj)
            if d is not None:
                out[(prefix or "_") + "#day"] = d
    return out


def mask_text(s: str, limit: int = 90) -> str:
    """Replace identifiers and numbers with placeholders so that text outcomes form reusable templates."""
    toks = []
    for tok in re.split(r"(\s+)", s.strip()):
        core = tok.strip("()[]{},.;:'\"")
        if not core or tok.isspace():
            toks.append(tok)
        elif _NUM_TOKEN.match(core):
            toks.append(tok.replace(core, "<N>"))
        elif _HAS_DIGIT.search(core):
            toks.append(tok.replace(core, "<ID>"))
        else:
            toks.append(tok)
    out = re.sub(r"\s+", " ", "".join(toks))
    return out[:limit]


def parse_obs(obs: str) -> Any:
    s = (obs or "").strip()
    if s[:1] in "{[":
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return None
    return None


def classify_obs(obs: str) -> tuple[str, str, Any]:
    """-> (status, shape, parsed JSON or None). status is "ok" or "err:<template>"."""
    s = (obs or "").strip()
    parsed = parse_obs(s)
    low = s.lower()
    if low.startswith("error") or low.startswith("not executed") or low.startswith("traceback"):
        return "err:" + mask_text(s, 60), "text:" + mask_text(s, 60), parsed
    if isinstance(parsed, dict):
        if "error" in parsed and len(parsed) <= 3:
            return "err:" + mask_text(str(parsed.get("error")), 60), "obj{error}", parsed
        return "ok", "obj{" + ",".join(sorted(map(str, parsed.keys())))[:200] + "}", parsed
    if isinstance(parsed, list):
        return "ok", "list", parsed
    return "ok", "text:" + mask_text(s, 80), None


def entity_name(action: str) -> str:
    name = action
    for p in READ_PREFIXES:
        if name.startswith(p):
            name = name[len(p):]
            break
    for s in _STRIP_SUFFIX:
        if name.endswith(s):
            name = name[: -len(s)]
            break
    name = re.sub(r"_by_.*$", "", name)
    return name or action


def _scalar_args(args: dict[str, Any]) -> list[tuple[str, Any]]:
    out = []
    for k, v in (args or {}).items() if isinstance(args, dict) else []:
        if isinstance(v, list):
            if v and not isinstance(v[0], (dict, list)):
                out.append((k, v[0]))
        elif not isinstance(v, dict):
            out.append((k, v))
    return out


def _key_matches(key: str, arg: str) -> bool:
    if key == arg:
        return True
    a = arg[:-1] if arg.endswith("s") else arg  # item_ids -> item_id
    return key == a or (len(key) >= 3 and (a.endswith("_" + key) or key.endswith("_" + a)))


class EpisodeState:
    """Entity store for one episode, built from observations only."""

    def __init__(self, t: float | None = None, is_read: Callable[[str], bool] | None = None) -> None:
        self.t = t
        self.is_read = is_read or is_read_action  # the environment's read-vs-write classifier (default: name prefix)
        self.flat: dict[str, dict[str, dict[str, Any]]] = {}  # type -> id -> flat attrs
        self.raw: dict[str, dict[str, Any]] = {}  # type -> id -> raw JSON object
        self.last: dict[str, str] = {}  # type -> most recently observed id
        self.order: list[tuple[str, str]] = []  # observation order (most recent last)
        self.scalars: dict[str, Any] = {}  # ret.<action> -> scalar return (e.g. a looked-up id)

    # ------------------------------------------------------------------ entity identification
    def _identify(self, action: str, obj: dict[str, Any], args: dict[str, Any]) -> tuple[str, str]:
        """Entity type and id of a returned object. Order of evidence: the action's own entity name
        (``get_case_details`` + ``case_id``); a known entity whose id is an argument of the call (a write acting
        on it); a known entity whose ``<type>_id`` comes first in the object (its own key, not a foreign key);
        then a generic ``id``; then the first ``*_id`` key."""
        name = entity_name(action)
        if f"{name}_id" in obj and not isinstance(obj[f"{name}_id"], (dict, list)):
            return name, str(obj[f"{name}_id"])
        argvals = {str(v) for _, v in _scalar_args(args)}
        known = [(k[:-3], str(v)) for k, v in obj.items()
                 if isinstance(k, str) and k.endswith("_id") and not isinstance(v, (dict, list))
                 and str(v) in self.flat.get(k[:-3], {})]
        for typ, eid in known:
            if eid in argvals:
                return typ, eid
        if known:
            return known[0]
        if "id" in obj and not isinstance(obj["id"], (dict, list)):
            return name, str(obj["id"])
        for k, v in obj.items():
            if isinstance(k, str) and k.endswith("_id") and str(v) in argvals:
                return k[:-3], str(v)
        for k, v in obj.items():
            if isinstance(k, str) and k.endswith("_id") and not isinstance(v, (dict, list)):
                return k[:-3], str(v)
        return name, json.dumps(args, sort_keys=True, default=str)[:80]

    def _recency(self, typ: str) -> int:
        for i in range(len(self.order) - 1, -1, -1):
            if self.order[i][0] == typ:
                return i
        return -1

    # ------------------------------------------------------------------ updates
    def observe(self, action: str, args: dict[str, Any], obs: str) -> dict[str, Any]:
        """Record an observation. Returns ``effect:*`` fields for any change to an already-known entity."""
        status, _shape, parsed = classify_obs(obs)
        effects: dict[str, Any] = {}
        if status != "ok":
            return effects
        objs: list[dict[str, Any]] = []
        if isinstance(parsed, dict):
            objs = [parsed]
        elif isinstance(parsed, list):
            objs = [o for o in parsed[:50] if isinstance(o, dict)]
        elif obs is not None and obs.strip() and not obs.strip().startswith(("{", "[")) and self.is_read(action):
            if action != "read_docs" and len(obs.strip()) <= 80:
                self.scalars[f"ret.{action}"] = obs.strip()
        for obj in objs:
            typ, eid = self._identify(action, obj, args)
            new_flat = flatten(obj)
            old = self.flat.get(typ, {}).get(eid)
            if old is not None:
                for k, v in new_flat.items():
                    if k.endswith("#day"):
                        continue
                    if k.endswith("#len") or k.endswith("#n"):
                        ov = old.get(k)
                        if isinstance(ov, int) and isinstance(v, int) and v != ov:
                            effects[f"effect:{typ}.{k}"] = f"{v - ov:+d}"
                    elif old.get(k, "<absent>") != v and not isinstance(v, (dict, list)):
                        effects[f"effect:{typ}.{k}"] = v
            self.flat.setdefault(typ, {})[eid] = new_flat
            self.raw.setdefault(typ, {})[eid] = obj
            self.last[typ] = eid
            self.order.append((typ, eid))
        return effects

    # ------------------------------------------------------------------ features
    def features(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        f: dict[str, Any] = {}
        for typ, eid in self.last.items():
            for k, v in self.flat[typ][eid].items():
                f[f"{typ}.{k}"] = v
            f[f"#{typ}"] = len(self.flat[typ])
        f.update(self.scalars)
        for ak, av in _scalar_args(args):
            hit = self._deref(ak, av)
            if hit is None:
                continue
            for k, v in flatten(hit, max_depth=2).items():
                f[f"arg.{ak}.{k}"] = v
            for k, v in hit.items():  # hop 2: *_id -> known entity
                if isinstance(k, str) and k.endswith("_id") and not isinstance(v, (dict, list)):
                    typ2 = k[:-3]
                    ent = self.flat.get(typ2, {}).get(str(v))
                    if ent is not None:
                        for k2, v2 in ent.items():
                            f[f"arg.{ak}.{typ2}.{k2}"] = v2
        return f

    def _deref(self, arg: str, value: Any) -> dict[str, Any] | None:
        """Most recent observed object that the argument value points to (excluding top-level entities by id)."""
        if isinstance(value, (dict, list)) or value is None:
            return None
        for typ, eid in reversed(self.order):
            obj = self.raw.get(typ, {}).get(eid)
            if obj is None:
                continue
            if str(value) == eid and f"{typ}_id" in obj and _key_matches(f"{typ}_id", arg):
                continue  # the entity itself: its attributes are already ``<type>.*`` features
            hit = _find(obj, arg, value, 0)
            if hit is not None:
                return hit
        return None

    def query(self, action: str, args: dict[str, Any], t: float | None = None) -> Query:
        return Query(pre=self.features(action, args), action=action, args=args, t=self.t if t is None else t)


def _find(obj: Any, arg: str, value: Any, depth: int) -> dict[str, Any] | None:
    if depth > 4:
        return None
    if isinstance(obj, dict):
        if depth > 0:
            for k, v in obj.items():
                if not isinstance(v, (dict, list)) and _key_matches(str(k), arg) and _same_scalar(v, value):
                    return obj
        sv = str(value)
        if sv in obj and isinstance(obj[sv], dict):  # dict keyed by the id (e.g. variants[item_id])
            return obj[sv]
        for v in obj.values():
            if isinstance(v, (dict, list)):
                r = _find(v, arg, value, depth + 1)
                if r is not None:
                    return r
    elif isinstance(obj, list):
        for v in obj[:200]:
            r = _find(v, arg, value, depth + 1)
            if r is not None:
                return r
    return None


def _same_scalar(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    return str(a) == str(b)


__all__ = ["EpisodeState", "classify_obs", "flatten", "flatten_args", "mask_text", "value_kind", "is_read_action",
           "entity_name", "date_ordinal"]
