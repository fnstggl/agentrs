"""Adapters: a raw observed step ``(action, args, ok, observation)`` -> ``model.Event``.

The map itself is environment-agnostic; an adapter only says, for one interface convention, what the operation,
its parent resource, its parameters, the reached view and the records in the observation are.

* ``api``    -- calls shaped like ``api_fetch(method, url, params, body)``: operation = ``<method>_<service>/<route>``
               (``routes.resolve``: a segment is ``{id}`` only with positive evidence; the learner re-derives the
               event from the raw call against the map's routing knowledge); resource = the route; documentation reads
               (an observation ``{"results": [{"method", "url", "description", "parameters"}]}``) become documented
               operations.
* ``screen`` -- observations shaped like ``{"title", "fields": {...}, "controls": [...], "error"?}``; actions
               ``<verb>(control=..., ...)``: operation = ``<verb>:<control>``, located at the current screen; the
               screen's signature is its masked title + the hash of its field keys (never its record values).
* ``tool``   -- anything else: one operation per tool name.

``AutoAdapter`` picks by shape per step, so one map can cover an environment that mixes them.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from swm2.map.l0 import is_error, mask_error

from .model import Event, flat, is_id_key
from .routes import is_method_segment, learn_doc, operation_key, resolve, scope_of

READ_METHODS = ("get", "head", "options")
_READ_TOOL = re.compile(r"^(get|list|find|search|read|show|view|look|open)(_|$)")
_ERR_KEYS = {"code", "message", "status", "error", "errors", "detail", "details"}


def obs_json(obs: Any) -> Any:
    if isinstance(obs, (dict, list)):
        return obs
    s = str(obs or "").strip()
    if s[:1] in "{[":
        try:
            return json.loads(s)
        except ValueError:
            return None
    return None


def _maybe(x: Any) -> Any:
    j = obs_json(x) if isinstance(x, str) else x
    return j if j is not None else x


def _norm(k: Any) -> str:
    return re.sub(r"[_\-]", "", str(k)).lower()


def _stem(name: str) -> str:
    return re.split(r"[.:/#]", str(name))[-1].lower().rstrip("s")


def _has_id(d: dict[str, Any]) -> bool:
    return any(is_id_key(k) and not isinstance(v, (dict, list)) and v is not None for k, v in d.items())


def unwrap(j: Any, hint: str = "", depth: int = 0) -> tuple[list[dict[str, Any]], str, str]:
    """Records in a response, found by SHAPE (no list of wrapper names): -> (records, path, envelope key).

    * a list of objects (top level, or under a key: the one named like the route if several, else the longest);
    * an object with its own id-like field is the record itself (its lists are sub-collections);
    * an envelope -- a single-key object, or an object whose only object-valued member carries an id-like field or
      a record list (``{"ok": true, "channel": {"id": ...}}``, ``{"messages": {"total", "matches": [...]}}``) --
      is unwrapped, recursively;
    * an object with only empty lists and no id is an empty listing."""
    if isinstance(j, list):
        return [x for x in j if isinstance(x, dict)][:50], "[]", ""
    if not isinstance(j, dict) or not j:
        return [], "", ""
    lists = [(k, v) for k, v in j.items() if isinstance(v, list) and v and all(isinstance(x, dict) for x in v[:5])]
    own = [k for k, v in j.items() if is_id_key(k) and not isinstance(v, (dict, list)) and v is not None]
    if own and (not lists or any(k in ("id", "Id", "ID", "uuid") or (hint and _norm(k) == _stem(hint) + "id")
                                 for k in own)):
        return [j], "", ""  # the object is the record; its lists are sub-collections
    if lists:
        named = [kv for kv in lists if hint and _stem(kv[0]) == _stem(hint)]
        k, v = named[0] if named else max(lists, key=lambda kv: len(kv[1]))
        return v[:50], f"{k}[]", str(k)
    if depth < 3:
        dicts = [(k, v) for k, v in j.items() if isinstance(v, dict) and v]
        inner = [(k, v, unwrap(v, hint, depth + 1)) for k, v in dicts]
        cands = [(k, v, u) for k, v, u in inner if _has_id(v) or u[1].endswith("[]") or
                 any(isinstance(x, list) for x in v.values())]
        pick = None
        if len(j) == 1 and dicts:
            pick = inner[0]
        elif len(cands) == 1 and len(dicts) == 1:
            pick = cands[0]
        if pick is not None:
            k, v, (recs, path, key) = pick
            return recs, (f"{k}.{path}" if path else str(k)), (key or str(k))
    if any(isinstance(v, list) for v in j.values()):
        return [], "", ""  # an empty listing (paging wrapper), not a record
    return [j], "", ""


def records_of(j: Any) -> tuple[list[dict[str, Any]], str]:
    """Records in a response (see ``unwrap``)."""
    recs, path, _ = unwrap(j)
    return recs, path


def route_of(url: str, routing: dict[str, Any] | None = None, known: Any = None) -> tuple[str, list[str]]:
    """URL -> (``<service>/<route with {id}>``, [id values]). ``routing``: the map's routing knowledge
    (``SMap.routing``: documented templates, hosts, id formats); without it only format evidence is used."""
    r = resolve(str(url or ""), routing, known)
    return r.route, r.ids


def path_entities(route: str) -> dict[str, str]:
    app, _, rest = route.partition("/")
    out, prev, i = {}, None, 0
    for seg in rest.split("/"):
        if seg.startswith("{id}"):
            if prev:
                out[f"path.p{i}"] = f"{app}:{prev}"
            i += 1
        else:
            prev = seg
    return out


def _error_shaped(j: Any) -> bool:
    """``{"code": 404, "message": ...}`` answered with a success flag is still an error."""
    return isinstance(j, dict) and 2 <= len(j) <= 3 and set(j) <= _ERR_KEYS and isinstance(j.get("code"), int) \
        and j["code"] >= 400 and isinstance(j.get("message"), str)


def api_event(action: str, args: dict[str, Any], ok: bool, obs: str, routing: dict[str, Any] | None = None,
              known: Any = None, learn: bool = False) -> Event:
    method = str(args.get("method") or "GET").strip().lower() or "get"
    op, rs = operation_key(action, args, routing, known, learn=learn, full=True)  # THE operation id (one function)
    route, ids, app = rs.route, rs.ids, rs.service
    params: dict[str, Any] = {f"path.p{i}": v for i, v in enumerate(ids)}
    for part, name in (("params", "query"), ("body", "body")):
        v = _maybe(args.get(part))
        if isinstance(v, dict):
            params.update({f"{name}.{k}": x for k, x in flat(v).items()})
        elif v not in (None, "", [], {}):
            params[name] = v if not isinstance(v, (list, dict)) else "<data>"
    j = obs_json(obs)
    bad = is_error(bool(ok), str(obs)) or _error_shaped(j)
    url = str(args.get("url", "")).split("?", 1)[0]
    scheme = url.split("://", 1)[0] + "://" if "://" in url else ""
    ev = Event(app=app, op=op, kind=method, src=route, ok=not bad, params=params, prov=list(rs.prov), open=rs.open,
               read=method in READ_METHODS, path_entities=path_entities(route), label=f"{method.upper()} {route}",
               call={"tool": action, "method": method.upper(), "url": f"{scheme}{rs.host}/" + "/".join(rs.tsegs)},
               raw=(action, dict(args), ok, obs), scope=scope_of(route))
    if bad:
        ev.raw_error = str(obs)[:600]
        ev.error = mask_error(str(obs)) or "error"
        return ev
    ev.dst = route
    segs = route.split("/")
    names = [s for s in segs[1:] if not s.startswith("{id}")]
    if len(names) > 1 and names[-1] in rs.prov and not segs[-1].startswith("{id}"):
        # an unevidenced child of a collection: when the answer's record carries that very value, the segment
        # names the RECORD (an id not yet known as one), and the record is one of the collection's
        r0 = unwrap(j, names[-2])[0][:1]
        if r0 and any(not isinstance(v, (dict, list, bool)) and str(v) == names[-1] for v in flat(r0[0]).values()):
            names.pop()
    recs, path, key = unwrap(j, names[-1] if names else "")
    ent = f"{app}:{names[-1]}" if names else f"{app}:root"
    if names and is_method_segment(names[-1]) and key:
        ent = f"{app}:{key if key.endswith('s') else key + 's'}"  # RPC method: the envelope names the record type
    elif key and names and _stem(key) != _stem(names[-1]) and isinstance(j, dict) and \
            any(_stem(k) == _stem(names[-1]) for k in j):
        ent = f"{app}:{key}"  # the list the route names is there (empty); these records are something else
    if not ev.read and len(segs) >= 3 and segs[-2].startswith("{id}") and ids and len(names) >= 2 and recs:
        # an action on an item (``.../{id}/close``) answers with the item itself -- only when the record's OWN id
        # is the path id; a child that merely carries the parent id as a foreign key stays the child type
        rec, pid = recs[0], str(ids[-1])
        child_key = any(_norm(k) == _stem(names[-1]) + "id" for k in rec)
        generic = next((k for k in rec if k in ("id", "Id", "ID")), None)
        if generic is not None:
            own = str(rec[generic]) == pid
        else:
            own = any(_norm(k) == _stem(names[-2]) + "id" and str(v) == pid for k, v in rec.items()
                      if not isinstance(v, (dict, list)))
        if own and not child_key:
            ent = f"{app}:{names[-2]}"
    ev.records = [(ent, r, path) for r in recs]
    return ev


def doc_events(j: Any, routing: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    out = []
    for d in (j.get("results") if isinstance(j, dict) else None) or []:
        if not (isinstance(d, dict) and d.get("method") and d.get("url")):
            continue
        method = str(d["method"]).lower()
        _, route = learn_doc(routing if routing is not None else {}, str(d["url"]))
        params: dict[str, Any] = {}
        for k, v in (d.get("parameters") or {}).items() if isinstance(d.get("parameters"), dict) else []:
            v = v if isinstance(v, dict) else {}
            params[str(k)] = {"type": v.get("type"), "required": bool(v.get("required")), "in": v.get("location")}
        for mm in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(required", str(d.get("request", ""))):
            params.setdefault(mm.group(1), {"type": None, "required": True, "in": "body"})
        out.append({"op": f"{method}_{route}", "app": route.split("/", 1)[0], "resource": route, "kind": method,
                    "read": method in READ_METHODS, "purpose": str(d.get("description", "")), "params": params})
    return out


def is_doc_obs(j: Any) -> bool:
    r = j.get("results") if isinstance(j, dict) else None
    return isinstance(r, list) and bool(r) and isinstance(r[0], dict) and "method" in r[0] and "url" in r[0]


# ------------------------------------------------------------------------------------------------ screens
def mask_title(title: str) -> str:
    toks = [("{id}" if re.search(r"\d", t) else t.lower()) for t in re.split(r"[^A-Za-z0-9_#-]+", str(title)) if t]
    return "-".join(toks) or "screen"


def screen_signature(app: str, j: dict[str, Any]) -> tuple[str, str]:
    fields = j.get("fields") if isinstance(j.get("fields"), dict) else {}
    label = mask_title(j.get("title") or j.get("screen") or "")
    h = hashlib.sha1(",".join(sorted(map(str, fields))).encode()).hexdigest()[:4]
    return f"{app}/{label}~{h}", label


def screen_event(app: str, action: str, args: dict[str, Any], ok: bool, j: dict[str, Any]) -> Event:
    key = next((k for k in ("control", "target", "id") if k in args), None)
    ctl = args.get(key) if key else None
    op = f"{action}:{ctl}" if ctl is not None else action
    params = {k: v for k, v in args.items() if k not in ("control", "target", "id")}
    err = j.get("error")
    sig, label = screen_signature(app, j)
    ev = Event(app=app, op=op, kind=action, src=None, ok=bool(ok) and not err, params=params, located=True,
               read=bool(_READ_TOOL.match(action)), dst=sig, dst_label=label, label=op,
               call={"tool": action, "args": ({key: ctl} if ctl is not None else {})})
    if not ev.ok:
        ev.raw_error = str(err or j)[:600]
        ev.error = mask_error(str(err or "error")) or "error"
    fields = j.get("fields") if isinstance(j.get("fields"), dict) else {}
    if fields:
        ev.records = [(sig, fields, "fields")]
    rows = [r for r in (j.get("rows") or []) if isinstance(r, dict)][:50]
    ev.records += [(f"{sig}#rows", r, "rows[]") for r in rows]
    for c in j.get("controls") or []:
        c = c if isinstance(c, dict) else {"id": c}
        kind = str(c.get("kind") or "click")
        ev.controls.append({"op": f"{kind}:{c.get('id')}", "kind": kind, "label": c.get("label", "")})
    return ev


def tool_event(app: str, action: str, args: dict[str, Any], ok: bool, obs: str) -> Event:
    bad = is_error(bool(ok), str(obs))
    rid = f"{app}/{action}"
    ev = Event(app=app, op=action, kind="tool", src=rid, ok=not bad, params={f"arg.{k}": v for k, v in flat(args).items()},
               read=bool(_READ_TOOL.match(action)), label=action, call={"tool": action, "args": {}})
    if bad:
        ev.raw_error, ev.error = str(obs)[:600], (mask_error(str(obs)) or "error")
        return ev
    ev.dst = rid
    stem = re.sub(r"^(get|list|find|search|read|create|add|update|set|delete|remove)_", "", action)
    recs, path = records_of(obs_json(obs))
    ev.records = [(f"{app}:{stem}", r, path) for r in recs]
    return ev


class AutoAdapter:
    """Shape-dispatching adapter. ``app``: name for screen / tool operations (API services name themselves)."""

    def __init__(self, app: str = "env", skip: tuple[str, ...] = ("base64_encode",)) -> None:
        self.app = app
        self.skip = set(skip)

    def parse(self, action: str, args: dict[str, Any] | None, ok: bool, obs: Any) -> Event:
        args = dict(args or {})
        if action in self.skip:
            return Event(app="_tools", op=action, kind="tool", src=None, skip=True)
        if "url" in args:
            return api_event(action, args, ok, str(obs))
        j = obs_json(obs)
        if is_doc_obs(j):
            return Event(app="_docs", op=action, kind="doc", src=None, docs=doc_events(j), read=True,
                         raw=(action, args, ok, obs))
        if isinstance(j, dict) and isinstance(j.get("controls"), list):
            return screen_event(self.app, action, args, ok, j)
        if action == "api_search":  # a documentation read with no (parsable) results
            return Event(app="_docs", op=action, kind="doc", src=None, read=True)
        return tool_event(self.app, action, args, ok, str(obs))


__all__ = ["AutoAdapter", "api_event", "screen_event", "tool_event", "doc_events", "records_of", "route_of",
           "screen_signature", "obs_json", "unwrap", "path_entities"]
