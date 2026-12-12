"""Adapters: a raw observed step ``(action, args, ok, observation)`` -> ``model.Event``.

The map itself is environment-agnostic; an adapter only says, for one interface convention, what the operation,
its parent resource, its parameters, the reached view and the records in the observation are.

* ``api``    -- calls shaped like ``api_fetch(method, url, params, body)``: operation = ``<method>_<service>/<route>``
               (``swm2.envs.ab.normalise_route``: record ids -> ``{id}``); resource = the route; documentation reads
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

from swm2.envs.ab import normalise_route, split_url
from swm2.map.l0 import is_error, mask_error

from .model import Event, flat, is_id_key

READ_METHODS = ("get", "head", "options")
_READ_TOOL = re.compile(r"^(get|list|find|search|read|show|view|look|open)(_|$)")
_TEMPLATE_SEG = re.compile(r"\{[^}/]+\}")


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


def records_of(j: Any) -> tuple[list[dict[str, Any]], str]:
    """Records in a response: a list of objects (top level or under the longest list-valued key), else the object."""
    if isinstance(j, list):
        return [x for x in j if isinstance(x, dict)][:50], "[]"
    if isinstance(j, dict):
        best, bk = [], ""
        for k, v in j.items():
            if isinstance(v, list) and v and all(isinstance(x, dict) for x in v[:5]) and len(v) > len(best):
                best, bk = v, k
        if best:
            return best[:50], f"{bk}[]"
        if any(isinstance(v, list) for v in j.values()) and not any(is_id_key(k) for k in j):
            return [], ""  # an empty listing (paging wrapper), not a record
        return ([j] if j else []), ""
    return [], ""


def route_of(url: str) -> tuple[str, list[str]]:
    return normalise_route(_TEMPLATE_SEG.sub("x_0", str(url or "")))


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


def api_event(action: str, args: dict[str, Any], ok: bool, obs: str) -> Event:
    method = str(args.get("method") or "GET").strip().lower() or "get"
    route, ids = route_of(str(args.get("url", "")))
    app = route.split("/", 1)[0]
    params: dict[str, Any] = {f"path.p{i}": v for i, v in enumerate(ids)}
    for part, name in (("params", "query"), ("body", "body")):
        v = _maybe(args.get(part))
        if isinstance(v, dict):
            params.update({f"{name}.{k}": x for k, x in flat(v).items()})
        elif v not in (None, "", [], {}):
            params[name] = v if not isinstance(v, (list, dict)) else "<data>"
    bad = is_error(bool(ok), str(obs))
    url = str(args.get("url", "")).split("?", 1)[0]
    host, segs0 = split_url(url)
    left, tsegs = list(ids), []
    for sg in segs0:  # the URL with its record ids as slots, so a planner's step can be issued again
        if left and (sg == left[0] or sg.startswith(left[0] + ":")):
            tsegs.append(f"{{p{len(ids) - len(left)}}}" + sg[len(left[0]):])
            left.pop(0)
        else:
            tsegs.append(sg)
    scheme = url.split("://", 1)[0] + "://" if "://" in url else ""
    ev = Event(app=app, op=f"{method}_{route}", kind=method, src=route, ok=not bad, params=params,
               read=method in READ_METHODS, path_entities=path_entities(route), label=f"{method.upper()} {route}",
               call={"tool": action, "method": method.upper(), "url": f"{scheme}{host}/" + "/".join(tsegs)})
    if bad:
        ev.raw_error = str(obs)[:600]
        ev.error = mask_error(str(obs)) or "error"
        return ev
    ev.dst = route
    recs, path = records_of(obs_json(obs))
    names = [s for s in route.split("/")[1:] if not s.startswith("{id}")]
    ent = f"{app}:{names[-1]}" if names else f"{app}:root"
    segs = route.split("/")
    if not ev.read and len(segs) >= 3 and segs[-2].startswith("{id}") and ids and len(names) >= 2 and recs \
            and any(str(v) == str(ids[-1]) for v in recs[0].values() if not isinstance(v, (dict, list))):
        ent = f"{app}:{names[-2]}"  # an action on an item (``.../{id}/close``) answering with the item itself
    ev.records = [(ent, r, path) for r in recs]
    return ev


def doc_events(j: Any) -> list[dict[str, Any]]:
    out = []
    for d in (j.get("results") if isinstance(j, dict) else None) or []:
        if not (isinstance(d, dict) and d.get("method") and d.get("url")):
            continue
        method = str(d["method"]).lower()
        route, _ = route_of(str(d["url"]))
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
    ctl = args.get("control", args.get("target", args.get("id")))
    op = f"{action}:{ctl}" if ctl is not None else action
    params = {k: v for k, v in args.items() if k not in ("control", "target", "id")}
    err = j.get("error")
    sig, label = screen_signature(app, j)
    ev = Event(app=app, op=op, kind=action, src=None, ok=bool(ok) and not err, params=params, located=True,
               read=bool(_READ_TOOL.match(action)), dst=sig, dst_label=label, label=op,
               call={"tool": action, "args": ({"control": ctl} if ctl is not None else {})})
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
            return Event(app="_docs", op=action, kind="doc", src=None, docs=doc_events(j), read=True)
        if isinstance(j, dict) and isinstance(j.get("controls"), list):
            return screen_event(self.app, action, args, ok, j)
        if action == "api_search":  # a documentation read with no (parsable) results
            return Event(app="_docs", op=action, kind="doc", src=None, read=True)
        return tool_event(self.app, action, args, ok, str(obs))


__all__ = ["AutoAdapter", "api_event", "screen_event", "tool_event", "doc_events", "records_of", "route_of",
           "screen_signature", "obs_json"]
