"""Episode context: what an agent could know *before* a call, from the preceding observations of the same episode.

``EpisodeContext`` is updated with ``observe(action, args, ok, obs)`` after every executed call and answers
``features(action, args)`` for a candidate call. Nothing of the candidate's own outcome is used. The features are
typed relations over the entities of the episode:

* service connectivity: ``auth(unit)`` -- the service unit answered "No <app> account is connected" (401) earlier;
  ``okcall(unit)`` -- a call to it succeeded earlier;
* identifiers: where each id of the call came from (``returned_by(id, collection)``: an earlier response of the
  same collection / the same service / any call; a literal such as ``me``; created by an earlier POST; deleted);
* routes: whether an ``api_search`` result earlier in the episode advertised this route (``discovered``);
* schema: whether the body fields of a write were seen on objects of that collection (``in_schema``);
* history: the outcome of the previous identical call, of the previous call with the same action key, of the
  previous step.

``fork()`` gives a cheap copy for hypothetical roll-outs (``swm2.wmeval.predictors.W4``).
"""
from __future__ import annotations

import json
import re
from typing import Any

from swm2.envs.ab import normalise_route

from .data import arg_ids

_TOKEN = re.compile(r'"((?:[^"\\\s]|\\.){2,80})"')
_KEY = re.compile(r'"([A-Za-z_][A-Za-z0-9_.\-]{0,40})"\s*:')
_NUM = re.compile(r"(?<![\w.\"])(\d{4,18})(?![\w.])")
_IDISH = re.compile(r"[0-9_@]")
_AUTH = re.compile(r"No ([\w\-]+) account is connected", re.I)
_TEMPLATE_SEG = re.compile(r"\{[^{}/]*\}")
_SOQL_FROM = re.compile(r"\bFROM\s+([A-Za-z_][A-Za-z0-9_]*)", re.I)
LITERAL_IDS = frozenset({"me", "primary", "default", "@me", "self"})
MAX_IDS_PER_OBS = 600


def service_of(action: str, args: dict[str, Any] | None = None) -> str:
    if args and args.get("service"):
        return str(args["service"])
    _, sep, rest = action.partition("_")
    return rest.split("/", 1)[0] if sep else action


def method_of(action: str, args: dict[str, Any] | None = None) -> str:
    if action == "search_api":
        return "search"
    if action == "get_base64":
        return "b64"
    if args and args.get("method"):
        return str(args["method"])
    return action.partition("_")[0]


def route_of(action: str) -> str:
    """``<service>/<route>`` of an api_fetch action key (the key without its method)."""
    return action.partition("_")[2] if "/" in action else action


def unit_of(action: str) -> str:
    """Service unit: service plus the first route segment that is not a version or an id (``googleapis/drive``,
    ``hubapi/crm``, ``gmail/gmail``) -- several apps can share one host."""
    segs = route_of(action).split("/")
    for s in segs[1:]:
        if s != "{id}" and not re.match(r"^v\d+(\.\d+)*$", s) and not re.match(r"^\d+(\.\d+)?$", s):
            return f"{segs[0]}/{s}"
    return segs[0]


def family_of(action: str) -> str:
    """Collection of a route: the route with trailing ``{id}`` segments (and a sub-resource after one) removed."""
    segs = route_of(action).split("/")
    while segs and segs[-1].startswith("{id}"):
        segs.pop()
    return "/".join(segs)


def template_route(url: str) -> str:
    """Route of a URL template from an ``api_search`` result (``.../{spreadsheetId}/values/{range}``)."""
    return normalise_route(_TEMPLATE_SEG.sub("x_1", str(url or "")))[0]


def id_tokens(obs: str) -> set[str]:
    """Identifier-like tokens of an observation (quoted strings with a digit/underscore/@, long integers)."""
    out: set[str] = set()
    for m in _TOKEN.finditer(obs):
        s = m.group(1)
        if _IDISH.search(s):
            out.add(s)
            if len(out) >= MAX_IDS_PER_OBS:
                break
    for m in _NUM.finditer(obs):
        out.add(m.group(1))
        if len(out) >= MAX_IDS_PER_OBS + 200:
            break
    return out


def obs_keys(obs: str) -> set[str]:
    return {m.group(1) for m in _KEY.finditer(obs)}


def body_fields(args: dict[str, Any]) -> list[str]:
    """Field names a write sets: top-level body keys, and the keys of a nested ``properties``/``fields`` object."""
    body = args.get("body")
    if not isinstance(body, dict):
        return []
    out = []
    for k, v in body.items():
        if k in ("properties", "fields") and isinstance(v, dict):
            out += [str(x) for x in v]
        else:
            out.append(str(k))
    return out


def body_scalars(args: dict[str, Any]) -> list[tuple[str, str]]:
    """(field, value) for scalar values a write sets (same nesting rule as ``body_fields``)."""
    body = args.get("body")
    if not isinstance(body, dict):
        return []
    out = []

    def add(k: str, v: Any) -> None:
        if isinstance(v, bool) or v is None:
            return
        if isinstance(v, (int, float)):
            out.append((k, json.dumps(v)))
        elif isinstance(v, str) and 3 <= len(v) <= 120:
            out.append((k, v))

    for k, v in body.items():
        if k in ("properties", "fields") and isinstance(v, dict):
            for kk, vv in v.items():
                add(str(kk), vv)
        else:
            add(str(k), v)
    return out


def soql_object(args: dict[str, Any]) -> str | None:
    p = args.get("params")
    q = p.get("q") if isinstance(p, dict) else None
    if isinstance(q, str):
        m = _SOQL_FROM.search(q)
        if m:
            return m.group(1)
    return None


def call_sig(action: str, args: dict[str, Any]) -> str:
    return action + "|" + json.dumps(args, sort_keys=True, default=str)


def auth_app(obs: str) -> str | None:
    m = _AUTH.search(obs[:400])
    return m.group(1) if m else None


class EpisodeContext:
    """State of one episode as seen by the agent so far. ``history`` is every observed call, in order."""

    def __init__(self) -> None:
        self.history: list[tuple[str, dict[str, Any], bool, str]] = []
        self.n = 0
        self.n_err = 0
        self.prev: tuple[str, bool] | None = None  # (action, ok) of the previous step
        self.auth_units: set[str] = set()
        self.auth_services: set[str] = set()
        self.ok_units: set[str] = set()
        self.ok_services: set[str] = set()
        self.key_prev: dict[str, bool] = {}
        self.call_prev: dict[str, bool] = {}
        self.ids_any: dict[str, str] = {}  # id token -> service that first returned it
        self.ids_family: dict[str, set[str]] = {}  # family -> ids returned by it
        self.ids_used_ok: set[str] = set()
        self.created: set[str] = set()
        self.deleted: set[str] = set()
        self.routes: dict[str, set[str]] = {}  # route advertised by a search -> methods
        self.n_search = 0
        self.schema: dict[str, set[str]] = {}  # family -> object keys seen
        self.expect_ids: set[str] = set()  # services whose pending (hypothetical) calls may return new ids
        self.aux: dict[str, Any] = {}  # per-predictor scratch (e.g. the wrapped world model's EpisodeState)

    # ------------------------------------------------------------------ update
    def observe(self, action: str, args: dict[str, Any], ok: bool, obs: str, record: bool = True) -> None:
        obs = obs or ""
        if record:
            self.history.append((action, args, ok, obs))
        self.n += 1
        self.n_err += 0 if ok else 1
        self.prev = (action, ok)
        self.key_prev[action] = ok
        self.call_prev[call_sig(action, args)] = ok
        if action == "search_api":
            self.n_search += 1
            if ok:
                self._search(obs)
            return
        if "/" not in action:
            return
        svc, unit, fam, method = service_of(action, args), unit_of(action), family_of(action), method_of(action, args)
        if not ok:
            if auth_app(obs):
                self.auth_units.add(unit)
                self.auth_services.add(svc)
            return
        self.ok_units.add(unit)
        self.ok_services.add(svc)
        used = [v for _, v in arg_ids(args)]
        self.ids_used_ok.update(used)
        toks = id_tokens(obs)
        fam_ids = self.ids_family.setdefault(fam, set())
        for t in toks:
            if method == "post" and t not in self.ids_any and t not in used:
                self.created.add(t)
            self.ids_any.setdefault(t, svc)
            fam_ids.add(t)
        if method == "delete" and used:
            self.deleted.add(used[-1])
        if method == "get":
            self.schema.setdefault(fam, set()).update(obs_keys(obs))

    def _search(self, obs: str) -> None:
        try:
            res = json.loads(obs).get("results") or []
        except (json.JSONDecodeError, AttributeError):
            res = []
            for m in re.finditer(r'"method":\s*"(\w+)".{0,1500}?"url":\s*"([^"]+)"', obs, re.S):
                res.append({"method": m.group(1), "url": m.group(2)})
        for r in res:
            if isinstance(r, dict) and r.get("url"):
                self.routes.setdefault(template_route(r["url"]), set()).add(str(r.get("method", "")).lower())

    # ------------------------------------------------------------------ hypothetical roll-out
    def fork(self) -> "EpisodeContext":
        c = EpisodeContext.__new__(EpisodeContext)
        c.history = self.history  # shared, never appended by a fork
        c.n, c.n_err, c.prev = self.n, self.n_err, self.prev
        c.auth_units, c.auth_services = set(self.auth_units), set(self.auth_services)
        c.ok_units, c.ok_services = set(self.ok_units), set(self.ok_services)
        c.key_prev, c.call_prev = dict(self.key_prev), dict(self.call_prev)
        c.ids_any, c.ids_family = self.ids_any, self.ids_family  # read-only in a fork
        c.ids_used_ok, c.created, c.deleted = self.ids_used_ok, self.created, set(self.deleted)
        c.routes, c.n_search, c.schema = self.routes, self.n_search, self.schema
        c.expect_ids = set(self.expect_ids)
        c.aux = {}
        return c

    def assume(self, action: str, args: dict[str, Any], outcome: str) -> "EpisodeContext":
        """A fork in which ``action`` is assumed to have happened with ``outcome`` in {"ok", "auth", "err"}; its
        response is unknown, so only outcome-level relations change (an ok read/create on a service may have
        returned new ids: later unseen ids of that service count as ``expected``)."""
        c = self.fork()
        ok = outcome == "ok"
        c.n += 1
        c.n_err += 0 if ok else 1
        c.prev = (action, ok)
        c.key_prev[action] = ok
        c.call_prev[call_sig(action, args)] = ok
        if action == "search_api":
            c.n_search += 1
            if ok:
                c.expect_ids.add("<routes>")
            return c
        if "/" not in action:
            return c
        svc, unit = service_of(action, args), unit_of(action)
        if ok:
            c.ok_units.add(unit)
            c.ok_services.add(svc)
            c.expect_ids.add(svc)
            if method_of(action, args) == "delete":
                ids = [v for _, v in arg_ids(args)]
                if ids:
                    c.deleted.add(ids[-1])
        elif outcome == "auth":
            c.auth_units.add(unit)
            c.auth_services.add(svc)
        return c

    # ------------------------------------------------------------------ features
    def features(self, action: str, args: dict[str, Any]) -> dict[str, str]:
        memo = self.aux.get("_feat")
        if memo is not None and memo[0] == self.n and memo[1] == action and memo[2] is args:
            return memo[3]
        f = self._features(action, args)
        self.aux["_feat"] = (self.n, action, args, f)
        return f

    def _features(self, action: str, args: dict[str, Any]) -> dict[str, str]:
        f: dict[str, str] = {}
        method = method_of(action, args)
        f["method"] = method if method in ("get", "post", "patch", "put", "delete", "search", "b64") else "other"
        if self.prev is None:
            f["prev"] = "none"
        else:
            f["prev"] = "ok" if self.prev[1] else "err"
        f["errs"] = "0" if self.n_err == 0 else ("1" if self.n_err == 1 else "2+")
        kp = self.key_prev.get(action)
        f["key_prev"] = "none" if kp is None else ("ok" if kp else "err")
        cp = self.call_prev.get(call_sig(action, args))
        f["call_prev"] = "none" if cp is None else ("ok" if cp else "err")
        if "/" not in action:
            return f
        svc, unit, fam = service_of(action, args), unit_of(action), family_of(action)
        f["auth"] = "unit" if unit in self.auth_units else ("svc" if svc in self.auth_services else "no")
        f["okcall"] = "unit" if unit in self.ok_units else ("svc" if svc in self.ok_services else "no")
        f["prev_svc"] = "same" if (self.prev and service_of(self.prev[0]) == svc) else "other"
        # identifiers
        ids = [(w, v) for w, v in arg_ids(args) if v.lower() not in LITERAL_IDS]
        if not ids:
            f["ids"] = "none"
        else:
            prov = [self._prov(v, svc, fam) for _, v in ids]
            f["ids"] = "unseen" if "unseen" in prov else ("expected" if "expected" in prov else "seen")
            path = [v for w, v in ids if w.startswith("path.")]
            if path:
                last = path[-1]
                f["path_last"] = self._prov(last, svc, fam)
                if last in self.created:
                    f["created"] = "y"
                if last in self.deleted:
                    f["deleted"] = "y"
        # route discovery
        adv = self.advertised(route_of(action))
        if self.n_search == 0:
            f["discovered"] = "nosearch"
        elif adv is not None:
            f["discovered"] = "y" if method in adv else "route"
        else:
            f["discovered"] = "expected" if "<routes>" in self.expect_ids else "no"
        # schema of a write
        if method in ("post", "patch", "put"):
            fields = body_fields(args)
            known = self.schema.get(fam)
            if not fields:
                f["body_schema"] = "nobody"
            elif known is None:
                f["body_schema"] = "noschema"
            else:
                f["body_schema"] = "known" if all(x in known for x in fields) else "unknown"
        return f

    def advertised(self, route: str) -> set[str] | None:
        """Methods an api_search result of this episode advertised for the route (a template ``{id}`` segment
        matches any segment of the call, e.g. ``accounts/{id}`` vs ``accounts/default``); None if not advertised."""
        hit = self.routes.get(route)
        if hit is not None:
            return hit
        segs = route.split("/")
        for tmpl, methods in self.routes.items():
            ts = tmpl.split("/")
            if len(ts) == len(segs) and ts[0] == segs[0] and all(
                    a == b or a.startswith("{id}") for a, b in zip(ts, segs)):
                return methods
        return None

    def _prov(self, v: str, svc: str, fam: str) -> str:
        if v in self.ids_family.get(fam, ()):
            return "family"
        src = self.ids_any.get(v)
        if src is not None:
            return "service" if src == svc else "other"
        if v in self.ids_used_ok:
            return "used"
        if svc in self.expect_ids:
            return "expected"
        return "unseen"
