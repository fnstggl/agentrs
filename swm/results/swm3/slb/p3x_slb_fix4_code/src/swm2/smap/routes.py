"""The map's own URL -> route-template resolution (``<service>/<route with {id}>``) and the ONE canonical
operation key (``operation_key``) shared by the map builder, the runtime plugin and the controller.

Routing knowledge lives in the map (``SMap.routing``) and carries its own version (``routing["v"]``):

**v2 (current).** FORMAT ALONE NEVER MAKES A SEGMENT AN ID. A path segment becomes ``{id}`` only with positive
evidence; everything else is a literal, and resolution is a pure function of ``(url, routing)`` (no episode-local
state), so every consumer computes the same id. Evidence, in order:

1. ``doc``    -- documentation the agent read (``api_search``): the documented templates of the service form a trie;
                 a documented literal is never an id, a documented ``{slot}`` is one (a ``{...Type}``-like slot whose
                 value is a plain word next to documented literal siblings selects a sub-collection: literal);
2. ``seen``   -- the exact segment value was returned in an earlier observation (value flow); the map keeps a
                 bounded set of HASHES of returned id values (``routing["seen"]``), never the values;
3. ``prefix`` / ``varies`` -- the position already holds evidence-backed ids (1 or 2) under the same prefix AND the
                 value has their shape (same ``opp_``-like first token, or the same character class);
4. ``verb``   -- custom-method syntax ``<x>:<verb>`` directly under a collection literal (``items/abc:Search``;
                 ``items:batchGet`` under a version marker is a collection verb and stays literal);
5. ``varies`` without any documented / returned value (weakest, stated as such): the position varies over
                 >= ``VAR_MIN`` distinct values under a collection literal while the remainder of the template is
                 identical and not empty (``users/<3 names>/tasks``), or -- at the end of the path -- over
                 >= ``VAR_MIN`` values that are all opaque (digits, uuid, hex, e-mail).

Version markers (``v1``, ``v1beta1``, ``v61.0``, ``2024-01``, ``2010-04-01``), documented literals, path prefixes
and a segment under a version marker / at the head of the path are never candidates. A literal directly under a
collection literal with no evidence either way is a CANDIDATE: it stays literal and the operation is *provisional*
(``Resolved.prov``); when evidence arrives the learner re-keys the provisional entries into the template
(``Learner._migrate``), and ``swm2.smap.build`` iterates the routing knowledge to a fixpoint before the final replay.

**v1 (legacy, ``routing`` without ``"v"``).** The resolution of maps built before audit round 2 (format evidence,
episode-local ``known``), kept verbatim so that such a store can still be re-derived by the checker with the
builder that wrote it. It has the defects SM2-R1..R4 and is never used for a new map.

The service name starts from the shared convention (``swm2.envs.ab.normalise_route``) and is then aliased: a path
that names a known service on a gateway host (``www.googleapis.com/gmail/...`` -> ``gmail``), an undocumented host
carrying a known service's name (``salesforce.example.com`` -> ``salesforce``).
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import re
from typing import Any, Callable

from swm2.envs.ab import normalise_route, split_url

_VERSION = re.compile(r"^(v\d+([._]\d+)*|\d{1,2}\.\d+)$")
_SMALL_NUM = re.compile(r"^\d{1,2}$")
_PLAIN = re.compile(r"^[A-Za-z]+$")
_WORDISH = re.compile(r"^[A-Za-z]+([._\-][A-Za-z]+)*$")           # letters with separators, no digit
_SEP_WORD = re.compile(r"^[A-Za-z]+([_\-][A-Za-z]+)+$")
_TRAIL_NUM = re.compile(r"^[A-Za-z]+\d{1,2}$")                    # oauth2, s3: a name, unless evidence says id
_VERB = re.compile(r"^(.+?)(:[a-z][A-Za-z]{2,})$")                # custom verb suffix ``{id}:append``
_SLOT = re.compile(r"\{[^}/]*\}")
_TYPE_SLOT = re.compile(r"(type|kind|object|name)\}?$", re.I)
_ID_PREFIX = re.compile(r"^([A-Za-z]{1,6}[_\-])")
_SLOT_SEG = re.compile(r"^[^:]*\{[^}]*\}[^:]*(:[A-Za-z]+)?$")
_FILE_EXT = ("json", "xml", "php", "html", "csv")


ROUTING_V = 2
VAR_MIN = 3          # distinct values before a position with no documented / returned value is called an id
MAX_SEEN = 60000     # hashes of returned id values kept
MAX_VAR = 6
_MARKER = re.compile(r"^(v\d+([._]\d+)*([a-z]+\d*)?|\d+(\.\d+)+|\d{4}-\d{2}(-\d{2})?)$", re.I)
_VERB2 = re.compile(r"^(.+)(:[A-Za-z]{3,})$")                      # ``{id}:append`` / ``items:batchGet`` / ``x:Search``
_PREFIX_WORDS = frozenset(("api", "apis", "rest", "restapi", "service", "services", "data", "admin", "public",
                           "internal", "rpc", "graphql", "json", "xml", "web", "app", "external", "open"))
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.\-]*$")
_OPAQUE = re.compile(r"^(\d+|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}|"
                     r"(?=[0-9a-fA-F]*\d)[0-9a-fA-F]{12,}|[^@/\s]+@[^@/\s]+\.[A-Za-z]{2,})$")
_FIRST_TOKEN = re.compile(r"^([A-Za-z]{1,12}[_\-])")


def new_routing() -> dict[str, Any]:
    """Routing knowledge of a new map (v2: evidence only; see the module docstring)."""
    return {"v": ROUTING_V, "hosts": {}, "docs": {}, "slots": {}, "idp": {}, "roots": {}, "seen": {}, "var": {},
            "prov": {}}


def legacy_routing() -> dict[str, Any]:
    """Routing knowledge as written by the builder before audit round 2 (v1; only for re-deriving old stores)."""
    return {"hosts": {}, "docs": {}, "slots": {}, "idp": {}, "roots": {}}


def is_legacy(routing: dict[str, Any] | None) -> bool:
    return routing is not None and int(routing.get("v", 1)) < ROUTING_V


def _bump(routing: dict[str, Any]) -> None:
    """New knowledge that may rename a stored route arrived (see ``Learner._migrate``)."""
    routing["epoch"] = int(routing.get("epoch", 0)) + 1


def value_hash(value: Any) -> str:
    return hashlib.sha1(str(value).encode("utf-8", "replace")).hexdigest()[:12]


def learn_seen(routing: dict[str, Any], value: Any) -> None:
    """A value the environment RETURNED (an id / id-like field value): later path segments equal to it are ids.
    Only its hash is kept. No-op for legacy routing (which uses the episode-local ``known``)."""
    if is_legacy(routing):
        return
    v = str(value)
    if not v or len(v) > 200:
        return
    d = routing.setdefault("seen", {})
    h = value_hash(v)
    if h not in d and len(d) < MAX_SEEN:
        d[h] = 1
        if h in (routing.get("want") or {}):  # a literal of a stored route turned out to be a returned id value
            _bump(routing)


def was_seen(routing: dict[str, Any] | None, value: Any) -> bool:
    return bool(routing) and value_hash(value) in (routing.get("seen") or {})


def is_marker(seg: str) -> bool:
    """Version marker / dated API version: always a literal."""
    return bool(_MARKER.match(seg))


def seg_class(seg: str) -> str:
    """Character class of a segment value (shape evidence is only ever used NEXT TO evidence-backed ids)."""
    if _OPAQUE.match(seg):
        return "opaque"
    if re.fullmatch(r"[A-Za-z]+\d{0,2}", seg):
        return "word"
    if re.fullmatch(r"[A-Za-z0-9]+", seg):
        return "alnum"
    if re.fullmatch(r"[A-Za-z0-9]+([_\-.][A-Za-z0-9]+)+", seg):
        return "tok"
    return "odd"


def _first_token(seg: str) -> str:
    m = _FIRST_TOKEN.match(seg)
    return m.group(1) if m else ""


def _collection_like(out: list[str], service: str) -> bool:
    """Is the last resolved segment a collection literal (so that its child can be a record id)? Not: an id, a
    version marker, a path prefix word, the service's own name, a custom-verb segment, a name starting with a digit."""
    if not out:
        return False
    p = out[-1]
    if p.startswith("{id}") or ":" in p or is_marker(p) or p.lower() in _PREFIX_WORDS or p.lower() == service.lower():
        return False
    return bool(_NAME.match(p))


@dataclasses.dataclass
class Resolved:
    service: str
    route: str                 # "<service>/<template>"
    ids: list[str]             # values of the id segments, in order
    tsegs: list[str]           # the path with ids as ``{p0}``, ``{p1}`` ... (re-issuable)
    host: str = ""
    basis: list[str] = dataclasses.field(default_factory=list)   # per id: doc | seen | prefix | varies | verb (v1: format)
    prov: list[str] = dataclasses.field(default_factory=list)    # candidate literals (unevidenced; may be ids)
    open: bool = False           # some literal was decided without documentation: re-checked when evidence arrives


def _is_version(seg: str, i: int, out: list[str]) -> bool:
    if _VERSION.match(seg):
        return True
    # a bare small number is a version only at the head of the path (``/1/cards``, ``/api/2/x``)
    return bool(_SMALL_NUM.match(seg)) and i <= 1 and not any(s.startswith("{id}") for s in out)


def id_format(seg: str) -> bool:
    """Format evidence alone: digits / uuid / hex / e-mail, a ``word_123``-like token, or characters that no
    collection name contains. Words (with ``_``, ``-``, ``.`` or a short trailing number) are NOT ids by format."""
    if not seg or _WORDISH.match(seg) or _TRAIL_NUM.match(seg):
        return len(seg) > 40
    if _VERSION.match(seg):
        return False
    return True


def doc_template(url: str) -> tuple[str, list[str]]:
    """Documented URL -> (upstream service name, path segments with slots kept as written)."""
    _, raw = split_url(str(url or ""))
    base = normalise_route(_SLOT.sub("x_0", str(url or "")))[0].split("/", 1)[0]
    return base, raw


def _node() -> dict[str, Any]:
    return {"lit": {}, "slot": None, "names": [], "verbs": {}}


@functools.lru_cache(maxsize=256)
def _build_trie(templates: tuple[str, ...]) -> dict[str, Any]:
    root = _node()
    for tpl in templates:
        node = root
        for seg in [s for s in tpl.split("/") if s]:
            if "{" in seg:
                m = _SLOT_SEG.match(seg)
                verb = (m.group(1) if m else None) or ""
                if verb:
                    node = node["verbs"].setdefault(verb, _node())
                    continue
                if node["slot"] is None:
                    node["slot"] = _node()
                if seg not in node["names"]:
                    node["names"].append(seg)
                node = node["slot"]
            else:
                node = node["lit"].setdefault(seg, _node())
    return root


def _trie(routing: dict[str, Any], service: str) -> dict[str, Any]:
    """Trie of the documented templates of a service: node = {"lit": {seg: node}, "slot": node | None,
    "names": [slot names], "verbs": {":append": node}} (read-only; cached by the template set)."""
    return _build_trie(tuple(sorted(routing.get("docs", {}).get(service) or {})))


def doc_literals(routing: dict[str, Any], service: str) -> set[str]:
    """Every literal segment of the service's documented templates (known collection / method words)."""
    out: set[str] = set()
    for tpl in (routing.get("docs", {}).get(service) or {}):
        out.update(s for s in tpl.split("/") if s and "{" not in s)
    return out


def service_of(routing: dict[str, Any] | None, host: str, segs: list[str], base: str) -> str:
    if not routing:
        return base
    docs, roots = routing.get("docs", {}), routing.get("roots", {})
    known = set(docs) | set(roots)
    first = segs[0] if segs else ""
    if first and first != base and first in known:
        own = {t.split("/", 1)[0] for t in docs.get(first, {})} | set(roots.get(first, {}))
        if first in own:  # a gateway host; the path itself names a service whose routes start with that segment
            return first
    if base in known or host in routing.get("hosts", {}):
        return routing.get("hosts", {}).get(host, base)
    for lab in re.split(r"[.\-]", host.lower()):
        if lab and lab != base and lab in known:  # an undocumented host that carries a known service's name
            return lab
    return base


def scope_of(route: str) -> str:
    """The unit that is connected / not connected in a workspace: the service, or one product of a gateway host
    (``googleapis/drive/v3/...`` -> ``googleapis/drive``)."""
    segs = route.split("/")
    if len(segs) >= 3 and segs[1] != segs[0] and _PLAIN.match(segs[1]) and _VERSION.match(segs[2]):
        return f"{segs[0]}/{segs[1]}"
    return segs[0]


def _resolve_v1(url: str, routing: dict[str, Any] | None = None, known: Callable[[str], bool] | None = None,
                learn: bool = False) -> Resolved:
    """LEGACY resolution (maps built before audit round 2); see the module docstring. Kept verbatim."""
    raw = str(url or "").split("?", 1)[0].split("#", 1)[0]
    host, segs = split_url(raw)
    base = normalise_route(_SLOT.sub("x_0", raw))[0].split("/", 1)[0]
    service = service_of(routing, host, segs, base)
    node: dict[str, Any] | None = _trie(routing, service) if routing else None
    lits = doc_literals(routing, service) if routing else set()
    slots = (routing or {}).get("slots", {}).get(service, {})
    idp = (routing or {}).get("idp", {}).get(service, {})
    out: list[str] = []
    res = Resolved(service=service, route="", ids=[], tsegs=[], host=host)

    def as_id(value: str, suffix: str, why: str) -> None:
        if learn and routing is not None and why != "varies":
            sl = routing.setdefault("slots", {}).setdefault(service, {})
            key = "/".join(out)
            sl[key] = sl.get(key, 0) + 1
        res.tsegs.append(f"{{p{len(res.ids)}}}{suffix}")
        res.ids.append(value)
        res.basis.append(why)
        out.append("{id}" + suffix)

    for i, seg in enumerate(segs):
        nxt: dict[str, Any] | None = None
        if "{" in seg:  # a template pasted into the call
            vm = _VERB.match(seg)
            as_id(vm.group(1) if vm else seg, vm.group(2) if vm else "", "doc")
            node = (node or {}).get("slot") if node else None
            continue
        if node is not None:
            if seg in node["lit"]:
                out.append(seg)
                res.tsegs.append(seg)
                node = node["lit"][seg]
                continue
            vm = _VERB.match(seg)
            if vm and vm.group(2) in node["verbs"]:
                as_id(vm.group(1), vm.group(2), "doc")
                node = node["verbs"][vm.group(2)]
                continue
            if node["slot"] is not None:
                nxt = node["slot"]
                typed = any(_TYPE_SLOT.search(n) for n in node["names"]) or \
                    any(c["slot"] is not None or c["lit"] for c in node["lit"].values())
                if not (_PLAIN.match(seg) and node["lit"] and typed and not (known and known(seg))):
                    as_id(seg, "", "doc")
                    node = nxt
                    continue
                out.append(seg)  # a sub-collection selected by a type-like slot: stays literal
                res.tsegs.append(seg)
                node = nxt
                continue
        node = None
        vm = _VERB.match(seg)
        core, suffix = (vm.group(1), vm.group(2)) if vm and not _WORDISH.match(vm.group(1)) else (seg, "")
        if _is_version(core, i, out) or core in lits:
            why = ""
        elif known and known(core):
            why = "seen"
        elif id_format(core):
            why = "format"
        elif (pm := _ID_PREFIX.match(core)) and pm.group(1) in idp:
            why = "prefix"
        elif (_SEP_WORD.match(core) or _TRAIL_NUM.match(core)) and slots.get("/".join(out), 0) >= 1:
            why = "varies"
        else:
            why = ""
        if why:
            as_id(core, suffix, why)
        else:
            out.append(seg)
            res.tsegs.append(seg)
    res.route = f"{service}/{'/'.join(out)}".rstrip("/")
    return res


def _slot_fit(sl: Any, seg: str) -> str:
    """Does ``seg`` have the shape of the evidence-backed ids already known at this position? -> basis | ''."""
    if not isinstance(sl, dict) or not (sl.get("cls") or sl.get("pfx")):
        return ""
    c = seg_class(seg)
    if c == "tok":
        ft = _first_token(seg)
        return "prefix" if ft and ft in (sl.get("pfx") or {}) else ""
    if c == "odd":
        return "varies"
    return "varies" if c in (sl.get("cls") or {}) else ""


def _resolve_v2(service: str, host: str, segs: list[str], routing: dict[str, Any] | None,
                known: Callable[[str], bool] | None, learn: bool) -> Resolved:
    node: dict[str, Any] | None = _trie(routing, service) if routing else None
    lits = doc_literals(routing, service) if routing else set()
    slots = (routing or {}).get("slots", {}).get(service, {})
    res = Resolved(service=service, route="", ids=[], tsegs=[], host=host)

    def seen(v: str) -> bool:  # with a map: its persistent record of returned values (stateless); else the caller's
        return was_seen(routing, v) if routing is not None else bool(known and known(v))

    dec: list[list[str]] = []   # per segment: [kind (lit | id | cand), value, verb suffix, basis]
    out: list[str] = []
    for seg in segs:
        if "{" in seg:  # a template pasted into the call / an already resolved slot
            vm = _VERB2.match(seg)
            sfx = vm.group(2) if vm else ""
            dec.append(["id", vm.group(1) if vm else seg, sfx, "doc"])
            out.append("{id}" + sfx)
            if node is not None:
                node = node["verbs"].get(sfx) if sfx and sfx in node["verbs"] else node.get("slot")
            continue
        if node is not None:
            if seg in node["lit"]:
                dec.append(["lit", seg, "", ""])
                out.append(seg)
                node = node["lit"][seg]
                continue
            vm = _VERB2.match(seg)
            if vm and vm.group(2) in node["verbs"]:
                dec.append(["id", vm.group(1), vm.group(2), "doc"])
                out.append("{id}" + vm.group(2))
                node = node["verbs"][vm.group(2)]
                continue
            if node["slot"] is not None:
                typed = any(_TYPE_SLOT.search(n) for n in node["names"]) or \
                    any(c["slot"] is not None or c["lit"] for c in node["lit"].values())
                if not (_PLAIN.match(seg) and node["lit"] and typed and not seen(seg)):
                    dec.append(["id", seg, "", "doc"])
                    out.append("{id}")
                else:  # a sub-collection selected by a type-like slot: stays literal
                    dec.append(["lit", seg, "", ""])
                    out.append(seg)
                node = node["slot"]
                continue
        node = None
        vm = _VERB2.match(seg)
        if vm and not is_marker(seg):
            core, sfx = vm.group(1), vm.group(2)
            if _collection_like(out, service) and core not in lits and not is_marker(core):
                dec.append(["id", core, sfx, "verb"])   # ``collection/<x>:verb``: a custom method on an item
                out.append("{id}" + sfx)
            else:                                        # ``collection:verb``: a custom method on the collection
                dec.append(["lit", seg, "", "open"])
                out.append(seg)
            continue
        cand = _collection_like(out, service)
        if is_marker(seg) or seg in lits:
            dec.append(["lit", seg, "", ""])
        elif (cand or seg_class(seg) != "word") and seen(seg):
            dec.append(["id", seg, "", "seen"])
        elif (why := _slot_fit(slots.get("/".join(out)), seg)):
            dec.append(["id", seg, "", why])
        else:
            dec.append(["cand" if cand else "lit", seg, "", "open"])
        out.append("{id}" if dec[-1][0] == "id" else seg)

    def render(d: list[str]) -> str:
        return "{id}" + d[2] if d[0] == "id" else d[1]
    # candidates: the position varies with an identical remainder (no documented / returned value: weakest basis)
    var = (routing or {}).get("var", {}).get(service, {})
    for j, d in enumerate(dec):
        if d[0] != "cand":
            continue
        cur = [render(x) for x in dec]
        if not _collection_like(cur[:j], service):   # its parent turned out to be an id: a sub-collection name
            d[0] = "lit"
            continue
        pattern = "/".join(cur[:j] + ["*"] + cur[j + 1:])
        vals = list(var.get(pattern) or [])
        if learn and routing is not None and d[1] not in vals and len(vals) < MAX_VAR:
            vals.append(d[1])
            var = routing.setdefault("var", {}).setdefault(service, {})
            var[pattern] = vals
            _bump(routing)
        distinct = set(vals) | {d[1]}
        if len(distinct) >= VAR_MIN and (j < len(dec) - 1 or all(_OPAQUE.match(v) for v in distinct)):
            d[0], d[3] = "id", "varies"
        else:
            d[0] = "lit"
            res.prov.append(d[1])
    out = []
    for d in dec:
        if d[0] == "id":
            if learn and routing is not None and d[3] in ("doc", "seen") and "{" not in d[1]:
                sl = routing.setdefault("slots", {}).setdefault(service, {}).setdefault("/".join(out), {})
                if not isinstance(sl, dict):
                    sl = routing["slots"][service]["/".join(out)] = {}
                c = seg_class(d[1])
                kind, name = ("pfx", _first_token(d[1])) if c == "tok" else ("cls", c)
                if name and name not in sl.setdefault(kind, {}):
                    sl[kind][name] = 1
                    _bump(routing)
            res.tsegs.append(f"{{p{len(res.ids)}}}{d[2]}")
            res.ids.append(d[1])
            res.basis.append(d[3])
            out.append("{id}" + d[2])
        else:
            res.open = res.open or d[3] == "open"
            res.tsegs.append(d[1])
            out.append(d[1])
    res.route = f"{service}/{'/'.join(out)}".rstrip("/")
    return res


def resolve(url: str, routing: dict[str, Any] | None = None, known: Callable[[str], bool] | None = None,
            learn: bool = False) -> Resolved:
    """URL -> ``Resolved``. With a map's (v2) routing knowledge the result is a pure function of
    ``(url, routing)`` and format never makes an id. WITHOUT routing (``None``: a caller that has no map) the
    stateless pre-map convention is kept unchanged for backward compatibility -- format-based, with the
    episode-local ``known`` -- and its result is NOT a map id (compare with ``key_matches``, or pass the routing)."""
    if routing is None or is_legacy(routing):
        return _resolve_v1(url, routing, known, learn)
    raw = str(url or "").split("?", 1)[0].split("#", 1)[0]
    host, segs = split_url(raw)
    base = normalise_route(_SLOT.sub("x_0", raw))[0].split("/", 1)[0]
    return _resolve_v2(service_of(routing, host, segs, base), host, segs, routing, known, learn)


def note_open(routing: dict[str, Any], route: str) -> None:
    """Register a route that holds a literal decided WITHOUT documentation: it is resolved again whenever evidence
    arrives (``reresolve``), and its literals are watched for in returned values."""
    service = route.split("/", 1)[0]
    d = routing.setdefault("prov", {}).setdefault(service, {})
    if route not in d:
        d[route] = 1
        want = routing.setdefault("want", {})
        for seg in route.split("/")[1:]:
            if not seg.startswith("{id}") and not is_marker(seg):
                want[value_hash(seg.rsplit(":", 1)[0] if _VERB2.match(seg) else seg)] = 1
                want[value_hash(seg)] = 1


def reresolve(routing: dict[str, Any], route: str, learn: bool = False) -> Resolved:
    """Resolve a stored route again against the current knowledge (its ``{id}`` slots are kept): what a provisional
    operation is called now that more evidence exists. ``learn``: record the id positions this establishes."""
    service, _, rest = str(route).partition("/")
    return _resolve_v2(service, "", [x for x in rest.split("/") if x], routing, None, learn)


def operation_key(action: str, args: dict[str, Any] | None, routing: dict[str, Any] | None = None,
                  known: Callable[[str], bool] | None = None, *, learn: bool = False, full: bool = False) -> Any:
    """THE operation id of a raw step, as the structural map names it: ``<method>_<service>/<route template>`` for
    a call with a URL, the tool name otherwise (a located control additionally carries ``@<view>``, which only the
    learner knows). The map builder (``adapters.api_event``), the runtime plugin and the controller all call this
    one function; pass the map's ``routing`` (``SMap.routing``) to get the map's id (without it: the stateless
    format-based convention, see ``resolve``). ``full``: -> (key, Resolved)."""
    args = args or {}
    if "url" not in args:
        return (str(action), None) if full else str(action)
    method = str(args.get("method") or "GET").strip().lower() or "get"
    rs = resolve(str(args.get("url", "")), routing, known, learn)
    key = f"{method}_{rs.route}"
    return (key, rs) if full else key


def key_matches(template_op: str, key: str) -> bool:
    """Is ``key`` (an operation id computed with LESS routing knowledge, e.g. without the map) an instance of the
    map's operation ``template_op``? Same method, service and literals; a ``{id}`` slot of the template accepts any
    one segment (with the same ``:verb`` suffix). Weaker than equality of ``operation_key(..., routing)`` -- a
    literal sibling (``users/search`` against ``users/{id}``) also matches -- so prefer the latter when the map's
    routing is at hand."""
    if template_op == key:
        return True
    m1, _, r1 = str(template_op).partition("_")
    m2, _, r2 = str(key).partition("_")
    a, b = r1.split("/"), r2.split("/")
    if not r1 or m1 != m2 or len(a) != len(b) or a[0] != b[0]:
        return False
    for x, y in zip(a[1:], b[1:]):
        if x == y:
            continue
        if not x.startswith("{id}") or is_marker(y) or (x[4:] and not y.endswith(x[4:])):
            return False
    return True


def operation_matches(op: str, action: str, args: dict[str, Any] | None, routing: dict[str, Any] | None = None) -> bool:
    """Did this raw step execute the map operation ``op``? Exact with the map's ``routing``; without it, template
    instantiation (``key_matches``)."""
    key = operation_key(action, args, routing)
    return key == op or (routing is None and key_matches(op, key))


def learn_doc(routing: dict[str, Any], url: str) -> tuple[str, str]:
    """Record a documented URL template. -> (service, route template with ``{id}`` slots)."""
    base, raw = doc_template(url)
    host, _ = split_url(str(url or ""))
    service = service_of(routing, host, [s for s in raw[:1] if "{" not in s], base)
    routing.setdefault("hosts", {}).setdefault(host, service)
    tpl = "/".join(raw)
    d = routing.setdefault("docs", {}).setdefault(service, {})
    if tpl not in d and not is_legacy(routing):
        _bump(routing)
    d[tpl] = d.get(tpl, 0) + 1
    return service, doc_route(service, raw)


def doc_route(service: str, raw: list[str]) -> str:
    out = []
    for seg in raw:
        if "{" in seg:
            m = _SLOT_SEG.match(seg)
            out.append("{id}" + ((m.group(1) if m else None) or ""))
        else:
            out.append(seg)
    return f"{service}/{'/'.join(out)}".rstrip("/")


def learn_id_value(routing: dict[str, Any], service: str, value: str) -> None:
    """An id value the service returned: remember its prefix format (``msg_``), never the value."""
    m = _ID_PREFIX.match(str(value))
    if m and re.search(r"[_\-]", str(value)):
        d = routing.setdefault("idp", {}).setdefault(service, {})
        if m.group(1) in d or len(d) < 40:
            d[m.group(1)] = d.get(m.group(1), 0) + 1


def learn_root(routing: dict[str, Any], service: str, route: str) -> None:
    segs = route.split("/")
    if len(segs) > 1:
        d = routing.setdefault("roots", {}).setdefault(service, {})
        if segs[1] in d or len(d) < 20:
            d[segs[1]] = d.get(segs[1], 0) + 1


def is_method_segment(seg: str) -> bool:
    """RPC-style method name (``conversations.list``): not a collection, so the response envelope names the type."""
    return bool(re.match(r"^[A-Za-z]+(\.[A-Za-z]+)+$", seg)) and seg.rsplit(".", 1)[-1].lower() not in _FILE_EXT


__all__ = ["Resolved", "resolve", "reresolve", "new_routing", "legacy_routing", "is_legacy", "learn_doc",
           "learn_id_value", "learn_root", "learn_seen", "was_seen", "doc_literals", "scope_of", "service_of",
           "id_format", "is_marker", "is_method_segment", "note_open", "operation_key", "operation_matches", "key_matches",
           "ROUTING_V", "VAR_MIN"]
