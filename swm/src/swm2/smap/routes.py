"""The map's own URL -> route-template resolution (``<service>/<route with {id}>``).

A path segment is a record id only with POSITIVE evidence; everything else is a literal (a collection / method name),
so two collections never collapse into one ``{id}`` because their names contain ``_`` or a digit. Evidence, in order:

1. documentation the agent read (``api_search`` results): the documented route templates of the service form a
   trie; a documented literal segment is never an id, a documented ``{slot}`` is one (a ``{...Type}``-like slot
   whose value is a plain word, next to documented literal siblings that have children, selects a sub-collection
   and stays literal: ``sobjects/{sObjectType}/{id}`` called as ``sobjects/User/<id>``);
2. the value was seen in an earlier observation of this episode (``known``);
3. the segment has an id format: digits, uuid, hex, e-mail, a ``prefix_123``-like token, characters no collection
   name has, or the prefix of id values this service returned earlier (``msg_...``);
4. the position varies: the same parent already had evidence-backed id children and the segment is a
   separator-word (``opp_acme`` under ``sobjects/Opportunity/``).

The knowledge (documented templates, hosts, id prefixes, id positions) lives in the map (``SMap.routing``), so it
persists and is shared by every episode; ``swm2.smap.build`` gathers it over all traces before replaying them
(templates of an older map migrate on rebuild). The service name starts from the shared convention
(``swm2.envs.ab.normalise_route``) and is then aliased: a path that names a known service on a gateway host
(``www.googleapis.com/gmail/...`` -> ``gmail``), an undocumented host carrying a known service's name
(``salesforce.example.com`` -> ``salesforce``).
"""
from __future__ import annotations

import dataclasses
import functools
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


def new_routing() -> dict[str, Any]:
    return {"hosts": {}, "docs": {}, "slots": {}, "idp": {}, "roots": {}}


@dataclasses.dataclass
class Resolved:
    service: str
    route: str                 # "<service>/<template>"
    ids: list[str]             # values of the id segments, in order
    tsegs: list[str]           # the path with ids as ``{p0}``, ``{p1}`` ... (re-issuable)
    host: str = ""
    basis: list[str] = dataclasses.field(default_factory=list)   # per id: doc | seen | format | prefix | varies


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


def resolve(url: str, routing: dict[str, Any] | None = None, known: Callable[[str], bool] | None = None,
            learn: bool = False) -> Resolved:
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


def learn_doc(routing: dict[str, Any], url: str) -> tuple[str, str]:
    """Record a documented URL template. -> (service, route template with ``{id}`` slots)."""
    base, raw = doc_template(url)
    host, _ = split_url(str(url or ""))
    service = service_of(routing, host, [s for s in raw[:1] if "{" not in s], base)
    routing.setdefault("hosts", {}).setdefault(host, service)
    tpl = "/".join(raw)
    d = routing.setdefault("docs", {}).setdefault(service, {})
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


__all__ = ["Resolved", "resolve", "new_routing", "learn_doc", "learn_id_value", "learn_root", "doc_literals",
           "scope_of", "service_of", "id_format", "is_method_segment"]
