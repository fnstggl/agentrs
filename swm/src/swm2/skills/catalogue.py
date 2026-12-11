"""The agent-visible endpoint catalogue, used to ground skill effects (diagnosis §4.2 stage 5c/5d).

A catalogue is public documentation the acting agent can read (on AutomationBench: the ``api_search`` schemas), never
hidden state. Each entry has an id, an HTTP method, a URL template with ``{param}`` path segments, and the request
body's top-level fields when the documentation states them (``parameters`` with ``location: body``, or a
``Body: {name (optional, string), ...}`` description, parsed at nesting depth 1).

``ground(capability)`` returns the ids of the entries a capability template can address: a template is instantiated
with a dummy value for every ``{}`` and matched against every entry's URL pattern with the same method.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from typing import Any, Iterable

READ_VERBS = ("search", "list", "get", "query", "batchget", "history", "info", "lookup", "read", "find", "count",
              "export", "retrieve", "fetch")


@dataclasses.dataclass
class CatalogueEntry:
    id: str
    method: str
    url: str                      # host/path with {param} segments, no scheme
    body_fields: list[str] = dataclasses.field(default_factory=list)
    query_params: list[str] = dataclasses.field(default_factory=list)
    description: str = ""
    request: str = ""
    service: str = ""
    _rx: re.Pattern[str] | None = dataclasses.field(default=None, repr=False, compare=False)

    @property
    def regex(self) -> re.Pattern[str]:
        if self._rx is None:
            self._rx = re.compile("".join("[^/]+" if p.startswith("{") else re.escape(p)
                                          for p in re.split(r"(\{[^}]*\})", self.url)))
        return self._rx

    @property
    def is_read(self) -> bool:
        """GET, or a POST whose operation name is a read verb (search/query endpoints)."""
        if self.method == "GET":
            return True
        last = re.split(r"[.:/]", self.id)[-1].lower()
        return any(last == v or last.endswith(v) or last.startswith(v) for v in READ_VERBS) and \
            self.method == "POST" and "create" not in last


def parse_body_fields(request: Any) -> list[str]:
    """Top-level field names of a ``Body: {a (optional, string), b: {...}, ...}`` description (or the keys of a
    structured request description)."""
    if isinstance(request, dict):
        return [str(k) for k in request]
    if not request or not isinstance(request, str):
        return []
    i = request.find("{")
    if i < 0:
        return []
    depth, field, out, j = 0, "", [], i
    expecting = True
    while j < len(request):
        c = request[j]
        if c in "{[(":
            depth += 1
            if depth == 1 and c == "{":
                expecting = True
                j += 1
                continue
        elif c in "}])":
            depth -= 1
            if depth == 0:
                break
        if depth == 1:
            if c == ",":
                expecting = True
                field = ""
            elif expecting:
                if c.isalnum() or c in "_$-.":
                    field += c
                elif field:
                    name = field.strip().rstrip("?")
                    if name and name not in out:
                        out.append(name)
                    expecting = False
                    field = ""
        j += 1
    return out


class Catalogue:
    def __init__(self, entries: Iterable[CatalogueEntry]):
        self.entries = list(entries)
        self.by_id = {e.id: e for e in self.entries}
        self._by_method: dict[str, list[CatalogueEntry]] = {}
        for e in self.entries:
            self._by_method.setdefault(e.method, []).append(e)

    def __len__(self) -> int:
        return len(self.entries)

    def vocabulary(self) -> frozenset[str]:
        """Lower-cased literal words of the documented URL templates (hosts, path segments and their dotted /
        dashed parts; never a ``{param}`` slot): API vocabulary, never instance data (review 3: "values" and
        "spreadsheets" were held as memorised words)."""
        out: set[str] = set()
        for e in self.entries:
            for seg in e.url.split("/"):
                if "{" in seg or not seg:
                    continue
                out.add(seg.lower())
                out |= {t.lower() for t in re.split(r"[.\-_:]+", seg) if t}
        return frozenset(out)

    def fingerprint(self) -> str:
        """Digest of what the agent can read about the endpoints (drift trigger for re-grounding, stage 13)."""
        h = hashlib.sha256()
        for e in sorted(self.entries, key=lambda x: x.id):
            h.update(json.dumps([e.id, e.method, e.url, e.body_fields, e.query_params]).encode())
        return h.hexdigest()[:16]

    def match(self, method: str, url: str) -> list[CatalogueEntry]:
        """Entries that a concrete request (method, host/path) addresses."""
        u = re.sub(r"^https?://", "", url.split("?")[0])
        return [e for e in self._by_method.get(method.upper(), []) if e.regex.fullmatch(u)]

    def ground(self, capability: str) -> list[str]:
        if " " not in capability:
            return [f"tool:{capability}"]
        m, t = capability.split(" ", 1)
        probe = t.replace("{}", "x0x0")
        return [e.id for e in self.match(m, probe)]

    def entry_for(self, capability: str) -> CatalogueEntry | None:
        ids = [i for i in self.ground(capability) if not i.startswith("tool:")]
        if len(ids) != 1:
            return None
        return self.by_id[ids[0]]


def tool_catalogue(tool_schemas: list[dict[str, Any]], *, writes: Iterable[str] = ()) -> Catalogue:
    """A catalogue of plain tools (one entry per tool, no URLs), for environments without an HTTP fetch tool."""
    w = set(writes)
    out = []
    for s in tool_schemas:
        f = s.get("function", s)
        props = list((f.get("parameters") or {}).get("properties", {}))
        out.append(CatalogueEntry(id=f"tool:{f['name']}", method="POST" if f["name"] in w else "GET",
                                  url=f["name"], body_fields=props, description=f.get("description", "")))
    return Catalogue(out)


__all__ = ["CatalogueEntry", "Catalogue", "parse_body_fields", "tool_catalogue", "READ_VERBS"]
