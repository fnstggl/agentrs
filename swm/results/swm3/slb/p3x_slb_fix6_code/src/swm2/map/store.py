"""Storage of the software map in a git-versioned knowledge repository (``swm2.knowledge``; new glue, round 3).

One service map = one knowledge entry, written only through ``Repository.transaction`` (so every change is a
validated, attributed git commit, restorable with ``view_at`` / ``restore``, and scoped like any other entry):

* id ``map-<env>-<service>``; kind ``mechanism`` (how the software works) with ``owner="map"`` and
  ``payload_type="swm2.map.service/1"``: the payload namespace is this package's, not the world model's ``wm.*``;
* ``payload``: the service map (``l0.py``; the ``map/<service>.json`` of the brief), stored by the knowledge layer
  as ``entries/mechanism/map-<env>-<service>.payload.json``;
* ``body``: the map rendered as Markdown (``render.render_markdown``; the ``map/<service>.md`` of the brief), in
  ``entries/mechanism/map-<env>-<service>.md``;
* ``scope.paths``: the task scopes the service was observed in (``ab/sales``); ``derived_from``: the episodes (trace
  ids) it was built from; ``meta``: counts and the L0 digest.

Where it lives. ``SWMv2`` keeps the map in its OWN knowledge repository at ``<root>/map`` (``SWMConfig.map_learn``):
then nothing in the map can reach the executor through the knowledge briefing, the ``wm`` pull tool or the L2
learner's search when ``map_plugin`` is off, and the map head is checkpointed and restored like the knowledge head.
``MapStore`` accepts any ``Repository``; putting map entries into the main knowledge repository would put them in the
push catalog (``mechanism`` is a catalog kind) and is not done.

``export_files(dest)`` writes ``<service>.json`` and ``<service>.md`` per service (reports; not a second store).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from swm2.knowledge import Entry, Repository, Scope
from swm2.knowledge.schema import norm_path, path_ok

from .l0 import SCHEMA, MapBuilder, map_size
from .render import render_markdown

PAYLOAD_TYPE = SCHEMA
ENTRY_KIND = "mechanism"
OWNER = "map"
ID_PREFIX = "map-"
L0_AUTHOR = "learner/L0-map"


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(s)).strip("-.") or "x"


def entry_id(env: str, service: str) -> str:
    return f"{ID_PREFIX}{_slug(env)}-{_slug(service)}"[:96]


def l0_digest(payload: Mapping[str, Any]) -> str:
    """Digest of the L0 part of a payload (everything but the L3 summary)."""
    body = {k: v for k, v in payload.items() if k != "l3"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def make_entry(payload: Mapping[str, Any], *, old: Entry | None = None) -> Entry:
    p = json.loads(json.dumps(payload, sort_keys=True))
    svc, env = str(p["service"]), str(p.get("env", ""))
    size = map_size({svc: p})
    brief = (f"Map of the {svc} service ({env}): {size['routes']} routes, {size['error_fix']} error fixes, "
             f"{size['edges']} data-flow edges, from {p.get('n_episodes', 0)} episodes")[:300]
    paths = sorted({norm_path(s) for s in p.get("scopes", {}) if s and path_ok(norm_path(s))})
    return Entry(id=entry_id(env, svc), kind=ENTRY_KIND, brief=brief, body=render_markdown(p),
                 scope=Scope(paths=paths), status="hypothesis", owner=OWNER, payload_type=PAYLOAD_TYPE, payload=p,
                 tags=["map", _slug(svc).lower()], derived_from=sorted(dict.fromkeys(p.get("episodes", []))),
                 first_seen_t=old.first_seen_t if old is not None else None,
                 meta={"counts": {k: v for k, v in size.items() if k != "payload_bytes"}, "l0_digest": l0_digest(p),
                       "l3": bool(p.get("l3"))})


def is_map_entry(e: Entry | None) -> bool:
    return e is not None and e.payload_type == PAYLOAD_TYPE and e.owner == OWNER and isinstance(e.payload, dict)


class MapStore:
    """The map entries of one knowledge repository (or a read-only ``KnowledgeView`` of a snapshot)."""

    def __init__(self, source: Any) -> None:
        self.source = source

    @classmethod
    def open(cls, path: str | Path, *, create: bool = True) -> "MapStore":
        path = Path(path)
        if (path / "repo.json").exists():
            return cls(Repository.open(path))
        if not create:
            raise FileNotFoundError(f"no map repository at {path}")
        return cls(Repository.init(path, config={"write_policy": "off"}))

    @property
    def repo(self) -> Repository:
        if not isinstance(self.source, Repository):
            raise TypeError("this map store is a read-only view")
        return self.source

    @property
    def view(self) -> Any:
        return self.source.view if hasattr(self.source, "view") else self.source

    @property
    def head(self) -> str | None:
        return getattr(self.source, "head", None)

    def entries(self, env: str | None = None) -> list[Entry]:
        v = self.view
        out = []
        for i in v.ids(kinds=(ENTRY_KIND,), statuses=("hypothesis", "confirmed")):
            e = v.peek(i)
            if is_map_entry(e) and (env is None or e.payload.get("env") == env):
                out.append(e)
        return sorted(out, key=lambda e: e.id)

    def payloads(self, env: str | None = None) -> dict[str, dict[str, Any]]:
        """service -> payload (deep copies). With ``env=None`` and several environments, the key is
        ``<env>/<service>``."""
        ents = self.entries(env)
        envs = {e.payload.get("env") for e in ents}
        out = {}
        for e in ents:
            p = json.loads(json.dumps(e.payload))
            out[p["service"] if (env is not None or len(envs) <= 1) else f"{p.get('env')}/{p['service']}"] = p
        return out

    def builder(self, env: str, **kw: Any) -> MapBuilder:
        """A builder seeded with the stored maps of ``env`` (AutomationBench: ``MapBuilder.for_ab``)."""
        maps = self.payloads(env)
        if env == "automationbench" and not kw:
            return MapBuilder.for_ab(maps=maps)
        return MapBuilder(env, maps=maps, **kw)

    def write(self, payloads: Mapping[str, Mapping[str, Any]], *, message: str, t: int | None = None,
              author: str = L0_AUTHOR, services: Iterable[str] | None = None) -> str | None:
        """Write (add or replace) the given service maps in ONE transaction. Returns the commit, None if nothing
        changed."""
        names = sorted(services) if services is not None else sorted(payloads)
        if not names:
            return None
        with self.repo.transaction(message, t=t, author=author) as tx:
            for s in names:
                p = payloads[s]
                eid = entry_id(str(p.get("env", "")), str(p["service"]))
                tx.put(make_entry(p, old=tx.peek(eid)))
            tx.note(map={"services": names})
        return tx.result.snapshot_id if tx.result else None

    def export_files(self, dest: str | Path, env: str | None = None) -> list[str]:
        """``<dest>/<service>.json`` + ``<dest>/<service>.md`` for every map entry (report copies)."""
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        out = []
        for e in self.entries(env):
            name = _slug(e.payload["service"]) if env is not None else _slug(f"{e.payload.get('env')}-{e.payload['service']}")
            (dest / f"{name}.json").write_text(json.dumps(e.payload, indent=1, sort_keys=True) + "\n")
            (dest / f"{name}.md").write_text(e.body)
            out += [f"{name}.json", f"{name}.md"]
        return out


def update_from_traces(store: MapStore, env: str, traces: Iterable[tuple[Any, str, str]], *, message: str,
                       t: int | None = None, builder: MapBuilder | None = None) -> dict[str, Any]:
    """L0: fold ``(trace, ref, scope)`` triples into the stored maps of ``env`` and write the changed services in one
    transaction. Returns {"commit", "services", "traces"}."""
    b = builder or store.builder(env)
    changed: set[str] = set()
    n = 0
    for tr, ref, scope in traces:
        changed |= b.observe(tr, scope=scope, ref=ref)
        n += 1
    pays = b.payloads()
    commit = store.write(pays, message=message, t=t, services=sorted(changed)) if changed else None
    return {"commit": commit, "services": sorted(changed), "traces": n}


__all__ = ["MapStore", "PAYLOAD_TYPE", "ENTRY_KIND", "OWNER", "entry_id", "make_entry", "is_map_entry", "l0_digest",
           "update_from_traces", "L0_AUTHOR"]
