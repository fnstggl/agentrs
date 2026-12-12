"""``MapPlugin``: the bounded map card in the executor's briefing (new glue, round 3, Team MAP).

Runtime plugin (``swm2.runtime.loop`` protocol, pattern of ``swm2.core.plugins.KnowledgePlugin``): ``brief(task)``
returns the card (push only: no tool, no per-action hook). OFF BY DEFAULT: ``SWMv2`` adds it only with
``SWMConfig.map_plugin=True`` (switchable per condition); nothing else serves the map.

Which services (``select_services``):

* **scope known** -- the services whose map entry was observed in the task's scope (entry ``scope.paths``; the
  scope, an ancestor or a descendant), ranked by BM25 relevance of the task instruction to the service's map text,
  then by episodes in that scope;
* **scope unknown** (no service observed there, or no scope) -- retrieval: BM25 over all map cards of the
  environment with the instruction as query, services with a positive score only.

At most ``max_services`` services; the card is ``render.render_card`` under ``budget_tokens`` (default 600). The
trace records mode, services, scores, tokens, budget, the card's sha256 and the map head.
"""
from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

from swm2.knowledge.retrieval import BM25Index, tokenize
from swm2.knowledge.schema import approx_tokens, norm_path, scope_relation, Scope
from swm2.runtime.loop import BasePlugin

from .render import render_card
from .store import MapStore

DEFAULT_TOKENS = 600
DEFAULT_SERVICES = 4


def service_doc(p: Mapping[str, Any]) -> dict[str, str]:
    """BM25 fields of a service map: name and hosts (weighted), route segments, field names."""
    routes = " ".join(r.get("route", "").replace("/", " ").replace(".", " ").replace("{id}", " ")
                      for r in p.get("routes", {}).values())
    fields = " ".join(f.replace(".", " ").replace("[]", " ") for r in p.get("routes", {}).values()
                      for f in list(r.get("args", {})) + list(r.get("response", {}).get("keys", {})))
    hosts = " ".join(h.replace(".", " ") for h in p.get("hosts", {}))
    return {"brief": f"{p.get('service', '')} {hosts}", "tags": str(p.get("service", "")), "body": f"{routes} {fields}"}


def in_scope(p: Mapping[str, Any], scope: str) -> int:
    """Episodes in which the service was seen at ``scope`` (its scope paths that are the scope, an ancestor or a
    descendant of it)."""
    q = norm_path(scope)
    if not q:
        return 0
    n = 0
    for s, c in p.get("scopes", {}).items():
        if norm_path(s) and scope_relation(Scope(paths=[norm_path(s)]), q) in ("exact", "general", "specific"):
            n += int(c)
    return n


def select_services(payloads: Mapping[str, Mapping[str, Any]], *, instruction: str, scope: str,
                    max_services: int = DEFAULT_SERVICES) -> tuple[list[str], dict[str, Any]]:
    """(service names in card order, info {mode, scores, in_scope})."""
    idx = BM25Index()
    for s, p in sorted(payloads.items()):
        idx.add(s, service_doc(p))
    scores = idx.scores(tokenize(instruction or "")) if instruction else {}
    inscope = {s: in_scope(p, scope) for s, p in payloads.items()}
    cand = [s for s in payloads if inscope[s] > 0]
    if cand:
        mode = "scope"
        order = sorted(cand, key=lambda s: (-round(scores.get(s, 0.0), 6), -inscope[s], s))
    else:
        mode = "retrieval"
        order = sorted((s for s in payloads if scores.get(s, 0.0) > 0), key=lambda s: (-scores[s], s))
    chosen = order[:max_services]
    return chosen, {"mode": mode, "scores": {s: round(scores.get(s, 0.0), 4) for s in chosen},
                    "in_scope": {s: inscope[s] for s in chosen}, "candidates": len(order)}


def map_card(payloads: Mapping[str, Mapping[str, Any]], *, instruction: str, scope: str,
             budget_tokens: int = DEFAULT_TOKENS, max_services: int = DEFAULT_SERVICES) -> tuple[str, dict[str, Any]]:
    """(card text, info) for one task. ``""`` when no service applies."""
    chosen, info = select_services(payloads, instruction=instruction, scope=scope, max_services=max_services)
    text, cinfo = render_card([payloads[s] for s in chosen], budget_tokens)
    info.update(cinfo)
    return text, info


class MapPlugin(BasePlugin):
    """Adds the map card to the briefing. ``source``: a ``MapStore``, a knowledge ``Repository`` / ``KnowledgeView``
    holding map entries, or ``{service: payload}``. ``env``: only that environment's maps (``dev.name``)."""

    name = "map"

    def __init__(self, source: Any, scope: str, *, env: str | None = None, budget_tokens: int = DEFAULT_TOKENS,
                 max_services: int = DEFAULT_SERVICES, trace: dict[str, Any] | None = None) -> None:
        self.source = source
        self.scope = scope
        self.env = env
        self.budget = int(budget_tokens)
        self.max_services = int(max_services)
        self.trace = trace if trace is not None else {}

    def payloads(self) -> dict[str, dict[str, Any]]:
        if isinstance(self.source, Mapping):
            return {s: dict(p) for s, p in self.source.items()
                    if self.env is None or p.get("env") in (None, "", self.env)}
        store = self.source if isinstance(self.source, MapStore) else MapStore(self.source)
        return store.payloads(self.env)

    def head(self) -> str | None:
        src = self.source.source if isinstance(self.source, MapStore) else self.source
        return getattr(src, "head", None) or getattr(src, "snapshot_id", None)

    def brief(self, task: Any) -> str:
        instr = str(getattr(task, "instruction", ""))[:2000]
        text, info = map_card(self.payloads(), instruction=instr, scope=self.scope, budget_tokens=self.budget,
                              max_services=self.max_services)
        self.trace.update(mode=info.get("mode"), services=info.get("services", []), scores=info.get("scores", {}),
                          in_scope=info.get("in_scope", {}), shown=info.get("shown", {}),
                          left_out=info.get("left_out", {}), tokens=approx_tokens(text), budget=self.budget,
                          sha256=hashlib.sha256(text.encode()).hexdigest(), map_head=self.head(), scope=self.scope)
        return text


def map_plugin_for(store: MapStore | None, scope: str, *, env: str | None, budget_tokens: int = DEFAULT_TOKENS,
                   trace: dict[str, Any] | None = None) -> MapPlugin | None:
    """The plugin ``SWMv2`` adds when ``SWMConfig.map_plugin`` is on (None without a map store)."""
    if store is None:
        return None
    return MapPlugin(store, scope, env=env, budget_tokens=budget_tokens, trace=trace)


__all__ = ["MapPlugin", "map_card", "select_services", "service_doc", "in_scope", "map_plugin_for",
           "DEFAULT_TOKENS", "DEFAULT_SERVICES"]
