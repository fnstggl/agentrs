"""Read side of the repository: a ``KnowledgeView`` over one committed state (HEAD or any snapshot).

Pull interface for the acting agent (``search``, ``read``, ``recall``, ``history``) and typed accessors for the
other teams (``get``, ``payload``, ``entries``). The push package lives in ``serving.py``, the docket queries in
``docket.py``; both are reachable from here as methods.
"""
from __future__ import annotations

import copy
import dataclasses
from typing import Any, Iterable, Iterator, Mapping, Sequence

from .retrieval import BM25Index, CorpusStats, Embedder, VectorCache, cosine, tokenize
from .schema import (ACTIVE_STATUSES, Entry, ancestors, approx_tokens, norm_path, scope_closeness,
                     scope_relation, situation_match)

STATUS_PRIOR = {"confirmed": 1.0, "hypothesis": 0.5, "contradicted": 0.2, "retired": 0.0}
READ_OUT_CHARS = 24000  # hermit mwm_core/wm_tools.py:52 MEMORY_OUT_CHARS
W_SCOPE, W_STATUS, W_EVIDENCE = 0.25, 0.05, 0.02
# Where a scoped search takes its BM25 corpus statistics (IDF, document count, average document length):
#   'scope'  -- over the entries eligible at the query scope (the default), so entries in other scopes cannot
#               change the ranking inside it;
#   'global' -- over the whole repository (the behaviour before 2026-12-10; kept for comparison only).
# Override per view with config["bm25_stats"] or per call with ``search(..., bm25_stats=...)``.
BM25_STATS_MODES = ("scope", "global")
BM25_STATS_DEFAULT = "scope"


@dataclasses.dataclass
class Hit:
    id: str
    kind: str
    status: str
    brief: str
    score: float
    scope_rel: str | None
    scope: str
    last_confirmed_t: int | None = None
    n_for: int = 0
    n_against: int = 0

    def line(self) -> str:
        return f"[{self.id}] {self.brief}"


def index_fields(e: Entry) -> dict[str, str]:
    return {
        "brief": e.brief, "body": e.body, "when": " ".join([e.scope.when, e.open]),
        "tags": " ".join(e.tags), "scope": " ".join(e.scope.paths), "id": e.id.replace("-", " "),
    }


class KnowledgeView:
    """Read-only access to one state of the repository. Iteration orders are sorted by id, so every output is
    deterministic across processes (no set/hash ordering leaks into results)."""

    def __init__(self, entries: Mapping[str, Entry], briefings: Mapping[str, str] | None = None,
                 config: Mapping[str, Any] | None = None, snapshot_id: str | None = None,
                 embedder: Embedder | None = None):
        self._entries: dict[str, Entry] = dict(sorted(entries.items()))
        self._briefings: dict[str, str] = dict(sorted((briefings or {}).items()))
        self.config: dict[str, Any] = dict(config or {})
        self.snapshot_id = snapshot_id
        self._index: BM25Index | None = None
        self._scopes: dict[str, set[str]] | None = None
        self._scope_stats: dict[str, CorpusStats] = {}  # query scope -> BM25 stats; dropped on every write
        self._vectors = VectorCache(embedder) if embedder else None

    # ------------------------------------------------------------------------------------------ accessors
    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, entry_id: str) -> bool:
        return entry_id in self._entries

    def ids(self, kinds: Sequence[str] | None = None, statuses: Sequence[str] | None = None) -> list[str]:
        return [i for i, e in self._entries.items()
                if (kinds is None or e.kind in kinds) and (statuses is None or e.status in statuses)]

    def entries(self, kinds: Sequence[str] | None = None, statuses: Sequence[str] | None = None) -> Iterator[Entry]:
        """Deep copies, sorted by id."""
        for i in self.ids(kinds, statuses):
            yield copy.deepcopy(self._entries[i])

    def get(self, entry_id: str) -> Entry:
        """A deep copy of the entry (mutating it changes nothing until put back in a transaction)."""
        if entry_id not in self._entries:
            raise KeyError(entry_id)
        return copy.deepcopy(self._entries[entry_id])

    def peek(self, entry_id: str) -> Entry | None:
        """The stored object itself, without copying -- do not mutate."""
        return self._entries.get(entry_id)

    def payload(self, entry_id: str) -> Any:
        return copy.deepcopy(self._entries[entry_id].payload)

    def briefing(self, scope: str = "") -> str:
        return self._briefings.get(norm_path(scope), "")

    def briefings(self) -> dict[str, str]:
        return dict(self._briefings)

    def resolve(self, entry_id: str) -> str:
        """Follow ``superseded_by`` to the entry that currently stands for ``entry_id``."""
        seen = set()
        cur = entry_id
        while cur in self._entries and self._entries[cur].superseded_by and cur not in seen:
            seen.add(cur)
            cur = self._entries[cur].superseded_by  # type: ignore[assignment]
        return cur

    # ------------------------------------------------------------------------------------------ indexes
    @property
    def index(self) -> BM25Index:
        if self._index is None:
            idx = BM25Index()
            for i, e in self._entries.items():
                idx.add(i, index_fields(e))
            self._index = idx
        return self._index

    @property
    def scope_index(self) -> dict[str, set[str]]:
        if self._scopes is None:
            s: dict[str, set[str]] = {}
            for i, e in self._entries.items():
                for p in (e.scope.paths or [""]):
                    s.setdefault(p, set()).add(i)
            self._scopes = s
        return self._scopes

    def _apply_changes(self, changed: Mapping[str, Entry], briefings: Mapping[str, str | None]) -> None:
        """Used by the Repository after a commit: update entries and indexes incrementally."""
        if changed:
            self._scope_stats.clear()
        for i, e in changed.items():
            old = self._entries.get(i)
            if self._scopes is not None and old is not None:
                for p in (old.scope.paths or [""]):
                    self._scopes.get(p, set()).discard(i)
            self._entries[i] = e
            if self._index is not None:
                self._index.add(i, index_fields(e))
            if self._scopes is not None:
                for p in (e.scope.paths or [""]):
                    self._scopes.setdefault(p, set()).add(i)
        if changed:
            self._entries = dict(sorted(self._entries.items()))
        for path, text in briefings.items():
            if text:
                self._briefings[path] = text
            else:
                self._briefings.pop(path, None)
        self._briefings = dict(sorted(self._briefings.items()))

    def in_scope_ids(self, scope: str) -> set[str]:
        """Ids whose scope applies at ``scope`` (ancestors, global) or lies below it; excludes are not yet
        removed (``scope_relation`` does that)."""
        q = norm_path(scope)
        si = self.scope_index
        if q == "":
            return set(self._entries)
        out: set[str] = set()
        for a in ancestors(q):
            out |= si.get(a, set())
        pre = q + "/"
        for p, ids in si.items():
            if p.startswith(pre):
                out |= ids
        return out

    def eligible_ids(self, scope: str) -> frozenset[str]:
        """Ids a filtered search at ``scope`` may return, by scope alone: the entry applies at the scope (same
        scope, an ancestor, global) or lies below it, and the scope is not excluded. ``where`` constraints,
        kinds and statuses are per query and not applied here."""
        q = norm_path(scope)
        if q == "":
            return frozenset(self._entries)
        return frozenset(i for i in self.in_scope_ids(q)
                         if scope_relation(self._entries[i].scope, q) not in (None, "excluded"))

    def scope_stats(self, scope: str) -> CorpusStats:
        """BM25 corpus statistics over ``eligible_ids(scope)``, cached per scope until the next write."""
        q = norm_path(scope)
        st = self._scope_stats.get(q)
        if st is None:
            st = self.index.stats_over(self.eligible_ids(q))
            self._scope_stats[q] = st
        return st

    def _bm25_mode(self, override: str | None) -> str:
        mode = override or self.config.get("bm25_stats") or BM25_STATS_DEFAULT
        if mode not in BM25_STATS_MODES:
            raise ValueError(f"bm25_stats must be one of {BM25_STATS_MODES}, not {mode!r}")
        return mode

    # ------------------------------------------------------------------------------------------ pull: search
    def search(self, query: str, scope: str | None = None, kinds: Sequence[str] | None = None, k: int = 10, *,
               statuses: Sequence[str] = ACTIVE_STATUSES, context: Mapping[str, Any] | None = None,
               scope_mode: str = "filter", alpha: float = 0.5, exclude: Iterable[str] = (),
               bm25_stats: str | None = None) -> list[Hit]:
        """Rank entries for ``query``. ``scope_mode``: 'filter' drops entries whose scope is disjoint from or
        excludes ``scope``; 'boost' keeps them with no scope bonus; 'off' ignores scope. ``context`` (the
        agent's situation, field -> value) drops entries whose ``where``/``where_not`` it violates.
        ``bm25_stats`` ('scope' default, or 'global' for comparison): with a filtered scope, BM25 statistics
        come from the entries eligible at that scope, not from the whole repository."""
        q = norm_path(scope)
        skip = set(exclude)
        allowed: set[str] | frozenset[str] | None = None
        stats: CorpusStats | None = None
        if q and scope_mode == "filter":
            if self._bm25_mode(bm25_stats) == "scope":
                stats = self.scope_stats(q)
                allowed = stats.members
            else:
                allowed = self.in_scope_ids(q)
        toks = tokenize(query)
        lex = self.index.scores(toks, allowed, stats) if toks else {}
        cands: Iterable[str]
        if self._vectors is not None and toks:
            cands = allowed if allowed is not None else self._entries.keys()
        elif toks:
            cands = lex.keys()
        else:
            cands = allowed if allowed is not None else self._entries.keys()
        kinds_s = set(kinds) if kinds is not None else None
        stat_s = set(statuses) if statuses is not None else None
        rows = []
        for i in cands:
            if i in skip:
                continue
            e = self._entries[i]
            if kinds_s is not None and e.kind not in kinds_s:
                continue
            if stat_s is not None and e.status not in stat_s:
                continue
            rel = scope_relation(e.scope, q) if (q and scope_mode != "off") else "any"
            if rel == "excluded" and scope_mode == "filter":
                continue
            if rel is None and scope_mode == "filter":
                continue
            if not situation_match(e.scope, context):
                continue
            rows.append((i, e, rel))
        if not rows:
            return []
        max_lex = max((lex.get(i, 0.0) for i, _, _ in rows), default=0.0) or 1.0
        cos: dict[str, float] = {}
        if self._vectors is not None and toks:
            qv = self._vectors.vectors([query])[0]
            vecs = self._vectors.vectors([r[1].search_text() for r in rows])
            cos = {r[0]: max(0.0, cosine(qv, v)) for r, v in zip(rows, vecs)}
        hits = []
        for i, e, rel in rows:
            s = lex.get(i, 0.0) / max_lex
            if cos:
                s = (1.0 - alpha) * s + alpha * cos.get(i, 0.0)
                if s <= 0.0:
                    continue
            elif toks and i not in lex:
                continue
            closeness = scope_closeness(e.scope, q) if (q and scope_mode != "off") else 0.0
            s += W_SCOPE * closeness + W_STATUS * STATUS_PRIOR[e.status] + W_EVIDENCE * min(1.0, e.n_for / 5.0)
            hits.append(Hit(i, e.kind, e.status, e.brief, round(s, 6), rel, e.scope.label(), e.last_confirmed_t,
                            e.n_for, e.n_against))
        hits.sort(key=lambda h: (-h.score, h.id))
        return hits[: max(0, int(k))]

    # ------------------------------------------------------------------------------------------ pull: recall
    def recall(self, scope: str = "", kinds: Sequence[str] | None = None, k: int = 50, *,
               statuses: Sequence[str] = ACTIVE_STATUSES, context: Mapping[str, Any] | None = None) -> list[Hit]:
        """Everything that applies at ``scope`` or lies below it, most specific and best-evidenced first."""
        q = norm_path(scope)
        kinds_s = set(kinds) if kinds is not None else None
        rows = []
        for i in self.in_scope_ids(q):
            e = self._entries[i]
            if kinds_s is not None and e.kind not in kinds_s:
                continue
            if statuses is not None and e.status not in statuses:
                continue
            rel = scope_relation(e.scope, q)
            if rel in (None, "excluded") or not situation_match(e.scope, context):
                continue
            c = scope_closeness(e.scope, q)
            rows.append((c, STATUS_PRIOR[e.status], e.n_for, e.last_confirmed_t if e.last_confirmed_t is not None
                         else -1, i, e, rel))
        rows.sort(key=lambda r: (-r[0], -r[1], -r[2], -r[3], r[4]))
        return [Hit(i, e.kind, e.status, e.brief, round(c, 6), rel, e.scope.label(), e.last_confirmed_t, e.n_for,
                    e.n_against) for c, _, _, _, i, e, rel in rows[: max(0, int(k))]]

    # ------------------------------------------------------------------------------------------ pull: read
    def read(self, entry_id: str, max_chars: int = READ_OUT_CHARS) -> str:
        """The entry rendered for an agent: header facts in words, then the body. Legible error otherwise
        (hermit ``read_memory``, mwm_core/wm_tools.py:263-283: close matches on a miss)."""
        entry_id = (entry_id or "").strip().removesuffix(".md")
        e = self._entries.get(entry_id)
        if e is None:
            needle = entry_id.lower()
            near = [i for i in self._entries if needle and needle in i.lower()][:5]
            if not near and needle:
                qt = set(tokenize(entry_id))
                near = [h.id for h in self.search(" ".join(qt), k=5, statuses=None)] if qt else []
            hint = f" -- close matches: {', '.join(near)}" if near else ""
            return f"no entry named {entry_id!r}{hint}"
        text = render_entry(e, self)
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n[... truncated at {max_chars} chars of {len(text)}]"
        return text

    def history(self, entry_id: str) -> list[dict[str, Any]]:
        """Validity history of an entry: what it replaced (merged_from / supersedes, recursively), its drift
        events, and what replaced it (superseded_by chain)."""
        if entry_id not in self._entries:
            return []
        out: list[dict[str, Any]] = []
        back = [entry_id]
        seen = {entry_id}
        while back:
            cur = back.pop(0)
            e = self._entries.get(cur)
            if e is None:
                continue
            for rel in ("supersedes", "merged_from"):
                for p in e.link(rel):
                    if p not in seen and p in self._entries:
                        seen.add(p)
                        pe = self._entries[p]
                        out.append({"rel": rel, "id": p, "replaced_by": cur, "brief": pe.brief,
                                    "valid_from_t": pe.valid_from_t, "valid_to_t": pe.valid_to_t,
                                    "status": pe.status})
                        back.append(p)
        e = self._entries[entry_id]
        for d in e.drift:
            out.append({"rel": "drift", "id": entry_id, "t": d.t, "before": d.before, "after": d.after,
                        "evidence": list(d.evidence), "note": d.note})
        cur = e
        while cur.superseded_by and cur.superseded_by in self._entries and cur.superseded_by not in seen:
            nxt = self._entries[cur.superseded_by]
            seen.add(nxt.id)
            out.append({"rel": "superseded_by", "id": nxt.id, "replaces": cur.id, "brief": nxt.brief,
                        "valid_from_t": nxt.valid_from_t, "status": nxt.status})
            cur = nxt
        return out

    # ------------------------------------------------------------------------------------------ push / docket
    def package(self, task: str = "", scope: str = "", **kw: Any):
        from .serving import build_package
        return build_package(self, task=task, scope=scope, **kw)

    def docket(self, scope: str = "", **kw: Any):
        from .docket import docket
        return docket(self, scope=scope, **kw)

    def settleable(self, scope: str = "", context: Mapping[str, Any] | None = None, **kw: Any):
        from .docket import settleable
        return settleable(self, scope=scope, context=context, **kw)

    # ------------------------------------------------------------------------------------------ stats
    def stats(self, kinds: Sequence[str] | None = None) -> dict[str, Any]:
        by_kind: dict[str, dict[str, int]] = {}
        tokens_active = 0
        n_active = 0
        for e in self._entries.values():
            if kinds is not None and e.kind not in kinds:
                continue
            by_kind.setdefault(e.kind, {}).setdefault(e.status, 0)
            by_kind[e.kind][e.status] += 1
            if e.active:
                n_active += 1
                tokens_active += approx_tokens(e.brief + "\n" + e.body)
        return {"entries": sum(sum(v.values()) for v in by_kind.values()), "active": n_active,
                "active_tokens": tokens_active, "by_kind": dict(sorted(by_kind.items())),
                "briefings": len(self._briefings), "snapshot_id": self.snapshot_id}


# ---------------------------------------------------------------------------------------------- rendering
def _evidence_line(e: Entry) -> str:
    parts = []

    def ids(xs: list[str], cap: int = 8) -> str:
        return ", ".join(xs[:cap]) + (f", +{len(xs) - cap} more" if len(xs) > cap else "")

    parts.append(f"{e.n_for} for" + (f" ({ids(e.evidence_for)})" if e.evidence_for else ""))
    parts.append(f"{e.n_against} against" + (f" ({ids(e.evidence_against)})" if e.evidence_against else ""))
    s = "evidence: " + ", ".join(parts)
    if e.last_confirmed_t is not None:
        s += f"; last confirmed t={e.last_confirmed_t}"
    if e.first_seen_t is not None:
        s += f" (first seen t={e.first_seen_t})"
    return s


def render_entry(e: Entry, view: KnowledgeView | None = None) -> str:
    lines = [f"[{e.id}] {e.kind} · {e.status} · scope {e.scope.label()}"]
    lines.append(f"brief: {e.brief}")
    if e.superseded_by:
        lines.append(f"SUPERSEDED by [{e.superseded_by}]" + (f" from t={e.valid_to_t}" if e.valid_to_t is not None
                                                              else "") + " -- read that entry instead")
    if e.scope.when:
        lines.append(f"applies when: {e.scope.when}")
    if e.scope.not_when:
        lines.append(f"does NOT apply when: {e.scope.not_when}")
    if e.scope.where:
        lines.append("situation: " + "; ".join(f"{k} in {v}" for k, v in e.scope.where.items()))
    if e.scope.where_not:
        lines.append("not in situation: " + "; ".join(f"{k} in {v}" for k, v in e.scope.where_not.items()))
    if e.valid_from_t is not None or e.valid_to_t is not None:
        lines.append(f"valid: t={e.valid_from_t if e.valid_from_t is not None else '?'}.."
                     f"{e.valid_to_t if e.valid_to_t is not None else 'now'}")
    lines.append(_evidence_line(e))
    if e.derived_from:
        lines.append("derived_from: " + ", ".join(e.derived_from))
    for d in e.drift:
        lines.append(f"drift: t={d.t} {d.before} -> {d.after}" + (f" [{', '.join(d.evidence)}]" if d.evidence else "")
                     + (f" ({d.note})" if d.note else ""))
    if e.open:
        lines.append(f"open: {e.open}")
    for rel, ids in sorted(e.links.items()):
        if not ids:
            continue
        if view is not None and rel in ("exceptions", "parent", "supersedes", "merged_from", "conflicts",
                                         "examples"):
            for i in ids:
                o = view.peek(i)
                lines.append(f"{rel}: [{i}] {o.brief if o else '(missing)'}"
                             + (f" ({o.status})" if o is not None and o.status != 'confirmed' else ""))
        else:
            lines.append(f"{rel}: " + ", ".join(ids))
    if e.kind in ("mechanism", "skill") or e.payload is not None:
        lines.append(f"payload: {e.payload_type or '?'} (owner {e.owner or '?'}; opaque -- fetch with payload(id))")
    if e.question is not None:
        q = e.question
        lines.append(f"question ({q.state}, priority {q.priority:g}): {q.question}")
        if q.working_default:
            lines.append(f"working default: {q.working_default}")
        for c in q.candidates:
            lines.append(f"  candidate {c.label} [{c.status}]: {c.statement}" + (f" -> [{c.entry_id}]" if c.entry_id
                                                                                 else ""))
        for s in q.settle:
            lines.append(f"  settled by: {s.description}" + (f" | scope {s.scope}" if s.scope else "")
                         + (f" | situation {s.where}" if s.where else "") + (f" | do: {s.probe}" if s.probe else ""))
            for lab, meaning in s.outcomes.items():
                lines.append(f"    if {lab}: {meaning}")
        if q.resolution:
            lines.append(f"resolution: {q.resolution}" + (f" [{', '.join(q.resolved_by)}]" if q.resolved_by else ""))
    if e.contradiction is not None:
        c = e.contradiction
        lines.append(f"conflict ({c.state}) between: " + ", ".join(f"[{i}]" for i in c.entries))
        for i in c.entries:
            ev = c.evidence.get(i, [])
            o = view.peek(i) if view is not None else None
            lines.append(f"  [{i}] {o.brief if o else ''} -- evidence: {', '.join(ev) if ev else '(none listed)'}")
        if c.resolution:
            lines.append(f"resolution: {c.resolution}" + (f" (kept [{c.winner}])" if c.winner else ""))
    if e.tags:
        lines.append("tags: " + ", ".join(e.tags))
    out = "\n".join(lines)
    if e.body:
        out += "\n\n" + e.body
    return out
