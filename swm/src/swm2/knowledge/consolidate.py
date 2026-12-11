"""Consolidation primitives (G criterion). LLM-free: they detect, merge, supersede and report; the learner decides
what to merge.

* ``find_near_duplicates`` / ``find_value_conflicts`` / ``merge_candidates`` -- detection (exact prefix-filtered
  Jaccard over content tokens; numbers are compared separately, so "limit 500" vs "limit 1000" is a value
  conflict, never a duplicate). ``method="signature"`` compares normalised claim signatures instead
  (``hygiene.claim_signature``: identifiers and numbers removed, consistent stems, generic verbs folded; fact and
  rule compared with each other), which is what the write path uses (R2.2).
* ``merge_duplicate`` -- write-time merge: a new entry that duplicates an existing one is kept as a retired copy
  superseded by it, and the existing entry absorbs its evidence, provenance and tags (one commit).
* ``deduplicate`` -- keep one entry, retire the rest as superseded by it, union their provenance and evidence.
* ``merge`` -- replace several entries by a more general one; chosen members stay as child *exception* entries
  (links parent/exceptions, and their scopes are carved out of the general entry's scope).
* ``record_contradiction`` / ``resolve_contradiction`` -- a typed record linking conflicting entries with the
  evidence each rests on; resolution supersedes (never deletes) the losers, optionally as a dated drift.
* ``compression_report`` -- entries / tokens before -> after, what was merged into what, exceptions kept,
  provenance preserved or not.

hermit has no automatic consolidation (I_hermit.md §2.9: caps plus learner curation); its rule that
"demotion keeps the old value and its validity dates" (materials/skills/author-knowledge/SKILL.md:21-22) is why
nothing here deletes.
"""
from __future__ import annotations

import dataclasses
import math
import re
from typing import Any, Iterable, Mapping, Sequence

from .docket import close_question, open_question
from .hygiene import DEDUP_CLASSES, claim_signature
from .retrieval import Embedder, VectorCache, cosine, tokenize
from .schema import (ACTIVE_STATUSES, Candidate, ContradictionInfo, Entry, Scope, SettleCase, ValidationError,
                     approx_tokens, common_ancestor, is_within, payload_digest, union)

DEDUP_KINDS = ("fact", "rule", "example", "mechanism", "skill")
REPORT_KINDS = ("fact", "rule", "mechanism", "skill", "example")
_NUM = re.compile(r"^\d+(?:\.\d+)?$")
_ADDR = re.compile(r"^[a-z]+\d+$")  # record addresses such as e0017: provenance, not content


# ================================================================================================ helpers
def _iter(source: Any, kinds: Sequence[str] | None, statuses: Sequence[str] | None) -> Iterable[Entry]:
    """Entries of a KnowledgeView or a Transaction (staged state), sorted by id, not copied."""
    if hasattr(source, "ids") and hasattr(source, "peek") and not hasattr(source, "staged_ids"):
        for i in source.ids(kinds, statuses):
            yield source.peek(i)
    else:
        yield from source.entries(kinds, statuses)


def _content(e: Entry, fields: str = "claim", method: str = "jaccard") -> tuple[frozenset[str], frozenset[str]]:
    """(content words, numbers). 'claim' compares what the entry asserts (brief, when, not_when, open);
    'all' adds the body. Record addresses (e0017) are provenance, not content, and are ignored.
    ``method="signature"``: the normalised claim signature (``hygiene.claim_signature``) of brief/when/not_when."""
    if method == "signature":
        return claim_signature(e)
    if method != "jaccard":
        raise ValueError(f"unknown similarity method {method!r} (jaccard | signature)")
    parts = [e.brief, e.scope.when, e.scope.not_when, e.open]
    if fields == "all":
        parts.append(e.body)
    toks = [t for t in tokenize(" ".join(parts)) if not _ADDR.match(t)]
    words = frozenset(t for t in toks if not _NUM.match(t))
    nums = frozenset(t for t in toks if _NUM.match(t))
    return words, nums


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _scope_key(e: Entry) -> tuple:
    return tuple(sorted(e.scope.paths)), tuple(sorted(e.scope.excludes)), \
        tuple(sorted((k, tuple(v)) for k, v in e.scope.where.items()))


def _scopes_compatible(a: Entry, b: Entry, policy: str) -> bool:
    if policy == "any":
        return True
    if policy == "same":
        return _scope_key(a) == _scope_key(b)
    if policy == "overlap":
        pa, pb = a.scope.paths or [""], b.scope.paths or [""]
        return any(is_within(x, y) or is_within(y, x) for x in pa for y in pb)
    if policy == "siblings":
        pa, pb = a.scope.paths, b.scope.paths
        return len(pa) == 1 and len(pb) == 1 and pa[0] != pb[0] and "/" in pa[0] and "/" in pb[0] \
            and pa[0].rsplit("/", 1)[0] == pb[0].rsplit("/", 1)[0]
    raise ValueError(f"unknown scope policy {policy!r}")


def _kind_key(e: Entry, method: str) -> str:
    return DEDUP_CLASSES.get(e.kind, e.kind) if method == "signature" else e.kind


def similar_pairs(source: Any, *, threshold: float = 0.75, kinds: Sequence[str] = DEDUP_KINDS,
                  statuses: Sequence[str] = ACTIVE_STATUSES, scope_policy: str = "same",
                  embedder: Embedder | None = None, embed_weight: float = 0.0, fields: str = "claim",
                  method: str = "jaccard") -> list[tuple[str, str, float, bool]]:
    """All pairs of same-kind entries with content similarity >= ``threshold``: (a, b, sim, same_values), where
    same_values means the same numbers and (for entries with payloads) the same payload.

    Exact Jaccard with prefix filtering (tokens ordered by document frequency; two sets with J >= t must share
    a token among the first |A| - ceil(t|A|) + 1 of each) so the scan is far below O(n^2) at thousands of
    entries. With an ``embedder`` and ``embed_weight`` > 0, sim = (1-w) J + w cos (candidates still come
    from the lexical prefix filter). ``method="signature"``: Jaccard over claim signatures, and fact / rule are
    one kind class (an observation written once as a fact and once as a rule is still one claim)."""
    ents = [e for e in _iter(source, kinds, statuses)]
    feats = {e.id: _content(e, fields, method) for e in ents}
    df: dict[str, int] = {}
    for w, _ in feats.values():
        for t in w:
            df[t] = df.get(t, 0) + 1
    order = lambda t: (df[t], t)  # noqa: E731 -- rarest first
    prefix_index: dict[str, list[int]] = {}
    pairs: set[tuple[int, int]] = set()
    for n, e in enumerate(ents):
        w = sorted(feats[e.id][0], key=order)
        p = len(w) - math.ceil(threshold * len(w)) + 1 if w else 0
        for t in w[:max(p, 0)]:
            for m in prefix_index.get(t, ()):
                pairs.add((m, n))
            prefix_index.setdefault(t, []).append(n)
    vc = VectorCache(embedder) if (embedder and embed_weight > 0) else None
    out = []
    for m, n in sorted(pairs):
        a, b = ents[m], ents[n]
        if _kind_key(a, method) != _kind_key(b, method) or not _scopes_compatible(a, b, scope_policy):
            continue
        sim = jaccard(feats[a.id][0], feats[b.id][0])
        if vc is not None:
            va, vb = vc.vectors([a.search_text(), b.search_text()])
            sim = (1 - embed_weight) * sim + embed_weight * max(0.0, cosine(va, vb))
        if sim >= threshold:
            same = feats[a.id][1] == feats[b.id][1] and (a.payload is None and b.payload is None
                                                           or payload_digest(a.payload) == payload_digest(b.payload))
            out.append((a.id, b.id, round(sim, 6), same))
    out.sort(key=lambda x: (x[0], x[1]))
    return out


@dataclasses.dataclass
class DuplicateGroup:
    ids: list[str]
    similarity: float  # the weakest link that joined the group
    keep: str  # suggested representative (most evidence, confirmed, oldest, then id)


def _representative(entries: Sequence[Entry]) -> str:
    rank = {"confirmed": 0, "hypothesis": 1, "contradicted": 2, "retired": 3}
    best = sorted(entries, key=lambda e: (-e.n_for, rank[e.status], e.first_seen_t if e.first_seen_t is not None
                                          else 10 ** 12, e.id))
    return best[0].id


def _groups(pairs: Sequence[tuple[str, str, float]], source: Any) -> list[DuplicateGroup]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _s in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    members: dict[str, list[str]] = {}
    for x in sorted(parent):
        members.setdefault(find(x), []).append(x)
    weakest: dict[str, float] = {}
    for a, _b, s in pairs:
        r = find(a)
        weakest[r] = min(weakest.get(r, 1.0), s)
    out = []
    for r, ids in sorted(members.items()):
        if len(ids) < 2:
            continue
        ents = [source.peek(i) for i in ids]
        out.append(DuplicateGroup(sorted(ids), weakest.get(r, 1.0), _representative(ents)))
    return out


def find_near_duplicates(source: Any, *, threshold: float = 0.75, kinds: Sequence[str] = DEDUP_KINDS,
                         statuses: Sequence[str] = ACTIVE_STATUSES, scope_policy: str = "same",
                         embedder: Embedder | None = None, embed_weight: float = 0.0,
                         fields: str = "claim", method: str = "jaccard") -> list[DuplicateGroup]:
    """Groups of near-duplicate entries (same kind, compatible scope, same numbers, similarity >= threshold).
    ``method="signature"`` compares normalised claim signatures (fact and rule together); see ``similar_pairs``."""
    pairs = [(a, b, s) for a, b, s, same in similar_pairs(source, threshold=threshold, kinds=kinds,
                                                          statuses=statuses, scope_policy=scope_policy,
                                                          embedder=embedder, embed_weight=embed_weight,
                                                          fields=fields, method=method) if same]
    return _groups(pairs, source)


def find_value_conflicts(source: Any, *, threshold: float = 0.75, kinds: Sequence[str] = ("fact", "rule"),
                         statuses: Sequence[str] = ACTIVE_STATUSES, scope_policy: str = "overlap",
                         fields: str = "claim", method: str = "jaccard") -> list[tuple[str, str, float]]:
    """Pairs that say the same thing with different numbers: candidate contradictions or drift."""
    return [(a, b, s) for a, b, s, same in similar_pairs(source, threshold=threshold, kinds=kinds,
                                                         statuses=statuses, scope_policy=scope_policy,
                                                         fields=fields, method=method) if not same]


@dataclasses.dataclass
class MergeCandidate:
    ids: list[str]
    parent_scope: str
    similarity: float
    numbers_vary: bool


def merge_candidates(source: Any, *, threshold: float = 0.6, min_size: int = 3,
                     kinds: Sequence[str] = ("fact", "rule")) -> list[MergeCandidate]:
    """Sibling entries (same kind, scopes under the same parent) that say nearly the same thing: candidates for
    one general entry at the parent scope (with exceptions where they differ)."""
    pairs = similar_pairs(source, threshold=threshold, kinds=kinds, scope_policy="siblings")
    groups = _groups([(a, b, s) for a, b, s, _ in pairs], source)
    out = []
    for g in groups:
        if len(g.ids) < min_size:
            continue
        ents = [source.peek(i) for i in g.ids]
        nums = {_content(e)[1] for e in ents}
        out.append(MergeCandidate(g.ids, common_ancestor(p for e in ents for p in e.scope.paths), g.similarity,
                                  len(nums) > 1))
    return out


# ================================================================================================ reports
def _stats(entries: Iterable[Entry]) -> dict[str, int]:
    n = tok = cat = 0
    for e in entries:
        if not e.active:
            continue
        n += 1
        tok += approx_tokens(e.brief + "\n" + e.body)
        cat += approx_tokens(f"[{e.id}] {e.brief}\n")
    return {"active": n, "tokens": tok, "catalog_tokens": cat}


@dataclasses.dataclass
class ConsolidationReport:
    op: str
    before: dict[str, int]
    after: dict[str, int]
    merged: list[dict[str, Any]]
    exceptions_kept: list[str]
    superseded: list[str]
    retired: list[str]
    added: list[str]
    provenance_preserved: bool
    lost_provenance: dict[str, list[str]]
    note: str = ""

    def summary(self) -> str:
        b, a = self.before, self.after
        s = (f"{self.op}: active entries {b['active']} -> {a['active']}, tokens {b['tokens']} -> {a['tokens']} "
             f"(catalog {b['catalog_tokens']} -> {a['catalog_tokens']})")
        for m in self.merged:
            s += f"\n  merged {', '.join(m['from'])} -> {m['into']}"
        if self.exceptions_kept:
            s += f"\n  exceptions kept: {', '.join(self.exceptions_kept)}"
        if self.retired:
            s += f"\n  retired without replacement: {', '.join(self.retired)}"
        s += "\n  provenance " + ("preserved" if self.provenance_preserved else
                                   f"LOST for {', '.join(sorted(self.lost_provenance))}")
        return s


def _resolve(get: Any, i: str) -> str:
    seen = set()
    cur = i
    while True:
        e = get(cur)
        if e is None or not e.superseded_by or cur in seen:
            return cur
        seen.add(cur)
        cur = e.superseded_by


def compression_report(before: Any, after: Any, *, kinds: Sequence[str] = REPORT_KINDS, op: str = "consolidation",
                       ids: Sequence[str] | None = None) -> ConsolidationReport:
    """Compare two states (KnowledgeView or Transaction): before -> after counts and tokens of active entries,
    what was merged into what, exceptions kept, entries retired without replacement, and whether every retired
    entry's provenance (derived_from) survives in the entry that now stands for it. ``ids`` restricts the
    comparison to those entries (plus what they now resolve to)."""
    def get_b(i: str) -> Entry | None:
        return before.peek(i)

    def get_a(i: str) -> Entry | None:
        return after.peek(i)

    if ids is None:
        b_ents = [e for e in _iter(before, kinds, None)]
        a_ents = [e for e in _iter(after, kinds, None)]
    else:
        scope_ids = set(ids)
        for i in ids:
            scope_ids.add(_resolve(get_a, i))
        b_ents = [get_b(i) for i in sorted(scope_ids) if get_b(i) is not None and get_b(i).kind in kinds]
        a_ents = [get_a(i) for i in sorted(scope_ids) if get_a(i) is not None and get_a(i).kind in kinds]
    b_map = {e.id: e for e in b_ents}
    merged: dict[str, list[str]] = {}
    superseded, retired, exceptions, lost = [], [], [], {}
    for e in a_ents:
        old = b_map.get(e.id)
        if old is not None and old.active and not e.active:
            if e.superseded_by:
                superseded.append(e.id)
                target = _resolve(get_a, e.id)
                merged.setdefault(target, []).append(e.id)
                tgt = get_a(target)
                missing = [x for x in e.derived_from if tgt is None or x not in tgt.derived_from]
                if missing:
                    lost[e.id] = missing
            else:
                retired.append(e.id)
        if e.active and e.link("parent") and (old is None or set(e.link("parent")) != set(old.link("parent"))):
            exceptions.append(e.id)
    added = [e.id for e in a_ents if e.id not in b_map and e.active]
    return ConsolidationReport(
        op=op, before=_stats(b_ents), after=_stats(a_ents),
        merged=[{"into": k, "from": sorted(v)} for k, v in sorted(merged.items())],
        exceptions_kept=sorted(exceptions), superseded=sorted(superseded), retired=sorted(retired),
        added=sorted(added), provenance_preserved=not lost, lost_provenance=lost)


class _Snapshot:
    """A frozen copy of some entries of a transaction, used as the 'before' side of an op report."""

    def __init__(self, tx: Any, ids: Iterable[str]):
        self._e = {i: tx.get(i) for i in ids if tx.exists(i)}

    def peek(self, i: str) -> Entry | None:
        return self._e.get(i)


# ================================================================================================ operations
def _require(tx: Any, ids: Iterable[str]) -> None:
    missing = [i for i in ids if not tx.exists(i)]
    if missing:
        raise ValidationError([f"[{i}] does not exist" for i in missing])


def _absorb(keep: Entry, other: Entry) -> None:
    keep.derived_from = union(keep.derived_from, other.derived_from)
    keep.evidence_for = union(keep.evidence_for, other.evidence_for)
    keep.evidence_against = union(keep.evidence_against, other.evidence_against)
    keep.tags = union(keep.tags, other.tags)
    if other.first_seen_t is not None:
        keep.first_seen_t = other.first_seen_t if keep.first_seen_t is None else min(keep.first_seen_t,
                                                                                      other.first_seen_t)
    if other.last_confirmed_t is not None:
        keep.last_confirmed_t = other.last_confirmed_t if keep.last_confirmed_t is None else \
            max(keep.last_confirmed_t, other.last_confirmed_t)


def deduplicate(tx: Any, ids: Sequence[str], *, keep: str | None = None, t: int | None = None,
                note: str = "") -> ConsolidationReport:
    """Keep one of ``ids`` (default: the suggested representative); every other one is retired with
    superseded_by = keep. The kept entry absorbs the union of provenance, evidence and tags, the earliest
    first_seen_t and the latest last_confirmed_t."""
    ids = list(dict.fromkeys(ids))
    if len(ids) < 2:
        raise ValidationError(["deduplicate needs at least two ids"])
    _require(tx, ids)
    ents = [tx.get(i) for i in ids]
    if len({e.kind for e in ents}) != 1:
        raise ValidationError(["deduplicate: entries must have the same kind"])
    keep = keep or _representative(ents)
    if keep not in ids:
        raise ValidationError([f"deduplicate: keep {keep!r} is not one of the ids"])
    t = tx.t if t is None else t
    before = _Snapshot(tx, ids)
    k = tx.get(keep)
    for e in ents:
        if e.id != keep:
            _absorb(k, e)
    k.add_link("merged_from", *[i for i in ids if i != keep])
    tx.put(k)
    for e in ents:
        if e.id == keep:
            continue
        e.status = "retired"
        e.superseded_by = keep
        if t is not None and e.valid_to_t is None:
            e.valid_to_t = t
        e.meta = {**e.meta, "consolidated": "duplicate" + (f": {note}" if note else "")}
        tx.put(e)
    tx.note(consolidation="deduplicate", keep=keep, ids=ids, reason=note)
    rep = compression_report(before, tx, op="deduplicate", ids=ids)
    rep.note = note
    return rep


def merge_duplicate(tx: Any, new: Entry, into: str, *, similarity: float | None = None, note: str = "",
                    t: int | None = None) -> tuple[Entry, Entry]:
    """Write-time merge (R2.2): ``new`` states the same claim as the existing active entry ``into``.

    ``new`` is added -- so its wording, scope, body and dates stay in the repository and in git -- and at once
    retired with ``superseded_by = into``; ``into`` absorbs its provenance, confirming and contradicting evidence
    and tags (``_absorb``), gets ``links.merged_from += new`` and a ``meta.merged_writes`` line (id, brief, t,
    similarity). Nothing is deleted. Returns (the kept entry, the retired copy)."""
    if tx.exists(new.id):
        raise ValidationError([f"[{new.id}] already exists"])
    _require(tx, [into])
    k = tx.get(into)
    if not k.active:
        raise ValidationError([f"merge_duplicate: [{into}] is retired"])
    t = tx.t if t is None else t
    copy_ = new.copy()
    if copy_.first_seen_t is None:
        copy_.first_seen_t = t
    tx.add(copy_)
    _absorb(k, copy_)
    k.add_link("merged_from", copy_.id)
    line = {"id": copy_.id, "brief": copy_.brief[:300], "t": t}
    if similarity is not None:
        line["similarity"] = round(float(similarity), 4)
    k.meta = {**k.meta, "merged_writes": (list(k.meta.get("merged_writes", [])) + [line])[-50:]}
    tx.put(k)
    c = tx.get(copy_.id)
    c.status = "retired"
    c.superseded_by = into
    if t is not None and c.valid_to_t is None:
        c.valid_to_t = max(t, c.valid_from_t) if c.valid_from_t is not None else t
    c.meta = {**c.meta, "consolidated": "duplicate at write" + (f": {note}" if note else "")}
    tx.put(c)
    tx.note(consolidation="merge_at_write", keep=into, merged=copy_.id, similarity=line.get("similarity"),
            reason=note)
    return tx.get(into), tx.get(copy_.id)


def merge(tx: Any, ids: Sequence[str], general: Entry, *, exceptions: Sequence[str | Entry] = (),
          carve_exception_scopes: bool = True, t: int | None = None, note: str = "") -> ConsolidationReport:
    """Replace ``ids`` by one more general entry.

    * ``general``: the new entry (a new id, or one of ``ids`` to be rewritten in place). Its provenance becomes
      the union of every merged entry's derived_from (exceptions included), its evidence the union over the
      subsumed entries, first_seen_t the earliest, last_confirmed_t the latest; links.merged_from lists them.
    * ``exceptions``: members of ``ids`` that stay active as child entries (links.parent -> general,
      general.links.exceptions -> them), or new ``Entry`` objects added as children. With
      ``carve_exception_scopes`` an exception whose scope lies strictly inside the general scope is added to
      the general entry's ``scope_not``, so the general entry stops claiming that sub-scope.
    * every other member is retired with superseded_by = general (kept on disk with its dates).
    """
    ids = list(dict.fromkeys(ids))
    if not ids:
        raise ValidationError(["merge needs ids"])
    _require(tx, ids)
    t = tx.t if t is None else t
    exc_ids = [x for x in exceptions if isinstance(x, str)]
    new_exc = [x for x in exceptions if isinstance(x, Entry)]
    for x in exc_ids:
        if x not in ids:
            raise ValidationError([f"merge: exception {x!r} is not one of the merged ids"])
    before = _Snapshot(tx, ids)
    members = [tx.get(i) for i in ids]
    g = general.copy()
    if g.id in ids and g.id in exc_ids:
        raise ValidationError(["merge: the general entry cannot also be an exception"])
    for m in members:
        g.derived_from = union(g.derived_from, m.derived_from)
        if m.id not in exc_ids:
            if m.id != g.id:
                _absorb(g, m)
            else:
                g.evidence_for = union(g.evidence_for, m.evidence_for)
    for x in new_exc:
        g.derived_from = union(g.derived_from, x.derived_from)
    if g.first_seen_t is None:
        g.first_seen_t = t
    g.add_link("merged_from", *[i for i in ids if i != g.id and i not in exc_ids])
    for x in exc_ids + [e.id for e in new_exc]:
        g.add_link("exceptions", x)
    children = [tx.get(x) for x in exc_ids] + [x.copy() for x in new_exc]
    if carve_exception_scopes and g.scope.paths:
        excl = list(g.scope.excludes)
        for c in children:
            for p in c.scope.paths:
                if any(is_within(p, gp) and p != gp for gp in g.scope.paths) and p not in excl:
                    excl.append(p)
        g.scope = Scope(paths=g.scope.paths, excludes=excl, when=g.scope.when, not_when=g.scope.not_when,
                        where=g.scope.where, where_not=g.scope.where_not)
    if tx.exists(g.id):
        tx.put(g)
    else:
        tx.add(g)
    for c in children:
        c.links["parent"] = [g.id]
        if tx.exists(c.id):
            tx.put(c)
        else:
            tx.add(c)
    for m in members:
        if m.id == g.id or m.id in exc_ids:
            continue
        m.status = "retired"
        m.superseded_by = g.id
        if t is not None and m.valid_to_t is None:
            m.valid_to_t = t
        m.meta = {**m.meta, "consolidated": "merged" + (f": {note}" if note else "")}
        tx.put(m)
    tx.note(consolidation="merge", into=g.id, ids=ids, exceptions=exc_ids + [e.id for e in new_exc], reason=note)
    rep = compression_report(before, tx, op="merge", ids=ids + [g.id] + [e.id for e in new_exc])
    rep.note = note
    return rep


def record_contradiction(tx: Any, entries: Sequence[str], *, evidence: Mapping[str, Sequence[str]] | None = None,
                         brief: str | None = None, note: str = "", id: str | None = None,
                         demote: Sequence[str] = (), settle: Sequence[SettleCase] | None = None,
                         priority: float = 0.6, t: int | None = None, overflow: str | None = None) -> Entry:
    """Record that ``entries`` cannot all hold. ``evidence`` maps each entry to the records supporting it.
    Each entry gets links.conflicts -> the record; ``demote`` entries get status 'contradicted'. With
    ``settle`` a docket question is opened (candidates = the entries) and linked to the record; ``overflow``
    ('error' | 'defer' | 'merge', see ``docket``) says what happens when the docket is full -- with 'merge' the
    record links to the existing question about the same entries."""
    _require(tx, entries)
    ents = [tx.get(i) for i in dict.fromkeys(entries)]
    if len(ents) < 2:
        raise ValidationError(["a contradiction needs at least two distinct entries"])
    t = tx.t if t is None else t
    ev = {k: list(dict.fromkeys(v)) for k, v in (evidence or {}).items()}
    cid = id or tx.new_id("contradiction", "-vs-".join(e.id for e in ents[:2]))
    if brief is None:
        brief = "Conflict: " + " vs ".join(f"[{e.id}] {e.brief}" for e in ents)
        if len(brief) > 300:
            brief = brief[:297].rstrip() + "..."
    paths = [] if any(e.scope.is_global for e in ents) else union(*[e.scope.paths for e in ents])
    qid = ""
    if settle:
        qe = open_question(tx, f"Which holds: {' or '.join(e.id for e in ents)}?", scope=paths, settle=settle,
                           candidates=[Candidate(label=e.id, statement=e.brief, entry_id=e.id) for e in ents],
                           about=[e.id for e in ents], priority=priority, t=t,
                           derived_from=union(*ev.values()) if ev else (), overflow=overflow)
        qid = qe.id
    c = Entry(id=cid, kind="contradiction", brief=brief, body=note, scope=Scope(paths=paths), status="confirmed",
              first_seen_t=t, derived_from=union(*ev.values()) if ev else [],
              contradiction=ContradictionInfo(entries=[e.id for e in ents], evidence=ev, question=qid),
              meta={"priority": priority})
    tx.add(c)
    for e in ents:
        e2 = tx.get(e.id)
        e2.add_link("conflicts", cid)
        if e.id in demote and e2.status != "retired":
            e2.status = "contradicted"
        tx.put(e2)
    return tx.get(cid)


def resolve_contradiction(tx: Any, cid: str, *, resolution: str, winner: str | None = None,
                          evidence: Sequence[str] = (), supersede_losers: bool = True, as_drift: bool = False,
                          confirm_winner: bool = True, t: int | None = None) -> Entry:
    """Close a contradiction record. With a ``winner``: the losers are superseded by it (retired, never deleted;
    ``as_drift`` records the change as a dated DriftEvent -- both held, at different times), and the winner is
    confirmed with ``evidence``. A linked open docket question is closed with the same resolution."""
    t = tx.t if t is None else t
    c = tx.get(cid)
    if c.contradiction is None or c.contradiction.state != "open":
        raise ValidationError([f"[{cid}] is not an open contradiction"])
    ci = c.contradiction
    if winner is not None and winner not in ci.entries:
        raise ValidationError([f"[{cid}] winner {winner!r} is not one of {ci.entries}"])
    if winner is not None:
        if confirm_winner:
            w = tx.get(winner)
            if evidence:
                w.evidence_for = union(w.evidence_for, evidence)
                if t is not None:
                    w.last_confirmed_t = t if w.last_confirmed_t is None else max(w.last_confirmed_t, t)
            if w.status in ("hypothesis", "contradicted"):
                w.status = "confirmed"
            tx.put(w)
        if supersede_losers:
            for loser in ci.entries:
                if loser == winner or not tx.get(loser).active:
                    continue
                if as_drift:
                    tx.supersede(loser, winner, t=t, evidence=evidence, note=resolution, drift=True)
                else:
                    le = tx.get(loser)
                    le.evidence_against = union(le.evidence_against, evidence)
                    tx.put(le)
                    tx.supersede(loser, winner, t=t, evidence=evidence, note=resolution, drift=False)
    ci.state = "resolved"
    ci.resolution = resolution
    ci.winner = winner or ""
    ci.resolved_t = t
    c.status = "retired"
    if t is not None:
        c.valid_to_t = t
    c.derived_from = union(c.derived_from, evidence)
    tx.put(c)
    if ci.question and tx.exists(ci.question):
        q = tx.peek(ci.question)
        if q.question is not None and q.question.state in ("open", "deferred"):
            close_question(tx, ci.question, resolution=resolution, settled_by=evidence, t=t)
    return tx.get(cid)
