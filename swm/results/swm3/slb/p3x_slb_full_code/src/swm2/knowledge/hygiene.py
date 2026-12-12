"""Write-time hygiene and evidence policy (ARCHITECTURE_V2 §14, Round 2: R2.2 and R2.3; R2.4 helpers).

Everything here is LLM-free, environment-agnostic and deterministic. The functions *detect* and *explain*; the
learner write tools (``swm2.learner.tools``) apply them on every learner write, and ``Transaction.validate``
applies the promotion and identifier checks when a repository opts in with ``repo.json`` ``"write_policy":
"enforce"``. Every check returns reasons phrased so a learner can act on them.

* **Identifiers in briefs (R2.2).** ``identifier_tokens(text)``: record or episode identifiers -- episode
  references, logged evidence ids, hashes, UUIDs, ticket numbers, long digit runs and mixed letter/digit record
  ids. A brief is the catalog line every later agent chooses from, so it must state the transferable claim;
  identifiers belong in the body, unless the entry is *episode-scoped* (``scope.where`` names the episode:
  ``{"episode": [<episode evidence id>]}``).
* **Duplicates at write time (R2.2).** ``claim_signature`` normalises a claim (identifiers and numbers removed,
  camelCase split, consistent stems, meta words dropped, generic read / write / outcome verbs folded into one
  concept each, negation kept); ``write_duplicates`` compares a new entry's signature with every active entry
  of a compatible kind (fact and rule together; example with example) and scope. The learner tools merge at
  ``dedup_merge_threshold`` (same values) and ask the learner to decide at ``dedup_candidate_threshold``.
  Optional semantic tier: ``dedup_embed_weight`` > 0 mixes in the cosine of an embedder's vectors (the
  repository's ``embedder``), for paraphrases a lexical signature cannot see.
* **Evidence by episode (R2.3).** ``EpisodeIndex`` maps evidence ids (``<env>:<episode>:<step>``,
  ``<env>:<episode>:feedback``, the episode id itself, or an episode entry id) to their episode, with the score
  the environment returned for it (``meta.score`` / ``meta.reward`` of the logged ``episode`` entry -- the only
  outcome signal used). ``support_episodes`` counts *distinct episodes*, not steps. ``promotion_check``: status
  ``confirmed`` needs >= ``min_support_episodes`` (default 2) supporting episodes and at most
  ``max_unresolved_contradictions`` (default 0) unresolved contradictions. ``widens`` /
  ``widening_check``: a scope that applies anywhere the reference scope does not (wider path, global, dropped
  ``where`` or ``excludes``) needs the same support.
* **Outcome-gated lessons (R2.4 helpers).** ``outcome_claim(entry)`` says whether an entry asserts what is graded
  or gives a worked procedure / example; ``outcome_gate(...)`` checks that such a claim cites only full-score
  episodes, or a contrast of a full-score and a lower-score episode on the same scope.

Thresholds are configuration (``repo.json`` keys of ``POLICY_DEFAULTS``; absent keys take the defaults, so
existing repositories need no migration and their ``repo.json`` bytes do not change).
"""
from __future__ import annotations

import dataclasses
import re
from typing import Any, Iterable, Mapping, Sequence

from .retrieval import STOPWORDS, VectorCache, cosine, stem
from .schema import ACTIVE_STATUSES, Entry, Scope, is_within

POLICY_DEFAULTS: dict[str, Any] = {
    # R2.3: promotion to 'confirmed' and scope widening
    "min_support_episodes": 2,
    "max_unresolved_contradictions": 0,
    # R2.2: write-time duplicates (Jaccard on claim signatures). 0.75 is the contract's near-duplicate default;
    # 0.5 ("at least half of the joint claim vocabulary shared") asks the learner instead of merging. Both were
    # fixed before any replay was run (P2_round2_knowledge.md §2).
    "dedup_merge_threshold": 0.75,
    "dedup_candidate_threshold": 0.5,
    # optional semantic tier: with an embedder on the repository (Repository(embedder=...)) and a weight w > 0,
    # similarity = (1 - w) * signature Jaccard + w * cosine of the claim texts. 0: signature only (no embedder
    # call). Lexical signatures cannot see paraphrases across task families (P2_round2_knowledge.md §3).
    "dedup_embed_weight": 0.0,
    # R2.4: an episode counts as full score at score >= full_score
    "full_score": 1.0,
    # how evidence ids name their episode: the first `evidence_episode_parts` fields split on `evidence_sep`
    "evidence_sep": ":",
    "evidence_episode_parts": 2,
    # the situation field that marks an entry as episode-scoped (Scope.where)
    "episode_scope_field": "episode",
    # "off" (default): Transaction.validate does not apply the policy (the learner tools always do);
    # "enforce": every transaction is checked for promotions and identifiers in briefs
    "write_policy": "off",
}
CLAIM_KINDS = ("fact", "rule", "example", "mechanism", "procedure")  # kinds whose status the policy gates
DEDUP_CLASSES = {"fact": "knowledge", "rule": "knowledge", "example": "example", "procedure": "procedure"}
OUTCOME_KINDS = ("example",)  # always a worked example (R2.4); a procedure (R2.1) is a checkable rule, gated
# like any other claim only when its text says what is graded or lays out a worked procedure


@dataclasses.dataclass(frozen=True)
class WritePolicy:
    min_support_episodes: int = 2
    max_unresolved_contradictions: int = 0
    dedup_merge_threshold: float = 0.75
    dedup_candidate_threshold: float = 0.5
    dedup_embed_weight: float = 0.0
    full_score: float = 1.0
    evidence_sep: str = ":"
    evidence_episode_parts: int = 2
    episode_scope_field: str = "episode"
    write_policy: str = "off"

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None) -> "WritePolicy":
        cfg = {**POLICY_DEFAULTS, **{k: v for k, v in (config or {}).items() if k in POLICY_DEFAULTS}}
        return cls(min_support_episodes=int(cfg["min_support_episodes"]),
                   max_unresolved_contradictions=int(cfg["max_unresolved_contradictions"]),
                   dedup_merge_threshold=float(cfg["dedup_merge_threshold"]),
                   dedup_candidate_threshold=float(cfg["dedup_candidate_threshold"]),
                   dedup_embed_weight=float(cfg["dedup_embed_weight"]),
                   full_score=float(cfg["full_score"]), evidence_sep=str(cfg["evidence_sep"]),
                   evidence_episode_parts=int(cfg["evidence_episode_parts"]),
                   episode_scope_field=str(cfg["episode_scope_field"]).strip().lower(),
                   write_policy=str(cfg["write_policy"]))


def policy_of(source: Any) -> WritePolicy:
    """The policy of a Repository, Transaction or KnowledgeView (its repo.json config)."""
    cfg = getattr(source, "config", None)
    if cfg is None:
        cfg = getattr(getattr(source, "repo", None), "config", None)
    if cfg is None:
        cfg = getattr(getattr(source, "base", None), "config", None)
    return WritePolicy.from_config(cfg)


def _iter(source: Any, kinds: Sequence[str] | None = None, statuses: Sequence[str] | None = None) -> Iterable[Entry]:
    """Entries of a KnowledgeView (not copied) or a Transaction (staged state), sorted by id."""
    if hasattr(source, "ids") and hasattr(source, "peek") and not hasattr(source, "staged_ids"):
        for i in source.ids(kinds, statuses):
            yield source.peek(i)
    else:
        yield from source.entries(kinds, statuses)


# ================================================================================================ identifiers (R2.2)
_ID_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("evidence id", re.compile(r"\b[A-Za-z][\w.-]*:[\w.-]+:(?:\d+|feedback)\b")),
    ("uuid", re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")),
    ("episode or record counter", re.compile(r"\b[A-Za-z]{1,3}[-_]?\d{4,}\b")),
    ("hash", re.compile(r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,64}\b")),
    ("record id", re.compile(r"\b(?=[A-Za-z0-9]*\d{3})(?=[A-Za-z0-9]*[A-Za-z]{2})[A-Za-z0-9]{8,}\b")),
    ("ticket number", re.compile(r"\b[A-Z][A-Z0-9]{1,9}-\d{3,}\b|(?<![\w&])#\d{3,}\b")),
    ("long number", re.compile(r"\b\d{8,}\b")),
)


def identifier_tokens(text: str, known: Iterable[str] = ()) -> list[tuple[str, str]]:
    """Record or episode identifiers in ``text``: ``[(token, what), ...]`` in order of appearance, unique.

    ``known`` are identifiers the caller knows to be episode or record references (e.g. the local ids of the
    repository's episodes, ``ep0005``); they are matched as whole tokens whatever their shape."""
    s = str(text or "")
    found: dict[str, tuple[int, str]] = {}
    for what, rx in _ID_PATTERNS:
        for m in rx.finditer(s):
            found.setdefault(m.group(0), (m.start(), what))
    for k in known:
        k = str(k).strip()
        if len(k) < 3:
            continue
        for m in re.finditer(r"(?<![\w-])" + re.escape(k) + r"(?![\w-])", s, flags=re.I):
            found.setdefault(m.group(0), (m.start(), "episode reference"))
    # drop tokens that are part of a longer reported token (e.g. 'ep0005' inside 'x:ep0005:3')
    toks = sorted(found.items(), key=lambda kv: (kv[1][0], -len(kv[0])))
    out: list[tuple[str, str]] = []
    for tok, (_pos, what) in toks:
        if any(tok != o and tok in o for o, _ in out):
            continue
        out.append((tok, what))
    return out


def is_episode_scoped(scope: Scope, policy: WritePolicy | None = None) -> bool:
    field = (policy or WritePolicy()).episode_scope_field
    return bool(scope.where.get(field))


def episode_scope(scope: Scope, episode: str, policy: WritePolicy | None = None) -> Scope:
    """``scope`` restricted to one episode (``where[episode_scope_field] = [episode]``)."""
    field = (policy or WritePolicy()).episode_scope_field
    return Scope(paths=list(scope.paths), excludes=list(scope.excludes), when=scope.when, not_when=scope.not_when,
                 where={**scope.where, field: [episode]}, where_not=dict(scope.where_not))


def identifier_reason(tokens: Sequence[tuple[str, str]]) -> str:
    shown = ", ".join(f"{t!r} ({w})" for t, w in tokens[:6])
    return (f"the brief names record or episode identifiers: {shown}. A brief is the catalog line every later "
            "episode chooses from, so state the transferable claim without them (keep ids and episode details in "
            "the body), or mark the entry episode_scoped if it only holds for this episode")


# ================================================================================================ episodes (R2.3/R2.4)
@dataclasses.dataclass
class EpisodeInfo:
    key: str  # the episode evidence id, e.g. "toyshop:ep0004"
    entry_id: str  # the episode entry, e.g. "e-ep0004"
    score: float | None  # the score the environment returned (None: not logged)
    paths: list[str]  # the episode entry's scope paths


def _num(x: Any) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


class EpisodeIndex:
    """Episodes logged in a repository (``episode`` entries) and the evidence-id -> episode mapping."""

    def __init__(self, source: Any, policy: WritePolicy | None = None):
        self.policy = policy or policy_of(source)
        self.by_key: dict[str, EpisodeInfo] = {}
        self.alias: dict[str, str] = {}
        for e in _iter(source, ("episode",), None):
            pl = e.payload if isinstance(e.payload, dict) else {}
            key = str(pl.get("evidence_id") or "")
            if not key:
                key = next((x for x in e.derived_from if self._split(x) == x and x.count(self.policy.evidence_sep)
                            == self.policy.evidence_episode_parts - 1), e.id)
            meta = e.meta or {}
            score = _num(meta.get("score"))
            if score is None:
                score = _num(meta.get("reward"))
            if score is None and isinstance(pl.get("feedback"), dict):
                score = _num(pl["feedback"].get("score"))
                if score is None:
                    score = _num(pl["feedback"].get("reward"))
            self.by_key[key] = EpisodeInfo(key, e.id, score, list(e.scope.paths))
            self.alias[e.id] = key
            self.alias[key] = key

    def _split(self, eid: str) -> str:
        sep, n = self.policy.evidence_sep, self.policy.evidence_episode_parts
        parts = str(eid).split(sep)
        return sep.join(parts[:n]) if len(parts) > n else str(eid)

    def episode_of(self, eid: str) -> str:
        """The episode an evidence id belongs to (the id itself when it names no finer record)."""
        eid = str(eid)
        if eid in self.alias:
            return self.alias[eid]
        return self._split(eid)

    def episodes(self, evidence: Iterable[str]) -> list[str]:
        return list(dict.fromkeys(self.episode_of(x) for x in evidence))

    def score(self, key: str) -> float | None:
        info = self.by_key.get(key)
        return info.score if info else None

    def full(self, key: str) -> bool:
        s = self.score(key)
        return s is not None and s >= self.policy.full_score - 1e-9

    def local_ids(self) -> list[str]:
        """Identifiers by which a brief could name a logged episode: keys, their last field, entry ids."""
        out: list[str] = []
        for k, info in self.by_key.items():
            out += [k, k.split(self.policy.evidence_sep)[-1], info.entry_id]
        return list(dict.fromkeys(x for x in out if x))


def support_episodes(entry: Entry, index: EpisodeIndex) -> list[str]:
    """Distinct episodes among the entry's confirming evidence (R2.3: support counts episodes, not steps)."""
    return index.episodes(entry.evidence_for)


def unresolved_contradictions(source: Any, entry: Entry) -> list[str]:
    """Open contradiction records (``links.conflicts``), live contradiction questions (``links.questions`` whose
    ``meta.contradiction`` is set), and -- for entries contradicted outside these mechanisms -- the marker
    ``"status:contradicted"`` or ``"evidence_against"`` when no settled contradiction question covers them."""
    out: list[str] = []
    settled = False
    for cid in entry.links.get("conflicts", []):
        c = source.peek(cid)
        if c is not None and c.kind == "contradiction" and c.contradiction is not None:
            if c.contradiction.state == "open":
                out.append(cid)
            else:
                settled = True
    for qid in entry.links.get("questions", []):
        q = source.peek(qid)
        if q is None or q.question is None or not (q.meta or {}).get("contradiction"):
            continue
        if q.question.state in ("open", "deferred"):
            out.append(qid)
        else:
            settled = True
    if not out and not settled:
        if entry.status == "contradicted":
            out.append("status:contradicted")
        elif entry.evidence_against:
            out.append("evidence_against")
    return list(dict.fromkeys(out))


def promotion_check(source: Any, entry: Entry, policy: WritePolicy | None = None,
                    index: EpisodeIndex | None = None) -> list[str]:
    """Reasons why ``entry`` may not be ``confirmed`` (empty list: it may)."""
    policy = policy or policy_of(source)
    index = index or EpisodeIndex(source, policy)
    out = []
    eps = support_episodes(entry, index)
    if len(eps) < policy.min_support_episodes:
        out.append(f"support comes from {len(eps)} distinct episode(s) ({', '.join(eps[:4]) or 'none'}); "
                   f"'confirmed' needs at least {policy.min_support_episodes} (steps of one episode count once) -- "
                   "confirm it again when another episode shows it")
    un = unresolved_contradictions(source, entry)
    if len(un) > policy.max_unresolved_contradictions:
        out.append(f"{len(un)} unresolved contradiction(s) ({', '.join(un[:4])}); settle them first "
                   "(kn_close_question on the linked question)")
    return out


# ------------------------------------------------------------------------------------------------ scope widening
def widens(new: Scope, ref: Scope) -> bool:
    """True if ``new`` applies somewhere ``ref`` does not: a path outside every ref path, global where ref is not,
    a ref exclusion it drops, or a dropped / widened ``where`` constraint."""
    if ref.is_global and not ref.excludes:
        return False
    if new.is_global and not ref.is_global:
        return True
    for p in new.paths:
        if not ref.is_global and not any(is_within(p, r) for r in ref.paths):
            return True
    for x in ref.excludes:
        inside_new = new.is_global or any(is_within(x, p) for p in new.paths)
        if inside_new and not any(is_within(x, y) for y in new.excludes):
            return True
    for k, vals in ref.where.items():
        if k not in new.where or not set(new.where[k]) <= set(vals):
            return True
    return False


def widening_check(new: Scope, ref: Scope, support: Sequence[str], policy: WritePolicy, *,
                   what: str = "this scope") -> str | None:
    """A reason when ``new`` widens ``ref`` without enough distinct supporting episodes, else None."""
    if not widens(new, ref) or len(support) >= policy.min_support_episodes:
        return None
    return (f"{what} ({new.label()}) is wider than {ref.label()}, where the evidence was observed; widening needs "
            f"evidence from at least {policy.min_support_episodes} distinct episodes (cited: {len(support)}). Keep "
            f"the scope at {ref.label()} or narrower, or cite another episode that shows the same")


# ================================================================================================ claim signatures
_META_WORDS = frozenset(
    "rule fact example pattern worked procedure recipe lesson note tip here env environment bench benchmark "
    "workspace task tasks episode episodes always generally usually typically".split())
_NEGATIONS = frozenset({"not", "no", "never", "without", "none", "cannot", "nothing"})
# Generic verb classes of tool-using environments (CRUD over records) and of outcome feedback. They are folded
# into one concept each so "posted"/"created"/"updated" or "graded"/"scored" do not make two claims look
# unrelated. Nothing here names an environment, a service or an entity.
_CONCEPTS: dict[str, frozenset[str]] = {
    "@read": frozenset({"read", "get", "fetch", "list", "query", "search", "lookup", "retriev", "view", "inspect",
                        "scan", "brows", "load"}),
    "@write": frozenset({"writ", "written", "wrot", "creat", "post", "put", "patch", "updat", "insert", "send",
                         "sent", "delet", "remov", "modify", "mutat", "commit", "sav", "submit"}),
    "@outcome": frozenset({"scor", "grad", "grader", "reward", "credit", "rubric", "assertion", "evaluat",
                           "evaluator", "judg"}),
}
_CONCEPT_OF = {w: c for c, ws in _CONCEPTS.items() for w in ws}
_CAMEL = re.compile(r"([a-z])([A-Z])")
_WORD = re.compile(r"[a-z]+")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")


def canon(word: str) -> str:
    """Consistent stem: the retrieval stemmer, then a final 'e' dropped and a final 'i' read as 'y'
    ('score'/'scored'/'scoring' -> 'scor', 'queries'/'queried' -> 'query')."""
    w = stem(word)
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    if len(w) > 3 and w.endswith("i"):
        w = w[:-1] + "y"
    return w


def claim_text(e: Entry) -> str:
    return " ".join(x for x in (e.brief, e.scope.when, e.scope.not_when) if x)


def claim_signature(e: Entry | str) -> tuple[frozenset[str], frozenset[str]]:
    """(concepts, values) of a claim: identifiers removed, numbers set apart as values, camelCase split,
    stop / meta words dropped, consistent stems, generic read / write / outcome verbs folded, negation kept as
    one token ('@not')."""
    text = e if isinstance(e, str) else claim_text(e)
    for tok, _what in identifier_tokens(text):
        text = text.replace(tok, " ")
    values = frozenset(format(float(x), "g") for x in _NUMBER.findall(text))
    text = _CAMEL.sub(r"\1 \2", text).lower()
    out: set[str] = set()
    for w in _WORD.findall(text):
        if w in _NEGATIONS:
            out.add("@not")
            continue
        if w in STOPWORDS or w in _META_WORDS or len(w) < 3:
            continue
        c = canon(w)
        out.add(_CONCEPT_OF.get(c, c))
    return frozenset(out), values


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclasses.dataclass
class DuplicateCandidate:
    id: str
    similarity: float
    same_values: bool
    kind: str
    status: str
    brief: str


def _scope_compatible(a: Scope, b: Scope) -> bool:
    if a.where != b.where or a.where_not != b.where_not:
        return False
    pa, pb = a.paths or [""], b.paths or [""]
    return any(is_within(x, y) or is_within(y, x) for x in pa for y in pb)


_VECTORS: dict[int, tuple[Any, VectorCache]] = {}


def _vectors_for(source: Any, embedder: Any = None) -> VectorCache | None:
    """A vector cache for ``embedder``, else the embedder of the view / transaction / repository (None: none)."""
    if embedder is None:
        for obj in (source, getattr(source, "base", None), getattr(source, "repo", None)):
            vc = getattr(obj, "_vectors", None)  # a KnowledgeView keeps its embedder in a VectorCache
            if isinstance(vc, VectorCache):
                return vc
            embedder = getattr(obj, "embedder", None)
            if embedder is not None:
                break
    if embedder is None:
        return None
    hit = _VECTORS.get(id(embedder))
    if hit is None or hit[0] is not embedder:
        hit = (embedder, VectorCache(embedder))
        _VECTORS[id(embedder)] = hit
    return hit[1]


def write_duplicates(source: Any, entry: Entry, policy: WritePolicy | None = None, *,
                     threshold: float | None = None, exclude: Iterable[str] = (),
                     embedder: Any = None) -> list[DuplicateCandidate]:
    """Active entries of a compatible kind and scope whose claim is at least ``threshold`` (default: the candidate
    threshold) similar to ``entry``'s, best first. Similarity is the Jaccard of claim signatures; with
    ``policy.dedup_embed_weight`` w > 0 and an embedder (``embedder=`` or the repository's), it is
    (1 - w) * Jaccard + w * cosine of the claim texts."""
    policy = policy or policy_of(source)
    cls = DEDUP_CLASSES.get(entry.kind)
    if cls is None:
        return []
    thr = policy.dedup_candidate_threshold if threshold is None else threshold
    sig, vals = claim_signature(entry)
    if not sig:
        return []
    w = policy.dedup_embed_weight
    vc = _vectors_for(source, embedder) if w > 0 else None
    v0 = vc.vectors([claim_text(entry)])[0] if vc is not None else None
    skip = set(exclude) | {entry.id}
    out = []
    for e in _iter(source, tuple(k for k, c in DEDUP_CLASSES.items() if c == cls), ACTIVE_STATUSES):
        if e.id in skip or not _scope_compatible(entry.scope, e.scope):
            continue
        s2, v2 = claim_signature(e)
        sim = jaccard(sig, s2)
        if vc is not None:
            sim = (1 - w) * sim + w * max(0.0, cosine(v0, vc.vectors([claim_text(e)])[0]))
        if sim >= thr:
            out.append(DuplicateCandidate(e.id, round(sim, 4), vals == v2, e.kind, e.status, e.brief))
    rank = {"confirmed": 0, "hypothesis": 1, "contradicted": 2}
    out.sort(key=lambda c: (-c.similarity, rank.get(c.status, 3), c.id))
    return out


# ================================================================================================ outcome claims (R2.4)
_OUTCOME_WORDS = _CONCEPTS["@outcome"]
# >>> SWM3 policy learning: an outcome lesson is a CLAIM ABOUT GRADING, not a text that contains a domain noun.
# "lead-scoring rubric", "Scoring Rules tab", "playbook worksheet", "enterprise-grade", "credit limit" are things of
# the business; "scores 100", "scored 0", "full score", "is graded on", "the grader", "for full credit" are claims
# about how the work is judged. Only the latter (and worked procedures) pass through the outcome gate.
_GRADING_CLAIM = re.compile(
    r"\b(?:full|partial|zero|perfect|lower|higher|top|maximum|max)[- ]scor(?:e|es|ed|ing)\b"
    r"|\bscor(?:es|ed)\s+(?:a\s+|at\s+)?(?:\d+(?:\.\d+)?(?:\s*/\s*\d+)?\b|full\b|zero\b|nothing\b"
    r"|lower\b|higher\b|below\b|above\b|partial\b)|\bscore\s+(?:of\s+|was\s+|is\s+)?\d+\s*/\s*100\b"
    r"|\b(?:is|are|was|were|be|been|being|gets?|got)\s+(?:not\s+)?(?:graded|scored|rewarded|penali[sz]ed|credited|"
    r"judged|marked\s+(?:wrong|correct|down))\b"
    r"|\b(?:the|a|by\s+the)\s+(?:grader|verifier|evaluator|judge|scorer|grading|scoring\s+function)\b"
    r"|\bgrading\s+(?:rubric|criteria|criterion|script|rule|rules)\b"
    r"|\b(?:earns?|earned|loses?|lost|costs?|for|gets?|got|no|without|full|partial)\s+(?:full\s+|partial\s+|no\s+)?"
    r"(?:credit|points|marks)\b(?!\s+(?:limit|card|line|note|memo|check|score|rating|balance|union|history))"
    r"|\breward\s*(?:[:=]|of)\s*\d|\bscore\s*[:=]\s*\d"
    r"|\b(?:what|which|that)\s+(?:scores|is\s+graded|is\s+rewarded|the\s+score\s+depends)\b"
    r"|\bscore\s+feedback\b|\bscor(?:es|ed)\s+(?:0|1|100)\b", re.I)
_NEGATIVE_GRADING = re.compile(
    r"\bscor(?:e|es|ed)\s+(?:of\s+|was\s+|is\s+|a\s+|at\s+)?(?:0(?:\.0+)?(?:\s*/\s*\d+)?\b(?!\.\d)|zero\b|nothing\b|lower\b|below\b"
    r"|partial\b)|\b(?:zero|lower|partial)[- ]scor|\bbelow\s+full\b|\b(?:not|never)\s+(?:graded|scored|rewarded|credited)"
    r"|\bpenali[sz]ed\b|\bmarked\s+(?:wrong|down)\b|\b(?:no|without|loses?|lost|costs?)\s+(?:full\s+)?(?:credit|points|marks)"
    r"|\bdoes\s+not\s+score\b|\bdid\s+not\s+score\b", re.I)
_WORKED = re.compile(r"\bworked\s+(?:example|procedure|solution|run)\b|\bwalk-?through\b|\brecipe\b"
                     r"|\bstep[- ]by[- ]step\b|\bprocedure\s*:|\bfollow\s+(?:this|the\s+same)\s+procedure\b"
                     r"|(?:^|\s)1[.)]\s.+\s2[.)]\s.+\s3[.)]\s", re.I | re.S)
_STEP_CHAIN = re.compile(r"[^;.()\n]*?(?:->|\u2192)[^;.()\n]*?(?:->|\u2192)[^;.()\n]*?(?:->|\u2192)")


def grading_claims(text: str) -> list[str]:
    """The phrases of ``text`` that claim something about grading (empty: none). Domain nouns that merely contain
    an outcome word ("scoring rubric", "lead score", "credit limit", "enterprise-grade") are not claims."""
    return sorted({" ".join(m.group(0).lower().split()) for m in _GRADING_CLAIM.finditer(text or "")})


def negative_outcome_claim(e: "Entry | str") -> bool:
    """Does the entry claim what does NOT earn full score ("X scored 0 when ...")? Such a claim is directly
    supported by the lower-score episode it cites (``outcome_gate(..., negative=True)``)."""
    text = e if isinstance(e, str) else claim_text(e)
    return bool(grading_claims(text)) and bool(_NEGATIVE_GRADING.search(text))


def outcome_claim(e: Entry) -> list[str]:
    """Why an entry counts as a lesson about outcomes (R2.4): it is a worked example / procedure, or its claim
    says what is graded / scored, or it lays out a procedure. Empty list: an ordinary observation."""
    why = []
    if e.kind in OUTCOME_KINDS:
        why.append(f"kind {e.kind}")
    text = claim_text(e)
    hit = grading_claims(text)
    if hit:
        why.append("states what is graded (" + ", ".join(hit[:3]) + ")")
    m = _WORKED.search(text)
    if m:
        why.append("gives a procedure (" + " ".join(m.group(0).split())[:24].lower() + ")")
    if _STEP_CHAIN.search(text):
        why.append("gives a procedure (a chain of 4+ steps)")
    return why


def outcome_gate(evidence_episodes: Sequence[str], index: EpisodeIndex, *,
                 negative: bool = False) -> tuple[bool, str]:
    """(ok, detail). ok when every cited episode is full-score, or the cited episodes contain a full-score and a
    lower-score episode on the same scope (a contrast), or -- ``negative``: the claim says what does NOT earn full
    score -- at least one cited episode has a logged lower score (the failed run is the evidence of the claim).
    Episodes without a logged outcome count as not full."""
    full = [k for k in evidence_episodes if index.full(k)]
    lower = [k for k in evidence_episodes if not index.full(k)]
    if negative and any(index.score(k) is not None for k in lower):
        return True, "lower-score episode(s) support a what-does-not-score claim: " + ", ".join(lower[:4])

    def label(k: str) -> str:
        s = index.score(k)
        return f"{k} ({'no logged outcome' if s is None else f'score {s:g}'})"
    if evidence_episodes and not lower:
        return True, "full-score episodes: " + ", ".join(full[:4])
    for f in full:
        fp = (index.by_key.get(f).paths if f in index.by_key else []) or [""]
        for l_ in lower:
            if index.score(l_) is None:
                continue
            lp = (index.by_key.get(l_).paths if l_ in index.by_key else []) or [""]
            if any(is_within(a, b) or is_within(b, a) for a in fp for b in lp):
                return True, f"contrast: {label(f)} vs {label(l_)}"
    return False, ("cites " + ", ".join(label(k) for k in lower[:4]) +
                   (f" and {len(full)} full-score episode(s) on another scope" if full else ""))


def outcome_gate_for(e: Entry, evidence_episodes: Sequence[str], index: EpisodeIndex) -> tuple[bool, str]:
    """``outcome_gate`` for entry ``e``: a pure what-does-not-score claim (no worked procedure, not an outcome
    kind) may rest on the lower-score episode it cites."""
    why = outcome_claim(e)
    neg = bool(why) and all(w.startswith("states what is graded") for w in why) and negative_outcome_claim(e)
    return outcome_gate(evidence_episodes, index, negative=neg)


def outcome_reason(why: Sequence[str], detail: str, policy: WritePolicy) -> str:
    return (f"this entry is an outcome lesson ({'; '.join(why)}) but {detail}. Such lessons may cite only episodes "
            f"that reached full score (>= {policy.full_score:g}), or a contrast of a full-score and a lower-score "
            "episode on the same scope. A part-scored or failed episode alone supports only a question. "
            "Instead, restate the claim as a behavioral fact (what the API does, error codes, response shapes) "
            "without grading language, or cite a full-score episode")


# ================================================================================================ transaction policy
def policy_errors(tx: Any) -> list[str]:
    """Checks applied by ``Transaction.validate`` when the repository's ``write_policy`` is ``"enforce"``: every
    staged entry of a claim kind that becomes ``confirmed`` must pass ``promotion_check``, and every added or
    re-briefed active claim entry that is not episode-scoped must have a brief without identifiers."""
    policy = policy_of(tx)
    if policy.write_policy != "enforce":
        return []
    errs: list[str] = []
    index = None
    for i in tx.staged_ids():
        e = tx.peek(i)
        if e is None or e.kind not in CLAIM_KINDS:
            continue
        base = tx.base.peek(i)
        if e.status == "confirmed" and (base is None or base.status != "confirmed"):
            index = index or EpisodeIndex(tx, policy)
            for r in promotion_check(tx, e, policy, index):
                errs.append(f"[{i}] cannot be confirmed: {r}")
        if e.active and (base is None or base.brief != e.brief) and not is_episode_scoped(e.scope, policy):
            index = index or EpisodeIndex(tx, policy)
            toks = identifier_tokens(e.brief, index.local_ids())
            if toks:
                errs.append(f"[{i}] {identifier_reason(toks)}")
    return errs
