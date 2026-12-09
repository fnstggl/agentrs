# swm2.knowledge — contract for the learning-engine, skills and world-model teams

The knowledge repository is the persistent substrate of the architecture: a directory of plain files in its own
git repository, holding typed entries written only through atomic, validated transactions. Stdlib only (plus the
`git` binary). Import everything from `swm2.knowledge`. Hermit-derived parts: see `NOTICE` (Apache-2.0).

## Ownership

| who | owns | writes through |
|---|---|---|
| knowledge team | schema, storage, versioning, retrieval, serving, consolidation primitives, docket mechanics | this package |
| learning engine | *what* is stored: facts/rules, statuses, evidence, merges, contradictions, docket items, briefings | `repo.transaction(...)` + `consolidate` / `docket` functions |
| world-model team | the format of `mechanism` payloads (`payload_type` namespace `wm.*`) | `Entry(kind="mechanism", payload=..., payload_type="wm.<name>/<ver>")` |
| skills team | the format of `skill` payloads (`skills.*`) and skill metadata in `meta` | `Entry(kind="skill", payload=..., payload_type="skills.<name>/<ver>")` |
| acting agent | nothing; reads only | push `repo.package(...)`, pull `WMSession(repo).call(name, args)` |

Payloads are opaque here: stored verbatim as JSON (`entries/<kind>/<id>.payload.json`, SHA-256 in the header),
never interpreted, never indexed. Only `brief`, `body`, `scope`, `tags`, `open` and the id are searchable, so a
mechanism or skill is found through its brief and scope, then its payload is fetched with `view.payload(id)`.

## Data model (`schema.py`)

`Entry` fields (all kinds):

| field | meaning |
|---|---|
| `id` | unique across kinds; `[A-Za-z0-9][A-Za-z0-9_.-]*`, ≤ 96 chars; `tx.new_id(kind, hint)` makes `r-<slug>` style ids |
| `kind` | `fact`, `rule` (business knowledge), `mechanism`, `skill` (references, opaque payload), `example` (worked example), `question` (docket), `episode` (evidence record), `contradiction` |
| `brief` | one line, ≤ 300 chars: the catalog line the agent chooses from (write it fresh, in the words a future reader would search) |
| `body` | plain language |
| `scope: Scope` | `paths` where it applies (hierarchical `domain/job/entity`, `[]` = everywhere); `excludes` (sub-scopes where it does NOT apply); `when` / `not_when` in words; `where` / `where_not` machine-checkable situation constraints (`{"region": ["overseas"]}`) |
| `status` | `hypothesis` / `confirmed` / `contradicted` / `retired` (retired = out of the catalog, kept on disk) |
| `confidence` | optional 0..1 (stored, never shown to the agent; the agent sees evidence counts) |
| `first_seen_t`, `last_confirmed_t`, `valid_from_t`, `valid_to_t` | ticks (stream positions); `last_confirmed_t` = last *confirming* evidence, never "last edited" |
| `superseded_by` | id of the replacing entry (implies `status="retired"`) |
| `drift: [DriftEvent(t, before, after, evidence, note)]` | dated changes of what holds |
| `derived_from` | provenance: evidence ids (episode ids / record addresses) the entry was built from |
| `evidence_for`, `evidence_against` | confirming / contradicting evidence ids (`n_for`, `n_against` are their counts) |
| `open` | one unsettled reading + the case that would settle it (served as an open question) |
| `tags`, `links: {rel: [ids]}` | relations: `parent`, `exceptions`, `merged_from`, `supersedes`, `conflicts`, `questions`, `examples`, `related`, ... (targets must exist) |
| `owner`, `payload_type`, `payload` | opaque payload and its owner (`wm` / `skills` default for mechanism / skill) |
| `question: Question` | kind `question` only: question, `settle: [SettleCase]` (required while open), candidates, working default, priority, state |
| `contradiction: ContradictionInfo` | kind `contradiction` only: entries, evidence per entry, state, resolution, winner |
| `meta` | free JSON (e.g. skills: `{"signature": ..., "repairs": 0, "runs": 12, "ok": 11}`; episodes: `{"reward": 1, "t": 17}`) |

`Entry.to_dict()` / `Entry.from_dict(d)` give a JSON form for other processes or LLM edit formats.

On disk: `entries/<kind>/<id>.md` = header lines `key: value` (strings raw or JSON-quoted, structured values JSON),
a blank line, the body. Hand edits are possible (`repo.commit_working_tree(msg)` validates and adopts them, or
resets the tree on error); anything else written to the tree without a transaction is discarded.

## Writing: transactions (`repository.py`)

```python
from swm2.knowledge import Repository, Entry, Scope
repo = Repository.init(path)            # or Repository.open(path); one writer at a time (lock file)
with repo.transaction("block 7 update", t=84, author="learner") as tx:   # commit on exit, rollback on exception
    tx.add(Entry(id="r-refund-card", kind="rule", brief="Refunds go to the original card",
                 scope=Scope(paths=["retail/returns"], excludes=["retail/returns/exchange"]),
                 derived_from=["e71"]))
    tx.confirm("r-gift-card", ["e80"], promote=True)     # evidence_for += ; last_confirmed_t = max(.., t)
    tx.contradict("r-old", "e82", demote=True)           # evidence_against += ; status -> contradicted
    tx.supersede("r-cap-500", new_entry, evidence=["e40", "e82"], note="cap lowered")   # dated drift
    tx.record_drift("r-fee", before="10 USD", after="12 USD", evidence=["e83"])
    tx.edit("s-refund-flow", lambda e: e.meta.update(runs=e.meta.get("runs", 0) + 1))
    tx.retire("r-wrong", reason="never held")
    tx.link("x-e71", "examples", "r-refund-card")
    tx.set_briefing("retail/returns", "curated text for this scope")
print(tx.result.snapshot_id)                             # git commit sha; None if nothing changed
```

Guarantees: validation of every staged entry and of referential integrity (links, superseded_by chains without
cycles, docket cap) happens before anything is written; a failure raises `ValidationError` and leaves disk and
memory unchanged; a failure while writing/committing resets the working tree to HEAD; a crash between write and
commit is reset by the next `Repository.open`. Nothing is ever deleted through the API (retire / supersede).
Readers in other processes always read committed git objects, never a half-written tree.

Snapshots: `repo.head`, `repo.history()`, `repo.view_at(sid)` (read-only view of any past state, e.g. per-window
test replay), `repo.restore(sid)` (new commit whose tree equals `sid` exactly), `repo.rollback(n)`,
`repo.diff(a, b)`, `repo.journal()` (one JSON line per transaction: parent, t, author, message, ops).

## Reading (`view.py`): `repo.view` is a `KnowledgeView` of HEAD

`get(id)` (deep copy) · `peek(id)` (no copy) · `payload(id)` · `ids(kinds, statuses)` · `entries(...)` ·
`resolve(id)` (follow superseded_by) · `history(id)` · `stats()` · `briefing(scope)` ·
`search(query, scope, kinds, k, context=..., scope_mode="filter"|"boost"|"off")` → `[Hit]` ·
`recall(scope, kinds, k, context)` → `[Hit]` (everything applying at or below a scope, most specific first) ·
`read(id)` → entry rendered for an agent (scope incl. where NOT, evidence extent, validity, links, body).
Default statuses exclude `retired`; pass `statuses=None` to see everything.

Scope semantics: an entry applies at query scope `q` if one of its paths is `q` or an ancestor of `q` (or it is
global) and no `excludes` path contains `q`; entries below `q` are also returned (an agent at job level sees the
entity-level rules). `context` (the agent's situation, field → value) drops entries whose `where`/`where_not` it
violates; fields it does not mention never exclude.

## Serving the acting agent (`serving.py`)

* Push: `repo.package(task=..., scope=..., context=..., budget_tokens=1500, now_t=...)` → `Package.text` with
  framing, curated briefings along the scope chain, open questions (docket + `open:` lines), a catalog of
  `[id] brief` lines selected by relevance to the task inside the scope, and the `wm` tool description.
  `Package.tokens <= budget_tokens` always (pass your own `token_counter` for exact counts). Whatever does not fit
  is announced as `(+N more entries in this scope ...)` and stays reachable by pull.
* Pull: `TOOL_SPEC` (OpenAI function shape, one tool `wm(name, args)`); `WMSession(repo, scope=..., context=...)`
  `.call(name, args)` or `.tool_result(raw_arguments)` → string. Names: `search`, `read`, `recall`, `docket`,
  `history`, `example`, `list`; 100 calls per episode; errors are legible strings, never exceptions.
* Learner prompts: `learner_index(view, now_t=..., scope=...)` (hermit-style `[id] t=<stamp> (unverified for N
  ticks) status · brief` lines).

## Consolidation primitives (`consolidate.py`) — detect and apply; the learner decides

| call | effect |
|---|---|
| `find_near_duplicates(view_or_tx, threshold=0.75, scope_policy="same")` → `[DuplicateGroup(ids, similarity, keep)]` | exact Jaccard on claim words (brief, when, not_when, open), numbers and payloads must match |
| `find_value_conflicts(...)` → `[(a, b, sim)]` | same claim, different numbers: candidate contradictions or drift |
| `merge_candidates(...)` → `[MergeCandidate(ids, parent_scope, similarity, numbers_vary)]` | sibling-scope entries that could become one general entry |
| `deduplicate(tx, ids, keep=None)` → `ConsolidationReport` | keep one; others retired + `superseded_by`; provenance/evidence/tags unioned; dates widened |
| `merge(tx, ids, general, exceptions=[ids or new Entries])` → report | general entry gets the provenance union and `merged_from`; exceptions stay active as children (`parent` / `exceptions` links) and their scopes are carved out of the general scope (`excludes`); the rest are superseded |
| `record_contradiction(tx, [a, b], evidence={a: [...], b: [...]}, demote=[...], settle=[SettleCase])` | typed record + `conflicts` links; optional docket question |
| `resolve_contradiction(tx, cid, winner=..., resolution=..., evidence=[...], as_drift=False)` | losers superseded by the winner (optionally as a dated drift); linked question closed |
| `compression_report(before, after)` | active entries / tokens / catalog tokens before → after, merged into what, exceptions kept, retired without replacement, provenance preserved or lost |

## Docket (`docket.py`) — for the exploration / experiment selector

Write: `open_question(tx, question, scope=..., settle=[SettleCase(description, scope, where, probe, outcomes)],
candidates=[Candidate(...)], about=[ids], working_default=..., priority=0..1)`, `advance(tx, qid, candidates={label:
"excluded"|"confirmed"}, evidence=[...])`, `close_question(tx, qid, resolution=..., settled_by=[...])` (kept, retired).
Read: `docket(view, scope, context)` → `[DocketItem]` (open questions, open contradictions without a question,
optionally `open:` lines), highest priority first; `settleable(view, scope, context)` → `[SettleMatch(question_id,
case, score, scope_fit, satisfied, unknown)]`: which open questions the current situation could settle
(score = priority × scope fit × share of constraints known to hold). `as_dicts(items)` for JSON transport.
Caps: `docket_max_open` (repo.json, default 24) open questions; 3,000 characters per question.

## Not provided

No LLM calls, no judgement of *what* is true, no automatic merging or status promotion, no deletion through the
API, no interpretation of payloads, no semantic embedding model (the `embedder=` hook takes any
`list[str] -> list[list[float]]` callable; `HashingEmbedder` is a non-semantic test stand-in).
