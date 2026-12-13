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
| `question: Question` | kind `question` only: question, `settle: [SettleCase]` (required while open or deferred), candidates, working default, priority, state (`open` / `deferred` / `settled` / `dropped`) |
| `contradiction: ContradictionInfo` | kind `contradiction` only: entries, evidence per entry, state, resolution, winner |
| `meta` | free JSON (e.g. skills: `{"signature": ..., "repairs": 0, "runs": 12, "ok": 11}`; episodes: `{"reward": 1, "t": 17}`) |

`Entry.to_dict()` / `Entry.from_dict(d)` give a JSON form for other processes or LLM edit formats.

On disk: `entries/<kind>/<id>.md` = header lines `key: value` (strings raw or JSON-quoted, structured values JSON),
a blank line, the body. Hand edits are possible (`repo.commit_working_tree(msg)` validates and adopts them, or
resets the tree on error; such commits are always authored `human:hand-edit`, see Authorship); anything else
written to the tree without a transaction is discarded.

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
`repo.diff(a, b)`, `repo.journal()` (one JSON line per transaction: parent, t, author, git_author, message, ops;
hand edits also `claimed_author`).

### Crash recovery and resuming from a checkpoint

* **Recovery never moves HEAD and never commits.** A writer killed between writing and committing leaves a dirty
  tree, an uncommitted journal line and possibly git's own lock files (`.git/index.lock`, when git itself was
  killed). The next `Repository.open` (or transaction) that holds the writer lock removes git's lock files and
  resets index and working tree to HEAD: head sha, tree, content and journal are exactly the last committed ones.
  `repo.recovered` is True and `repo.recovery = {"head", "discarded_paths", "n_discarded_paths",
  "stale_git_locks"}` says what was thrown away. Git commands run with `GIT_OPTIONAL_LOCKS=0`, so readers never
  hold `index.lock`.
* **`repo.restore(sid, *, message=None, mode="commit", author="system:restore") -> head`.**
  `mode="commit"` (default, unchanged): a new commit whose tree equals `sid`'s (none if HEAD's tree already
  equals it). `mode="reset"`: if `sid` is an ancestor of HEAD -- the case of resuming from a checkpoint after a
  task committed and was then killed -- the branch moves back to `sid`, so the head **sha** is the checkpoint's own
  and no commit is added; the abandoned head stays in git under `refs/swm2/discarded/<sha>`
  (`repo.discarded_heads()`), nothing is deleted. The committed journal is `sid`'s, so it stays consistent with
  the chain. A `sid` that is not an ancestor of HEAD falls back to a restore commit. `repo.last_restore` =
  `{"mode", "from", "to", "head", "new_commit", "discarded_ref"[, "fallback"]}`.
  `repo.rollback(n, *, mode="commit")` likewise.

### Content digest

`repo.content_digest(sid=None) -> str` (64 hex chars): SHA-256 of a snapshot's knowledge content, equal across
runs, processes and hash seeds whenever the knowledge is equal. It covers every tracked file (entries, payload
sidecars, briefings, `repo.json`, `KNOWLEDGE.md`, ...) **except `journal.jsonl`**, the only tracked file that
depends on wall-clock time (its lines carry parent commit ids, which hash commit dates). Commit metadata (dates,
authors, messages, parents) is not in a tree at all; ticks (`t`, `first_seen_t`, ...) are logical time and are
content. So head and tree ids differ between two runs that write the same knowledge, the content digest does not.
Read from committed objects (never the working tree), cached per tree id. Recipe (version
`swm2.knowledge.content/1`): `sha256("swm2.knowledge.content/1\n" + concat over files sorted by path of
"<path>\0<sha256 hex of its bytes>\n")`.

### Authorship (criterion A)

Every commit's git author **and** committer name its writer: `<class>:<detail>` with the synthetic address
`<class>.<detail>@swm2-knowledge.invalid` (`AUTHOR_EMAIL_DOMAIN`). `repo.transaction(msg, author=...)` maps the
author string with `git_identity(author)`: the class is the part before the first `:` or `/`, so `learner/L2` ->
`learner:L2`, `learner:E4` stays, `reviewer:x`, `consolidation:L3`. The journal keeps the author string as given
(`author`) and adds `git_author`. Fixed writers: `system:init` (init commit), `system:restore` (restore commits),
and `human:hand-edit` (`HAND_EDIT_AUTHOR`) for **every** `commit_working_tree` commit -- files edited outside a
transaction cannot be attributed, so a hand edit can never look like a learner write whatever `author=` claims
(the claim is kept as the journal's `claimed_author`; the journal's `author` is `human:hand-edit`).

`authorship_report(repo, rev="HEAD") -> dict`: `commits`, `by_class`, `by_author`, `shas_by_class` (newest
first), `human_commits` (class `human`, or `external` = made outside this package, e.g. by a person running git),
`unattributed_commits` (legacy fixed identity `swm2-knowledge <knowledge@swm2.invalid>` of repositories written
before this change: writer unknown, reported apart), `committer_mismatch`, `content_files`, `content_by_class`
(entry and briefing files at `rev`, by the class of the oldest commit that wrote that exact content at that path;
a restore commit that brings back older content is not its author), `human_content`, `no_human_commits`,
`no_human_content`. Criterion A holds when `no_human_content` (and, strictly, `no_human_commits`).

## Reading (`view.py`): `repo.view` is a `KnowledgeView` of HEAD

`get(id)` (deep copy) · `peek(id)` (no copy) · `payload(id)` · `ids(kinds, statuses)` · `entries(...)` ·
`resolve(id)` (follow superseded_by) · `history(id)` · `stats()` · `briefing(scope)` ·
`search(query, scope, kinds, k, context=..., scope_mode="filter"|"boost"|"off")` → `[Hit]` ·
`recall(scope, kinds, k, context)` → `[Hit]` (everything applying at or below a scope, most specific first) ·
`read(id)` → entry rendered for an agent (scope incl. where NOT, evidence extent, validity, links, body).
Default statuses exclude `retired`; pass `statuses=None` to see everything.
With `scope_mode="filter"` and a scope, BM25 statistics (IDF, document count, average length) come from
`eligible_ids(scope)`, the entries a filtered search may return at that scope (same, ancestor, global or below,
not excluded). They are cached per scope (`scope_stats`) and dropped on every commit, so entries in other scopes
cannot change the ranking inside one. `search(..., bm25_stats="global")` or `config["bm25_stats"]="global"`
restores the old whole-repository statistics, for comparison only (2026-12-10).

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

**Overflow policy** (`open_question(..., overflow=None)`, `record_contradiction(..., overflow=None)`; `None` uses
`docket_overflow` from repo.json, default `"error"`). Applies only when the docket is at capacity:

| policy | effect at capacity |
|---|---|
| `"error"` (default; the original behaviour) | the commit fails validation ("docket full") |
| `"defer"` | rank the open questions plus the newcomer by priority (higher first), then age (older first; an existing question keeps its slot on a tie with the newcomer), then id. The top `cap` stay open; the rest -- the newcomer or the lowest-ranked open question -- become `deferred` |
| `"merge"` | merge the newcomer into the existing question about the same entries (its `about` ids overlap the newcomer's) or with the same text, preferring the largest overlap, then an open one: candidates, `about`, settle cases, provenance and scope paths are unioned, priority = max, the merged text is appended to the body and to `meta.merged_questions`; the existing question is returned (for a contradiction, the record links to it). A deferred target that now outranks the lowest-ranked open question swaps with it. No target, or a merge over 3,000 characters: ranked as under `"defer"` |

`deferred` questions are **kept, not served**: status `hypothesis`, `meta.deferred = {t, reason, times
[, promoted_t]}`, not counted against the cap, not in `docket(...)`, `settleable(...)` or the push package (a
contradiction whose question is deferred is not served either); still readable by id, in the learner index, and
listed by `docket(view, include_deferred=True)` (`DocketItem.state`). They can be advanced and closed like open
ones (`resolve_contradiction` closes a deferred linked question too). `promote_deferred(tx, *, k=None, t=None) ->
[ids]` reopens the best-ranked deferred questions while there is room; call it after closing questions. Nothing
is dropped silently: every merge, deferral and promotion is a `docket_overflow` note in the journal.

## Not provided

No LLM calls, no judgement of *what* is true, no automatic merging or status promotion, no deletion through the
API, no interpretation of payloads, no semantic embedding model (the `embedder=` hook takes any
`list[str] -> list[list[float]]` callable; `HashingEmbedder` is a non-semantic test stand-in).

## Changes in Phase II wave 3 (all backwards compatible; new parameters default to the old behaviour)

* Git authorship per transaction (`git_identity`, `HAND_EDIT_AUTHOR`, `authorship_report`); journal lines gain
  `git_author` (and `claimed_author` for hand edits, whose journal `author` is now `human:hand-edit`).
* Crash recovery clears git lock files left by a killed git and reports `repo.recovery`; it never moves HEAD.
  `restore(..., mode="reset")`, `rollback(..., mode=...)`, `discarded_heads()`, `last_restore`.
* `content_digest(sid=None)`: run-independent digest of the knowledge (journal excluded).
* Docket overflow policy (`overflow=` on `open_question` / `record_contradiction`, repo.json `docket_overflow`),
  question state `deferred`, `promote_deferred`, `docket(..., include_deferred=True)`, `DocketItem.state`;
  `advance` / `close_question` accept deferred questions.

## Round 2: write hygiene and evidence policy (`hygiene.py`; R2.2–R2.4, all backwards compatible)

Detect-and-explain helpers, LLM-free and environment-agnostic. The **learner write tools**
(`swm2.learner.tools.Writer`, used by every `kn_*` write tool and by `procedure_tools.kn_write_procedure`) apply
all of them on every learner write and refuse with `not written [ids|duplicate|scope|outcome|promotion]: <what to
do instead>`. In the knowledge layer itself they are opt-in: `repo.json` `"write_policy": "enforce"` makes
`Transaction.validate` refuse promotions that miss the policy and identifiers in briefs (default `"off"`: the
original behaviour).

| call | meaning |
|---|---|
| `identifier_tokens(text, known=())` → `[(token, what)]` | record / episode identifiers in a brief: evidence ids, episode counters, hashes, UUIDs, ticket numbers, long digit runs, mixed letter/digit record ids, plus `known` episode ids |
| `is_episode_scoped(scope)`, `episode_scope(scope, episode)` | an entry whose `scope.where[episode_scope_field]` names an episode may carry identifiers |
| `claim_signature(entry_or_text)` → `(concepts, values)` | identifiers removed, numbers set apart, camelCase split, stop / meta words dropped, consistent stems, read / write / outcome verbs folded, negation kept |
| `write_duplicates(view_or_tx, entry, threshold=None, exclude=(), embedder=None)` → `[DuplicateCandidate]` | active entries of the same dedup class (fact+rule, example, procedure) and compatible scope at signature Jaccard ≥ threshold; optional embedding tier |
| `find_near_duplicates(..., method="signature")`, `similar_pairs(..., method="signature")` | the batch finders on claim signatures (fact and rule as one class); default `"jaccard"` unchanged |
| `merge_duplicate(tx, new, into, similarity=, note=)` → `(kept, copy)` | the copy is added, its evidence / provenance absorbed by `into` (`links.merged_from`, `meta.merged_writes`), then retired with `superseded_by`; git history keeps both |
| `EpisodeIndex(view_or_tx)` | evidence id → episode (`<env>:<episode>[:<step>|:feedback]`, or an episode entry id) and the score the environment returned (`meta.score` / `meta.reward` of the logged `episode` entry) |
| `support_episodes(entry, index)` | distinct supporting episodes (not steps) |
| `unresolved_contradictions(view, entry)`, `promotion_check(view, entry)` → reasons | `confirmed` needs ≥ `min_support_episodes` episodes and ≤ `max_unresolved_contradictions` unresolved contradictions |
| `widens(new, ref)`, `widening_check(new, ref, episodes)` | a scope applying where `ref` does not needs the same support |
| `outcome_claim(entry)` → reasons, `outcome_gate(episodes, index)` → `(ok, detail)` | R2.4: an example, or a claim that says what is graded / lays out a worked procedure, may cite only full-score episodes or a full-score + lower-score contrast on the same scope |
| `contradiction_question(tx, [ids], supporting={id: ev}, contradicting=ev)` (`docket.py`) | one live question per contradicted entry set, linked from both sides, updated (not duplicated) on repeat; `meta.contradiction` |

Config (`repo.json`, absent keys take `POLICY_DEFAULTS`, nothing is written into existing files):
`min_support_episodes` 2, `max_unresolved_contradictions` 0, `dedup_merge_threshold` 0.75,
`dedup_candidate_threshold` 0.5, `dedup_embed_weight` 0.0, `full_score` 1.0, `evidence_sep` ":",
`evidence_episode_parts` 2, `episode_scope_field` "episode", `write_policy` "off".
