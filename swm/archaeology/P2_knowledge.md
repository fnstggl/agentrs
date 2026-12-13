# P2 — Knowledge repository (`swm2.knowledge`)

Team: knowledge repository, Phase II. Date: 2026-12-09. No LLM calls (spend $0). No git commit made by this team.
Code: `swm/src/swm2/knowledge/` (3,929 lines across 12 modules, 1,026 lines of tests). API contract: `swm/src/swm2/knowledge/CONTRACT.md`.
Attribution: `swm/src/swm2/knowledge/NOTICE` (Apache-2.0).
Evidence labels: **Verified** means run here. **Source** means read in code at the cited file:line. **Inferred** means my reading and is not tested.

## 1. What it is

The package is a persistent, git-versioned repository of typed entries written only through atomic, validated transactions. It serves knowledge to the acting agent in two ways: a bounded push package, and pull tools that take a call budget. It also provides consolidation primitives and a docket of open questions. It uses only the standard library plus the `git` binary (2.43.0 here).

- **Entry kinds:** `fact`, `rule`, `mechanism` (opaque payload, owner `wm`), `skill` (opaque payload and `meta`, owner `skills`), `example`, `question` (docket item), `episode` (evidence record), and `contradiction`.
- **Fields on every entry:**
  - `id`, `kind`, `brief` (at most 300 characters), and `body`
  - `scope`, which covers where the entry applies and where it does not:
    - `paths` and `excludes`, as hierarchical `domain/job/entity` paths
    - `when` and `not_when`, in words
    - `where` and `where_not`, as machine-checkable situation constraints
  - `status` (`hypothesis`, `confirmed`, `contradicted` or `retired`) and an optional `confidence`
  - `evidence_for` and `evidence_against` (their sizes are the `n_for` and `n_against` counts)
  - `first_seen_t`, `last_confirmed_t`, `valid_from_t`/`valid_to_t`, `superseded_by`, and a `drift` list of `DriftEvent(t, before, after, evidence, note)`
  - `derived_from` (provenance), `open`, `tags`, typed `links`, `owner`/`payload_type`/`payload`, and `meta`
- **Public API:** dataclasses in `schema.py`, plus `Repository`, `Transaction`, `KnowledgeView`, `build_package`, `WMSession`, `learner_index`, the functions in `consolidate` and `docket`, and the synthetic benchmark `bench`.

## 2. Design choices

1. **Plain files with git as the version store.**
   - Each entry is stored as `entries/<kind>/<id>.md`: header lines `key: value` (JSON for structured values), a blank line, then the body. The body round-trips byte for byte.
   - Opaque payloads are stored verbatim in a `<id>.payload.json` sidecar, and the header records the sidecar's sha256. Payloads are never interpreted or indexed.
   - The repository also holds `briefings/_global.md`, `briefings/<scope>.md`, `journal.jsonl` (one line per commit: parent, t, author, message, changed ids, ops), `repo.json` and `KNOWLEDGE.md`.
   - Git runs isolated from the user's configuration: no system or global config, hooks off, signing off, `core.fsync=committed`, `gc.auto=0`.
2. **State is read from HEAD's git objects, never from the working tree.** A reader therefore never sees a half-written transaction. A dirty tree is recovered (reset to HEAD) only by a process that holds the writer lock.
3. **Transactions** run stage → validate → write → commit, and roll back on failure.
   - **Stage:** `add`, `put`, `edit`, `confirm`, `contradict`, `retire`, `supersede`, `record_drift`, `link`, and `set_briefing` change entries in memory only.
   - **Validate:**
     - the schema of every entry
     - referential integrity: every link, `superseded_by` and docket `about` target must exist
     - no cycles in supersession
     - the kind is unchanged on edit
     - the cap on open docket items
     - an optional provenance policy
   - **Write and commit:** files are written atomically (temp file and rename), then `git add -A` and commit. Any exception, validation failure or git failure runs `reset --hard` and `clean`, so nothing persists.
   - **Locking:** there is one writer at a time. The lock file holds the pid, and a stale lock whose pid is dead is taken over. An in-process registry stops a second handle in the same process from removing a live lock. Readers are never blocked.
4. **Snapshots.**
   - The snapshot id is the commit sha. `view_at(sha)` gives a read-only past state.
   - `restore(sha)` adds a new commit whose tree equals that snapshot's tree id exactly (`read-tree --reset -u`), so history is kept. `rollback(steps)` does the same counted from HEAD.
   - `commit_working_tree()` adopts hand edits after validating them. It rejects the edits and resets the tree if they are invalid.
5. **Scope semantics.**
   - `scope_relation(entry, query)` returns `exact`, `general`, `specific`, `global`, `any`, `excluded`, or none.
   - A scoped search keeps only entries that apply at the query scope: same scope, an ancestor, or global. Excluded sub-scopes and failed `where`/`where_not` constraints remove an entry. The `specific` relation (an entry below the query scope) is admitted only by `recall`.
   - Closeness is a small additive score. The agent never receives the whole repository.
6. **Retrieval.**
   - BM25F-lite over the brief (weight 2.0), body (1.0), when (1.0), tags (1.5), scope words (0.5) and id (0.5). It uses a light stemmer and stopwords. The index is incremental: after a commit, only the changed ids are re-indexed, and a test checks that this equals a full rebuild.
   - Score = normalised lexical score + 0.25·scope closeness + 0.05·status prior + 0.02·min(1, n_for/5). Ties are broken by id.
   - An optional embedding hook (`Embedder` callable, `VectorCache` keyed by content hash) blends cosine similarity into the score. It makes no paid calls. `HashingEmbedder` is a non-semantic stand-in used only for tests.
7. **Push package** (`build_package`, token budget with a default of 1,500), assembled in this order:
   1. framing
   2. the reach and tool text
   3. briefings along the scope chain (global → domain → job → leaf). The most specific briefing gets priority within a 45 % share of the budget. An oversized briefing is cut with a visible seam.
   4. open docket lines for this scope, within a 15 % share
   5. a catalog of `[id] brief` lines, selected first by search hits for the task and then filled from scope recall, followed by an overflow line
   6. a final loop that drops lines until the hard budget holds

   Every package in the tests and the benchmark stayed within budget.
8. **Pull** (`WMSession.call(name, args)`) offers the tools `search`, `read`/`memory`, `recall`, `docket`, `history`, `example`/`recall_address` and `list`.
   - Errors are legible strings with close matches.
   - Calls are capped at 100 per episode.
   - A search with no results in scope falls back to boost mode and says so.
9. **Consolidation** uses no LLM. Every operation is a staged transaction step and returns a `ConsolidationReport`.
   - **Near-duplicates:** exact Jaccard similarity with prefix filtering, computed on claim fields only (brief, when, not_when, open), with record addresses ignored. Pairs whose numbers or payload digests differ are reported as *value conflicts*, not duplicates. Groups are formed by union-find.
   - **`deduplicate`:** keeps one entry, takes the union of provenance and evidence, and marks the others `superseded_by` (they are retired, not deleted).
   - **`merge`:** creates a more general entry. Exceptions become child entries linked by `parent`/`exceptions`, and their scopes are carved into the general entry's `excludes`.
   - **`record_contradiction`:** creates a contradiction entry with the evidence for each side, optionally demotes the entries involved, and optionally opens a docket question.
   - **`resolve_contradiction`:** records the winner and drift, supersedes the losers, and closes the question.
   - **`compression_report(before, after)`:** reports entry, active and token counts, and flags lost provenance.
10. **Docket.**
    - Each `question` entry holds:
      - the question
      - `settle`, a list of `SettleCase(description, scope, where, probe, outcomes)`. At least one is required while the question is open, and each case is capped at 3,000 characters.
      - candidates with status and evidence, a working default, a priority, and `about` links
    - `docket(scope, context)` orders items by priority, then scope closeness.
    - `settleable(scope, context)` is the hook for the exploration selector. It scores a question by priority × scope fit × the fraction of the settle case's `where` constraints that the current situation satisfies.
    - `close_question` retires a question and keeps it on disk.
    - An open contradiction with no linked question also appears on the docket.

## 3. Ported from hermit (Source; https://github.com/Infini-AI-Lab/hermit @ 95164814, Apache-2.0)

All line numbers below were rechecked against the local checkout at that commit. Template paths are relative to `hermit/adapter/templates/mwm/`, and evolver paths to `hermit/agent/evolver/methods/mwm/`. No file was copied verbatim.

| hermit | what it is | here |
|---|---|---|
| `memory/_template.md:1-4`; `mwm_core/wm_tools.py:48` (BRIEF_MAX_CHARS 300), `:88-107` (`_brief_of`), `:163-187` (`open:` lines) | entry header: last_confirmed_t, scope incl. NOT, derived_from, brief ≤ 300, one open line | `schema.Entry`, `HEADER`, `BRIEF_MAX_CHARS` (typed and extended) |
| `mwm_core/wm_tools.py:233-260` (`catalog`), `:47` (cap 100), `:200-230` (`index`), `:263-283` (`read_memory`), `:52` (MEMORY_OUT_CHARS 24000) | `[id] brief` push catalog with overflow line; learner index; pull of a full entry | `serving.build_package` catalog + overflow line, `serving.learner_index`, `view.read` (READ_OUT_CHARS 24000) |
| `mwm_core/wm_iface.py:42-60` (TOOL_SPEC), `:35-37` (CALLS_PER_EPISODE 100, CAP_NOTICE), `:391-412` (`package`), `:444` (`call`), `:584` (`parse_tool_call`) | one `wm(name,args)` tool, call cap, package order, tolerant parsing | `serving.TOOL_SPEC`, `WMSession`, `parse_tool_call` |
| `interface.py:57` | id/address safety (no `/`, `\`, leading `.`) | `schema.id_ok` |
| `mwm_core/host_framing.py:17-26` | host framing text | `serving.FRAMING` (adapted wording) |
| `mwm_core/brief.py:12-21` | briefing cap with visible seam | `serving.BRIEF_SEAM` and the per-section cut |
| `mwm_core/staleness.py:19` | OLD_TICKS_FRAC 0.4 staleness | `serving.OLD_TICKS_FRAC`, stale marker in `learner_index` |
| `meta/cases/README.md`; `maintenance/docket.py:35-36` (CASE_CAP 3000, MAX_CASES 12); `materials/skills/keep-journal/SKILL.md:42-47` | open cases with "the observation that would settle it" | `Question.settle`, `QUESTION_MAX_CHARS`, `docket_max_open` (24) |
| `materials/skills/failure-discipline/SKILL.md:61-64` | `drift: <earlier> -> <later>` | `DriftEvent`, `tx.record_drift`, `supersede(..., drift=True)` |
| `materials/skills/author-knowledge/SKILL.md:7-10, 21-22` | first line is the retrieval path; state the boundary; demotion keeps old value + dates | brief rules, `Scope.excludes/not_when`, supersede-not-delete |
| `materials/skills/curate-brief/SKILL.md:1, 47-50` | briefing is a cache; evicting is not deleting | briefings separate from entries; retired entries kept |
| `examples/_template.md`; `tools/_template/TOOL.md` | worked-example fields; `repairs:` counter | `example` kind conventions; skill `meta.repairs` (documented in CONTRACT) |

**Redesigned.**
- hermit's catalog is a capped list, newest first, of every memory entry (wm_tools.py:233-260; Source), and its scope is free text. Here scope is typed and hierarchical with machine-checkable constraints, catalog lines are chosen by relevance under a token budget, and the docket is structured and queryable.
- hermit relies on git without transaction validation. Here edits are validated, transactional and restorable, and every entry has an explicit status and evidence counts.
- Mechanisms and skills appear in the catalog under their briefs, and their payloads are never interpreted.

## 4. Tests (Verified)

`cd swm && PYTHONPATH=src /home/user/swm_ext/venvs/swm/bin/python -m pytest -q src/swm2/knowledge/tests` gives
**76 passed, 1 warning in 8.61 s**. The warning is pytest's "Unknown config option: timeout", which comes from a config outside this directory.

| file | test functions | what it covers |
|---|---|---|
| `test_kn_schema.py` | 9 (with parametrised cases) | Round trips. 15 validation errors. Format errors. Scope relations. Situation matching. |
| `test_kn_repository.py` | 17 | Layout and journal. A failed validation, an exception and a git commit failure each leave no trace. Crash recovery. Exact snapshot restore with history kept. Supersede, drift and evidence operations. Referential integrity and cycles. In-process, stale-pid and cross-process locks. Payload sidecars. Hand-edit adoption. Docket cap. |
| `test_kn_retrieval.py` | 11 | Incremental BM25 equals a rebuild. Scope filter, excludes and situations. Quality on more than 2,000 synthetic entries (thresholds below). The package stays within budget at 120, 300, 800, 1,500 and 4,000 tokens. Pull tools. Embedding cache. Briefing seam. |
| `test_kn_persistence.py` | 3 | **I criterion.** Two fresh subprocesses, with PYTHONHASHSEED 1 and 987654, produce identical JSON for head, catalog, packages, search with scores, recall, reads and docket. That JSON also equals the writer's in-memory output. A restore on a git clone gives the snapshot's tree id. |
| `test_kn_consolidate.py` | 8 | Deduplicate, with union of provenance and a report. Value conflicts are not treated as duplicates. Merge with exceptions, where the exception is retrieved at its own scope. Lost provenance is flagged. Contradiction record and resolution. |
| `test_kn_docket.py` | 5 | Ordering and scope. `settleable` scores. Advance and close. A settle case is required. Open lines appear in the package. |

The quality thresholds asserted in `test_kn_retrieval.py` are: scoped P@1 ≥ 0.5, MRR ≥ 0.6, scoped at least 0.3 above unscoped, scoped above the `scope_words` mode, R@10 ≥ 0.7, and p50 below 25 ms.

## 5. Measurements (Verified; `python -m swm2.knowledge.bench --scale-domains 32`, raw JSON in `swm/src/swm2/knowledge/BENCH_RESULTS.json`)

Setup: a synthetic repository from `synth.generate(seed=7)` with 2,742 entries (2,652 active).
- **Composition:** 2,135 facts and rules, of which 90 are superseded or retired; 300 episodes, 150 examples, 60 mechanisms, 60 skills and 20 questions.
- **Scopes:** 8 domains × 5 jobs × 5 entities.
- **Planted defects:** 90 near-duplicates and 23 value conflicts.
- **Queries:** 400, of which 80 % are at leaf scope and 20 % at job scope. Each query is a paraphrase built from a separate set of query templates and synonyms. There are on average 1.98 relevant entries per query, so the best achievable P@5 is 0.3955.
- **Ground truth:** stored in `meta`, which is never indexed.
- **Machine:** 4 cores, Python 3.12.3.

| retrieval (k=1,3,5,10) | P@1 | P@3 | P@5 (ceiling .396) | R@5 | R@10 | MRR | p50 | p95 |
|---|---|---|---|---|---|---|---|---|
| **scoped** search (query + scope) | **0.620** | 0.333 | 0.224 | 0.619 | 0.800 | **0.733** | 0.11 ms | 0.24 ms |
| scope given only as words in the query | 0.420 | 0.214 | 0.158 | 0.466 | 0.597 | 0.547 | 1.47 ms | 2.56 ms |
| unscoped (whole repository) | 0.105 | 0.074 | 0.063 | 0.178 | 0.215 | 0.179 | 0.87 ms | 2.26 ms |

- Scoped results by query scope: leaf queries P@1 0.630, MRR 0.740; job queries P@1 0.579, MRR 0.702.
- The hybrid with the toy hashing embedder scores the same as lexical alone (P@1 0.615, MRR 0.724). This is expected because that embedder has no semantics. A real local embedder is untested.
- **Push package:**

  | budget (tokens) | max tokens | mean tokens | catalog lines | relevant entry in catalog | catalog lines in scope | p50 build time |
  |---|---|---|---|---|---|---|
  | 500 | 500 | 489 | 16.4 | 100 % | 100 % | 1.4 ms |
  | 1,500 | 1,500 | 1,028 | 27.1 | 100 % | 100 % | 1.4 ms |
  | 4,000 | 2,043 | 1,101 | 29.9 | 100 % | 100 % | 1.4 ms |

- **Persistence and versioning:**
  - bulk commit of 2,742 entries: 1.48 s
  - single-entry transaction: 0.038 s
  - fresh-process open: 0.22 s; first search after open: 0.07 s
  - `view_at(old sha)`: 0.23 s
- **Consolidation:**
  - Near-duplicates at Jaccard 0.6: 87 of 90 planted pairs found, in 127 groups (0.36 s). 40 groups were not planted: 27 example groups and 13 mechanism groups. The synthetic generator built these from shared templates, so their claim text is the same, and mechanisms are grouped only when their payload digests are also equal. I count them as true duplicates in the synthetic data, not as false positives (Inferred).
  - Near-duplicates at Jaccard 0.75: 60 of 90 found. Value conflicts: 23 of 23 found (0.22 s).
- **Scale run with 9,720 entries (32 domains):**
  - bulk commit 6.7 s; fresh open 0.72 s; single commit 0.083 s
  - scoped search P@1 0.657, MRR 0.750, p50 0.24 ms, p95 0.44 ms
  - unscoped search P@1 0.030, MRR 0.079, p50 4.6 ms
  - package at 1,500 tokens: max 1,496 tokens, relevant entry in catalog 100 %, p50 6.2 ms
  - near-duplicates: 348 of 360 found in 5.7 s; value conflicts: 79 of 79

**Caveats (Inferred).**
- The same team wrote the generator and the retriever, so the absolute numbers are optimistic.
- The robust finding is the comparison. Scope filtering is what keeps precision from falling as the repository grows: unscoped P@1 drops from 0.105 to 0.030 when the repository grows 3.5×, while scoped P@1 holds at about 0.63.
- Synonym mismatch is the remaining error. Lexical P@1 tops out near 0.6 when queries paraphrase entries.
- Near-duplicate search is quadratic-ish in the worst case, measured at 5.7 s for 9.7k entries. It is meant for offline consolidation, not the serving path.

## 6. Limits and blockers

- **Git:** the package requires the `git` binary.
- **Concurrency:** there is a single writer, enforced by the lock. There is no merge of concurrent writers.
- **Semantic retrieval:** no semantic embedder ships with the package, only the hook. Synonyms remain the main weakness of retrieval.
- **What the repository does not decide:**
  - what is true (statuses come from the learner)
  - when to merge or settle (`merge_candidates`, `find_near_duplicates` and `settleable` are only proposals)
  - the payload formats of mechanisms and skills (the `wm` and `skills` teams own them, under the `payload_type` namespaces `wm.*` and `skills.*`)
- **Not yet done:** integration with the learning engine and runtime. This team did not touch the other `swm2/` directories.
- **Rules followed:** no held-out data was opened, no bubblewrap was installed, and no grader or files outside `swm/src/swm2/knowledge/` and this report were modified.
