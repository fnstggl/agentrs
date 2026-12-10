# P2 Round 2: knowledge quality (R2.2 write hygiene, R2.3 evidence by episode, R2.4 outcome-gated lessons)

Repo: https://github.com/fnstggl/agentrs, branch `claude/laughing-fermat-i2q85b`. The code is in the lead's WIP commit `1f6c357`; this report is not committed yet. Cost: $0. No LLM calls, no held-out data.

Evidence labels:
- **Verified**: I ran it.
- **Source**: I read it.
- **Inferred**: my reasoning, not measured.

Line numbers refer to the files as they are in `1f6c357`.

## 1. Results

| | |
|---|---|
| **R2.2 identifiers** | A brief that contains record or episode identifiers is refused with a reason the learner can act on (`not written [ids]`). It is accepted if the entry is episode-scoped (`episode_scoped=true` sets `scope.where = {"episode": [<episode>]}`). |
| **R2.2 duplicates** | The claim signature replaces raw Jaccard. A restatement is merged automatically into the existing entry, keeping its evidence, provenance and git history. A probable restatement is sent back to the learner (`same_as` / `distinct_from`). |
| **R2.3** | Support counts distinct episodes. Promotion to `confirmed` and scope widening each need ≥ 2 episodes and no unresolved contradiction. Both thresholds are config values in `repo.json`. Contradicting evidence demotes a confirmed entry and opens one question linked to both sides; a second contradiction updates that question instead of opening a new one. |
| **R2.4** | Examples, and claims that say what is graded or lay out a worked procedure, may cite only full-score episodes, or a contrast of a full-score and a lower-score episode. Otherwise the write is refused and the learner is pointed to `kn_open_question`. The only outcome signal used is the score the environment logged on the `episode` entry. |
| **Procedures (coordinator request)** | `kn_write_procedure` goes through the same `Writer`, so all of the checks above apply to it. A test covers this. The public names `Writer`, `scope_of`, `ids_of`, `obj_schema` and `one_line` exist, and the old `_`-names are kept as aliases. |
| **Tests (Verified)** | knowledge 112 passed (baseline 96, plus 16 in `test_kn_hygiene.py`). `tests/swm2/core` 49 passed, 1 skipped (this includes `test_round2.py`). New `tests/swm2/test_learner_write_policy.py`: 11 passed. learner_engine 2, runtime_loop 3, skills 45 (+4 skipped), appworld 8 (+2 skipped). |
| **A replay (Verified, diagnostic only)** | Of the 90 entries A wrote: 61 written, **29 refused** (20 by the outcome gate, 9 for identifiers), **0 merged**, 0 duplicate refusals, 0 scope refusals. **3 promotions** instead of the original 5. All **7 budget copies** were refused, none merged: 4 by the outcome gate, 3 for identifiers. |

## 2. Why the near-duplicate finder missed the 7 copies

**Verified:** pairwise numbers for the 21 pairs are in `raw/P2_round2_knowledge/replay_A.json` under `budget_copy_pairs`.

The diagnosis names 2 of the 7 entries. I identified the other 5 myself (**Inferred**): every A entry whose brief says reads without writes score 0, or that writes are what is graded. They are `r-rule-read-policy…`, `r-lead-scoring…`, `r-nda-batch…`, `r-health-check-family…`, `f-explicit-read-budget…`, `r-0-00-pattern…` and `r-demo-routing…`.

`find_near_duplicates` (`consolidate.py:188`) applies three gates, and each of them removed pairs:

1. **Same kind.** One copy is a `fact` and the other six are `rule`s, so 6 of the 21 pairs could never be grouped.
2. **Same numbers** (`similar_pairs`, `consolidate.py:137`). Briefs carry incidental statistics ("40 reads", "35/36", "5-8 reads", "0.00"). The one pair above 0.3 (lead-scoring vs demo-routing, lexical similarity 0.47) was dropped because its numbers differ.
3. **Raw lexical Jaccard.** Pairwise similarity ranges from 0.07 to 0.47, median 0.11. The copies tell one lesson in the vocabulary of six different task families. The tokenizer is also inconsistent: `score` stems to `score` but `scored` to `scor`.

**What the fix changes** (`hygiene.py:366` `claim_signature`, `hygiene.py:432` `write_duplicates`, `consolidate.py:56/95` `method="signature"`):
- Fact and rule are compared as one class.
- Numbers are set apart as values. They block an automatic merge but not detection.
- Identifiers are removed, camelCase is split, and stems are made consistent (`canon`, `hygiene.py:351`).
- Generic read, write and outcome verbs are each folded into one concept; negation is kept as a token.

**What it shows on A (Verified):**
- Signature similarity for the 7 copies is still only 0.08–0.41 (median 0.15). The shared core is 3 folded concepts (`@outcome @read @write`) out of 11–19 signature tokens.
- Elsewhere in A, at 0.3, the signature finder groups two genuine duplicate pairs that the lexical finder misses at every threshold:
  - "Gmail labels list is empty" (0.37);
  - "SOQL result size varies with the WHERE, not the action" (0.44).
- Neither pair reaches the write-time candidate threshold of 0.5.

**Conclusion (Inferred).** No lexical normalisation tells "lead scoring" from "NDA batch" as instance nouns around a shared rule without knowing the environment. A skeleton match on the folded concepts would have caught the 7, but I did not ship one. It would have been designed after seeing these 7 entries, and in A it would mostly match one lesson. Instead:
- `write_duplicates` has an optional **semantic tier**: the `dedup_embed_weight` config key (default 0) and the repository's `embedder=`. Similarity becomes (1−w)·Jaccard + w·cosine.
- It is tested with a stand-in embedder (`test_optional_embedding_tier_sees_paraphrases`).
- It is **not measured on A**: no semantic model is available at $0, and `HashingEmbedder` has no semantics.
- In the replay the 7 copies are removed by R2.4 and R2.2 instead (section 5).

## 3. Design (thresholds fixed before the replay was run)

**Policy config.** `POLICY_DEFAULTS` is at `hygiene.py:44` and `WritePolicy` at `hygiene.py:75`. Defaults:

| key | default |
|---|---|
| `min_support_episodes` | 2 |
| `max_unresolved_contradictions` | 0 |
| `dedup_merge_threshold` | 0.75 (the contract's existing near-duplicate default) |
| `dedup_candidate_threshold` | 0.5 |
| `dedup_embed_weight` | 0 |
| `full_score` | 1.0 |

These are read from `repo.json`. Existing repositories need no migration, and their `repo.json` bytes do not change.

**Where it is enforced.** Every learner write goes through `Writer.commit` (`learner/tools.py:146`). Inside the transaction it calls `write_refusal` (`tools.py:264`), and a refusal rolls the write back. This covers every `kn_*` write tool and `procedure_tools.kn_write_procedure`. In the knowledge layer itself the policy is opt-in: `repo.json "write_policy": "enforce"` makes `Transaction.validate` check it (`repository.py:358` → `hygiene.policy_errors`, `hygiene.py:522`). The default is off, so the 96 existing tests, which promote on one evidence item, still pass.

**R2.2 identifiers.**
- `identifier_tokens` (`hygiene.py:121/132`) finds:
  - evidence ids, episode or record counters, hashes, UUIDs, tickets, long digit runs and mixed letter/digit record ids;
  - the repository's own episode ids, passed as `known`.
- `check_claim` (`tools.py:236`) runs it on the brief unless the entry is episode-scoped.

**R2.2 duplicates, and what "through the docket" means here.**
- `kn_add` (`tools.py:393`):
  - best candidate ≥ 0.75 with the same values → `merge_duplicate` (`consolidate.py:402`). The copy is added, absorbed and retired with `superseded_by`; the target gets `links.merged_from` and `meta.merged_writes`, and git keeps both.
  - candidate ≥ 0.5, or same claim with different values → `[duplicate]` refusal naming the candidates and what to do: `kn_confirm`, `same_as=`, `distinct_from=` or `kn_supersede`.
- The same check runs on procedures inside `write_refusal`.
- **Deviation:** probable duplicates are not queued as docket questions. Docket questions are served to the executor, and in A questions were already noise (5 of 30 graded entries). The docket is used instead for:
  - contradictions (`contradiction_question`, `docket.py:405`);
  - questions from part-scored episodes;
  - learner questions, which now use `overflow="merge"`. A full docket merges or defers a question instead of refusing it, and a priority above 1 is read as a 0–10 or 0–100 scale.

**R2.3 evidence by episode.**
- `EpisodeIndex` (`hygiene.py:190`) maps `<env>:<episode>[:<step>|:feedback]` or an episode entry id to its episode, with the logged score.
- `promotion_check` (`hygiene.py:280`): ≥ 2 distinct episodes and 0 unresolved contradictions.
- `kn_confirm promote=true` is soft (`_request_promotion`, `tools.py:318`). The evidence is recorded and the request stays pending in `meta.promotion`. A later write that meets the policy applies it (`_apply_pending`, `tools.py:336`).
- `kn_contradict` (`tools.py:509`) always demotes a confirmed entry, so two contradictory confirmed entries never coexist. It also opens or updates one question that lists the supporting and contradicting evidence (`meta.contradiction`).
- `kn_record_contradiction` demotes confirmed sides as well.
- Widening (`widens` and `widening_check`, `hygiene.py:299/319`) compares the new scope with the session scope for a new entry, or with the old scope for a new version or an edit.

**R2.4 outcome gate.**
- `outcome_claim` (`hygiene.py:471`) counts a write as an outcome claim if:
  - its kind is `example`;
  - its claim text contains grading words (score, grade, reward, rubric, assertion, evaluator, judge);
  - its text contains procedure words; or
  - it has ≥ 3 `->` steps.
- `outcome_gate` (`hygiene.py:491`) passes if every cited episode is full-score, or if one full-score and one lower-score episode on overlapping scopes are cited.
- It is applied by `kn_add`, `kn_supersede`, `kn_confirm` (on the union of old and new evidence) and procedure writes.
- Observations (plain facts) may cite any episode.

## 4. Changes

All files are under `swm/src/swm2/`.

| file | change |
|---|---|
| `knowledge/hygiene.py` (new, 545 lines) | everything listed in section 3 |
| `knowledge/consolidate.py` | `method="signature"` on `similar_pairs`, `find_near_duplicates` and `find_value_conflicts`; `merge_duplicate` |
| `knowledge/docket.py` | `contradiction_question` |
| `knowledge/repository.py` | opt-in hook in `validate` |
| `knowledge/__init__.py` | exports |
| `knowledge/CONTRACT.md` | new section "Round 2: write hygiene and evidence policy" |
| `learner/tools.py` | `Writer` / `WritePolicyError` / `check_claim` / `write_refusal`; `kn_add` gains `same_as`, `distinct_from` and `episode_scoped`; `kn_supersede` gains `episode_scoped`; the soft promotion and contradiction-question behaviour described in section 3; `ids_of` now also accepts tuples and sets (a bug that a test caught) |

Tests:
- `knowledge/tests/test_kn_hygiene.py`: 16 tests.
- `swm/tests/swm2/test_learner_write_policy.py`: 11 tests, including `test_procedure_writes_go_through_the_same_policy` and `test_public_helper_names_and_aliases`.

Each rule is shown both refusing and accepting, using fake LLMs and real repositories in tmp dirs. The content is generic shop/refunds, with nothing AB-specific.

Replay script: `swm/archaeology/raw/P2_round2_knowledge/replay_A.py`. Output: `raw/P2_round2_knowledge/replay_A.json`.

## 5. A replay (diagnostic, not an acceptance result; Verified)

**Method.** The script clones A's knowledge repo into a temp dir; the results directory is never opened in place. Then, per episode:
1. It puts the L0 commit's episode and question files.
2. It re-issues that episode's L2 write calls from `learner_calls.jsonl` through the new tools: 6-commit cap, original arguments, and an id map from original to replay entries.

Other choices:
- L3 is skipped; in A it only regenerated briefings.
- The 12 calls that the original 12-call budget refused never ran, so they are not re-issued.

**Caveat (counterfactual).** A live learner would react to each refusal; here a refused write simply does not happen. Later calls that name a refused entry are counted as cascades.

| tool (original count) | replay outcome |
|---|---|
| `kn_add` (90 ok) | **61 written, 20 refused by the outcome gate, 9 refused for identifiers, 0 merged, 0 refused as duplicate, 0 refused for scope** |
| `kn_add` (20 failed originally) | 12 invalid kind, 1 unknown evidence (both fail the same way as originally), 7 budget (not re-issued) |
| `kn_confirm` (8 ok) | 3 promoted, 1 already confirmed (an episode entry), 1 evidence only, **3 cascades** (their entries were refused) |
| `kn_contradict` (2 ok) | 2, each opening one question linked to both sides |
| `kn_supersede` (2) | 2 ok |
| `kn_open_question` (3 ok, 7 failed) | 3 ok. Of the 5 that failed on priority > 1 or a full docket: 3 now open (2 open, 1 deferred) and 2 merge into the same question asked earlier. The other 2 failed on the budget. |

**Refusals.**
- The 9 identifier refusals name 7 episode references (`ep0009`, `ep0005`/`ep0021`, `ep0025`, `ep0030`, `ep0036`, `ep0037`, `ep0040`), 1 record id (`006xx000004ABC0`) and 1 fixture code (`ALPHA-420`).
- The 20 outcome refusals come from episodes scored 0.0 (14) or part-scored (6: 0.83, 0.75, 0.67 ×2, 0.57, 0.5). By kind: 9 examples, 6 rules, 4 facts, 1 mechanism.

**Promotions (R2.3).**
- In the original run, 5 claim entries were confirmed. Each had ≥ 2 distinct episodes when it was promoted, so R2.3 alone would have allowed all 5.
- With R2.4 as well, 3 are promoted: `f-post-salesforce-sobjects-note…`, `f-gmail-may-be-entirely-unconnected…` and `r-gmail-outbound…`. The two "what is graded" rules (`r-rule-read-policy…`, `r-lead-scoring…`) cite only 0.00 episodes and are never written.
- At the end, no other entry has the 2 episodes it would need.

**Correction to ARCHITECTURE_V2's "a rule confirmed on 9 steps of 1 episode" (Verified).** At the repo head, `f-post-salesforce-sobjects-note-returns-id` has 7 ep0009 items and 2 ep0018 items, and it was promoted in the ep0018 confirm (commit `c2586ed`, t=17). So it had 2 episodes when it was confirmed.

**The 7 copies.** All are refused, none merged:
- R2.4 (each cites only its own 0.00 episode): `r-rule-read-policy`, `r-lead-scoring`, `r-nda-batch`, `r-0-00-pattern`;
- R2.2 (episode numbers in the brief): `r-health-check-family`, `f-explicit-read-budget`, `r-demo-routing`;
- write-time duplicate candidates among them: none at ≥ 0.5 (best 0.41).

**Cross-check with the diagnosis grades** (25 graded non-question entries in `entry_grades.json`). The replay refuses 11 of them:
- 2 of the 3 wrong entries: `r-proposal-approach…` (from 0.75) and `x-void-then-resend…` (from 0.83);
- 2 unverified entries, including the "worked procedure" from a 0.00 episode;
- 7 correct entries (2 of them trivial, 1 vague).

The third wrong entry is an observation. It is written, then contradicted and superseded, the same as in A.

**Docket (L0 replay).** 10 L0 auto-questions were deferred for the 24-question cap, because the docket is fuller once the learner's questions succeed. 6 L0 edits to questions were skipped because the replay had already changed those questions.

## 6. What the replay shows the rules get wrong (Verified examples; not tuned)

- **The outcome detector misreads domain vocabulary.** 3 of the 13 non-example entries that the gate blocks are facts about the task's own scoring data: a "Deal Risk Scoring" sheet, a webinar scoring rubric, and a search note that mentions a rubric. The words "scoring" and "rubric" are read as a grading claim.
- **A constant per-env scope makes two rules vacuous.** Every A entry is born at `ab/sales`: 82 explicit and 28 by default. Widening therefore never fires (0 scope refusals), and any full-score plus any lower-score AB episode counts as a "same scope" contrast.
- **The identifier detector has low recall against the diagnosis's figure.** It flags 9 of 90 briefs (10%); the diagnosis reported 55% "concrete record ids", but its method is not in its raw files. Fixture names such as `ss_risk_scoring`, `C_SALES_OPS` and `msg_stakeholder_old` look like field names (`user_email`) unless you know the environment.

## 7. Open items

These are for the integration team; I did not edit their files.

1. **Environment scopes.** Envs should give task-family scopes (e.g. `<env>/<domain>/<family>`) so that widening and "same-scope contrast" mean something.
2. **Episode-scoped entries are still served everywhere.** The runtime should pass the episode in the retrieval `context`. Without it, `situation_match` (`schema.py:213`) returns True for every context.
3. **L3 deduplication.** L3 (`levels.py:527`) should call `find_near_duplicates(..., method="signature")`.
4. **L2 prompt.** `L2_INSTRUCTIONS` should name the refusal tags and `same_as`, `distinct_from` and `episode_scoped`. The tool descriptions already explain them.
5. **`procedure_tools`** could expose `distinct_from` and `episode_scoped`. Today an over-similar procedure can only be confirmed, not declared distinct.
6. **`kn_supersede` of a contradicted entry** leaves its contradiction question about the retired version (seen at ep0007). The question should move to the new version or close.
7. **Identifier recall.** Harvest identifiers generically from the episode's logged observations (values of id fields) and pass them as `known`. Not done; it needs world-model store access in the tools.
8. **Semantic duplicates.** Plug a real embedder into `Repository(embedder=)` with `dedup_embed_weight` > 0. This costs money, and its threshold must be set on non-held-out dev data, not on this replay.
9. **Schema.** No change needed: episode scoping uses `Scope.where`, and contradiction and promotion state live in `meta`.
