# P2 round 3: Team MAP, the "map of the software" store (`swm2/map/`)

Brief: `archaeology/P2_BRIEF_port_first.md`, §0 and the "Team MAP" section. Everything in this round ran on fakes
and on traces already on disk, so the cost was **$0** and no paid call was made. No reserved task was opened, and no
AutomationBench task file was read. Nothing was committed; the lead commits.

## 1. What was built

`swm2/map/` builds, for each app (service), an explicit and compact map from the agent's own dev observations.

Update after review (three $0 quality fixes asked by the lead, in Team MAP files only; §5 and §7 are refreshed):
* bounded maps now keep their **most frequent** keys, ties broken by the smaller key (was: smallest keys);
* an `other_route` fix counts only on the **same API**, or when the error text **names** the follow-up's resource or
  fields; the Drive 401 → Calendar pair is gone;
* calls to hosts that AutomationBench does not document (such as `example`) are **left out** and counted as
  `refused_hosts`.

* **L0 (deterministic, no LLM, every action).** `l0.MapBuilder` folds `swm2.skills.capture.Trace`s into one payload
  per service. Each payload holds:
  * routes, keyed by the world model's action key (`ab_action_key`, so `{id}` segments are normalised). Each route
    records how many calls, ok calls and errors it had, the episodes it came from, and up to 12 evidence refs;
  * argument schemas, built from **successful** calls only: field path → types, string format and presence. A field
    present in every ok call (with at least 2 ok calls) is marked required (`!`). A MIME `raw` body is read as headers.
    Path segments that always hold the same word, such as `users/me`, are kept as literals;
  * response shape: top-level keys, keys of list items, identifier formats reduced to shapes (e.g. `msg_a_N`,
    `uuid`, `hex(24)`), and pagination markers (`nextPageToken`, `has_more`, `response_metadata.next_cursor`, …);
  * error → fix pairs:
    * the main kind (`same_route`) is an error observation followed by a successful call on the same route, stored
      with the argument diff (fields added, removed or changed, plus type changes, or `same_args`);
    * a weaker kind (`other_route`) is a success with the same method on another route within 3 agent steps. It
      counts only if the follow-up is on the same API (`l0.api_of`: the service, except that on
      `www.googleapis.com`, which serves several apps, the first route segment names the app, so Drive and Calendar
      are different APIs), or if the error text names the follow-up's resource (the last non-id route segment) or one
      of its top-level argument fields (`l0.names_followup`: whole words of at least 4 characters, case-sensitive, so
      the English word "account" does not match Salesforce's `Account`). Otherwise the agent just moved on, and no
      fix is recorded;
    * error templates are masked (ids, emails and quoted values are replaced), and each records how often it was
      later fixed;
  * dependency edges, found with `swm2.skills.discovery`. `request_values` and `backward_slice` (built on
    `trace_origin`) give origins such as "the value at `body.channel` of `POST api/chat.postMessage` came from
    `.channels[].id` of `GET api/conversations.list`". An edge is stored under the service where the value was used.
    Edges can be read→write (153), read→read and cross-service (123);
  * counts and evidence refs (`<run label>/<episode id>`), with the episodes and scopes each service was seen in.
  * **Bounds.** While folding, every counter keeps all its keys (a safety bound of 2000 keys per counter, `HARD_KEYS`,
    keeps the smallest keys beyond that and was never reached). `payloads()` then bounds each map to `VIEW_CAPS` by
    keeping the **most frequent** keys, ties broken by the smaller key (`l0.top_keys`): argument fields and response
    keys 60 per route, errors 12 per route, list-item keys 30, id paths 12, id shapes 4, formats 6, types 8, paging
    markers 8, edges 300 and error→fix 200 per service. The result depends only on the counts, not on the order of
    the traces.
  * **Known hosts only (AutomationBench).** `MapBuilder.for_ab` maps only the 37 service labels of the hosts named in
    AB's API documentation (`l0.AB_SERVICES`, from `automationbench/tools/api/schemas/*.jsonc`, which is what the
    agent's own `api_search` tool serves; host names only, no task file). A call to any other host is left out: no
    route, no error, no fix and no edge source. It is counted in `BuildStats.refused_hosts` and, in the replay, as
    `inputs.refused_hosts` (counts only, because an invented host name could carry task words).
* **L3 (optional, behind a flag, uses the builder LLM).** `semantic.MapConsolidator` writes one short prose summary
  per service (pitfalls, required ordering) using the ported SkillWeaver semantic-update prompt.
  * Every call goes through `swm2.skills.synthesis.call_logged`, which writes a hash-chained `LLMCallLog` record with
    a nonce and origin.
  * Output is checked: no identifiers, emails, code or over-long text, and no forbidden strings. If the output fails
    the checks, the previous summary is kept.
  * Calls are capped per run.
  * A live model is refused unless `allow_live=True`. This round used only `ScriptedMapSummarizer`, a fake.
  * A service whose L0 has not changed (`l0_digest`) is not re-summarised.
* **Storage.** `store.MapStore` stores the map in the git-versioned knowledge repository through `swm2.knowledge`'s
  writer (`Repository.transaction`). There is no new database.
  * There is one entry per service: `id = map-<env>-<service>`, `kind = mechanism`, `owner = "map"` and
    `payload_type = "swm2.map.service/1"`.
  * The payload is the JSON map (`entries/mechanism/<id>.payload.json`). The body is the rendered markdown
    (`<id>.md`).
  * `scope.paths` holds the scopes it was seen in; `derived_from` holds the episodes.
  * Every rebuild or update is one commit, so `view_at`, `restore` and `content_digest` all apply.
  * `MapStore.export_files` writes the `map/<service>.json` and `map/<service>.md` files that the brief suggests.
* **Use.** `plugin.MapPlugin` (a `swm2.runtime.plugins.BasePlugin`) adds one bounded **map card** to the briefing.
  * The default cap is 600 tokens (`approx_tokens`), and `render_card` asserts that the cap holds.
  * It covers the services seen in the task's scope (`scope_relation` exact, general or specific). These are ranked
    by BM25 against the instruction and then by episode count, up to 4 services.
  * If no service was seen in the scope, BM25 retrieval over the service cards decides which services to show.
  * Lines are added round-robin across the chosen services in the order header, write route, read route, fix, flow,
    error. Whatever does not fit is counted in a `(+N more map lines not shown)` footer.
  * `brief()` fills a trace with the mode, services, scores, tokens, sha256 of the card and map head.
* **Wiring.** `swm2.core.system` is additive, and every new flag is **off by default**:
  * `SWMConfig.map_learn`, `map_plugin`, `map_tokens=600`, `map_l3` and `map_l3_live`;
  * L0 runs after each learning episode (`SWMv2.map_update`), with one commit plus a journal line `map_l0`;
  * L3 runs inside `consolidate()` when `map_l3` is set (`map_consolidate`), with usage booked as `learner_L3`, calls
    logged in `<root>/map_llm_calls.jsonl`, and a journal line `map_l3`;
  * the plugin is added after `KnowledgePlugin` when `map_plugin` is set;
  * the map head is checkpointed in `state.json` (`map_head`) and restored on resume like the knowledge repository.
  * The map can be switched per condition through the config, or used directly with `map_plugin_for(...)` in any
    runtime plugin list.

### Storage decision: a separate knowledge repository at `<swm root>/map`

The map uses the same writer, entry schema, versioning and scoping as the main knowledge repository, but it lives in
its **own** repository, created with `write_policy="off"`. If its entries were in the main repository, they would
enter:
* the knowledge catalog and `KnowledgePlugin`'s briefing (double-counted against `briefing_tokens`);
* the `wm` pull tool;
* the L2 learner's `kn_search`, which would change the learner's inputs in conditions that do not ask for the map.

Keeping it separate means the existing conditions are bit-for-bit unchanged when the map flags are off. A
single-repository layout would need a filter on `owner == "map"` in serving and in the learner tools. Those files are
not mine, so I left that as an open question (§7).

## 2. Files

New (Team MAP):

| file | lines | what |
|---|---|---|
| `swm/src/swm2/map/__init__.py` | 33 | exports |
| `swm/src/swm2/map/l0.py` | 936 | L0 builder: value reduction (`type_name`, `value_format`, `id_shape`), `mask_error`, `arg_diff`, bounds (`top_keys`, `bound_payload`), `api_of`, `names_followup`, `AB_SERVICES`, `MapBuilder`, `map_size` |
| `swm/src/swm2/map/traces.py` | 66 | episode file → `Trace` (development tasks only; feedback never read) |
| `swm/src/swm2/map/render.py` | 283 | `render_card` (token-capped card), `render_markdown` (entry body) |
| `swm/src/swm2/map/store.py` | 177 | `MapStore` (knowledge-repo storage), `update_from_traces` |
| `swm/src/swm2/map/semantic.py` | 211 | L3: ported SkillWeaver prompt, `MapConsolidator`, `check_summary`, `ScriptedMapSummarizer` fake |
| `swm/src/swm2/map/plugin.py` | 132 | `MapPlugin`, `select_services`, `map_card`, `map_plugin_for` |
| `swm/src/swm2/map/replay.py` | 202 | `python -m swm2.map.replay`: offline replay of the live A/E dev traces |
| `swm/src/swm2/map/NOTICE` | 45 | SkillWeaver MIT attribution (repo, commit, paths, licence text) and internal reuse |
| `swm/tests/swm2/map/test_swm2_map.py` | 476 | 25 tests (§4) |
| `swm/tests/swm2/map/conftest.py` | 6 | adds `src` to `sys.path`, as `tests/swm2/core/conftest.py` does |
| `swm/archaeology/raw/P2_map/` | — | replay output: `replay_stats.json`, `cards/example_{1,2}.txt`, `map/<service>.{json,md}` |
| `swm/archaeology/P2_round3_map.md` | — | this report |

Changed: `swm/src/swm2/core/system.py` (+70/−1, additive; §1 "Wiring"). This file is not owned by another team. I
did not edit any skills-team file (`swm2/skills/{admission,contract,plugin,readback}.py` and their tests) or any
integration-team file (`experiments/p2/{round2*,r2_*,a_task_ablation*}`). The other modified files in `git status`
(`skills/contract.py`, `neo_ab/*`, `results/...`) belong to other teams' work running in parallel and were not touched
by me.

## 3. Ported, reused, new

**Ported (MIT)** from SkillWeaver, OSU-NLP, https://github.com/OSU-NLP-Group/SkillWeaver, commit `f2a63d6`. This is
recorded in `swm2/map/NOTICE` and in the header of `semantic.py`.
* `skillweaver/templates/kb_semantic_update.md` → `semantic.SEMANTIC_UPDATE_TEMPLATE`.
  * Kept: the feature-centric knowledge base, the current document passed in, "reason about what you have observed",
    returning the **whole** updated document, "Make sure to not leave out things that previously existed in the
    knowledge base", Markdown, and "Do not include any Python code in your knowledge base!".
  * Adapted:
    * "website" became "the <service> API of a software environment";
    * the `{task}` and `{actions}` slots were replaced by one `{observations}` slot holding the service's L0 map as
      text, so no task text reaches the prompt;
    * sentences were added asking for pitfalls and ordering, forbidding record values, and setting a word cap.
* The semantic part of `skillweaver/knowledge_base/knowledge_base.py`. In SkillWeaver this is one free-text
  `semantic_knowledge` document, kept beside the procedural knowledge, passed back in on every update, and saved and
  loaded with it. Here it is `payload["l3"]["text"]` of each service entry, versioned by the knowledge repository.
* Note: at `f2a63d6` the template ships but `KnowledgeBase.update` no longer calls it
  (`semantic_update_diagnostics = None`). The port restores the update the way the template describes it.

**Reused unchanged from this repository:**
* `swm2.skills.discovery`: `request_values`, `backward_slice` / `trace_origin`, `leaves` (dependency edges);
* `swm2.envs.ab`: `ab_action_key`, `normalise_route`, `split_url`, `ab_is_read`, `dev_task_names` / `is_dev`,
  `ReservedTaskError`;
* `swm2.skills.capture`: `Trace` / `TraceStep` / `from_episode`;
* `swm2.skills.synthesis.call_logged` and `swm2.skills.llmlog` (`LLMCallLog`, `origin_of`);
* `swm2.skills.ab.parse_mime`;
* `swm2.knowledge`: `Repository`, `Entry`, `Scope`, `scope_relation`, `BM25Index`, `approx_tokens`,
  `identifier_tokens`;
* `swm2.runtime.plugins.BasePlugin`.

**New glue:**
* the per-service map schema and the L0 fold: value reduction, error masking, argument diff, required-ness, MIME
  headers, path literals, pagination markers, error→fix pairing (with the same-API / named-follow-up rule), the edge
  store, bounded maps that keep their most frequent keys, and the AB known-host filter;
* card and markdown rendering under a hard token cap;
* scope and retrieval selection;
* the map store on top of the knowledge writer;
* the L3 runner with its output checks and $0 guard;
* the system wiring and checkpointing;
* the offline replay.

## 4. Tests

* `swm/tests/swm2/map`: **25 passed** in the AB venv and **25 passed** in the swm venv, about 2 s. The tests are:
  * the brief's six:
    * `test_fake_stream_builds_expected_map`
    * `test_error_fix_detected`: same_route with added `body.channel`/`body.mention` and changed `body.text`; also
      other_route `objects/Leadz` → `objects/Leads`
    * `test_dependency_edges_found`: `conversations.list .channels[].id` → `chat.postMessage @body.channel`;
      `contacts .results[].id` → `contacts/{id} @path.p0`; a cross-service `.results[].email` → `@body.mention`
    * `test_card_respects_token_cap`: parametrised over 600, 250, 120, 60 and 10 tokens
    * `test_plugin_off_by_default_and_switchable`
    * `test_rebuild_is_deterministic`: same order and reversed order give identical payloads, the same
      `content_digest` and the same card; it also checks that observing an episode twice changes nothing
  * plus:
    * value reduction and masking;
    * no task text, values or outcome in the map (changing the outcome does not change the map);
    * episode-file traces drop feedback;
    * the reserved-task guard;
    * an AST scan that the package imports no grader or hidden state;
    * scope and retrieval selection;
    * the plugin brief and its trace;
    * store round-trip, versioning and scoping;
    * bounded maps keep the most frequent keys (ties: the smaller key), in any input order; a payload is bounded on
      the way out while the builder keeps every count;
    * an `other_route` fix needs the same API or a named follow-up: a Drive 401 followed by a Calendar call gives no
      fix; an error that names `events` does; "account" in prose does not name Salesforce's `Account`;
    * calls to unknown hosts are refused, counted, and never used as an edge source;
    * the L3 port and its logging, including refusing a leaky summary and skipping an unchanged service;
    * a live model is refused without `allow_live`;
    * `SWMv2` on the toy env learns, serves and checkpoints the map (`map_learn`, `map_plugin`, `map_l3`) and resumes
      to the checkpointed head;
    * a replay smoke test on 8 live A traces.
* Full AB-venv suite (`PYTHONPATH=swm/src …/automationbench/bin/python -m pytest -q swm/tests/swm2`, run from
  `/home/user/agentrs`): **297 passed, 4 skipped, 0 failed** in 323 s, after the three fixes (the previous baseline was
  246 passed and 4 skipped; the 25 map tests are new, and the rest of the increase comes from other teams' tests
  added in parallel; the run before the fixes gave 269 passed, 4 skipped). Also run: `swm/src/swm2/knowledge/tests` in the swm venv, 112 passed.

## 5. Replay of the live A/E dev traces (offline, $0)

Command: `PYTHONPATH=swm/src /home/user/swm_ext/venvs/swm/bin/python -m swm2.map.replay` (about 11 s). The output is in
`swm/archaeology/raw/P2_map/`.

**Inputs.** 112 episode files: A `ab_live/system` (52), E `system_on` (30) and E `system_off` (30), all from
`results/p2_dev/acceptance/`.
* 112 were loaded; 0 were refused as non-dev. Every ref was checked with `is_dev` before its transitions were read.
* 3306 transitions; 2417 were application calls that went into the map.
* `refused_hosts`: 1 call to 1 service label that AB does not document (the `*.example.com` host seen before as the
  pseudo-service `example`) was left out.
* Fields read: `ref`, `scope`, `instruction`, `transitions`. Feedback and outcome were never read.

**Size of the map (all 112 episodes):**

| services | routes (write/read) | calls | arg fields | response keys | id formats | paging markers | error templates | error→fix (same route) | edges (read→write, cross-service) | payload JSON | rendered markdown |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 11 | 93 (36/57) | 2417 | 309 | 409 | 143 | 31 | 30 | 18 (10) | 258 (153, 123) | 235 kB | about 13.3k tokens |

Per service:

| service | episodes | routes | write routes | calls | arg fields | error templates | error→fix | edges | read→write | md tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| gmail | 103 | 18 | 6 | 931 | 46 | 5 | 2 | 50 | 30 | 2611 |
| salesforce | 105 | 22 | 13 | 635 | 94 | 8 | 7 | 94 | 80 | 3826 |
| zoom | 26 | 7 | 2 | 177 | 25 | 1 | 0 | 15 | 8 | 1001 |
| slack | 51 | 13 | 4 | 167 | 27 | 6 | 3 | 15 | 1 | 1246 |
| sheets | 64 | 5 | 2 | 152 | 18 | 5 | 4 | 22 | 12 | 1106 |
| googleapis | 81 | 4 | 1 | 111 | 18 | 2 | 0 | 5 | 3 | 497 |
| linkedin | 21 | 9 | 2 | 107 | 23 | 1 | 1 | 27 | 3 | 1175 |
| calendly | 12 | 6 | 2 | 84 | 26 | 1 | 1 | 14 | 6 | 527 |
| docusign | 11 | 6 | 2 | 44 | 24 | 0 | 0 | 15 | 9 | 990 |
| openai | 5 | 2 | 2 | 7 | 8 | 0 | 0 | 1 | 1 | 227 |
| zendesk | 2 | 1 | 0 | 2 | 0 | 1 | 0 | 0 | 0 | 132 |

What the three fixes changed: `example` is gone (refused host); googleapis lost its only fix (the Drive 401 →
Calendar pair), so error→fix went from 19 to 18 (10 same-route, 8 other-route, all on the same API); with frequency
bounds the cards show the most common keys (e.g. Salesforce query results now list `Id, Name, Description,
AccountId` instead of the alphabetically first keys). The payload caps cut keys in only 29 maps on this data: id
shapes 25 maps (142 keys cut), list-item keys 2 maps (124 keys, wide Salesforce records), formats 1 map (9 keys), id
paths 1 map (2 keys).

**Cards (cap 600):**
* With the scope known (each of the 112 episodes' own scope and instruction): all 112 used scope mode and showed 4
  services. Tokens were min 581, median 591, max 600. Without the cap the same selection would be a median of 5993
  tokens, so the cap keeps about 10% of the uncapped text.
* With the scope unknown (retrieval mode, scope `ab/unseen_scope`): a mean of 3.6 services and a median of 590 tokens.
  Some instructions match no service, which gives no card (min 0).

**Does the A map cover E?** The map was built from A only (52 episodes) and checked against the 60 E episodes:
* 98.4% of E's application calls (1281/1302) hit a route that is already in the A map;
* of 60 E error calls, 45 had a matching masked error template in the A map and 9 had a known fix;
* every E service is in the A map (the one wrong-host call is now refused rather than mapped).

**Determinism:**
* Two independent builds give equal payloads and the same knowledge-repo `content_digest` (`6fec5b0a…`).
* A build over the reversed episode order also gives equal payloads and the same digest: the frequency bounds are
  applied to full counts when the payload is produced, so they do not depend on order.

**Leak checks (in `replay_stats.json`):**
* 0 of the 1905 distinct instruction 5-gram shingles appear in the stored markdown, the JSON, the 112 scope cards or
  the 112 retrieval cards.
* 0 value-like tokens (emails, UUIDs, hex ids, digit runs of 5 or more, digit+`_` ids) appear in the markdown or the
  cards.

### Example card 1: scope `ab/sales`, no instruction (services ranked by episodes), 591 tokens

```
=== Map of the software (from earlier episodes' own observations; may be incomplete) ===
Routes are METHOD path on the host shown; field! = present in every successful call; flow = where a value came from.
[salesforce] host yourinstance.salesforce.com; 22 routes; seen in 105 episodes
  PATCH services/data/v61.0/sobjects/Opportunity/{id} body(Description, StageName, NextStep, Amount:int, CloseDate:date) -> {} (19 ep)
  GET services/data/v61.0/query params(q!) -> {count, done, records[]{Id,Name,Description,AccountId}, results[]{Id,Name,Description,AccountId}, totalSize} page:done,totalSize (105 ep, 6/400 calls failed)
  fix: GET data/v61.0/query "404 Unknown API URL: <id>" -> retried unchanged (1x)
[gmail] host gmail.googleapis.com; 18 routes; seen in 103 episodes
  POST gmail/v1/users/me/messages/send body(raw!:base64-mime[body,subject,to,from,content-type,mime-version]) -> {id, labelIds, threadId} (26 ep, 3/36 calls failed)
  GET gmail/v1/users/me/messages params(maxResults:int, q, labelIds[], labelIds, includeSpamTrash:bool) -> {messages[]{id,threadId}, resultSizeEstimate} page:resultSizeEstimate (96 ep, 20/232 calls failed)
  fix: POST me/messages/send "422 Invalid field value: subject: Input should be a valid string" -> changed body.raw, body.raw#mime.body, body.raw#mime.subject (2x)
[googleapis] host www.googleapis.com; 4 routes; seen in 81 episodes
  POST calendar/v3/calendars/primary/events body(conferencing:bool, description, location, summary, end.dateTime:datetime) -> {event, success} (1 ep)
  GET drive/v3/files params(pageSize:int, q, orderBy, fields) -> {files[]{alternateLink,id,kind,mimeType}, incompleteSearch, kind} (73 ep, 17/87 calls failed)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> POST calendars/primary/events @body.attendees[].displayName (1 ep)
[sheets] host sheets.googleapis.com; 5 routes; seen in 64 episodes
  PUT v4/spreadsheets/{id}/values/{id} body(majorDimension!, range!:id, values[][]!:date) params(valueInputOption!) -> {spreadsheetId, updatedCells, updatedColumns, updatedData, updatedRange, updatedRows} (3 ep)
  GET v4/spreadsheets/{id} params(includeGridData:bool) -> {properties, sheets[]{properties}, spreadsheetId, spreadsheetUrl} (52 ep, 8/61 calls failed)
  fix: GET v4/spreadsheets/{id} "Spreadsheet with id '<value>' not found" -> changed path.p0 (2x)
(+226 more map lines not shown)
```

### Example card 2: services `slack` and `sheets`, no instruction, 592 tokens

```
=== Map of the software (from earlier episodes' own observations; may be incomplete) ===
Routes are METHOD path on the host shown; field! = present in every successful call; flow = where a value came from.
[slack] host slack.com; 13 routes; seen in 51 episodes
  POST api/chat.postMessage body(channel!, text!, mrkdwn:bool) -> {channel, message, ok, ts} (20 ep, 3/23 calls failed)
  GET api/conversations.list params(limit:int, types, exclude_archived:bool, channel:id) -> {channels[]{id,is_archived,is_private,name}, ok, response_metadata} page:response_metadata.next_cursor (49 ep, 6/51 calls failed)
  fix: GET api/conversations.history "Channel '<value>' not found" -> changed params.channel (1x)
  flow: GET api/conversations.list .channels[].id -> POST api/chat.postMessage @body.channel (15 ep)
  error: GET api/conversations.list "401 No slack account is connected to this workspace (no credentials configured for this service)." (6x, never fixed)
  POST api/conversations.create body(name!, is_private:bool) -> {channel, ok} (2 ep)
  GET api/conversations.history params(channel!:id, limit!:int, oldest:numeric-string, latest:numeric-string, inclusive:bool) -> {has_more, messages[]{channel,text,ts,type}, ok, response_metadata} page:has_more,response_metadata.next_cursor (19 ep, 1/49 calls failed)
[sheets] host sheets.googleapis.com; 5 routes; seen in 64 episodes
  PUT v4/spreadsheets/{id}/values/{id} body(majorDimension!, range!:id, values[][]!:date) params(valueInputOption!) -> {spreadsheetId, updatedCells, updatedColumns, updatedData, updatedRange, updatedRows} (3 ep)
  GET v4/spreadsheets/{id} params(includeGridData:bool) -> {properties, sheets[]{properties}, spreadsheetId, spreadsheetUrl} (52 ep, 8/61 calls failed)
  fix: GET v4/spreadsheets/{id} "Spreadsheet with id '<value>' not found" -> changed path.p0 (2x)
  flow: googleapis:GET drive/v3/files .files[].id -> PUT {id}/values/{id} @path.p0 (3 ep)
  error: GET v4/spreadsheets/{id} "401 No <id> account is connected to this workspace (no credentials configured for this service)." (3x, never fixed)
  POST v4/spreadsheets/{id}/values/{id}:append body(values[][]:date) params(insertDataOption, valueInputOption) -> {spreadsheetId, tableRange, updates} (1 ep)
  GET v4/spreadsheets/{id}/values/{id} -> {majorDimension, range, values} (37 ep, 3/51 calls failed)
(+52 more map lines not shown)
```

Card 2 is unchanged by the fixes. Both cards name only apps, hosts, routes and field names. They contain no task
text and no record values (§5 leak checks). In card 1, `.body_plain~` means the value used was found inside the
`body_plain` text field of the earlier read; the value itself is not stored.

## 6. Hooks in other teams' files

None were needed for this round. One optional hook, **not implemented**, for the skills team: admission or contract
code could read a route's required argument fields and known error→fix pairs from
`MapStore(...).payloads(env)[service]["routes"][key]["args"]` and `["error_fix"]`. An example check would be: refuse a
skill that writes `POST api/chat.postMessage` without `body.channel`. This needs a read-only import of
`swm2.map.store` in `swm2/skills/admission.py`, which is their call.

## 7. Open issues

1. **Learner and briefing isolation versus one repository.** The map is in its own repository so that existing
   conditions do not change (§1). If the programme wants it in the main repository, `KnowledgePlugin` serving, the
   `wm` pull tool and `kn_search` need an `owner == "map"` filter first.
2. **There is only one scope in the dev data.** All 112 traces are `ab/sales`, so scope mode always has all 11
   services in scope and ranks them by BM25 over the instruction, then by episode count. Selection across several
   scopes is tested only on the fake stream. In retrieval mode, an instruction with no BM25 match gets no card; a
   fallback could show the top services by episode count.
3. **Edges come from literal value equality only** (via `discovery.backward_slice`, depth 1). A value composed into
   text (for example an email inside a message body) gives no edge. Numbers with fewer than 5 digits are not used as
   edge values, to avoid spurious matches such as `maxResults` against sheet cells.
4. **`other_route` fixes (fixed in the update, one limit left).** They now need the same API or a follow-up named by
   the error text; the Drive 401 → Calendar pair is gone, and so is a Gmail 401 → Salesforce `Account` pair that a
   case-insensitive match would have let in. The 8 that remain are all within one API and are plausible (e.g.
   `sobjects/Account/describe` 404 → `query`). Limit: "names the follow-up" is a word match; a lowercase resource
   such as `events` or `messages` can still be matched by ordinary prose in an error text.
5. **Bounds (fixed in the update, one limit left).** Payload maps now keep the most frequent keys (ties: the smaller
   key), computed from full counts, so a full build is exact and order-independent. Limit: the incremental path
   (`SWMv2.map_update`, a builder seeded from the stored, already bounded payloads) cannot recover counts of keys that
   were cut, so near a cap it can differ from a rebuild from all traces. A rebuild from the episode traces gives the
   exact map. On this data only 29 maps were cut at all (§5), none of them argument fields, response keys, errors,
   edges or fixes.
6. **Observations are taken as stored** in the episode trace (capture's convention), not cut to the executor's
   `obs_limit`. Response keys past the truncation point may enter the map even if the agent never saw them in its
   prompt. They are still agent-environment output, not hidden state.
7. **Unknown hosts (fixed in the update).** Calls to hosts that AB does not document are refused and counted
   (`refused_hosts`: 1 call on the replay data). The list `AB_SERVICES` is static (37 labels from AB's API docs at
   the current checkout); if AB adds an app, the list must be extended, or that app's calls are refused and show up
   in `refused_hosts`. Generic (non-AB) envs have no list and map every service.
8. **Identifiers in snake_case cannot be told apart from enums** (`value_format` needs a digit, `@` or `!` to call a
   value an id). Error masking turns tokens with `_` into `<id>`, so `401 No <id> account` hides a service name such
   as `google_sheets`. This was accepted as the safe side.
9. **L3 has only been exercised with fakes.** The quality of the adapted prompt with a real model, and how often
   `check_summary` refuses real output (identifier-like version strings, for instance), are unknown.
10. **The map is not consumed by skills yet** (§6). `SWMv2.map_update` for envs other than AB uses
    `generic_service_of` and has only been tested on the toy env.

## 8. Cost estimate for a live pilot (none was run)

* **L0 and the card:** no LLM, $0.
* **L3 summaries:** one call per service whose L0 changed, per consolidation. On the replayed map a full pass over 11
  services is about 14.3k prompt tokens (measured with `build_messages`, len/4) plus at most 11 × 220 output tokens.
  Using the price table in `swm/src/swm/llm.py`:
  * ds-flash (the A/E model): about $0.004 off-peak, $0.008 at peak;
  * ds-pro: about $0.014 off-peak, $0.028 at peak;
  * a truncated answer is retried once, which at most doubles these.
* **The card in the executor prompt:** at most 600 extra system-prompt tokens per executor call. At the scale of the
  live A run (52 episodes, 1194 paid calls, $0.55 on ds-flash), this is at most 0.72M extra prompt tokens. That is
  about $0.11 off-peak and $0.21 at peak if no prompt cache hits, and about $0.01 when the stable prefix is cached.
* **Pilot (lead's decision):** the map pilot is folded into the NEO pilot as a test-time variant (knowledge + map
  versus knowledge), instead of a separate E-style pair. For that variant the map is built offline from the dev
  traces ($0) and served with `map_plugin_for(...)` or `SWMConfig(map_plugin=True)`. Its extra cost is only the card
  in the executor prompt: at most 600 prompt tokens per executor call, which is about $0.11 per 1200 ds-flash calls
  off-peak without prompt caching, and about $0.01 with it. L3 is not needed for the variant; if turned on, it adds
  less than $0.01 per consolidation on ds-flash.
