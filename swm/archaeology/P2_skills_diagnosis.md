# P2 skills diagnosis: why the AutomationBench pilot admitted no skills, and a corrected skill pipeline

Team: skill-acquisition diagnosis (Phase II, wave 1). Date: 2026-12-09.
Inputs: `results/ab_pilot_swm_s0/` (git 391ad50), `src/swm/{skills,learner,agent,harness,store}.py`,
`src/swm/adapters/automationbench.py`, `experiments/run_ab.py`, AutomationBench v1.0.6 @ `4a8e106`
(https://github.com/zapier/AutomationBench, MIT), and four upstream skill systems (§3).
Paid inference used: **none** ($0). Each offline replay passes a stub LLM that raises if it is called.
Code outside `archaeology/raw/P2_skills/` and this file was not modified. Nothing was committed.

Evidence labels: **[V]** verified (I ran it; the script and its output are listed), **[S]** source (I read the code;
file:line given), **[C]** claimed (docs or paper), **[I]** inferred (my reasoning; not tested).

This report overlaps with `archaeology/P2_audit.md` §2.C and §4, which found independently that the gate was off and
that `skills.py` is not a sandbox. I confirm both. The new material here is:
- an offline replay of every candidate;
- state-level checks;
- robustness probes;
- an analysis of recurrence in the dev tasks;
- a tested sandbox with a capability broker (§4.3).

---

## 0. Bottom line

1. **No admission gate ran in the pilot** [V][S]. The pilot used condition `swm` (run_ab.py:32, `learner_kwargs {}`),
   so `replay_gate=False` (learner.py:58). `learning_log.jsonl` has no `skill_gate`, `skill_rejected` or
   `skill_deferred` record. So "0 admitted" means this: 6 skills were stored ungated as `candidate` and offered to
   the agent as tools (store.py:180-184; agent.py:117 calls them "tested procedures"). None was ever promoted,
   because promotion needs the skill to be *used inside a later passing learning episode* (learner.py:376-378).
   No learning episode after a skill was written called it, and none was in the same family (§2.5: 0 of the first
   12 stream tasks has an earlier same-family partner).
2. **If the Phase-I gate had been on, it would have admitted 5 of 6** [V] (offline replay with reconstructed
   arguments, `replay_gate.py`). The one rejection, `draft_intercom_auto_responses`, failed with
   `NameError: name 'next' is not defined`. With `next` supplied in-process, that skill reproduces its episode's end
   state exactly, and the analyst-only grader gives it 1.0 [V].
3. **The gate is too weak to be the fix** [V]. It checks only that the skill ran without error and that its set of
   write endpoints is a subset of the episode's. It cannot see:
   - hard-coded literals copied from the source instance (3 of 6 skills);
   - string-built JSON that breaks on a quote or newline in an argument (`file_asana_task`: HTTP 400);
   - request bodies that differ from the episode's (`file_asana_task` omits `tags`);
   - a tool-schema bug that turns `list[str]` into `string`. An agent following that schema sends one Google Ads
     operation per character of the email address (`add_emails_…`, `sync_hubspot_…`);
   - a `bool` typed as `string`, so `"false"` is truthy.
4. **Synthesis lost most of its budget** [V]. 4 of the 7 `learn_skills` calls hit the 8,000-token cap. Three spent
   all 8,000 tokens on reasoning; one was cut off mid-JSON (1,619 content tokens). All four were dropped silently:
   `_call` returns `None` on a parse error and logs nothing (learner.py:471-482), and raw outputs were not kept. The
   rule-consolidation call at episode 10 hit the same cap.
5. **Failure classes across the 6 stored skills and 4 lost calls** [V/S]: 14 distinct defects in 6 classes. The table is
   in §1.6. The two that decided the outcome are adapter wiring (gate off, `replay_args` dropped, schema typing,
   candidates exposed) and validation design (use-based promotion in a 12-task stream with no recurrence; key-level
   equivalence).
6. **AutomationBench suits skill learning at the level of unit effects, not whole tasks** [V; analyst view of the
   87 development tasks of the seed-0 learn split. The 13 tasks reserved since then are excluded]. Unit effects
   recur heavily:
   - "send a Gmail message whose body contains X": 41 of 87 tasks;
   - "Slack message exists": 13;
   - "row exists in a Google Sheet": 12.

   Exact whole-task effect signatures are shared by only 31 of 87 tasks (10 families; the largest, 9 tasks, is plain
   email). For a learner, the world can be reset cheaply and deterministically (modulo ids and timestamps). About
   94.5% of positive assertion instances are on services with 2 or more GET routes. That is an upper bound on what
   the agent's own API can read back: Intercom notes, for example, are not readable despite 3 GET routes. Asana,
   Jira, Twilio and ChatGPT writes, and Google Ads list membership, cannot be read back [V].
7. **A sandbox plus capability broker works here without bubblewrap or Docker** [V] (`capability_broker_poc.py`).
   - Setup: unshare (user, net, pid, mount, uts, ipc), a pivot_root into a tmpfs root holding a read-only `/usr`,
     `env -i`, and prlimit.
   - It runs the unmodified `SkillRuntime`. All 6 pilot skills behave identically to in-process runs: same success
     flag, action sequence and end state. Cost: about 0.07–0.10 s per run.
   - Undeclared endpoints are refused.
   - The P2 audit's validator-passing escape still works inside, but it reaches no repository file, no API key, no
     network and no world model.
   - Fork is not limited (prlimit `--nproc` has no effect in this user namespace).
8. **Design (§4):** an evidence ladder replaces "it ran once":
   - static checks: name resolution, typed signature, effects extracted from the AST and grounded in the
     agent-visible endpoint catalogue, a check for literals copied from observations;
   - L1: replay on the source instance with request equivalence and read-back postconditions;
   - L2: replay on other dev instances where the agent made the same write;
   - L3: use.

   Candidates are never shown to the agent as tools; routing goes skip, then advise, then execute. Repair, retirement
   and drift handling come from CUAWright, SkillWeaver and hermit.
9. **Paid validation is blocked by budget** [V: BUDGET.md, 21:12 row]. DeepSeek reports $1.61 left in the account;
   OpenRouter headroom is about $0.10. The cheapest informative paid step costs ≤ $1: re-synthesise from the 7
   existing successful dev trajectories under the corrected pipeline, then validate offline at $0. A credible
   in-use comparison on held-out tasks needs about $11–13 (§4.7).

---

## 1. Task 1: root causes, candidate by candidate

### 1.1 What the pilot actually ran [V][S]
- `manifest.json`:
  - condition `{"name": "swm", "learner_kwargs": {}}`, exec and learn model `ds-flash`, `max_steps` 40, cap $1.50;
  - 12 learn tasks and 12 test tasks (seed-0 split), checkpoints 0 and 12.
- `run_ab.py:32` defines `"swm": Condition("swm", "swm")`. The gated variant `swm_gated` (`run_ab.py:39`:
  `replay_gate=True, skill_pair_jaccard=0.3`) was never run.
- The skill learner runs only after a successful episode (learner.py:188-189). That happened 7 times, in episodes
  2, 3, 5, 6, 9, 11 and 12.
- Skills were added at episodes 3, 5 and 12, two each (`learning_log.jsonl`, `edits`).
- `active_skills()` returns every non-deprecated skill, candidates included (store.py:180-184), so 2, then 4, then 6
  skills were exposed as `skill__*` tools.
- 0 skill calls in the 12 learning episodes.
- Test episodes run on frozen clones of memory (harness.py:221-232), so test use never updates status. This is by
  design.
- `memory/final/swm.json`: all 6 skills have `status: candidate` and `n_runs: 0`.

### 1.2 The synthesis funnel [V] (`results/cost_ledger.jsonl`, purpose `learn_skills`)

| ep | task (dev) | prompt tok | completion | reasoning | result |
|---|---|---|---|---|---|
| 2 | operations.safety_certification_gap_analysis | 5,617 | 8,000 | 8,000 | empty: budget spent on reasoning |
| 3 | operations.asana_fire_drill | 5,585 | 4,369 | 2,781 | 2 skills |
| 5 | marketing.google_ads_high_intent_list_from_hubspot | 5,482 | 6,364 | 4,275 | 2 skills |
| 6 | operations.hubspot_ticket_escalation | 5,642 | 8,000 | 8,000 | empty |
| 9 | sales.add_contact_to_campaign | 5,636 | 8,000 | 8,000 | empty |
| 11 | marketing.analyst_briefing | 6,424 | 8,000 | 6,381 | 1,619 content tokens, cut off: JSON parse fails and the call is dropped silently |
| 12 | support.intercom_auto_response_drafts | 6,262 | 6,056 | 4,259 | 2 skills |

- Cost: $0.070 for 7 calls, about $0.01 each.
- The successful calls spent 2.8k–4.3k reasoning tokens and 1.6k–2.1k content tokens. The failed ones would
  plausibly need 10–16k [I].
- `consolidate` (episode 10) also used 8,000 of 8,000 tokens on reasoning.
- Whatever the 4 lost calls would have proposed cannot be recovered: there is no cache, no raw output and no
  `finish_reason` in the log. **Classification: learner budget, plus adapter wiring (silent drop).**

### 1.3 How the gate was replayed offline [V]
Script: `archaeology/raw/P2_skills/replay_gate.py`. Output: `replay_gate.out.txt`.

For each skill:
- **(A) Static checks.** The pilot's own checks, re-run: `validate_skill_source` and the unknown-action filter
  (learner.py:416-425).
- **(B) The unmodified Phase-I gate.** `Learner._replay_gate` (learner.py:445-468), wired exactly like `Run._replay`
  (harness.py:258-263): a fresh `ABEnv` of the source task, a stub LLM, no grader.
  - The LLM's own `replay_args` were never stored (learner.py:426-434 drops them), so the arguments are
    reconstructed from the source trajectory. Each value cites the step it was copied from.
  - Skills proposed in the same call (and so stored first) are loaded as dependencies.
- **(C) An independent state check.** A canonical record-level diff of the world after the skill, compared with the
  world after re-executing the episode's logged primitive actions on a fresh copy, with ids remapped. Re-execution
  of all three source episodes gave 0 success-flag mismatches.
- **(D) Analyst-only scores** (never available to a learner): AB `partial_credit` and per-assertion results.

Determinism:
- Fresh initial states are equal in the record view (volatile keys masked).
- Raw leaves differ only in uuid row ids, `created_at`/`updated_at`, `current_time` (wall clock) and random Intercom
  part ids: between 4 of 1,044 and 60 of 286 leaves across the three source tasks.
- Every skill replay is deterministic across two RNG seeds.

### 1.4 Candidate table

Abbreviations:
- **Gate (offline):** the Phase-I gate replayed offline.
- **State vs episode:** episode records reproduced by the skill. A unit skill is expected to cover only part.
- **Grader (skill only):** analyst-only partial credit of the skill's run alone.
- **Failure class:** the class that would have made the skill fail or mislead in use.

| # | skill (source ep) | role, lines | v1 static | routes grounded (§4.3) | gate (offline) | state vs episode | grader (skill only) | further defects found [V] | failure class |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `select_actionable_email` (3) | read-only selector, 21 | pass | 3/3 | **admit** (read-only, 6 actions) | no writes (n/a) | 0.0 (read-only) | Hard-codes `DO NOT ACTION`, `DRAFT`, `SUPERSEDED`, copied from source-instance observations. It reads the policy tab but only `require`s `len > 1`, so the policy content is unused. | synthesis (memorised literals); validation design (invisible to the gate) |
| 2 | `file_asana_task` (3) | unit write, 20 | pass | 4/4 | **admit** (4 actions) | addTask 1/1, addTag 1/1; create_task 0/1: the body lacks `tags`, which the episode sent | 0.6 (asana 3/3; Slack outside its scope) | P1: JSON built by string concatenation, so a `"` or newline in `task_name` gives HTTP 400 `Invalid JSON`. Schema makes `tag_name` required (default ignored). No `notes` parameter, so one dev family is not covered (P3). | synthesis (string JSON); adapter wiring (schema) |
| 3 | `add_emails_to_google_ads_user_list` (5) | unit write, 17 | pass | 3/3 | **admit** (3 actions) | 1/1 | 1.0 | P2: `emails: list[str]` becomes `"type": "string"` (agent.py:130-142: the description contains "str"). An agent following the schema passes a string, and the skill sends one operation per character (`hashedEmail: 'i'`, `'v'`, `'y'`, …). | adapter wiring (schema typing) |
| 4 | `sync_hubspot_contacts_to_google_ads_list` (5) | whole task, composes #3, 33 | pass | 2/2 (+3 via #3) | **admit** (5 actions) | 1/1 | 1.0 (= whole task) | Hard-codes exclusion vocabulary from source observations: `competitor`, `duplicate`, `internal test`, `requested a demo`, `test account`. P2: `exclude_demo_requested: bool` becomes a string, and `"false"` is truthy. | synthesis (memorised literals); adapter wiring |
| 5 | `create_verified_gmail_draft` (12) | unit write with read-back, 12 | pass | 3/3 | **admit** (3 actions) | drafts 1/3 (unit scope, expected) | 0.25 | Sound. Its `check`s read the draft back through GET, a good agent-visible postcondition. Runs on two other dev tasks (P3). Never promoted, because no later learning episode existed or needed it. | validation design (promotion needs recurrence) |
| 6 | `draft_intercom_auto_responses` (12) | whole task, composes #5, 34 | pass | 5/5 (+3 via #5) | **reject**: `NameError: next` (1 action) | 0/3 | 0.0 | With `next` supplied: 16 actions, end state identical to the episode, grader 1.0 (`next_counterfactual.py`). One memorised literal key (`batch_reference`). | execution environment (dialect); validation design (the validator does not resolve names); synthesis (the prompt's builtin list omits `next`, and the model used it anyway) |

Notes on the table:
- Literals come from `literal_provenance.py`. It flags quoted strings in the skill source that occur in
  source-instance observations, but not in the task text or in arguments the agent wrote [V; heuristic].
- Probes P1–P4 come from `robustness_probes.py`. P3 ran the unit skills on other **dev** tasks: `file_asana_task`
  on `contractor_onboarding_workflow` and `sheets_asana_approved_request`, and `create_verified_gmail_draft` on
  `sales.create_important_draft` and `hr.offer_letter_generation`. All ran (`ok=True`). No grader judgement was made
  on those tasks.

### 1.5 What each defect says about the pipeline
- **Gate off, and candidates exposed as "tested procedures"** [S]. This is a configuration and wiring problem, not a
  model problem. The prompt itself promises a replay test that did not happen (learner.py:146-147).
- **`replay_args` dropped** [S] (learner.py:426-434). Even with the gate on, no later re-test or regression could
  reuse the arguments, and no analysis could audit them.
- **Key-level equivalence** [S][V]. It is blind in both directions:
  - it would not flag `file_asana_task` sending a different create body;
  - a strict record-level diff flags it, although the difference is harmless for the grader (asana 3/3). The tag is
    applied later through `addTag`.

  So request equivalence needs *normalised effect* semantics plus read-back postconditions, not string equality (§4.4).
- **The validator does not resolve names** [V]. `validate_skill_source` accepts `next(...)` and any other name not in
  `FORBIDDEN_NAMES`. The module docstring claims "no access to names outside the whitelist" (skills.py:23-24); that
  is not enforced. `SAFE_BUILTINS` (skills.py:38-44) lacks `next`, `iter`, `hasattr`, `repr`, `format`, `getattr`,
  `IndexError`, `StopIteration` and others.
- **String-built JSON** [V]. The env already accepts dict bodies (automationbench.py:100-103). The prompt never says
  so, and offers no `json_dumps`.
- **Literals copied from observations** [V]. The prompt asks the model to "encode the business rules that the
  knowledge base says apply" (learner.py:125-126). The model encoded the *instance's* vocabulary instead of reading
  it from the policy source at run time. A single source instance cannot separate rule constants from instance data.
  That needs at least 2 instances (CUAWright's alignment) or a provenance check.
- **Schema typing** [V] (agent.py:130-142). It maps the free-text param description to a JSON type by substring:
  "list[str]" → string, because "str" is tested first; "bool" → string; every param is required. Only int and float
  are coerced (agent.py:147-162).
- **Promotion by use in a 12-task stream** [V]:
  - no learning task after episode 3 is in the family of the 3 earlier skills, and episode 12 is the last one;
  - the agent did not call any exposed skill in learning episodes 4–12;
  - so "validated" was unreachable whatever the quality of the skills.
- **Pairing by action-key Jaccard** (the `swm_gated` alternative) [V] (`pair_jaccard.py`). With J ≥ 0.3, only
  episodes 6 (J=0.40 vs ep 2) and 11 (0.35 vs ep 2) would have synthesised at all. Both overlaps are generic sheet
  and Gmail reads; the write-key Jaccard is 0.25 and 0.50. Action-key overlap is a poor family detector on AB,
  because every task reads sheets and mail.

### 1.6 Classification summary (14 distinct defects; one skill can carry several)

| class | instances | evidence |
|---|---|---|
| learner budget | 4 of 7 synthesis calls lost (3 empty, 1 cut off); consolidation lost | ledger [V] |
| adapter wiring / configuration | gate off; `replay_args` dropped; silent parse drop; candidates exposed as "tested"; tool-schema typing (#2, #3, #4) | [V][S] |
| validation design | gate checks "ran + subset of write keys" only; promotion needs in-stream recurrence that never occurred; no instance other than the source | [V][S] |
| execution environment (dialect) | `next` missing; validator does not check names (#6) | [V] |
| synthesis | memorised literals (#1, #4, #6); string-built JSON (#2, #3, #5†); unit coverage gaps (#2 has no notes) | [V] |
| grounding | routes: none (23/23 capabilities map to documented endpoints, §4.3). Bodies: create body omits `tags` (#2, harmless here); no body-schema check exists | [V] |

† `create_verified_gmail_draft` concatenates JSON around a base64 string, which cannot contain a quote, so it is safe
in practice.

**Root cause in one sentence.** The admission step that existed was switched off. The step that would have run (a
key-level replay) cannot see the defects that matter. And the only path to "validated" needed in-stream recurrence
that a 12-task AutomationBench stream does not contain.

### 1.7 Notes for the lead architect (not edited by me)
- REPORT §0/§4.7 has already been corrected after the P2 audit. My numbers agree with it.
- Two small additions would make the record more exact:
  - the 4th capped call (episode 11) returned truncated JSON rather than nothing;
  - the episode-10 `consolidate` call also hit the cap, so rule consolidation silently did nothing in the pilot.
- "Would the gate have helped?" Offline, it would have admitted 5 of 6. At least 3 of those 5 carry defects that
  would show in use (#1, #3/#4 through schema typing, #2 on punctuation). So "gate on" alone is not the fix.

---

## 2. Task 2: AutomationBench as a skill-learning environment

### 2.1 Interface [S]
- The agent has 3 tools: `api_search` (BM25 over 758 documented endpoints, verified in the PoC), `api_fetch(method,
  url, params, body)` and `base64_encode`.
- The world is a pydantic `WorldState` of about 47 simulated apps.
- Services not needed by the task answer 401 (`compute_allowed_services`, automationbench.py:88). This is
  environment behaviour, so it is fair game as an observation.
- The endpoint catalogue (`tools/api/schemas/*.jsonc`) is public documentation. Each entry has an id, method, path,
  path/query parameters and a semi-structured request-body description, such as
  `Body: {name (optional, string), … tags (optional, array of tag GIDs) …}`. A learner may use it for grounding.

### 2.2 Reset and determinism [V]
- **Reset.** `AutomationBenchAdapter.make(ref)` builds a fresh `WorldState` from `info.initial_state` in
  milliseconds. Replays never touch the live episode.
- **Determinism.** Identical in the record view. Raw differences are uuid row ids, created/updated timestamps,
  random part ids and `current_time` (the wall clock).
  - [I] Tasks that compare dates against `current_time` can behave differently on different days. This is a real
    source of "dynamics drift", and regression cases should pin or record it.
- **Instances.** Each task is one instance. There is no generator of fresh instances of the same task. "Same
  procedure, different inputs" exists only *across* tasks (§2.5).

### 2.3 The official evaluator [S]
- `partial_credit` (rubric/__init__.py:43-154) scores end-state assertions, positive and negative.
- Assertions already true in the initial state and still true are excluded: no credit for doing nothing. Breaking
  one counts as a failure.
- `task_completed_correctly` (:157-164) is 1 if and only if partial credit is 1.0.
- Assertions are hidden from the agent. The learner gets only the scalar feedback (automationbench.py
  `feedback`). My scripts use the grader **as analysts only** (marked "analyst-only").

### 2.4 Independent state checks a learner can make [V]
Script: `readback_probes.py`, on re-executed dev episodes; output `readback_probes.out.txt`.

Agent-visible read-back works for:
- Slack messages (`conversations.history`; effect visible);
- Gmail drafts (`drafts.list` / `drafts.get`).

It does not work for:
- Asana tasks: no GET task endpoint (`404 No handler`, not in the catalogue); `sections` does not list tasks;
- Intercom notes: GET notes gives 404; `contacts.list` and `conversations.list` do not show notes;
- Google Ads list membership: `googleAds:search` returns `members: null`, `sizeForSearch: null`.

Route counts per written service (`ab_dev_families.py`), GET vs write:

| service | GET | write |
|---|---|---|
| asana | 1 | 3 |
| jira | 1 | 2 |
| twilio | 0 | 2 |
| chatgpt | 0 | 4 |
| google_ads | 1 | 8 |
| intercom | 3 | 16 |
| slack | 13 | 10 |
| gmail | 8 | 17 |
| google_sheets | 4 | 7 |
| salesforce | 17 | 53 |

- Monday and Notion (0 GET routes each) are reserved apps (P2_environments §4.2), so they are not in the development
  set.
- Of 765 positive assertion instances in the 87 dev tasks, 42 (5.5%) are on services with fewer than 2 GET routes
  (jira 14, asana 10, wave 8, twilio 4, google_ads 3, facebook 2, chatgpt 1).
  - Wave is GraphQL and partly readable; facebook is a prefix artefact.
  - So about 94.5% of graded effects are on services with some read API. That is an **upper bound** on agent-visible
    read-back: Intercom has 3 GET routes, yet its notes are not readable (above). The real coverage has to be
    established per unit-effect type [I].
- The harness can always diff world records, but that view is privileged. It may be used to audit the gate, and to
  pre-register diagnostics, never as an input to admission decisions in a headline run (§4.4).

### 2.5 Recurring families: dev tasks only [V; analyst view]
Data: the seed-0 *learn* split minus the 13 tasks now reserved (AB-HO-APPS), so 87 tasks. Stream positions refer
to the original seed-0 order. Script: `ab_dev_families.py`.
- Assertions per task: min 3, median 11, max 45. There are 72 distinct positive assertion types (unit effects).
- **Unit effects recur heavily** (number of tasks):
  - gmail_message_sent_to_with_body_contains 41;
  - gmail_message_sent_to 32;
  - gmail_message_sent 19;
  - slack_message_exists 13;
  - google_sheets_row_exists 12;
  - google_sheets_row_updated 10;
  - slack_message_in_channel 9;
  - gmail_message_body_contains 5;
  - google_sheets_row_count 4;
  - slack_message_sent_to_channel 4;
  - 7 more types appear in 3 tasks each.
- **Whole-task families are rare.** 10 exact effect signatures are shared by 2 or more tasks, covering 31 tasks. The
  largest (9 tasks) is "send emails to X with body containing Y". There are 109 near-family pairs (positive-type
  Jaccard ≥ 0.6 with the same non-generic app set).
  - 25 of 87 tasks have an earlier near-family partner in stream order;
  - **0 of the first 12 stream positions** do. That is the pilot's learn stream.
- **Recurrence in the agent's own traces** (`mine_procedures.py`, LLM-free, 12 learn trajectories, 390 primitive
  steps):
  - 30% of steps are `api_search` and 11% are failed calls;
  - only 4 sub-procedures (2-grams) recur, each in 2 tasks;
  - the most reused write is Gmail `messages/send` (3 tasks).

  A learner sees recurrence mostly as *the same write endpoint with different arguments*.

### 2.6 Dev vs held-out (now set by `P2_environments.md` §4.2, commit a25b86b; I follow it)
- **Development, AB-DEV:** 431 public tasks plus the 200 `simple` tasks. This includes 87 of the seed-0 learn tasks
  and the 26 tasks Phase I touched, among them the 12 pilot test tasks.
  - My dev analysis (§2.5) uses only the 87 learn tasks in AB-DEV.
  - The `simple` tasks (single- or two-step, not scored) exercise unit effects. They are a natural L2 practice pool.
- **Reserved:** AB-HO-ID (79 tasks) and AB-HO-APPS (90 tasks; every task touching helpscout, hiver, reamaze,
  gorgias, helpcrunch, quickbooks, monday or notion). Final evaluation only.
- **Reservation incident (disclosure).** The first run of `ab_dev_families.py` (about 22:22 UTC) analysed all 100
  seed-0 learn tasks, including their assertions. The reservation was committed at 22:37 UTC. 13 of those 100 are now
  in AB-HO-APPS.
  - Only aggregate counts were printed: assertion-type frequencies, app counts and route counts.
  - A string check finds no reserved task name in any of my outputs or in this report.
  - The script now drops reserved names before loading any task, and every number here was regenerated on the 87.
  - The lead architect and the environments team should decide whether those 13 need replacing in AB-HO-APPS.
- **Pilot test trajectory.** I printed one step of `test_0012_sales_create_draft_reply.json` (the skill call) to
  confirm runtime wiring. That task was seed-0 `held_out` at the time; it is now development, and the fact is already
  in P2_audit §2.C.
- My earlier draft suggested a "second held-out" from the 400 unsplit public tasks. That is superseded by the
  reservation above.
- **Stream design** (pre-register; do not tune). Recurrence must precede use. With random order, a 12-task stream
  has none. Use 48 or more learning tasks, or validate by L1/L2 (§4.4), which does not need recurrence in the
  stream.

### 2.7 What this means for skills on AB [I]
- Target **unit-effect skills** with agent-visible postconditions first: send a MIME email, create a draft, post a
  Slack message by channel name, append or update a sheet row by key, plus lookups such as resolving a channel name
  or finding a sheet row.
- Treat whole-task procedures as composites. Admit them only with 2 or more instances, or after they pass L2.
- Write-only services (asana, jira, twilio, chatgpt, google_ads membership; also monday and notion, which are
  reserved apps) can only be checked by
  request equivalence. Their skills should stay at `advise` until L3 use evidence exists.

---

## 3. Task 3: mechanisms in four upstream systems that fix these root causes [S]

Repos (read-only clones in `/home/user/swm_ext/`):
- SkillWeaver https://github.com/OSU-NLP-Group/SkillWeaver @ `f2a63d6` (MIT);
- agent-skill-induction (ASI) https://github.com/zorazrw/agent-skill-induction @ `377abe0` (**CC BY-SA 4.0**:
  re-implement, do not copy);
- CUAWright https://github.com/microsoft/CUAWright @ `35dbcf3` (MIT);
- hermit https://github.com/Infini-AI-Lab/hermit @ `9516481` (Apache-2.0).

Path abbreviations:
- SW = `skillweaver/`;
- SF = `extensions/skill-factory/src/cuawright/webwright/skill_factory/`;
- HT = `hermit/adapter/templates/mwm/`;
- HE = `hermit/agent/evolver/methods/mwm/`.

| root cause (§1) | mechanism | where | reuse |
|---|---|---|---|
| schema typing (list/bool → string) | Python annotations → JSON schema for the tool; practice arguments generated *against that schema* as a strict response schema | SW `knowledge_base/generate_schema.py:7-38` (`_schemify_annotation`); SW `explore.py:38-73` | MIT: adapt |
| names not resolved / dialect | type-check generated code against a stub of the runtime API (pyright), and a code check before admission | SW `knowledge_base/type_checking.py:43-83` (`find_type_errors`); `code_verification.py:39-125` (`check_code`) | MIT: same idea with an AST name resolver (no pyright dependency) |
| gate = "ran once" | admission by replaying the *rewritten* trajectory (skill calls replacing the primitive segment) on the same task, scored by the task's reward or an LLM judge; revert if it fails; validity check that the new skill was actually called | ASI `asi/induce/induce_actions.py:172-265` (`write_tests`), revert `:320-330` (`input()` prompt at `:156`) | CC BY-SA: re-implement the idea only |
| single-instance overfitting; memorised literals | group traces into families, then *align N solves*: what differs becomes a parameter, what is shared becomes code. Detect memorised answers. Refinement feedback says "fix the GENERAL logic, do NOT hardcode answers" | SF `learn.py:180-205` (`_GROUP_SYS`); `update.py:159-185` (`_REFINE_SYS`, `_REFINE_INCREMENTAL`); `update.py:311-331` (`_memorized_answer`) | MIT: adapt |
| no regression cases; `replay_args` lost | every skill keeps its examples (capped `ex[-12:]`, `update.py:156`); replay on all of them, compared with normalised values (`_norm` :56, `_replay` :82-137) | SF `update.py` | MIT: adapt |
| no repair loop | draws × verify-rounds refinement with failure feedback (`update.py:244-267`); **never overwrite a verified skill with an unverified one** (:268-284); a verified skill with no replays is not refined (:232-237) | SF `update.py:188-308` (`_refine`) | MIT: adapt |
| repair loop (alternative) | up to 10 update attempts with static-violation feedback (`knowledge_base.py:304-361`). Upstream bug: it applies the violating code anyway (:363). A version bump resets `test_count` (:205-207), so evidence is per version | SW `knowledge_base/knowledge_base.py:263-368`, `_apply` :181-219, `increment_test_count` :221-227 | MIT: adapt, minus the bug |
| execution success ≠ correct effect | an LLM judge of success after practice (`check_success.py:7-24`); exception-free test (`explore.py:140-156`) | SW | reference only: judges are paid and noisy, so prefer read-back |
| candidates exposed before admission | output shape gate (`gate.py:34-67`, `_shape_ok`); promote decision (`decide.py:88`); parameter filling (`fill.py:40`); route `execute` / `advise` / fall back (`route.py:127-151`) | SF | MIT: adapt |
| admission not enforced at use time; no sandbox | the admission test runs only inside a sandbox, cached by content fingerprint, and refuses to run without one (`capabilities.py:45-56`, `run_test`); discovery lists only admitted tools (:59-60); `invoke` re-checks admission (:63-67); failing tools are parked in `tools/_rejected` (HE `prompt.py:226-249`, line 236) | HT `mwm_core/capabilities.py`; HE `bin/captest`; `hermit/runtime/python_sandbox.py` (bwrap, no network, never falls back to the host) | Apache-2.0: adapt the protocol. bwrap is unavailable here, so §4.3 replaces it |
| retirement | `repairs:` counter in TOOL.md; on the third failure, delete the tool and put what it encoded back into prose | HE `materials/agenda.md:45-50` | Apache-2.0: adopt |
| interface discipline | "the schema is the interface": arguments validated against SCHEMA; `test.py` checks the substrate, not the tool's own claims | HE `materials/skills/author-tool/SKILL.md` | Apache-2.0: adopt |

[C] Paper-level claims (SkillWeaver: +31.8% / +39.8% relative on WebArena and real sites; ASI: +23.5% success with
fewer steps; CUAWright: skill factory results) come from the respective papers and READMEs. They were not
reproduced here and are not evidence for AB.

---

## 4. Task 4: a corrected skill pipeline (`swm2.skills`)

### 4.0 Design rules (each traced to §1/§2)
1. Nothing is a tool until admitted. Candidates are invisible to the executor. Admitted skills carry their evidence
   level in the prompt; "tested" is never printed without evidence (fixes §1.5 wiring).
2. Effects are declared and enforced, not inferred after the fact (broker, §4.3).
3. Admission uses agent-visible evidence only (requests, read-backs, scalar feedback). Harness record diffs are an
   audit channel, never an input (no hidden-state access).
4. Every LLM output is persisted with `finish_reason`. Truncation is a logged, retryable failure, never a silent
   `None` (fixes §1.2).
5. Parameters come from the signature's type annotations. The tool JSON schema is generated from them; defaults are
   honoured, and there is no free-text typing (fixes P2).

### 4.1 Skill record (extends v1 `Skill`)
- `name`, `version`, `code`;
- `signature`: typed annotations, plus the JSON schema generated from them;
- `effects`: a list of `{method, url_template, catalogue_id, body_fields}`, extracted statically and confirmed by
  the broker log;
- `pre` / `post`: executable `require` / `check`. Every write effect needs a `post` that reads the effect back where
  §2.4 allows; otherwise `post_kind: "request-equivalence"`;
- `regression_cases`: a list of `{instance_ref, args, expected_requests (normalised), expected_readbacks,
  env_fingerprint}`;
- `evidence`: a list of `{level: S|L1|L2|L3, case, verdict, run_id, ts}`;
- `status`: `candidate` → `admitted_L1` → `admitted_L2` → `trusted` | `suspect` | `retired`;
- `route_default`: `skip` | `advise` | `execute`;
- `repairs` (count) and `provenance` (`{learner_run, source_transitions, llm_call_ids}`);
- `literals`: each with its provenance class (instruction, catalogue, observation-of-source-instance).

### 4.2 Stages

| stage | what it does | free or paid | answers |
|---|---|---|---|
| 1. Capture | Keep full primitive traces with untruncated observations, plus the agent's reasoning text per step | free | the 400-char truncation in the v1 prompt |
| 2. Discover | LLM-free segmentation of each trace into **effect units**: each successful write (2xx) plus the backward data-flow slice of reads whose observed values appear in its arguments (the `literal_provenance.py` primitive, reversed). Units are keyed by catalogue id of the write plus a body-field signature. A **family** = the same key seen in 2 or more traces (any outcome; partly successful episodes count if the unit's read-back post holds). Whole-task candidates = recurring sequences of unit keys | free | §2.5: recurrence is per unit effect; action-key Jaccard fails (§1.5) |
| 3. Synthesise | One call per candidate, not per episode. Input: the slice(s), catalogue entries of the touched endpoints, and the dialect contract (typed signature, dict bodies, `json_dumps`, names allowed). Budget ≥ 32k with `finish_reason` checks; JSON-schema output | paid | §1.2 budget; P1 string JSON |
| 4. Generalise | With 2 or more instances: anti-unify, so constants that differ become parameters (CUAWright alignment). With 1 instance: every literal that came from a source observation must become a parameter or be read at run time, or the candidate is held at `candidate` | free (anti-unification) / paid (LLM alignment) | memorised literals (#1, #4, #6) |
| 5. Static gate (S) | (a) v1 AST check; (b) **name resolution** against the exact runtime namespace (would have caught `next`); (c) effect extraction and **catalogue grounding** of every route ([V] PoC: 23/23 capabilities of the 6 pilot skills resolve to exactly one documented endpoint); (d) body-field check against the catalogue's request description [I: parse the `Body: {…}` text]; (e) literal-provenance check; (f) composite: the union of the component effects | free | dialect, grounding, literals |
| 6. Execute | In the sandbox (§4.3), with the broker granting only the declared effects | free | audit §4 escapes; undeclared effects |
| 7. L1: source replay | Run on a fresh copy of the source instance, with arguments taken from the trace by the stage-2 slice (no LLM). Pass = ok, **normalised request equivalence** (same catalogue ids; body fields equal after canonical JSON; ids remapped), every `post` read-back true, no refused capability | free | weak key-level gate |
| 8. L2: other instances | Run on fresh copies of 2 or more *other* dev instances where the agent's own trace contains the same unit key. Arguments come from that trace's request (free); when the skill's signature is coarser than the request, an LLM proposes them from the observable state (paid, small). Same pass criteria. Hold-out discipline: no held-out instance is ever used | mostly free | "differs from the source instance" (ARCH §6.4b) |
| 9. L3: use | In live episodes, route by evidence: `advise` at L1 (shown as a suggestion, not a tool); `execute` at L2 when `pre` holds on the current observable state. Outcome credit for the skill = its `post` read-backs plus episode scalar feedback | paid (episodes) | promotion by use |
| 10. Repair | On any failed level: failing case, broker log and read-backs go to the LLM. At most 2 rounds × 2 draws (CUAWright), "fix general logic, no hardcoding". Never replace an admitted version with an unverified one. A version bump resets evidence (SkillWeaver). A third failure in use retires the skill; its doc returns to prose rules (hermit) | paid | no repair in v1 |
| 11. Compose | A composite's effects are the union of its components'. Admission re-runs every component's regression cases. Nested calls go through the same broker | free | ARCH §6.6 |
| 12. Select | Retrieve by task text and unit keys mentioned by the plan. Applicability = `pre` on observable state (cheap reads through the broker). Route execute / advise / skip | free per call | candidates exposed |
| 13. Maintain | Static re-grounding of all effects when the catalogue hash changes (ms per skill, [V] PoC). Re-run regression cases when the WM reports drift on a touched endpoint, or on a version change; `current_time`-dependent cases pin or record it. Failures in use → `suspect`, then repair or retire | free | drift, retirement |

### 4.3 Sandbox and capability broker: tested proof of concept [V]
Script: `archaeology/raw/P2_skills/capability_broker_poc.py`. Output: `capability_broker_poc.out.txt`.

**Layout:**
- The parent holds the `ABEnv` and a `CapabilityBroker(manifest)`. No skill code runs in the parent.
- The child:
  - is started with `env -i` and `unshare --user --map-root-user --net --pid --mount --uts --ipc --fork --kill-child
    --mount-proc`;
  - gets a new tmpfs root containing a read-only, nosuid bind of `/usr` (and the `/bin`, `/lib`, `/lib64`, `/sbin`
    symlinks), a private `/proc`, an 8 MB tmpfs `/tmp` and `/dev/{null,urandom,zero}`, then `pivot_root` and a
    read-only remount of `/`;
  - runs under `prlimit --as=600MB --cpu=5 --nofile=32 --nproc=1`, then `/usr/bin/python3.13 -I`;
  - runs the **unmodified** `src/swm/skills.py` SkillRuntime (its source text is sent over the pipe), whose `act()`
    is a JSON-lines RPC to the broker.
- The broker grants an action only if it matches a declared capability: a tool name, or `METHOD host/path` with `{}`
  standing for any text inside one path segment. Otherwise it answers a 403-style tool error and logs it.

**Results:**
- **T1, static effects.** All `api_fetch` calls in the 6 skills resolve to method and template; none is unresolved.
  All 23 capabilities are grounded in the 758-entry agent-visible catalogue (for example `POST
  googleads.googleapis.com/v19/customers/{}/offlineUserDataJobs/{}:addOperations` →
  `google_ads.offlineUserDataJobs.addOperations`). A first, naive extractor merged `{}:addOperations` into `{}` and
  missed a non-constant `base` local. The broker then refused the real call, so the error failed safe. The fix (fold
  single-assignment locals; keep the text around `{}` within a segment) is in the script. Lesson: extraction must be
  sound, and an unresolved method or host means rejection.
- **T2, parity.** 6/6 skills give the same success flag, the same action-key sequence and the same record-view end
  state, sandboxed and in-process. `draft_intercom` fails identically with `NameError`. Wall time is 0.067–0.099 s
  sandboxed against 0.002–0.005 s in-process.
- **T3, enforcement.** `file_asana_task` with `addTag` removed from the grant:
  - a static admission check rejects it, because its declared effects exceed the grant;
  - forced to run anyway, the broker refuses `POST …/tasks/{gid}/addTag`.

  But `create_task` and `addTask` were already applied. **Consequence for the design:** the grant check must run
  before execution (at admission and at route time), and multi-write skills need a declared order. They also need
  compensations or "advise" routing, because the env has no transactions.
- **T4, isolation probes inside the sandbox:**
  - uid 0 in the namespace, pid 1;
  - environment = `PATH`, `LC_CTYPE`;
  - root holds only `bin dev lib lib64 proc sbin tmp usr`, and the repository is not visible;
  - writes to `/` and `/usr` are refused (read-only file system); `/tmp` is writable, ephemeral tmpfs;
  - network unreachable;
  - an 800 MB allocation raises MemoryError;
  - a CPU busy loop is killed at the 5 s CPU limit;
  - no probe file appears on the host;
  - **fork is allowed**: `--nproc=1` is not effective in this user namespace.
- **T5, dialect.** Dunder walk and `open()` are rejected statically. An infinite loop hits the line budget at
  0.1 s.
- **T5b, the P2 audit's escape primitive inside the sandbox.** The primitive is `gi_frame.f_back.f_back.f_globals`
  (`archaeology/raw/P2_audit/sandbox_probe.py`), and it still works as a language-level escape. What it reaches:
  - writing a file in the repository: `FileNotFoundError` (no `/home`), and the host file does not exist afterwards;
  - environment: 2 variables, no `DEEPSEEK_API_KEY` or `OPENROUTER_API_KEY`;
  - network: `ENETUNREACH`;
  - world model: only `swm_skills_sandboxed` is in `sys.modules`; no `swm.store` and no `automationbench`. The
    audit's forge probe (rewriting its own admission record) therefore has nothing to write to;
  - `subprocess` runs `/usr/bin/id` (uid 0 in the namespace), which is contained but allowed;
  - the audit's untraceable loop is killed by the CPU limit at 5.0 s.

**Residual risks [V/I]:**
- process creation is not limited (no cgroup `pids.max` was tested; seccomp is not available without a library);
- `/proc` of the namespace is readable;
- `/usr` is fully readable;
- the broker is in-process with the world, so a broker bug equals a world bug.

Mitigations:
- keep the restricted dialect as layer 1;
- add `--kill-child` cleanup (done);
- add a wall-clock kill (done);
- add a per-run action budget at the broker (done: 40).

**Relation to `src/swm2/sandbox/`** (another team, in progress; I only read its docstrings, I did not run it [S]).
- It builds a general namespace engine (`nsbox.py`, `runner.py`) on the same kernel primitives. According to its
  docstrings it adds cgroup `pids.max` and memory limits in privileged mode, idmapped mounts and a wall-clock
  monitor. Those would close the fork gap found here.
- My PoC is not meant to compete with it. What should carry over is the **broker layer**: static effect extraction,
  catalogue grounding, grant enforcement over a JSON-lines `act()` RPC, and the parity test. It should run on top of
  `swm2.sandbox.runner.run()`.

### 4.4 Admission ladder and state machine
- `candidate` (invisible) → S pass → L1 pass → `admitted_L1`. Route `advise` only.
- L2 pass on 2 or more other instances → `admitted_L2`. Route `execute` allowed when `pre` holds, else `advise`.
  - Write-only services stay at `advise` until L3: request equivalence only, `post_kind = request-equivalence`.
- L3: k successful uses (pre-register k = 3) with read-back posts true and no episode-level regression attributable
  to the skill → `trusted`.
- Any failure in use → `suspect`. The skill is retested on its regression cases, then sent to the repair loop. The
  third repair → `retired`.
- Harness record diffs are logged next to each L1/L2 verdict for audit. Their agreement with the agent-visible
  verdict is a reported metric, not a gate. They would have flagged `file_asana_task`'s create body, and so would
  request equivalence.

### 4.5 Amendments proposed for ARCHITECTURE_V2 §6 (draft 0.1)
1. **§6.4(b).** "Reset instance that differs from the source": on AB, implement it as L2 on *other dev tasks
   containing the same unit write*. True same-task re-instances do not exist (§2.2).
2. **§6.4(c).** Read-back is available for at most about 94.5% of graded effects (service-level upper bound; check it
   per effect type). For the rest, declare
   `post_kind = request-equivalence` and cap the route at `advise` until L3.
3. **§6.4(d).** "No undeclared side effects" is enforced by the broker before the fact (PoC), not by an observable
   diff after it. The observable diff is impossible for write-only services.
4. **§6.1/§6.3.** Discovery and generalisation work on unit-effect slices, not whole episodes. Single-instance
   skills need the literal-provenance check.
5. **§6.7.** Never expose candidates. Print the evidence level next to each skill in the executor prompt.
6. **New.** Generate the tool schema from annotations; name resolution in the validator; `next`, `iter`,
   `json_dumps`, `IndexError` and `StopIteration` in the runtime; dict bodies by contract.
7. **New.** Persist every learner LLM output with `finish_reason`. A capped or truncated output is retried once
   with a larger budget, then logged as failed.

### 4.6 Free acceptance tests the implementation should pass before any paid run
These use the 6 pilot skills and the 3 source trajectories, all dev.
- S-gate rejects `draft_intercom` for the name `next` (or accepts it once the runtime provides `next`).
- S-gate flags the literals of #1 and #4.
- Schema generation types `emails` as `array<string>` and `exclude_demo_requested` as `boolean`.
- L1 with request equivalence admits #3, #5 and, with `next` provided, #6. It flags #2's create body and #1's
  literals. Reproduce with `replay_gate.py` and `next_counterfactual.py`.
- P1: the dict-body rewrite of #2 passes punctuation cases.
- Broker parity: 6/6 (`capability_broker_poc.py`).
- L2: the unit skills #2 and #5 run on the dev tasks named in §1.4.
- Read-back posts for #5 pass and for the Slack unit.

### 4.7 What needs paid inference, and rough cost
Prices are from `src/swm/llm.py` (DeepSeek Flash, peak: $0.30/M input, $1.20/M output; half off-peak) and the pilot
ledger.

| item | why paid | estimate |
|---|---|---|
| A. Re-synthesis from the 7 existing successful dev trajectories (no new episodes), corrected prompt and budget; 1 call per discovered unit (est. 15–25 units); ≤ 2 repair rounds × 2 draws for failures; all validation offline | stage 3, stage 10 | $0.01–0.03 per call → **$0.3–1.0** (cap $1) |
| B. L2 argument proposal where the signature is coarser than the logged request | stage 8 | ≤ $0.005 per call; < $0.1 in total |
| C. Learning stream with the corrected pipeline: 48 dev tasks at about $0.028 per episode (pilot: $1.02 act for 36 episodes), plus map/rules/skills learner calls (about $0.02–0.04 per episode) | stages 1–10 live | **≈ $2.5–3.5** |
| D. Comparison of skills on vs off (same memory otherwise): 48 tasks, 3 repeats each, including a no-learning repeat of checkpoint 0 for variance. In development, use an AB-DEV slice disjoint from the learning stream. The confirmatory run goes on reserved AB-HO-ID (79 tasks), only with the final-evaluation flag, after the pipeline is frozen | L3, effect on pass rate | 2 × 3 × 48 × $0.028 ≈ **$8** per run |
| total for a credible first test | | **≈ $11–13** |

**Budget blocker** [V: BUDGET.md]. At 21:12 UTC DeepSeek reported $1.61 left in the account, and OpenRouter
headroom was about $0.10. Only item A (and B) fits, and only just. C and D need the user's approval of new funds.
All of §4.6 and the PoC are free and can be implemented now.

### 4.8 Pre-registration sketch for item A (the first paid step)
- Inputs: the 7 successful dev trajectories of `ab_pilot_swm_s0` (episodes 2, 3, 5, 6, 9, 11, 12), unchanged.
- Run: `run_id` `p2dev_skills_resynth_s0`, `run_cap_usd` 1.00, through `swm.llm.LLMClient`.
- Primary metric: the number of candidates reaching `admitted_L1` and `admitted_L2`, with the per-stage rejection
  reasons.
- Secondary metrics:
  - truncation rate (target 0);
  - static-gate rejections by class;
  - agreement between request equivalence and the harness record diff.
- No grader access by the learner. Report the analyst grader on L1 replays separately, labelled as such.
- Success criterion (pre-registered): 3 or more unit-effect skills admitted at L2 on 2 or more other dev instances
  each, with no `admitted_L1` skill failing a §4.6 probe.

---

## 5. Disclosures, limits, what could not be run
- **No paid calls.** The candidates lost in the 4 capped calls cannot be reconstructed without re-running synthesis.
  The LLM's actual `replay_args` are unknown; mine are reconstructions with step provenance (`replay_gate.py`
  `CASES`). A different argument choice could change a verdict (for example, a bad `section_name` makes #2 fail its
  `require`).
- **Held-out exposure.** I printed one step of `test_0012_sales_create_draft_reply.json` (then seed-0 held-out, now
  development under the reservation). I also ran an analysis of 13 tasks before they were reserved (§2.6, aggregates
  only). No other held-out content was opened. ServeLearnBench was not touched.
- **Accidental file (earlier in this session).** While testing whether `unshare --map-user=65534` blocks writes, a
  test write created `/home/user/agentrs/swm/should_not_exist` (the outer uid is root). It was removed immediately
  and its absence verified. The P2 audit reports the same pitfall (its §4.3). The PoC avoids it with a pivot_root
  into a tmpfs root whose remounts are all read-only.
- **Stray bytecode.** Importing `P2_audit/sandbox_probe.py` once created `archaeology/raw/P2_audit/__pycache__/`. I
  deleted it. The PoC now sets `sys.dont_write_bytecode`.
- **Analyst-only grader use.** `replay_gate.py` (part D), `next_counterfactual.py` and `ab_dev_families.py` read
  AutomationBench assertions. That is analysis, never an input to any learner. The unit-effect targeting in §2.7 and
  §4 used only dev-split statistics.
- **Not done.**
  - Fork limits (cgroups or seccomp) were not tested.
  - The body-field grounding parser (stage 5d) was designed, not built.
  - L2 runs here used my arguments, not a learner's.
  - bubblewrap and Docker were not used (bubblewrap is absent and must not be installed; the Docker daemon is
    unavailable).

## 6. Files
Built by this team, all under `/home/user/agentrs/swm/archaeology/raw/P2_skills/`. Each runs in the AB venv with
`PYTHONPATH=src` from the track root, and each `.py` has a matching `.out.txt`:

| script | what it does |
|---|---|
| `replay_gate.py` | offline Phase-I gate, state diff, determinism, analyst grader (§1.3–1.4) |
| `next_counterfactual.py` | `draft_intercom` with `next` supplied in-process only |
| `robustness_probes.py` | P1 string-built JSON; P2 schema typing; P3 same-family dev tasks; P4 dialect gaps |
| `literal_provenance.py` | literals copied from source-instance observations |
| `pair_jaccard.py` | the `swm_gated` pairing counterfactual |
| `mine_procedures.py` | LLM-free n-gram mining of the 12 learn trajectories |
| `ab_dev_families.py` | unit effects, families, route coverage on the 87 dev tasks; reserved names dropped (analyst view) |
| `readback_probes.py` | agent-visible read-back of effects (§2.4) |
| `capability_broker_poc.py` | sandbox and broker PoC, tests T1–T5b (§4.3) |

Report: `/home/user/agentrs/swm/archaeology/P2_skills_diagnosis.md` (this file).
