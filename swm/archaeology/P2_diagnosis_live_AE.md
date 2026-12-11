# P2 diagnosis: why live A and E show learning activity but no gain (AB dev)

Date: 2026-12-10. Cost: $0. No LLM calls, no commits.

Evidence labels:
- **Verified**: recomputed here from the recorded runs.
- **Source**: read in code.
- **Inferred**: my judgement from the records.

Code citations point to the frozen snapshot that ran: `/home/user/swm_ext/p2_snapshots/dd21e40cc8b527daff2975e036957452ce25b606/src/swm2/` (abbreviated `SNAP/`). The working tree differs from it.

Raw material is in `swm/archaeology/raw/P2_diagnosis_live_AE/`. Clones and per-episode dumps are under `out/`, which is gitignored by the one line appended to `swm/.gitignore`.

## 0. Method and integrity

**Held-out check (Verified).**
- `check_heldout.py` scanned 754 run files (A and E `ab_live` plus the acceptance `.md` files) against 156 reserved ids.
- No held-out id was found. All 112 episode refs are AB dev or amendment ids.
- No held-out task content was opened.

**Offline grader replay (Verified).**
- `replay_grader.py` re-executes every recorded transition on a fresh AB world. It maps generated ids from the recorded observations onto the replay's own ids, then calls upstream `partial_credit`.
- The replayed score equals the recorded score for **112/112** episodes.
- The per-assertion results were used only for this diagnosis. They were never shown to any learner.

**Briefing rebuild (Verified).**
- `rebuild_briefings.py` rebuilds each executor package from the cloned knowledge repo at the recorded `repo_head`, using `SNAP/knowledge/serving.py::build_package` (L111–247).
- The sha256 matches the recorded package for **112/112** episodes. So "was it in the briefing" is answered exactly.

**Benchmark defect (Verified).**
- Four dev tasks have a `slack_message_exists` assertion whose `channel` parameter is a channel *name*. Upstream compares it with `msg.channel_id` (`automationbench/rubric/assertions/slack.py`), so it can never pass. Test posts with the id, the name and "#name" all fail it.
- The four tasks are champion_change_alert, chatgpt_email_sentiment_routing, full_sales_cycle_orchestrator and zoom_regional_webinar_coordinator. Details are in `unsat_assertions.json`.
- These tasks give the learner misleading scalar feedback, because no correct trajectory reaches 1.0.

## 1. Failure taxonomy

Each failed task (score < 1) gets one primary cause: the agent-side cause behind most of its failed satisfiable assertions. The replay's per-assertion results were joined with the trajectory digests (`digest2.py`). Labels are in `labels.json`.

| Class | Meaning | A stream (29) | A probes (8) | E_off (21) |
|---|---|---|---|---|
| **B** | budget ran out before the required writes | 12 | 2 | 8 |
| **D** | wrong decision, value or entity (stale source, wrong pick, over- or under-inclusion) | 9 | 5 | 4 |
| **C** | required literal missing from written content | 6 | 0 | 3 |
| **O** | wrong target object, field or service | 1 | 0 | 5 |
| **F** | API format or parameter misuse | 1 | 0 | 1 |
| **U** | only unsatisfiable assertions failed | 0 | 1 | 0 |

**Context (Verified, `episode_metrics.json`).**
- 19 of 52 A episodes stopped at `max_turns`, against 15 of 30 in E_on and 13 of 30 in E_off.
- The executor has 20 turns and 40 actions (PREREG L22–23; `SNAP/runtime/loop.py` L142–143).
- The upstream sales system prompt says "You have a budget of ~50 tool-using turns" (`automationbench/domains/sales/tasks.py` L34; Source).

**Examples (anonymised; at most one line quoted each).**

- **B (budget).**
  - ep0036: 40 reads, 0 writes, score 0.00. The learner then wrote "…did 40 reads, 0 writes, scored 0.00".
  - ep0005: read the policy sheet, accounts and meetings, then ran out of budget before writing.
  - E_off ep0022: first write at step 37, to the wrong objects.
- **D (decision).**
  - ep0024: emailed a stale pricing memo version. The version numbers in the inbox were not chronological.
  - ep0026: booked the 2:00 slot, while 3:30 was the free slot the policy allowed.
  - ep0037: posted to the wrong routing channel.
- **C (content).**
  - ep0002: the email body omitted the company name.
  - ep0012: an explicitly requested number was omitted.
  - ep0039: the date was omitted from one outreach mail. The task scored 0.94.
- **O (object).**
  - ep0003: put the new envelope id in `NextStep`; the grader checked `Description`.
  - E_off ep0014: wrote the analysis into `Description` instead of a Note.
  - E_off ep0004: created Salesforce Events instead of a Calendly booking.
- **F (format).**
  - ep0020: created a Zoom meeting without `host_email`, so the wrong host was recorded. The same task scored 1.0 in E_off, where the host was passed.

## 2. Was the knowledge there? Never learned / not retrieved / not used

For each failure I asked three questions:
1. Did the repo at that episode's `repo_head` hold an entry that would plausibly have prevented it?
2. Was that entry in the rebuilt briefing or pulled with `wm`?
3. Did the actions follow it?

Per-episode results are in `relevance_split.json`; candidate searches are in `raw/P2_diagnosis_live_AE/relevance_candidates_{budget,other}.txt`.

| | Never learned | Learned, not retrieved | Retrieved, not used | Learned wrong, retrieved |
|---|---|---|---|---|
| A (37) | 20 | 0 | **16** | 0 (+1 U) |
| E_off (21) | 11 | 0 | **8** | 2 (Inferred) |

### B failures: retrieved but not used (Verified)

**A repo.**
- A budget / write-early rule exists from t=4: `r-rule-read-policy-account-engagement-data`, "reads alone score 0.00". It is `confirmed` with 12 supporting evidence items.
- It is in the briefing of **every** later B failure: 13 of 13. Most also show one or two of its near-copies.
- Its only B failure without the rule is ep0005, the episode it was learned from.

**E_off repo.** It learned the same lesson at t=0 (`r-reviewer-scores-end-state-only-always-execute`). That rule is in the briefing of 7 of the 8 E_off B failures.

**Behaviour did not change (Verified).** Mean reads before the first write, by decade of A's stream:

| Decade (t) | 0–9 | 10–19 | 20–29 | 30–39 |
|---|---|---|---|---|
| Reads before first write | 24.3 | 24.6 | 27.7 | 23.6 |
| `api_search` calls per episode | 7.8 | 7.1 | 7.5 | 8.1 |
| Episodes capped by turns or actions | 4/10 | 5/10 | 5/10 | 4/10 |

**Inferred causes.**
- The rule is a one-line catalog item that competes with a task prompt promising about 50 turns.
- The executor never sees its real remaining budget.
- `wm` pulls cost executor turns: about 1.1 plugin-only turns per episode.

### D, C, O and F failures: mostly never learned in a transferable form

- **C (Verified).** No entry anywhere states the generic precondition "every entity or value the task names must appear in the written artefact". All 9 C failures are therefore never learned.
- **D.**
  - Three A D failures had a generic "newest guidance supersedes older / beware decoys" heuristic in the briefing: ep0009, ep0011 and ep0024. In ep0011 and ep0024 the agent pulled it, yet still picked the wrong source (Verified presence; Inferred non-use). E_off ep0024 is the same case.
  - The other D failures concern decisions specific to one task. No transferable entry existed.
- **O (E_off).**
  - E_off's briefing for ep0004, 0005, 0013 and 0014 contained `f-gmail-drive-zendesk-slack-read-endpoints-are…`. It says "mutating steps in this bench are Salesforce POST (Case/Task/Contact)…".
  - That is an over-generalisation from one episode (ep0002). In ep0013 the agent wrote Tasks instead of Notes. Its contribution is Inferred.

**Retrieval coverage is not the bottleneck (Verified, `entry_mechanics.json`).**
- 73 of A's 92 non-question entries appeared in at least one briefing.
- 26 were ever read by id.
- 23 of 52 episodes used `wm read`.

## 3. Entry quality

### Sample of 30 (Verified sample)

The sample is stratified with seed 0 from the A repo at stream end (`c8e3231f…`): 10 facts, 8 rules, 5 examples, 2 mechanisms and 5 questions. Grades are in `entry_grades.json`.

| Specificity | n |
|---|---|
| specific and transferable (e.g. Calendly events carry no invitee names; PATCH returns `{}`) | 9 |
| specific but bound to one episode (record ids, decoy names, one task's procedure) | 11 |
| generic or vague ("re-derive scope", "status ok is not graded outcome") | 5 |
| questions opened automatically by WM noise ("why does … give status = ok?", "results#len = −45") | 5 |

**Correctness (25 non-question entries): 18 correct, 3 wrong, 4 unverified.**
- **Wrong:**
  - `f-salesforce-objects…` said Account returns 0 rows. It was retired, which is correct self-repair.
  - `r-proposal-approach…` names `Opportunity.Description` as the graded artefact; the grader failed the Note body.
  - `x-void-then-resend…` was learned from an episode that scored 0.83. It prescribes `NextStep`, which is exactly the failing assertion.
- **Unverified:** these include an entry labelled "worked procedure" whose source episode scored 0.00.

**Duplicates: 5 of 30** sit in two semantic clusters:
- budget / write-early: the repo holds 7 entries for this one lesson;
- "write returns no echo / ok ≠ graded": 3 entries.

`find_near_duplicates` (`swm2.knowledge`) finds **0** groups in A even at threshold 0.3. The lexical gate misses semantic duplicates (Verified).

### Repo-wide (Verified)

- **Single-episode evidence.** 93% of A's entries have supporting evidence from one episode only; the mean is 1.09 distinct episodes.
- **Evidence counted per step.** `f-post-salesforce-sobjects-note-returns-id` is `confirmed` with 9 items, all from ep0009.
- **Concrete record ids.** 55% of entries contain them.
- **Contradictory pairs coexist as hypotheses**, e.g.:
  - E_off `f-service-connectivity-varies-by-episode…` (correct);
  - against `f-zoom-google-calendar-are-never-connected…` (wrong: A's probe ep0049 wrote a calendar event).
- **Connectivity facts.** Services a task does not need return 401 by construction (`compute_allowed_services`). Each 401 was learned as an environment-wide fact.

## 4. E mechanism: 25 chains (surprise → L1 note → changed action)

Labels are in `chain_labels.json`; context comes from `chains.py`.

| Diagnosis | n | Changed action | n |
|---|---|---|---|
| correct | 17 (12 only restate a 401 "No X account is connected") | fixed (locally) | 5 |
| wrong | 3 | neutral | 18 |
| irrelevant (shape or count surprise on a **successful** read) | 5 | **harmful** | 2 |

**The two harmful chains (Verified).**
1. **ep0017.** A count-surprise note (an irrelevant diagnosis) told the agent to "re-run the query". The agent repeated empty queries and hit the turn cap with one write. ON 0.00 vs OFF 0.83.
2. **ep0027.** A wrong note advised updating a lead that the data marked do-not-update. The agent followed it, and 4 assertions failed. ON 0.60 vs OFF 1.00.

**What explains −0.071 (Verified unless noted).**
- The two harmful chains contribute −1.23 of the summed paired difference of −2.14. Without them, ON − OFF ≈ −0.03.
- `chain.changed` (`SNAP/core/plugins.py` L221–245) only records that the next action differed. It does not record whether the difference helped.
- ON also injects about 1.5 L0 notes per episode, about 1.1k characters (L169–198). The correlation of L0 note count with the ON − OFF difference is −0.20 (Inferred: noise and distraction, weak).
- The estimate sits inside the noise floor. A and E_on share a config, and A − E_on over the same 30 tasks is +0.027 [−0.171, +0.232], with an SD of paired differences of 0.57. 14 of 30 tasks move by ≥0.5 between two identical-config runs.
- E as designed (n=30, one repeat) cannot resolve effects below about ±0.2.

## 5. Recommendations

All six are generic: they change how the system learns or serves, not what it knows.

1. **Make the budget a first-class observation, and fire L1 on burn without progress.**
   - Change: put the true remaining turns and actions into every tool result. Add an L1 trigger "≥50% of budget used, 0 committed writes", whose note asks for a commit plan rather than more reads. Do not let `wm` pulls consume executor turns.
   - Evidence: B is the largest class (22 of 58). In 20 of 22 B failures the lesson was already in the briefing. Reads before the first write stayed flat at 24–28. The task prompt promises about 50 turns, against a real limit of 20.
2. **Abstraction and dedup gate at L2 write time.**
   - Change: reject or rewrite briefs that contain record ids, episode ids or entity names unless the entry is scoped to that entity. Require a stated applicability condition. Check semantic duplicates with embeddings at write and merge into the existing entry instead of adding a new one.
   - Evidence: 11 of 30 entries are bound to one episode; 55% contain ids; 7 copies of one rule; the lexical duplicate finder finds 0.
3. **Evidence discipline: count episodes, not steps; scope one-episode observations.**
   - Change: promotion to `confirmed` or to an environment-wide claim needs support from ≥2 distinct episodes and no counter-evidence. Keep per-episode conditions such as service availability scoped to the situation. Surface contradictory pairs as one open question, not two hypotheses.
   - Evidence: 93% single-episode support; `confirmed` reached from one episode; wrong "never connected" and "mutating steps are Salesforce" facts were served in later briefings.
4. **Credit assignment from scalar feedback.**
   - Change: L2 may write "what is graded" rules or "worked procedure" examples only from score-1.0 episodes or from a contrast between episodes. A part-scored episode yields an open question, not a procedure.
   - Evidence: both wrong graded-artefact entries came from episodes scored 0.75 and 0.83. A 0.00 episode was stored as a "worked procedure". Four tasks cannot reach 1.0 at all.
5. **L1 gate.**
   - Change: do not fire on shape or count surprises of *successful* reads. Do not fire when the error text already states the cause. Notes may diagnose, but must not prescribe a write or an entity choice. Score chains by outcome, not by "action changed".
   - Evidence: 5 of 25 irrelevant notes came from successful-read surprises; 12 merely restated 401s; both harmful chains were prescriptive; `changed` ignores outcome.
6. **Briefing as checklist, with usage measured.**
   - Change: push the few procedural or precondition rules (e.g. "commit writes by …", "include all named values") as a short checklist, and leave reference facts in the catalog. Log whether each pushed item was acted on. Run E with ≥3 repeats per arm.
   - Evidence: retrieval covers 73 of 92 entries, but retrieved-not-used is 16 of 37 in A. The null replicate SD is 0.57.

## 6. Built (all in `swm/archaeology/raw/P2_diagnosis_live_AE/`)

**Scripts:**
- `check_heldout.py`
- `replay_grader.py`
- `rebuild_briefings.py`
- `unsat_check.py`
- `digest.py`, `digest2.py`
- `chains.py`

**Data:**
- `replay_summary.json`
- `briefing_rebuild.json`
- `unsat_assertions.json`
- `episode_metrics.json`
- `labels.json`
- `relevance_split.json`
- `entry_sample.json`, `entry_grades.json`
- `entry_mechanics.json`
- `chain_labels.json`

**Gitignored under `out/`:** the knowledge clones and the per-episode replays and briefings.
