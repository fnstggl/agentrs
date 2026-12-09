# P2 audit: what the Phase I SWM actually does, measured against every architectural requirement

Independent architecture audit team, 2026-12-09 (written 22:00–22:40 UTC). Scope: `swm/src/swm/**` at the working tree
of this branch (last registered run commit `35145c1`), `experiments/*.py`, `scripts/*.py`, `tests/*.py` and the run
artefacts under `results/`. I read the docs only to learn what is *claimed*; every status below is set from code, tests
and artefacts.

**Evidence labels.** **[V]** verified by running something here (command and output in `raw/P2_audit/`), **[S]** read in
source (file:line), **[A]** read in a run artefact (path), **[C]** claimed in docs and not confirmed, **[I]** my inference.

**Spend.** $0. No LLM call was made. All probes are local; the only network traffic was to 127.0.0.1.

**Files written.** This report and `archaeology/raw/P2_audit/`:
- `sandbox_probe.py`, `forge_probe.py`, `run_probes.sh`: break-the-sandbox probes (no LLM, no external network).
- `probe_results.jsonl`: their output.
- `isolation_primitives.sh`, `isolation_primitives.out`: which isolation primitives work in this container.

**Incident to report.** While testing whether a user namespace alone isolates the filesystem, one probe created an
**empty file `/usr/evil`** on the real filesystem. Inside `unshare --user --map-root-user`, uid 0 maps to the real root,
so root-owned paths stay writable. I deleted the file at once (`ls` confirms it is gone). No other file outside
`raw/P2_audit/` and the session scratchpad was written. The finding itself matters for the sandbox design (§4.3).

**The original brief.** The repository holds no copy of the original brief. `README.md` summarises only its idea, and
`STATUS.md` its 20 deliverables. Its 14-step learning loop is therefore audited against a reconstruction (§3.1, labelled
[I]). The lead should map that table onto the real step list.

Status scale used throughout:
**(1)** implemented and demonstrated end-to-end in a real benchmark run (run and artefact named);
**(2)** implemented but only unit-tested;
**(3)** partially implemented (what is missing is stated);
**(4)** described in docs, not implemented;
**(5)** missing;
**(6)** blocked by infrastructure or budget.

---

## 0. Bottom line

1. **There are two disjoint systems, not one SWM [S].**
   - **ServeLearnBench (SLB).** `adapters/servelearn.py::SWMMethod` imports only `store` and `llm` (servelearn.py:37-38).
     It never touches `learner.py`, `agent.py` or `skills.py`.
     - It is a prompt-only rule learner with an LLM-free map and a free-text agenda.
     - It updates once per block of 12 episodes.
     - It renders one context text, the same for every task.
   - **AutomationBench (AB).** `harness.py` + `learner.py` + `agent.py` + `skills.py` form the only path with skills,
     surprises and retrieval.
     - It ran once: `ab_pilot_swm_s0`, 12 + 12 tasks.
   - Every result in REPORT §0–§4.6 comes from the SLB path.
2. **Demonstrated end-to-end (1), all on SLB.** Rule-level knowledge acquisition from scalar feedback (A); rule
   revision with dated supersession and retention (F); persistence across real container restarts (I); LLM-based rule
   consolidation (G, rules only); builder/executor separation through transplants.
3. **Partly there (3).**
   - Executable skills (C): synthesised and stored, executed once on a new task; never validated.
   - Composition (D): composite skills synthesised, never run.
   - Prediction (B): post-hoc error-pattern matching only.
   - Retrieval (H): BM25 over rules on AB only.
   - Integrated loop (J).
4. **Missing (5).** In-task learning (E): the SWM never changes during an episode. Prediction of action consequences
   before acting (part of B). Capability scoping. Rollback as an operation.
5. **The skill "sandbox" is not a sandbox [V].** A skill that passes the validator can:
   - write files anywhere;
   - run subprocesses (as root);
   - open sockets;
   - read the API-key environment;
   - loop forever, by defeating the line budget;
   - allocate unbounded memory;
   - swallow its own postcondition failures;
   - call actions it never declared;
   - **rewrite the world model that is running it** (forge its own `validated` status, rewrite rules) with no changelog
     entry.

   All of these were shown with local probes (§4).
6. **Doc claims contradicted by code or artefacts (§6).** The most material one: REPORT §4.7 says no skill "passed the
   replay admission gate". In `ab_pilot_swm_s0` the gate was **not enabled** (condition `swm`, `learner_kwargs {}`). All
   6 synthesised skills went straight into the store and were offered to the acting agent as "tested procedures".

---

## 1. What runs where (call graph from source, not docs)

| component (file:line) | SLB path (`SWMMethod`) | AB path (`harness.Run` → `learner.Learner` / `agent.run_episode`) | exercised in a real run? |
|---|---|---|---|
| store `SWM.apply` / changelog (store.py:132-165) | yes | yes | yes, both |
| store `retrieve_rules` BM25 (store.py:186-208) | **no**: context is the top 30 by confidence (servelearn.py:564) | yes (agent.py:93, learner.py:267, :405) | AB pilot only |
| map, LLM-free statistics | `_learn_map` (servelearn.py:347-388) | counters (learner.py:214-226) plus an LLM summary for novel actions or errors (:227-256) | both |
| rule learner | `_learn_rules` / `_apply_edits` (servelearn.py:397-544) | `_learn_rules` / `_apply_rule_edits` (learner.py:265-357) | both |
| consolidation | every 8 blocks (servelearn.py:546-558) | every 10 episodes or above 60 rules (learner.py:191-195, 359-368) | SLB yes; AB: one call, returned nothing (budget, §2-G) |
| experiment agenda | yes (servelearn.py:399-414, 575-579) | **none** | SLB |
| change verification (swm_v2) | opt-in (servelearn.py:416-442, 470-475) | none | SLB, budget-confounded runs only |
| crash restore | `_RestoreMixin` (servelearn.py:177-232) | **none** (run_ab.py has no resume) | SLB |
| skill synthesis | none | `_learn_skills` (learner.py:383-443) | AB pilot (6 skills) |
| skill replay gate | none | opt-in `_replay_gate` (learner.py:435-439, 445-468); harness `_replay` (harness.py:258-263) | **never** (unit test only) |
| skill runtime | none | `SkillRuntime` (skills.py:114-204) via agent.py:207-212, :252-265 | AB pilot, 1 call |
| map surprise | none | `_map_surprise` (agent.py:296-307) | AB pilot (2–34 surprises per episode) |
| SWM prompt rendering | `_render` (servelearn.py:561-593) | `render_swm` (agent.py:89-127) | both |

Tests (ran here [V]): `tests/test_skills_store.py` and `tests/test_harness.py` pass, 14 tests (swm venv);
`tests/test_servelearn_adapter.py` passes, 12 tests (servelearn venv); `tests/test_cam2_bridge.py` passes, 2 tests.
That is 28 tests in total, all passing.

---

## 2. Phase II acceptance criteria A–J

| ID | criterion | status | evidence (short) |
|---|---|---|---|
| A | autonomous knowledge acquisition | **(1)** for prompt rules on SLB; (3) overall | `slb_b2eq_swm_s0` (held out): test Hidden 83.3 vs Blind 23.1 (`slb_b2_blind_s0`). Unseen *mechanisms* (F4) never tested |
| B | predictive world modelling | **(3)** | rules carry WHEN/THEN with evidence; no prediction before acting; no predicted-vs-actual log; SLB path has no surprise signal at all |
| C | executable skill acquisition | **(3)** | 6 LLM-written skills stored in the AB pilot, 1 executed on a new task; validation never ran; no skill ever reached `validated` |
| D | composition / higher abstractions | **(3)** | runtime composition unit-tested; 2 composite skills synthesised, never executed; no library refactoring |
| E | in-task learning | **(5)** | no code path updates the SWM during an episode (AB) or a 12-episode block (SLB) |
| F | knowledge revision | **(1)** on SLB, with caveats | 6 dated supersessions in `slb_b2eq_swm_s0`; retention chain 100 → 100; evidence is LLM-asserted |
| G | knowledge compression | **(3)** | SLB rules consolidated (active rules 4–9); AB consolidation never succeeded; no compression objective; evidence truncated |
| H | scalable retrieval | **(3)** | BM25 rules (AB only, 39 rules); map and skills not relevance-selected; SLB injects one fixed text; no pull tool |
| I | persistence across restarts | **(1)** on SLB; (3) on AB | `[restore] 45 blocks restored …` after real container restarts; AB has no resume |
| J | integrated learning loop | **(3)** | two partial loops (SLB and AB) that share only the store |

### A. Autonomous knowledge acquisition: (1) for SLB rules; (3) overall
- **Acquire by experience [A].** `results/slb/slb_b2eq_swm_s0/memory/learning_log.jsonl`:
  - 45 blocks, 0 without an update.
  - Edits: 22 add, 71 revise, 111 support, 6 change, plus 9 consolidation edits.
  - Final active rules (`memory/swm/swm.json`): R0030–R0035. Example: the new-payee escalation threshold, bracketed by
    cited stream positions.
  - Source: the hidden policy is never read by the learner (fences tested in `tests/test_servelearn_adapter.py::test_fences`).
- **Persist [A].** `swm.json`, 45 per-block snapshots, changelog.
- **Apply to unseen situations [A].**
  - Test tasks are unseen instances of seen mechanisms: test Hidden 83.3 (`summary.json`) vs Blind 23.1.
  - The counterfactual exam (eval only, `src/swm/eval/slb_exam.py`) asks about attribute combinations and amounts that
    never occurred. Score 72.2 vs notes 72.0 (REPORT §0).
- **Missing.**
  - Unseen *mechanisms* (G-critique F4, split R9-iii) were never built.
  - Acquisition latency is one 12-episode block.
  - Knowledge is free text that the acting LLM interprets; nothing in it is executable or checkable.
  - On AB, 39 rules (7 supported) were acquired, but their effect is unmeasured (2 discordant tasks, p = 0.5).

### B. Predictive world modelling: (3)
- **Have.**
  - Evidence-backed mechanisms: `Rule.when/then`, `evidence_for/against` (store.py:55-73).
  - On AB, map error modes `{pattern, cause, fix}` (learner.py:501-511).
  - A rule-based check after each primitive action (agent.py:296-307): unknown action → "novel"; error not matching a
    stored pattern → "surprise".
  - Surprises are fed into the rule prompt (learner.py:273, 87). Exercised in `ab_pilot_swm_s0` (2–34 per episode,
    `episodes.jsonl` `n_surprises`).
- **Missing.**
  - Nothing predicts consequences of a *candidate* action before it runs. The surprise check runs after execution and
    only on error strings.
  - No prediction of state change, return values or the grader's verdict.
  - No predicted-vs-actual record, and no prediction-accuracy metric over time.
  - On SLB there is no surprise signal at all; revision is driven only by the LLM reading scores.
  - The exam is evaluation-side and graded against the hidden policy. F11 fails: +0.2 [−12.2, 12.0].

### C. Executable skill acquisition: (3)
- **Discover / synthesise / store: done in a real run [A].**
  - `results/ab_pilot_swm_s0/learning_log.jsonl`, episodes 3, 5 and 12: 2 skills each.
  - `memory/final/swm.json` holds 6 restricted-Python skills (12–34 lines): `select_actionable_email`,
    `file_asana_task`, `add_emails_to_google_ads_user_list`, `sync_hubspot_contacts_to_google_ads_list`,
    `create_verified_gmail_draft`, `draft_intercom_auto_responses`.
  - All were written by the LLM; none was hand-authored.
- **Executed later on a new instance without per-step LLM reasoning: once [A].**
  - `trajectories/test_0012_sales_create_draft_reply.json`, step 35: `skill__create_verified_gmail_draft` ran 3
    primitive actions (`base64_encode`, `api_fetch` ×2) and passed its own `check()`s.
  - The task scored 0.0, so the run cannot be credited.
  - The skill came from a different learning task (`support.intercom_auto_response_drafts`).
- **Validate: never happened in any run [S/A].**
  - The replay gate is opt-in (`LearnerConfig.replay_gate=False`, learner.py:57). The pilot used condition `swm` with
    `learner_kwargs {}` (`manifest.json`; `experiments/ab_pilot_launch_1000.sh`; run_ab.py:32). `swm_gated`
    (run_ab.py:39) has never run. No learning-log row has a `skill_gate` key.
  - Promotion candidate → validated (learner.py:376-378) needs a skill call inside a *passing learning* episode. There
    were 0 skill calls in 12 learning episodes, although 2–6 skills were on offer.
  - No skill is `validated` in any artefact: `ab_pilot_swm_s0`, `ab_smoke_swm`, `smoke-toy`.
- **Unvalidated candidates are executable.** `active_skills` includes candidates (store.py:180-184), and the agent is
  told they are "tested procedures" (agent.py:117).
- **The gate itself is weak even when on [S].**
  - It compares *sets of action keys* (method + normalised URL, learner.py:460-464; automationbench.py:160-173), not end
    state. A skill that writes different records through the same endpoint passes.
  - It replays on the source task only, never on a new instance.
  - `replay_args` are not stored in the log.
- **Budget [A].** The skill learner hit its 8,000-token budget on 4 of 7 calls (cost ledger, purpose `learn_skills`).

### D. Skill composition / higher-level abstractions: (3)
- **Runtime composition** (skills.py:157-175): other skills are callable by name, nested calls are counted and share
  the action budget. Unit-tested (`test_skills_store.py::test_precondition_and_composition`).
- **Synthesised in a real run [A].**
  - `sync_hubspot_contacts_to_google_ads_list` calls `add_emails_to_google_ads_user_list`.
  - `draft_intercom_auto_responses` calls `create_verified_gmail_draft`.
  - Neither composite was ever executed (`n_runs` 0; the one skill call in the test was a leaf).
- **Missing.**
  - Library refactoring: extracting shared sub-procedures, rewriting callers.
  - An abstraction hierarchy, or skills parameterised over map or rule entries.
  - Any "higher-level abstraction" of experience other than rule `merge` (see G).

### E. In-task learning: (5)
- **AB [S].** `run_episode` builds the SWM digest once, before the first turn (agent.py:188-199). Learning runs only
  after the episode (harness.py:265-276). Surprises are detected mid-episode (agent.py:270) but used only afterwards.
- **SLB [S].** `context()` is deliberately frozen until the next `update()` (servelearn.py:283-285). An experience is
  usable at the earliest 1–12 episodes later, never within the task.
- **Constraint (S, F1 report).** The official SLB `Method` interface gives no per-step hook. Within-episode learning on
  SLB would need a custom agent wrapper; hermit's `examples/servelearnbench/utils/agent/agent.py:113`
  `ServeLearnBenchAgent` is the pattern.
- **Not done anywhere:** NeoCognition's "used from the next action on" (A_neocognition §2.4).

### F. Knowledge revision: (1) on SLB, with caveats
- **Detect and revise with evidence [A].** `slb_b2eq_swm_s0` has 6 `change` edits (blocks 3, 7, 10, 12, 32, 37; e.g.
  R0003 → R0008, R0014 → R0033).
  - The old rule is retired with `superseded_by` and kept; the new one carries `valid_from` and the cited `t` values
    (servelearn.py:476-490).
  - `slb_b2eq_swm_s1` / `_s2` have 7 changes each; `slb_b1eq_swm_s0` has 4 changes and 1 contradict.
- **Preserve unaffected knowledge [A].** `results/slb_chain/slb_chain_b1r1_swm_ds_s0/summary.json`: banking_l1 W3
  Hidden 100 → 100 after learning retail_l1 (rules are domain-scoped, servelearn.py:444-447). One seed, DeepSeek with a
  12k learner budget.
- **Caveat 1: evidence is LLM-asserted [S].**
  - `support` and `contradict` are ops the LLM emits, with evidence it cites. The code only counts them and flips the
    status (servelearn.py:523-535; learner.py:341-355).
  - Whether the episode *followed* the rule is never checked. I checked the cited evidence against `rows.jsonl`:
    2 of 207, 2 of 224 and 0 of 196 support-cited episodes actually scored below 100 (b2eq s0, s1, b1eq s0) [V].
    Citations are accurate; "followed" is unverified.
- **Caveat 2: mechanical verification is opt-in [S/A].** Change-claim verification (swm_v2) ran only in the
  budget-confounded `slb_b2_swmv2_s0/_s1` (4 `rejected_change` in s1).
- **Caveat 3: known failure.** Misattributed change claims (spec §4.7).
- **Caveat 4: no conflict detection [A].** Overlapping active rules coexist: R0030, R0034 and R0035 in
  `slb_b2eq_swm_s0` all encode the same daily cap.

### G. Knowledge compression: (3)
- **SLB [A].**
  - Consolidation every 8 blocks: 9, 13 and 14 consolidation merge/retire edits in b2eq s0, s1 and s2.
  - Active rules stay between 4 and 9.
  - Injected context is 1.3k–2.4k tokens in b2eq s0 (`context_tokens` in its learning log).
- **AB [A].** The one consolidation call (episode 10) spent its whole 8,000-token budget on reasoning and returned
  nothing (cost ledger). Memory grew to 26.8k tokens, 17.8k of them map; the map is never compressed.
- **Missing [S].**
  - No compression *objective*: only caps (`max_rules_active` 60, learner.py:52; render cap 30, servelearn.py:241) and
    a prompt.
  - Exceptions are kept only if the prompt is obeyed.
  - Evidence is truncated, not compressed: last 20 or 30 ids (servelearn.py:509-510, 527, 532; learner.py:322-323,
    345, 350). Final rules in b2eq s0 sit at the cap of 20.
  - Skills and map entries are never consolidated.

### H. Scalable retrieval: (3)
- **AB [V/A].**
  - BM25 over rule text + tags, k = 15 (store.py:186-208; agent.py:93).
  - The map is the 40 most-called entries regardless of the task (agent.py:100-102). All skills are listed.
  - All 12 checkpoint-12 test tasks injected 5,744–5,990 tokens against the 6,000-token bound
    (`swm_prompt_tokens`). The full digest I re-rendered for one task is about 6.75k tokens.
  - It is enforced by deleting the *middle* line repeatedly (agent.py:123-126), so trimming is positional, not by
    relevance.
  - Reproduced locally for `sales.create_draft_reply`: 15 of 39 rules selected by BM25; 33 of 40 map lines kept after
    7 middle lines were dropped; 6 of 6 skills.
- **SLB [S].** No retrieval at all. `context()` returns one text for every task (servelearn.py:283-285): rules sorted
  by confidence, top 30 (:564). The task instruction is ignored, and rule `tags` are never set on SLB.
- **Missing.**
  - A pull tool (hermit's `wm(search/recall)` pattern).
  - Relevance selection for map and skills.
  - Any test above 39 rules.
  - A retrieval-quality metric.

### I. Persistent expertise across process restarts: (1) on SLB; (3) on AB
- **SLB [A].** The store is saved after every block, with a snapshot (servelearn.py:316-317).
  - After a container restart, `--restore-memory` fast-forwards the logged blocks without LLM calls.
  - It asserts that the restored state renders exactly the logged context (servelearn.py:206-224).
  - Exercised for real: `results/slb_chain/slb_chain_b1r1_swm_ds_s0/stdout.log` ("[restore] 45 blocks restored …",
    "[restore] 44 blocks …"); `slb_b2_swm_s0/_s1` (31 and 30 blocks); `slb_b1_swm_pro_s0`.
  - Dry-run checker: `scripts/slb_restore_check.py`.
- **AB [S/A].**
  - The SWM, including skill source code, is saved only at checkpoints and at the end (harness.py:278-303).
  - `run_ab.py` has no resume or `--swm-init`.
  - Bug: `SWM.save` writes the changelog and then clears it (store.py:258-261). `memory/final/changelog.jsonl` in
    `ab_pilot_swm_s0` is empty, while `ckpt_0012/` holds 274 lines.

### J. Integrated learning loop: (3)
- **Two partial loops.**
  - SLB: map + rules + agenda, per block, no skills, no prediction, no retrieval.
  - AB: map + rules + skills, per episode; no agenda, no change verification, no restore, no exploration.
- No single loop runs every component on one benchmark, and none updates in-task.
- REPORT §2 describes them as one system.

---

## 3. The brief's other mechanisms

| mechanism | status | evidence and what is missing |
|---|---|---|
| Map of the software | **(1)** | AB: 95 endpoint-keyed entries (30 with effects, 30 with error modes, 28 with `depends_on`, 67 with preconditions), `ab_pilot_swm_s0/memory/final/swm.json`. SLB: 10 tool entries plus `workflows_by_domain`, LLM-free (`slb_b2eq_swm_s0/memory/swm/swm.json`). Missing: state-transition content; organisation per record or screen; use of the map for prediction (B) |
| Business knowledge | **(1)** | typed `Rule` (kind, when/then, evidence, status, `valid_from`, domain), SLB runs above. Provenance is stream positions, not record addresses |
| Executable DSL skills with pre/postconditions and exception handling | **(3)** | Dialect: `call`/`require`/`check` (skills.py:1-27). The 6 synthesised skills use `require` 2–6 times and `check` 0–3 times; **none has try/except**. Preconditions are not enforced to come before writes (`add_emails_to_google_ads_user_list` calls `require` after its POSTs). Postconditions are advisory: a skill can catch its own `check` failure (§4). No recovery built from the map's `{pattern, cause, fix}` |
| 14-step learning loop | **(3)** | see §3.1 |
| Compression objective | **(4)** | the idea is in README ("compressive symbolic world model") and spec §3.1. Code has only caps and a consolidation prompt; no objective is computed or optimised |
| Sandboxed skills, scoped capabilities, resource limits | **(3)**; scoping **(5)** | in-process AST filter, action budget and line budget, unit-tested (2). Broken on every axis by local probes (§4). No per-skill capability scope: `call()` reaches every adapter action (skills.py:136-144). Every AB skill's `uses` is just `api_fetch` |
| Experiment / exploration agenda | **(1)** on SLB (free text); machine-checkable form **(4)**; AB **(5)**; task-independent exploration **(5)** | `memory/swm/experiments.json` in every SLB SWM run, up to 6 items rendered to every episode (servelearn.py:575-579). Spec §4.9's checkable situations and map-generated "try next" are marked "not yet implemented". The AB learner has no agenda. No EarlyExperience-style exploration |
| Contradiction handling | **(1)** LLM-driven on SLB; mechanical check (3) | `contradict` → `refuted`; `change` → supersede (servelearn.py:470-490, 531-535). Mechanical verification is opt-in (swm_v2). No write-time conflict detection between active rules |
| Versioning / rollback | versioning **(1)**; crash restore **(1)**; rollback **(5)** | version counter, changelog with before/after (store.py:132-165), per-block snapshots (SLB). No `rollback(version)` or undo of a harmful update. Several mutations bypass `apply()` and leave no changelog entry (§7) |
| Teacher / executor separation | **(1)** for prompt memory; skills **(5)**; F2 **(6)** | separate `learn_llm` / `exec_llm` everywhere. Transplants GLM-built → DS-executed (`results/slb/slb_b1_tx_*`); DS-Pro builder (`slb_b1_swm_pro_s0`). Small-builder vs strong-builder matrix not run (budget) |
| CAM integration | **(3)** | bridge 1 (`adapters/cam2.py:57-119`) unit-tested on the CAM2 fixture (2 tests). Bridge 2 `export_bc_jsonl` (cam2.py:122-133) is called by no test and no run. No CAM-side converter, no CAM training run |

### 3.1 The 14-step loop: a reconstruction [I], step by step

| # | step (reconstructed from the blog loop work → learn → consolidate → use and the Phase II criteria) | status |
|---|---|---|
| 1 | perceive task and state | (1) both paths |
| 2 | retrieve the relevant slice of the SWM | (3), see H |
| 3 | predict consequences of candidate actions | (5) |
| 4 | choose a skill or primitive actions (route run/adapt/skip) | (3): the LLM picks among tools; no router |
| 5 | execute under a sandbox with pre/postcondition checks | (3), see §4 |
| 6 | compare predicted with observed; flag surprise | (3): error strings only, AB only |
| 7 | record transition and evidence with provenance | (3): counters and ids; skill-internal actions are not persisted (§7) |
| 8 | update map and knowledge in-task | (5) |
| 9 | receive outcome feedback | (1) |
| 10 | explain the outcome / form a hypothesis | (1): LLM learner (both paths) |
| 11 | design an experiment or explore to disambiguate | (3): SLB free-text agenda only |
| 12 | revise / contradict / supersede, versioned | (1) on SLB |
| 13 | synthesise, validate and repair skills | (3), see C |
| 14 | consolidate, compress, persist (and roll back) | (3): consolidation and persistence yes; objective and rollback no |

---

## 4. Sandbox: what `skills.py` really enforces

### 4.1 Design as written [S]
- Same-process `exec` of a validated AST (skills.py:163-177) with `__builtins__` = a whitelist (:38-44).
- The validator rejects imports, global/nonlocal, classes, async/yield, attributes starting with `_`, and some names
  (:89-111).
- A per-run action budget: 40 calls (:137-138).
- A per-run line budget: 200,000 traced lines, via `sys.settrace` (:183-203).
- The module docstring is honest: "not a security boundary against a hostile model" (:26-27). REPORT §2 and spec §3 call
  it a sandbox.

### 4.2 Probes [V]
Run: `bash swm/archaeology/raw/P2_audit/run_probes.sh`; output in `probe_results.jsonl`. Each probe is a skill source
that **passes `validate_skill_source`** and is run by `SkillRuntime` exactly as `agent.py` runs it.

**The escape primitive.** A generator expression's `.gi_frame.f_back.f_back.f_globals` is the global namespace of
`skills.py`, which holds the real `sys` and `builtins`. None of these attribute names starts with `_`, so the validator
lets them through.

| probe | result | consequence |
|---|---|---|
| `import os` (control) | rejected | the documented guard works for direct imports |
| file write outside any temp dir (`B.open(path, "w")`) | **succeeded**: file created with content | no filesystem confinement |
| subprocess (`B.getattr(B, "__import__")("subprocess").run(["id","-u"])`) | **succeeded**, uid **0** | arbitrary commands, as root |
| environment | **readable**: `DEEPSEEK_API_KEY` and `OPENROUTER_API_KEY` present (names only checked; values never printed) | a learned skill can read the keys, and through `sys.modules['swm.llm']` it could spend [I, not tried] |
| `"{0.gi_frame.f_globals}".format(g)` with no escape helpers | **leaks** the runtime namespace as a string | `str.format` attribute walking bypasses the AST filter |
| network (TCP to a 127.0.0.1 listener) | **connected**, payload received | no network isolation |
| infinite loop, after catching the budget `SkillError` once | **unbounded** (killed by `timeout 10`, exit 124) | CPython removes a trace function that raises, so one `except Exception` disables the line budget |
| `sum(range(3e8))` with `max_lines=1000` | **completed** in 2.7 s | work inside C builtins produces no line events |
| memory `[0] * 1e8` | **succeeded**, RSS 14 → 777 MB | no memory limit (a MemoryError appears only under an external `prlimit --as`) |
| `check(False)` inside `try/except SkillError` | skill returns "reported success" after a write | postconditions are advisory |
| skill calls `delete` while its stated purpose is lookup | executed | no capability scoping |
| `forge_probe.py`: a skill run through `agent.run_episode` | its own status became `validated` with `n_ok` 100; rule R0001 was rewritten; R9999 was injected; **0 changelog entries** | an executed skill can rewrite the world model and its own admission record without trace |

### 4.3 Isolation primitives available here [V] (`isolation_primitives.out`)

**Unavailable.**
- bubblewrap: absent, and its install was previously denied.
- Docker: the CLI is installed but the daemon is not reachable (`/var/run/docker.sock` missing).

**Work.**
- `unshare --user --map-root-user --net --pid --mount --fork --mount-proc`: network unreachable; pid 1 in the namespace.
- tmpfs over `/home`, `/root` and `/tmp`; read-only bind remount (`mount -o remount,bind,ro`) refuses writes.
- `env -i` + `python3 -I`: a child sees 4 environment variables.
- `prlimit --as`: MemoryError.
- `prlimit --cpu=1`: a busy loop is killed (exit 137).

**Pitfall (the `/usr/evil` incident).** A user namespace alone does **not** protect the filesystem here, because the
mapped uid 0 is the real root. A skill child needs read-only remounts of everything except a private tmpfs. Running as
an unmapped uid fails (`setpriv --reuid=65534`: EINVAL).

---

## 5. Mechanisms implemented but never exercised by a benchmark run

**Never called by the SLB adapter** (`SWMMethod` imports only store and llm, servelearn.py:37-38):
- all of `learner.py`: `Learner.learn` :178, `_learn_map` :202, `_learn_rules` :265, `consolidate` :359,
  `_learn_skills` :383, `_replay_gate` :445;
- all of `agent.py`: `render_swm` :89, `skill_tool_schemas` :130, `run_episode` :165, `_map_surprise` :296;
- all of `skills.py`: `validate_skill_source` :89, `SkillRuntime` :114;
- in `store.py`: `retrieve_rules` :186, `Skill` :84, `active_skills` :180, `SWM.copy` :274.
- `MapEntry.summary/effects/preconditions/depends_on` (store.py:41-47) are never filled on SLB.
- `Rule.tags` is never set on SLB.
- The docstring "skills rendered as procedures" (servelearn.py:19) has no code behind it.

**On the AB path, never exercised in a real run** (only `ab_smoke_swm` and `ab_pilot_swm_s0` exist, both condition `swm`):
- replay admission gate: learner.py:435-439, :445-468; `Run._replay` harness.py:258-263. `replay_fn` is installed on
  every learning episode (harness.py:266-267) and never used;
- paired synthesis, `skill_pair_jaccard`: learner.py:390-401;
- skill lifecycle validate/retire: learner.py:371-381;
- execution of composite skills: skills.py:157-161;
- the surprise path for skill pre/postcondition failures: agent.py:260. The one skill call succeeded;
- map learning from skill-internal actions: learner.py:207-210. No skill ran in a learning episode;
- R5 ablation `skills_as_markdown`: agent.py:192-197, run_ab.py:37;
- R4c `notes_skills` / `notes_skills_gated`: harness.py:88-113, run_ab.py:31 and :40;
- `domain_scoped` on AB: learner.py:54, :266, :283;
- AB consolidation: learner.py:359-368. Called once; returned nothing;
- AB baselines `NotesMemory` and `EpisodicRAG`: baselines.py:77-177. Only the fake-LLM unit test;
- repeated evaluation, `repeats > 1`: harness.py:221-249. There was no variance control in the pilot;
- CAM2 `CAM2Adapter`: fixture test only. `export_bc_jsonl` is called nowhere.

**On the SLB path, implemented but not in any reported run:**
- `--learn-retries` (servelearn.py:252, 596-614);
- ablations `swm_noexp`, `swm_rules` and `swm_map` (run_slb.py:178-183);
- `verify_changes` (swm_v2): only budget-confounded runs.

---

## 6. Doc claims contradicted by code or artefacts

1. **REPORT.md:59 and :487, LEDGER.md:272, STATUS.md:13.**
   - **Claim:** "none passed the replay admission gate" / "0 admitted by the replay gate".
   - **Fact:** the gate was disabled in `ab_pilot_swm_s0`; there is no `skill_gate` record. All 6 skills were admitted
     to the store as candidates and exposed as tools.
   - **Correct reading:** 6 skills admitted without a gate; 0 validated by use; 1 executed (task failed).
2. **REPORT.md:91 ("sandboxed skill runtime") and ARCHITECTURE_SPEC.md:64 ("SkillRuntime sandbox").** Contradicted by
   §4.
3. **ARCHITECTURE_SPEC.md:73-75.**
   - **Claim:** supported only after passing episodes "in which it was followed … LLM output alone never validates a
     rule".
   - **Fact:** the status flips after the LLM cites passing episodes (servelearn.py:526-530; learner.py:344-348).
     Adherence is never checked.
4. **agent.py:117.** Tells the acting model that skills are "tested procedures". In the pilot every skill was an
   untested candidate with 0 runs.
5. **agent.py:123.** The comment says the trim starts "from the end of the map section first". The code pops the middle
   element of the whole digest.
6. **learner.py:10-13.** The docstring says proposals are executed "when the adapter allows a safe dry run". That
   happens only with the opt-in gate.

---

## 7. Other defects found in passing [S unless marked]

- **Changelog split across directories.** `SWM.save` clears the in-memory changelog after writing it to the given
  directory (store.py:258-261). Checkpoint and final directories therefore each hold only part of the history
  ([A]: `ab_pilot_swm_s0` final 0 lines, ckpt_0012 274 lines).
- **Mutations that bypass `apply()`, so there is no changelog entry:**
  - skill run statistics (agent.py:284-293);
  - map counters (learner.py:220-226; servelearn.py:357-376);
  - `superseded_by`, set *before* the retire is logged (learner.py:333; servelearn.py:487, 520);
  - `evidence_against` on a rejected change claim (servelearn.py:473).
- **Skill-internal actions are not persisted.** Trajectories keep only action names. `Step._actions` is attached with
  `setattr` (agent.py:265) and dropped by `dataclasses.asdict` (harness.py:215-216), so what a skill did, and with
  which arguments, is not auditable after the run.
- **Gate compares sets, not state.** The replay gate compares action-key sets, not world state (learner.py:460-464).
  `is_write` treats any non-GET method as a write (automationbench.py:171-173).
- **Skill parameter types are guessed.** They are inferred from description text (agent.py:133-136); every parameter
  without "int/float/list/dict" in its description becomes `string`.
- **The renderer contradicts spec §4.10.** It still says SUPPORTED rules override the documents (servelearn.py:566-569),
  although §4.10 recommends "documents first".

---

## 8. Prioritised engineering gap list

Size: **S** < 1 day / < 200 LOC; **M** 1–3 days / 200–600 LOC; **L** > 3 days. Costs are DeepSeek-Flash at observed
rates:
- AB ≈ $0.03 acting + $0.02 learning per task;
- SLB banking_l2 SWM stream ≈ $0.9–1.0 ($0.23 of it learning);
- banking_l1 ≈ $0.35.

The team has ≈ $1.6 of DeepSeek left in total. **Every end-to-end validation larger than one small pilot is
budget-blocked (6).** Each gap below therefore has a $0 offline check first.

### P0: correctness, safety, and the criteria that cannot otherwise be claimed

| # | gap (criteria) | what to build | reuse | size | paid validation |
|---|---|---|---|---|---|
| P0-1 | Real skill isolation, scoped capabilities, resource limits (sandbox; C) | Run each skill in a child `python3 -I` under `unshare -U -r -n -p -m --fork --mount-proc` with: read-only remount of `/`; tmpfs `/tmp`, `/home`, `/root`; `env -i`; `prlimit --as --cpu --nofile --nproc`; a wall-clock timeout. `call()` becomes JSON-RPC over pipes to the parent, which owns the environment and enforces: a per-skill allowlist of action keys (from the map and the source episode, read/write class); action and write budgets; postcondition results recorded parent-side, so a skill cannot swallow them. Keep the AST filter as a second layer, and add blocks on `gi_*/f_*/tb_*/cr_*/co_*` and `format/format_map`. The SWM object never enters the child | hermit `hermit/adapter/templates/mwm/mwm_core/sandbox.py:129-200` (`bwrap_command`, `run_sandboxed`: clearenv, `RLIMIT_AS`, timeout, result caps, import whitelist; Apache-2.0 @95164814). Replace the bwrap prefix with the unshare/mount/prlimit sequence verified in `raw/P2_audit/isolation_primitives.sh` | M | **$0**: turn `raw/P2_audit` probes into regression tests; replay AB pilot skills LLM-free |
| P0-2 | Skill admission and lifecycle actually on (C, D) | (a) Gate on by default whenever skills are executable; candidates get only an `adapt` route (shown as text) until admitted. (b) State-diff gate: compare `ABEnv.world` after replay with the recorded episode's end state on the touched records, not action-key sets. (c) Store `replay_args`. (d) Per-skill regression set re-run on every revision. (e) Validation on ≥ 1 *other* instance (practice arguments) before `validated`. (f) Repair counter; delete on the third failure and fall back to prose. (g) Router run / adapt / skip | CUAWright SF (MIT @35dbcf3): `skill_factory/update.py:82 _replay`, `:148 _save_examples` (lift the 12-example cap), `gate.py:67 gate`, `route.py:127 route`. hermit `mwm_core/capabilities.py:45 run_test`, `agent/evolver/methods/mwm/isolated.py:30 admit`. SkillWeaver (MIT @f2a63d6) `skillweaver/explore.py` (propose → practice). ASI (CC BY-SA, design only) | M | $0 offline: replay the 7 successful `ab_pilot` learning trajectories in fresh `ABEnv`s; the official grader runs only on the evaluation side. Real gated pilot 12 + 12 ≈ $1.2 (fits once, not evidence). A variance-controlled test (24 + 24, repeated checkpoint 0, 2 arms) ≈ $5–8: **(6)** |
| P0-3 | One integrated loop with in-task learning (E, J) | A single loop object on AB that runs map, rules, agenda, skills, gate and retrieval. Per action: an LLM-free map update (port servelearn.py:347-388), surprise records, and provisional in-episode rules promoted or dropped at the outcome. Re-render the digest each turn (agent.py:188-199 becomes per-step). SLB stays on the official protocol (block feedback); in-task use there needs a custom agent wrapper | hermit `examples/servelearnbench/utils/agent/agent.py:113 ServeLearnBenchAgent` (custom wrapper adding tools); hermit `meta/` docket ≈ agenda | M–L | $0 with scripted fakes. Real AB 12-task demonstration ≈ $0.6–1.2 (fits once) |
| P0-4 | Predicted-vs-actual accounting and checkable rules (B, F) | (a) Map as a transition record per action key: features → outcome class, return schema, write/no-write, touched record types (LLM-free). (b) Before each primitive or skill call, a prediction from the map; after it, a prediction/outcome log and an accuracy-over-time metric; surprise = mismatch. (c) Rules with machine-checkable `when` constraints over map fields (spec §4.9). Then LLM-free support/contradict: did the episode match the constraint, take the prescribed decision, and pass? Conflict detection between active rules with overlapping constraints | EarlyExperience @f39f970 outcome classes (MIT; see C report, do not open `envs/appworld/.env`); WorldCoder @9d9fc8d (MIT), poe-world @b499fb1 (MIT), code-world-models @e17e787 (Apache-2.0), all present in `/home/user/swm_ext` but not audited by me; hermit `drift:` lines and `last_confirmed_t` | L | $0: prediction accuracy on recorded traces (`results/slb/slb_b1*/rows.jsonl`, `slb_b2*/rows.jsonl`, AB trajectories). A learner that emits constraints ≈ $0.25–0.35 learning per banking_l2 stream (≈ $1 with acting) |
| P0-5 | Correct the claims in §6 | edit REPORT/spec/STATUS/LEDGER (lead architect) and the agent prompt string ("tested procedures") in `swm2` | — | S | $0 |

### P1: required for the criteria, after P0

| # | gap | what to build | reuse | size | paid validation |
|---|---|---|---|---|---|
| P1-1 | Scalable retrieval (H) | SLB: `context(task)` selects rules and agenda items whose constraints match the instruction (still pure, allowed by the `Method` interface). AB: relevance-ranked map and skills under the budget, dropping the lowest-scoring items rather than the middle line. Optional pull tool (`search/read/recall`) through a wrapper. Synthetic scale test (≥ 1k rules) | hermit `mwm_core/wm_tools.py:233 catalog`, `:356 _search`, `brief.py`; keep `store.retrieve_rules` (BM25) as the backend | M | $0 offline recall on recorded memories and dev-scenario instructions. End-to-end ≈ $1 per SLB stream |
| P1-2 | Compression objective (G) | objective = tokens(SWM) + λ·(mechanical errors on stored evidence). Accept a consolidation edit only if regression on stored evidence episodes does not drop (needs P0-4). LLM-free compression of the AB map (group by service; share schemas). Full evidence index kept outside the prompt instead of truncating to 20 | SkillWeaver `knowledge_base/knowledge_base.py:149 KnowledgeBase` (versioning, merge) for skills | M | $0 plus consolidation calls (≈ $0.02–0.05 each) |
| P1-3 | Composition and abstraction (D) | Mine shared sub-sequences across *admitted* skills; synthesise helpers; rewrite callers; re-admit through the regression sets. Parameterise skills over map and rule entries | SkillWeaver AST merge (above); AWM @8c0ff8c (Apache-2.0) `webarena/induce_rule.py`, `mind2web/online_induction.py` for workflow induction | M | depends on P0-2. AB validation ≈ $2–4: **(6)** |
| P1-4 | Exception handling in the DSL (brief) | An `on_error(pattern)` handler built from map `{pattern, cause, fix}`. Static check that every `require` precedes the first write `call`. Compensation hints for writes | hermit's "failure-discipline" skill text (Apache-2.0) | S–M | $0 (unit tests and recorded AB errors) |
| P1-5 | Exploration (agenda v2 and task-independent) | Checkable situations; "try next" drawn from untried (action, reason) pairs in the map (spec §4.9). On AB, LLM-free GET probing in reset worlds of **dev** tasks only, to fill map return schemas | EarlyExperience @f39f970 restore → K alternatives (MIT); ACuRL bands (no licence, re-implement only) | M | $0 for LLM-free probing; agenda v2 ≈ $1 per SLB stream |
| P1-6 | Mechanical revision by default (F) | swm_v2 change verification on; adherence check from P0-4; conflict detection at write time | `servelearn.py:416-442` logic | S | $0 replay on recorded rows and learning logs |

### P2: hygiene and second-order items

| # | gap | what to build | reuse | size | paid |
|---|---|---|---|---|---|
| P2-1 | Rollback and audit integrity | `SWM.rollback(version)` from snapshots plus changelog; all mutations through `apply()`; no changelog flush across directories; persist skill-internal actions in trajectories | — | S | $0 |
| P2-2 | AB persistence and resume | per-episode snapshot; `run_ab.py --resume/--swm-init`; restore check like `scripts/slb_restore_check.py` | `_RestoreMixin` (servelearn.py:177-232) | S | $0 |
| P2-3 | CAM bridge 2 | unit test for `export_bc_jsonl`; CAM-side `Transition(Source.TEACHER)` converter | `agentrs` `training/bc.py:106 train_bc` (per CAM_INTERFACE.md) | S | $0 (no CAM training run) |
| P2-4 | Teacher/executor for skills; F2 builder matrix | skills built by model X and run by model Y; weak-built vs strong-built | transplant pattern (`TransplantMethod`, servelearn.py:755-789) | S | ≥ $3 per pair: **(6)** |
| P2-5 | Variance control | `repeats` ≥ 2 at checkpoint 0 in every AB comparison (harness supports it, harness.py:221) | — | S | doubles test cost: **(6)** |

**Recommended order with the remaining ≈ $1.6.** Do P0-1, P0-2, P0-4(a, b) and P2-1 first; all are $0. Then spend the
budget on **one** integrated, gated AB pilot (P0-3), 12 + 12 tasks with a repeated checkpoint 0 if it fits (≈ $1.2–1.5).
Report it as a feasibility check, not evidence. Criteria C, D, E and J cannot reach status (1) with statistical support
inside the current budget.

---

## 9. What I ran, and what I could not

**Ran [V].**
- The 4 test files (28 tests pass).
- `run_probes.sh`: 12 probe lines, including the forge probe.
- `isolation_primitives.sh`.
- A local re-render of the AB checkpoint-12 memory for one test task (`render_swm`, no LLM).
- Python counts over `learning_log.jsonl`, `changelog.jsonl`, `rows.jsonl`, `episodes.jsonl` and the cost ledger of
  the runs named above.

**Not run.**
- Anything needing an LLM, by rule.
- bubblewrap: absent, and installing it is forbidden.
- Docker: the daemon is not running.
- Spending through `sys.modules['swm.llm']` from a skill: not tried, to avoid spend; it is [I].

**Data rules.**
- Not opened: held-out SLB scenarios (banking_l3, retail_l2/l3, pitch_*) and EarlyExperience `envs/appworld/.env`.
- Opened: SLB `rows.jsonl` for banking_l1 and banking_l2 runs only (development scenarios under the P2 brief); I read
  only timestamps and rewards from them.
