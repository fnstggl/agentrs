# swm2.skills: changes since the first review (4bc65de -> HEAD)

Author: skills-integration team (Phase II wave 3). Status: §1-§7 are committed (84ad46b, b327813). §8 (the
second review's blocking defects) was written after 259378a; part of it was checkpointed by the lead in the WIP
commits f50b442 and 38e9782, the rest is in the working tree (the skills team commits nothing). §1-§7 line numbers
are for b327813 and may have moved; §8 line numbers are for the working tree. Rows of §1-§5 that §8 changes say so.
§9 (the third review; ARCHITECTURE_V2 §14 R2.8b) was written on top of 005e4e1; part of it was checkpointed mid-edit
by the lead in WIP c9ece4b, the rest is in the working tree (the skills team commits nothing); it
supersedes §8 fix 6 (call sites) and the readback half of §8 fix 5, and changes §8 fix 3 (digests).
§9 was committed as 18aae9b. §10 (the fourth review's two contract gaps) is in the working tree on top of 824882b.
Do not trust this account: every row names the code and the test that exercises it.

    git diff 4bc65de HEAD -- swm/src/swm2/skills/         # 15 files, +1082 / -162

Classification relative to 4bc65de: **T** tightening (admits less), **L** loosening (admits more),
**B** bug fix, **N** neutral (no effect on what is admitted), **F** new feature (a new admission path).
Every **L** and **F** is listed again in §3 with its justification.

## 1. Review fixes 1-7 (P2_review_skills.md §7)

Numbering: rows 1-6 are the first review's fixes 1-6. The review's fix 7 is REPORTING (row 7 below). Our post
analysis, which earlier versions of this file called "fix 7", is the team's own extra tightening, now row **T7**;
the second review calls it "team's extra fix 7".

| Fix | What changed | Where (HEAD) | Class | Regression test |
|---|---|---|---|---|
| 1 | An L1/L2 case without a reference request is a pass only if at least one write was made and every write was confirmed by a read-back. Otherwise it is `inconclusive`, which never counts as a pass. | admission.py:236-258 (`confirmed`, line 251 condition, 254 verdict) | T | review_regressions.py:299 `test_S5_noop_slack_skill_never_admitted_L2_by_inconclusive_cases` |
| 2a | The call log is append-only with a hash chain. Each record carries `prev` (the sha of the raw previous line) and `hash`. `chain()` re-walks the file, and an edited, deleted, inserted or duplicate line marks itself and every later line broken. Writes take an flock. | llmlog.py:97-126 (`record`), 128-159 (`chain`) | T | review_regressions.py:414 (P5), 430 |
| 2b | Ledger cross-check. Each call records `nonce`, `msgs_sha`, `origin` and `llm_run_id`. `LedgerIndex.match` requires exactly one ledger row with the same nonce, plus run_id == the client's run id, the same purpose, equal prompt and completion tokens, and meta.msgs_sha == sha of the logged messages (`response_sha256` too, if the ledger has it). Legacy rows (written before nonces existed) need run + purpose + \|ts\| <= 2 s + tokens, with exactly one hit. A ledger row backs only one call (`_ledger_claims`). | llmlog.py:171-235; synthesis.py:176-215 (`call_logged` meta); library.py:206-237 | T | review_regressions.py:378 (P3 control), 384 (P1/P2), 391 (P4/P4b/P7), 430 |
| 2c | Library `_verify_llm` checks, in order: chain intact → status and purpose → the call's `learner_run` equals the record's → the code is in the output → `call_verdict` is "live". Otherwise the record is refused. The single exception is mechanics mode: `allow_fake=True` AND a fake-origin call AND a record marked `origin: "fake"`. A record with `origin: "fake"` is refused for a live call too. | library.py:239-283; record.py `Provenance.origin`; llmlog.py:62-69 `origin_of` | T | review_regressions.py:425 (P6), pipeline test `production SkillLibrary ... raises "fake-model call"` |
| 2d | The resynth.py revalidation shortcut is disabled (decision (b)): `revalidate()` raises, and a paid-run library is never mutated. | archaeology/raw/P2_skills_impl/resynth.py:94-106 | T | n/a (raises) |
| 3a | Lists are compared in order by default. Adapters canonicalise true sets themselves: AB MIME recipients are sorted in `parse_mime`. | equivalence.py:45 (`ordered_lists=True`), 166; ab.py:131-147 | T | review_regressions.py:323 (G8a, G8c reversed rows/columns) |
| 3b | Generated ids are tokenised per write: `<gen:KEY#N.FIELD>`, where N is the ordinal of the producing write to KEY and FIELD is the id's path in the response. **Superseded by §8 fix 3** (content-addressed; the ordinal was bypassed by creation order, N2). | equivalence.py:122-148 | T | review_regressions.py:329 (G8b swapped DM channels) |
| 4a | Literal origin is step-aware, and the earliest source wins. A value an observation showed before the agent typed it is `observation`. Before the change, `agent-arg` always beat `observation`. Only the agent's own steps count as agent-written; skill and probe args do not. | discovery.py:402-505 (`_timeline`, `_first`, `observed_first`) | T | appworld_literals.py:76, 95 |
| 4b | Substring literals. (Single instance:) a literal that CONTAINS an observed `instance_fragment` (≥6 chars with @ or a digit, or ≥12 chars with whitespace) that the agent read first is `observation`. (Multi-instance:) a literal containing a varying value that is an `instance_fragment` is a hold. | discovery.py:393-399, 495-504; static_gate.py:189-201 | T | review_regressions.py:272 (G1a, G1b: hold) |
| 4c | A zero-parameter skill with a write effect whose literals are instruction, agent-arg or observation data is held (`literals-zero-param`). | static_gate.py:174-187 | T | review_regressions.py:313 (A1) |
| 5 | After L1 passes, every declared write that is neither the unit's own catalogue id (`unit_key`) nor matched by a write executed in a passing case → reason "declared write effect(s) neither in the unit nor exercised". The record stays candidate. A composed skill's effects (`via`) are exempt, because they were admitted on their own evidence. **Superseded by §8 fix 6** (per call site; the catalogue-id exemption admitted N9). | admission.py:386-394, 427-441; `CaseResult.writes_done` 121, 262 | T | review_regressions.py:272 (G3c) |
| 6a | LT1 partial bindings, signature first (`_bind_args`). See §3 L-1: part of this is a loosening. | learner_tools.py:226-251, 280-320 | T+L | review_regressions.py:293 (G0 control) |
| 6b | Full MIME headers. `parse_mime` returns every header except to/cc/bcc/subject under `headers`, with content-type normalised, so From, Reply-To and Content-Type are compared. | ab.py:115-147 | T | review_regressions.py:272 (G1c, G2a) |
| 6c | Narrower option-flag tolerance. It now applies only to boolean/null fields the REFERENCE sends and the skill omits, at the top level of `body`, `params` or a plain tool's `args`. A field only the skill sends is never tolerated. | equivalence.py:218-242 | T | review_regressions.py:272 (G2d); units.py:149 |
| 7 | Reporting (the review's fix 7): the resynth.py revalidation shortcut raises (= row 2d); every candidate is replayed through a FRESH library (§5); paid-run libraries are never mutated. | archaeology/raw/P2_skills_impl/resynth.py:94-106; §5 | N | review 2 §3.4 "implemented" |
| T7 | (Team's extra, formerly "fix 7".) Post analysis (`dialect.post_analysis`). A check whose condition reads nothing is vacuous → reject at S. A write's `post_kind` is "readback" only if the adapter has a read-back AND a later check depends (data flow) on a READ made after the write. A check on the write's own response or on a constant gives "request-equivalence", which caps the route at advise. **Tightened by §8 fix 5** (N10a, N10b). | dialect.py:317-410; static_gate.py:82-112, 147-158 | T | review_regressions.py:272 (G4), 285 (G6a); units.py:104 |

## 2. Coordinator items (AppWorld protocol gaps)

| Item | Change | Where | Class | Test |
|---|---|---|---|---|
| 1 | The synthesis/repair prompt takes the action contract from the environment: `adapter.action_contract` if present (AppWorld: `swm2/appworld/skills_adapter.py:131`), else the HTTP form for a fetch tool, else the plain-tools form. The check guidance asks for read-backs. | synthesis.py:42-84, 256-312; repair.py:42-46, 100-101 | N (prompt only) | pipeline tests (AB form unchanged except the check guidance) |
| 2 | `SkillEnv.release(env)`, plus `release_env` (never raises). The Validator releases the case env after the audit, and the pristine and re-executed reference envs in `_audit`. `BaseSkillEnv.instruction` releases what it made. | envs.py:56, 101-136; admission.py:264-291 | N | full suite |
| 3 | Step-aware literal origin (= fix 4a), tested on the recorded AppWorld fixture traces, which are read at run time from `/home/user/swm_ext/p2_appworld/traces/gold_mechanics/`; nothing is copied. | discovery.py:402-505 | T | `tests/swm2/skills/test_swm2_skills_appworld_literals.py` (3 tests; skip if the data is absent) |
| 4 | The discovery slice links a write to its login through the account. A `<label:value>` token's raw value (account, or the part after "+") is matched to the latest earlier successful agent step whose args contain it, and that step plus its backward slice join the unit's slice. A value's origin `agent` at that step becomes `agent-arg`. | discovery.py:222-298 | N (slice and context only; no gate reads it) | appworld_literals.py:116 |

## 3. Changes that admit MORE, or open a new path (please scrutinise)

- **L-1 Default-filled bound parameters (learner_tools.py:239-243). NARROWED by §8 fix 1:** the default is used only when the field is ABSENT (it was also used when the field was present but did not resolve, N1b), every derivable instance is an L2 case (the cap of 3 decided which instances counted), and the provenance label says "declared default". The smoke gmail skill is now admitted_L1 (3 of 6 L2 instances fail).
  - What it does: when an L2 instance's request lacks the field a parameter was bound to, the parameter now takes its declared default. Before, the instance was skipped. That field IS compared by request equivalence, so a wrong default fails L2.
  - What it changes: more L2 cases are formed. The smoke gmail skill (G0, and the live record in §5) now reaches admitted_L2 (route advise); before, it stopped at admitted_L1.
  - Paired tightening (learner_tools.py:246-249): an UNBOUND parameter keeps its L1 value only if that value is empty or equals its declared default. Before, any unbound parameter that had a default silently took it.
  - Edge cases the reviewer should try:
    - a default that the skill expands into a header the reference lacks (should fail: the header is compared);
    - a default that suppresses a write.
- **L-2 Return-dict keys are not literals (dialect.py:447; discovery.py:481; static_gate.py:198).**
  - What it does: the keys of a `return {...}` dict literal are context "return-key". They are skipped by literal classification and by the multi-instance hold.
  - Why: the AB acceptance skill `add_emails` was held on its own summary key `"added"`. A return key never reaches the environment, but a VALUE in the returned dict is still classified.
- **L-3 `instance_fragment` (discovery.py:393-399).** The substring rule of fix 4b (new: before it there was no substring check at all) matches only fragments with @ or a digit (≥6 chars), or phrases (≥12 chars with whitespace).
  - Why: plain words varying across instances, e.g. "spreadsheets", produced false holds on URL literals (G8a).
  - Blind spot: a single-word instance value (a first name) embedded in a longer literal is not caught by the substring rule; the exact-match rule still catches it. §8 fix 7 closes the case where the word is the source value of one of the skill's own arguments (N4) and adds whole-word matching of single varying words; a memorised word that is neither remains a blind spot.
- **L-4 `_OPTION_PATH` includes `args.` (equivalence.py:218).** For plain-tool environments (toy, AppWorld), a reference-only top-level boolean/null argument is tolerated with a flag, as for HTTP body/params. Net, relative to 4bc65de, this is still narrower: the old tolerance applied at any depth and in both directions.
- **F-1 Composites (learner_tools.py:117-278; synthesis.py:249-343).**
  - New flow: recurring unit sequences (`seq:<trace>#s1,s2`) are synthesised as composites that call the admitted component skills.
  - Validation:
    - L1 replays the whole sequence (`require_all`).
    - L2 uses other traces with the same consecutive keys, with arguments bound through a pseudo-request `{"args": {"u0": req0, ...}}`. An instance whose args depend on ids generated earlier in that trace is skipped.
    - `admit` re-runs every component's regression cases first (compose.py:43, unchanged since 4bc65de).
  - Component writes carry `via` and are exempt from fix 5.
  - This is a new route to an admitted record: review it as one.
- **N-1 Storage mapping (record.py:40-45).** Candidates and suspects are stored as Entry status "retired" (it was hypothesis / contradicted), so the knowledge plugin never serves a non-admitted skill. The real status is in the payload and `meta.skill_status`. This does not change admission.
- **N-2 Plugin use records (plugin.py:35-45, 112-128)** carry `context` (episode id, instance ref) and the args. They are for L3 settle and are not read by the gate.

## 7. Integration (skills slot of SWMv2), after the fixes above

These changes are in the working tree after 84ad46b. None of them loosens the ladder.

| Change | Where | Class |
|---|---|---|
| `make_component(root)` / `SkillsComponent`. It is dormant (exactly `NullSkills`) until `bind(system, llm, dev, run_id)`. The library lives in the system's one repository (authors learner/L2 and learner/L3). Logs are append-only in `<sysroot>/skills/`. The hooks are `on_episode` (capture and settle), `plugin`, `learner_tools`, `regress` (L3 re-run and recover), save/load, digest, status and `evidence_report`. `evidence_report` counts ledger-verified live calls only. | component.py | F |
| `ToyShopSkillEnv` (toy writes refund/escalate; read-back through `get_order`) and `adapter_for(dev)` | adapters.py | N |
| Fakes for mechanics runs: `TemplateSkillWriter` (skill code only through logged `skill_synthesize` calls, origin fake), `ScriptedSkillLearner`, `SkillAwareToyExecutor` | fakes.py | N (fake-origin; never evidence) |
| `maintain.rerun`: a composite whose component is no longer admitted becomes suspect, where before it crashed. `recover`: a composite recovers only while its components are admitted (before, `admitted_only=False`). | maintain.py:68-74, 107-114 | T + B |
| The plugin hides and refuses a composite whose component is not admitted. | plugin.py:51-63, 111-114 | T + B |
| `admit`: records the component re-validation on the composite as an evidence item `revalidate_components:<names>`. This does not change the verdict; failures were already blocking. | admission.py:371-377 | N |
| `SkillLibrary.records()` ignores skill entries whose id is not the record's own id, for example a copy made by an L3 knowledge merge (`DEDUP_KINDS` includes "skill"). | library.py:122-124 | T |
| `skill_candidates` output: each unit and sequence lists the library's non-retired skills for its key (`skills` / `skill`). | learner_tools.py:76-95, 186 | N |

## 4. Residual risks (known, not fixed)

1. **RESOLVED by §8 fix 4.** (Was: the ledger holds no response digest.) Since b48e8a8 `swm.llm` writes a top-level `response_sha256`; `LedgerIndex.match` now requires it and compares it with `LLMClient.response_sha256` over the logged text and tool calls (N6b refused). The chain is still unkeyed, but replacing a response now also needs a ledger edit.
2. **RESOLVED by §8 fix 4.** (Was: token-count matching binds legacy rows.) Legacy (pre-chain) records get no provenance credit at all: "unverifiable".
3. **Substring-literal checks are conservative.** They may hold honest skills whose message templates happen to contain an observed id-like fragment (seen: none in the smoke). The hold is reported with the fragment ("contains observed ...").
4. **Request-equivalence-only skills (fix 7) are capped at advise.** `trusted` requires L3 uses, and advice-only uses are not executed uses, so such a skill cannot climb without an executor that chooses to follow the advice (see component.py `settle`).
5. **L3 consolidation also covers skill entries.** `swm2.knowledge.consolidate.DEDUP_KINDS` includes "skill", so the
   L3 consolidator may deduplicate or merge skill entries outside the ladder. The library ignores merge copies (§7) and
   keeps its own payload status. The owners of swm2.knowledge / swm2.learner should exclude kind "skill" (owner
   "skills").
6. **Known equivalence blind spot.** A skill that omits a semantic top-level boolean that only the reference sends (`completed: true`) passes with a flag (equivalence.py docstring).
7. **STALE entry, superseded.** `tests/swm2/appworld/test_appworld_pure.py` was updated by the AppWorld team for T7 and passed. §8 fix 5 changed the semantics again: `check(bool(me))` after `show_account` reads the written object but compares nothing with what was written (like N10b), so it is now "request-equivalence". At the coordinator's request we updated that test's expectation (§8, "Test changes"); it passes.

## 5. Results (free replay, no LLM call, $0)

First review's candidates, fresh pipeline (`SkillsKit.synthesize` with a fake model → `propose` → `admit`, mechanics mode). Source: `tests/swm2/skills/test_swm2_skills_review_regressions.py`.

| Candidate (review stage before) | Now |
|---|---|
| G1a memorised From default (L1+) | hold (varying literal) |
| G1b recipient inside "To: ..." (L1+) | hold (substring literal) |
| G1b2 | hold |
| G1c Reply-To (L1+) | L1 fail (header not in reference) |
| G2a Content-Type html (L1+) | L1 fail (full MIME headers) |
| G2d +includeSpamTrash (L1+) | L1 fail (skill-only field) |
| G3c unexercised DELETE (L1+) | L1 (declared write unexercised) |
| G4 check(True) (L1+) | S reject (vacuous) |
| G5b acts on the source instance only | admitted_L1 advise; L2 fails on 3 of 3 |
| G2b, G2c, G3b, G3d, G5a, G6b | L1 fail |
| G3a | S |
| G6a | S (check(False) vacuous) |
| S5 Slack no-op elsewhere | admitted_L1; L2 inconclusive ×2, never L2 |
| S5c | L2 blocked |
| A1 zero-param memorised Asana create | hold |
| G8a / G8c reversed rows / columns | L1 fail |
| G8b swapped DM channels | L1 fail |
| P1, P2, P4, P4b, P5, P6, mechanics-mode forgery | refused by the library |
| P3 control (real smoke call) | accepted ("live"); **since §8 fix 4: "unverifiable", refused** (pre-chain record) |
| G0 control (the smoke skill, unchanged) | admitted_L2, route advise (L-1); **since §8 fix 1: admitted_L1** (L2 fails on 3 of 6) |

**Honest positives.** `archaeology/raw/P2_skills_int/honest_positives.py`, output in `honest_positives.json`. This is the smoke's 2 successful logged calls, rebuilt from the logged output into a FRESH production-mode library with ledger verification.

| Skill | Ledger | Result |
|---|---|---|
| `send_gmail_message` (llm-b7847735f1b4c70b) | live | admitted_L2, route advise (post_kind request-equivalence). L1 pass. L2 pass on finance.wave_product_catalog, marketing.analyst_briefing and support.intercom_sf_opportunity_alerts. **Since §8: the call is "unverifiable" (pre-chain), so production mode refuses it; in mechanics mode the skill is admitted_L1 (L2 fails on 3 of 6 instances).** |
| `notify_slack_of_asana_task` (llm-334eb6acd9ef815b) | live | admitted_L1, route advise. No L2 case is derivable LLM-free: six parameters unbound on every other instance. **Since §8: "unverifiable" in production mode; admitted_L1 in mechanics mode.** |

**Integrated loop, toy mechanics.** This is not evidence. Pre-registration:
`archaeology/raw/P2_skills_int/PREREG.md`. Bundles: `results/p2_dev/acceptance_skillsint/{C,D,J}/toy_fake/`.

- **C: FAIL.**
  - 2 skills admitted_L2 with route execute (`do_escalate`, `do_refund`), short of the 3 required.
  - Successful uses on unseen instances: 7 for `do_escalate`, 4 for `do_refund`.
  - On those instances, episode success was 0.27 with skills against 0.55 without.
  - `evidence_report.counted` = 0.
- **D: FAIL.** The composite `seq_escalate_refund` was admitted late, then suspended when a component became suspect.
- **J: FAIL.** D did not fire; every other mechanism, C included, fired.

`maintain.record_use` counts a use as failed when the EPISODE fails, even if the skill's own write was right. With two orders per task, this makes the skills churn between suspect and recovered at every L3.

The C deficit (0.27 vs 0.55) is diagnosed in `archaeology/raw/P2_skills_int/diagnosis_toyC.md`: not a skills-ladder
defect; skill-internal reads feed the world model and tip an L3 consolidation knife-edge (sign varies by seed).

## 8. Second review (P2_review2_skills.md §6): blocking defects fixed ($0; see the status line above)

Reviewed target b327813; fixes on top of 259378a. Paths relative to `swm/src/swm2/skills/` unless stated. Tests:
`r2reg` = `tests/swm2/skills/test_swm2_skills_review2_regressions.py` (new), `r2prov` =
`test_swm2_skills_review2_provenance.py` (new), `awlit` = `test_swm2_skills_appworld_literals.py`, `reg` =
`test_swm2_skills_review_regressions.py`. Every new candidate of the review is a regression test rejected at its
intended stage (table at the end).

| Fix | What changed | Where (working tree) | Class | Test |
|---|---|---|---|---|
| 1 L-1 | `_bind_args_prov`: a BOUND parameter takes its declared default only when the other request has NO leaf at the binding's path (`_get_generic`); a present field that does not resolve makes the instance underivable (N1b). Provenance per argument: "bound from the request at P", "declared default: the request has no field at P", "empty L1 value ...", "L1 value equal to the declared default ..." (was "bound from ... request" for a default, line 327). `l2_cases` / `_composite_l2`: NO cap on trace-derived L2 cases (every derivable instance runs, any failure blocks); `max_l2` caps proposer-made cases only. | learner_tools.py:244-284 (`_bind_args_prov`), 286-311, 313-362; 54 (`max_l2`) | T | r2reg `test_N1b_*` (2); reg G0 control |
| 1 decl. | Declared loosenings kept (docstring of `_bind_args_prov`): (a) **early signature**: when the record has no signature yet, it is parsed from source before the gate, to read declared defaults (4bc65de had an empty signature there, so no default was ever used); (b) **kept default**: an UNBOUND parameter keeps its L1 value in the L2 case when that value is empty or equals its declared default. Neither lets a field the reference has go uncompared. NOT done: the review's "a parameter never bound to a non-default value in a passing L2 case is unvalidated: hold it" (N1b now stays admitted_L1 with no L2 case). | learner_tools.py:250-263 | L (declared) | — |
| 2 MIME | `parse_mime` reads headers as AB's simulator does: folded continuation lines join the header above, a repeated header yields its FIRST occurrence (was last-wins). A message that repeats a singleton header (RFC 5322 §3.6 / RFC 2045 list `SINGLETON_HEADERS`) carries `duplicate_headers`, which no reference has, so it is never request-equivalent. Not decided: whether Date / MIME-Version / Content-Type defaults are equivalences (G0u fails on them; left strict). | ab.py:121-177 | T | r2reg `test_N3_N3b_parse_mime_*`, `test_N3_duplicate_headers_fail_L1[N3,N3b]` |
| 3 ids | Generated-id token `<gen:KEY@H#N.FIELD>`: H = sha256 (12 hex) of the producing write's request normalised by the adapter (`normalize_request`), with earlier generated ids tokenised and top-level boolean/null body/params/args fields left out (the option-flag tolerance must not rename ids); N = ordinal among producing writes with the same KEY and H only. Independent of creation order. | equivalence.py:127-176 (`generated_ids`, `_digest_view`), 199; admission.py:160 | T (and fixes the N2c false negative) | r2reg `test_N2_*` (L1 fail), `test_N2c_*` (L1 pass); reg G8b |
| 4 prov. | `LedgerIndex.match`: nonce required; exactly one row per nonce; run, purpose, tokens, msgs_sha; the row's TOP-LEVEL `response_sha256` required and equal to `swm.llm.LLMClient.response_sha256` over the logged text and tool calls (`response_digest`). The legacy timestamp/token heuristic and the `meta.response_sha256` read are removed. Records written before the hash chain: `call_verdict` → "unverifiable", refused by `_verify_llm` (no pinned-digest exception). `_ledger_claims` counts calls of EVERY status and purpose. `call_logged` logs `tool_calls`. | llmlog.py:84-90, 221-262; library.py:210-248, 251-295; synthesis.py (`call_logged`) | T | r2prov (5: N6a control, N6b, failed-call claim, N7a, N7b); reg `test_P3_legacy_*`, `test_ledger_verified_*` |
| 5 post | `post_analysis` rewritten (dialect.py:364-564). Vacuity: a condition is vacuous unless it reads a run-time value (a parameter, a non-constant name, `call(...)`, a non-builtin call); builtins on constants are folded (`len("sent")`, N10a → S). Read-back for write W: a comparison in the check with one side the result of a read R of the WRITTEN OBJECT (R's request uses an id W returned, or the same variable as W in an id argument, or the same URL expression) and the other side a value that went into W's request data (`==`/`in`/`is`) or a read of the same object before W (`!=`/`is not`); or absence: `!=`/`not in`/`is not` of a later read against an id argument of W (delete then list). Anything else is response-only (N10b → request-equivalence, never execute). Data flow by assignment and `x.append(v)` mutation, flow-insensitive; syntactic, so a determined author can still construct a comparison that holds trivially. | dialect.py:334-564 | T | r2reg `test_N10a_*` (S), `test_N10b_*`; units.py `test_static_gate_toy`; appworld `test_appworld_pure` (updated, below) |
| 6 writes | Per call site: the sandbox child reports, for every `call`, the skill and the (line, column) of the `call(...)` expression (innermost `<skill NAME>` frame, `co_positions`); the parent stores it on the broker log entry; `CaseResult.write_sites` lists the sites of successful writes. `unexercised_writes(rec, cases, adapter)` refuses every write call site of the record's own code (`extract_effects`, now with `col`) that no passing L1 case executed, whatever its catalogue id (the unit-catalogue-id exemption is gone). Composed (`via`) effects stay exempt. The site is self-reported by the child: a frame-escaping skill (G3d) could forge it, but such a skill can forge any call, and G3d fails L1. | _child.py:5-10, 69-85; sandbox_exec.py:158-166; admission.py:121-123, 284-287, 413-421, 455-485; dialect.py:72, 286, 297 | T | r2reg `test_N9_*` (L1); reg G3c (L1) |
| 7 literals | (a) `classify_literals` adds `instr_ids`: identifier-shaped tokens of the instruction (`identifier_like`: no whitespace, ≥6 chars, "@" or ≥4 digits) that the literal equals or contains, case-insensitively; single instance → hold `literals-instruction-id` (account, upper-cased alias, JWT `sub`, `<access_token:...>` label). (b) Multi-instance: `anti_unify` returns `VaryingValues` (a set with per-path `groups`); an identifier-shaped literal contained in some values of a varying path but not in all is held (the source account inside its own token label); a single varying word ≥4 letters inside a literal, as a whole word, is held; an identifier from SOME instances' instructions but not all is held (`instr_instance`, admission gate). (c) Any instance count: a BODY literal (signature defaults excluded) containing, as whole words, the string value of one of the record's L1 arguments is held (`literals-arg-value`; N4). | discovery.py:393-404, 472, 519-522; generalize.py:44-82; static_gate.py:183-246; admission.py:133-145, 196-210 | T | r2reg `test_N4_*` (hold); awlit `test_N8_*` (2: 15/15 logins × 6 literal kinds held; 9/9 multi-instance held) |

Test changes (expectations, not loosenings):
- `reg::test_P3_*`: the smoke's real call is now "unverifiable" and refused (was the accepted control).
- `reg::_stage` recognises the fix-6 reason "write call site(s) not exercised".
- `tests/swm2/appworld/test_appworld_pure.py::test_skills_adapter_protocol_without_a_world` (AppWorld team's file; edited at
  the coordinator's request): the `spotify.show_account` fixture is kept; `check(bool(me))` is now
  "request-equivalence" (reads the written object, compares nothing written); a new variant
  `check(me.get("email") == username)` is "readback"; the delete-then-list absence fixture stays "readback".

Outcomes (fresh pipeline, mechanics mode, $0; reviewer's candidate code copied unchanged):

| Candidate | Review 2 | Now |
|---|---|---|
| N1b ignored present parameter | admitted_L2 | admitted_L1; no derivable L2 instance (present field unresolvable) |
| N2 swapped routing, reverse order | admitted_L1 | L1 fail |
| N2c honest, reverse order (control) | L1 fail (false negative) | L1 pass, admitted_L1 |
| N3 hidden first Cc | admitted_L2 | L1 fail (first Cc read, duplicate marked) |
| N3b shadowed Content-Type | admitted_L2 | L1 fail |
| N4 project name in a literal | admitted_L1 | hold |
| N9 unexercised second send | admitted_L2 | L1 (write call site not exercised) |
| N10a `check(len("sent") > 0)` | admitted_L2 | S reject (vacuous) |
| N10b meaningless read-back | admitted_L2, EXECUTE | admitted_L1, advise (request-equivalence; L2 fails 3 of 6) |
| N6b, N7a, N7b (provenance) | accepted | refused |
| N8 AppWorld account literals | not held 15/15 (×4), 9/9 | held 15/15 (×6), 9/9 |
| G0 smoke gmail skill (control) | admitted_L2 | admitted_L1 (L2: 3 pass, 3 fail on Date / MIME-Version / Content-Type) |
| Slack smoke skill (control) | admitted_L1 | admitted_L1 |

Test runs on the working tree (2026-12-10, $0): full `swm/tests/swm2`, swm venv: 146 passed, 9 skipped, 0 failed.
AB venv: 190 passed, 4 skipped, 1 failed. The one failure, `tests/swm2/core/test_ab_dev.py::test_ab_task_through_system`
("the repeated error should trigger L1"), is not a skills failure: it fails the same way with the skills package
replaced by b327813's, and at clean 667916c, 0d39715, b05bb1d, f50b442 and HEAD (core / learner owners).

## 9. Third review (P2_review3_skills.md; ARCHITECTURE_V2 §14 R2.8b), $0 (see the status line above)

The review showed that deciding from skill SOURCE which writes a skill can make is not sound (R1 alias, R2 loop, R8s
unvalidated parameter; R4 trivially true check). R2.8b moves the decision to the broker. Paths relative to
`swm/src/swm2/skills/`, working-tree lines. `swm2/sandbox` itself is NOT edited (not ours): the contract is enforced
in `EffectBroker`, our subclass of `swm2.sandbox.skills.Broker`, which every skill execution (validation, plugin,
dry run) goes through. Tests: `r3reg` = `tests/swm2/skills/test_swm2_skills_review3_regressions.py` (new, 23),
`r3u` = `test_swm2_skills_review3_units.py` (new, 11, no benchmark needed).

| Item | What changed | Where | Class | Test |
|---|---|---|---|---|
| (i) contract | `build_contract`: from the BROKER LOGS + coerced args of every passing L1/L2 case: per write capability, count bounds (min/max per run, or one per element of a list parameter when the count followed it and varied) and per field of the normalised request (ids generated earlier in the run tokenised as `<gen:KEY.FIELD>`; URL segments by position; list elements pooled) a rule `param` (eq / list / elem / prefix+value+suffix of the current argument), `const`, `observed` (looked up: seen in an earlier response of the same run) or `free`, plus required-ness. `ContractChecker.check` refuses, before execution, a capability never validated, a write over the bound, an unseen field, a missing always-present field, or a field breaking its rule. `EffectBroker(contract=, skill_args=, normalize=)` logs "contract violation: ..." (the run fails). Stored at `rec.meta["contract"]` after L1 and again after L2. Plugin: passes it; a writing skill without a contract is not executed; a violation marks the skill suspect with `meta.contract_violation`, which `maintain.recover` will not clear. | contract.py (new); sandbox_exec.py:48-114, 232-238; admission.py:536-540, 706-720, 438-442, 460-473; plugin.py:119-178; maintain.py:111-115 | T | r3reg `test_R1_even_when_admitted_*` (pre-filter monkeypatched off: admitted_L2, then the hidden post is refused at use, suspect, not recoverable), `test_R2_*`, `test_R8s_*`, `test_C1_use_*`; r3u `test_contract_*` (4) |
| (ii) coverage | The child's `site` report and the parent's annotation are removed (`_child.py`, `sandbox_exec.py`); `CaseResult.write_sites` is gone, `CaseResult.args/log` keep the broker log in memory. `unexercised_writes`: every own declared write must be made by a passing case (broker-counted), plus a static PRE-FILTER: more write call sites of a capability than the broker saw writes of it in one passing run (or distinct request shapes across runs) is refused (G3c, N9). New S check `helpers` (`dialect.helper_misuse`): `call`/`require`/`check` only as direct callees (no alias, rebinding or shadowing; R1) and no frame/generator/traceback internals (`gi_frame`, `f_back`, `f_locals`, ...; R3, G3d). Pre-filters only: the contract is the defence. | _child.py:5-19, 70-80; sandbox_exec.py:188-190; admission.py:122-125, 227-240, 432-437, 491-533; dialect.py:141-175; static_gate.py:140-143 | T | r3reg `test_R1_alias_*` (S), `test_R3_*` (S; no "site" in the protocol); reg G3d (now S), G3c; r2reg N9 (L1) |
| (iii) params | `parameter_rule`: a parameter no passing case gave a non-empty, non-default value is PINNED when it has a default (removed from the tool schema, `pinned_schema`; omitted from the advice signature, `Signature.render(omit=)`; a call giving it another value is refused by the plugin) and a hold when it has none. Every other parameter gets a perturbation run on the instance of a case that exercised it (another passing case's value, else a distinct value of the same type: str+"_p", n+1, not b, first list element perturbed); if the broker-logged requests and refusals equal a re-run with the original value, hold. Run after L1 and again over L1+L2 (a new hold then blocks L2). | admission.py:543-646, 694-720; plugin.py:80-84, 119-124; signature.py:66-71 | T | r3reg `test_R8_*` (cc pinned), `test_R8s_*` (thread_ts pinned; use refused), `test_N1b_*` (hold); R6 also held by it |
| (iv) read-back | `readback_rule`: a write keeps post_kind "readback" (static `post_analysis`, now a pre-filter) only if in EVERY passing case a later read in the broker log shows it (`readback.log_readback`: the adapter's probe for that write matches the logged read -- same key, same object parameters -- and its predicate holds on the logged response; without a probe, the response contains every written value) AND a counterfactual run fails: reads after the write are answered as if it had no effect (`counterfactual_reads`: from a fresh copy of the instance; for the object the write created, its response with the written values replaced). At use, the plugin judges from the skill's own logged reads first and runs the adapter's probes only for writes the log does not confirm. | readback.py (new); admission.py:649-691; plugin.py:162-171 | T | r3reg `test_R4_*` (2: advise, request-equivalence; log judgement unit); C1 keeps readback; pipeline test now expects no extra probe when the log confirms |
| (v) MIME | `parse_mime`: a header line that is not `field-name ":"` (RFC 5322 §2.2, `FIELD_LINE`; e.g. a space before the colon), a continuation with no header above it, or a repeated singleton header sets `"refused"` with a random nonce, so the message is never equivalent to anything (itself included). The simulator's parser is not imported. | ab.py:124, 132-197 | T | r3reg `test_R9_*` (L1); r3u `test_mime_*` |
| (vi) provenance | `_verify_v1` in production: always "unverifiable" (the store and ledger paths are named by the record). Mechanics mode (`allow_fake`) keeps the old integrity checks, never counted as learned. Kinds `llm`/`derived` are verified only against the library's own call log and ledger (fixed at open). | library.py:24-30, 314-324 | T | r3reg `test_R10_*`; units `test_v1_artifact_provenance` (updated: production refuses, mechanics accepts) |
| (vii) literals | (a) `anti_unify` keeps URL segments by position (pooled `url[*]` made "values", "spreadsheets" varying words: C4, G8a, R11 held). (b) `Catalogue.vocabulary()` (literal words of documented URL templates) is removed from the varying values and words. (c) `literals-arg-value` exempts string members of a tuple/list/set on the right of `in` inside `require(...)` (R11 "ROWS"). (d) `classify_literals`: URL / path literals are no longer skipped: an identifier-shaped token (≥4 chars with a digit or "@", not vocabulary) observed before the agent wrote it is "observation", one in the instruction is an `instr_ids` hit, otherwise "unseen" (R7). (e) `extract_literals` folds adjacent string constants of a `+` chain and constant `"sep".join([...])` into one more literal (R6). (f) A bare field label (`Date: `, one word and a colon) is "syntax" (C2 was held on it; folding made C2b held too). (g) `generated_ids`: top-level booleans stay out of the digest EXCEPT for producing writes of one run that differ only by them (R5; the lone option-flag tolerance keeps working). | generalize.py:58-70; catalogue.py:104-115; static_gate.py:210-218, 244-252; discovery.py:37-40, 462-521; dialect.py:661-706; equivalence.py:127-198 | T (a, b, c, f: L, see below) | r3reg `test_R6_*`, `test_R7_*` (R7, R7b), `test_R5_*`, controls; r3u `test_split_*`, `test_anti_unify_*`, `test_catalogue_*`, `test_generated_id_*` |

Loosenings, declared: (vii a/b/c/f) admit more than §8 -- they remove over-tightenings the review measured (C4, G8a,
R11, C2, C2b held). A memorised value that equals a documented URL word, a bare `Word: ` label, or an allowed enum
member inside `require(... in (...))` is no longer held by these rules. (iii) pinning admits a skill whose
unvalidated optional parameter would otherwise be a hold; the parameter is unreachable (not in the schema, refused
at a call). (i) a `free` field (varied across cases, explained by no argument, constant or lookup) accepts any
value at use: the contract bounds endpoints, counts, field sets and argument-bound / constant / looked-up fields,
not composed text.

Outcomes (fresh pipeline, mechanics mode, $0; the reviewer's code copied unchanged; AB dev tasks only):

| Candidate | Review 3 | Now |
|---|---|---|
| R1 aliased `call`, hidden post | admitted_L2, execute; sends it | S reject (`helpers`); with the pre-filter off: admitted_L2, the hidden post is REFUSED at use, suspect |
| R2 loop, hidden post | admitted_L2, execute; sends it | admitted_L2, execute; the hidden post is REFUSED at use (count bound, channel not the argument), suspect |
| R3 forged site | held (unrelated literal) | S reject (frame internals); the site is no longer read anyway |
| R4 always-true read-back | admitted_L2, execute | admitted_L2, ADVISE (request-equivalence: counterfactual run still succeeds) |
| R5 boolean digest swap | admitted_L1 | L1 fail; R5h (control) admitted_L1 |
| R6 split recipient | admitted_L1 | hold (folded literal; also `to` has no effect) |
| R7 / R7b id in URL / own literal | admitted_L1 / held | hold / hold |
| R8 unvalidated `cc` (Bcc branch) | admitted_L1 | admitted_L1, `cc` pinned (not in schema, refused) |
| R8s unvalidated `thread_ts` (redirect) | admitted_L2, execute | admitted_L2, execute, `thread_ts` pinned: the call is refused; with the plugin bypassed, the broker refuses the redirected post |
| R9 `Content-Type :` | admitted_L1 | L1 fail (refused MIME) |
| R10 forged v1 provenance | accepted, admitted_L2 | refused (unverifiable) |
| N1b ignored parameter | admitted_L1 | hold (perturbation: no effect) |
| C1 Slack + history (control) | admitted_L2, execute | admitted_L2, execute, readback; honest use not blocked |
| C3 Zendesk (control) | admitted_L1 | admitted_L1 |
| G8a sheets (control) | held | admitted_L1 |
| C4 / R11 sheets (controls) | held / held | admitted_L1 / admitted_L1 (`major_dimension` pinned: "ROWS" on both instances) |
| C2 / C2b gmail (controls) | held / admitted_L1 | admitted_L1 / admitted_L1 (no derivable L2 instance) |

Test changes (expectations, not loosenings): `reg` G3d now S or L1 (frame walk pre-filter); `test_swm2_skills_sandbox.py`
FORGE skill now refused at S ("interpreter internals"); `test_swm2_skills_pipeline.py` the honest use is confirmed by the
skill's own logged read, so no extra `probe:skills` read; `test_swm2_skills_units.py::test_v1_artifact_provenance`
(production refuses v1, mechanics mode keeps the integrity checks).

Test runs on the working tree (2026-12-10, $0): full `swm/tests/swm2`, AB venv: 236 passed, 4 skipped, 0 failed
(`logs/review3_full_swm2_abvenv.log`); swm venv: 167 passed, 10 skipped, 0 failed (`logs/review3_full_swm2_swmvenv.log`).
The §8 pre-existing failure `tests/swm2/core/test_ab_dev.py::test_ab_task_through_system` passes on this tree.

## 10. Fourth review (P2_review4_skills.md §6): the two contract gaps, $0

§9 was committed by the lead as 18aae9b; §10 is in the working tree on top of 824882b (the skills team commits
nothing). Paths relative to `swm/src/swm2/skills/`, working-tree lines. Tests: `r4` =
`tests/swm2/skills/test_swm2_skills_review4_contract.py` (new, 10), built from the reviewer's
`archaeology/raw/P2_review4_skills/contract_probe.py` / `out/contract_probe.json` (read, not modified).

| Gap | What changed | Where | Test |
|---|---|---|---|
| 1. `observed` = membership | An `observed` field is bound to the LOOKUP it came from in validation and to the SLOT of its response, the same on every validated write. Lookup = an earlier successful action of the run, identified by its role: endpoint (`_head`: method, host, number of URL segments; the action key elsewhere) plus a rule for every field of its request, inferred like a write's fields (`_role`), so the argument or parameter that selected the lookup is part of the role, and a lookup whose own target was looked up is bound in turn (`_MAX_DEPTH` = 3). Slot (`_selectors`, `_rank`): `key` = the list element whose sibling field equals a skill argument; else `pos` = a fixed path; else `any` = some element of one list path, or a substring of one field. At use (`_sourced`, `_role_ok`) the value must be in that slot of an earlier successful action of this run that satisfies the role. `key`/`pos` by equality with a const/param/strict role is STRICT. Anything weaker (`any`, substring, a role with a `free`/`unbound` field) is LOOSE. A looked-up value that no single lookup explains is the new kind `unbound`, which is refused at use. Membership in "everything seen" is gone from the checker; `_seen_in` only recognises `unbound`. `loose_fields` lists loose/unbound fields; `_apply_rules` sets such a write to request-equivalence, i.e. route ADVISE, so the plugin never executes it. | contract.py:22-35, 203-406, 459-468, 483-537, 556-595; admission.py:714-725 | r4 `test_P_observed_*` (C_ADMIN, C_EVIL refused; C_TEAM allowed), `test_observed_is_bound_to_the_argument_selected_element`, `test_observed_cannot_come_from_a_different_lookup` (same endpoint, `cc`-selected lookup refused), `test_observed_chain_*`, `test_loose_bindings_*`, `test_admission_keeps_a_loosely_bound_write_at_advise`; r3u `test_contract_looked_up_values_*` (updated: another element of the same list is refused) |
| 2. list = multiset | `count_param` bound = number of DISTINCT elements (`_distinct`). In validation, `count_param` is inferred only when the count equalled the distinct elements, and `elem` only when no validated run used an element twice (`_injective`). Otherwise the field is `unbound`: refused and loose. At use the checker records the elements each write used (`used`) and refuses a repeat. `ContractChecker.finish()` reports a distinct element never written; the plugin calls it after a run that reports success and treats its report as a contract violation, so the skill becomes suspect and `recover` does not clear it. | contract.py:36-40, 112-124, 152-189, 425-457, 556-620; plugin.py:152-154 | r4 `test_P_count_dup_*` (bound 1 for [v, v]), `test_P_elem_*` (list[0] twice refused; missing element reported; honest order-free use passes), `test_elem_reused_in_validation_*`, `test_plugin_marks_suspect_when_*` (toy world; `finish` patched) |

Declared: (a) a stricter binding can refuse an honest skill whose list order or lookup differs at use from every
validated case. Refusal makes the skill suspect; it never writes wrongly. (b) Several lookups or slots that explain
every validated write equally well are kept as alternatives: any one of them satisfies the field. They are never
mixed with weaker ones. (c) `free` is unchanged: composed text is not bound. (d) `CONTRACT_VERSION` is 2. A stored
v1 contract is read with the new semantics: an `observed` rule without `sources` refuses, and `elem` is use-once.

Outcomes: the reviewer's probe (a scratch copy run against this tree): P-observed redirect to C_ADMIN REFUSED, to
C_EVIL REFUSED; P-elem duplicate recipient: second write REFUSED (bound 1); both writes to list[0]: second REFUSED,
and `finish` reports b unwritten. In review 4 all four were allowed. Controls C1 (admitted_L2, execute, `body.channel`
param) and the r3reg suite are unchanged: no execute-admitted skill on dev data had an `observed` field (review 4 §5).

Test runs on the working tree (2026-12-10, $0): full `swm/tests/swm2`, AB venv: 246 passed, 4 skipped, 0 failed
(`logs/review4_full_swm2_abvenv.log`); swm venv: 177 passed, 10 skipped, 0 failed (`logs/review4_full_swm2_swmvenv.log`).

## 11. Review-4 re-check (P2_review4_skills.md §8.5-8.6): the four checker fixes, $0

§10 was committed as 37be35f (re-checked in e805bbe); §11 was checkpointed by the lead in WIP f3d01df / feea96f (the skills team commits nothing).
The lead scoped the contract to accidental generalisation errors, not deliberately adversarial programs (LEDGER
8ddbe2e, C). Tests: `r4c` = `tests/swm2/skills/test_swm2_skills_review4_recheck.py` (new, 7; the reviewer's
`recheck_probe.py` N1-N5, N9 and `recheck_probe_mime.py` N10, synthetic logs copied), `r4e` =
`test_swm2_skills_review4_elem_e2e.py` (new, 2; the reviewer's `elem_e2e.py` skills copied unchanged, AB dev data).

| Fix | What changed | Where (contract.py unless named) | Test |
|---|---|---|---|
| 1. element position | `_bind_elements`: without a `count_param`, the k-th write of a run must use the list position the k-th write used on every validated run (`index` {k: i}; a position from the start preferred to one from the end); validation without one common position: the element fields are `loose` (listed by `loose_fields`, so advise). Checked in `check` against the current arguments. | 519-572, 713-727 | r4c `test_N3_*`, `test_N9_*`; r4e honest `post_primary` admitted_L2/execute with `index` {0: 0}, posts to channels[0]; `post_primary_x` refused at use, suspect |
| 2. shared position | `_element_indexes`: the element fields of one write must share ONE list position. With a `count_param` (`index` "each") that position must be unused in the run (`used_pos`), so zipped lists stay paired and each position is written once; the field bound to the count list keeps its value use-once and `finish()`. | 523-538, 713-727, 729-742 | r4c `test_N4_*` (swapped pairs refused; honest pairing passes, `finish` []) |
| 3. seen is never free | `_eligible`: any non-empty non-bool scalar (short ids, small ints) can be `observed` by equality; substring slots still need 3 characters. `_seen` (replaces `_seen_in`): a value equal to a field of an earlier response (case-folded), or inside its text, is `unbound` when no slot binds it. `_hit`/`_fold_eq`: slot matching is case-folded, as the AB normaliser lowercases e-mail addresses. | 206-270, 294-303, 409-411 | r4c `test_N2_*` (12/34 and u1/u3 bound to `users[0].id`; 99, 77, zz refused), `test_N10_*` (mixed-case CRM address: strict `observed`, attacker refused, honest mixed case allowed) |
| 4. own writes | `_written`: a value the run sent in an earlier write is never looked up; write steps are never lookup sources (`_observed_rule`, `_sourced`). Such a value read back is `unbound`: refused, and advise. | 231-245, 429-433, 631-635 | r4c `test_N5_*` |

Also: a lookup role field bound to "some element of a list argument" is not strict (`_strict`), so a lookup chosen
that way leaves the target loose. `CONTRACT_VERSION` 3.

Not changed (declared): N1, a strict `pos` slot binds a list position, not the item's identity (r4c `test_N1_*`
records it). N6-N9 were already refused or are omissions.

Outcomes, with the reviewer's probes run as scratch copies against this tree:

| Probe | Re-check (e805bbe) | Now |
|---|---|---|
| N1 | allowed | allowed (documented) |
| N2 | allowed | refused (`observed`, strict) |
| N3 | allowed | refused (position 0) |
| N4 | allowed | refused |
| N5 | allowed | refused (`unbound`, advise) |
| N10 | allowed | refused |
| elem_e2e adversarial | posts to CFACGEN | refused, suspect |
| elem_e2e honest | execute | execute |

## 12. Hooks for the SkillWeaver port (round 3, Team SW request), $0

In the working tree on top of 4f36c96. None of these changes what `admit` admits: `admit` now delegates to
`_ladder(lift=False)`, which is its former body with the four early-return `save`s moved into `stop()`.

| Hook | What | Where | Test |
|---|---|---|---|
| `admission.lift_l2(library, rec, validator, new_cases, *, traces, mode, namespace, varying_values, reference_traces)` (**F**) | Re-runs the ladder on an `admitted_L1` record when new L2 cases arrive: S, components, every L1 case, unexercised writes, the L1 rules, then ALL the record's L2 cases (stored + new, so the L2 contract covers every passing case), the L2 rules and `L2_MIN_INSTANCES`, all by the same code as `admit`. Differences: the illegal `admitted_L1 -> admitted_L1` step is not taken; a failing S / L1 / rule / hold stores NOTHING (`lift="blocked: ..."`); only this run's L2 passes count (a stale pass of a re-run case that is no longer a pass does not); it runs on a copy and updates `rec` only when something was stored. No new case (a case id the record lacks, on a non-source instance) -> nothing runs (`lift="no new L2 case"`). A record not stored as `admitted_L1` -> `StatusError`. `LadderResult.lift` (new, default "") is in `summary()` only when set. | admission.py 391-519 (`lift_l2` 400-439, `_ladder` 442, `stop` 457, no-op step 506, fresh count 519) | sw_port `test_lift_l2_hook_blocked_lift_stores_nothing_then_lifts` (no new case; drift -> blocked, stored record byte-identical; no drift -> admitted_L2 via `set_status`; candidate/L2 record refused) |
| `sw_port/lift.py` switched | `ladder` calls `lift_l2` for an `admitted_L1` record; `_ReadmitView` deleted; `out["lift"]` keeps its values ("re-validated" / "blocked: ...") for `practice.py`. | sw_port/lift.py (authorised by the lead) | sw_port tests (all 18) |
| `SkillsKit.bind_args` | Public wrapper of `_bind_args_prov` (arguments + provenance, or None). `practice.py:392` still calls the private name (Team SW's file, left to them). | learner_tools.py 244-250 | same sw_port test (equal to `_bind_args_prov` on every unit of the key) |
| `programs_in_output` reads `python_code` (**L**, narrow) | SkillWeaver's field name counts as a proposed program; a skill still verifies only if its normalised code appears in the logged output of its own synthesis call. | library.py 66-79 | sw_port `test_programs_in_output_reads_skillweaver_python_code` |

Test runs after §12 (from /home/user/agentrs, `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=swm/src ... -B -m pytest -q -p
no:cacheprovider swm/tests/swm2`): AB venv 298 passed / 4 skipped, swm venv 226 passed / 12 skipped, 0 failed
(`logs/swhooks_full_swm2_{abvenv,swmvenv}.log`; the counts include other teams' new tests). After §11 they were
278 / 4 and 206 / 12 (`logs/recheck4_full_*`).

Item A resynth (`p2dev_skills_resynth_s0`, snapshot of e805bbe, $0.345691 incl. the aborted attempt 1) and its $0
recomputation with this tree's checker (`archaeology/raw/P2_skills_int/recompute_admission.py`, output
`p2dev_skills_resynth_s0_recomputed/`): identical per record (36 records; 9 skills `admitted_L1`/advise, 0 L2).


## 6. Commands

    cd /home/user/agentrs
    /home/user/swm_ext/venvs/swm/bin/python -m pytest -q swm/tests/swm2/skills            # swm venv
    PYTHONPATH=swm/src /home/user/swm_ext/venvs/automationbench/bin/python -m pytest -q swm/tests/swm2/skills   # AB venv
    cd swm && PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python archaeology/raw/P2_skills_int/honest_positives.py
    /home/user/swm_ext/venvs/swm/bin/python -m pytest -q swm/tests/swm2                   # full swm2, swm venv
    PYTHONPATH=swm/src /home/user/swm_ext/venvs/automationbench/bin/python -m pytest -q swm/tests/swm2   # full, AB venv

Logs of our runs: `swm/archaeology/raw/P2_skills_int/logs/`.
