# swm2.skills: changes since the first review (4bc65de -> HEAD)

Author: skills-integration team (Phase II wave 3). Status: all fixes in the working tree are committed in
84ad46b (WIP checkpoints ac83bc7, 5d04d28, 65c53d2, 84ad46b by the lead). Line numbers are for HEAD.
Do not trust this account: every row names the code and the test that exercises it.

    git diff 4bc65de HEAD -- swm/src/swm2/skills/         # 15 files, +1082 / -162

Classification relative to 4bc65de: **T** tightening (admits less), **L** loosening (admits more),
**B** bug fix, **N** neutral (no effect on what is admitted), **F** new feature (a new admission path).
Every **L** and **F** is listed again in §3 with its justification.

## 1. Review fixes 1-7 (P2_review_skills.md §7)

| Fix | What changed | Where (HEAD) | Class | Regression test |
|---|---|---|---|---|
| 1 | An L1/L2 case without a reference request is a pass only if at least one write was made and every write was confirmed by a read-back. Otherwise it is `inconclusive`, which never counts as a pass. | admission.py:236-258 (`confirmed`, line 251 condition, 254 verdict) | T | review_regressions.py:299 `test_S5_noop_slack_skill_never_admitted_L2_by_inconclusive_cases` |
| 2a | The call log is append-only with a hash chain. Each record carries `prev` (the sha of the raw previous line) and `hash`. `chain()` re-walks the file, and an edited, deleted, inserted or duplicate line marks itself and every later line broken. Writes take an flock. | llmlog.py:97-126 (`record`), 128-159 (`chain`) | T | review_regressions.py:414 (P5), 430 |
| 2b | Ledger cross-check. Each call records `nonce`, `msgs_sha`, `origin` and `llm_run_id`. `LedgerIndex.match` requires exactly one ledger row with the same nonce, plus run_id == the client's run id, the same purpose, equal prompt and completion tokens, and meta.msgs_sha == sha of the logged messages (`response_sha256` too, if the ledger has it). Legacy rows (written before nonces existed) need run + purpose + \|ts\| <= 2 s + tokens, with exactly one hit. A ledger row backs only one call (`_ledger_claims`). | llmlog.py:171-235; synthesis.py:176-215 (`call_logged` meta); library.py:206-237 | T | review_regressions.py:378 (P3 control), 384 (P1/P2), 391 (P4/P4b/P7), 430 |
| 2c | Library `_verify_llm` checks, in order: chain intact → status and purpose → the call's `learner_run` equals the record's → the code is in the output → `call_verdict` is "live". Otherwise the record is refused. The single exception is mechanics mode: `allow_fake=True` AND a fake-origin call AND a record marked `origin: "fake"`. A record with `origin: "fake"` is refused for a live call too. | library.py:239-283; record.py `Provenance.origin`; llmlog.py:62-69 `origin_of` | T | review_regressions.py:425 (P6), pipeline test `production SkillLibrary ... raises "fake-model call"` |
| 2d | The resynth.py revalidation shortcut is disabled (decision (b)): `revalidate()` raises, and a paid-run library is never mutated. | archaeology/raw/P2_skills_impl/resynth.py:94-106 | T | n/a (raises) |
| 3a | Lists are compared in order by default. Adapters canonicalise true sets themselves: AB MIME recipients are sorted in `parse_mime`. | equivalence.py:45 (`ordered_lists=True`), 166; ab.py:131-147 | T | review_regressions.py:323 (G8a, G8c reversed rows/columns) |
| 3b | Generated ids are tokenised per write: `<gen:KEY#N.FIELD>`, where N is the ordinal of the producing write to KEY and FIELD is the id's path in the response. | equivalence.py:122-148 | T | review_regressions.py:329 (G8b swapped DM channels) |
| 4a | Literal origin is step-aware, and the earliest source wins. A value an observation showed before the agent typed it is `observation`. Before the change, `agent-arg` always beat `observation`. Only the agent's own steps count as agent-written; skill and probe args do not. | discovery.py:402-505 (`_timeline`, `_first`, `observed_first`) | T | appworld_literals.py:76, 95 |
| 4b | Substring literals. (Single instance:) a literal that CONTAINS an observed `instance_fragment` (≥6 chars with @ or a digit, or ≥12 chars with whitespace) that the agent read first is `observation`. (Multi-instance:) a literal containing a varying value that is an `instance_fragment` is a hold. | discovery.py:393-399, 495-504; static_gate.py:189-201 | T | review_regressions.py:272 (G1a, G1b: hold) |
| 4c | A zero-parameter skill with a write effect whose literals are instruction, agent-arg or observation data is held (`literals-zero-param`). | static_gate.py:174-187 | T | review_regressions.py:313 (A1) |
| 5 | After L1 passes, every declared write that is neither the unit's own catalogue id (`unit_key`) nor matched by a write executed in a passing case → reason "declared write effect(s) neither in the unit nor exercised". The record stays candidate. A composed skill's effects (`via`) are exempt, because they were admitted on their own evidence. | admission.py:386-394, 427-441; `CaseResult.writes_done` 121, 262 | T | review_regressions.py:272 (G3c) |
| 6a | LT1 partial bindings, signature first (`_bind_args`). See §3 L-1: part of this is a loosening. | learner_tools.py:226-251, 280-320 | T+L | review_regressions.py:293 (G0 control) |
| 6b | Full MIME headers. `parse_mime` returns every header except to/cc/bcc/subject under `headers`, with content-type normalised, so From, Reply-To and Content-Type are compared. | ab.py:115-147 | T | review_regressions.py:272 (G1c, G2a) |
| 6c | Narrower option-flag tolerance. It now applies only to boolean/null fields the REFERENCE sends and the skill omits, at the top level of `body`, `params` or a plain tool's `args`. A field only the skill sends is never tolerated. | equivalence.py:218-242 | T | review_regressions.py:272 (G2d); units.py:149 |
| 7 | Post analysis (`dialect.post_analysis`). A check whose condition reads nothing is vacuous → reject at S. A write's `post_kind` is "readback" only if the adapter has a read-back AND a later check depends (data flow) on a READ made after the write. A check on the write's own response or on a constant gives "request-equivalence", which caps the route at advise. | dialect.py:317-410; static_gate.py:82-112, 147-158 | T | review_regressions.py:272 (G4), 285 (G6a); units.py:104 |

## 2. Coordinator items (AppWorld protocol gaps)

| Item | Change | Where | Class | Test |
|---|---|---|---|---|
| 1 | The synthesis/repair prompt takes the action contract from the environment: `adapter.action_contract` if present (AppWorld: `swm2/appworld/skills_adapter.py:131`), else the HTTP form for a fetch tool, else the plain-tools form. The check guidance asks for read-backs. | synthesis.py:42-84, 256-312; repair.py:42-46, 100-101 | N (prompt only) | pipeline tests (AB form unchanged except the check guidance) |
| 2 | `SkillEnv.release(env)`, plus `release_env` (never raises). The Validator releases the case env after the audit, and the pristine and re-executed reference envs in `_audit`. `BaseSkillEnv.instruction` releases what it made. | envs.py:56, 101-136; admission.py:264-291 | N | full suite |
| 3 | Step-aware literal origin (= fix 4a), tested on the recorded AppWorld fixture traces, which are read at run time from `/home/user/swm_ext/p2_appworld/traces/gold_mechanics/`; nothing is copied. | discovery.py:402-505 | T | `tests/swm2/skills/test_swm2_skills_appworld_literals.py` (3 tests; skip if the data is absent) |
| 4 | The discovery slice links a write to its login through the account. A `<label:value>` token's raw value (account, or the part after "+") is matched to the latest earlier successful agent step whose args contain it, and that step plus its backward slice join the unit's slice. A value's origin `agent` at that step becomes `agent-arg`. | discovery.py:222-298 | N (slice and context only; no gate reads it) | appworld_literals.py:116 |

## 3. Changes that admit MORE, or open a new path (please scrutinise)

- **L-1 Default-filled bound parameters (learner_tools.py:239-243).**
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
  - Blind spot: a single-word instance value (a first name) embedded in a longer literal is not caught by the substring rule; the exact-match rule still catches it.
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

1. **The ledger holds no response digest.**
   - `swm.llm`'s cost ledger rows carry no hash of the returned text. Someone with write access to BOTH the call log and the repository can replace the response text of a genuine ledgered call (same nonce, messages, token counts) and rebuild the hash chain, because the chain is unkeyed.
   - Recommendation for the owner of `swm/src/swm/llm.py` (not ours to edit): write `response_sha256` into each ledger row. `LedgerIndex.match` already checks it when present (llmlog.py:225-229).
2. **Token-count matching is the only binding between a legacy ledger row and a logged response.**
3. **Substring-literal checks are conservative.** They may hold honest skills whose message templates happen to contain an observed id-like fragment (seen: none in the smoke). The hold is reported with the fragment ("contains observed ...").
4. **Request-equivalence-only skills (fix 7) are capped at advise.** `trusted` requires L3 uses, and advice-only uses are not executed uses, so such a skill cannot climb without an executor that chooses to follow the advice (see component.py `settle`).
5. **L3 consolidation also covers skill entries.** `swm2.knowledge.consolidate.DEDUP_KINDS` includes "skill", so the
   L3 consolidator may deduplicate or merge skill entries outside the ladder. The library ignores merge copies (§7) and
   keeps its own payload status. The owners of swm2.knowledge / swm2.learner should exclude kind "skill" (owner
   "skills").
6. **Known equivalence blind spot.** A skill that omits a semantic top-level boolean that only the reference sends (`completed: true`) passes with a flag (equivalence.py docstring).
7. **`tests/swm2/appworld/test_appworld_pure.py:126` (AppWorld team's file; not edited by us) FAILS under fix 7.**
   - Its fixture checks only the login's own response (`check(bool(r.get("access_token")))`) and expects post_kind "readback"; under fix 7 that is "request-equivalence".
   - Suggested fixture, verified to give "readback":
     `r = call("spotify.login", ...); me = call("spotify.show_account", access_token=r["access_token"]); check(bool(me), ...)`
   - `docs.readback_rule("spotify.login").get_key == "spotify.show_account"`.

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
| P3 control (real smoke call) | accepted ("live") |
| G0 control (the smoke skill, unchanged) | admitted_L2, route advise (L-1) |

**Honest positives.** `archaeology/raw/P2_skills_int/honest_positives.py`, output in `honest_positives.json`. This is the smoke's 2 successful logged calls, rebuilt from the logged output into a FRESH production-mode library with ledger verification.

| Skill | Ledger | Result |
|---|---|---|
| `send_gmail_message` (llm-b7847735f1b4c70b) | live | admitted_L2, route advise (post_kind request-equivalence). L1 pass. L2 pass on finance.wave_product_catalog, marketing.analyst_briefing and support.intercom_sf_opportunity_alerts. |
| `notify_slack_of_asana_task` (llm-334eb6acd9ef815b) | live | admitted_L1, route advise. No L2 case is derivable LLM-free: six parameters unbound on every other instance. |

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

## 6. Commands

    cd /home/user/agentrs
    /home/user/swm_ext/venvs/swm/bin/python -m pytest -q swm/tests/swm2/skills            # swm venv
    PYTHONPATH=swm/src /home/user/swm_ext/venvs/automationbench/bin/python -m pytest -q swm/tests/swm2/skills   # AB venv
    cd swm && PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python archaeology/raw/P2_skills_int/honest_positives.py

Logs of our runs: `swm/archaeology/raw/P2_skills_int/logs/`.
