# P2 round 3, Team SW: SkillWeaver's explore → practice → refine loop on the AB skills path

Status: built and tested with fakes only (cost $0, no paid model calls). The live pilot has not been run. Its cost
estimate is in §8. **Round 3b** (§10) wires the loop into the NEO harness as the build `swm_pro_1x_practice`, uses
the skills team's hooks (`admission.lift_l2`, public `SkillsKit.bind_args`), and estimates the NEO practice runs
from real ledger rows (§10.5).

**Summary.**
- Learned skills now reach `admitted_L2` → execute from natural cross-instance evidence collected on a development
  practice pool.
- The admission bar is unchanged:
  - `record.L2_MIN_INSTANCES`, `record.route_for`, `routing.route` and `admission.admit` are untouched;
  - round 3 modified no existing file; round 3b edited only `experiments/p2/neo_ab/{components,harness}.py`, as the
    lead authorised (§10).
- Three evidence classes are kept structurally apart. **SkillWeaver synthetic practice (`practice_judged`) never
  counts toward L2 and never admits or promotes anything.**
  - This is enforced in code: separate stores, `check_l2_cases` before every `admit`, and a hold on
    practice-discovered skills.
  - It is tested end to end (§6).

## 1. Files (all new)

| file | role |
|---|---|
| `src/swm2/skills/sw_port/__init__.py` | package; docstring states the three evidence classes |
| `src/swm2/skills/sw_port/NOTICE` | attribution: what was copied verbatim and what was ported, with repo, commit, path and lines; MIT texts |
| `src/swm2/skills/sw_port/_vendor_prompts.py` | upstream prompt texts, **verbatim** (generated from the upstream files by a script) |
| `src/swm2/skills/sw_port/prompts.py` | adaptation as declared, **checked** edits (`_edit` raises `PromptEditError` if the upstream text is not found); template composition; `sw_checks` |
| `src/swm2/skills/sw_port/evidence.py` | the three classes; `ClassedStore` (refuses other classes); `check_l2_cases`; `SWEvidenceLog` (hash-chained JSONL) |
| `src/swm2/skills/sw_port/clients.py` | builder/executor split; `SWBudget` knobs; `RunGuard` (run $ cap, per-task builder tokens, peak refusal); `LoggedExecutor` |
| `src/swm2/skills/sw_port/sw_synth.py` | SkillWeaver procedural update as an alternative synthesizer (`synthesizer="skillweaver"`), with a violation-retry loop; `sw_refine` (refine from several failed trials) |
| `src/swm2/skills/sw_port/practice.py` | `SWLoop`, the loop itself; `SWConfig` |
| `src/swm2/skills/sw_port/lift.py` | glue to the unchanged ladder: natural-only L2 cases; `admit` for a candidate, the skills team's `admission.lift_l2` for an `admitted_L1` record (they replaced this module's former `_ReadmitView` workaround, §4); `propose_synthesized` |
| `src/swm2/skills/sw_port/reattempt.py` | `CandidateSkillPlugin`: one candidate skill as `skill__<name>`, run sandboxed and brokered (re-attempts) |
| `src/swm2/skills/sw_port/inputgate.py` | CUAWright's input gate on synthesis material (outcome / self_verify / judge / none / auto) |
| `src/swm2/skills/sw_port/proposer.py` | `FillArgProposer`: CUAWright's strict slot filling plus template-gap check, as an `admission.ArgProposer` |
| `src/swm2/skills/sw_port/regress.py` | regression replay of admitted skills after every library update (CUAWright), via `maintain.rerun` |
| `tests/swm2/skills/sw_fake_ab.py` | fakes: an AB-like world with two apps (mail, chat), adapter, reserved-task guard, stream outcome provider, scripted executor, scripted builder |
| `src/swm2/skills/sw_port/fakes.py` | round 3b: `ScriptedPracticeBuilder`, a fake builder for harness dry runs (lenient judge) |
| `tests/swm2/skills/test_swm2_skills_sw_port.py` | 18 tests (§6; two of them added by the skills team with their hooks) |

About 2,190 lines of source and 1,020 lines of tests and fakes.

## 2. What was ported from where

The full list, with line numbers, is in `src/swm2/skills/sw_port/NOTICE`. Each module header cites its upstream
location.

**SkillWeaver** (https://github.com/OSU-NLP-Group/SkillWeaver, commit `f2a63d65d0f6ff46ac30e817cede8797f8f25b97`,
MIT):

- **Verbatim** (in `_vendor_prompts.py`):
  - from `skillweaver/templates/`: `kb_procedural_update_base.md`, `kb_procedural_update_single.md`,
    `kb_procedural_update_multiple.md`, `propose_skill.md`, `generate_practice_args.md`;
  - from `skillweaver/templates/__init__.py`: the `propose_skill_templ` safety instructions;
  - from `skillweaver/knowledge_base/check_success.py`: the `check_success_simple` prompt;
  - from `skillweaver/knowledge_base/knowledge_base.py`: the `KnowledgeBase.update` system message and its
    violation-retry message;
  - from `skillweaver/explore.py`: the system messages of `_choose_explore_task` and
    `_generate_test_case_arguments`.
- **Ported** (control flow re-expressed on our APIs):
  - `skillweaver/explore.py` (`_should_perform_test`, `_choose_test_task`, `_choose_explore_task`,
    `_generate_test_case_arguments`, `_run_explore_iteration`, :37-300) and `knowledge_base.py`
    `rate_practice_utility` (:258) → `SWLoop.practice_step`. This covers:
    - test vs explore with `test_probability` 0.5;
    - a softmax over `count_interactions - version`;
    - an exception-free test counts as a pass;
    - otherwise the judge decides, then update.
  - `knowledge_base.py` `KnowledgeBase.update` (:263-368) → `sw_synth.sw_synthesize`.
  - `templates/__init__.py` template composition, including the feedback suffix → `prompts.py`.
  - The non-Playwright checks of `knowledge_base/code_verification.py` `check_code` (:39-125) → `prompts.sw_checks`.
  - `templates/kb_procedural_update_multiple.md` (defined but never called upstream) → `sw_synth.sw_refine`.

**CUAWright** (https://github.com/microsoft/CUAWright, commit `35dbcf389ce2d9a77eb22f539c79a1274ea53559`, MIT).
SF below is `extensions/skill-factory/src/cuawright/webwright/skill_factory/`.

- **Verbatim:** `SF/fill.py` `_SYS` (:19) and `SF/decide.py` `_GAP_SYS` (:59).
- **Ported:**
  - `SF/gate.py` `gate`, `_self_verify` (:49-73) → `inputgate.material_gate`;
  - `SF/fill.py` `fill_params` (:40-64) and `SF/decide.py` `template_gap`, `promote` (:79-114) →
    `proposer.FillArgProposer`;
  - `SF/update.py` `_refine` replay set (:188-260) and `SF/README.md` (:36, :63) → `regress.replay_after_update`.
- **Checked against ours and not ported** (we already have these):
  - `SF/gate.py` has no LLM "correctness-gate prompt". It is rule-based (`_gold`, `_shape_ok`, `_self_verify`), and
    that is what was ported.
  - `SF/learn.py` `_GROUP_SYS` (task grouping into templates) is covered by our `discovery` unit keys and `families`.
  - `SF/learn.py` `_CANON_SYS` (answer canonicalisation) has no counterpart need: our skills perform writes, not
    answers.
  - `SF/update.py` `_REFINE_SYS` is covered by `repair.py` and SkillWeaver's refine prompt.
  - `SF/update.py` `_memorized_answer` is covered by `static_gate` grounding and `classify_literals`.
  - `SF/route.py` is covered by `routing.py` and `record.route_for`.

**Team B's adapter** (this repository, `archaeology/raw/B/scripts/api_adapter.py`):
- the four edits to the procedural-update base prompt: the Playwright sentence, the `page.goto` line, the Selectors
  section, and the cookie-banner line;
- the filtering of Playwright-only checks;
- both → `prompts.PROCEDURAL_BASE_EDITS` and `prompts.sw_checks`.

**Read for design only; no code or prompt text copied:** agent-skill-induction (CC BY-SA 4.0), WebDreamer, REMem.

## 3. New glue (ours)

**Evidence classes** (`evidence.py`):

| class | role |
|---|---|
| `natural` | the only class that counts toward L2 |
| `reattempt_outcome` | diagnostic and repair only |
| `practice_judged` | never L2; used for discovery (coverage) and repair only |

Enforcement:
- Each class has its own `ClassedStore`, which refuses traces of another class. The `SkillsKit` that builds L2 cases
  only ever sees the natural store.
- `check_l2_cases` runs before every `admit` and raises `EvidenceClassError` for any case that does not come from a
  natural trace or a natural development instance.
- SkillWeaver's own evidence goes to `SWEvidenceLog` (hash-chained), never into `SkillRecord.evidence`. This covers
  judge verdicts, practice tests and re-attempt outcomes.

**The loop** (`SWLoop.step(ref)`, one learning-stream task). Every executor episode runs on a fresh
development instance. The steps:

1. **Stream episode.** Run it with `run_stream_task`, or the harness passes its own trace to `observe`. The outcome
   bit comes from an injected `stream_outcome` callable, which the loop calls only for stream refs.
2. **Discover and synthesize.** Gated natural material goes through `discover` / `rank_units`. A unit whose key no
   skill covers yet is synthesized: by `synthesis.py` via `SkillsKit` by default, or by `sw_synthesize` behind the
   flag.
3. **Natural pool.** For each candidate or `admitted_L1` skill with fewer than `L2_MIN_INSTANCES` natural instances,
   the executor runs pool tasks **without any skill**. Pool tasks are chosen by word overlap between the
   agent-visible task text and the unit's endpoint vocabulary. Each pool task runs at most once per loop.
4. **Ladder** (`lift.ladder`):
   - `admission.admit`, unchanged, with L2 cases from natural traces only;
   - an `admitted_L1` skill is re-laddered when new natural instances arrive;
   - after every library update, the admitted skills' regression cases are replayed (`regress`).
5. **Re-attempts.** A fresh copy of the stream task with one candidate skill available through
   `CandidateSkillPlugin` (sandboxed and brokered), plus that stream task's outcome bit. Failures feed refine.
6. **SkillWeaver practice** (`practice_judged`), either:
   - **TEST:** builder-proposed arguments, run sandboxed; an exception-free run counts as a pass, otherwise it becomes
     a refine trial; or
   - **EXPLORE:** builder-proposed task → executor attempt → builder judge. On a judged success, newly seen units
     become **held** candidates (`PRACTICE_HOLD`).

   A held practice candidate has no L1 case. When a natural instance of its unit appears, the L1 case is bound
   without an LLM to that natural instance (`_rebase_practice`), and only then does the candidate enter the ladder.
7. **Repair and refine.**
   - L1/L2 failures, gate rejections and holds → `SkillsKit.repair` (`repair.py`).
   - Practice and re-attempt failures → SkillWeaver's refine prompt (`sw_refine`, purpose `skill_repair`, parent
     linked, `repairs+1`, refused at `MAX_REPAIRS`).
   - New versions climb the same ladder.

**Builder/executor split** (`clients.py`):
- Two independent objects with the `LLMClient.chat` interface.
- Builder calls are logged once each through `synthesis.call_logged`, with nonce, origin and message digest.
  Purposes are `skill_synthesize` and `skill_repair` for code, and `sw_propose`, `sw_practice_args`, `sw_judge`,
  `sw_gap` and `sw_fill` for the rest. So records synthesized by either synthesizer pass
  `SkillLibrary.verify_provenance`.
- Executor calls are logged by `LoggedExecutor` into their own hash-chained call log. Full messages are kept so that
  `LedgerIndex.match` can pair a live call with its ledger row.

**Budget knobs** (`SWBudget`):

| knob | default | meaning |
|---|---|---|
| `practice_episodes` | 6 | per stream task; caps all added executor episodes |
| `pool_episodes` | 4 | sub-cap for natural pool runs |
| `reattempts` | 1 | sub-cap for re-attempts |
| `synthetic` | 2 | sub-cap for SkillWeaver practice |
| `builder_tokens_per_task` | 120,000 | per-task builder token cap |
| `run_cap_usd` | 5.0 | hard dollar cap per run |
| `refuse_peak` | True | refuse DeepSeek peak windows |
| `sw_attempts` | 3 | violation retries (upstream: 10) |

`RunGuard` follows the `LiveGuard` pattern:
- run spend is the larger of its own tally and `swm.llm.ledger_spend` over the live run ids;
- the guard raises `BudgetExceeded`;
- `TaskBudgetExceeded` is a subclass and only ends building for the current task;
- the peak-window refusal applies only to live clients.

**Development guard:**
- Every ref passes `is_dev` (in production, the `ab.reservation()` guard) **before** any env is made or any task
  text is read.
- The pool must be disjoint from the `test_partition` the NEO team passes in; the loop raises `ValueError` otherwise.
- A pool ref that is also a stream ref is dropped from the pool.

### Output format: SkillWeaver synthesizer vs the `synthesis.py` contract

| | SkillWeaver upstream | ours (`synthesis.py`) | the port (`sw_synthesize`) |
|---|---|---|---|
| answer | `{"step_by_step_reasoning", "python_code"}` | `{"name", "doc", "code", "replay_args", "arg_provenance"}` | upstream fields, with `code` instead of `python_code` (so `programs_in_output` verifies provenance), plus `replay_args` |
| code | any number of `async def f(page, ...)` (Playwright) | one top-level sync `def`, typed params, `call(...)` dialect | ours (Team B's Playwright edits plus dialect edits to the base prompt) |
| name / doc | from the `def` and its docstring | explicit fields | from the `def` and its docstring, as upstream |
| replay args | none (tests by practice) | `replay_args` = the L1 case | `replay_args` |
| checks | `check_code` + pyright | `static_gate` (dialect, names, signature, grounding, literals, post) | `static_gate` with the source trace (rejections **and** holds are violations) + `sw_checks` |
| still violating after the last retry | **merged anyway** (upstream bug) | n/a | **failure; nothing proposed** |

A record from the SkillWeaver synthesizer goes through `propose` → `static_gate` → `admit` exactly like one from
`synthesis.py`. The tests check that it reaches L1 with a typed signature (`typed_from == "annotations"`).

## 4. Hooks requested (from the skills team; nothing was edited)

**Status (round 3b): hooks 1-3 were added by the skills team (`src/swm2/skills/CHANGES.md` §12) and are in use; hook
4 is done in §10.** `lift.ladder` calls `admission.lift_l2` (the skills team switched it and deleted `_ReadmitView`);
`practice._rebase_practice` calls the public `SkillsKit.bind_args`; `programs_in_output` reads `python_code`. One
difference, accepted by the lead: a lift counts only this run's L2 passes, not stale stored ones (stricter).
The original requests, for the record:

1. **`admission.admit` on an `admitted_L1` record.**
   - `admit` always calls `set_status(rec, "admitted_L1")` after L1 passes, and `admitted_L1 → admitted_L1` is
     illegal. So an admitted-L1 skill cannot be re-laddered when new natural instances arrive, and
     `SkillsKit.admit` refuses non-candidates.
   - Current workaround: `lift._ReadmitView` passes the library through and changes exactly two things for that
     record:
     - the no-op L1 → L1 step is stored as a `save`;
     - a `save` that would put holds or gate rejections on the admitted record is skipped, and the lift is reported
       as blocked.
   - `admitted_L1 → admitted_L2` still goes through `SkillLibrary.set_status` with all its checks; a test covers
     this.
   - Requested: `admit` skips the redundant `set_status` when the record is already `admitted_L1`, or a
     `lift_l2(rec, l2_cases)` entry point.
2. **`library.programs_in_output` accepting `python_code`.** Optional. We renamed the field in the prompt instead.
3. **A public `SkillsKit.bind_args(unit, trace)`.** The practice rebase uses the private `kit._bind_args_prov`.
4. **For NEO** (`experiments/p2/neo_ab/components.py`, the `PracticeStub` slot):
   - call `loop.observe(trace)` with each stream trace and its protocol outcome bit, then `loop.step(ref)`;
   - pass `is_dev=ab.reservation()`-based guard, `test_partition`, and `stream_outcome`.

## 5. Open issues

- **A lift can be blocked.** `lift_l2` stores nothing when S, an L1 case, a rule or a hold fails (`lift="blocked:
  …"`); the skill stays `admitted_L1` and the repair queue picks it up. A lift counts only this run's L2 passes.
- **A failing L1 case during a lift** triggers a regression replay; `maintain.rerun` then marks the skill suspect.
- **Disk use of the executor log.** It stores full messages per call, so disk use grows O(turns²) per episode. This
  is needed for `LedgerIndex.match`. Message-digest-only logging would need a ledger-side hook.
- **Pool selection is lexical** (word overlap on agent-visible text). No LLM selector was ported (SkillWeaver has
  none for this either). On AB the pool may need a lower `pool_min_score`, or a per-app filter supplied by NEO.
- **The SkillWeaver TEST branch** runs the skill directly in the sandbox, not through the executor, and calls no
  judge on failure: an exception goes straight to refine. Upstream runs the agent and asks the judge.
- **pyright** (part of upstream `check_code`) was not ported; `static_gate`'s signature rules cover typed
  parameters.
- **No explicit `check_l2_cases` in `repair_failures`.** It relies on `SkillsKit` built over the natural store. It is
  safe by construction, but there is no second check there.
- **`FillArgProposer` L2 cases** are allowed only on natural development instances (`check_l2_cases`). The proposer
  is off by default (`use_fill_proposer=False`) until a live check of its decline rate.
- **No live AB data has been run.** The fake world has two apps with simple id/channel read-backs. Real AB apps may
  produce more holds (MIME defaults on gmail, as in round 2), which repair has to resolve.
- **`sw_attempts` = 3** (upstream: 10), to bound builder spend.

## 6. Tests

All 18 tests are in `tests/swm2/skills/test_swm2_skills_sw_port.py`. They use the scripted builder and executor and
the fake two-app AB-like world from `sw_fake_ab.py`. No network and no paid calls. The NEO integration tests are in
§10.4.

| brief requirement | test(s) |
|---|---|
| a skill is discovered; L1 admitted; natural pool lifts it to `admitted_L2` → execute | `test_discovered_L1_then_natural_pool_lifts_to_L2_execute`, `test_full_loop_two_apps_reaches_execute_and_logs_are_chained` (both apps reach execute; builder, executor and evidence logs verify) |
| `practice_judged` alone never lifts anything | `test_practice_judged_alone_never_lifts_anything` (many judged successes, empty pool: nothing above candidate, held), `test_practice_discovered_skill_needs_natural_instances` |
| reserved-task guard holds | `test_reserved_tasks_are_refused_before_anything_is_opened` (refused before `make` or any text read; access counter 0; pool/test-partition overlap refused) |
| no test reads a grader | `test_no_grader_anywhere` (AST scan of `sw_port` and the fakes: no rubric / automationbench / `swm2.envs.ab` / grader imports, no `.evaluate(` or `domains/`); the outcome provider is asked for stream refs only |
| re-attempts are diagnostic | `test_reattempt_is_diagnostic_and_feeds_refine` |
| budget knobs and $ cap | `test_budget_knobs_and_run_cap`, `test_peak_hour_refusal_is_for_live_clients_only` |
| SkillWeaver synthesizer flag | `test_skillweaver_synthesizer_flag_retry_loop_and_gate`, `test_skillweaver_synthesizer_fails_instead_of_merging_violating_code` |
| verbatim prompts and checked edits | `test_vendor_prompts_are_verbatim_and_edits_apply` (all declared edits apply; the five SkillWeaver template texts are compared byte for byte with the upstream checkout when it is present) |
| CUAWright ports | `test_regression_replay_after_update_marks_drift_suspect`, `test_fill_proposer_fills_or_declines`, `test_input_gate_methods` |
| evidence log | `test_evidence_log_is_hash_chained` |
| the skills team's hooks (their tests, replacing my former `_ReadmitView` test) | `test_lift_l2_hook_blocked_lift_stores_nothing_then_lifts`, `test_programs_in_output_reads_skillweaver_python_code` |

**Results:**
- `test_swm2_skills_sw_port.py` (round 3b, after the hooks): **18 passed** in the AB venv and **18 passed** in the
  main venv. Most tests are marked `needs_sandbox` and skip where the swm2 sandbox is unavailable; none skipped here.
- Full AB-venv swm2 suite: round 3 **297 passed, 4 skipped, 0 failures** (§9); round 3b in §10.4.

## 7. Hard rules: how they hold

- **$0.** Only fakes were used. `live_clients` exists but is never called (`pragma: no cover`).
- **Development data only.** The `is_dev` guard runs before `make` or any text read. The fakes use their own
  reserved names; no AB task file was opened or printed.
- **No grader, hidden state or answers in learning code** (§6).
- **Generated code runs only via `run_sandboxed` with an `EffectBroker`.** There is no `exec` anywhere in
  `sw_port`. Bubblewrap was not touched.
- **Not changed:** thresholds, L2 semantics, `ab.py` and the snapshots. The skills team's files were read, not
  edited. No `results/` directory was touched by this work.
- **No git commit, stash, checkout or reset was run.**

## 8. Live-pilot cost estimate

Setup: 20 stream tasks, 40 pool tasks, builder ds-pro (`deepseek-v4-pro`), executor ds-flash. Not run.

**Assumptions**, from `swm/llm.py` prices and the cost ledger:
- **ds-pro prices:**
  - peak: $1.32 / 1M input, $3.96 / 1M output;
  - off-peak: half that.
- **One synthesis or refine call** (ledger mean of `skill_synthesize`): 3,812 in / 10,743 out tokens. That is
  $0.0238 off-peak and $0.0476 peak.
- **One small builder call** (propose, practice args, judge, gap, fill): bounded to about 3,000 in / 800 out by the
  port. That is $0.0036 off-peak.
- **One executor episode** (round-2 estimate from the ledger):
  - low: $0.0063;
  - central: $0.0109;
  - high (peak): $0.0219.
- **Episode bounds.** At most 20 + 40 + 20 + 40 = 120 episodes with the defaults: each pool task runs at most once,
  plus ≤ 1 re-attempt and ≤ 2 synthetic episodes per stream task.

| scenario | executor episodes (stream + pool + re-attempt + explore) | executor | builder calls per stream task (synth / small / refine) | builder | **total** |
|---|---|---|---|---|---|
| low (off-peak) | 70 (20 + 40 + 0 + 10) | $0.44 | 0.5 / 1 / 0 | $0.31 | **$0.75** |
| central (off-peak) | 90 (20 + 40 + 10 + 20) | $0.98 | 1.5 / 3 / 0.3 | $1.07 | **$2.05** |
| high (peak prices, all caps hit) | 120 (20 + 40 + 20 + 40) | $2.63 | 3 / 6 / 1 | $4.66 | **$7.29** |

**Recommendation:**
- `run_cap_usd=8` with `refuse_peak=True`. Off-peak, the realistic range is $0.75–$2.05 and the worst case is about
  $4.
- Keep `builder_tokens_per_task=120000`. The ledger mean synthesis call uses about 14.6k tokens, so this cap allows
  about 8 synthesis-sized calls per task.

## 9. Full-suite result

Full AB-venv swm2 suite on the final code (`PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python -m
pytest -q tests/swm2`): **297 passed, 4 skipped, 0 failures** (327 s).

- The 297 include the 17 `sw_port` tests and tests other teams added in parallel.
- The round-2 baseline was 246 passed, 4 skipped.
- The one warning is the existing `Unknown config option: timeout`.
- One small fix landed after that run: `SWLoop` now materialises one-shot `pool` / `practice_instances` iterables
  before the guard. Before, a generator pool was consumed by the dev guard, so the test-partition check and the pool
  saw nothing. A regression check was added to the reserved-task test.
  - The sw_port tests pass again: 17 in each venv.
  - Nothing outside `sw_port` and its test imports the package, so the suite result above still holds.

## 10. Round 3b: the loop in the NEO harness (`swm_pro_1x_practice`), $0

Context from the lead:
- The item-A resynth gave 9 skills at `admitted_L1` and 0 at L2; 8 of the 9 had no bindable other instance.
- The NEO pilot builds (10 learning tasks, no practice) produced 0 skill candidates.

The practice loop, which brings natural instances from the practice pool, is therefore the main lever.

### 10.1 Files

**Edited (authorised; Team NEO is finished):**
- `experiments/p2/neo_ab/components.py`:
  - `PRACTICE_BUDGET`, `practice_budget`, `BUDGETS["1x_practice"]`;
  - `make_build` accepts `swm_<pro|flash>_1x_practice`;
  - the slot `SWPractice`;
  - `practice_guard`.
- `experiments/p2/neo_ab/harness.py`:
  - `run_learn` builds `SWPractice` for a `*_practice` build (the stub otherwise), saves the checkpoint after each
    practice step, and writes `practice/report.json`;
  - `fake_model("practice")`;
  - `factors` gains a `practice` factor;
  - `--pilot-pool`.
- `src/swm2/skills/sw_port/practice.py` (ours):
  - the public `kit.bind_args`;
  - `SWConfig.obs_limit` / `exec_max_tokens`, so practice episodes run under the stream's protocol;
  - natural pool traces persisted in `<root>/natural_pool.jsonl` and reloaded on resume (each passes the guard
    again);
  - trace ids stay unique across a resume.

**New:**
- `experiments/p2/neo_ab/protocol_outcome.py`: `StreamOutcomeBit`, the outcome bit for re-attempts (§10.3).
- `experiments/p2/neo_ab/test_neo_ab_practice.py`: 6 tests.
- `experiments/p2/neo_ab/practice_cost.py`: the cost estimate (§10.5).
- `src/swm2/skills/sw_port/fakes.py`: `ScriptedPracticeBuilder`.

### 10.2 Wiring

After each learning-stream task, `run_learn` calls `SWPractice.run(sw, after_ref=ref, ...)`, which does the
following:

1. **Observe.** Every captured stream trace of the build's skills component that has not been observed yet goes to
   `loop.observe(trace)`.
   - Outcome bit only; the score is dropped.
   - After a resume this covers all earlier stream tasks, so the loop's natural store is rebuilt.
2. **Step.** `loop.step(ref)`, with commits authored `learner/L2`.
3. **Save.** `sw.save()`, so the loop's library updates are in the checkpoint and the frozen snapshot's head matches
   its checkpoint.

**What the loop shares with the build** (one library, one provenance chain):
- the build's bound skills component: its library (in the knowledge repository), its call log (`llm_calls.jsonl`), its
  validator and adapter;
- its learner run id.

The loop's own files are outside `system/`, so they are not part of the snapshot digest:
`builds/<b>/practice/{executor_calls,sw_evidence,natural_pool}.jsonl` and `report.json`.

**Models:**
- The builder model (`ctx.llm_for(build.builder, "practice")`: the guarded live client, or the fake) drives
  proposer, synthesis, judge, refine and repair. Usage is booked as `learner_practice`.
- The executor is the build's stream executor, booked as `practice_executor`. It runs under the stream's protocol:
  turns, actions, final turn, budget line, the dev's observation limit, completion tokens.

**Guards:**
- `practice_guard`: AB uses `swm2.envs.ab.is_dev`; toy uses the toy's task refs. Both refuse the partition's
  `exclude`.
- `test_partition=test_dev`: an overlap is refused (`ValueError`) before any episode runs.
- The pool never contains a stream task.

**Budget** (`BUDGETS["1x_practice"]`):
- The 1x learner, unchanged: `learn_config` is identical to `swm_pro_1x`, and `builder_tokens` stays 120k for the
  learner.
- Plus `practice_episodes` 7 = 4 pool + 1 re-attempt + 2 synthetic.
- Plus `practice_builder_tokens` 120k. The builder-token cap per task is therefore 240k, split so that practice can
  neither starve nor enlarge the learner.
- Run cap: the harness's `--cap` for live runs (the loop's guard also reads the run id's ledger spend); unlimited
  with fakes.
- Peak hours are refused for live calls.

**Existing builds** (`practice_episodes` 0): only the stub, which never runs; no save, no new file. Presets,
`Build.as_dict`, the default plan and its sha256 are unchanged (`DEFAULT_BUILDS` / `OPTIONAL_BUILDS` / variants are
not touched: the new build is run with `--build swm_pro_1x_practice`).

I checked this against HEAD. I ran the HEAD copy of `neo_ab` (exported with `git show`) and the new one on
`swm_pro_1x`, `swm_flash_1x` and `notes_flash` (toy, 6 learning tasks). The two match in:
- learn-log rows (without wall-clock seconds);
- every snapshot field;
- the file list outside `.git`.

The exceptions are the knowledge and map heads, tree and content digest. Two HEAD runs differ in exactly the same
fields (timestamps in commits).

**Pilot partition.** `partition.pilot` empties the practice pool. `--pilot-pool` (with `--pilot`) keeps the full
partition's pool (240). The hash is recomputed and `parent_sha256` is kept, so the PREREG check still names the
parent.

### 10.3 The re-attempt outcome bit: the one new evaluator call (please review)

Re-attempts (evidence class 2, diagnostic) need the protocol's outcome bit for a fresh copy of a stream task. The
brief allows exactly that ("Re-attempts with grader outcome on learning-stream tasks ... Do not add new grader access
anywhere else"). It is `neo_ab/protocol_outcome.py::StreamOutcomeBit`:
- it answers only for the build's learn refs: any other ref raises `PermissionError` before the evaluator is
  touched;
- it returns only `bool(success)`;
- it counts its calls (`outcome_calls` in every practice row and in the report).

Where it is enforced:
- `test_single_evaluator_call_site_in_neo_ab` pins it as the only `.evaluate(` in `neo_ab` (one call, after the
  stream check) and checks that `sw_port` has none.
- NEO's own static check (no `.evaluate(` in `components.py` / `harness.py`) is unchanged and passes. The call is in
  its own module on purpose, not hidden: the harness constructs it by name.
- If the lead prefers no new evaluator call, set `practice_reattempts` to 0. `SWPractice` then passes no provider and
  the loop skips re-attempts.

### 10.4 Tests and suites

`experiments/p2/neo_ab/test_neo_ab_practice.py`: 6 tests (AB venv 6 passed; swm venv 5 passed, 1 skipped (AB)).

| requirement | test |
|---|---|
| toy dry run of `swm_pro_1x_practice`: a skill reaches `admitted_L2` from pool instances | `test_toy_practice_build_lifts_a_skill_to_L2_with_pool_instances`. Toy, 3 learning tasks: `s-do-refund-v1` reaches `admitted_L2`/execute; its L2 instances are a stream task and the pool task `toy-s0-0004`, which the executor ran without a skill. The same stream as `swm_pro_1x` (no practice) has only `s-do-escalate-v1` at L2. The evidence, builder and executor logs verify. Usage roles are booked. The test variants `swm_pro_1x_practice:all` and `:kn+skills` load the snapshot read-only and call the skills. |
| `practice_judged` never counts | `test_practice_judged_never_counts_in_the_neo_build`. Natural pool episodes are set to 0, the judge calls every attempt a success, and practice touched pool instances. The practice build's L2 set equals the no-practice build's, and every L2 instance is a stream task. With the pool on, the L2 set grows. |
| reserved / test_dev guards | `test_practice_guards_dev_test_dev_and_stream_outcome`. A test_dev task in the pool is refused before any episode (no learn log). A non-dev ref and an excluded ref are refused (`ReservedTaskError`). AB guard = `is_dev` minus exclusions (no reserved name is named or printed). The outcome provider refuses pool and test refs without calling the evaluator. |
| one evaluator call site | `test_single_evaluator_call_site_in_neo_ab` |
| existing builds unchanged | `test_existing_presets_and_builds_are_unchanged` (presets, build parsing, plan lists, `learn_config` equality, factors) |
| AB wiring (fakes) | `test_ab_practice_pilot_dry_run`: `--pilot --pilot-pool`, 2 learning tasks. Every instance touched is a dev task, none in test_dev, logs intact. |

**Suites:**
- AB-venv swm2 suite (`PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python -m pytest tests/swm2`) on
  the final code: **298 passed, 4 skipped, 0 failures** (323.9 s).
- `test_swm2_skills_sw_port.py`: 18 passed in each venv.
- NEO tests (`experiments/p2/neo_ab/`):
  - AB venv: 39 passed, 1 failed;
  - swm venv: 36 passed, 3 skipped, 1 failed.
  - The one failure, `test_neo_ab.py::test_launcher_refuses_and_runs`, is **pre-existing and unrelated**. The test
    uses the current PREREG text as a "draft" that must not launch. The PREREG was finalised at 2443057, so it has no
    draft markers left and the launcher accepts it. A `git archive` export of HEAD, without these changes, fails
    identically.
  - Fixing it means editing `test_neo_ab.py` (e.g. give the test its own draft text). That is Team NEO's file, so I
    left it to the lead.

### 10.5 Cost estimate (real ledger rows, off-peak; `practice_cost.py`)

**Method.** `practice_cost.py` reuses NEO's `cost_model.build_model()` for:
- the 50-turn executor episode (ledger act-token curve of live A/E);
- the swm_pro_1x learner per task;
- the map card.

**Practice per stream task:**

| | low | central | high (caps) |
|---|---|---|---|
| pool episodes (run total capped at the pool size, 240) | 0.5 | 1.5 | 4 |
| re-attempts | 0 | 0.3 | 1 |
| explore episodes | 1 | 1.5 | 2 |
| synthesis-sized builder calls (synthesis + repair/refine) | 0.4 | 1.5 | 6 |
| small builder calls | 2 | 3 | 4 |

**Pricing assumptions:**
- Synthesis-sized calls use the ledger's 55 real `skill_synthesize` / `skill_repair` rows (item-A resynth + smoke;
  these are ds-flash rows priced at ds-pro): 3,587 in (1,587 cached) / 1,519 visible out. High adds their 9,279
  reasoning tokens.
- Small-call prompts were measured by rendering the port's prompts on the AB catalogue: about 2.2k tokens, high 5.2k.
- High builder use is 113k tokens per task, within the 120k practice cap.
- Practice episodes are priced as briefed 50-turn episodes, which slightly overprices them.

| plan | stream executor | low | central | high | cap (high + 15%) |
|---|---|---|---|---|---|
| (a) pilot: 10 learning tasks + practice | ds-pro (builder stream, the default) | $1.16 | $2.02 | $6.43 | $7.39 |
| (a) pilot: 10 learning tasks + practice | ds-flash | $0.46 | $0.74 | $2.99 | $3.44 |
| (a) + its `all` and `kn+skills` on the 10 pilot test tasks | ds-flash test executor | +$0.16 | +$0.17 | +$0.25 | +$0.29 |
| (b) full build: 100 learning tasks + practice | ds-pro | $11.60 | $20.18 | $55.44 | $63.76 |
| (b) full build: 100 learning tasks + practice | ds-flash | $4.62 | $7.41 | $27.93 | $32.12 |
| (c) `swm_pro_1x_practice:all` + `:kn+skills`, 100 test_dev tasks, 1 rep | ds-flash | $1.64 | $1.74 | $2.47 | $2.84 |

**Breakdown, central:**
- (a) ds-pro stream: learning $0.63 + practice $1.39 (33 executor episodes $1.26, builder $0.13).
- (b) ds-pro stream: learning $6.32 + practice $13.86 (330 episodes $12.59, builder $1.27).

**What drives the cost.** Practice is mostly executor episodes. With the PREREG's builder-model stream (ds-pro), each
practice episode costs about 4.4x a ds-flash one. The full build's central $20 alone approaches the $25 round-3 total.

Options for the lead:
- run the practice build with `--stream-executor ds-flash` (central $7.41);
- or lower `practice_pool_episodes` / `practice_synthetic`;
- the natural pool episodes are the lever. SkillWeaver's explore episodes (`practice_synthetic`) buy coverage only,
  never L2, so they are the first to cut.

### 10.6 Open issues (round 3b)

- **Material gate.** The loop synthesizes only from stream episodes the protocol marked successful (`input_gate`
  "auto" → outcome).
  - On the AB fake dry run every stream outcome was a failure, so the loop synthesized nothing there.
  - The L2 learner's own candidates are laddered by the loop regardless (natural L2 cases from pool runs).
  - If live success is low, consider `input_gate="self_verify"` for stream material.
- **The pilot needs `--pilot-pool`.** Without it the pilot's pool is empty and the loop has nothing to run.
- **Re-attempts need an open skill.** They run only while a skill whose source is the current stream task is still
  open. On the toy, skills reached L2 before their re-attempt slot, so re-attempts were rare.
- **Pool selection is lexical.** Each pool task runs once.
- **Practice executor is the stream executor.** It sees no briefing, no knowledge and no map card: a plain executor
  produces the natural instances.
- **NEO launcher test** fails before and after this change (§10.4); it needs Team NEO's test file updated.
