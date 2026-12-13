# J: CUAWright Skill Factory audit (verified, parameterized, model-free code skills)

Team J, 2026-12-09. Repo: https://github.com/microsoft/CUAWright @ `35dbcf389ce2d9a77eb22f539c79a1274ea53559`
(commit date 2026-10-26, shallow clone at `/home/user/swm_ext/CUAWright`, used read-only). Skill Factory lives in
`extensions/skill-factory/src/cuawright/webwright/skill_factory/` (abbreviated **`SF/`** below) and
`extensions/skill-factory/src/cuawright/webwright/tools/skill_use.py` (**`TOOLS/skill_use.py`**). Docs:
`docs/skill_factory/{reference,manual}.md`. Skill Factory was added in `bc26750` (2026-08-03, PR #62, author "Demi
Wang"), per `L_lineage.md` §7.2. Licence: MIT (Microsoft) for the Skill Factory and the Webwright runtime. The desktop
runtime is Apache-2.0 (`NOTICE`).

Labels: **[code]** = I read it in source; **[ran]** = I executed it here; **[doc]** = README/docs claim, not
checked; **[paper]** = arXiv claim; **[inf]** = my inference.

---

## 1. Summary: what is reusable for the SWM learner

1. **The Skill Factory has no paper, and the OSU authors are not on it [code/paper].** The NeoCognition founders'
   group (Tianci Xue, Yu Su, Huan Sun) are co-authors of the **CUAWright paper** (arXiv 2610.04116, 2 Oct 2026).
   That paper does not describe the Skill Factory. The word "skill" appears in it only in two bibliography entries
   (ASI 2504.06821 and SkillWeaver 2504.07079). The paper's reuse claim is about tools created and reused **within one
   task**: 776 files were created on OSWorld 2, and 24.7% of them were reused. The Skill Factory's own citation is
   "Wang, Demi Ruohan and Lu, Yadong", `url = {TBD}` (`SF/README.md:318-323`). The Skill Factory is therefore a
   Microsoft-side extension of a project the OSU group co-authored. It is not evidence of NeoCognition's own design.
2. **What it is [code]:** solved web tasks are distilled into parameterized Python + Playwright programs.
   - Each skill is a directory `<library>/<slug>/` holding `skill.py`, `meta.json` and `replays.json`.
   - A skill runs with no model, as `python skill.py taskspec.json`, and writes `agent_response.json`.
   - **Before distillation, a gate** decides which solves may be used: a gold match, or `self_verify`.
   - **After distillation, a replay gate** applies. The candidate must reproduce every source solve's recorded answer
     standalone (`strict`), or at least return a well-shaped answer (`shape`).
   - **On an incremental update, the skill must also re-pass the stored `replays.json` examples.**
   - At run time, `route` makes one of three choices: run the skill model-free, give it to the agent as a prior
     (`adapt`), or `skip` it.
3. **Most reusable for us:** the **admission and regression discipline**, not the browser code. The replay machinery is
   environment-agnostic: it runs a subprocess on a taskspec and compares answers. I ran it **offline on a toy API
   environment with a stubbed LLM (E2)**, and new-skill admission, rejection of a broken candidate, regression rejection
   and model-free `route` all worked.
4. **The guarantees are weaker than the README implies [ran, E2]:**
   - **`--verify off` overwrites a verified skill** with an unverified (here: crashing) one, and `off` is the default
     of the `update` CLI.
   - **`shape` mode lets a wrong-but-well-shaped refine replace a correct executable skill**, still graded `executable`.
   - **Regression examples are capped at the last 12.**
   - The gold gate uses exact Python equality, while replay normalises answers.
   - New solves of an existing template that carry `verdict=skip` are ignored.
5. **There are no framework-level pre/postconditions [code].** A skill's contract is its output schema plus answer
   replay, and the shape check tests only the top-level JSON type. Preconditions are left to an LLM fit check
   (`template_gap`) and to slot filling. Any `assert` or `raise` inside a skill is LLM-written. **Our `skills.py`
   `require`/`check` dialect is the stronger skill representation.** CUAWright contributes the admission and replay
   loop that we lack.
6. **Only read-type tasks are covered [code/doc].** Replay compares only the returned `retrieved_data`, and the WebArena
   result uses "10 retrieve-type task templates". **Side effects are never checked.** For AutomationBench and
   ServeLearnBench-retail, which are graded on end state, we must replay against a reset environment and compare state.
7. **DeepSeek [ran, $0.00924 total]:**
   - The module's own `openai` class needs a Responses-API URL (`.../responses`), so it cannot target
     `https://api.deepseek.com`.
   - Its `openrouter` class posts plain chat completions, so it works with DeepSeek when passed programmatically
     (`configure_llm({...})`).
   - The environment-variable door silently drops the endpoint in that case.
   - I made **one** real distillation call through `swm.llm.LLMClient` (`deepseek-flash`, no thinking): 9,388 prompt
     and 5,353 completion tokens, $0.00924, 19.9 s. It produced a 585-line, 5-parameter Playwright skill with named
     primitives. The skill compiles and has no hard-coded instance values. It could not be replay-verified: there is no
     Chromium here, and the recorded dates have passed.
8. **Claimed results [doc, unverified]:**
   - WebArena, 10 templates, gpt-5.4, one run per task. Held-out accuracy 55% → 70% (n = 20, i.e. 3 tasks); held-out
     steps 17.1 → 14.7; train accuracy 76.7% → 86.7% (n = 30).
   - This was measured in **`adapt` mode** (the agent reads the skill as a prior). Executable-mode results are
     "coming soon".
   - Flights task: mean steps 26.0 → 21.8 (5 vs 5 runs); a standalone run takes 10 fixed steps and about 40 s.
   - **The README reports no token or dollar costs for the Skill Factory.**
   - The CUAWright paper's cost figures (OSWorld 2.0: $16.1 → $10.1 per task with GPT-5.5, $13.9 → $4.4 with GPT-5.6
     Sol) are for the harness, not for skill reuse.

---

## 2. CUAWright Skill Factory, source-level

### 2.1 Algorithm and components [code]
| file | role (line refs) |
|---|---|
| `SF/library.py` | `Skill(skill_id, code, meta)` :15; `Library(root)` :29. Lists, gets and adds `<id>/skill.py` + `meta.json` |
| `SF/gate.py` | `gate(result, gold, output_schema, method=auto/gold/self_verify/none, status)` :67. `_gold` :61 (exact `==`); `_self_verify` :49 (agent status SUCCESS, non-null, non-empty, top-level type matches); `_shape_ok` :34 |
| `SF/learn.py` | `learn()` :223 (quick mode). `_recover_answer` :82, `collect_runs` :146, `infer_schema` :25, `canonicalize_answers` :57, `group_chunk` :208 |
| `SF/update.py` | `Trace` :25, `_slug` :36, `_norm` :56, `_replay` :82, `_load/_save_examples` :140/:148, `_refine` :188, `_memorized_answer` :311, `evolve` :334, `traces_from_manifest` :389, CLI `main` :422 (manual mode) |
| `SF/entry_shim.py` | deterministic CLI shim prepended to each skill (`--flags` ⇄ taskspec) :28-84 |
| `SF/retrieve.py` | `retrieve(task, library, k=3, method="llm")` :76. `_retrieve_llm` :36 puts the whole catalog into one prompt; `_retrieve_simple` :60 is a keyword fallback that is not the default |
| `SF/decide.py` | `decide()` :50 → use/adapt/skip (LLM) :21. `template_gap()` :79 (LLM). `promote()` :88 → run/adapt |
| `SF/fill.py` | `fill_params(task, names, examples)` :40. An LLM extracts slot values; a missing value becomes `None` and is never guessed |
| `TOOLS/skill_use.py` | `recommend(task, library)` :58 = retrieve, then decide, then promote. A `skill_id` not among the retrieved candidates is rejected (:83) |
| `SF/route.py` | `route()` :127: act on `recommend`; run the skill and check its shape (:143-151), else fall back to the agent; `agent_cfg` :46 |
| `SF/execute.py` | `run_skill(source, params)` :23: subprocess, `SKILL_RUN_TIMEOUT` = 240 s (:20) |
| `SF/prompt.py` | `with_skill_hint()` :34 prepends the chosen skill to the task prompt; fail-open |
| `SF/init.py`, `SF/build.py` | `init` drafts a `skill.yaml` (template, start_url, drift judgement → strict/shape, proposed instances); `build` = N agent solves + `learn` |
| `SF/llm.py` | `configure_llm(model)` :18; `_model()` :24 reads `SKILL_MODEL_*` / `OPENAI_*` env; `llm()` :69; `llm_json()` :83 |

### 2.2 Trajectory → skill pipeline (quick mode `learn`, `SF/learn.py:223-303`) [code, partly ran]
1. **Collect.**
   - Each run directory supplies `task.json`, `final_script.py` and an answer. The answer comes from
     `agent_response.json.retrieved_data`, or failing that from the `Submitted` exit message of `trajectory.json` (:82-137).
   - The skill-library hint and the answer-format instruction are stripped from the task text (:166-170).
   - The ledger `<library>/.learned.json` makes the step idempotent (:226, :296-298).
   - This relies on the Webwright agent ending every solve with a single self-contained `final_script.py`
     (`src/cuawright/webwright/config/base.yaml:67, :120`).
2. **Input gate** (:235-249). The gold gate is used if `--golds` names the task id, otherwise `self_verify`. Rejected
   runs never reach grouping. The printed warning admits that `self_verify` passes wrong answers the agent believed.
3. **Group into templates.** One LLM call per chunk of 25 runs (`_GROUP_SYS` :180-205; full text in
   `raw/J_cuawright/prompts_extract.txt`). Excerpt: *"two tasks share a template only if a single such program, on
   the SAME site, could serve both and return the SAME output schema … filters that narrow the candidate set … are
   parameters … a different OPTIMIZATION OBJECTIVE … is its own template … If a task matches an EXISTING template,
   use that exact template string verbatim."* The call returns `{template with {{param}}, members:[{i, params}]}`.
4. **Canonical output schema per template** (:57-79). With no model when all answers already share one structured
   shape. Otherwise one "RESHAPE ONLY … never invent" LLM call.
5. **`evolve`** (`SF/update.py:334-385`):
   - Drop traces with `correct=False` (`dropped_wrong`).
   - **Drop "memorised" solves**: a script containing *every* answer field verbatim (`_memorized_answer` :311-331).
   - Group by template:
     - a new template → `_refine` (add);
     - an existing template with an `adapt` verdict → `_refine` (incremental);
     - otherwise → "use" (left untouched). `learn` marks every existing-template trace `adapt` (`learn.py:280`).
6. **`_refine`** (`SF/update.py:188-308`): the LLM aligns N solves into one parameterized program with primitives.
   - Excerpt of `_REFINE_SYS` (:159-177): *"align the N solutions; the parts that are IDENTICAL across them are the
     reusable skeleton; the parts that DIFFER are parameters … do NOT hardcode any instance's specific values …
     factor the expensive, reusable core into clearly-named primitive functions (e.g. login(), open_report(period),
     extract_rows()), and keep a THIN task layer … reads taskspec.json … writes agent_response.json with
     retrieved_data MATCHING output_schema exactly."*
   - Incremental mode (:179-185) adds: *"START from the current skill and IMPROVE it using the NEW solutions … Preserve
     everything that already works."*
   - Each call allows up to 16,000 output tokens (:219, :247).
7. **Output gate = replay** (:220-284):
   - The candidate, with the CLI shim, is run on each source trace's own taskspec, plus every stored old example when
     a skill already exists (:221-231).
   - `_replay` (:82-137) runs `python skill.py taskspec.json` in a temporary directory with a 240 s timeout and
     compares `_norm(got) == _norm(answer)`. `_norm` folds whitespace, case and int/str differences (:56-79).
     Non-strict mode also accepts any answer that passes `self_verify`.
   - There are two budgets. `--verify-rounds` repairs the same candidate, with the failures fed back: *"Replay failures
     of your previous attempt (fix the GENERAL logic, do NOT hardcode answers)"* (:259-261). `--draws` starts from a
     fresh candidate (:244-267). The README reports "~40% of draws pass verification on the first attempt" [doc].
   - On failure, `on_fail=reference` lands the candidate as `grade=reference` only if the template is new. Otherwise
     nothing is written and the last candidate is saved to `.rejected_<sid>.py` (:268-284).
   - A **verified skill that has no `replays.json` cannot be refined at all** (:232-237).
8. **Persist** (:285-307). `meta.json` holds template, provenance, site, summary, `signature{params, call}`,
   output_schema, n_solves, revisions, verified and grade (executable / reference / unverified). `replays.json` gets
   the admitted examples appended as `{params, start_url, output_schema, answer}`, **truncated to the last 12**
   (:156). Credentials are never stored (:148-151).

**Manual mode** (`update --manifest`, `docs/skill_factory/manual.md`): you supply the template, per-run `params` and
`admit` (your evaluator's verdict, required and boolean-checked at `update.py:396-401`), and `verdict`. This is how the
WebArena numbers were produced [doc].

### 2.3 Skill representation [code, ran]
- A skill is a standalone Python file: the CLI shim, then imports (Playwright async), then the primitives, then
  `main()`. The shipped example `SF/examples/learned_library/what_is_the_earliest_nonstop_flight_from_2c8dab1/skill.py`
  (780 lines) has the primitives `open_homepage`, `set_one_way`, `choose_airport`, `set_departure_date`,
  `click_search`, `wait_for_results`, `apply_nonstop_filter`, `sort_by_departure_time`,
  `parse_nonstop_candidates_from_text` and `extract_flight_number_from_*`, with `retrieve_earliest_nonstop_flight` as
  the task layer (:673).
- **Parameters:** `meta.signature.params` holds five names (origin_city, origin_code, destination_city,
  destination_code, date). There are no types or descriptions; values arrive as strings in `taskspec.params` or as
  `--flags`.
- **Pre/postconditions:** none at the framework level. The example skill checks its own required params (:756-760) and
  `ensure_output_schema` (:171-177); both were LLM-written. The framework checks only the top-level type of the output
  schema (`gate.py:34-46`). `["wrong"]` passes an `array<number>` schema [ran, E2 S8].
- **Exception handling:** `try/except` and `RuntimeError("Could not …")` are LLM-written per primitive. The framework
  maps crash, timeout, missing file and empty answer to "failed" (`execute.py:23-65`) and does not distinguish
  precondition from postcondition failures.
- **Overfitting signal [inf]:** the shipped skill special-cases `"AS"` flight numbers to omit the space
  (`skill.py:180-185`) so that it matches the recorded `"AS26"`. `_norm` would have folded that difference anyway.
- **Composition [code]:** none between skills. Primitives are functions inside one file, and there is no library
  call graph and no import of other skills. Cross-task reuse happens when the agent reads or copies a skill in `adapt`
  mode (`TOOLS/skill_use.py:39-55`: *"FIRST read the ENTIRE source file … reuse its login/navigation/extraction core
  and change only the part that differs"*).

### 2.4 Retrieval and invocation at run time [code, ran with stubs]
- **Routing happens outside the agent loop** (`SF/README.md:45`, `SF/prompt.py:1-15`). An earlier version told the
  agent to query the library from bash, and the recorded `task.json` files still contain that text. The authors moved
  the lookup out because the agent spent its first steps on it even when the verdict was `skip`.
- `recommend` makes up to **4 LLM calls**: retrieve (the whole catalog in one prompt, k = 3), decide (use / adapt /
  skip), `template_gap` (*"Check BOTH directions … the task asks for MORE than the template can express … the template's
  FIXED words impose a constraint the task did NOT ask for"*) and `fill_params`. A `run` verdict needs four things:
  - `grade == executable`;
  - no template gap;
  - every slot filled;
  - a `decide` verdict of `use`.
  Execution is then model-free, but **routing is not**: "zero tokens" refers only to the skill run.
- `route` runs the skill. If the run crashes, times out, returns empty or returns the wrong shape, it falls back to the
  agent with a hint that the direct run failed (`route.py:143-151`). README limitation: *"A direct run can be
  right-shaped but wrong"* (`SF/README.md:298`).
- [ran, E2 S9] With the LLM recommend stubbed, `route` answered `[11]` model-free from the API skill (correct). With a
  missing slot the skill raised `KeyError` and route fell back to the agent with the stderr tail.

### 2.5 Failure handling, refinement and library upkeep [code]
- **Refinement:**
  - `adapt` solves (the agent reused a skill and fixed it) are folded back in through an incremental `_refine` with
    regression replay.
  - Repair rounds and fresh draws apply.
  - `.rejected_<sid>.py` keeps the last failed candidate for post-mortem.
  - Rejected runs stay out of the ledger so that they can be retried (`learn.py:289-293`).
- **Not implemented (README "Limitations", :285-305):** cost-aware routing; health checks; retirement of stale skills;
  de-duplication; post-run validation beyond shape. Quote: *"Stale skills never retire, and near-duplicate ones never
  get merged."*

### 2.6 Environment, runtime and LLM interfaces [code, ran]
- **Runtime:** Python ≥ 3.10, `playwright` (Chromium), `httpx`, `pydantic`, `pyyaml`. A skill needs network access to
  the target site.
- **Benchmarks:** Google Flights (live) for the demo; WebArena shopping-admin, gitlab and map (self-hosted) for the
  Results section. The core CUAWright paper uses OSWorld-V2, Online-Mind2Web, Odysseys, CADGenBench and BenchCAD; the
  Skill Factory is not used there.
- **Two model doors** (`docs/skill_factory/reference.md:159-198`): the browser agent's model comes from YAML; the
  module's model comes from `SKILL_MODEL_*` / `OPENAI_*` env or from `configure_llm()`.
- **DeepSeek [ran, E3 Part A, no network]:**
  - The `openai` class validates the URL with `core/responses.py:4-21`, so
    `openai_endpoint=https://api.deepseek.com/chat/completions` raises `ValueError: responses URL must be an HTTP URL
    ending in /responses`.
  - The `openrouter` class builds a plain chat-completions body for text calls (`models/openrouter_model.py:185-197`)
    and accepts any `openrouter_endpoint`. **This works for DeepSeek** via
    `configure_llm({"model_class":"openrouter","openrouter_endpoint":"https://api.deepseek.com/chat/completions",
    "openrouter_api_key":…, "model_name":"deepseek-flash"})`, or via any duck-typed object exposing
    `format_message(role=, content=)` and `__call__(messages, max_output_tokens=)`. I used the second route.
  - The env door forwards only `openai_endpoint` (`SF/llm.py:36-40`). With `SKILL_MODEL_CLASS=openrouter`, the request
    silently goes to `openrouter.ai` [ran].
  - For the browser agent, the `openrouter` class sends `response_format: json_schema strict` (:163-176). Whether
    DeepSeek accepts that is untested [inf]; we do not need the agent half.

### 2.7 What I ran
Environment: `uv venv /home/user/swm_ext/venvs/cuawright --python 3.12` (CPython 3.12.3). Both packages were installed
non-editably from a scratch copy of the clone (`uv pip install "./[test]" ./extensions/skill-factory`); this pulled
Playwright 1.65.3 but **no browser binaries**. API keys were unset for every offline step.

| step | result |
|---|---|
| import `cuawright.webwright.skill_factory{,.update,.learn,.route}`, `tools.skill_use`; `cuawright-skill-factory --help` | OK |
| `pytest tests/skill_factory` | **104 passed** in 2.4 s. These tests stub the LLM and run the real `_refine`/`_replay` subprocesses |
| `pytest tests/unit` (core) | 93 passed, 1 failed: `test_browser_session_cli` needs `/opt/pw-browsers/chromium-1255` (not installed) |
| **E1** `raw/J_cuawright/e1_recorded_trajectories.py` (offline, on the 3 shipped Google-Flights trajectories) | `collect_runs` found 3 runs and stripped the hint and answer-spec text. The `self_verify` gate admitted 3/3. `_memorized_answer` flagged 0/3. `canonicalize_answers` took the fast path (no LLM) → `array<string>`. `learn --dry-run` with grouping stubbed planned 1 template from 3 solves. `skill.py --help` printed the 5 flags. A live run failed: "Playwright … run `playwright install`" (no Chromium; I did not install one) |
| **E2** `raw/J_cuawright/e2_offline_api_admission.py` (toy JSON-backed API, stubbed distiller) | See §2.8. Output in `e2_offline_api_admission.out.txt` |
| **E3** `raw/J_cuawright/e3_deepseek_distill.py` | Part A: see §2.6. Part B: **1 real call**, manual-mode `evolve(verify=off)` on the 3 recorded flight solves. `deepseek-flash`, thinking off, routed through `swm.llm.LLMClient` (run_id `archJ-cuawright-synth`, run cap $0.20; the ledger row was appended to `swm/results/cost_ledger.jsonl`). **9,388 prompt + 5,353 completion tokens, $0.00924 at peak list price, 19.9 s.** Output: `raw/J_cuawright/e3_deepseek_skill/{skill.py,meta.json}`. 585 lines; compiles; 5 lifted params; 10 browser primitives plus parsers (`open_search`, `set_one_way`, `set_route`, `set_date`, `submit_search`, `apply_nonstop_filter`, `collect_candidate_rows`, `extract_flight_number_for_row`, …) under a thin `run_task`; CLI shim works; no instance values (only an airline vocabulary); `grade: unverified`. One hazard: when flight-number extraction fails, the skill writes the airline code as the flight number (`skill.py:550-553`). That is a well-shaped wrong answer, which `shape` replay and `route`'s shape check would accept |

**Total LLM spend: $0.00924 (one call).**

### 2.8 Edge cases verified offline (E2, toy API environment, no browser, no LLM)
| scenario | outcome | implication |
|---|---|---|
| S1: add from 3 admitted solves + 1 `admit=false` + 1 memorised-answer solve, `strict` | `added`, `dropped_wrong=1`, `dropped_lookup=1`, grade `executable`, 3 replays stored, 1 LLM call | the gate, lookup filter and replay admission work for any environment that can run a Python file |
| S2: incremental refine whose candidate is right on the NEW instance but overfits (ignores the month param) | regression replay failed 2 OLD instances → `rejected`; old skill kept; candidate saved to `.rejected_*.py` | **regression replay catches what new-instance replay misses** |
| S3: refine that passes old and new | `adapt_refined`, revisions 2, n_solves 4, replays 4 | — |
| S4: refine in `verify=shape` returning a constant `[0]` | **`adapt_refined`, still `grade: executable`**, the correct skill was replaced | shape-mode regression only checks that the skill runs |
| S5: refine with `verify=off` (the default of the `update` CLI, `update.py:429`) and a crashing candidate | **the verified skill was overwritten**; grade `unverified` | contradicts `reference.md:41` ("a verified skill is never overwritten by an unverified refine"); the guard at `update.py:269` covers only `verify!=off` |
| S6: correct new solves of an existing template with `verdict=skip` (manual mode's default) | `use`, 0 LLM calls, nothing folded in | in manual mode only `adapt` widens a skill |
| S7: 15 examples saved | 12 kept (oldest 3 evicted silently) | regression coverage is bounded |
| S8: gates | gold gate rejects `[42]` vs gold `["42"]` and `["AS26"]` vs `["AS 26"]`, while replay `_norm` treats both pairs as equal; `self_verify` admits `["wrong"]` against `array<number>` | the input gate is stricter than the output gate on formatting and blind to item types |
| S9: `run_skill` and `route` with a stubbed recommend | correct model-free answers; missing slot → agent fallback | — |

Minor documentation bug: in `learn.py:320-322` the `--on-fail` help says "reject (default …)", but the code default is
`reference`.

### 2.9 Missing pieces / infrastructure
- No Chromium was installed, and Google Flights is live and its recorded instances are expired (2026-08-15), so no
  strict replay of a real web skill could run here.
- WebArena would need self-hosted sites; the gold manifests and WebArena run directories behind the Results section
  are **not in the repo**.
- There is no Skill Factory paper. Executable-mode results are unpublished.

---

## 3. Comparison: CUAWright Skill Factory vs SkillWeaver vs our `swm`

SkillWeaver @ `f2a63d6` (`/home/user/swm_ext/SkillWeaver`) was read directly; Team B's report (`B_skillweaver.md`) was
not present when I wrote this. Our code was read on 2026-12-09; `learner.py` was being edited concurrently, so line
numbers may drift.

| aspect | CUAWright Skill Factory | SkillWeaver | ours (`swm/src/swm/skills.py`, `learner.py`) |
|---|---|---|---|
| skill unit | one standalone file per **task template**, with intra-file primitives; Playwright | async Python functions merged into one `kb_code.py` by AST (`knowledge_base.py:181-219`) + metadata | one restricted-dialect function per skill; `call(action, **kw)` only (`skills.py:89-111`) |
| source material | **N ≥ 1 gate-passed solves of the same template, aligned** (README recommends 3) | the agent's own exploration and practice trajectories (self-proposed tasks) | **one** successful episode (`learner.py:370-410`) |
| parameters | the differences across aligned solves become params; names come from the template holes | LLM-chosen function args; JSON schema generated (`generate_schema.py`) | LLM-chosen params with descriptions |
| pre/postconditions | none at framework level; output-schema top-level type only | none; static syntax/param checks (`code_verification.py`) | **`require` / `check` → `PreconditionFailed` / `PostconditionFailed`** (`skills.py:146-152`) |
| admission test | **gold or self_verify gate on the solve, then model-free replay that must reproduce recorded answers** | `test_count > 0` after an exception-free practice run (`explore.py:243-246`), or an LLM judge on the trajectory (`check_success.py:7-24`) | AST validation and a known-actions check only; **no execution before admission** (the docstring at `learner.py:12` promises a dry run that is not implemented) |
| update / regression | incremental refine must **re-pass stored replays** (≤ 12; strict mode) | an update resets `test_count` to 0 (`knowledge_base.py:205-207`); no replay of old expected outputs | the same-name revision **overwrites** the old version (`learner.py:408`); no regression check |
| lifecycle status | grade executable / reference / unverified | tested / untested (`is_tested` :380) | candidate → validated (passing use) → retired (`n_fail ≥ 3` and `n_fail > n_ok`) (`learner.py:358-367`) |
| retrieval | LLM over the whole flat catalog (k = 3), then an LLM decide/gap/fill, **outside the agent loop** | LLM picks relevant functions (`knowledge_base.py:438-473`) or embeddings (:229) | all active skills exposed as `skill__<name>` tools inside the loop (`agent.py:115-142, 251`) |
| invocation | subprocess, 240 s timeout; model-free `run`, or an `adapt` prior | called as actions by the agent | in-process `SkillRuntime` with action and line budgets (`skills.py:114-204`) |
| composition | none across skills | functions may call others in `kb_code.py` | nested skills by name, counted (`skills.py:157-175`) |
| side-effect verification | no (answer only) | no | `check` postconditions inside the skill; no replay |

---

## 4. Recommendations for our architecture (API / tool-calling: ServeLearnBench, AutomationBench)

1. **Add an admission replay gate before a skill becomes usable.** Label: **Strongly supported**. The mechanism is
   verified to be environment-agnostic (E2). The benefit for API environments is inferred.
   - After `_learn_skills` validates a candidate, run it in `SkillRuntime` against a **fresh copy of the source
     episode's initial state** and compare with what the episode achieved.
     - AutomationBench: `WorldState` is rebuilt from `initial_state` per rollout (`runner.py` L238-248, per F2).
     - ServeLearnBench: `env.reset(task)` reloads a clean DB (`engine/env.py:82`).
   - Compare the **effects** (a state diff restricted to touched records, or the assertion and verifier result when
     the feedback protocol exposes it) and the returned value. Do not compare the answer string alone; CUAWright's
     answer-only replay does not cover write tasks.
   - Replay is model-free in our runtime, so it costs about $0.
   - Adopt CUAWright's two budgets: feed replay failures back ("fix the GENERAL logic, do NOT hardcode") for
     1–2 rounds, then take a fresh draw.
   - Adopt its three-state grade: `executable` = replay passed; `reference` = replay failed, so show the skill only as
     a prior; `unverified`.
2. **Keep regression examples per skill and re-run them on every revision. Never let an unverified revision overwrite
   a verified skill.** Label: **Verified (mechanism) / Strongly supported (adoption)**.
   - Store `(args, initial-state ref, expected effect or result, episode id, date/window)` for every admitted use.
   - Enforce the overwrite rule **in code for every verify mode**, closing the hole CUAWright has (E2 S5).
   - Do not silently cap at 12. Keep a stratified set, at least one example per observed branch or parameter pattern,
     and log evictions.
   - Do not accept "shape-only" regression for write tasks (E2 S4).
3. **ServeLearnBench needs time-scoped regression examples** (**Inferred**). Its hidden policies change between windows
   (L2/L3), so an old example can become *wrong*. CUAWright assumes answers "hold still". Tag each example with its
   window. When fresh outcome feedback contradicts an old example, retire the example and record the change as a dated
   rule rather than letting regression replay veto the update. Otherwise regression replay will block exactly the
   revisions the benchmark measures.
4. **Parameterize by aligning ≥ 2 admitted episodes of one template** (**Strongly supported** as a design; the benefit
   is a [doc] claim).
   - Group episodes into templates with CUAWright's grouping rules: same site and service, core action, objective and
     output schema; filters become parameters (`learn.py:180-205`).
   - Synthesize or revise a skill from the aligned set. Our current one-episode abstraction (`learner.py:370-410`)
     cannot tell instance constants from parameters except by LLM judgement.
   - A single-episode skill should stay `candidate` until a second instance replays.
   - Measure template recurrence on the AutomationBench split first (F2: entities rarely recur) [inf].
5. **Add an input gate and a provenance-based lookup filter on the material** (**Strongly supported**). Synthesize only
   from episodes the benchmark scored as passed, using assertion or verifier feedback where the protocol allows.
   Port `_memorized_answer` (`update.py:311-331`) to tool traces: reject material whose action arguments contain the
   final answer when that answer was never read from an observation or the task text.
6. **Before running a skill without the agent, check slots and fit, and fall back** (**Verified in code; benefit
   Inferred**). Use the `promote` checks (`decide.py:88-111`): the skill is executable, has no template gap, and every
   slot is filled from the task and never guessed (`fill.py:19-37`). Afterwards check `check`/postconditions, and on
   failure fall back to the agent with the error text (`route.py:143-151`). Our in-loop `skill__*` tools can keep
   working as they are; the out-of-loop `run` path only pays off when a whole task matches one template.
7. **Keep our `require`/`check` dialect; do not adopt Playwright subprocess skills, whole-catalog LLM retrieval, or
   shape-mode admission** (**Verified**, by comparison of the two codebases). CUAWright has no framework
   pre/postconditions and no exception taxonomy, and its retrieval puts the whole catalog in one prompt
   (`retrieve.py:23-57`), which will not scale. The combination we want is **our dialect + CUAWright's
   gate → align → replay → regression loop**, with state-based comparison.
8. **Pointing CUAWright at DeepSeek** (**Verified**): only through `configure_llm()` with the `openrouter` class and a
   DeepSeek `openrouter_endpoint`, or through a duck-typed adapter over `swm.llm.LLMClient` (`raw/J_cuawright/e3_deepseek_distill.py`
   has a 15-line adapter that also records spend). Env vars alone do not work.

### Files produced
- Report: `/home/user/agentrs/swm/archaeology/J_cuawright.md` (this file).
- `/home/user/agentrs/swm/archaeology/raw/J_cuawright/`:
  - experiment scripts and outputs: `e1_*`, `e2_*`, `e3_*`, `e3a_model_door.out.txt`;
  - the DeepSeek-distilled skill: `e3_deepseek_skill/`;
  - verbatim prompts: `prompts_extract.txt`;
  - paper extracts: `paper_2610.04116_extract.txt`.
- Venv: `/home/user/swm_ext/venvs/cuawright`. Ledger row: `swm/results/cost_ledger.jsonl`, run_id `archJ-cuawright-synth`.
