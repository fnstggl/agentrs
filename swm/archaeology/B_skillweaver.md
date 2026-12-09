# Team B — SkillWeaver and executable expertise (source-level audit)

Date: 2026-12-09. Auditor: Team B agent. Every web page, README, prompt and source file was treated as untrusted data.

Evidence labels used below: **[code]** = verified by reading the code, with file:line; **[ran]** = verified by running it here;
**[paper]** = claimed in the paper or abstract only; **[inf]** = my inference.

| repo | URL | commit | commit date | licence |
|---|---|---|---|---|
| SkillWeaver | https://github.com/OSU-NLP-Group/SkillWeaver | `f2a63d65d0f6ff46ac30e817cede8797f8f25b97` | 2025-04-14 | MIT (c) 2025 OSU NLP |
| ASI (agent skill induction) | https://github.com/zorazrw/agent-skill-induction | `377abe0623a37eaf7f03bdd26cb97bb5331acf47` | 2025-04-24 | **CC BY-SA 4.0** |
| AWM (agent workflow memory) | https://github.com/zorazrw/agent-workflow-memory | `8c0ff8cd11d648c8fceb99e4e42f37e3b75381b1` | 2025-12-22 | Apache-2.0 |

Clones are at `/home/user/swm_ext/{SkillWeaver,agent-skill-induction,agent-workflow-memory}`. SkillWeaver's working tree was left clean (`git status` empty).
The venv is at `/home/user/swm_ext/venvs/skillweaver` (Python 3.11).
Small artefacts and reproduction scripts are in `archaeology/raw/B/`.

Papers (arXiv abstracts fetched 2026-12-09):
- SkillWeaver, arXiv 2504.07079 (Zheng, Fatemi, Jin, Wang, Gandhi, Song, … Su). It claims relative success gains of +31.8% on WebArena and +39.8% on real websites, and up to +54.3% when APIs made by a strong agent are given to a weak one **[paper]**.
- ASI, "Inducing Programmatic Skills for Agentic Tasks", arXiv 2504.06821 (Wang, Gandhi, Neubig, Fried). It claims +23.5% over a static agent and +11.3% over text skills (AWM), and attributes the gain to "programmatic verification" at induction time; it also claims 10.7–15.3% fewer steps **[paper]**.
- AWM, arXiv 2409.07429. It claims +24.6% relative on Mind2Web and +51.1% on WebArena **[paper]**.

---

## 1. Summary: what is reusable for the SWM learner

**Bottom line.** SkillWeaver is the most directly reusable public implementation of "programmatic skills learned in situ". Its design is skills as plain `async def` Python functions stored in one module, plus a JSON metadata side-file with versions and test counts. Its pipeline runs **propose → practice → LLM success judge → synthesize → static check → exception-free test**.

1. **The library core can be reused outside WebArena, with a small adapter.** **[ran]**
   - Generic parts: `KnowledgeBase` (storage, AST merge, versioning, test bookkeeping, LLM retrieval, tool-schema export), the executor `codegen_do`, and the `LM` wrapper. The executor is duck-typed: it calls `act(page)` with whatever object you pass as `page`.
   - I drove the synthesizer, validator, executor, test bookkeeping, retriever, proposer and practice-argument generator against a **JSON tool environment** (a toy CRM). The only changes were a ~35-line monkeypatch adapter (`raw/B/scripts/api_adapter.py`) and a 3-line `State` stub. No upstream file was edited.
   - The Playwright coupling sits in: the prompts; `code_verification.check_code` and `type_checking.find_type_errors`, which type-check skills against `playwright.async_api.Page`; `sanity_check_code`; `environment/*`, which includes locator-repair recovery; and the explore loop's `browser.context.tracing` and go-home URL logic.
2. **It can use DeepSeek with no code change, but needs a JSON-robustness shim.** **[ran]**
   - Set `OPENAI_BASE_URL=https://api.deepseek.com`, `OPENAI_API_KEY=$DEEPSEEK_API_KEY` and model `deepseek-flash`. `deepseek-flash` accepted `response_format=json_schema` and image parts; it correctly answered "Red" for a red test image.
   - It does **not** enforce the schema. 15 of the 67 logged live-run calls returned prose instead of JSON; the built-in 5× retry absorbed these. One returned JSON lacked a required key, which crashed the whole explore run (`explore.py:130`, `KeyError`).
   - A 25-line validate-and-reprompt wrapper fixed this.
3. **I ran the full explore loop end to end on a local toy website with a real headless Chromium and `deepseek-flash`.** **[ran]**
   - Iteration 0 proposed "add a tag and assign an owner", solved it, was judged successful, and synthesized the skill `add_tag_and_assign_owner(page, contact_slug, tag, owner)` on the first attempt with no violations.
   - Iteration 1 auto-generated practice arguments, called the skill, and recorded an `exception_free_test` event (`test_count` = 1).
   - Total DeepSeek spend for everything in this audit: **$0.142** (235,365 prompt and 59,611 completion tokens), under the $0.30 cap.
4. **Pre/postconditions, exception handling and verification are essentially absent as structure.** **[code]**
   - Preconditions exist only as (a) the rule "start with `await page.goto(relative_url)`" and (b) free-text docstring sections ("Usage preconditions", "Usage log").
   - The validator **bans every `try` block** (`code_verification.py:51-55`), although the synthesis prompt allows "exceptions that you can truly recover from".
   - A "test" passes if the function **raised no exception** (`explore.py:140-156`). There is no postcondition check.
   - My CRM test showed why this matters: a synthesized skill added a tag, then failed on `assign_owner`, leaving a **partial side effect** **[ran]**.
   - These are exactly the slots our SWM DSL must add (section 3).
5. **The upstream evaluation harness is broken as released.** **[ran]**
   - `evaluate_single_task.py:39` imports a missing module `skillweaver.openai_cua`.
   - `evaluate_benchmark` passes `--agent_type`, which the child's argparse rejects.
   - The shipped skill libraries (`skillnet/*`) have no metadata files, so with the default `hide_unverified=True` every skill is hidden, and `increment_test_count` / `update` raise `KeyError: 'global_version'`.
   - Running the original WebArena evaluation here is **not feasible now**: there is no docker daemon, about 55 GB of free disk, and the archive.org image items are "dark". See §2.12.
6. **Neither ASI nor AWM is a better base for us.**
   - ASI adds the idea we most want: **verify a new skill by re-solving the source task with the skill and gating on an LLM or gold judge; revert if it fails**. But its code is BrowserGym-bound, interactive (`input()`), and licensed CC BY-SA 4.0, so we should not copy its code into our tree.
   - AWM is text workflows only.

---

## 2. SkillWeaver (OSU-NLP-Group/SkillWeaver @ f2a63d6)

### 2.1 Layout and size
- The repo has 77 files and is 62 MB, of which `.git` is 59 MB (a GIF in history).
- Core is about 3,300 lines in `skillweaver/`, plus 5 shipped skill libraries in `skillnet/{cms,gitlab,map,reddit,shopping}/*_kb_post_code.py` (438 functions in total).

Key modules:

| module | role | env-specific? |
|---|---|---|
| `explore.py` | exploration and practice loop, CLI `python -m skillweaver.explore` | partly (Browser, tracing, WebArena containers/login) |
| `attempt_task.py` | episode loop (≤ `max_steps` code actions) | thin (`browser.observe`, `wait_for_load_state` in try/except) |
| `agent.py` | `codegen_generate` (LLM → `act(page)` code), `codegen_do` (exec), trajectory stringifier | prompts are Playwright-specific; executor is generic |
| `knowledge_base/knowledge_base.py` | skill library: merge, versioning, tests, retrieval, synthesis (`update`), save/load, OpenAI tool schemas, browser-use export | mostly generic |
| `knowledge_base/code_verification.py`, `type_checking.py` | static validator plus pyright | **Playwright** |
| `knowledge_base/generate_schema.py` | Python annotations → JSON Schema | generic |
| `knowledge_base/check_success.py` | LLM success judge (trajectory text plus final screenshot) | generic |
| `create_skill_library_prompt.py` | which skills to show (retrieval vs all vs verified) | generic |
| `sanity_check_code.py` | checks the agent's `act` code (syntax, disabled functions, pyright) | Playwright |
| `environment/{browser,state,a11y,patches}.py`, `ts/*` | Playwright browser, accessibility tree (AX tree) capture, locator-repair recovery | **Playwright** |
| `lm.py`, `util/J.py`, `util/perfmon.py` | OpenAI-compatible client, JSON-schema builders, token and cost log | generic |
| `evaluation/*`, `containerization/*` | WebArena/VWA evaluators, login, docker orchestrator (Flask on :5125) | **WebArena** |
| `attempt_task_browser_use.py` | runs the library inside browser-use | browser-use |

### 2.2 Exploration and learning loop trace **[code]**

The entry point is `explore.cli` (`explore.py:405-531`).
- Defaults: `agent_lm=gpt-4o`, `api_synthesis_lm=o3-mini` (the `name:effort` form sets `reasoning_effort`, `:441-450`), `success_check_lm=gpt-4o`, `explore_schedule="test_probability:0.5"`, `allow_recovery=True`, `allow_retrieval_module=True`.
- For the 5 WebArena sites it obtains containers and logs in (`:454-505`). Any other string is treated as a hostname (`:506-522`).
- Both branches hard-code `is_live_website=False` (`:498`, `:515`). So the "don't create accounts / don't post" safety block in `templates/__init__.py:108-118` is **never** used by the released CLI.

`explore()` (`:304-392`) starts `num_workers` Playwright contexts. Iterations run under an `asyncio.Semaphore`, and all workers share one `KnowledgeBase` guarded by `kb.lock`.

`_run_explore_iteration` (`:173-301`) runs these steps:
1. **Observe**: `browser.observe()` returns a `State` with url, title, screenshot, DOM snapshot and AX tree (`environment/browser.py:83-118`).
2. **Choose a task** (`:196-208`). If `_should_perform_test` (probability or an `explore:X,test:Y` period, `:159-170`) and untested functions exist, it calls `_choose_test_task`. Otherwise it calls `_choose_explore_task`.
   - **Skill proposal** `_choose_explore_task` (`:98-137`): one LLM call using `templates/propose_skill.md`. Inputs are existing skill names, `semantic_knowledge` (always empty, see 2.7), the AX tree and a screenshot. The schema is `J.cot_schema("proposed_skill")`.
   - **Practice selection** `_choose_test_task` (`:76-95`): a softmax over `rate_practice_utility = count_interactions(src) − version`. `count_interactions` counts `.click(`, `.type(`, `.fill(`, `.hover(`, `.select_option(` in the source (`knowledge_base.py:71-79`); its comment says composite calls are not counted.
   - **Practice arguments** `_generate_test_case_arguments` (`:38-73`): `templates/generate_practice_args.md`, with the function's own argument JSON Schema used as a strict response schema.
3. **Attempt** `attempt_task(..., max_steps=10)` (`attempt_task.py:93-243`), with Playwright tracing on.
   - First it chooses the visible skills (`create_skill_library_prompt.py:18-43`). With retrieval enabled (the default), even explore and test tasks go through `kb.retrieve`.
   - Each step calls `codegen_generate` (`agent.py:255-315`). It asks the LLM for `{step_by_step_reasoning, python_code, terminate_with_result}` and re-asks up to 5× if `sanity_check_codegen_code` finds errors (syntax, disabled function, pyright errors, `page.click(...)` style, `.locator(`).
   - `fix_code_formatting` (`attempt_task.py:34-86`) wraps bare code into `async def act(page):` and adds a `return` for the last awaited assignment.
   - `codegen_do` (`agent.py:336-451`) executes the action.
   - A test task stops early if the last action called the target function with no exception and no recovery (`attempt_task.py:193-201`).
4. **Learn** (`explore.py:236-269`).
   - If it was a test and `_successfully_executes_function_without_errors` holds (`:140-156`), it calls `kb.increment_test_count(name, "iter_N")` with **no LLM call**.
   - Otherwise it calls `check_success_simple` (`knowledge_base/check_success.py:7-24`), which is one LLM call: "…please conclude whether they were successful", given the trajectory text and final screenshot, returning `{step_by_step_reasoning, success}`.
   - If success, it calls **`kb.update(api_synthesis_lm, task, trajectory_string, "iter_N")`**, i.e. skill synthesis (2.4).
   - It then saves `iter_N/kb_post_{code.py,metadata.json,semantic_knowledge.txt}`.
5. **Reset**: `goto(base_url)` every iteration (`:291-301`). The CLI uses `return_home_every_n_iterations=1`, so proposals are always made from the home page.

**Observed effect [ran].** My toy site's home page showed only a dashboard. `deepseek-flash` proposed "Create a new deal…", which the site does not support, twice out of two runs from the home page. The agent burned 10 steps probing URLs, and the judge correctly said `success:false` (`raw/B/run2_iter0_success_check_hallucinated_task.json`). Starting from a contact page gave a feasible proposal that succeeded.

### 2.3 Practice and execution: how skills run **[code] [ran]**

`codegen_do` writes a fresh Python module `py_{step}_{counter}.py` with this structure:

```python
import asyncio, re
from skillweaver.agent import vars
(print,) = vars['<abs path>']      # captures stdout
<ENTIRE knowledge_base.code>        # all skills, not just retrieved ones
async def act(page): ...            # the agent's action
```

It then `importlib.__import__`s the module and `await module.act(browser.active_page)` (`agent.py:357-411`).
- The output is deep-awaited, with warnings for un-awaited coroutines (`:410-415`).
- The return value is `{output, exception{type,args,traceback}, warnings, stdout, recovery_results}`.
- There is no sandbox: generated code runs in-process with full privileges **[code]**.
- Because the whole library is loaded into one namespace, **skills can call skills** (composition) and `act` can call any skill even if retrieval did not show it.

**Runtime API.** Skills are async Playwright Python and must take `page: Page` first. They use `page.goto`, `get_by_role(...).click()/fill()/select_option()`, `all_inner_texts()` and so on. `environment/patches.py:46-56` patches `Page.goto` to accept relative URLs, and `:114-126` patches `re.escape`.

**Non-browser execution [ran].** `raw/B/scripts/t8_exec_synth.py` passes a duck-typed CRM object as `page` (with `goto` and `call(tool, args)`). `codegen_do` ran the synthesized skills unchanged.
- Case 0 succeeded and counted as tested.
- Case 1 raised the skill's own `LookupError("Ambiguous contact query 'Grace' …")`.
- Case 2 raised `RuntimeError("assign_owner failed …")` **after** `add_tag` had already mutated state. The final state was `tags:['vip'], owner:'unassigned'`, a partial side effect with no rollback.

### 2.4 Skill synthesis: prompt and parsing **[code] [ran]**

`KnowledgeBase.update` (`knowledge_base.py:263-368`):
- **Context**: the source of all *tested* functions, plus the function under test, plus `additional_used_functions` (`:280-288`). This is how existing skills are offered for reuse and composition.
- **Prompt** = `templates/kb_procedural_update_single.md`, which wraps `kb_procedural_update_base.md` with `<procedural_knowledge>`, `<semantic_knowledge>`, `<action_history>` (the trajectory) and `<intended_task>` (`json.dumps(task)`). An optional `feedback` argument exists but explore never passes it.
- **System message** (hard-coded, `:322`): "You are an excellent Python developer who writes Playwright automations."
- **Output**: `J.cot_schema("python_code")` → `{step_by_step_reasoning, python_code}`. Markdown code fences are stripped (`:336-341`).
- **Validation loop**: up to 10 attempts (`:304-361`). Each retry appends a user message, "During attempt i… your code violated some checks… <violations>".
- **Bug [code]**: after 10 failed attempts the loop exits and `self._apply(updated_code, …)` (`:363`) **still merges the last, violating code**. `"successful": True` is never updated (`:300`).
- **Merge** `_apply` (`:181-219`): AST-parse both modules, replace or add top-level functions **by name**, re-render with `astor` + `black`. Module-level imports and comments are dropped, so skills must `import` inside the body.
  - A new name gets metadata `{version:0, test_count:0, references:[ref], events:[{type:update}]}`.
  - An existing name gets `version += 1` and `test_count = 0`, i.e. every rewrite forces re-testing.

Prompt excerpt (`skillweaver/templates/kb_procedural_update_base.md`, lines 1, 14-15, 21-22, 33, 52):

```
You are learning how to use a website. ... These Python functions are written using the Playwright API. Write 'skills', ...
- If you want to update an existing function, then you must have the function name of the new implementation be an exact match
- Do not write "test_" or "explore_" functions, nor functions that "verify" that a previous skill was completed successfully.
- Make sure your function begins with a `page.goto("/...")` call, which sets the initial state of the page ...
- In your docstring, you must include a "usage log" which describes the different times you've used the function and what happened.
- Do not use a global try-catch statement, if the only thing it does is print or reraise the error. Only catch exceptions that you can truly recover from.
If it appears that the task was not completed successfully, don't write a function.
```

Note that the prompt explicitly **forbids writing verifier functions** (line 15).

**Runs with deepseek-flash** (costs at peak list price: $0.30 per 1M input, $1.20 per 1M output):

| run | input | attempts | tokens in/out | cost | result |
|---|---|---|---|---|---|
| A | hand-written Postmill-style Playwright trajectory | 1, 0 violations | 1,697 / 2,017 | $0.0029 | `list_newest_forum_posts(page, forum_name, limit=3)` with a regex "Sort by" locator and a long docstring (`raw/B/synth_web_kb_code.py`) |
| B1 (unmodified) | JSON-tool CRM trajectory | 2 | 5,124 / 5,316 | $0.0079 | attempt 0 failed pyright (`Cannot access attribute "call" for class "Page"`); attempt 1 **gamed the validator** with `call = getattr(page, "call")` and stated this in the docstring; produced 2 composed skills with self-written `LookupError`/`RuntimeError` checks and a read-back of the record (`raw/B/synth_api_unmodified_kb_code.py`) |
| B2 (with `api_adapter.py`) | same trajectory | 1, 0 violations | 1,546 / 2,601 | $0.0036 | clean `page.call(...)` skills, no workaround (`raw/B/synth_api_adapted_kb_code.py`) |

In B2 the adapter replaced the Playwright sentences in the base prompt and type-checked against a `Protocol` stub for the environment instead of `playwright.async_api.Page`.

### 2.5 Programmatic abstraction: what generated skills look like **[code] [ran]**

Skill format:
- `async def name(page, arg: str, ...)` with a docstring (description, Args, Usage log). The body starts with `await page.goto("/relative")` and uses `get_by_role` locators.
- Allowed parameter annotations are `str|int|float|bool|list[...]|Union|Literal` (`generate_schema.py:7-38`). Unannotated parameters become `string`. Defaults are **not** modelled: every parameter is "required" in the schema.
- `get_json_schema_from_function` (`knowledge_base.py:34-68`) parses an `Arguments:` docstring block into parameter descriptions. `get_tools_for_openai(_responses)` exports each skill as a strict OpenAI function tool (`:408-417`) **[ran: 438/438 shipped functions exported]**.
- `get_browser_use_controller` (`:475-597`) `exec`s the library and registers each skill as a browser-use `@controller.action`. This is a second adapter showing that the library is framework-portable.

**The shipped `skillnet/` libraries were not produced by the released validator [ran: static analysis].**
- 345 of 438 functions use CSS `query_selector`/`.locator(`, which `check_code` forbids.
- 10 contain `try` blocks, which `check_code` forbids.
- 363 have a "[Usage preconditions]" docstring section that no released prompt asks for.
- Only `map` (40 functions, 32 using `get_by_role`, 40 with "Usage log") looks like the released pipeline's output.
- Composition appears in 5 functions, e.g. `map: compare_multiple_routes → search_and_get_directions`.
- **[inf]** The unused templates `propose_information_seeking_API.md`, `propose_information_seeking_tasks.md`, `verify_result.md` and `debug_prompt.md`, which take raw HTML, CSS selectors and "Do not need goto()", point to a separate information-seeking-API pipeline that was not released.

### 2.6 Validation and testing **[code] [ran]**

`check_code(code, context)` (`code_verification.py:39-125`) is purely static. It requires:
- syntax OK and only top-level `async def` functions (no sync functions, no other statements);
- first parameter named `page`, no parameter ending in `_id`, supported annotations only;
- a docstring, a non-empty body, `await page.goto(` present, and the name is not `act`;
- **no `ast.Try` anywhere**, no `while` (plus a `while True` check in `type_checking.py:73`);
- no `.locator(`/`.query_selector(`, and no `page.click/type/fill/hover/wait_for_selector`;
- **pyright** passes. `find_type_errors` (`type_checking.py:43-83`) prepends `from playwright.async_api import Page` plus the existing library, rewrites `(page,` to `(page: Page,`, runs `pyright --outputjson` in a temp file, and keeps errors/warnings located in the new code.
- Gotcha [ran]: pyright uses the Python on `PATH`. With the venv not on `PATH`, Playwright types were unresolved and `page.call` passed silently. With the venv on `PATH` it failed. A validator whose result depends on environment `PATH` is fragile.

Dynamic "testing" happens only in the explore loop:
- the practice call must complete with no exception and no recovery (`explore.py:140-156`);
- the test count then increments (`knowledge_base.py:221-227`) and `is_tested` = `test_count > 0` (`:380-383`).
- At evaluation time `hide_unverified=True` filters `get_functions()` to tested skills (`:385-392`; `evaluate_single_task.py:175`).
- **There is no output or state assertion.** My run-4 test passed and the site state was in fact correct (`owner:'sam', tags+['newsletter']`), but nothing checked it.

### 2.7 Refinement after failure **[code]**
- If a practice call raised an exception (or needed recovery), the LLM judge is consulted. Only if the *episode* is judged successful (for example, the agent worked around the broken skill manually) does `update` run. That rewrite bumps the version and resets `test_count`.
- If it is judged unsuccessful, **nothing changes**: the skill stays untested and is re-drawn later by the softmax. There is no deletion, no failure counter and no debugging prompt.
- `kb_procedural_update_multiple.md` ("This function has been debugged across a couple of cases… Please create a fixed implementation") is defined in `templates/__init__.py:82-99` but **never called**.
- **Semantic knowledge is never written.** `semantic_update_diagnostics = None` (`knowledge_base.py:276`); `kb_semantic_update.md` is not loaded anywhere; `*_semantic_knowledge.txt` is always empty [ran].
- Embedding retrieval `get_most_relevant_functions_via_embedding_similarity` (OpenAI `text-embedding-3-small`, top-5, `:229-256`) is **dead code**.

### 2.8 Failure recovery at execution time (Playwright locator repair) **[code]**

`apply_patches()` wraps `Locator.click/type/fill/hover/select_option/wait_for/check/uncheck` (`patches.py:59-126`). On a timeout, strict-mode or invalid-selector error, the handler registered for the current execution context (`agent.py:375-392`) does the following (`create_locator_error_wrapper`, `patches.py:183-555`):
- It maps the failing line, via a source map, to `act` or to a library function. A failing **library function is added to `disabled_function_names`** for the rest of the episode (`:279`).
- It shows the function with an `[ERROR: This locator was not found…]` marker, the local variables, and a multiple-choice-annotated AX tree.
- It asks the LLM for `{choice, locator_code}` and validates the answer: AST is a `page.…` call, no actions, `eval` gives a `Locator`, `count()==1`, and the element is identical to the chosen multiple-choice element via `window.__mcq_locator`.
- It retries the original action on the repaired locator, up to 5 attempts, and records a `RecoveryResult`.

**[code] limitation.** `explore.py:231` builds the synthesis trajectory with `codegen_trajectory_to_string(states, actions)`, whose default is `include_recoveries=False`. So the "RECOVERY. Locator should be replaced with …" annotations (`agent.py:29-39`, `:104-140`) **never reach `update()`** in the explore loop. The repaired locator is not persisted unless the LLM re-derives it.

### 2.9 Retrieval at inference and composition **[code] [ran]**
- For `prod` tasks, `create_skill_library_prompt` always calls `kb.retrieve(task, lm)` (`knowledge_base.py:438-473`). This is one LLM call with `predict_relevant_functions.md`, listing every skill as `# Skill: <signature>` plus its docstring, and returning `{step_by_step_reasoning, relevant_function_names[{name}]}`. Unknown names are warned about and dropped.
- The retrieved docstrings fill `<functions>` in `codegen.md`: "It is required to use the knowledge base function corresponding to an action if it exists."
- [ran] Map library (40 skills), "walk from CMU to the Pittsburgh airport": 5,833-token prompt, 6 sensible functions returned (`find_directions`, `set_transport_mode_and_update_directions`, …).
- [ran] GitLab library (113 skills): **19,413-token** prompt for one retrieval. Retrieval cost scales linearly with library size because every docstring is sent each time.
- Composition is implicit: same module namespace, and the synthesis prompt shows tested skills. There is no dependency graph. When a callee is rewritten, its callers are not re-tested.

### 2.10 Persistence format **[code] [ran]**

Each library snapshot is a prefix `P`:
- `P_code.py`: one Python module of top-level `async def` skills (black-formatted).
- `P_metadata.json`: `{"functions": {name: {"version": int, "test_count": int, "references": ["iter_N", ...], "events": [{"type": "update"|"exception_free_test"|"mark_all_as_tested", "reference": str}]}}, "global_version": int}`.
- `P_semantic_knowledge.txt`: always empty in this release.
- `load_knowledge_base` (`:600-628`) synthesizes missing metadata **without** `global_version` or `events`. So the shipped `skillnet` libraries crash `update`/`increment_test_count` with `KeyError` [ran], and are all hidden under `hide_unverified` [ran: 0 of 121/113/56/108/40 visible].

Each exploration iteration writes `iter_N/` containing:
- `task.json`, `choose_task_meta.json`, `relevant_function_prediction.json`;
- per step: `NNN_action.json` plus `NNN_state_{screenshot.png,dom.json,ax_v2.json,misc.json}`;
- `py_*.py` (executed modules), `trajectory_pretty.txt`, `success_check.json`, `kb_update_diagnostics.json` (all synthesis attempts with violations and chain of thought), `kb_post_*`, `perfmon.json` (per-call token usage; prices only for gpt-4o variants, `util/perfmon.py:2-19`), `trace.zip` (Playwright trace) and videos.

### 2.11 LLM calls **[code] [ran]**
- `lm.py:165-189`: `openai.AsyncOpenAI()` (reads `OPENAI_API_KEY` and **`OPENAI_BASE_URL`**), or `AsyncAzureOpenAI` when `AZURE_OPENAI=1` (per-model `AZURE_OPENAI_<model>_ENDPOINT/_API_KEY`).
- `anthropic` is imported but no Anthropic client is ever created. It is effectively OpenAI-protocol only.
- Calls use `chat.completions.create` with `response_format={"type":"json_schema", strict}`. Images are base64 data URLs with `detail:"high"`. There are 5 tries with backoff 4 → 30 s, and an `asyncio.Semaphore(10)` per LM.
- **DeepSeek [ran]**: env vars only. `deepseek-flash` accepted `json_schema` and images.
  - Schema adherence is not guaranteed. In live runs 15 of 67 logged calls returned prose or "Extra data" and needed internal retries, and 1 response missed a required key, which crashed run 1 at `explore.py:130`.
  - Mitigation used: a wrapper that validates required keys and re-prompts with the schema (`raw/B/scripts/t12_explore_live.py`). After adding it, no further key violations were recorded across ~66 calls.
  - It reports reasoning tokens. Reasoning-heavy outputs make synthesis about 2–2.6k completion tokens per call.

### 2.12 Environment and evaluator interfaces; WebArena feasibility
**Evaluation path [code]:**
- `evaluation/evaluate_benchmark.py` → subprocess `evaluation/evaluate_single_task.py`.
- Containers come from the orchestrator (`containerization/serve.py`, `containers.json`: `shopping_final_0712`, `shopping_admin_final_0719`, `postmill-populated-exposed-withimg`, `gitlab-populated-final-port8023`, kiwix Wikipedia), or `CONTAINER_SETUP=manual`. Map uses `MAP_ADDR`.
- Then: login → `attempt_task` → WebArena evaluator (`webarena_evaluators_with_debug_info.py`).
- `test_cases/test.webarena.raw.json` has 812 tasks; single-site counts are shopping 187, shopping_admin 182, gitlab 180, map 109, reddit 106. The reduced set (one per template) is 48/41/41/29/21.
- The README's `python -m skillweaver.evaluate_benchmark` is the wrong module path. The real path is `skillweaver.evaluation.evaluate_benchmark`.
- `evaluate_single_task.py:237` hard-codes a GitLab personal access token meant for the local WebArena container. The value is not reproduced here.

**Blockers found [ran]:**
1. `ModuleNotFoundError: skillweaver.openai_cua` when importing `evaluate_single_task`.
2. `evaluate_single_task: error: unrecognized arguments: --agent_type=skillweaver`, because evaluate_benchmark passes it (`evaluate_benchmark.py:198-210`).
3. Unpinned requirements. I had to pin `playwright==1.44.0`; 1.65 lacks `playwright._impl._str_utils`, which `environment/playwright_regex_patch.py:3` imports. I also pinned `typer==0.15.1` and `click==8.1.8` for typer's `click_type` and help rendering.
4. Running as root needs `DOCKER=1` to disable the Chromium sandbox (`browser.py:150`).
5. Shipped libraries lack metadata (2.10).

**Feasibility here:**
- This machine has 4 CPUs, 15 GB RAM, no GPU, and about 55 GB free disk [ran: `df`]. The docker CLI 29.9 is installed but **no daemon is running** (`/var/run/docker.sock` is absent; `dockerd` exists).
- WebArena's own README recommends a t3a.xlarge (4 vCPU/16 GB) with **1000 GB** EBS, and says the map backend is a ~180 GB download (`webarena/environment_docker/README.md:35, 237-245`).
- On 2026-12-09 the archive.org mirrors (`webarena-env-*-image`) report `"is_dark": true` (withdrawn), and the CMU `metis` mirror returned 503 through our proxy. The Google Drive links were not tried.
- **[inf]** CPU and RAM are adequate for one site at a time (Postmill or Magento). Disk is the binding constraint: each image tarball plus its loaded layers is tens of GB, so GitLab and shopping together would not fit in 55 GB. Image availability is uncertain.
- **[inf]** Reddit alone is the only plausible target: start dockerd, get the forum image from Drive, use the reduced set of 21 tasks.
- **[inf] LLM cost**, based on our measured ~$0.05 per 10-step explore iteration with deepseek-flash at peak price:
  - the paper-style 160 exploration iterations per site would cost about $8;
  - evaluation would cost about $0.03–0.05 per task, so about $1 for the reddit reduced set and about $5 for all 106 reddit tasks.
- Recommendation: **do not reproduce WebArena numbers**. Reuse the code on our own environments.

### 2.13 What I ran (all in `/home/user/swm_ext/venvs/skillweaver`)

| # | what | result | DeepSeek tokens in/out | $ |
|---|---|---|---|---|
| 0 | `uv pip install -r requirements.txt`; import every module | all core modules import; eval modules fail (2.12) | – | 0 |
| 1 | load 5 shipped libraries; export tool schemas; `increment_test_count` | 438 functions parse and export; 0 visible with hide_unverified; KeyError on update | – | 0 |
| 2 | `check_code` good/bad cases, `_apply` versioning, `sanity_check_codegen_code`, `fix_code_formatting` | behaved as described in 2.4/2.6 | – | 0 |
| 3 | `codegen_do` on a duck-typed JSON tool environment | works (2.3) | – | 0 |
| 4 | probes: json_schema, json_object, image | all accepted | 588 / 111 | 0.0003 |
| 5 | synthesis A / B1 / B2 (2.4) | 1 / 2 / 1 attempts | 8,367 / 9,934 | 0.0144 |
| 6 | execute B1 skills, test bookkeeping (2.3) | pass, ambiguity error, partial-side-effect error | – | 0 |
| 7 | retrieval (map, gitlab), proposal and practice args via `State` stub | sensible outputs; practice args invented a non-existent contact "Alan Turing / Bletchley Park" (not grounded in the tool list) | 27,572 / 12,283 | 0.0230 |
| 8 | live `explore.cli` on a local Flask toy CRM, headless Chromium 1117, all LMs `deepseek-flash`: run 1 (crashed, schema KeyError), run 2 (2 iterations, hallucinated task, iteration 1 crashed with `TypeError: Object of type APIResponse is not JSON serializable` at `attempt_task.py:208-209` because the agent returned a Playwright object), run 3 (stopped by me after 13 calls: same hallucination), run 4 (start page = contact page: **success → synthesis → exception-free test**) | see 2.2 | 198,838 / 37,283 (67 calls) | 0.1044 |
| | **total** | | **235,365 / 59,611** | **$0.142** (peak list price; cache hits ignored) |

Per-call logs are in `raw/B/spend_offline.jsonl` and `raw/B/spend_live_calls.jsonl`. Run-4 artefacts (skill, metadata, trajectory, judge output, proposals) are in `raw/B/live_run4/`. The scripts are in `raw/B/scripts/`. They need `PATH` to include the venv `bin` for pyright, and `SW_OUT` for logs. The toy site is `raw/B/scripts/toycrm.py`.

### 2.14 Independently reusable pieces (ranked)
1. `KnowledgeBase` (code module, metadata, AST merge-by-name, version bump that resets tests, tested/untested split, `retrieve`, `get_tools_for_openai`, save/load). Fix the metadata-default bug and the "apply violating code after 10 tries" bug.
2. `codegen_do` executor pattern: library code plus `act()` in a fresh module, stdout capture, deep-await, structured outcome.
3. The `update` synthesis loop structure: CoT JSON, static validator, append violations, retry. The validator must be swapped per environment.
4. `generate_schema` / `get_json_schema_from_function`: Python signatures to strict tool schemas.
5. `check_success_simple` as an outcome judge. It is weak and should be replaced by environment evaluators where they exist.
6. The locator-repair recovery is browser-only. Its pattern ("on a typed runtime failure inside a skill, ask the LLM to repair the single failing operand, validate the repair against the live environment, retry once, and record the patch") generalises to tool-argument repair.

### 2.15 Licence
- MIT, (c) 2025 OSU NLP, `LICENSE`. Redistribution and modification are allowed with the notice.
- `environment/ts/{domUtils,roleUtils}.ts` are Microsoft Playwright code under Apache-2.0 (headers retained). `a11y.py` is "loosely adapted from WebArena" (Apache-2.0).
- The README disclaimer is research-only intent, not a licence term.
- `skillnet/` carries no separate licence, so the repo MIT licence applies **[inf]**.

---

## 3. Related public skill-learning code

### 3.1 ASI — zorazrw/agent-skill-induction @ 377abe0 (CC BY-SA 4.0)

**Stack.** A vendored BrowserGym (0.10.2) plus `asi/`, with LiteLLM (`LITELLM_BASE_URL`/`LITELLM_API_KEY`, default model `litellm/neulab/claude-3-5-sonnet-20241022`).

**Online loop** `run_online.py:85-140`. For each task:
1. `run_demo.py` solves it.
2. Skip if fewer than 3 steps.
3. LLM judge `autoeval.evaluate_trajectory` (gpt-4o-2024-05-13); skip if wrong.
4. `results.calc_valid_steps --clean_and_store` drops failed steps.
5. `induce.induce_actions`.

**Induction** `induce/induce_actions.py`:
- The prompt is `induce/prompt/system_message.txt` + `instruction.txt` + few-shot `shopping.md` + the cleaned trajectories (`:94-98`).
- Excerpt: "(1) summarize reusable functions as APIs from the provided action trajectories, and (2) rewrite the trajectories using the reusable functions… mediocre complexity… at least three actions… not more than 10 lines… Do not include any try-except blocks… include 'Args', 'Returns', and 'Examples'."
- Functions are extracted from fenced code blocks (`:141-149`) and appended to `actions/<site>.py` (`:163-165`).

**Verification** `write_tests` (`:172-265`):
- The **rewritten trajectory** (which uses the new skills) is replayed on the same task (`run_demo.py --action_path …`) and scored by gold reward or the LLM judge.
- A validity check also confirms the new actions were actually called.
- If any test fails, `actions/<site>.py` is **reverted** from the `.tmp` copy (`:320-330`).
- This "replay the task with the skill, gate on outcome, revert on failure" is the verification guarantee the paper credits **[paper]**, and it is stronger than SkillWeaver's "no exception".

**Other notes.**
- Retrieval: optional embedding retrieval with `SentenceTransformer("Alibaba-NLP/gte-Qwen2-1.5B-instruct")` (`custom_action_set.py:124-140`).
- **Not automation-ready [code]**: `input("Continue? (y/n): ")` at `induce_actions.py:156` and `run_online.py:80` blocks unattended runs. The shipped `actions/*.py` contain no induced skills, only imports.
- Skills are synchronous BrowserGym action calls (`click(bid)`, `fill`, …) bound to element ids, which makes them less portable than SkillWeaver's role locators.
- **Licence CC BY-SA 4.0 (share-alike)**: do not copy its code into our tree. Re-implement the idea.

### 3.2 AWM — zorazrw/agent-workflow-memory @ 8c0ff8c (Apache-2.0)
- `webarena/pipeline.py:18-40` loops `run.py`, then the LLM judge (`autoeval`), then `induce_prompt.py`.
- Induction prompt (`webarena/prompt/instruction.txt`): "extract the common workflows… Represent the non-fixed elements… with descriptive variable names… Keep the values of invariant elements, e.g., id of 'Search'".
- Output is a **text** file `workflow/<site>.txt` that is added to the agent's prompt. There is no code, no execution and no verification.
- The induction filter is the judge's `rm` flag (`induce_prompt.py:~112-120`). OpenAI client, default gpt-4o.
- Useful only as the text-skill baseline (ASI's comparison point).

### 3.3 Not cloned or only referenced
SkillWeaver code references "Beyond Browsing" (API-Based-Agent; `evaluate_single_task.py:233-265` sets `WA_GITLAB_API` and similar) and `skillweaver/oracles/beyond_browsing/bb_reddit_code.py`, which is missing from the release (`sanity_check_code.py:74`). I did not clone API-Based-Agent.

---

## 4. Recommendations for our SWM learner

1. **Verified.** Use SkillWeaver's representation as the skill-store baseline: `async def` Python skills with a docstring, a strict JSON-schema signature, and a metadata ledger of `{version, test_count, events}`. Execute them by loading library plus `act` into one module, with the environment handle as the first argument. This works unchanged for a JSON tool environment (we ran it).
2. **Verified.** The minimal adapter needed to point SkillWeaver at AutomationBench, ServeLearnBench, AppWorld or any tool environment:
   - (a) `handle`: the object passed as `page`, exposing the environment's calls (e.g. `call(tool, args)`, or AppWorld's `apis`).
   - (b) `observe() -> Obs` with `.text` (replacing `State.get_axtree_string`), an optional `.image`, `.url`/`.title`, and `.save()`.
   - (c) `reset()` (replacing go-home and `page.goto`).
   - (d) `type_stub()`: a `Protocol` source for pyright (replacing `type_checking.py:49`).
   - (e) `static_rules(code)` (replacing the Playwright rules in `code_verification.py` and `sanity_check_code.py`).
   - (f) prompt fragments for `codegen.md`, `kb_procedural_update_base.md`, `propose_skill.md`, and the system string at `knowledge_base.py:322`.
   - (g) `interaction_count(src)` for practice priority.
   - (h) optionally, a recovery hook for tool-argument repair.
   - Plus an LLM shim that validates required JSON keys for non-OpenAI providers.
   - Effort **[inf]**: about 200–300 lines if written as a fork, rather than monkeypatches.
   - AppWorld caveat **[inf]**: its code is synchronous, so relax the "only async" rule.
3. **Strongly supported.** Add the missing world-model contract to each skill, stored as executable predicates rather than free text:
   - `pre(handle, args) -> bool | reason`, checked before any side effect;
   - `post(handle, args, before, result) -> bool | reason`, a state-diff check after the call;
   - a declared `effects` set and `exceptions` list (typed, with recovery or compensating actions).

   They slot into SkillWeaver at:
   - (i) `Function`/metadata (`knowledge_base.py:26-31`, `:197-213`);
   - (ii) the synthesis prompt. Drop its "no verify functions" rule and require `pre`/`post`;
   - (iii) `check_code`. Allow targeted `try/except` and require the predicates;
   - (iv) `codegen_do`. Wrap skill calls: `pre` false → do not execute and record a precondition failure; `post` false → treat as a failure in `_successfully_executes_function_without_errors`;
   - (v) `_choose_test_task`. Generate arguments that satisfy `pre`, grounded in observed entities (DeepSeek invented a non-existent contact);
   - (vi) `update(feedback=…)`. Feed pre/post violations back; the parameter already exists but is unused.

   The partial-side-effect case in 2.3 is the motivating failure.
4. **Strongly supported.** Replace "no exception = tested" with ASI-style gating: replay the source task (or a held-out instance of the same template) using the new skill, then accept only if the environment's evaluator, or `post`, confirms the outcome; otherwise revert. Keep SkillWeaver's version bump that resets tests, and also re-test callers when a callee changes.
5. **Verified.** Fix or avoid these SkillWeaver defects if reused:
   - violating code applied after 10 tries (`knowledge_base.py:363`);
   - metadata defaults on load (`:607-614`);
   - recovery annotations not passed to synthesis (`explore.py:231`);
   - semantic knowledge never updated (`:276`);
   - non-JSON-serialisable action outputs (`attempt_task.py:208`);
   - `is_live_website` hard-coded False;
   - pyright depending on `PATH`;
   - the stale eval harness.
6. **Verified (measured).** Retrieval sends every skill docstring to the LLM; that was 19k tokens for 113 skills. For a growing world model, index skills by preconditions and affordances (which state or entity types they apply to), or by embeddings, and send only the candidates.
7. **Inferred.** SkillWeaver's proposer imagined features that are not on the page when grounded only in the current screen. The SWM environment map should feed proposal ("propose skills over affordances actually observed in the map"). This is the integration point between the map and the skill library that NeoCognition describes and SkillWeaver lacks.
8. **Verified.** `deepseek-flash` can drive the whole loop: synthesis passed the static validator on the first attempt in 3 of 4 runs (A, B2, live run 4). The exception, B1, needed 2 attempts because the Playwright-typed validator rejected a non-browser skill. One live run completed explore, synthesis and test. Budget about $0.05 per 10-step explore iteration and $0.003–0.008 per synthesis call at peak list price. Always add the JSON-validation shim.
