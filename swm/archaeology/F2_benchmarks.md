# F2: benchmarks other than ServeLearnBench (AutomationBench, AppWorld, OSWorld 2.1, WebArena, ApprenticeBench)

Team F2, 2026-12-09. Machine: 4 CPU, 15 GB RAM, no GPU, 60 GB free disk, **no `/dev/kvm`, no vmx/svm CPU flag**,
Docker CLI 29.9.3 installed but **no Docker daemon running** (`/var/run/docker.sock` missing; `dockerd` binary present at
`/usr/bin/dockerd`, not started by me). DeepSeek spend for this report: **$0.158** (cap $0.50). OpenRouter: $0.

Raw material for this report is in `archaeology/raw/F2/` (scripts, usage logs, trimmed trajectories, split file,
ledger-format cost lines).

Evidence labels: **[code]** verified in source or by running it; **[doc]** stated in upstream README/paper/blog;
**[inferred]** my inference.

---

## 1. Summary: what is usable for our SWM learner

| benchmark | did NeoCognition use it? | public? | runs here? | verdict |
|---|---|---|---|---|
| **AutomationBench** (zapier, v1.0.6) | yes: "200 of the 600 public tasks; learned online on 100, tested on 100 held-out" | code + 600 public tasks, MIT | **yes**: installed, 1398/1398 tests pass, 3 tasks run end to end with deepseek-flash | **usable now** |
| AppWorld (StonyBrookNLP) | no (but EarlyExperience uses it) | yes, Apache-2.0 (data encrypted bundle) | **yes**: pip install + 35 MB data download on CPU; CAM2 adapter works once two env vars are set | **usable now** (as a second API-world benchmark) |
| OSWorld 2.1 (xlang-ai/OSWorld-V2 tag `osworld-v2.1`) | yes: "OSWorld 2.1 (offline subset)" | yes (Apache-2.0); task classes and assets are gated on Hugging Face, auto-approved | **no**: 14.9 GB VM image, 4 GB RAM and 32 GB disk per VM, KVM strongly recommended, no KVM here, Docker daemon not running | **infeasible here**; usable with effort on AWS or a KVM host |
| WebArena (SkillWeaver's evaluation) | no | yes (Apache-2.0) | **no**: images are 20 to 155 GB each (about 400 GB in total), mirrors are degraded | **infeasible here** |
| ApprenticeBench (NeoCognition) | yes (main benchmark) | **no**: no environment, grader or task stream is public; access is by email | no | **not available** |

Main points for the SWM design:

1. **AutomationBench is the only one of NeoCognition's three public benchmarks that we can run on this machine.** It is
   cheap: **$0.074 and $0.079 per public task** with deepseek-flash at peak list price. That is about 1.6 M prompt tokens
   per task, 96 to 97% of them cache hits, 28 to 32 model calls and 200 to 250 s per task **[code, measured]**.
   NeoCognition reports $0.1113 per task for the DeepSeek V4.1 Flash baseline, the same order of magnitude **[doc]**.
2. **NeoCognition's exact 100 learn and 100 held-out task IDs are not public.** The blog, the AutomationBench paper, the
   Artificial Analysis page and GitHub/web search turned up nothing. I made a reproducible seeded split, stratified by
   domain and keyed on `task_name`: `raw/F2/automationbench_split_seed0.json` (§2.9).
3. **AutomationBench keeps no state between tasks.** Each rollout builds a fresh `WorldState` from the task's own
   `initial_state` (`runner.py` L238-248) **[code]**. Anything a learner carries over must live in the agent's memory.
   What transfers between tasks is **API and environment knowledge**: the 47 app APIs, URL shapes, quirks such as
   "find the spreadsheet ID through Drive" or "Gmail send needs base64", and recurring policy patterns. Task-specific
   entities do not recur; only the background noise records do (§2.7).
4. **About a third of the agent's tool calls go to endpoint discovery** (`api_search`): 26 of 81 calls in
   `sales.multi_hop_lookup` and 17 of 79 in `finance.invoice_email_extract` **[code, measured]**. A learned environment
   map can save these directly. The failures I saw were business-knowledge failures. One example is a tacit rule that
   escalations on the **parent account** also count; the agent queried the wrong parent ID (§2.8).
5. **"OSWorld 2.1 (offline subset)" is very likely `evaluation_examples/test_v2_offline_no_internet.json` in
   OSWorld-V2@osworld-v2.1: 82 of the 108 tasks** [strongly supported]. It cannot run here.

---

## 2. AutomationBench (zapier/AutomationBench)

- Repo: https://github.com/zapier/AutomationBench, cloned to `/home/user/swm_ext/AutomationBench`.
  HEAD `4a8e1061254004d9dac807054eed33fad7d1ff14`, 2026-08-04 ("Add Opus 5 max public score to readme"). Package
  version **1.0.6** (`pyproject.toml`; the 1.0.6 release commit is `6d21054`, 2026-08-04). The repo has no tags. Version
  history: 0.1.0 (2026-03-04), 0.1.1, 1.0.1 (2026-06-05), 1.0.5 (2026-07-06/16), 1.0.6.
- Paper: Shepard & Salimans, "AutomationBench", arXiv:2604.18934 v1 (2026-04-21), CC BY 4.0. In v1 the top scores were
  below 10% (Opus 4.7 max 9.9%). The current README reports much higher scores on the 600 public tasks (Opus 5 max
  50.3%, GLM 5.2 26.17%), after the fairness fixes in 1.0.5 and 1.0.6.
- **Licence:** MIT for Zapier's code and tasks. Third-party API schema shapes are explicitly *not* claimed
  (`LICENSE`, "SCOPE OF LICENSE").
- **Version used by NeoCognition** [inferred]: the blog (Dec 2026) cites the paper and "600 public tasks" and uses
  Opus 5.5 and DeepSeek V4.1 Flash. Those models are newer than v1.0.6, which is the latest public release. So v1.0.6
  is the most likely version. The blog does not state it.

### 2.1 The 47 simulated SaaS apps [code]
There are 47 API schema files in `automationbench/tools/api/schemas/*.jsonc`, with **758 endpoints** in total (the
paper says "a pool of 500 API endpoints across 47 apps"):
airtable, asana, bamboohr, basecamp3, buffer, calendly, canva, chatgpt (OpenAI API), confluence, docusign,
facebook_conversions, facebook_lead_ads, facebook_pages, freshdesk, gmail, google_ads, google_calendar, google_drive,
google_sheets, gorgias, helpcrunch, helpscout, hiver, hubspot, instagram, intercom, jira, linkedin, linkedin_ads,
linkedin_conversions, mailchimp, monday, notion, pipefy, quickbooks, reamaze, recruitee, salesforce, slack, trello,
twilio, twitter, wave, xero, zendesk, zoho_desk, zoom.

`WorldState` (`automationbench/schema/world.py` L75) has 48 service fields; the 48th is `linkedin_leadgen_forms`,
which only the Zapier toolset exposes. Each app's state is a Pydantic model (`validate_assignment=True,
extra="forbid"`). There are 549 Zapier-style action tools (`automationbench/tools/__init__.py`, `ALL_TOOLS`) and 573
registered assertion types (`automationbench/rubric/assertions/*.py`).

Usage across the 600 public tasks (allowed services per task, computed with `compute_allowed_services`): google_drive
539, google_sheets 533, gmail 482, slack 344, salesforce 115, zoom 30, google_calendar 28, jira 28, docusign 26,
linkedin 25, hubspot 23, ... Only 43 of the 47 apps appear in public tasks. Each task uses 2 to 8 services (mostly 3
to 5).

### 2.2 Task format and splits [code]
- Each task is a Python function in `automationbench/domains/<domain>/tasks.py`. It returns
  `{"example_id", "task", "prompt": [system, user], "answer": "", "info": {"zapier_tools", "initial_state", "assertions"}}`.
  Example: `get_multi_hop_contact_update_task()` in `domains/sales/tasks.py` L41.
- `get_<domain>_dataset()` (sales: L32152) calls `apply_noise(tasks)`, which adds background records seeded by
  `example_id` (deterministic; `domains/sales/_noise.py`). It moves the name into `info["task_name"]` (for verifiers
  0.2.0), JSON-encodes `info` and returns a HuggingFace `Dataset`.
- Domains (`domains/__init__.py` L22-35): sales, marketing, operations, support, finance and hr have **100 tasks each,
  600 public in total**. `simple` has 200 single- or two-step sanity tasks and is **not scored**.
- **Identifier:** use `info.task_name` (for example `sales.multi_hop_lookup`); all 600 names are unique. **`example_id`
  is not unique across domains**: there are 570 distinct IDs among the 600 tasks and 27 IDs are shared. Our harness
  must not key on `example_id`.
- Every domain uses the same system prompt (`SYSTEM_PROMPT`, sales `tasks.py` L29). It tells the agent not to ask
  questions, gives a budget of about 50 turns, asks for parallel calls, and tells it not to list skipped items.
- Assertions per task: minimum 3, median 11, maximum 64, mean 16.0.
- **Splits:** the repo has only *public* tasks and no train/test split. A private set of "600+" tasks, harder and held
  out, is used for the official leaderboard and **is not released** [doc: README; paper Table 2]. Artificial Analysis's
  AutomationBench-AA also runs a private, unreleased set [doc].

### 2.3 Agent and tool-calling interface [code]
- `AutomationBenchEnv(vf.StatefulToolEnv)` in `automationbench/runner.py` L83 is built on Prime Intellect
  **verifiers 0.2.1**.
- Three toolsets (`--toolset`, default `api`):
  - `api` (the default, described in the paper): `api_search(query, top_k=5)` does BM25 over endpoint descriptions
    (`tools/api/search.py` L124); `api_fetch(world, method, url, params, body)` acts as a REST router that maps real
    vendor URLs to the simulators (`tools/api/fetch.py` L292); `base64_encode`.
  - `zapier`: two meta-tools, `search_tools` and `execute_tool`, over the 549 Zapier-style actions
    (`tools/zapier/meta.py` L134, L189). The paper says this toolset "usually results in an increased score over the API
    toolset".
  - `limited_zapier`: only the task's own `zapier_tools` list, passed as direct tools.
- **Service gating:** `compute_allowed_services()` (runner L56) restricts the task to the services it seeds, asserts on,
  or lists in `zapier_tools`. Calls to any other service return HTTP 401 "No X account is connected" (fetch.py,
  `api_fetch`). Reproduced in my no-LLM adapter test.
- Turn cap: `--max-steps 50`. A step is one model response; parallel tool calls are allowed.

### 2.4 Evaluator [code]
- The evaluator is state-based and end-state only. `AssertionRegistry.check(world, assertion)`
  (`rubric/registry.py` L40) dispatches on the assertion's `type`, for example `salesforce_field_equals` or
  `gmail_message_sent_to_with_body_contains`. **Negative assertions** guard against "shotgun" behaviour, for example
  `gmail_message_not_sent_to`.
- `partial_credit()` (`rubric/__init__.py` L43-154) re-checks every assertion against the *initial* world. Assertions
  that already pass before the agent acts are excluded from scoring; if the agent then breaks one, it counts as a
  failure. `"excluded": false` overrides this for "do-nothing" tasks.
- `task_completed_correctly()` (L157) is 1 only if partial credit is 1.0. **This is the official pass rate.** The
  rubric weights are `[1.0, 0.0]`, so the RL `reward` is partial credit.
- `AUTOMATIONBENCH_STRICT_ASSERTIONS` defaults to 1, so an assertion handler error raises an exception.
- For an SWM learner, this means an exact, programmatic, per-assertion signal is available. A "no verifiable feedback"
  protocol must withhold it on purpose.

### 2.5 How a run is launched; LLM client [code]
- CLI: `auto-bench` = `automationbench.scripts.eval:main` (`scripts/eval.py` L497). Key flags: `--model`, `--base-url`,
  `--api-key-var`, `--domains`, `--tasks` (comma-separated `task_name`s), `--toolset`, `--max-steps`,
  `--max-concurrent`, `--reasoning-effort`, `--export-json`.
- Client choice: `_resolve_api()` (eval.py L110) picks Anthropic Messages for `claude-*` models on anthropic.com,
  Gemini Interactions for `gemini-*`, and **otherwise OpenAI Chat Completions with any `--base-url`**
  (`RetryingOpenAIChatCompletionsClient`, `clients.py` L966).
- **Verified:** works with `--base-url https://api.deepseek.com --model deepseek-flash`. Multi-turn tool calling with
  DeepSeek thinking mode worked: `reasoning_content` is passed back and only `None` values are stripped (clients.py
  L976-985).
- OpenRouter (`--base-url https://openrouter.ai/api/v1 --api-key-var OPENROUTER_API_KEY`) should work through the same
  path [inferred from code; not run, because the brief allowed no OpenRouter spend].
- Upstream cost reporting does not know deepseek-flash (cost shows "N/A" unless you pass `--input-cost/--output-cost`).
  Its token totals **omit the final model call of each rollout**: the runner's `env_response` hook never sees it. In my
  runs the export showed 1,575,071 input tokens where the true figure was 1,676,603, a gap of exactly the last call's
  101,532 prompt tokens. Account for cost outside the harness (my wrapper does this).

### 2.6 What I ran [code, measured]
```bash
cd /home/user/swm_ext/AutomationBench
UV_PROJECT_ENVIRONMENT=/home/user/swm_ext/venvs/automationbench uv sync --frozen --python 3.13   # needs Python >=3.13; 565 MB venv
/home/user/swm_ext/venvs/automationbench/bin/python -m pytest -q -p no:cacheprovider               # 1398 passed in 22.8 s
# one task (the wrapper only adds per-call usage logging and a hard USD cap; otherwise upstream CLI):
AB_USAGE_LOG=.../usage_simple.jsonl AB_CAP_USD=0.05 OPENAI_API_KEY=$DEEPSEEK_API_KEY \
  /home/user/swm_ext/venvs/automationbench/bin/python archaeology/raw/F2/ab_launch.py \
  --model deepseek-flash --base-url https://api.deepseek.com --domains simple \
  --tasks simple.email_sf_contact_phone_update --max-concurrent 1 --export-json .../simple_phone.json
# two public tasks:
AB_USAGE_LOG=.../usage_public2.jsonl AB_CAP_USD=0.40 OPENAI_API_KEY=$DEEPSEEK_API_KEY \
  /home/user/swm_ext/venvs/automationbench/bin/python archaeology/raw/F2/ab_launch.py \
  --model deepseek-flash --base-url https://api.deepseek.com --domains sales,finance \
  --tasks sales.multi_hop_lookup,finance.invoice_email_extract --max-concurrent 2 --export-json .../public2.json
# plain upstream equivalent: uv run auto-bench --model deepseek-flash --base-url https://api.deepseek.com --api-key-var DEEPSEEK_API_KEY --tasks ...
```
Results: toolset `api`, max 50 steps, default reasoning effort (high). Costs use deepseek-flash peak list price from
`swm/llm.py`: $0.30 per M uncached input, $0.006 per M cached input, $1.20 per M output. The runs started at
02:15 UTC on a Wednesday, which is peak.

| task | pass | partial credit | scored assertions | model calls | tool calls (search/fetch/b64) | prompt tok (cached) | completion tok (reasoning) | wall | cost |
|---|---|---|---|---|---|---|---|---|---|
| simple.email_sf_contact_phone_update | 1 | 1.00 | 1/1 | 10 | 10 | 47,036 (40,576) | 1,755 (493) | 16 s | $0.0043 |
| sales.multi_hop_lookup | 0 | 0.667 | 2/3 (3 free negatives excluded) | 28 | 81 (26/54/1) | 1,676,603 (1,608,064) | 36,760 (28,241) | 201 s | $0.0743 |
| finance.invoice_email_extract | 0 | 0.50 | 3/6 | 32 | 79 (17/59/3) | 1,636,781 (1,594,880) | 47,603 (37,064) | 252 s | $0.0793 |
| **total** | | | | 70 | | 3.36 M | 86 k | | **$0.158** |

The DeepSeek account balance went from $28.95 to $28.81 over the run window, consistent with this spend (balance
granularity is $0.01 and other teams may spend concurrently). Ledger-format lines for `results/cost_ledger.jsonl` are in
`raw/F2/cost_ledger_entries_F2.jsonl`. **I did not append them myself, because the brief allows writes only to this
report and `raw/F2/`. The orchestrator should append them.**

Where the cost of a public task goes (sales task): output and reasoning about 59%, uncached input about 28%, cached
input about 13%. Context grows to about 100 k tokens by the last call. Off-peak (outside 01-04 and 06-10 UTC on
weekdays) every price is halved, so about $0.038 per task.

**Projection** [inferred]: a 100-task held-out pass costs about $7.7 at peak or about $3.9 off-peak per configuration.
A 100-task online learning pass costs at least as much plus the learner's own calls. Learning tasks must run
sequentially to carry knowledge forward, which at about 4 minutes per task means **6 to 7 hours of wall time for 100
learning tasks**. Held-out evaluation can run in parallel. Within the $20 DeepSeek cap, plan on off-peak runs and about
3 to 4 full 100/100 configurations at most.

**Direct adapter (no verifiers loop) [code, run]:** `raw/F2/ab_direct_adapter.py` builds
`WorldState(**strip_none_values(info["initial_state"]))`, sets `meta.allowed_services` and calls
`api_search`/`api_fetch` directly. It then scores with the upstream `partial_credit(state)` and
`task_completed_correctly(state)`, where `state = {"info", "world", "initial_state"}`. The score went 0.0 → 1.0 on the
simple task with zero LLM calls. **This is the integration surface I recommend for our learner.** Our own agent loop
calls these three tools, and the upstream rubric stays the judge.

### 2.7 State persistence and app grouping (for continual learning) [code]
- **No cross-task persistence.** `setup_state()` (runner L199-273) deep-copies `info`, builds a new `WorldState` and
  stores `initial_state` for free-assertion detection. Nothing survives between rollouts. A learner can carry knowledge
  across tasks only in its own store, which is also exactly the "map + knowledge + skills" setting the blog describes.
  The world clock is fixed per task (`meta.current_time`, e.g. 2026-01-28T10:00Z); records the agent creates get the
  real current time as `CreatedDate` (observed).
- **Grouping:** tasks are grouped **by domain**, not by app, and the dataset order inside a domain is just the order of
  the functions. Within the sales list, same-app tasks happen to sit together (zoom..., calendly..., docusign...). The
  *apps* recur heavily, so cross-application skills and API knowledge can be learned and reused:

  | domain | gmail / sheets / drive / slack (tasks of 100) | domain apps (tasks) |
  |---|---|---|
  | sales | 73/57/57/48 | salesforce 95, zoom 20, linkedin 19, calendly 16, docusign 13, chatgpt 13 |
  | marketing | 96/89/89/56 | hubspot 11, google_ads 5, buffer 3, mailchimp 3 |
  | operations | 79/93/94/54 | asana 14, notion 14, monday 12, jira 12, google_calendar 11, twilio 11 |
  | support | 46/99/99/77 | freshdesk 19, zoho_desk 16, zendesk 15, intercom 15, helpscout 13, hiver 11 |
  | finance | 98/95/100/40 | quickbooks 14, xero 8, wave 5 |
  | hr | 90/100/100/69 | bamboohr 7, jira 5, google_calendar 4, docusign 4 |
- **Entities do not transfer between tasks.** Each task's spreadsheets and policy emails are almost all unique: sales
  has 61 distinct sheet titles and only "FX Rates" appears twice. The only recurring items are the noise records (e.g.
  the same distractor email subjects in about 70 sales tasks). So "business knowledge" here means *patterns*:
  "consult the latest policy", "authoritative source beats stale row", currency formatting, and exclusion and
  negative-selection rules. It does not mean memorised facts. A learner that caches facts across tasks will be
  **misled by the recurring noise**; this is a useful test of compressive vs expansive memory [inferred].

### 2.8 Failure examples (business-knowledge targets) [code, from trajectories]
- `sales.multi_hop_lookup`: the agent did the FX conversion and tier routing correctly but did not notify
  `support-escalation@`. The open High-priority case sits on the **parent** account (`001xx000003MRCP`); the agent
  queried a guessed parent ID (`...MERP`) and concluded there were no escalations.
- `finance.invoice_email_extract`: the agent logged a wrong amount (12,340.50 instead of 11,340.50), so a negative
  assertion caught a bad row and the summary total was wrong.
- In both tasks about a third of the calls were `api_search`. Many were repeated discovery of the same Gmail, Sheets,
  Drive and Salesforce endpoints, which an environment map removes after the first task.

### 2.9 NeoCognition's 100/100 split: not public; proposed seeded split
- What the blog states **[doc, extracted from the site's JS bundle `assets/ContinualLearning-qAUkiFIb.js`]**, in the
  §3.2 table: "Cross-app business workflows ... over 47 simulated SaaS tools; **200 of the 600 public tasks**" and
  "**Learned online on 100 tasks; Opus, GLM, and DeepSeek V4.1 Flash are each tested on 100 held-out tasks**".
  Figure 7 data (success rate, cost per task):

  | model | baseline | with SWM |
  |---|---|---|
  | GLM-5.3 Flash | 0.56 at $0.0304 | 0.66 at $0.025 |
  | DeepSeek V4.1 Flash | 0.64 at $0.1113 | 0.77 at $0.0816 |
  | Opus 5.5 | 0.66 at $0.84 | 0.75 at $0.8396 |

  The blog gives no task IDs, no seed, no stratification and no toolset. It does not say whether assertion feedback
  was used during learning; for OSWorld it says no task-specific information or verifiable feedback was used.
- **Checked and not found:** the blog page and every JS chunk (no GitHub or data links), the AutomationBench paper
  (no split; public vs private only), the Artificial Analysis AutomationBench-AA page (private set, no IDs), and GitHub
  and web search for a NeoCognition release (only unrelated repos). The `Neocognition/.github` org cloned by another
  team belongs to neocognition.ai, a different company [doc].
- Possible discrepancy [inferred]: NeoCognition's baselines (GLM-5.3 Flash 56%, DeepSeek V4.1 Flash 64%) are far above
  the README's pass rates on all 600 public tasks (GLM 5.2 26%, Opus 5 50%). Their 200-task subset may be easier than
  random, or they may have used the `zapier` toolset, which the paper says scores higher, or newer models may simply be
  better. **We should compare relative SWM gains, not absolute numbers.**
- **Proposed split (reproducible):** `raw/F2/ab_split.py`, output `raw/F2/automationbench_split_seed0.json`
  (md5 `b174290dab741304c2ca34c02bb9e286`; regenerated byte-identically). It is pinned to v1.0.6 at commit `4a8e106`.
  - Per domain, sort `task_name` by `sha256("swm-ab-v1.0.6-seed0|"+task_name)` and take 34/34/33/33/33/33 for
    sales/marketing/operations/support/finance/hr (200 tasks).
  - Split each domain about half and half, alternating the odd task, which gives exactly **100 learn / 100 held-out**,
    16 or 17 per domain on each side.
  - Order each stream by `sha256("order|"+name)`.
  - Each entry stores `domain`, `example_id`, `services` and the upstream `task_contract_sha256` so task drift is
    detected.
  - Coverage: 94 of 100 held-out tasks use only services seen in the learn stream; unseen in learning are basecamp3,
    confluence, helpcrunch, pipefy, trello and twitter, which is useful for a transfer analysis.
  - Use more seeds (`seed1`, ...) for variance, because NeoCognition's exact subset cannot be matched.

---

## 3. AppWorld (StonyBrookNLP/appworld)
- Repo (cloned by another team, used read-only): `/home/user/swm_ext/appworld`, HEAD `42b5bcf3`, 2026-09-03,
  version `0.2.0.dev0`, data version 0.2.0. **Licence:** Apache-2.0. The data and part of the code ship as encrypted
  bundles, and redistribution must also be encrypted (`data/LICENSE`).
- **PyPI install on CPU [code, run]:** `uv venv /home/user/swm_ext/venvs/appworld_f2 --python 3.12; uv pip install appworld`
  installs **appworld 0.1.3.post1** (172 MB venv, under 1 s with uv's cache). Then `appworld install` (unpacks
  encrypted code into site-packages and `/root/.appworld/tests`) and
  `APPWORLD_ROOT=/home/user/swm_ext/data/appworld_f2 appworld download data` (about 5 s). The **data bundle is 34.3 MB
  (v0.1.0, used by the PyPI release) or 34.9 MB (v0.2.0)** and unpacks to **193 MB**. No GPU or Docker is needed.
- Splits [code]: train 90, dev 57, test_normal 168, test_challenge 417 (732 task dirs). Test ground truth is included
  and evaluable locally. A smoke run on `test_normal` task `3d9a636_1` reported 5 tests.
- **The CAM2 adapter exists and works [code, run]:** `src/agentrs/cam2/envs/appworld.py` (`AppWorldAdapter`) plus
  `envs/appworld_worker.py`, a subprocess speaking JSON lines inside AppWorld's own venv. Its defaults point to
  `/workspace/ext/venv-appworld` and `/workspace/ext/appworld_root`, **which do not exist on this machine**, so it
  raises `DependencyUnavailable` as is. With
  `CAM2_APPWORLD_PYTHON=/home/user/swm_ext/venvs/appworld_f2/bin/python APPWORLD_ROOT=/home/user/swm_ext/data/appworld_f2`
  it worked end to end (script in scratch, 8 s):
  - listed the task IDs (57 dev, 90 train, 168 test);
  - reset dev task `50e1ac9_1` ("top 4 most played r&b songs...") and exposed **457 API tools**;
  - stepped `supervisor.show_account_passwords` then `supervisor.complete_task`;
  - official evaluator: `success False, passes 1/2, base_passes 1`, score 0.5;
  - `snapshot()` (AppWorld `save_state`) succeeded. `load_state` was not exercised.

  `cam2/tasks.py` maps train→`train`, val→`dev`, test→`test_normal`.
- EarlyExperience's AppWorld "adapter" (`/home/user/swm_ext/EarlyExperience@3810f05e`, `envs/appworld/README.md`) is
  **documentation only, with no code**. It relies on `langfengQ/verl-agent`'s wrapper, uses the SDK's ground-truth
  programs for the 90 train tasks as expert data, and warns that AppWorld's server "has no multi-tenancy (a global world
  object)", so use one process per worker. Its claim that "AppWorld has no native snapshot API" is contradicted by
  `save_state` working in 0.1.3.post1 [code].
- Correspondence with NeoCognition: **not used in the SWM blog.** It is a good second "API world" with persistent app
  databases, but each task still starts from its own DB snapshot, so there is no cross-task state.
- Verdict: **usable now** (adapter works once the two env vars are set; CPU only; data is 35 MB).

## 4. OSWorld and OSWorld 2.1
- `xlang-ai/OSWorld` (v1) [code, `git ls-remote`]: HEAD `98c0c708`; tags `v0.1.0`, `v0.1.16`, `desktop-env-v1.0.3`.
  Not cloned, because NeoCognition used 2.1.
- `xlang-ai/OSWorld-V2` [code]: tags `v2026.06.24`, `v2026.08.08` and **`osworld-v2.1` (public;
  `3d778a3c9a34a079316f70df023b166700445792`, 2026-09-16)**; main HEAD is `3f7bee39`. Shallow-cloned at
  `osworld-v2.1` to `/home/user/swm_ext/OSWorld-V2` (117 MB). Paper: "OSWorld 2.0", Yuan et al., arXiv:2606.29537, which
  matches the blog's citation "OSWorld 2.1 (Yuan et al., 2026)". **Licence:** Apache-2.0.
- Release manifest `benchmark_releases/osworld-v2.1.json`:
  - 108 tasks;
  - task classes in the **gated** HF dataset `xlangai/osworld_v2_tasks@osworld-v2.1` ("automatically approved") and
    assets in the gated `xlangai/osworld_v2_assets_gated`;
  - mocked websites must be **self-hosted** (`Task-Web/OSWorld-web@osworld-v2.1`), and GitLab tasks need a self-hosted
    GitLab plus a token;
  - providers: **Docker image `osworld-v2-ubuntu-x86.qcow2.zip`, 14,891,811,084 bytes (14.9 GB)** with runtime
    `happysixd/osworld-docker@sha256:0e64...`, or **AWS AMI `ami-01017272139e01feb`** (us-east-1).

  The Docker provider (`desktop_env/providers/docker/provider.py` L35, L128-135) runs a QEMU VM with
  `RAM_SIZE=4G, CPU_CORES=4, DISK_SIZE=32G`; without `/dev/kvm` it sets `KVM=N`, i.e. software emulation ("will be
  slower"). The manifest's own verification notes say "VM boot remains blocked by absent KVM".
- **Offline subset [strongly supported]:** `evaluation_examples/test_v2_offline_no_internet.json` contains 82 of the 108
  task IDs from `test_v2.json`. The 26 excluded are 006, 009, 011, 014, 016, 017, 023, 027, 032, 033, 036, 037, 039,
  041, 055, 062, 071, 074, 075, 078, 083, 086, 095, 096, 097 and 099. NeoCognition's panel "OSWorld 2.1 (offline
  subset)", scored by "Score (partial credit)", almost certainly means this list; the blog does not name the file.
  Blog Figure 7, OSWorld panel [doc]:
  - DeepSeek V4.1 Flash: 0.61 at $0.58 → 0.845 at $0.17
  - Haiku 5.5: 0.724 → 0.812
  - Qwen 3.8 27B: 0.462 at $5.42 → 0.787 at $0.86
  - Opus 5.5: 0.872 at $8.6 → 0.88 at $3.55
- OSWorld-V2 ships an official DeepSeek backend, `hybrid_agents/deepseek/` (model `deepseek-v4-flash-vision-exp` at
  api.deepseek.com, AWS provider only). That is relevant if we ever run OSWorld.
- **Feasibility here: infeasible.** The image is 14.9 GB (above the 5 GB limit in my brief, so not downloaded). Each VM
  needs 4 GB RAM, 4 cores and 32 GB disk, against our 15 GB RAM, 4 cores and 60 GB free. There is no KVM and no vmx/svm
  flag, so emulation would be very slow; the Docker daemon is not running; the task classes are gated; and mocked
  websites or GitLab need self-hosting. **Usable with effort** on AWS or a KVM-capable host (EC2 spend outside our
  budget lines).

## 5. WebArena (SkillWeaver's original evaluation)
- `web-arena-x/webarena`, shallow-cloned to `/home/user/swm_ext/webarena`, HEAD `dce04686`, 2025-11-26, Apache-2.0.
  SkillWeaver (`/home/user/swm_ext/SkillWeaver@f2a63d65`, read-only) evaluates on shopping, shopping_admin, reddit,
  gitlab and map. It runs an orchestrator that starts **one Docker container per worker** (`--pool-size` default 8) and
  by default uses a reduced set of one task per intent template.
- Image sizes: original vs slim, per ServiceNow's webarena-verified docs [doc]:

  | site | original | slim |
  |---|---|---|
  | shopping | 117 GB | 17.8 GB |
  | shopping_admin | 19.9 GB | 4.98 GB |
  | reddit | 107 GB | 19 GB |
  | gitlab | 155 GB | 34 GB |

  The map backend is its own AWS instance (t3a.xlarge, 1000 GB disk, about 180 GB download), and the upstream AMI route
  also recommends t3a.xlarge with 1000 GB EBS (`environment_docker/README.md`). GitLab needs at least 4 GB RAM. The
  original tarball mirrors are degraded today: the CMU `metis` links return 503 and the archive.org items are "dark"
  (403); Google Drive links remain.
- **Feasibility here: infeasible** for SkillWeaver-style evaluation (about 400 GB of images, 60 GB free disk, no Docker
  daemon). A single slim shopping_admin image (5 GB) could be tried with effort if a Docker daemon can be started.

## 6. ApprenticeBench (NeoCognition)
- Public material is the blog https://neocognition.io/blog/apprentice-bench and https://apprenticebench.com (a
  leaderboard and changelog). It describes:
  - an Odoo-based "world image" of a construction company;
  - 100 bills in sequence, after onboarding material and 6 months of history;
  - a feedback regime of per-task feedback in May, then month-end notes;
  - an evaluation harness built on Claude Code or Codex with CUA tools;
  - API and GUI settings.
- **Nothing is released: no environment, grader, task stream or harness** (no GitHub or HF links in the site bundles;
  web search found nothing). The site's only access route is "Write to us at apprenticebench@neocognition.io". A
  third-party integration repo cloned by another team (`Aivoco-dev/apprenticebench-vision@0abb1e4`) confirms that "the
  official Odoo environment, ordered invoices, mentor simulation, or grader" are not included, and tells users to email
  that address for evaluation access.
- Verdict: **not available**; at best an access request by email. The closest public substitute for "learn a job over
  a stream with sparse feedback" is ServeLearnBench (Team F1).

---

## 7. Recommendations for our architecture and experiments

**Verified**
1. Use **AutomationBench v1.0.6 (commit `4a8e106`)** as the primary NeoCognition-comparable benchmark. Drive it through
   the **direct adapter** (`api_search`/`api_fetch`/`base64_encode` on a fresh `WorldState`, scored by upstream
   `partial_credit` and `task_completed_correctly`) rather than verifiers' rollout loop. That gives us our own
   learner loop, exact cost accounting, and control over what feedback the learner sees.
2. Identify tasks by `task_name`, never `example_id`. Pin the split file with `task_contract_sha256`.
3. Budget per task is about $0.075 at peak and $0.038 off-peak (deepseek-flash, `api` toolset, high effort). Schedule
   runs off-peak. Account for tokens ourselves, because upstream drops the last call and lacks deepseek prices.
4. The environment map should cache endpoint discovery (URL templates, required params, encodings, error modes) for
   the four core apps (Gmail, Sheets, Drive, Slack) plus each domain's apps. These carry over across tasks and cost
   about a third of tool calls today.
5. AppWorld works through the existing CAM2 adapter once `CAM2_APPWORLD_PYTHON` and `APPWORLD_ROOT` point at
   `/home/user/swm_ext/venvs/appworld_f2` and `/home/user/swm_ext/data/appworld_f2`. Use it as a second, independent API
   world.

**Strongly supported**
6. NeoCognition's OSWorld "offline subset" is `test_v2_offline_no_internet.json` (82 tasks). We cannot reproduce OSWorld
   numbers on this machine; report it as out of scope unless we get AWS or KVM.
7. Run two learning protocols on AutomationBench: (a) no reward feedback, as NeoCognition states for OSWorld, and
   (b) assertion-level feedback after each learning task. The blog does not say which one it used for AutomationBench.

**Inferred**
8. Our absolute success rates will not match NeoCognition's: their baselines look easier than the public 600. Report
   relative gains (baseline vs SWM vs notes-memory) on the same seeded split, with 2 or 3 seeds and a cost-per-success
   curve.
9. Recurring noise records across tasks are a built-in test of whether memory over-generalises. An expansive notes
   memory is likely to store and reuse noise "facts", which a compressive SWM should avoid.

## 8. Files
- Report: `/home/user/agentrs/swm/archaeology/F2_benchmarks.md`
- `raw/F2/automationbench_split_seed0.json`: proposed 100/100 split. `raw/F2/ab_split.py` regenerates it with the
  AutomationBench venv python.
- `raw/F2/ab_launch.py`: upstream CLI with a per-call usage log and USD cap.
- `raw/F2/ab_direct_adapter.py`: zero-LLM adapter and scoring demo.
- `raw/F2/ab_inventory.py`: task, service and ID inventory.
- `raw/F2/usage_simple.jsonl`, `raw/F2/usage_public2.jsonl`: per-call raw usage.
- `raw/F2/run_simple_trimmed.json`, `raw/F2/run_public2_trimmed.json.gz`: exported results and trajectories (end state
  removed, long tool outputs truncated).
- `raw/F2/cost_ledger_entries_F2.jsonl`: 3 ledger lines totalling $0.157872, **for the orchestrator to append** to
  `results/cost_ledger.jsonl`.
- Venvs: `/home/user/swm_ext/venvs/automationbench` (Python 3.13; AutomationBench requires 3.13 or later, not the brief's
  3.11/3.12) and `/home/user/swm_ext/venvs/appworld_f2` (Python 3.12).
- Data: `/home/user/swm_ext/data/appworld_f2`.
- Clones: `/home/user/swm_ext/{AutomationBench, OSWorld-V2, webarena}`.
- Side effect outside these paths: `appworld install` wrote `/root/.appworld/tests`.
