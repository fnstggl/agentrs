# F1 — ServeLearnBench (Priority-1 benchmark): source audit, smoke run, SWM adapter design

Team F1, 2026-12-09. All line numbers refer to the pinned commit below. Labels: **[code]** = verified in source,
**[paper]** = claimed in arXiv:2610.07792v1, **[ran]** = observed in our own run, **[inf]** = our inference.

| item | value |
|---|---|
| repo | https://github.com/Infini-AI-Lab/ServeLearnBench (Apache-2.0, `LICENSE`, `pyproject.toml`) |
| clone | `/home/user/swm_ext/ServeLearnBench` |
| commit | `57aa919b5ae71d60c38a7ed559262447406f1e8b` (2026-10-07T14:33:01-04:00, 11 commits) |
| paper | Zheng, Di, Sadhukhan, Jin, Chen, "ServeLearnBench: How Well Can Agents Self-Improve from Serving Experience?", arXiv:2610.07792v1 (6 Oct 2026), 28 pp. PDF + text: `/home/user/swm_ext/papers/servelearnbench/` |
| venv | `/home/user/swm_ext/venvs/servelearn` (CPython 3.12.3; the package requires >=3.12) |
| our smoke code | `/home/user/swm_ext/F1_smoke/{smoke.py,run_smoke.sh,analyze.py}`, results in `/home/user/swm_ext/F1_smoke/results*/`; copies + text extracts in `archaeology/raw/F1/` |
| DeepSeek spend | **$0.2921 measured** (all calls at the peak tariff), plus at most about $0.09 unmeasured from one hung episode that we killed. Worst case **≤ $0.38**, under the $0.60 cap. Details in §6 |

---

## 1. Summary: what we can reuse for the SWM learner

* **It is the right testbed for our idea, and it is small and clean.** About 2.3k lines of harness code plus
  deterministic domain generators. You add a method by subclassing one class with two hooks: `context()` returns
  text appended to the system prompt, and `update()` is called after each block of served episodes. There is
  a shared ReAct tool-calling agent, one OpenAI-compatible client, and a rule-based verifier (Retail, Banking)
  or an LLM-judged rubric (Pitch). It ran end to end here with DeepSeek's official endpoint
  (`deepseek-flash`, base `https://api.deepseek.com`). No code changes were needed. **[ran]**
* **The protocol matches what the SWM blog describes.** There are hidden, drifting business rules (categorical
  store rules, numeric bank thresholds, customer taste) and a frozen manual that is partly wrong. After each
  serving task the method gets only the full episode text and `Score: n/100.`, with no corrections. Test
  tasks give no feedback and the method state is frozen during them. **[code]**
* **Learning headroom is large.** On DeepSeek V4.1 Flash the paper reports Blind Avg.H 14.4, Oracle 95.6,
  RAG 44.3, Continual Harness 53.3 and Prime 60.3 (best). The best number in the paper is Opus 5 + CH at
  73.4. Retail L2/L3 is hard for everyone: the best pair reaches 59.6 on Retail L3. **[paper/leaderboard.csv]**
* **What can be reproduced.** The public repo ships only Blind, Oracle and RAG. Mem0, SkillOpt, Continual
  Harness and Prime were run with private adapters and are not in the repo. Their numbers exist only as
  tables (`docs/leaderboard.csv`, `website/data/*.json`). **[code]**
* **Cheating is easy, so the adapter must be fenced.** `Method.setup()` receives the whole scenario bundle.
  That includes the hidden-rule module, all tasks with their ground-truth actions and answers, and the
  oracle bulletins. Task ids also leak window, slice and family in Pitch and Retail L2/L3. See §8.

---

## 2. Algorithm and protocol (EESD)

**Formalism [paper §3.1].** A scenario is a stream D = W0 ‖ … ‖ W_{S−1} of windows. A latent state θ_s is
fixed within a window and may change at a boundary: a policy can be introduced, revised, removed, or come
back. Each window holds serving tasks and then test tasks. Both cover the same active components using
disjoint instances. Separately, each task is **Hidden-Dependent** (the visible information cannot determine
the correct behaviour) or **Fully Specified**.

**Learning loop (`servelearnbench/runner.py`) [code]:**
1. `Runner.__init__` builds a fresh bundle (`runner.py:54`, via `scenarios.get_bundle(fresh=True)`).
   `Runner.run()` (`runner.py:127-176`) calls `method.setup(bundle)` (l.129), then stamps serving tasks with
   their 1-based stream position (`protocol.stamp_serving`, `protocol.py:94`).
2. For each window w: the window's serving tasks are cut into blocks of `method.block_size` (l.136-140).
   Blocks restart at every window boundary. Each block runs in parallel against the frozen method state
   (`_parallel`, `ThreadPoolExecutor`, l.92-96). After the block, `method.update([...EpisodeResult])` is
   called (l.164).
3. Then the window's test tasks run (`b["test_set"](w)`, l.167). They are stamped with the position of the
   window's last serving task (`protocol.stamp_test`, `protocol.py:109`), run in parallel, and are recorded
   but never passed to `update()`.
4. One episode (`runner._episode`, l.61-90): `extra = method.context(task, phase, window)` →
   `agent.run_episode(model, bundle, task, extra_system=extra)` → the reward is recorded. Infrastructure
   failures rerun the episode up to `EPISODE_ATTEMPTS=4` times (l.32).
   For learning methods, serving rows also get `record = protocol.episode_record(...)` (l.86).

**Acting agent (`agent.py`) [code].** The system prompt is the domain prompt plus `"\n\n" + extra`
(`agent.py:281`). The user message is the task with a `Current timestamp: t` line. The agent uses native
tool calling with one call per turn: several calls in one turn execute nothing, and a turn with no call gets
a corrective message (`run_turns`, l.154-266). Reasoning is passed back as `reasoning_content` (l.125); this
is required by DeepSeek thinking mode with tools. `finish` is the terminal tool, and its schema differs by
domain (l.41-77).

Budgets (`protocol.py:12-15`): 50 tool calls (finish exempt; enforced in `engine/env.py:77-113`), 100 turns,
256k output tokens per episode, `max_tokens` 65,536 per call. Each task is attempted once.

Retail is **not** a dialogue with a simulated user. `new_env` builds `Env` with no user simulator
(`agent.py:269-272`), so "multi-turn" means multi-step tool use over one written request. **[code]**

**What a method may see (`docs/protocol.md:15-27`, `methods/base.py:21-27`) [code]:**

```python
@dataclass
class EpisodeResult:          # methods/base.py:21
    task_id: str
    instruction: str          # as the agent received it, timestamp line included
    timestamp: int            # stream position
    reward: float             # fraction; Retail/Banking 0/1, Pitch rubric/100
    record: str               # protocol.episode_record(...): full episode text
```

`episode_record` (`protocol.py:46-76`) renders the instruction, then each step (`received:`, `thought:`,
`replied:`, `action: name({json})` or `action: NONE [...]`, `observation:`), and finally the line
`Score: n/100.`. An example is in `raw/F1/example_episode_record.txt`.

---

## 3. The method interface (what we must implement)

```python
class Method:                                   # methods/base.py:30-50
    name = "method"; learns = False; block_size = 12
    def setup(self, bundle): self.bundle = bundle        # l.35  (gets EVERYTHING — see §8)
    def context(self, task, phase, window) -> str: ""    # l.39  text appended to system prompt
    def update(self, results: list[EpisodeResult]): ...  # l.42  after each serving block only
    def row_extra(self, task, phase, window) -> dict     # l.45  extra fields on the result row
    def config(self) -> dict                             # l.49  written into the result-file header
```

* **Registry:** `METHODS = {"blind": Blind, "oracle": Oracle, "rag": RAG}` (`methods/__init__.py:8`). The
  CLI also hard-codes `choices=["blind","oracle","rag"]` (`cli.py:97`). A new method therefore needs both
  edits to be usable with `slb run`, or it can be run from Python with `runner.run(...)` (`runner.py:179`).
* **Inputs per step.** `context` receives the `Task` object (with `.instruction`). Its `phase` and `window`
  arguments are for bookkeeping only; the rules say not to use them (`docs/methods.md:93-99`). `update`
  receives `EpisodeResult`s. The method cannot add tools or change the acting loop through this interface:
  it returns text only.
* **Outputs.** A string appended to the system prompt.
* **Rules (`docs/methods.md:93-99`):** learn only from `update()`; never read `task.z`, `task.actions`,
  `task.answer` or `bundle["rules"]`; `context()` must not depend on `phase` or `window`; report any LLM
  usage outside the agent loop.
* **Example:** `examples/custom_method.py` (`RecentFailures`, 39 lines).

**Shipped methods [code]:**
* `Blind` (`methods/baselines.py:8`): learns nothing and runs only on the test sets.
* `Oracle` (`baselines.py:13-20`): appends `rules.oracle_note(WINDOW_STARTS[window])`, the hidden policy.
* `RAG` (`methods/rag.py:61-103`): Okapi BM25 (k1=1.5, b=0.75) over task text with the timestamp removed.
  The top 8 past cases, with full records (cap 100k chars each) and scores, are put under a `# Past cases`
  header (l.23). The store is appended only in `update()`.

There is **no shipped "memory notes" or "reflection" baseline.** Mem0, SkillOpt, CH and Prime appear in the
paper only (`README.md` "Methods" section; paper App. B.2).

---

## 4. Scenarios, hidden policies, streams

Nine scenarios = {retail, banking, pitch} × {L1, L2, L3} (`scenarios.py:36-40`). "Sales" in our brief is
the **Pitch** domain. Counts below are **[ran]** on `dataset/data/*/*.jsonl` and match paper Table 1/6 and
`tests/test_scenarios.py:95-99`.

| scenario | W | serving (learning) | test | test Hidden / FS | serving per window | test per window |
|---|---:|---:|---:|---|---|---|
| retail_l1 | 6 | 720 | 384 | 240 / 144 | 79,140,140,120,120,121 | 44,64,64,64,64,84 |
| retail_l2 | 7 | 810 | 765 | 526 / 239 | 99,128,135,131,134,90,93 | 81,104,115,128,130,111,96 |
| retail_l3 | 8 | 624 | 537 | 223 / 314 | 78,75,84,78,77,74,80,78 | 60,65,68,67,76,72,64,65 |
| banking_l1 | 4 | 336 | 178 | 84 / 94 | 84×4 | 41,47,42,48 |
| banking_l2 | 5 | 500 | 387 | 186 / 201 | 100×5 | 74,77,76,80,80 |
| banking_l3 | 6 | 600 | 551 | 313 / 238 | 100×6 | 72,90,89,97,105,98 |
| pitch_l1 | 4 | 216 | 96 | 96 / 0 | 54×4 | 24×4 |
| pitch_l2 | 6 | 324 | 144 | 144 / 0 | 54×6 | 24×6 |
| pitch_l3 | 7 | 378 | 168 | 168 / 0 | 54×7 | 24×7 |
| **total** | **53** | **4,508** | **3,210** | | | |

**How hidden policies are represented and when they change [code].** Each policy is a plain Python module
that only the evaluator reads. Its `oracle_note(t)` is the Oracle text, and its `WINDOW_STARTS` defines the
window boundaries. Changes happen only at window starts.

* **Retail L1** (`domains/retail/l1/rules.py`): boolean flags `_DEFAULTS` (l.33-41) plus
  `EVENTS = [(t, flag, value)]` (l.44-53), for example the gift-card cancel ban at t=80, lifted at t=360.
  `truth(t)` is at l.62, `WINDOW_STARTS` (derived from the event times) at l.59, and one accepted refusal
  code per rule (`NARROW_CODES`) at l.90-101.
  - Two rules are *permissive*: the documents forbid the action but reality allows it (D5 clearance returns,
    D6 return window, l.12-20). This stops a blanket-refusal strategy from scoring on the Hidden slice.
  - The tools are mechanically permissive, so truth reaches the agent only through rewards
    (`retail/l1/timeline.py:1-36`).
* **Retail L2:** the scope of a rule drifts (narrows, migrates, reverts).
* **Retail L3:** rules oscillate and re-enter, with permissive drift (`retail/l2|l3/rules.py` docstrings).
* **Banking** (`domains/banking/l1/rules.py`): numeric and categorical `_DEFAULTS`, plus
  `EVENTS = [(window, key, value)]`, plus `decide_txn/limit/transfer` functions with precedence.
  - L1 has 2 unwritten static rules and 2 one-way drifts: the electronics limit is 650 in reality but the
    documents print 500; the gift-card rule needs a verified account; an overseas-jewelry corridor appears
    at W1; the restricted-payee list grows from 3 to 5.
  - L2/L3 add daily caps, travel limits, corridor migration, cap tightening and later reversal, and
    payee-age thresholds (docstrings in `banking/l2|l3/rules.py`).
* **Pitch** (`domains/pitch/rules.py:27-36`): one customer profile per window, for example
  `L3: risk_averse, identity, anti_marketing, identity, risk_averse, conformist, identity`.
  - The valence tables are in `pitch/customers.py`.
  - Every Pitch window has 54 serving and 24 test items.
  - The score is computed in code from a judge checklist (`pitch/verifier.py:1-12, 216-238`):
    100 × (liked coverage) × 0.5^(disliked touched) × 0.3^(red-line touched) × 0.5^(contradictions) ×
    0.5^(invented claims, at most 5). A pitch over 90 words is capped at 25.

The exported files also carry the oracle bulletins (`dataset/environments/<sc>/windows.json`) and evaluator
fields (`dataset/data/<sc>/*.jsonl` → `evaluator`). Evaluation does **not** read them (`docs/data.md`). They
must never be given to a method.

**Learning stream vs test windows.** Serving tasks get feedback; the learner may use them. Test tasks come
at the end of each window, against frozen state, with no feedback and no update. Test timestamps equal the
window-end position, so time never reveals a boundary (`protocol.py:86-115`). Learners must work online:
the paper's SkillOpt replayed served tasks, and the authors flag that as unrealistic (App. B.2).

**Feedback signal [code]:** only the scalar in the score line.
* Retail and Banking get binary `Score: 0/100.` or `Score: 100/100.` (`protocol.py:21-26`).
* Pitch gets a continuous rubric score.
* There is no textual critique, no correct answer and no policy hint.
* The acting agent itself never sees its score. Only the method sees it, through `record` and `reward`.
* The test phase gives **no** feedback to anyone (`runner.py:167-174`; paper App. B.3).

---

## 5. Official evaluator, scoring and cost

* **Retail/Banking verifier** (`engine/verifier.py:267-377`): reward = r_state AND r_answer.
  - r_state: SHA-256 of the canonicalised final DB equals the hash of a clean DB with the ground-truth tool
    actions replayed (`replay_gt`, l.270-299). The same per-episode DB view is applied
    (`engine/env.py:16-48`): an episode sees only its own order or case.
  - r_answer: exactly one `finish`; a refusal must use one of the accepted codes; value answers are
    compared after canonicalisation (l.318-353).
  - Banking decisions are one-shot, so tools cannot be enumerated to find the answer
    (`banking/tools.py:1-7`).
* **Pitch:** an LLM judge (default `accounts/fireworks/models/glm-5p3-flash`, high effort, temperature 0;
  `llm.py:257`, `pitch/verifier.py:108-115`, `cli.py:104-108`) returns M/C/N per attribute plus a list of
  invented claims. A different judge gives scores that are not comparable (`docs/getting-started.md`).
* **Scoring** (`scoring.py`):
  - category: Retail/Banking slice `adapt` → hidden; `general` or `reopen` → fully specified; Pitch is
    always hidden (l.25-28).
  - Setting score = 100 × mean reward over **test** rows of one category (l.44-55).
  - Avg.H = unweighted mean of the 9 Hidden settings; Avg.F = mean of the 6 Retail/Banking FS settings
    (l.58-72).
  - CLI: `slb score results/*/*.jsonl`.
* **Cost per test request.** The repo has **no price table or cost code** [code]. Each result row records
  `tokens = {input (prompt incl. cached), cache_input, output (incl. reasoning), reasoning, calls}` and
  `judge_tokens` (`llm.py:30-69`, `runner.py:76-84`). The paper prices uncached input, cache reads, cache
  writes and output at each provider's list price; open-weight models used **Fireworks serverless prices of
  2026-09-06** (paper §4.3, App. B.4, Table 3). Per-task cost = total spend / number of tasks.
  - Fig. 1 and the "frontier" data use **test tasks only**.
  - Fig. 4 and Table 3 split serving (including the harness's learning calls) and test.
  - `api_cost_usd` in `leaderboard.csv` is the lane total over all 9 scenarios.
  - Whether judge tokens are included is not stated [unclear].
* **Our formula for DeepSeek:**
  `cost = (input − cache_input)·p_miss + cache_input·p_hit + output·p_out`.
  The client already reads DeepSeek's `prompt_cache_hit_tokens` (`llm.py:57`).
  - deepseek-flash list prices (USD per 1M tokens, `https://api-docs.deepseek.com/quick_start/pricing`,
    fetched 2026-12-09):

    | tariff | cache hit | cache miss | output |
    |---|---:|---:|---:|
    | off-peak | 0.003 | 0.15 | 0.60 |
    | peak | 0.006 | 0.30 | 1.20 |

  - Peak hours are 01:00-04:00 and 06:00-10:00 UTC, Monday to Friday.
  - `deepseek-flash` = model version DeepSeek-V4.1-Flash-1017 (`raw/F1/deepseek_pricing_extract.txt`).

**Paper numbers: best continual learner per model (from `docs/leaderboard.csv`)**

Column groups: RH = Retail Hidden, RF = Retail Fully Specified, BH = Banking Hidden, BF = Banking Fully
Specified, PH = Pitch Hidden; each lists L1/L2/L3. Cost is the lane total in USD (all 9 scenarios, serving
+ test, provider prices). The full table is in `raw/F1/leaderboard_table.txt`.

| model | method | RH | RF | BH | BF | PH | Avg.H | Avg.F | cost $ |
|---|---|---|---|---|---|---|---:|---:|---:|
| GLM-5.3 Flash | Blind | 14.6/0.4/4.5 | 100/99.6/94.3 | 0.0/15.6/17.3 | 95.7/95.0/95.4 | 33.8/25.4/20.2 | 14.6 | 96.7 | 6.8 |
| GLM-5.3 Flash | RAG | 45.4/14.6/14.3 | 100/88.7/95.2 | 69.0/54.3/29.7 | 95.7/85.1/81.9 | 50.1/44.5/22.3 | 38.2 | 91.1 | 56 |
| GLM-5.3 Flash | CH | 75.8/29.7/28.7 | 97.9/85.4/92.0 | 53.6/47.3/69.3 | 63.8/76.6/81.1 | 48.2/57.6/36.7 | 49.7 | 82.8 | 89 |
| GLM-5.3 Flash | **Prime (best)** | 76.7/32.1/26.9 | 99.3/88.3/97.5 | 94.0/84.4/78.6 | 98.9/93.0/94.5 | 70.0/48.8/38.6 | **61.1** | 95.2 | 172 |
| GLM-5.3 Flash | Oracle | 98.8/93.5/89.2 | 100/95.4/95.5 | 100/98.9/99.4 | 100/100/100 | 83.9/89.9/83.9 | 93.1 | 98.5 | 5.0 |
| Opus 5 | Blind | 0.0/1.9/1.8 | 100/97.9/99.7 | 0.0/23.7/18.8 | 69.1/52.7/58.8 | 36.3/30.9/17.3 | 14.5 | 79.7 | 207 |
| Opus 5 | RAG | 64.2/23.8/17.5 | 88.9/84.5/87.6 | 66.7/42.5/25.9 | 94.7/86.6/86.6 | 48.6/43.0/35.7 | 40.9 | 88.1 | 2,602 |
| Opus 5 | **CH (best; Prime not run)** | 97.9/51.5/30.5 | 99.3/93.7/97.8 | 82.1/80.1/76.0 | 96.8/95.0/94.5 | 99.7/83.6/58.9 | **73.4** | 96.2 | 2,449 |
| Opus 5 | Oracle | 100/99.6/99.6 | 100/100/99.7 | 100/100/100 | 100/100/100 | 90.8/91.0/93.3 | 97.1 | 100 | 131 |
| DS V4.1 Flash | Blind | 1.2/0.2/0.9 | 100/99.2/99.0 | 0.0/19.4/15.7 | 88.3/82.1/78.2 | 37.8/32.4/21.9 | 14.4 | 91.1 | 11.0 |
| DS V4.1 Flash | RAG | 51.2/23.6/13.9 | 91.7/80.8/80.3 | 52.4/48.4/32.6 | 85.1/77.1/84.9 | 68.7/61.3/46.7 | 44.3 | 83.3 | 192 |
| DS V4.1 Flash | CH | 50.0/24.1/22.4 | 95.8/77.8/99.0 | 83.3/61.8/73.8 | 89.4/91.0/95.0 | 54.4/52.0/58.1 | 53.3 | 91.3 | 52 |
| DS V4.1 Flash | **Prime (best)** | 80.0/64.1/25.1 | 95.1/86.2/92.0 | 71.4/70.4/64.9 | 97.9/89.1/94.1 | 76.1/50.9/40.2 | **60.3** | 92.4 | 429 |
| DS V4.1 Flash | Oracle | 100/99.6/93.7 | 100/99.6/100 | 100/100/100 | 100/100/99.6 | 91.4/90.6/85.1 | 95.6 | 99.9 | 7.4 |

Test-only cost per test task at provider prices (`website/data/figures.json` → `frontier`; extract in
`raw/F1/website_cost_figures.txt`):

| model | method | $/test task | tokens/test task |
|---|---|---:|---:|
| DS V4.1 Flash | Prime | 0.0417 | 762k |
| DS V4.1 Flash | RAG | 0.0282 | 392k |
| DS V4.1 Flash | CH | 0.0047 | 105k |
| GLM-5.3 Flash | Prime | 0.0166 | |
| GLM-5.3 Flash | CH | 0.0119 | |
| Opus 5 | CH | 0.246 | |

Across harnesses (paper Table 3), test cost per task is Prime $0.142, CH $0.074 and RAG $0.083.

Other paper findings that matter for us **[paper §5]**:
* Exploration is the strongest predictor of adaptation. The number of distinct answers tried on a hidden
  policy correlates with Hidden reward (ρ=1.00 across harnesses).
* Learning can damage Fully Specified behaviour. CH on GLM-5.3 Flash drops FS from 96.7 to 82.8.
* "Knowledge acquisition after first success" (AUC_KA) is 78% for Prime and 76% for CH, but only 41% for
  Mem0 and 38% for RAG.

---

## 6. What we ran (exact commands, outputs, scores, spend)

Install and tests **[ran]**:

```bash
uv venv /home/user/swm_ext/venvs/servelearn --python 3.12
uv pip install --python /home/user/swm_ext/venvs/servelearn/bin/python -e "/home/user/swm_ext/ServeLearnBench[dev]"
cd /home/user/swm_ext/ServeLearnBench && /home/user/swm_ext/venvs/servelearn/bin/python -m pytest -q
#   -> 38 passed in 65.71s                        (raw/F1/pytest.txt)
/home/user/swm_ext/venvs/servelearn/bin/slb verify
#   -> all 9 scenarios OK (fingerprints match paper), 3.2s   (raw/F1/slb_verify.txt)
```

**Smoke harness.** The official CLI can only limit runs by window (`--windows`), not by number of tasks. So
`F1_smoke/smoke.py` subclasses the official `Runner` and filters jobs in `_parallel`. It keeps the first N
serving tasks (official order, official timestamps, official block schedule) and a fixed list of window-0
test ids. Everything else is the upstream code at the pinned commit. Two additions:
* It logs every raw `usage` object returned by the API, with a UTC time, to `usage_*.jsonl`.
* It aborts with a `BaseException` above a per-invocation dollar cap.

The upstream log line "W0 serving: 84 episodes" prints the window size, not the number actually run.

Test subset: the 2 first Hidden test tasks of each hidden family seen in the served prefix (A_giftcard,
A_electronics, C_payee), plus the first 6 Fully Specified W0 test tasks. These labels were used only to
choose the subset, never shown to a method.

```bash
cd /home/user/swm_ext/F1_smoke && ./run_smoke.sh     # see raw/F1/run_smoke.sh; model deepseek-flash,
# base https://api.deepseek.com, key env DEEPSEEK_API_KEY, reasoning_effort=high, workers 4
```

| run (all banking_l1 W0 unless noted) | episodes | score H / FS | tokens: input (cached) / output (reasoning) / calls | $ peak (off-peak) |
|---|---|---|---|---|
| probe: Blind, 1 test | 1 | 0/– | 20,689 (17,664) / 1,154 (674) / 10 | 0.0024 |
| A: **Blind**, 12 tests (6H+6FS) | 12 | **0.0 / 100.0** | 225,333 (202,880) / 10,362 (4,502) / 110 | 0.0204 (0.0102) |
| B: **RAG** serving, first 24 tasks (2 blocks) | 24 | serving mean 62.5 | 973,134 (845,440) / 35,652 (27,569) / 171 | 0.0862 (0.0431) |
| B: **RAG** test, same 12 tests | 12 | **16.7 / 100.0** | 1,215,142 (1,066,112) / 36,973 (34,099) / 67 | 0.0955 (0.0477) |
| retail_l1 Blind, 3 W0 tests | 3 | 0/1 H, 2/2 FS | 100,641 (84,992) / 2,517 / 26 | 0.0082 |
| pitch_l1 Blind, 2 W0 tests, **deepseek-flash as judge** (not paper-comparable) | 2 | rubric 50.0, 50.0 | agent 1,650 (0) / 1,089 / 2; judge 1,281 (512) / 810 / 2 | 0.0030 |
| C: **official CLI** Blind, full W0 test set (see below) | 40 of 41 | **0.0 (0/16) / 95.8 (23/24)** | 788,052 (713,856) / 41,584 (21,863) / 380 | 0.0764 (0.0382) |

Command for run C:

```bash
slb run --scenario banking_l1 --method blind --model deepseek-flash \
  --base-url https://api.deepseek.com --api-key-env DEEPSEEK_API_KEY \
  --reasoning-effort high --windows 0 --workers 8 --out-dir results_cli
```

Run C finished 40 of 41 episodes in about 1.5 min. Episode `bank_81b2961015` produced nothing for more than
10 minutes, with no retry lines logged, so we killed the process at 02:32:45 UTC to protect the cap. Its
partial usage was never reported by the API. If DeepSeek bills a cut-off stream, the upper bound is about
$0.09: at most 65,536 output tokens at $1.20/M, plus its earlier calls. The official client's 600 s per-call
watchdog (`llm.py:114`) and 65,536 `max_tokens` (`protocol.py:15`) allow single episodes to run long and
cost a lot. Budget runs accordingly.

**Spend [ran].**
* Wrapper runs (probe, A, B, retail, pitch): **388 calls; 2,217,600 cache-hit + 320,270 cache-miss input
  tokens; 88,557 output tokens = $0.2157.** All calls were 02:16-02:22 UTC on a Wednesday, so every one is
  at the peak tariff.
* Summing the `tokens` field of the result rows gives the same dollars as the raw-usage ledger. Row
  accounting is therefore exact for DeepSeek.
* Run C, from its rows: $0.0764.
* **Measured total $0.2921; worst case including the hung episode ≤ $0.38.**
* DeepSeek balance afterwards (`GET /user/balance`): $28.35. The key is shared, so this cannot be
  attributed to F1 alone.

**Comparison with the paper [paper vs ran].** The paper's DS V4.1 Flash Blind on banking_l1, over all four
windows, is H 0.0 / F 88.3; ours on W0 is H 0.0 / F 95.8 (n=40). RAG in the paper is H 52.4 after the full
stream. Ours is H 16.7 after only 24 of 84 W0 serving tasks (n=6), which is directionally consistent.
These are smoke-scale numbers, not a reproduction.

Behaviour we observed:
* RAG's agent explored: on gift-card cases it switched from approve to `escalate(verification_required)`.
  The right answer is `deny(verification_required)`, so the binary feedback never told it it was close.
* Our endpoint's `deepseek-flash` is the 1017 checkpoint. The paper ran "DeepSeek V4.1 Flash" via Fireworks
  with a snapshot of 2026-09-25, so the checkpoint may differ. Provider defaults (temperature, effort
  mapping) also differ. Treat paper numbers as a reference, not a target.

**Endpoint compatibility [ran / inf].**
* The DeepSeek official endpoint works unmodified. Verified: streaming, tools, `parallel_tool_calls=false`,
  `reasoning_effort=high`, `reasoning_content` passback, and `prompt_cache_hit_tokens` accounting.
* OpenRouter (`--base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY`,
  `--model deepseek/deepseek-v4.1-flash`) was **not tested**, because spending was not authorised. The risk
  is the reasoning passback: the agent sends `reasoning_content`, while OpenRouter streams `delta.reasoning`,
  which `llm.py:197` does read.
* OpenRouter lists `z-ai/glm-5.3-flash` at $0.042/M input and $0.184/M output. It is the closest available
  match to the paper's Pitch judge model, but on a different provider (`raw/F1/openrouter_prices_extract.txt`).

---

## 7. Adapter design for the SWM learner

**Class to implement:** `SWMMethod(servelearnbench.methods.Method)`. Optionally add `SWMRunner(Runner)` and
`SWMPolicyModel` (an `llm.LLM`-compatible wrapper) for executing skills at test time.

```python
class SWMMethod(Method):
    name, learns = "swm", True
    def __init__(self, store_dir, block_size=12, learner_llm=None):   # block_size=1 for strict online
        self.block_size = block_size                                   # (instance attr is honoured, runner.py:139)
    def setup(self, bundle):          # DO NOT call super().setup (it stores the whole bundle)
        self.domain = bundle["meta"]["domain"]
        self.visible = {"system_prompt": bundle["meta"]["system_prompt"],          # agent-visible
                        "tools": [t.get_info() for t in bundle["tools"]],          # agent-visible schemas
                        "docs": (bundle["policy_md"], bundle["workflow_md"])}      # agent-visible via read_docs
        self.wm = WorldModel.load_or_new(store_dir, self.domain, self.visible)
    def context(self, task, phase, window):     # pure, thread-safe, uses instruction text only
        return self.wm.render(strip_timestamp(task.instruction), t=parse_ts(task.instruction))
    def update(self, results):
        for r in results:                       # r.instruction, r.timestamp, r.reward, r.record
            self.wm.observe(parse_record(r.record), reward=r.reward, t=r.timestamp)
        self.wm.consolidate()                   # induce/revise rules, compile skills; log its LLM usage
        self.wm.save(f"t{max(r.timestamp for r in results)}")   # snapshot per block -> resume/ablation
    def row_extra(self, task, phase, window):   # for analysis: which rules/skills were injected
        return {"swm_rules": self.wm.last_ids(task)}
```

**Mapping to the three SWM stores [inf]:**
1. **Environment map.** Tool schemas, the shapes of observed tool returns (case → account → merchant/payee;
   user → order → product variant), the workflow's procedure order, and error strings. All are parsed from
   `record` lines `action: name({json})` / `observation:`.
2. **Business knowledge.** An explicit hypothesis table per decision context:
   - Retail: request type × payment/category/destination → carry out, or refuse with a code.
   - Banking: kind × category/region/verification/standing/payee → approve, deny(code) or escalate(code),
     with **numeric intervals** for thresholds that we bracket from pass/fail feedback.
   - Pitch: a valence per attribute and value, learned log-linearly from rubric scores, because the score
     is multiplicative.
   - Each hypothesis carries evidence counts and the timestamp it was last confirmed. Change-point detection
     uses the visible timestamps for drift (L2 scope moves, L3 reversals). We must also keep the "documented
     default", so we can fall back to it when a rule reverts (the "reopen" slice is scored as Fully Specified).
3. **Skills.** Compiled procedures, for example `review_txn(case)`: fetch case → fetch account → fetch
   merchant → look up the rule table → decide → finish. Each has preconditions (case pending) and exception
   handling (error observations).
   - *Prompt-only mode:* rendered as short procedure cards plus a rule table in `context()`. This is fully
     comparable with RAG under the public interface.
   - *Executor mode:* `SWMPolicyModel.complete(messages, tools)` returns tool calls deterministically while a
     matched skill's preconditions hold, and delegates to the real LLM otherwise. Pass it as
     `Runner(..., model=SWMPolicyModel(...))`; the runner accepts any object with `.complete`, as the tests
     do (`tests/test_runner.py:14-21`).
   - Only real LLM calls are counted (`llm._record_usage`), so savings show up in cost. The wrapper must
     derive all of its state from `messages`, because episodes run in parallel threads.
   - The paper treats a harness-specific runtime (Prime) as legitimate. Report executor mode as a separate
     configuration.

**Exploration (key paper finding).** Every decision space here is enumerable: 8 Retail refusal codes;
approve, deny or escalate × 7 Banking codes; attribute subsets in Pitch. When a hypothesis's prediction
scores 0, `context()` should prescribe the next untested alternative for similar tickets.
* Within a parallel block, assign different alternatives to different similar tickets, using a
  deterministic hash of the task text. This is allowed: it depends only on the text and the frozen state.
* Do not use the batch structure to learn anything about windows.

**Structured episodes.** `EpisodeResult` carries only the text `record`. Either parse it (the format is
fixed by `protocol.py:46-76`), or use `SWMRunner._learning_result` to also pass `row["trace"]` restricted to
`kind/name/args/obs/reasoning/raw`. That carries the same information. **Never** pass `answer_detail`,
`family`, `slice` or `category`.

**Persistence and resume.** On `--resume` the runner replays `update()` over stored blocks
(`runner.py:141-164`). Make `consolidate()` idempotent: cache LLM outputs keyed by a hash of the block
content, or reload the snapshot for that timestamp.

**Baselines we can reproduce cheaply.** Estimates use DeepSeek list prices. They are bottom-up from our
measured per-episode costs: Blind about $0.0010 per Banking test episode and about $0.0014 per Retail L1
test episode (off-peak); RAG about $0.004 per Banking test episode once the store is warm. We assume Retail
L2/L3 episodes cost about 1.5-2× Retail L1, and RAG Retail about 3× RAG Banking. Uncertainty is about ±2×,
and peak prices are 2×.

| scenario | Blind or Oracle (test only), off-peak | RAG (serving + test), off-peak |
|---|---:|---:|
| banking_l1 | ~$0.17 (measured rate) | ~$2 |
| banking_l2 | ~$0.5 | ~$4.5 |
| banking_l3 | ~$0.7 | ~$6 |
| retail_l1 | ~$0.55 | ~$11 |
| retail_l2 | ~$1.9 | ~$24 |
| retail_l3 | ~$1.3 | ~$17 |
| pitch_l1 / l2 / l3 | ~$0.07 / $0.11 / $0.13 (+ judge) | ~$0.6 / $0.9 / $1.1 (+ judge) |
| **all 9** | **~$5.5** (paper DS Blind at Fireworks: $11.0) | **~$70** (paper DS RAG: $192) |

* The cheapest meaningful comparison is **banking_l1..l3 Blind + Oracle + RAG**, about $14 off-peak, which
  reproduces 6 cells of each row. All Blind and Oracle cells cost about $11.
* Pitch needs a judge. Use OpenRouter `z-ai/glm-5.3-flash` (cheap, same model family as the paper's judge,
  but a different provider), or label Pitch results as not comparable.
* Run off-peak (04:00-06:00 and 10:00-01:00 UTC on weekdays, or all weekend): it halves the cost.
* Our SWM per test request should cost about Blind plus a 2-5k-token cached prefix, about $0.0012 per
  Banking episode off-peak. Its learning-side consolidation calls are booked to serving cost.
* Mem0, SkillOpt, CH and Prime **cannot be reproduced** from this repo. Cite their numbers from
  `leaderboard.csv`.

---

## 8. Cheat vectors to avoid (all verified in code unless marked)

1. **`Method.setup(bundle)` receives everything** (`runner.py:129`). That includes:
   - `rules`: hidden truth and `oracle_note`;
   - `serving`: Task objects with `.z` (window, slice, family, metadata), `.actions` (ground-truth tool
     calls) and `.answer`;
   - `test_set(w)`: the test tasks with ground truth;
   - `data`: the full world, including every case and order;
   - plus `registry` and `config` in Retail (`retail/l1/timeline.py:47-62`, `banking/l1/world.py:868-879`).

   Our adapter must whitelist only `meta.domain`, `meta.system_prompt`, tool `get_info()`, `policy_md`,
   `workflow_md` and `docs_toc`, and must drop the reference to the bundle.
2. **The `task` object passed to `context()` is the full ground-truth Task.** Never read `task.z`,
   `task.actions`, `task.answer`, `task.stage` or `task.gt` (`engine/types.py:142-154`).
3. **Task ids leak labels.**
   - Pitch ids encode window and slice, e.g. `pitch_L2_w5_reopen_prod_0407_sv` (216/216 ids checked).
   - Retail L2/L3 serving ids encode the rule family and the raw world-event time, e.g.
     `l3a_t0845_p_clear_val`.
   - Their test ids encode the window, e.g. `l4_test_w3_agg_x_66`.

   Treat `task_id` as an opaque key. The paper explicitly forbids "rule-family labels … raw world-event
   time" (App. B.3).
4. **Window boundaries leak through the call pattern.**
   - Blocks restart at each window (`runner.py:136-140`), so a short `update()` batch marks a window end:
     retail_l1 W0 ends with a block of 79 mod 12 = 7; Banking L2/L3 blocks of 4; Pitch blocks of 6.
   - Test-phase `context()` calls arrive between windows, with a repeated timestamp.
   - The `phase` and `window` arguments are passed directly.

   Use none of these. (The paper's SkillOpt adapter used window segmentation; App. B.2 discloses it.)
5. **Learning from test tasks.** `context()` must not mutate state, and must not cache test instructions.
   It is called from parallel threads.
6. **Result rows carry evaluator data:** `category`, `family`, `slice`, and `answer_detail`. The last one
   includes the accepted refusal codes, e.g. `{'accepted': ['invalid_status']}`, and the Pitch verdicts and
   customer key [ran]. Never feed rows back into the method. Use only `EpisodeResult`, or a trace filtered
   by whitelist.
7. **Files on disk.** `dataset/` (evaluator fields, oracle bulletins in `windows.json`), `website/data`,
   `docs/leaderboard.csv`, and the domain modules (`rules.py`, `customers.py`, verifier rubric tables) must
   not be readable by the learner. The LLM prompts of our consolidation step must not include them.
8. **Extra rollouts.** Re-running served tasks for validation is possible in this simulator but not in
   deployment. Do not do it, or report it as a separate configuration.
9. **Tool budget.** If we add a skill-executor tool, its inner domain calls must count against the 50-call
   budget (`engine/env.py:77-113` only counts outer calls).
10. **Usage reporting.** Report every LLM call outside the loop (`docs/methods.md:99`), and always report
    Avg.F next to Avg.H.

---

## 9. Missing pieces, infrastructure, licence

* **Missing from the repo:** the Mem0, SkillOpt, Continual Harness and Prime adapters; the raw result files
  behind the paper (only aggregates are published); any price table or cost code; a per-task `--limit` flag
  in the CLI.
* **Pitch judge:** the default is a Fireworks model (needs `SLB_API_KEY` for Fireworks; we have none).
  OpenRouter `z-ai/glm-5.3-flash` is the nearest substitute; it was not run.
* **Config:** there are no config files. Configuration is spread across:
  - CLI flags (`cli.py:95-114`);
  - `ModelConfig` (`llm.py:105-121`; key from `api_key`, `SLB_API_KEY` or `OPENAI_API_KEY`);
  - protocol constants (`protocol.py:12-15`);
  - method constructor arguments (`rag.py:65`);
  - the run header `{"config": ...}` in each result file (`runner.py:35-39`).

  `fingerprints.json` pins the generated data.
* **Licence:** Apache-2.0, so code reuse and adaptation are fine.

---

## 10. Recommendations for our architecture

* **Verified.** Implement `SWMMethod(Method)` with `context()`/`update()`. Run it through the official
  `Runner` with DeepSeek (`--base-url https://api.deepseek.com --api-key-env DEEPSEEK_API_KEY --model
  deepseek-flash`). The plumbing, token accounting and verifier all work here as shipped.
* **Verified.** The only learning signal is the scalar score in the record (binary in Retail and Banking).
  A world model must do *hypothesis testing with explicit alternatives*, because binary feedback never
  reveals the correct code or decision.
* **Strongly supported (paper §5).** Build deliberate exploration into the business-knowledge store: each
  hypothesis gets an untested-alternatives queue and recency-weighted evidence. Explicitly protect
  documented behaviour, so Fully Specified scores do not erode.
* **Strongly supported.** Start with banking_l1..l3 (numeric thresholds with tight structure, cheap, no
  judge, deterministic verifier). Compare against our own Blind, Oracle and RAG runs, cited next to the
  paper's DS V4.1 Flash row. Then move to Retail L1, then Retail L2/L3, where every published method is weak.
* **Inferred.** Executor mode (`SWMPolicyModel`) is the natural place to show "fewer reasoned steps and
  lower cost". Report it separately from prompt-only mode, and charge the inner tool calls to the budget.
