# Team D: world modeling, prediction and trajectory judges (WebDreamer, the Mind2Web family, related work)

Author: Team D (archaeology agent), 2026-12-09. Raw extracts, scripts and run logs are in `archaeology/raw/teamD/`.
Evidence labels: **[code]** = verified in source at the cited commit/line; **[ran]** = I executed it here;
**[paper]** = claimed in a paper or README, not reproduced; **[inf]** = my inference.

## 0. Repositories audited

| repo (github.com/OSU-NLP-Group/...) | HEAD | commit date | licence (code / data / weights) |
|---|---|---|---|
| WebDreamer | `e58941109170ca9f12658116d8e65bc70c1c57f3` | 2025-10-05 | **no LICENSE file on any branch and no licence statement in the README** (checked `git log --all -- 'LICENSE*'`). HF `osunlp/Dreamer-7B` (and -72B, -Shopping, -Classifieds, -Reddit) are Apache-2.0. HF `osunlp/Dreamer-V1-Data` is **CC BY-NC-SA 4.0** |
| WebDreamer branches `vwa`, `mind2web-live` | `f3b1418ca22e97b73b221fa94653e6d5ce117a70` | 2024-11-14 | contain only `README.md` (experiment code never released) |
| Mind2Web | `33bd95caeee7bba22dd08ecc935845e15c5e5dc7` | 2025-11-04 | MIT / HF data CC BY 4.0 (Multimodal-Mind2Web: OpenRAIL) |
| Online-Mind2Web | `1a8db93168d5d7870402b7f453160e1c557153c8` | 2026-11-04 | MIT code / data CC BY 4.0 / `osunlp/WebJudge-7B` Apache-2.0 |
| Mind2Web-2 (clone `--depth 50`) | `1fcbfda98bf5c669daa2ed0a27f1d2f2499475ee` | 2026-02-17 | MIT code / HF `osunlp/Mind2Web-2` CC BY 4.0, gated (auto-approve) |
| EarlyExperience (read-only; another team's clone) | `3810f05ef7d98465e3abefd38d1c0e7441d4dee0` | 2026-07-08 | MIT ("Supported by OSU NLP and NeoCognition") |

Clone hygiene: Online-Mind2Web is **8.5 GB** (3.1 GB `.git` + 5.4 GB `data/evaluation_results`). Pin it with
`--depth 1` or a sparse checkout of `src/` and `data/evaluation_results/online_mind2web_evaluation_results/`. It also
commits `src/**/__pycache__/*.cpython-311.pyc`. I ran everything with `PYTHONPYCACHEPREFIX=<scratch>` so no committed
bytecode was loaded and nothing was written into the clones. Mind2Web-2 ships `CLAUDE.md` agent-instruction files.
I read them only as data.

Venv: `/home/user/swm_ext/venvs/teamD_wm` (Python 3.11.18, openai 3.66.0, anthropic 2.18.0, pydantic 2.14.4,
Pillow 13.0.0, patchright, text-generation, aiolimiter, tiktoken and the Mind2Web-2 dependency list). WebDreamer has no
requirements file. Its undeclared imports are `text_generation`, `aiolimiter` and `tiktoken`
(`llms/providers/hf_utils.py:1`, `openai_utils.py:11`).

---

## 1. Summary: what is reusable for the SWM learner

1. **No audited repo has a persistent or learning world model.** WebDreamer's world model is a stateless prompt to
   a frozen VLM (GPT-4o or Claude 3.5). Its "learning" happens only offline, by fine-tuning weights on 3.1M
   synthetic transitions (Dreamer-7B) plus 25K in-domain transitions per VWA site. Nothing about the environment is
   written to disk at inference **[code]**. The SWM's main ideas (a stored transition and rule base, provenance,
   symbolic replay) have no upstream code to copy.
2. **The planning pattern is reusable, but the code is not** (no licence; 926 lines across 3 files, mostly prompt strings, hard-wired to
   `gpt-4o` and screenshots). The pattern is: candidate actions → LLM self-refine filter → simulate each candidate S
   times as a short imagined trajectory → score each with a 3-level value judge (1 / 0.5 / 0) → average → argmax
   **[code]**. The paper finds a 1-step horizon best (Online-Mind2Web subset: H=1 37%, H=2 32%, H=3 32%, reactive 26%)
   and finds simulation clearly better than reranking without simulation **[paper]**. For the SWM I recommend
   re-implementing it with symbolic transition rules and skill postconditions as the simulator, and the LLM only as
   a flagged fallback **[inf]**.
3. **Mind2Web-2's rubric tree is the most directly reusable piece.** `mind2web2/verification_tree.py` is 139 LOC,
   pure pydantic and MIT. The `Evaluator` adds critical gates, sequential precondition chains, evidence-bound LLM
   Extractor/Verifier prompts and majority voting. I ran it offline on a JSON/API refund-workflow trajectory using
   programmatic nodes **[ran]**. I also ran its real Extractor/Verifier, with structured outputs, against DeepSeek by
   setting `OPENAI_BASE_URL` **[ran]**. It is a good storage format for the business-knowledge question "how will the
   work be judged" **[inf]**.
4. **WebJudge (Online-Mind2Web) works as a generic text-only success judge for API trajectories** if no screenshots are
   given (the key-point step plus the final judgement) **[ran]**. Its web-specific criteria (filters, sorting) need
   rewriting. The judge is only as good as the policies it is told: it passed a policy-violating refund as "success"
   until the policy was injected into the task text **[ran]**. Using the released files, I reproduced its human
   agreement offline: o4-mini 85.4%, GPT-4o 84.7%; the README claims 85.7% and 83.6% **[ran]**.
5. **Pretrained knowledge vs. new experience.** None of the repos has a runtime mechanism that separates them. The
   evidence is (a) training-data ablations (WebDreamer: Qwen2-VL-7B 17.2 → Dreamer-7B 21.9 → +in-domain 23.2 on VWA;
   EarlyExperience IWM vs. imitation learning), (b) prompt rules in the Mind2Web-2 Verifier ("never rely on your own
   knowledge or memory… rely on the information on the webpage") and (c) the NeoCognition blog's with/without-SWM
   exam (116 vs. 26 of 150 for Opus 5.5) **[paper]**. My toy DeepSeek test (section 7) showed that an LLM asked to
   tag the provenance of each predicted effect does so plausibly. But in-context rule induction from 3 recorded
   transitions was **inconsistent**: two prompts each recovered a different one of the two hidden rules **[ran]**.
   Recommendation: make grounding mechanical. Use replayable symbolic rules with support and contradiction counts,
   citations to transition IDs checked by an evidence-bound verifier, and context ablation (ask with and without the
   SWM) **[inf]**.
6. **CPU/offline.** Runnable here without web environments: Mind2Web-2 rubric trees and `Evaluator` with programmatic
   nodes (no LLM); WebJudge and WebDreamer prompt code with any OpenAI-compatible text LLM; Mind2Web step metrics;
   WebJudge-vs-human agreement from the released labels. Not runnable here: Dreamer-7B and -72B and WebJudge-7B
   (7B+ VLMs, need a GPU); VWA and Mind2Web-Live (WebDreamer's harness was never released); live Online-Mind2Web
   and Mind2Web-2 URL verification (needs Chromium/patchright and the live web).
7. **DeepSeek spend for this audit: $0.004738** (17 calls, 7,759 prompt and 2,448 completion tokens, list price).
   Ledger: `archaeology/raw/teamD/cost_ledger_teamD.jsonl`. I kept it separate from `results/cost_ledger.jsonl` so
   that I wrote only into my own area; merge it if needed.

---

## 2. WebDreamer: "Is Your LLM Secretly a World Model of the Internet?" (Gu et al., TMLR 2025; arXiv 2411.06559 v2)

### 2.1 Algorithm (paper Alg. 1 [paper]; partially in code [code])
```
loop:  A_t = get_candidate(I, o_t)          # top-k sampled actions (Koh et al. 2024b policy)   -- NOT in repo
       A'_t = self_refine(A_t)              # controller.select_actions                         -- in repo
       a_t = argmax_{a in A'_t} score(sim(o_t, a))   # simulation_scoring.evaluate_simulation  -- in repo
       o_{t+1} = execute(a_t)               # VWA / Mind2Web-Live harness                       -- NOT in repo
       stop if stop action, max steps, or the same action repeated 3 times                     -- NOT in repo
```
- `sim` = a state-change predictor (world model) plus an "imagined" policy that proposes the next action from the
  predicted state, repeated for k extra steps.
- `score` = an LLM value function with a 3-level verdict, averaged over n samples and S simulations.

### 2.2 Entry points and call trace (main branch)
| piece | file:line | notes |
|---|---|---|
| `WebWorldModel.state_change_prediction_in_website` | `world_model.py:36-78` | first-step prediction. Prompt variants at L39 (`change`), L41 (`html`), L43 (`accessibility`). **`task` is accepted but unused** (L37 uses only the action) |
| `WebWorldModel.action_proposal_in_imagination` | `world_model.py:80-142` | imagined policy. In `change` format it gets the original screenshot plus the accumulated (action, change) pairs (L92-99); otherwise only the last predicted state text (L115-117) |
| `WebWorldModel.state_change_prediction_in_imagination` | `world_model.py:144-191` | later steps (prompt concatenation bug: L145 and L148 repeat the action with no separator) |
| `WebWorldModel.multiple_step_change_prediction` | `world_model.py:193-229` | builds the imagination string. Stops if the proposed action contains "stop" (L225). k counts *extra* steps, so the trajectory has k+1 actions |
| `evaluate_simulation_inner` (value fn) | `simulation_scoring.py:151-272` | prompt L223-232; parse L251-271: `success`→1.0, else `on track: yes`→0.5, else 0; mean over n samples |
| `single_action_simulation` | `simulation_scoring.py:416-440` | new `WebWorldModel(OpenAI(...))` per call. Bare `except: return None` (L430) silently drops candidates. `duration % 60` bug (L433) |
| `evaluate_simulation` (MPC driver) | `simulation_scoring.py:443-492` | thread pool over candidates × `num_of_sim`. Writes `last_screenshot.png` to CWD (L449). Averages scores per candidate (L484-492) |
| `evaluate_success`, `evaluate_success_with_action` | `simulation_scoring.py:275-413`, `25-149` | VWA-style outcome judges (3 task types: info seeking / navigation / modification, L355-358). Not called by the driver |
| `select_actions` (self-refine filter) | `controller.py:44-150` | prompt L111-124 ("filter out the actions that are very likely not relevant"); regex `Selected actions: (.+)` (L145) |
| LLM clients | `world_model.py:61-77` (Anthropic `claude-3-5-sonnet-20240620` or OpenAI `gpt-4o`, hard-coded); module-level `OpenAI(api_key=os.environ["OPENAI_API_KEY"])` at import (`simulation_scoring.py:14`, `controller.py:24`); `llms/` is a zeno-build copy (`llms/__init__.py:1`; `OPENAI_API_BASE` switch at `llms/providers/openai_utils.py:16-27`) and is unused by the driver | importing without `OPENAI_API_KEY` raises `KeyError` |

LLM calls per real step **[code]**: `1 (self-refine) + A·S·(1+2k) (world model + imagined policy) + A·S value calls`, each
value call returning n samples. With the README defaults (A=4, S=3, k=2, n=10) that is 73 calls and 120 sampled
value completions per executed action.

### 2.3 Representations [code]
- **State:** the current screenshot as a base64 data URL (`detail: high`). For the value judge, also the URL and the
  action-history strings. In code the world model sees only the **current** screenshot (`simulation_scoring.py:450`),
  not the action history.
- **Action:** a free-text natural-language description ("type 'red blanket' in the search bar").
- **Predicted next state:** free text `State changes: …` (default) or an imagined a11y tree or HTML.
- **Imagination:** a flat string of `Proposed New Action / Predicted new webpage` blocks.
- **Score:** a float in [0, 1]. Released Dreamer data rows are `(prompt, image PNG bytes, response = NL state-change
  description, action ∈ {CLICK, …})`: 3,118,660 rows, about 1.24 TB of parquet (HF datasets-server).

### 2.4 Prompts (paths and short excerpts) [code]
- World model (`world_model.py:39`): *"You are an agent that predicts the effect of an action on a webpage… predict
  the changes that will occur… such as the appearance of new elements, the disappearance of existing elements, or
  changes in the content of existing elements… Directly output 'State changes: ...'"*
- Imagined policy (`world_model.py:99`): *"…you must be faithful to the current state of the webpage (given by the
  initial screenshot and a series of state changes afterwards)… Please don't repeat any action from PREVIOUS
  ACTIONS."*
- Value function on simulations (`simulation_scoring.py:224`): *"…decide whether the simulated steps by the agent
  indicate a successful execution of the user intent… all the state changes are predicted by the agent's world
  model, and they may not actually be faithful to the real website interactions… account for this…"*. Output:
  `Status: "success"|"failure"` and `On the right track to success: "yes"|"no"`.
- Paper appendix B has the full four-stage prompts. Appendix C.1 has 7 templates used to synthesise training
  descriptions ("Please describe what you would see after performing {action} on {element}") with Qwen2-VL-72B
  **[paper]**.

### 2.5 Persistence and learning [code + paper]
- **Inference:** nothing is persisted (the only write is `last_screenshot.png`). There is no memory of past
  transitions, no retrieval and no update. Predictions come from pretrained knowledge (or from Dreamer-7B weights).
- **Offline learning [paper]:** a random-walk crawler starts from Common Crawl URLs, weights actions toward clicks,
  prefers newly appeared elements to get causal chains, and uses GPT-3.5 for search queries. It takes before/after
  screenshots, and Qwen2-VL-72B describes the change. After filtering, 3.1M instances are used to SFT Qwen2-VL-7B into
  Dreamer-7B (next-token objective, H=1 only). Checkpoints are chosen with an intrinsic evaluation (2.7).

### 2.6 Ablations relevant to "pretrained vs. experience" [paper; numbers from the arXiv v2 PDF text]
- World-model source on VWA (Table 3): GPT-4o 23.2; Qwen2-VL-7B 17.2; Qwen2-VL-72B 21.0; Dreamer-7B 21.9;
  **Dreamer-7B + in-domain 25K transitions per site: 23.2** (Classifieds 21.4→25.0, Shopping 25.4→26.3, Reddit
  15.9→15.9). Table 1 (all three benchmarks): Dreamer-7B ≈ GPT-4o on Online-Mind2Web (35.0 vs 37.0) and
  Mind2Web-Live (24.0 vs 25.0).
- Simulation vs. reranking (Fig. 4, VWA shopping human subset; my reading of the bar order): reactive 21.1,
  reranking without simulation 22.8, WebDreamer 29.8, WebDreamer without self-refine 27.2.
- Horizon (Fig. 5): longer horizons hurt because the imagined policy hallucinates actions that are unavailable in
  the predicted state, so trajectories become indistinguishable.
- Efficiency (Table 2): tree search takes about 3× the steps and about 10× the wall time of reactive; WebDreamer is
  4–5× faster than tree search.

### 2.7 Intrinsic world-model evaluation (App. D) [paper]: worth copying as a protocol
On Mind2Web ground-truth trajectories, each state gets top-5 MindAct-ranked *deviation* actions (kept only if they
led to failed SeeAct rollouts). The world model plus scoring function must score the GT action ≥ each deviation.
Metrics: pair-wise accuracy, state-level accuracy (GT ≥ all deviations) and task-level accuracy (all states correct).
Dataset: 44 tasks, 141 states, 279 deviations. Dreamer-7B 88.5 / 83.0 / 52.3 vs GPT-4o 87.1 / 80.9 / 52.3. Pearson
correlation of task-level accuracy with Mind2Web-Live success = 0.8455. **The set is not released** (it is not in
the HF collection, which lists only Dreamer-V1-Data, Dreamer-7B, -72B and the three VWA variants).

### 2.8 Environment and evaluator interface
In the released code the environment is implicit: PIL screenshots, a URL string and action strings passed in by
the caller. The VWA and Mind2Web-Live harnesses (`vwa` and `mind2web-live` branches) contain only a README
**[code]**. The success judges in `simulation_scoring.py` follow Koh et al. (2024b) **[paper]**.

### 2.9 What I ran
- Imports work after adding the 3 undeclared deps and a dummy `OPENAI_API_KEY` **[ran]**
  (`raw/teamD/import_smoke.txt`).
- An offline mock run of the full self-refine → simulate → score → argmax pipeline with a fake OpenAI client
  (`raw/teamD/wd_mock.py`, `webdreamer_mock_run.txt`): A=2 kept candidates, S=3, k=1, n=4 gave 1 self-refine call,
  12 state-change calls, 6 imagined-policy calls and 6 value calls (×4 samples), as the formula predicts.
  **Tie-breaking is nondeterministic:** with tied scores, two identical runs returned different argmax actions,
  because `avg_scores` insertion order follows thread completion order **[ran]**.
- Upstream world-model and value prompts on a textual JSON state with DeepSeek (section 7).

### 2.10 Reusable vs. not
Reusable as ideas: a delta-style state-change representation; a 1-step horizon; multiple simulations averaged; an
LLM self-refine candidate filter; a 3-level value verdict; the intrinsic ranking metric for world-model evaluation.
Not reusable as code: no licence, hard-coded models and image inputs, and no persistence.
Dreamer-7B (Apache-2.0) is a visual web model trained on NC-licensed data. It is irrelevant to JSON/API environments
and needs a GPU.

---

## 3. Online-Mind2Web and WebJudge (Xue et al., COLM 2025; arXiv 2504.01382)

### 3.1 Algorithm [code]
`src/methods/webjudge_online_mind2web.py` (benchmark variant) and `webjudge_general_eval.py` (general variant, which
also accepts input images and per-step thoughts):
1. **Key-point identification** `identify_key_points` (`webjudge_general_eval.py:7-47`): *"identify the key points
   explicitly stated in the task description… Do not infer or add any unstated elements… 'best,' 'highest,'
   'cheapest'… must go through the sort function"*.
2. **Key-screenshot identification** `judge_image` (L49-117): for each screenshot, reasoning plus a 1–5 relevance
   score. Images scoring at or above `score_threshold` (default 3; `run.py:170`) are kept, with their reasoning, up
   to `MAX_IMAGE=50` (L5, L176-188).
3. **Outcome judgement** `WebJudge_general_eval` (L120-225). The system prompt (L121-135) contains web-specific
   criteria: filters must be correctly applied, exact ranges, submit and save actions, no loops. The input is task,
   key points, numbered action history (plus per-step reasoning if available, L197-198) and the kept screenshots
   with reasons. Output: `Thoughts: … Status: "success"|"failure"`, parsed by `extract_predication`
   (`src/utils.py:21-61`).
- Driver `src/run.py:14-121`: v1 and v2 result schemas (v2 = per-step objects with action, thought, screenshot and
  URL, L47-60), resume via an append-only JSONL output file (L17-27, L120). Multiprocess split at L136-137 (**bug:**
  `chunk_size = len//num_workers` is 0 when there are fewer tasks than workers, the default being 60 → `range` step
  0 → `ValueError`). `OpenaiEngine` (`utils.py:64-124`) uses `OpenAI(api_key=…)`, temperature 0, `max_tokens` 512,
  and up to 3 retries.
- Baselines in the same folder: Autonomous-eval (`automomous_eval.py`, final screenshot only), AgentTrek,
  WebVoyager.

### 3.2 Reliability [ran + paper]
I recomputed agreement from the released per-trajectory judge outputs and `human_label.json` (label 2, "not
executable", excluded), using `raw/teamD/agree.py`. Output is in `raw/teamD/webjudge_vs_human_agreement.txt`:

| agent (n) | WebJudge(o4-mini) agree | WebJudge(GPT-4o) agree | human SR | o4-mini SR | GPT-4o SR |
|---|---|---|---|---|---|
| Agent-E (297) | 86.2 | 87.5 | 28.3 | 27.3 | 34.7 |
| Browser Use (299) | 89.3 | 82.9 | 30.1 | 26.1 | 39.1 |
| Claude CU 3.5 (300) | 87.0 | 88.3 | 29.0 | 24.0 | 34.0 |
| Claude CU 3.7 (293) | 81.9 | 79.9 | 57.7 | 48.5 | 60.1 |
| Operator (290) | 83.1 | 82.1 | 63.4 | 60.3 | 73.1 |
| SeeAct (291) | 84.9 | 87.3 | 31.6 | 30.9 | 40.9 |
| **mean** | **85.4** (README 85.7) | **84.7** (README 83.6) | | | |

GPT-4o is systematically lenient (success rate +5 to +10 points); o4-mini is slightly strict. The README quotes an
external study by CUAVerifierBench on Fara-7B trajectories. There WebJudge agreement is only 49–77% and the
false-positive rate 24–61%, depending on the backbone **[paper]**. The README now recommends "GPT-6 Luna" as the
backbone **[paper]**. README rule worth keeping: *"Include only factual actions, not agent outputs… they may contain
hallucinated content and result in a high rate of false positives."*

### 3.3 Reuse for non-web (JSON/API) trajectories [ran]
With `images_path=[]` the screenshot step is skipped and only steps 1 and 3 run (2 text LLM calls). I ran
`WebJudge_general_eval` unmodified through an adapter to DeepSeek on three refund-workflow trajectories
(section 7, E4):
- a policy-violating trajectory with no policy in the task → **success (false positive)**;
- the same trajectory with the policy appended to the task → key points now include the policy → **failure**;
- a compliant trajectory with the policy → **success**.

Conclusion: WebJudge is usable as a generic outcome judge, but (a) the system-prompt criteria are web-specific and
should be swapped for business-workflow criteria, and (b) the "how will it be judged" knowledge must come from the
SWM (policies → key points). Its key-point list can seed critical rubric nodes **[inf]**.

### 3.4 Persistence and learning
None at judge time. WebJudge-7B (Qwen2.5-VL-7B fine-tune, Apache-2.0) is a distilled judge whose inference code is
not in this repo **[code]**. It is a GPU model.

---

## 4. Mind2Web 2 and Agent-as-a-Judge rubric trees (Gou et al., NeurIPS 2025 D&B; arXiv 2506.21506)

### 4.1 Rubric representation [code]: `mind2web2/verification_tree.py`
`VerificationNode(id, desc, critical: bool, score∈[0,1], status∈{passed, failed, partial, skipped, initialized},
strategy∈{parallel, sequential}, children)` (L12-23). Constraints: a passed status requires score 1, partial
requires 0<score<1 (L45-57), and children of a critical node must be critical (L59-68).
`compute_score` (L89-139) implements the paper's **gate-then-average**: any critical child below 1 → 0; else the mean
of the non-critical children; else (all critical) → 1 (L115-124). **Sequential** parents zero and skip every child
after the first imperfect one (L104-113).
**Bug [ran]:** the sequential short-circuit is applied only when `mutate=True`. For children [1, 0, 1],
`compute_score(mutate=False)` = 0.667 but `mutate=True` = 0.333. The official path (`aggregated_score`,
`get_summary`) uses `mutate=True`.

### 4.2 Judge-agent workflow [code]: `mind2web2/evaluator.py`, `eval_toolkit.py`
- `Evaluator.initialize` (`evaluator.py:73-121`) creates a root node plus an `Extractor` and a `Verifier`
  (`create_evaluator`, `eval_toolkit.py:955`). Both share a `BatchBrowserManager` (patchright Chromium, started
  lazily).
- Node builders: `add_parallel` / `add_sequential` / `add_leaf` (L208-280) and `add_custom_node(result: bool, …)`
  (L124-185), which takes a programmatic check result directly. This is the hook for JSON/state checks.
- `verify(claim, node, sources)` (L446-560) first computes **automatic preconditions**: the leaves of critical
  siblings and of sequential predecessors, all the way up to the root (`_get_auto_preconditions`, L562-630). If any
  precondition failed or was skipped, the node is skipped without an LLM call. Sources route to `simple_verify` (no
  URL), `verify_by_url`, or `verify_by_urls` (any single supporting URL suffices; the rest are cancelled,
  `eval_toolkit.py:857-950`). Note that `sources=[]` routes to `simple_verify`, which verifies without evidence. The
  shipped scripts guard against this with a critical "exists with sources" custom node (e.g.
  `eval_scripts/dev_set/yu_lineage.py:118-124`).
- Prompts (`eval_toolkit.py`): Extractor `GENERAL_PROMPT` (L191) *"Do not add, omit, or invent any information…
  If any required information is missing… return null"*. Verifier `SIMPLE_PROMPT` (L440) rule 4: *"you should not
  rely on your own knowledge or memory… because those can be false or hallucinated… The only exception is when you
  are explicitly asked"*. `URL_PROMPT` (L480) rule 2: *"your final decision must primarily rely on explicit evidence
  from the webpage… never rely on your own knowledge or memory"*. Output type `BinaryEvalResult(reasoning, result)`
  (L28-30) via structured output.
- Majority vote (L525-559): odd `num_trials` (default 3), early stop. Quirk: temperature is forced to 0 only when the
  model name contains no letter "o" (`eval_toolkit.py:75`). LLM client: `OpenAI(api_key=…)` /
  `beta.chat.completions.parse` (`llm_client/openai_client.py:86-95`). **`backoff.on_exception` has no `max_tries`,
  so a permanent 400 error retries forever** (L80-85).
- Per-task judge scripts (`eval_scripts/dev_set/*.py`, 10 dev tasks; 130 tasks on HF under CC BY 4.0) define
  pydantic extraction schemas, ground truth and an `async evaluate_answer(...)` that builds the tree. They are loaded
  by `exec_module` (`utils/load_eval_script.py`). Evidence pages are cached per task (`utils/cache_filesys.py`:
  `index.json` mapping URL → text + jpg, or pdf).
- **Script generation [paper, not released]:** judge scripts were produced by Claude-3.7-Sonnet from the task plus
  toolkit documentation, then self-debugged against an OpenAI Deep Research answer (verifications stubbed to True),
  self-reflected against checklists, and refined in two stages by humans. Human audit: 720 leaf verifications on 15
  tasks, of which 7 were true Verifier errors (99.03% correct). Rubrics average 50 nodes, with a maximum of 603.

### 4.3 What I ran
- Offline, no LLM and no browser (`raw/teamD/m2w2_rubric.py`, `m2w2_rubric_run.txt`): a refund-workflow rubric over
  a JSON/API trajectory. A critical sequential chain `looked_up_order → refund_created → approved_over_200 →
  order_refunded` plus non-critical quality nodes. Pass case: 0.667 (the critical chain only gates; the soft nodes are
  averaged). Fail case (approval missing): the later node is auto-`skipped` and the root is 0 **[ran]**.
- With DeepSeek (`raw/teamD/ds_m2w2.py`, `m2w2_deepseek_run.json`): the real `Evaluator.extract` with a pydantic
  schema and `Evaluator.verify` (simple, `num_trials=1`) through Mind2Web-2's own `LLMClient('openai')`, with
  `OPENAI_BASE_URL=https://api.deepseek.com` and model `deepseek-flash`. DeepSeek accepted the structured-output
  `parse` calls: extraction `{A17, 350.0, mgr_1}`, verification passed, final score 1.0. Cost $0.00062 **[ran]**. I
  bypassed the infinite-retry backoff with a one-shot wrapper.

### 4.4 Reusability
**High.** `verification_tree.py` can be vendored (MIT, standalone). `Evaluator` is usable with programmatic
`add_custom_node` checks plus LLM leaves. Importing it pulls in patchright and PyMuPDF, but no browser starts unless
URL verification is used. It is not tied to the web if sources are omitted.

---

## 5. Mind2Web (original, Deng et al., NeurIPS 2023)
Offline step-level evaluation of a two-stage MindAct agent: a DeBERTa candidate ranker (`src/candidate_generation`)
and a Flan-T5 multiple-choice action predictor (`src/action_prediction`) **[code]**. Metrics in
`src/action_prediction/metric.py`: element accuracy; operation F1 = token-set F1 over `"OP value"`
(`calculate_f1`, L65-81); step success = element correct and F1 = 1 (L228); macro averages per task (L236-258).
`llm_prompt.json` holds a few-shot multiple-choice prompt over cleaned-HTML snippets. There is no world model, no
judge and no persistence. **Reusable:** only the step-level metric definitions, for comparing predicted against
reference action sequences in recorded trajectories **[inf]**. Data are CC BY 4.0, test set zip-password-protected
and not to be redistributed. Raw dumps (Playwright traces, before/after MHTML snapshots per action) are on Globus.
Those before/after snapshot pairs are the closest thing to a "recorded transitions" corpus in the family **[paper]**.

---

## 6. Other OSU-NLP and NeoCognition-related world-model work found

| work | relation | code | what matters for us |
|---|---|---|---|
| **Agent Learning via Early Experience** (Zhang et al., ICML 2026; arXiv 2510.08558). Repo states "Supported by OSU NLP and NeoCognition" | **Implicit World Modeling (IWM):** at expert states, try non-expert alternatives, record (s, a', s'), and train the *policy weights* on `-log p(s'|s,a')` before imitation (`skill/METHOD.md:21-37`) **[code: docs]** | Repo has per-env notes, a skill guide and HF SFT data. No training code audited by me (another team holds the clone) | The same transition-collection recipe (alternative actions at visited states, "invalid-action error messages are retained", `METHOD.md:111`) is a good **exploration protocol for filling a symbolic transition store**. README gains from IWM over IL: AppWorld +16.0, BFCL +6.2, WebShop +9.3 **[paper]**. Weights-based, so not directly SWM |
| **WebDreamer / Dreamer-7B/-72B** | section 2 | section 2 | section 2 |
| **SkillWeaver** (Zheng et al. 2025, arXiv 2504.07079; cited by the SWM blog for programmatic skills) | skills, not world models | another team's clone | not audited here |
| NeoCognition blog "Continual learning is world modeling" (text from `raw/A/neocog_blog_swm_text.md`, Team A extract) | target system | none | **Exam of 150 questions in 5 kinds** (`raw/A/neocog_blog_swm_figures.json` fig9): *Facts* ("What is true?"), *States* ("What happens next?"), *Reward* ("How will the work be judged?"), *Reasons* ("Why is the rule what it is?"), *Software* ("How does the software behave?"). With the SWM, answers cite episodes ("this was done on PO 120 in task 72", "matches tasks 23 and 69, which passed review"). Without it, answers fall back on generic priors (e.g. "Odoo blocks deleting a line on a confirmed PO", which is wrong for this company's Odoo) |

Not OSU and not audited (context only, **[paper]**): DynaWeb (arXiv 2601.22149, model-based RL with a learned web
world model; no code link found). PaW, "Policy and World Modeling Co-Training" (arXiv 2606.02388; not OSU despite a
search snippet implying so). "Computer-Use Agents Gain Little Benefit from a World Model When Conditioned on
Tutorials" (arXiv 2611.04073, code `realjoenguyen/RAGPJ-official`). That paper reports that once task knowledge
(tutorials) is in context, even oracle next-state rollouts add little, and the judge's reasoning is the bottleneck.
This supports investing in symbolic knowledge and judgment before rollout fidelity **[paper → inf]**.

Searched for but not found: an OSU-NLP or NeoCognition world-model paper for tool/API environments, a "self-taught
world model" paper from this group, and any released code for "persistent world model / counterfactual QA" from
OSU-NLP.

---

## 7. DeepSeek smoke test: world-model prediction on a toy JSON state (cap $0.20; spent $0.004738)

Scripts: `raw/teamD/ds_smoke.py` and `ds_m2w2.py`. Outputs: `raw/teamD/deepseek_smoke_outputs.json` and
`m2w2_deepseek_run.json`. Model `deepseek-flash`, thinking disabled, all calls through `swm.llm.LLMClient` (or the
logged wrapper) with a team ledger.

**Toy environment.** Refund API with two hidden environment-specific rules that contradict generic priors:
(R1) refunds above 200 → `pending_manager_approval` and the order stays `delivered`;
(R2) electronics refunds carry a 5% fee.
Recorded experience: t1 (books, 120 → completed, refunded), t2 (books, 260 → pending, order delivered),
t3 (electronics, 80 → completed, amount 76).
Query: `POST /refunds {order: A17, amount: 350}` for an electronics order.
Truth: pending_manager_approval, amount 332.50, order stays delivered.

| exp | prompt | memory | status | amount | order | notes |
|---|---|---|---|---|---|---|
| E1 | upstream WebDreamer `state_change_prediction_in_website` (format `change`), JSON in place of the screenshot | none | "pending/requested" (generic) | 350 | delivered (hedged) | generic prior |
| E1 | same | t1–t3 | completed ✗ | 332.5 ✓ (hedged "or 350") | refunded ✗ | cites t3 and misses R1 |
| E2 ×2 | provenance-tagged JSON prediction (ours) | none | pending | 350 | delivered | **all effects tagged `prior_knowledge`** (2/2) |
| E2 ×2 | same | t1–t3 | pending_manager_approval ✓ | 350 ✗ | delivered ✓ | R1 tagged `rule_induced_from_observations` [t1,t2,t3] and `observed_transition` [t2]. R2 treated as "anomalous" (sample 1) or as a 0.3-confidence hypothesis (sample 2). Outbox effect tagged `prior_knowledge` |
| E3 | upstream `evaluate_simulation_inner` (value fn, n=3) on E1-with-memory imagination | — | — | — | — | **score 0.667**: the value judge rated a *wrong* imagined outcome as success or on track |
| E4 | upstream `WebJudge_general_eval`, text only | — | — | — | — | violating trajectory: success without the policy (FP), failure with it; compliant: success |
| E5 | Mind2Web-2 Extractor + Verifier (structured) | — | — | — | — | worked on DeepSeek (section 4.3) |

Reading (single toy, few samples, so anecdotal): in-context induction from single observations is fragile and
prompt-dependent. Each prompt picked up a different rule. The value judge did not catch world-model errors.
Provenance self-tags are plausible but are self-reports. All of this argues for **explicit rules checked by replay**
and for **verifying citations** rather than trusting LLM-in-context prediction **[ran → inf]**.

---

## 8. Recommendations for the SWM architecture

**Verified**
- V1. Vendor `mind2web2/verification_tree.py` (MIT) as the data structure for learned judgment knowledge ("how will
  this be judged"). Use critical gates for hard policies learned from review failures, sequential chains for
  ordering constraints, and non-critical nodes for quality. Use `add_custom_node` for programmatic checks on
  JSON/API state and LLM leaves only for fuzzy criteria. Fix or avoid `compute_score(mutate=False)` for sequential
  nodes. Wrap the LLM client: no infinite backoff, and an explicit temperature. (§4.1–4.3)
- V2. WebJudge's two-stage text path (key points → outcome) works on API trajectories with DeepSeek. Use it as a
  fallback outcome judge only, with business-workflow criteria replacing the web criteria and SWM policies injected
  as key points; otherwise it passes policy violations. (§3.3, §7 E4)
- V3. Do not vendor WebDreamer code: it has no licence, is stateless and hard-coded to images and gpt-4o. The pattern
  is about 100 lines to re-implement. Its world model uses no task context and no memory, so its predictions are
  pure pretrained knowledge. (§2.2, §2.5)
- V4. The released WebJudge-vs-human labels (1,770 judged trajectories) are a free offline test set for any judge we
  build, if we want a web sanity check; `raw/teamD/agree.py` scores agreement. (§3.2)

**Strongly supported** (paper evidence plus code reading)
- S1. Represent predictions as **deltas** on state (WebDreamer's "State changes" format; Dreamer-7B's concise,
  action-relevant outputs beat GPT-4o's verbose ones), and **simulate 1 step**. For multi-step lookahead, chain only
  verified rules or skill postconditions, not free LLM imagination (the horizon ablation shows decay). (§2.6)
- S2. Evaluate the world model the way WebDreamer App. D does: from recorded trajectories, build deviation actions
  per state and measure pair-wise, state-level and task-level ranking accuracy of (prediction + judge). Add direct
  next-state accuracy on held-out recorded transitions, which is cheap for JSON. (§2.7)
- S3. Environment-specific experience beats generic priors for transition prediction (Dreamer-7B → +in-domain;
  EarlyExperience IWM > IL). The SWM is the symbolic analogue: store every observed transition, including invalid
  action errors as EarlyExperience does. (§2.6, §6)
- S4. Use evidence-bound verification prompts (the Mind2Web-2 Verifier's "never rely on your own knowledge" plus
  "return null if missing") whenever an LLM checks whether a prediction or answer is supported by SWM records. Use
  critical "evidence exists" gates so that evidence-free claims are skipped, not verified from priors. (§4.2)

**Inferred** (design proposals)
- I1. **Transition store:** `{id, task_id, step, pre (relevant JSON paths), action (API/skill + args), post_delta,
  status (SUCCESS/FAILED/error text), reviewer feedback}`. Online-Mind2Web v2's step record (`action … -> … |
  SUCCESS/FAILED`) is a usable precedent. **Rules:** executable predicates and effects
  (`if amount>200: refund.status='pending_manager_approval'`) with `support`, `contradictions`, `last_checked` and
  `rationale` (for "why" questions), re-validated by **replaying all stored transitions** after every update.
- I2. **Prediction cascade with provenance:** (1) a matching rule or skill postcondition gives `grounded:rule`; (2)
  the nearest recorded transition gives `grounded:analogy` with a cited id; (3) an LLM prior gives `prior`, with low
  confidence and a candidate experiment. Every answer to the blog's five question kinds should carry citations, and
  a Mind2Web-2-style Verifier should check that the cited records entail the claim.
- I3. **Pretrained vs. grounded detector:** context ablation, i.e. answer each prediction or exam question with and
  without the SWM (DeepSeek costs about $0.0003 per pair). Identical answers mean the knowledge is pretrained;
  divergent answers that cite records mean it is grounded. This mirrors the blog's with/without-SWM exam, and E2
  above shows that the self-tags track it directionally. Report both the self-tag and the ablation result.
- I4. **MPC lookahead for business workflows:** WebDreamer's loop with sim = I2 and score = the task-type rubric
  tree (I5), not a generic 3-level prompt. Self-refine candidate filtering is optional. Average over sampled LLM
  fallbacks only.
- I5. **Learned judgment:** compile reviewer feedback into rubric nodes per task type (critical = the rule that
  failed review). Seed nodes from WebJudge-style key points plus SWM policies. The same trees answer "how will this
  be judged?" questions and act as the value function for lookahead.
- I6. **Active disambiguation:** when a rule rests on one observation (R2 in §7), record it as a hypothesis and
  schedule a discriminating action or query, in the spirit of EarlyExperience's alternative-action probing, instead
  of letting the LLM decide whether it is "anomalous".

## 9. Blockers and missing pieces
- WebDreamer's VWA and Mind2Web-Live experiment code, the candidate-generation policy and the intrinsic evaluation
  set are unreleased. Dreamer data is about 1.24 TB under an NC licence.
- Mind2Web-2's judge-script generation pipeline (Claude-3.7 code-gen plus self-debug) is unreleased; only the
  generated scripts are public.
- GPU models (Dreamer-7B and -72B, WebJudge-7B) were not run (CPU-only box, 15 GB RAM).
- Live-web evaluation (Online-Mind2Web tasks, Mind2Web-2 URL verification with patchright) was not run: it needs
  browser installs and network access to arbitrary sites.
- My DeepSeek results come from one toy environment with 1–3 samples per condition. They show failure modes and are
  not estimates.
