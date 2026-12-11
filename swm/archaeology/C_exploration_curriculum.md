# C — Exploration and curriculum learning: ACuRL and EarlyExperience (source-level audit)

Team C, 2026-12-09. LLM API spend: **$0.00** (no LLM call was made; every LLM call in upstream code was stubbed or skipped).
Evidence labels used throughout: **[code]** = verified by reading or running source; **[paper]** = claimed in the arXiv paper only;
**[inferred]** = my inference.

## 0. Repositories and pins

| repo | URL | commit (date) | licence |
|---|---|---|---|
| ACuRL | https://github.com/OSU-NLP-Group/ACuRL | `fec0b4aeedc72c1c411878849538391d04facf11` (2026-10-07) | **none** (no LICENSE file anywhere in the repo; vendored `verl/` files carry Apache-2.0 headers; vendored OSWorld ships without its LICENSE) |
| EarlyExperience, HEAD | https://github.com/OSU-NLP-Group/EarlyExperience | `3810f05ef7d98465e3abefd38d1c0e7441d4dee0` (2026-07-08) | MIT |
| EarlyExperience, code snapshot | same repo, commit `f39f970dda153100078a9e1e9b6224580ac37102` "initial release (#1)" (2026-07-06) | code was deleted 24 min later in `8c6320ddcaf885a1221b4becc6975d1b48d6cef7` ("strip envs, remove internal notes/scripts") | MIT |
| tau-bench (EE dependency) | https://github.com/sierra-research/tau-bench | `59a200c6d575d595120f1cb70fea53cef0632f6b` (2026-03-18) — the exact commit EE pins | MIT |
| AppWorld (EE dependency) | https://github.com/StonyBrookNLP/appworld, git `42b5bcf3` cloned; **installed PyPI `appworld==0.1.3.post1`** (EE used 0.2.0.dev0) | | Apache-2.0, plus a clause: public redistribution of the encrypted-bundle code/data or derivatives must stay encrypted |
| BFCL (EE dependency) | PyPI `bfcl-eval==2026.3.23` (EE pinned gorilla at a 2025-12-17 commit) | | Apache-2.0 |
| Online-Mind2Web / WebJudge (ACuRL's judge ancestor) | cloned by another team at `/home/user/swm_ext/Online-Mind2Web` (`1a8db93`) | | MIT |

Local paths: `/home/user/swm_ext/ACuRL`, `/home/user/swm_ext/EarlyExperience` (HEAD), `/home/user/swm_ext/EarlyExperience_f39f970`
(read-only `git archive` of the code commit), `/home/user/swm_ext/tau-bench`, `/home/user/swm_ext/appworld`,
`/home/user/swm_ext/appworld_root` (AppWorld data, 193 MB). Venvs: `venvs/ee_tau`, `venvs/ee_appworld`, `venvs/ee_bfcl`,
`venvs/acurl_light`. Run outputs: `/home/user/swm_ext/runs/`. My driver scripts and small samples: `archaeology/raw/C/`.
Papers: ACuRL arXiv:2602.10356v2 (NeurIPS 2026); Early Experience arXiv:2510.08558v3 (ICML 2026; a copy also ships as
`EarlyExperience/skill/paper.pdf`).

---

## 1. Summary: what is reusable for the SWM learner

1. **EarlyExperience is the useful one, but only in git history.** HEAD contains only docs (a method "skill" for code agents
   plus 10 env READMEs). The working pipeline code (71 Python files, about 24k lines) exists only in commit `f39f970`
   and was removed in `8c6320d`. It is MIT and still public. **[code]**
2. **EE's alternative-action probing harness is a reward-free, weight-free data-collection front end.** At every state on
   an expert trajectory it restores the env, executes K non-expert actions, and records `(s_i, a, s')`. None of the probing
   code touches a model. Training is a separate, out-of-scope step done in LLaMA-Factory. So the harness drops straight into
   a frozen-LLM symbolic world model as its "experience collector". **[code, ran it]**
3. **CPU-runnable adapters, verified here on 4 cores with no GPU and no API:**
   - **tau-bench retail**: in-process Python. State is a dict, restored with `copy.deepcopy`. EE's `iwm_rollout.py` ran
     unchanged: 500 tasks, 1,268 states, 6,340 probes, 5.8 min single-threaded.
   - **AppWorld**: local HTTP server and SQLite per task. State is restored by replaying the prefix.
     - EE's zero-LLM `recon_naive_alts.py` ran unchanged: 190 probes in 92 s on one server.
     - The LLM-free phase 1 of `run_expert_outcomes.py` replayed all 90 train tasks (931 steps, matching EE's count
       exactly) in 59 s.
   - **BFCL v4 multi-turn**: pure-Python sim classes, restored with `deepcopy`. EE's `smoke_env.py` passed. Reusing EE's
     helpers, I produced 6,852 ground-truth plus alternative transitions with structured pre/post state diffs in 1.6 s.
   - **TextCraft, ScienceWorld, TravelPlanner** are CPU-only too, but I did not run them (they need the AgentGym HTTP
     servers, Java 11 or the TravelPlanner DB).
   - **OSWorld (ACuRL)** is not runnable here: it needs Docker+KVM VMs and the README recommends 96 cores / 384 GB. This
     box has no `/dev/kvm`. **[code]**
4. **Neither repo builds an explicit environment map.** **[code]**
   - ACuRL's "environment experience" is a raw list of model-emitted action strings plus screenshots. It is pasted straight
     into the GPT-5 task-generator prompt.
   - EE's transitions are serialized into SFT text and the structure is thrown away.
   - However, EE's intermediate rollout files hold everything a map needs (state id, action, raw outcome, outcome bucket).
     The tau-bench and BFCL loops get structured DB/state deltas from about 20 extra lines (demonstrated, §3.9).
5. **ACuRL contributes ideas and prompts, not reusable code.** **[code]**
   - Free-exploration and read-only "context review" instructions.
   - An SR-threshold curriculum prompt: SR above 70% means a harder new task, 30–70% a lateral variant, below 30% a
     scaffolded prerequisite.
   - Per-task capability evaluation over m rollouts.
   - CUAJudge, a three-stage LLM judge derived from WebJudge.

   The orchestration is welded to verl/vLLM/Ray. **It has no licence, so its original code cannot legally be copied
   without permission.** Re-implement from the paper instead.
6. **Process knowledge worth adopting verbatim** comes from EE `skill/*.md`, MIT. **[code/docs]**
   - Enumerate admissible actions instead of asking an LLM where possible.
   - Propose K alternatives in one LLM call.
   - Rebalance error-dominated transition sets (AppWorld raw probes are 85% env-meaningful but error-heavy; random no-arg
     calls are about 89–90% errors).
   - Use K=0 reflection in huge action spaces.
   - Write anticipatory, label-free reflections.
   - Use a doubling detector for long generations.
   - "Look at the data".

---

## 2. ACuRL (Autonomous Curriculum RL for computer-use agents)

### 2.1 Algorithm (paper §3, App. E) **[paper]**
- **Environment Exploration.** The agent M explores target software E "without any constraints". It records
  τ_exp = (o1, a1, …, oi, ai).
- **Context Review.** The agent browses web-crawled user artifacts (slides, docs, emails) read-only, recording τ_ctx.
  Each context yields 32 tasks.
- **Iteration 0.** Generator G (GPT-5) synthesizes atomic tasks from τ_exp + τ_ctx. These are only evaluated, never
  trained on.
- **Iterations n ≥ 1.**
  - Capability evaluation: s_k = mean success over m rollouts per task, judged by CUAJudge.
  - G produces T(n+1) ~ G(·|τ_ctx, τ_exp, T(n), {s_k}): easy → harder/compositional, medium → same skill in a new scenario,
    hard → hierarchical decomposition into prerequisite sub-skills.
  - Then GRPO (multi-turn, trajectory-level advantage) on T(n).
- **CUAJudge** = WebJudge (key points → key-screenshot scoring → outcome) plus two additions: initial-vs-final "state
  difference" analysis, and evidence-grounded per-key-point verification.
- Reported results: 93% agreement with humans; +3–29% in-environment gains; 94% of 144 sampled generated tasks valid.

### 2.2 Entry points **[code]**
| stage | entry | notes |
|---|---|---|
| exploration | `scripts/environment_exploration.sh` | runs `verl.trainer.main_ppo` with `trainer.val_only=True` (L136) → rollouts only, **no weight update**; `+env.enable_cuajudge=false`, `+env.enable_rule_based=true` (L114-115); task pool `data/tasks/task_index/<SW>.environment_exploration.json` (L55); `max_steps=50`, `group_size=8`, `task_copy_times 2` |
| context review | `scripts/context_review.sh` | same, `val_only=True` (L138), `max_steps=20`, pool `<SW>.context_review.json` |
| curriculum loop | `scripts/ACuRL/run.sh` | for iter in 0..3 (L121-439): generate tasks (L133-169) → parquet (L174-188) → train if iter>0 (L203-328) → eval with `val_only=true`, `is_sample_mode=true`, `enable_rule_based=false` (L349-424) → `calculate_performance.py` (L429-435) |
| task generator | `curriculum_task_generation/curriculum_task_generator.py` | `SpecificTaskGenerator` (L12), `process_all_tasks` (L794), `main` (L933) |
| capability eval aggregation | `curriculum_task_generation/calculate_performance.py` | `load_rollout_scores` (L27-51), `write_detailed_json` (L54-84) |
| env server (AWS) | `deploy_env_on_aws/server.py` | FastAPI `/launch` `/stop` `/stop_all` `/list_all` over Docker image `happysixd/osworld-docker` (L31, L281-565) |

### 2.3 Loop trace (exploration data path) **[code]**
1. `OSWorldEnvironmentManager.reset/step` (`agent_system/environments/env_manager.py` L24, L109-237) wraps
   `OSWorldMultiProcessEnv`, a Ray-actor-vectorized `DesktopEnv` (`env_package/OSWorld/envs.py` L32-237 worker, L241-456
   vector env).
   - Text actions are projected to pyautogui code.
   - `step` returns `raw_actions`, `parsed_actions` and screenshots (L172-181).
2. `TrajectoryCollector.vanilla_multi_turn_loop` (`agent_system/multi_turn_rollout/rollout_loop.py` L579-982) calls
   `actor_rollout_wg.generate_sequences(DataProto)`. That is the verl/vLLM policy, tokenized, so **the policy is not
   swappable for an HTTP LLM without editing this loop**.
3. Persisted per trajectory, under `trajectory/<image_save_dir>/{train|test}/<category>.<task_id>/training_step_<k>/<traj_uid>/`:
   - `0.png`, `step1.png` … `stepN.png` (L665-675, L795-812);
   - `<traj_uid>.json` = `{task_name, task_goal, traj_uid, chat_history, raw_actions, parsed_actions, is_action_valid, infos,
     used_placeholder, success_rate, cuajudge_success_rate, …}` (record built L652-662, saved L951 via `base.save_result`
     `environments/base.py` L306-317).
4. `curriculum_task_generator.generate_tasks_from_context` (L646-792):
   - Loads **the first** `*.json` under the exploration dir (L29-38) and **all** `**/step*.png` naturally sorted by file
     name (L47-56, L76-80).
   - Formats `raw_actions` as "Step i: …" (L88-97).
   - Builds one multimodal message (exploration text + screenshots, context text + screenshots, requirements)
     (L99-134).
   - Calls OpenAI chat completions (L136-152).
   - Parses `{"tasks":[…]}` with ≤3 retries (L711-761).
   - Writes one OSWorld task JSON per task by **cloning the context-review task template** (L546-586).
   - Merges ids into `<SW>.generated_task_<model>.json` (L588-644).
5. `calculate_performance.py` turns rollout JSONs into the feedback file `{"task_performances":[{task_id, accuracy,
   original_task:{task_id, instruction}}]}`.
   - The feedback is rendered as "instruction (Average SR: x%)" filtered by context file name
     (`curriculum_task_generator.py` L189-217).

### 2.4 Prompts **[code]** (paths + excerpts)
- Exploration instruction: `data/tasks/examples/libreoffice_impress/environment_exploration.json` L4. It begins:
  > "You are now free to explore this software environment as thoroughly as possible … discover and interact with the most
  > commonly used and essential features … Never output done or finished!"
- Context review: `data/tasks/examples/libreoffice_impress/context_review/*.json` "instruction". It begins:
  > "actively and read-only explore the application to understand the full user context … Do not modify, create, delete,
  > send, save …"
- Iteration-0 generator (`curriculum_task_generator.py` L225-325): "generate exactly {N} realistic, high-value … atomic tasks".
  Its rules:
  - Anchor in the initial state.
  - Leverage exploration evidence.
  - Anti-ambiguity: no "for example", "any", "A or B".
  - High-level intent, not "click the File menu".
  - Diverse coverage across functional intents, UI regions, object types and personas.
- Iteration ≥1 generator (L343-511):
  - Feedback rules (L425-475): **"If SR > 70% … significantly more challenging … Strict Non-Similarity"**; "30% ≤ SR ≤ 70%
    … different task of similar overall difficulty"; **"If SR < 30% … scaffolded prerequisite task … isolate one essential
    underlying capability"**.
  - Output per task: `{original_task_description, reasoning, new_task_description}`.
- CUAJudge (`agent_system/reward_manager/cuajudge.py`): key-point system prompt L8-21, key-screenshot 1–5 scoring L23-46,
  outcome prompt L48-100. The outcome prompt has "Compare the initial screenshot(s) with the final screenshot side-by-side"
  (L60) and a strict "no unrelated edits" rule. Its lineage: `Online-Mind2Web/src/methods/webjudge_general_eval.py` has the
  same function names and identical key-point wording. **[code]**
- Agent action spaces: `agent_system/environments/prompts/ui_tars.py` (Bytedance, Apache-2.0 header) and `qwen3vl.py`. Both
  are screenshot+coordinate actions (`click/drag/hotkey/type/scroll/wait/finished`).

### 2.5 Data representations / storage **[code]**
- Task = OSWorld task JSON:
  - Context fields: `id, snapshot, instruction, source, config[download/open…], related_apps`.
  - Evaluator fields: `evaluator{postconfig, func, expected, result}`.
  - Generated-task extras: `original_task, reasoning`.
- Task pool = `{"tasks": ["<software>.<task_id>", …]}`.
- Trajectory record = per-traj JSON plus PNG per step (§2.3). There is **no structured state, no a11y tree saved, no
  transition table**.
- Feedback = `performance_detailed.json` (sample from my offline run: `archaeology/raw/C/sample_acurl_performance_detailed.json`,
  synthetic scores).
- HF `osunlp/ACuRL` (license "other") holds only the generated task texts. Two parquets, 4,608 tasks per base agent
  (6 envs × 3 iterations × 256). It has **no exploration trajectories and no feedback files**.

### 2.6 Persistence and learning mechanism **[code]**
- All learning is weight learning: GRPO in verl (`verl/trainer/main_ppo.py`), checkpoints under
  `checkpoints/ACuRL/<model>/<run>/iter_<n>/global_step_*`.
- Non-parametric state carried between iterations is limited to task JSON files, task indices and
  `performance_detailed.json`.
- The "experience" (τ_exp, τ_ctx) is never summarized or structured. The same raw screenshots and actions are re-sent to
  GPT-5 at every iteration (`run.sh` L158-169 passes the same `env_exploration_traj_dir`).

### 2.7 Environment and evaluator interfaces **[code]**
- `OSWorldWorker` (Ray actor):
  - `step(action:str)` returns `(obs{screenshot,…}, reward, terminated, info{won, task_score, …})`.
  - On termination it runs the rule-based `DesktopEnv.evaluate()` or sets a CUAJudge placeholder (L112-200).
  - Other methods: `reset() -> (obs, info)` (L203-206), `set_uid`, `restart_worker`.
- `DesktopEnv` (vendored OSWorld) supports `observation_type` screenshot / a11y_tree / som (`envs.py` L91). ACuRL uses
  screenshots only.
- The Docker provider talks to `api_base_url` and `api_token` from `data/config_examples/environment_config.json`. The
  file ships a hard-coded UUID token; I did not use it.
- Environments covered: OSWorld apps (Impress, Calc, Writer, Thunderbird, Chrome, GIMP, VLC, VS Code, OS, multi_apps),
  OfficeWorld (`ow-docx/pptx/xlsx`), ScienceBoard (Celestia, KAlgebra, ChimeraX, GrassGIS, Lean, TeXstudio). The paper
  trains on Impress, Writer, Calc, Thunderbird, Celestia and KAlgebra.

### 2.8 What is independently reusable (with licence caveat)
| piece | location | reusability |
|---|---|---|
| curriculum generator logic (SR-band → harder / lateral / scaffolded prerequisite) | `curriculum_task_generator.py` L336-519 | stand-alone (deps: `openai`, `PIL`); ran offline with a stubbed client. **No licence → re-implement, don't copy.** |
| capability evaluation aggregation | `calculate_performance.py` | trivial, stand-alone |
| exploration and context-review instructions | task JSONs above | prompt text; easy to paraphrase |
| CUAJudge | `reward_manager/cuajudge.py` | stand-alone async judge (`openai`, `backoff`, `PIL`); needs a **vision** model. For our purposes prefer upstream WebJudge (Online-Mind2Web, MIT) and add the two CUAJudge modifications. |
| action parsers (UI-TARS / Qwen3-VL → pyautogui) | `env_package/OSWorld/ui_tars_action_parser.py`, `qwen3vl_action_parser.py` | load cleanly by file path; Apache-derived (UI-TARS) |
| OSWorld env server / Docker orchestration | `deploy_env_on_aws/server.py`, vendored `desktop_env/` | only with KVM hosts; use upstream OSWorld (Apache-2.0) instead |

### 2.9 What I ran **[code]**
- `venvs/acurl_light` (Python 3.11: `openai pillow numpy backoff`). Both `curriculum_task_generation` modules import.
  `agent_system.*` packages need `torch`/`ray`/`verl`; I did not install those.
- **Offline curriculum loop** (`archaeology/raw/C/acurl_offline_curriculum.py`, outputs `/home/user/swm_ext/runs/acurl_offline/`).
  It feeds a fake exploration trajectory and the 8 shipped Impress contexts through iteration-0 generation, synthetic m=4
  rollout results, `calculate_performance`, then iteration-1 generation, with `_call_openai_api` stubbed:
  - 16 prompts captured (6 images each);
  - 32 iteration-0 and 32 iteration-1 task JSONs written;
  - the feedback file round-trips correctly.
- I accidentally modified committed `.pyc` files in the clone (the repo commits 221 `.pyc` files) and restored them with
  `git checkout`/`git clean`. The clone is clean.

### 2.10 Defects and pitfalls found in code
- In the iteration ≥1 prompt, the "Diversity Requirements" block is built (L368-378) but **never inserted** into the
  template (L380-511 contains `{feedback_section}` only). So the existing-task diversity list only reaches the iteration-0
  prompt. **[code; confirmed in captured prompts]**
- Exploration screenshots vs actions can misalign. Actions come from `json_files[0]` (one trajectory, arbitrary glob order,
  L29-34), while screenshots come from **every** `**/step*.png` under the dir, sorted by bare filename (L47-56). With
  several exploration rollouts in the directory (default `group_size=8 × task_copy_times=2`), screenshots from different
  rollouts interleave. **[code; consequence inferred]**
- Generated tasks inherit the context template's rule-based `evaluator` (e.g. `compare_pptx_files` against the unmodified
  context file, L567). Rule-based scores for generated tasks are therefore meaningless. Training relies on CUAJudge, and
  the eval stage sets `enable_rule_based=false` (`run.sh` L398). **[code]**
- The README says to "remove Ray-related code" for single-node runs, but `OSWorldMultiProcessEnv` calls
  `ray.init(address="auto")` unconditionally (`envs.py` L256-257). **[code]**

### 2.11 Missing deps, datasets and infrastructure
- GPU training stack: torch 2.8, vLLM 0.11, flash-attn, Ray 2.50, ≥2 GPUs even for exploration.
- OSWorld qcow2 images (HF `xuetianci99/ACuRL_files`), Docker+KVM.
- OpenAI keys: GPT-5 generator, gpt-5-mini judge.
- Context artifacts were mostly not released ("copyright and privacy"); only Impress examples ship.

---

## 3. EarlyExperience (Implicit World Modeling + Self-Reflection)

### 3.1 Release structure **[code]**
- **HEAD (`3810f05`)** has 19 files:
  - `skill/` (SKILL.md, METHOD.md, method_recap.md, pitfalls.md, NOTES_TEMPLATE.md, paper.pdf);
  - `envs/<env>/README.md` for 10 envs.
  - No code.
- **`f39f970`** has 130 files:
  - `envs/{appworld (20 scripts), bfcl_v4 (12), scienceworld (11), tau-bench (8), textcraft (7), travelplanner (12)}/scripts/*.py`;
  - per-env `NOTES.md` decision logs (18–44 KB each, very detailed);
  - `docs/TRAINING_YAMLS/*` (LLaMA-Factory configs);
  - `envs/searchqa/evaluation_*.py`.
  - ALFWorld, WebShop and WebArena never had code in this repo.
- Scripts hard-code the authors' paths (`/mnt/data/xiangchao/...`, `/home/ulss/miniconda3/envs/appworld/bin/appworld`) and
  `envs/<env>/data/...` relative paths. They run from a workspace root once these are overridden. **[code]**
- HF `osunlp/early-experience` (MIT) ships only the final SFT JSONL files: expert / iwm / reflection for alfworld,
  appworld, bfcl, scienceworld, textcraft, travelplanner, webshop, and iwm/reflection only for webarena.
  - **It has no tau-bench data and no raw rollouts or probe files.**
  - The AppWorld files are small (iwm 31 MB / 10,067 rows; expert 931; reflection 931). I downloaded them to
    `/home/user/swm_ext/data/early-experience/appworld/`. **[code]**

### 3.2 Algorithm **[paper §4, code]**
- D_expert = {(s_i, a_i)}. At each expert state, sample K alternatives a_i^j (from the policy, or another LLM, or
  enumeration). Execute each on a restored copy of s_i to get s_i^j. This gives D_rollout = {(s_i, a_i^j, s_i^j)}.
- **IWM:** next-token loss on s' given (s, a), using expert plus alternative transitions; then stage 2 imitation.
- **SR:** an LLM writes a chain of thought c contrasting the expert action with alternatives using their observed
  outcomes; train on (s → c ∘ a_i).
- No reward is used anywhere. The paper says the generator should be the policy itself. The release used DeepSeek V4 Flash
  (proposer/summarizer) and V4 Pro (reflections). **[code: NOTES + scripts]**

### 3.3 Environment adapters shipped **[code]**
| env | upstream | code in `f39f970` | state restore | alternative source | runs on CPU? | LLM needed for |
|---|---|---|---|---|---|---|
| **tau-bench retail** | sierra-research/tau-bench @59a200c | yes (8 scripts) | `copy.deepcopy(data)` (`iwm_rollout.py` L107-116) | DeepSeek proposer, K=5, expert's tool forbidden (`propose_alternatives.py` L46-143); fallback random tool, empty args (L173-183) | **yes, verified** | expert trajectories (tau-bench `run.py` with user-sim LLM: 500×4 rollouts), proposer, reflections |
| **AppWorld** | StonyBrookNLP/appworld (+ verl-agent wrapper in `_legacy/`) | yes (20 scripts) | fresh env + replay of the expert prefix (`run_probe_full.py` L85-100); one worker per server (global `world`, NOTES L12) | full endpoint pool of required apps + supervisor + api_docs (~100/state), args filled by DeepSeek in batches of 10 (`run_proposer_full.py` L50-61, L173-179, L214-287) | **yes, verified** (expert replay + naive recon) | arg filling, outcome summarizer, reflections |
| **BFCL v4 multi-turn** | gorilla `bfcl_eval` | yes (12 scripts) | `deepcopy` of sim instances (`smoke_iwm.py` L128-138, L429) | K=10 method names sampled structurally; one LLM call fills args | **yes, verified** | arg filling; expert from the published Opus-4.5 BFCL result log (HuanzhiMao/BFCL-Result) |
| **TextCraft** | AgentGym `agentenv-textcraft` HTTP | yes (7) | `/reset` + replay prefix | **client-side admissible enumeration, no LLM** (`admissible.py` L70-161); K=5 uniform | yes (not run) | reflections only |
| **ScienceWorld** | AgentGym fork `UlyssesXC/AgentGym@scienceworld-ee` (adds `/admissible_actions`), scienceworld 1.1.3/1.2.3, Java 11 | yes (11) | `env.load` + replay prefix | `getValidActionObjectCombinations()` (`rollout_iwm.py` L106-108); K=3 uniform | yes (not run) | reflections (alts for SR refilled from admissible) |
| **TravelPlanner** | OSU-NLP-Group/TravelPlanner + HF `osunlp/TravelPlanner` | yes (12) | pure-function slot state machine (`replay_expert.py`), `fast_step` on paper gym (`rollout_iwm_paper.py`) | constraint-stratified enumeration (budget/cuisine/min-nights/city/mode) | yes (not run; needs DB) | reflections |
| ALFWorld, WebShop | verl-agent | **no** (README/NOTES only) | — | admissible commands / state-appropriate clicks | ALFWorld yes; WebShop needs search index | — |
| SearchQA | Search-R1 | eval scripts only | — | — | no (≈50 GB FAISS index) | — |
| WebArena | web-arena-x + BrowserGym | **no**; data only (ADP-sourced experts) | — | — | no (Docker sites) | — |
| OSWorld | — | not in EE | — | — | — | — |

**The tau-bench and AppWorld questions directly:**
- **tau-bench:** the HEAD README says "Coming soon", but `f39f970` ships a complete pipeline:
  `build_d_expert.py`, `propose_alternatives.py`, `iwm_rollout.py`, `propose_reflections.py`, `rerun_reflections.py` and
  `build_{expert,iwm,reflection}_sft.py`.
  - Retail domain only.
  - Needs the `tau_bench` package (pip install -e; deps openai/litellm/anthropic/mistral/google-generativeai), Python 3.10+.
  - Needs expert trajectories. EE generated them with DeepSeek V4 Flash as agent and user simulator: 2,000 rollouts,
    458 kept, 5,249 states. None of these are released.
- **AppWorld:** a complete pipeline, CPU-only.
  - Needs the `appworld` pip package, `appworld install`, `appworld download data` (193 MB) and `APPWORLD_ROOT`.
  - Run servers with `appworld serve environment --port P --root $APPWORLD_ROOT`, one probe at a time per server.
  - EE's NOTES measure about 685 MB RAM per server under varied load.
  - Expert data is free: the SDK ships ground-truth `compiled_solution_code`.

### 3.4 Pipeline traces (entry points and record formats) **[code]**

**tau-bench** (`envs/tau-bench/scripts/`):
1. `run.py` (tau-bench native) → `expert_rollouts_raw.jsonl` (`EnvRunResult`: `{task_id, trial, reward, info, traj}`).
2. `build_d_expert.py` → `D_expert.jsonl` (one reward=1 trajectory per task).
3. `propose_alternatives.py` → `alternatives.jsonl` `{task_id, trial, obs_idx, expert_kind, forbidden_tool, llm_raw,
   parse_ok, refills_needed, alts:[{name, arguments, source}], usage}`.
4. `iwm_rollout.py` → `iwm_rollout.jsonl` `{task_id, trial, obs_idx, expert_kind, expert:{action, next_obs},
   alts:[{action, next_obs, source}]}`. The core is `invoke()` (L38-45), which mirrors `Env.step`'s tool branch, plus the
   replay and snapshot loop (L87-141).
5. `propose_reflections.py`:
   - `outcome_class()` maps to ok / not_found / arg_error / business_rule (L55-67).
   - `greedy_pick()` chooses 3 of 5 alternatives, maximizing coverage of (outcome class, tool family) and anchoring on one
     "ok" (L74-118).
   - System prompt at L164-202.
6. `build_iwm_sft.py` → single-turn `{messages:[system=IWM_SYSTEM (L44-52), user=history+"=== Next action being taken
   ===\n<tool_call>…</tool_call>", assistant=raw next_obs], tools:[16 schemas], metadata}`.

**AppWorld** (`envs/appworld/scripts/`):
1. `run_expert_outcomes.py`:
   - `parse_blocks()` splits the ground-truth `solution()` into top-level statements (L56-67).
   - `capture_outcome_stmt()` turns `x = …` into "run, then `print(x)`" and wraps bare expressions in `print` (L70-99).
   - `replay_trajectory()` (L147-174).
   - LLM summarizer, `SUMMARIZER_SYSTEM` (L178-193).
   - Output `expert_outcomes.jsonl` `{task_id, step, expert_code, outcome_raw, outcome_summary}`.
2. `run_proposer_full.py`:
   - `static_scope()` builds an AST scope of prior steps (L142-170).
   - `build_pool()` covers all endpoints of the required apps plus supervisor and api_docs (L173-179).
   - Batched argument filling (L214-287).
   - Output `proposer_full.jsonl` `{task_id, step_idx, n_pool, n_returned, scope, calls:[{endpoint, call, asked_app,
     asked_endpoint}], usage, errors}`.
3. `run_probe_full.py`:
   - `probe_one()` replays the prefix, then runs `print((call))` (L85-100).
   - `classify()` → `noop_success | data_json_list | data_json_dict | data_text | http_<code> | py_typeerror | py_nameerror
     | py_syntaxerror | py_other | probe_crash | empty` (L55-71).
   - Output `probe_full.jsonl` `{task_id, step, app, endpoint, call, response, response_len, error, bucket}`.
   - EE's full run: 84,863 probes, 99.96% clean, 85.08% env-meaningful.
4. `run_summary_full.py` turns each probe response into one factual sentence.
5. `build_sft.py` builds expert / reflection (`<think>…</think><code>…</code>`) / `iwm_sft_full` / `iwm_sft_balanced`
   (per state: 7 data + 2 http + 1 py + expert, L177-195). It uses `WM_SYSTEM` (L37-46) and the shared state
   serialization `build_state_user` / `build_iwm_user` (L60-78).

**BFCL** (`envs/bfcl_v4/scripts/smoke_iwm.py`):
- `instantiate_case` (L128-138) builds sim-class instances from `initial_config`.
- `snapshot_instances` (L175-182) gives structured state: `vars()` of each instance; for the file system, a JSON tree
  plus cwd.
- `eval_call` (L198-227) runs a sandboxed `eval` of a Python-syntax call against the instance methods, with a builtins
  blacklist.

### 3.5 Prompts (excerpts) **[code]**
- IWM system prompt, AppWorld (`build_sft.py` L37-46):
  > "You are a WORLD MODEL for an AppWorld REPL environment … Predict, in ONE concise sentence, what the environment will
  > return when that snippet runs … Do NOT judge whether the snippet is a good choice."
- Outcome summarizer (`run_expert_outcomes.py` L178-193, shared with `run_summary_full.py`):
  > "output ONE sentence that states FACTUALLY what the tool did or what data it returned … DO NOT mention any user, any
  > task, any goal … Preserve specific identifiers/values".
- tau-bench proposer (`propose_alternatives.py` L46-90, L122-143): the WIKI plus the tool menu in the system prompt, then
  "!!! FORBIDDEN TOOL: `X` !!! … explore different tool FAMILIES". The output is strict JSON with 5 candidates.
- Reflection, tau-bench (`propose_reflections.py` L164-202): a first-person monologue of 200–400 words with a list of
  **banned vocabulary** (expert, chosen action, gold, ground truth…) and **no numbered alternative labels**. It must
  converge on the taken action and stay inside the provided information.
- Paper template: `skill/METHOD.md` (= paper App. B.1).

### 3.6 Persistence and learning mechanism **[code]**
- Learning is offline SFT in LLaMA-Factory (`docs/TRAINING_YAMLS/*`): IWM stage 1, then imitation in stage 2, or SR mixed
  with expert data.
- Everything before that is append-only, resumable JSONL with a (task, step[, endpoint]) key (`load_done_keys` in the
  AppWorld and proposer scripts).
- No online loop, no memory, no retrieval at inference.

### 3.7 Process knowledge in `skill/` (HEAD, MIT) **[docs]**
Hard rules that transfer directly to a frozen-LLM SWM:
- Run the env end-to-end before writing any pipeline.
- Smoke before scaling.
- No filters without quantified evidence.
- **Enumerate admissible actions; use an LLM only for free-form arguments, judged per step.**
- **Ask for K candidates in a single LLM call, then canonicalize and deduplicate.**
- **Rebalance IWM sets dominated by error transitions** (the full-coverage AppWorld IWM set trained worse than the
  balanced one).
- **Use K=0 SR in open action spaces.**
- Write anticipatory, label-free reflections.
- Probe for `save_state` / `deepcopy` before budgeting an O(K·N²) replay.
- Read samples, don't trust regex scans.

### 3.8 Licence
- EE code and docs: MIT. HF data: MIT.
- AppWorld-derived EE SFT data is posted in plaintext. That appears to conflict with AppWorld's "redistribute derivatives
  encrypted" clause. **[inferred]**
- **Implication for us:** do not commit AppWorld-derived transition logs or world-model snapshots to a public repo in
  plaintext. I did not copy any AppWorld outputs into `archaeology/raw/C/`.

### 3.9 What I ran (no GPU, no API) **[code]**

**1. tau-bench (`venvs/ee_tau`, tau-bench @59a200c, the EE pin).**
- `make_tau_dexpert.py` builds a no-LLM `D_expert` from tau-bench's ground-truth `Task.actions`. These are write actions
  only: modify/cancel/exchange/return over 6 tools. It also builds a no-LLM alternative pool: other tools with arguments
  borrowed from ground-truth calls of other tasks, else empty arguments, mirroring EE's `fallback_random`.
- Then I ran **EE's `iwm_rollout.py` unchanged**:
  - 500 trajectories, 1,268 states, 6,340 probes, 3,488 errors (55%), 0 unknown, **345 s single-thread**. Time is
    dominated by `deepcopy` of the full DB.
  - With borrowed arguments: 2,367 ok / 171 errors. With empty arguments: 485 ok / 3,317 errors.
- Then I ran **EE's `build_iwm_sft.py` unchanged**: 7,608 records, 111 MB.
- Minor cosmetic bug: it reports all non-`llm` alternatives as `fallback_random`.
- **Environment-map demo** (`tau_transition_records.py`) reuses EE's `invoke` and replay logic. In 25 trajectories it
  emitted 341 records `{task_id, step, kind, tool, args, outcome, obs_head, db_delta:{table:{record_id:{field_changes}}}}`.
  Sample in `raw/C/sample_tau_transitions.jsonl`.
- **Finding:** `cancel_pending_order` on *another customer's* order succeeds. **The environment enforces mechanics, not the
  WIKI policy** (identity checks and confirmation). So policy and business knowledge cannot be learned from transitions
  alone. They must come from the WIKI and outcome judgments.

**2. AppWorld (`venvs/ee_appworld`, PyPI `appworld 0.1.3.post1`, data downloaded).**
- One `appworld serve environment` on :7050.
- **EE's `recon_naive_alts.py` unchanged** (zero LLM): 3 tasks (1/2/3 apps; 10+9+19 = 38 steps), 190 naive no-argument probes
  plus scope probes in **92 s**.
  - Buckets: 89.5% `py_other_error` (genuine 401/422 responses), 10.0% `data_json`.
  - This matches EE's recorded "~89% pure errors" baseline.
- **Phase 1 of `run_expert_outcomes.py`** (`appworld_expert_phase1.py`; DeepSeek key forced to a dummy value,
  summarizer never called): all 90 train tasks, **931 expert steps in 59 s**, 59 distinct endpoints, 0 errors.
  - Buckets: 377 data_json_dict / 235 data_text / 192 data_json_list / 127 noop.
  - Output stays outside the repo (`/home/user/swm_ext/runs/ee_appworld/`).
- AppWorld ships an affordance inventory out of the box: `data/api_docs/standard/*.json`, **457 endpoints over 11 apps**,
  each with path, method, description, typed parameters (required, default, constraints) and `response_schemas`.

**3. BFCL (`venvs/ee_bfcl`, `bfcl-eval==2026.3.23 --no-deps` + numpy/pydantic/mpmath/openai).**
- **EE's `smoke_env.py` unchanged** → Overall PASS: ground-truth end-to-end on `multi_turn_base_0`, and deepcopy
  isolation across 8 sim classes (MathAPI partial; for TwitterAPI, TicketAPI and TradingBot the test mutation did not take effect, so isolation was not fully verified).
- `bfcl_gt_probe.py` reuses `instantiate_case` / `snapshot_instances` / `eval_call`: 200 cases, **6,852 transitions in
  1.6 s**. Each record has `{case, turn, step, kind, call, result, error, state_changed:{class:[attrs]}}`.
  - Expert: 620 mutating / 522 read-only.
  - Alternatives: 891 ok+mutating, 2,217 ok+read-only, 2,602 error.
  - Sample in `raw/C/sample_bfcl_transitions.jsonl`.

Not run: TextCraft, ScienceWorld, TravelPlanner (time; they need AgentGym servers, Java and the DB). Proposer, summarizer
and reflection scripts were not run because they make LLM calls (EE's own reported costs: AppWorld proposer $2.64 for
84,819 filled calls; expert-outcome summaries about $0.10; tau-bench SR 5,249 V4-Pro calls).

### 3.10 Missing pieces
- No released tau-bench expert rollouts.
- No raw `proposer_full.jsonl` / `probe_full.jsonl` for AppWorld (only the final SFT files).
- BFCL expert data must be fetched from the HuanzhiMao/BFCL-Result repo.
- ScienceWorld needs the authors' AgentGym fork.
- Hard-coded paths throughout.

---

## 4. Related OSU-NLP / dependency code (brief)
- **WebJudge** (`Online-Mind2Web/src/methods/webjudge_general_eval.py`, MIT) is CUAJudge's parent, with identical
  key-point prompt text and function names. **[code]** Prefer it as the licensed base for an LLM outcome judge.
- **WebDreamer** (Gu et al. 2025, cloned at `/home/user/swm_ext/WebDreamer`, **no LICENSE file**) is cited by EE as the
  inspiration for IWM ("LLM as world model of the internet"). It is the closest OSU-NLP precedent for an inference-time
  LLM world model; another team appears to own it.
- **verl-agent** (Apache-2.0) supplies EE's ALFWorld, WebShop and AppWorld gym wrappers (`_legacy/envs.py`: Ray
  `AppWorldWorker` with `reset(task_id)` / `step(action)` over port-pinned servers) and is ACuRL's base.
- **TravelPlanner** (OSU-NLP) is an EE env; its evaluator holds all constraint semantics.

---

## 5. Answers to the key questions

**Q1. Can the exploration and experience-collection infrastructure be reused without any RL or weight updates?**
- **EE: yes, directly.** **[code, ran it]** Expert replay, alternative probing, outcome bucketing and summarization never
  touch model weights. Only the final SFT step trains. For a frozen-LLM SWM:
  - keep `invoke`/replay/deepcopy probing and the outcome taxonomies;
  - replace the SFT builders with writers into the symbolic store;
  - use the frozen LLM as proposer, argument filler and summarizer (as EE already does with DeepSeek).
- **ACuRL: the stages are rollout-only, but the code is not reusable as-is.** **[code]** Exploration and context review
  are `val_only=True`, so there are no updates. But the policy call sits inside verl's tokenized `generate_sequences`, Ray
  and vLLM are mandatory, and there is no licence. Reuse the protocol (free exploration, read-only context review, per-task
  SR from m rollouts, SR-banded generator, CUAJudge) and re-implement around an API LLM and upstream OSWorld.

**Q2. Does anything approximate an environment map?**
- **No explicit map, affordance inventory or transition graph in either repo.** **[code]**
- The closest artifacts:
  - EE AppWorld `probe_full.jsonl`: per expert state, every endpoint of the relevant apps called once, with
    `{task_id, step, app, endpoint, call, response, bucket}`. This is effectively a state-conditioned affordance ×
    consequence table.
  - EE tau-bench `iwm_rollout.jsonl`: `{expert:{action,next_obs}, alts:[{action,next_obs,source}]}`.
  - EE BFCL rollouts carry post-state snapshots (`vars()` of the sim instances).
  - ACuRL: `{raw_actions[], parsed_actions[], screenshots}` per trajectory only.
- States are keyed by (task, step) on an expert trajectory, not by a canonical state abstraction. Nothing merges
  transitions across tasks into reusable rules. That merge (e.g. "`cancel_pending_order` on status≠pending → Error;
  on pending → status:=cancelled, refund to payment_history") is exactly the part our SWM must add. **[inferred]**

**Q3. Which adapters are self-contained and CPU-runnable? Does EE ship AppWorld and tau-bench?**
- Verified on this machine: **tau-bench retail** (pure Python), **AppWorld** (local server, about 0.7 GB per worker) and
  **BFCL multi-turn** (pure Python).
- CPU but not run: TextCraft, ScienceWorld (Java 11), TravelPlanner.
- Not feasible here: OSWorld (KVM), WebArena (Docker sites), SearchQA (50 GB index), WebShop (search index).
- EE ships both an AppWorld adapter and a tau-bench adapter, but **only in commit `f39f970`**. HEAD's tau-bench README
  says "coming soon". Requirements are as in §3.3.

**Q4. Licences.** See §0.
- EE: MIT (code and data). tau-bench: MIT. BFCL: Apache-2.0. AppWorld: Apache-2.0 with the encrypted-redistribution
  clause. WebJudge: MIT.
- **ACuRL: no licence.** Treat its original code as not reusable without permission.
- WebDreamer: no LICENSE file.

---

## 6. Recommendations for our SWM architecture

**Verified**
1. Use **tau-bench retail** and **BFCL multi-turn** as the first CPU test beds for environment-map learning. Both restore
   state with `deepcopy`, run thousands of probes per minute or faster, and expose structured state, so transition
   records can carry exact state deltas. Reuse EE `iwm_rollout.invoke` and `smoke_iwm.instantiate_case` /
   `snapshot_instances` / `eval_call`. My wrappers in `raw/C/` show the pattern.
2. Use **AppWorld** for the code-action and API-discovery setting:
   - seed the affordance inventory from `api_docs/standard` (457 endpoints with typed parameters and response schemas);
   - get free ground-truth expert transitions from `GroundTruth.compiled_solution_code`, split by EE `parse_blocks` and
     `capture_outcome_stmt`;
   - restore state by prefix replay, one worker per server.
3. Adopt EE's **outcome taxonomies** as the transition-outcome vocabulary of the map:
   - AppWorld `classify()`: http_<code>, py_*, data_*, noop;
   - tau-bench `outcome_class()`: ok, not_found, arg_error, business_rule.
4. Do not expect transitions to reveal business policy. In tau-bench, mechanically permitted actions can violate the WIKI
   (another user's order was cancelled successfully). Policy and business knowledge need a separate channel: WIKI parsing
   plus judge feedback.
5. Adopt EE's data-quality rules for any LLM-written world-model content: one-call K proposals, rebalance error-dominated
   transitions, anti-leak / anticipatory wording, doubling detection, human-style read-through of samples.

**Strongly supported**
6. Build the SWM's exploration front end as EE-style **branching at visited states**: probe K alternatives at each
   state of an executed trajectory. Prefer enumeration from the affordance inventory over LLM proposals. Fill arguments
   from in-scope variables, as EE's `static_scope` plus batched argument filling does. EE shows that naive no-argument
   calls are about 90% uninformative errors, while scope-aware argument filling reaches 85% env-meaningful.
7. Add a **capability-gap curriculum** à la ACuRL, but symbolic:
   - per-task (or per-skill) success over m attempts, judged by a WebJudge-style evaluator;
   - SR bands (>70% / 30–70% / <30%) choose between a compositional harder task, a lateral variant and a scaffolded
     prerequisite skill.
   - Re-implement from the paper and prompts (no licence).

   Unlike ACuRL, condition the generator on the *compressed* map (affordances and known transition rules), not raw
   screenshots and action strings.

**Inferred**
8. ACuRL's exploration is undirected and its experience is never compressed. That leaves room for an SWM to beat it on
   cost: re-sending ≤50 screenshots to GPT-5 every iteration is the expensive part.
9. For a desktop (OSWorld-class) environment, use OSWorld's a11y-tree observation (supported by the vendored
   `DesktopEnv`, unused by ACuRL) to obtain symbolic states. It needs a KVM host; not possible on this box.

---

## 7. Reproduction (CPU, no API)
```bash
# tau-bench (EE pin 59a200c)
uv venv /home/user/swm_ext/venvs/ee_tau --python 3.11 && VIRTUAL_ENV=... uv pip install -e /home/user/swm_ext/tau-bench openai
python raw/C/make_tau_dexpert.py <workdir> 500
python EarlyExperience_f39f970/envs/tau-bench/scripts/iwm_rollout.py --d-expert D_expert.jsonl --alts alternatives.jsonl --out iwm_rollout.jsonl
python EarlyExperience_f39f970/envs/tau-bench/scripts/build_iwm_sft.py --d-expert D_expert.jsonl --iwm iwm_rollout.jsonl --out iwm_sft.jsonl
python raw/C/tau_transition_records.py D_expert.jsonl alternatives.jsonl transitions.jsonl 25
# AppWorld
uv venv .../ee_appworld --python 3.12 && uv pip install appworld openai
APPWORLD_ROOT=/home/user/swm_ext/appworld_root appworld install && appworld download data --root $APPWORLD_ROOT
appworld serve environment --port 7050 --root $APPWORLD_ROOT --no-show-usage &
python runs/ee_appworld/scripts/recon_naive_alts.py            # unchanged EE script (copied out of the snapshot)
python raw/C/appworld_expert_phase1.py 7050 expert_outcomes_raw.jsonl 90
# BFCL
uv pip install --no-deps bfcl-eval && uv pip install numpy==1.26.4 pydantic python-dotenv mpmath==1.3.0 openai
# symlink site-packages/bfcl_eval to runs/ee_bfcl/envs/bfcl_v4/gorilla/berkeley-function-call-leaderboard/bfcl_eval
python runs/ee_bfcl/envs/bfcl_v4/scripts/smoke_env.py && python raw/C/bfcl_gt_probe.py out.jsonl 5
# ACuRL offline curriculum (stubbed LLM); run from the ACuRL root with PYTHONDONTWRITEBYTECODE=1
python raw/C/acurl_offline_curriculum.py /home/user/swm_ext/runs/acurl_offline
```
