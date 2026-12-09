# Team L: research-lineage enumeration (OSU-NLP-Group and associated authors)

Date: 2026-12-09. Scope: public repositories only. No LLM API spend ($0.00). Nothing was executed except git,
HTTP metadata fetches and text search (see "What was run" below).

Raw material (all under `/home/user/agentrs/swm/archaeology/raw/L/`):

| file | contents |
|---|---|
| `osu_nlp_group_repos.tsv` | all 72 OSU-NLP-Group repos: name, description, created, pushed, stars, forks, licence, language, fork, archived, default branch, homepage, tags, size |
| `osu_nlp_group_repos_classified.tsv` | same 72 repos with theme tags and a 0-3 SWM-relevance score |
| `ecosystems_OSU-NLP-Group_repos.json` | raw ecosyste.ms API dump the TSV was built from |
| `ls-remote/<repo>.txt` | `git ls-remote` of every org repo (branches, tags, PR heads) |
| `forks_branches_prs.txt` | dated refs of SkillWeaver/ACuRL/EarlyExperience/WebDreamer/HippoRAG, forks with commits ahead, EarlyExperience PR #1 diff |
| `associated_repos.tsv` | 25 non-org repos (Infini-AI-Lab, Microsoft, Intuit, personal accounts, forks, adjacent external work) |
| `author_account_scan.txt` | 2025-10 onward activity on the lead authors' personal GitHub accounts |
| `arxiv_2026_author_searches.txt` | 2026 arXiv papers by Yu Su / Huan Sun / Bernal Jiménez Gutiérrez / Boyuan Zheng (API search output) |

---

## 1. Summary: what is reusable for our SWM learner

**Headline (verified):** no OSU-NLP-Group repository created or pushed in Aug-Dec 2026 implements an SWM-like learner
(environment map + business knowledge + programmatic skills with pre/postconditions + online learning). The org's
Aug-Dec 2026 pushes are a looped-transformer pretraining release (ARLoop), README/badge updates (ACuRL, SkillHarm,
UGround, Mind2Web-2), evaluator fixes (TravelPlanner), link fixes (ScienceAgentBench), a paper list, and a HippoRAG MCP
server / Claude Code plugin. NeoCognition has no public GitHub organisation that I could find. The JS bundle of
neocognition.io has no github.com links. The `neocognition` account on GitHub is an unrelated organisation
("Cabinet Chrysippe-R&D", per ecosyste.ms metadata).

**The two closest public analogues of the SWM are outside OSU-NLP-Group. No team is assigned to either one:**

1. **`Infini-AI-Lab/hermit`, method "MetaWorld Model" (MWM)**, Apache-2.0, first commit 2026-09-18, HEAD
   `95164814ff01` (2026-12-03), about 558 stars. It comes from the ServeLearnBench lab (Haizhong Zheng, Beidi Chen). A frozen acting agent consults
   a world-model repository through one `wm(name,args)` tool. The repository holds dated, scoped memory entries
   (`last_confirmed_t`, `scope`, `derived_from`), worked examples, a briefing, an open-questions "docket", and
   **tested programs** (`tools/<name>/{TOOL.md,run.py,test.py}`). After each block of episodes, a coding-agent learner
   (Codex, Claude Code or Pi) reads the evidence store and revises the repository. Admission gates check each revision.
   This is structurally the closest public match to "map + business knowledge + programmatic skills + online learning".
   Its README reports an MWM result on ServeLearnBench retail_l3, the benchmark the SWM blog uses (claim, not verified).
   **Needs a dedicated audit (priority 1).**
2. **`microsoft/CUAWright` (formerly Webwright), `extensions/skill-factory`**, MIT, added 2026-08-03 (PR #62).
   The paper's co-authors include Tianci Xue, Yu Su and Huan Sun. Solved web tasks are distilled into **verified, parameterized,
   model-free Playwright programs**. A correctness gate runs before distillation, a standalone replay gate runs after it,
   and a regression replay runs on every update. Runs of one task template are aligned into a skeleton plus parameters.
   `route` decides between run, adapt and skip. **Needs a dedicated audit (priority 2).** It is the most engineered public
   implementation of "programmatic skills that later tasks reuse with fewer reasoned steps".

Other new lineage items no team covers:
- **AgentCL** (Shu, Jiménez Gutiérrez, Jonnalagedda, Yao, Sun, Su; arXiv 2606.02461) is a continual-learning
  evaluation with *dependent / conventional / independent* task streams. Only the data is public:
  HF `osunlp/AgentCL`, CC-BY-NC-4.0. I found no code for MemProbe.
- **REMem** (`intuit-ai-research/REMem`, Apache-2.0) is an episodic-memory graph. NeoCognition's research page lists it under "Memory".
- **SpeedRunner** ("Programmatic Skill Learning Best Reduces Agent Cost", JHU with Bernal Jiménez Gutiérrez,
  arXiv 2608.11338) is the closest paper to the SWM's cost claim. **I found no code.**

---

## 2. Method and access notes (what worked, what did not)

| Route | Result |
|---|---|
| `api.github.com/orgs/OSU-NLP-Group/repos` (curl via proxy) | **403**: "This GitHub API path is not available: sessions are bound to their configured repositories." Repo-scoped API endpoints were also refused. |
| `github.com/orgs/.../repositories` HTML via curl | **403**, same message |
| `repos.ecosyste.ms` API | 200. Lists **72** OSU-NLP-Group repos with full metadata (synced 2026-12-09 00:07Z) |
| GitHub HTML via the WebFetch tool | works. The org page reports **72 repositories**, which matches ecosyste.ms. Used to cross-check personal accounts and forks |
| `git ls-remote` / `git clone --filter=blob:none` | works for all public repos (branches, tags, `refs/pull/*`) |
| `raw.githubusercontent.com`, `export.arxiv.org`, `arxiv.org/pdf`, `huggingface.co/api` | work |
| ecosyste.ms completeness for *other* owners | **incomplete**: it lists 37 Infini-AI-Lab repos, but GitHub shows 53 (ServeLearnBench, singularity-bench, Server-Bench, SED, ... are missing). It lists 45 of 59 boyuanzheng010 repos. Personal-account findings were therefore cross-checked against GitHub HTML (page 1, sorted by update). |

**What was run:** I ran HTTP fetches, `git ls-remote` on 72 org repos, and blobless bare fetches in my scratchpad of
SkillWeaver, ACuRL, EarlyExperience, WebDreamer, HippoRAG, hermit, CUAWright, TravelPlanner, ScienceAgentBench, Explorer,
UGround, SkillHarm, Middleware, QUEST, D3-Gym, cobalt, Misaligned-Action-Detection, AutoElicit, ARLoop,
Online-Mind2Web, Mind2Web-2, EIA_against_webagent, GUI-Drag and 8 forks. I made shallow working clones in
`/home/user/swm_ext/`:

| clone | HEAD | commit date |
|---|---|---|
| `/home/user/swm_ext/hermit` | `95164814ff01b6c3cdcc16b1d70f401c89432ef4` | 2026-12-03 |
| `/home/user/swm_ext/CUAWright` | `35dbcf389ce2d9a77eb22f539c79a1274ea53559` | 2026-10-26 |
| `/home/user/swm_ext/REMem` | `d87840be922c9815a3c97ec24d9c25e4af5c295a` | 2026-02-27 |
| `/home/user/swm_ext/tool_desc_atomic` | `4cb9beb5d13b1e6c886b04ada2b8f757471aa0a9` | 2026-04-19 |

**What was not run:** I tried to create `/home/user/swm_ext/venvs/hermit` with uv to run hermit's offline,
model-free quick-start demo. The session's permission classifier **refused** that command, and I did not try again.
No upstream code was executed. All claims about hermit and CUAWright behaviour below come from reading code and
docs.

**Not read on purpose:** `envs/appworld/.env` in EarlyExperience `refs/pull/1/head` might contain credentials, so I did not open it.

---

## 3. Inventory of OSU-NLP-Group (72 repos) by theme

Theme codes: CL continual learning, EXP exploration, WM world modelling, CF counterfactual prediction, SKILL
executable skills / program synthesis, MEM memory/consolidation, KG knowledge graphs, PLAN planning/reasoning, CUA
multimodal perception / computer use, TOOL tool use, SELF reflection/self-improvement, CUR curriculum, EVAL
evaluation / reward models / judges, RL RL/SFT, XFER cross-model transfer, SPEC specialisation.
Relevance: 3 = core SWM building block, 2 = useful component, 1 = peripheral, 0 = unrelated.

| repo | created | pushed | stars | licence | themes | rel | note |
|---|---|---|---|---|---|---|---|
| SkillWeaver | 2025-04-10 | 2025-04-14 | 165 | MIT | SKILL EXP SELF XFER | 3 | explore → propose → synthesise/hone Python skill APIs (assigned team) |
| ACuRL | 2026-02-05 | 2026-10-07 | 48 | none listed | CL CUR EXP RL EVAL | 3 | autonomous curriculum RL + CUAJudge (assigned) |
| EarlyExperience | 2026-06-08 | 2026-07-08 | 102 | MIT | WM SELF RL | 3 | implicit world modelling + self-reflection (assigned) |
| WebDreamer | 2024-11-06 | 2025-10-05 | 108 | none listed | WM CF PLAN | 3 | LLM simulates action outcomes (assigned) |
| HippoRAG | 2024-05-23 | 2026-10-06 | 4177 | MIT | MEM KG | 3 | KG + PPR memory; Oct-2026 MCP server and Claude Code plugin (assigned) |
| TravelPlanner | 2024-01-01 | 2026-11-25 | 577 | MIT | PLAN EVAL | 2 | hard/commonsense constraint checker = policy-like rules; Nov-2026 evaluator fixes |
| Online-Mind2Web | 2025-03-24 | 2026-11-04 | 219 | MIT | EVAL CUA | 2 | WebJudge; `OM2W_v2` branch (Mind2Web team) |
| Explorer | 2025-02-21 | 2026-02-17 | 29 | MIT | EXP CUA RL | 2 | exploration-driven task proposal / refinement / verification |
| Middleware | 2024-01-04 | 2024-12-29 | 38 | none listed (README badge: Apache-2.0) | TOOL KG | 2 | tool layer for navigating large KBs/DBs |
| Mind2Web | 2023-04-21 | 2025-11-05 | 1037 | MIT | CUA EVAL | 2 | (Mind2Web team) |
| Mind2Web-2 | 2025-06-08 | 2026-09-25 | 116 | MIT | EVAL | 1 | agent-as-a-judge rubric trees; ~22 feature/fix branches (Mind2Web team) |
| SkillHarm | 2026-06-01 | 2026-11-09 | 12 | none | SKILL, safety | 1 | attacks on persistent skills, including *self-mutating* skills across sessions |
| QUEST | 2026-05-08 | 2026-10-25 | 261 | MIT | RL CUR | 1 | synthetic rubric-tree tasks for deep-research agents |
| D3-Gym | 2026-04-26 | 2026-05-20 | 13 | MIT | EVAL RL | 1 | auto-built verifiable docker environments |
| cobalt | 2026-01-25 | 2026-02-04 | 9 | MIT | RL | 1 | contextual-bandit RL over offline trajectories |
| Misaligned-Action-Detection | 2026-02-06 | 2026-02-10 | 10 | none | EVAL safety | 1 | guard for off-task CUA actions |
| UGround | 2024-08-02 | 2026-08-24 | 322 | MIT | CUA | 1 | GUI grounding model |
| SeeAct / SeeActChromeExtension | 2023-12 / 2024-11 | 2025-02 / 2025-01 | 853 / 18 | other | CUA | 1 | web-agent harness |
| LLM-Planner | 2023-07-13 | 2025-03-26 | 227 | MIT | PLAN | 1 | grounded re-planning |
| llm-planning-eval | 2024-02-16 | 2024-02-23 | 54 | none | PLAN EVAL | 1 | tree search only helps with a strong discriminator |
| GroundCocoa | 2024-02-09 | 2025-02-27 | 5 | none | PLAN EVAL | 1 | compositional constraints |
| Pangu | 2023-05-23 | 2023-07-10 | 12 | none | KG PLAN | 1 | symbolic proposer + LM discriminator |
| In-Context-Reranking | 2024-10-02 | 2025-03-31 | 46 | MIT | MEM | 1 | retrieval reranker |
| LLM-Knowledge-Conflict | 2023-05-22 | 2024-04-12 | 89 | Apache-2.0 | MEM | 1 | evidence-vs-prior conflicts (stale memory) |
| Auto-SQL-Correction | 2023-05-03 | 2024-08-22 | 32 | none | SKILL (repair) | 1 | code-representation error repair |
| WebGuard | 2025-07-17 | 2025-07-28 | 13 | MIT | safety EVAL | 1 | action-risk guardrail |
| ScienceAgentBench | 2024-10-02 | 2026-11-16 | 190 | MIT | EVAL TOOL | 1 | |
| GUI-Agents-Paper-List | 2024-10-30 | 2026-11-26 | 935 | none | survey | 1 | `papers.yaml` (894 papers): a discovery source for 2026 skill/world-model work, see §6 |

Relevance 0 (43 repos): ARLoop, Loop-Think-Generalize, GrokkedTransformer, reversal-curse-binding,
Deductive-Beam-Search, MagicBrush, sae-trait-annotation, FREA, LLM-IOAA, LLM4Chem, ChemMCP, ChemToolAgent, AutoSDT,
InsightAgent, COSMO, KG-R3, GrailQA (fork), ArcaneQA (fork), Freebase-Setup (fork), TableLlama, MQA, QA4RE,
FL4SemanticParsing, Text2SQL-Error-Detection, AttrScore, AttributionBench, Auto-Dialectical-Evaluation, LLM-CN-Eval,
Eval-LLM-Trust, Bio-Tokenization, SELM, UMLS-Vocabulary-Insertion, TacoBot, AgentSafety, AgentAttack, AmpleGCG,
RedTeamCUA, AutoElicit, EIA_against_webagent, GUI-Drag, SciNav (empty), hal-harness (fork), awesome-agents4science.
Full data is in `raw/L/osu_nlp_group_repos_classified.tsv`.

---

## 4. Repos created or pushed in 2026, and how closely each resembles the SWM

The SWM criteria are (a) environment map, (b) business knowledge, (c) programmatic skills with pre/postconditions,
and (d) online learning from feedback. Each verdict is based on the README plus the top-level tree (`git ls-tree`) at
the HEAD shown.

| repo @ HEAD (date) | what changed in 2026 | SWM resemblance |
|---|---|---|
| ARLoop @16c8eaa (11-09), created 10-29 | new: looped-transformer pretraining (arXiv 2611.05234), `loopedlm/ configs/ scripts/` | none |
| SkillHarm @d61937b (11-09) | June release (AutoSkillHarm pipeline, `risk_taxonomy.json`); Oct-Nov badges only | low. Its threat model matters for us: "Self-Mutating Poisoning" persists harm in reusable skill files across sessions, which argues for sandboxing and review of learned programs |
| TravelPlanner @98f73a4 (11-18); branch `fix/evaluator-regressions` @2b61274 (11-24) | structured test-set release, local test evaluation, evaluator fixes (min stays, costs, routes) | low-medium: its constraint evaluator is an explicit, executable "how work is judged" spec. Usable as an EE/SWM environment |
| ScienceAgentBench @cc87b58 (11-16) | README link fixes | none |
| Online-Mind2Web @1a8db93 (11-04) | WebJudge updates; `OM2W_v2` branch | evaluator only (Mind2Web team) |
| QUEST @536acd4 (10-09) | new: deep-research models/data/training scripts (`task/ training_scripts/ inference/`) | low: curriculum via synthetic rubric-tree tasks |
| ACuRL @fec0b4a (10-07) | README authors/NeurIPS news; code from Feb-Jun | medium: exploration → curriculum → judge → RL. Parametric, not symbolic (assigned team) |
| HippoRAG @d5c8329 (10-06) | Sep-Oct 2026: generic OpenAI-compatible LLM path, MCP server update, Claude Code plugin/marketplace | memory component (assigned team) |
| Mind2Web-2 (branches to 09-25) | cache manager, judge client, CLI pipeline branches | judge only |
| UGround @8974f95 (08-23) | README | none |
| EIA_against_webagent @8ff1e5d (08-11) | minor | none |
| EarlyExperience @3810f05 (07-08), created 06-08 | open-source reproduction: per-env READMEs + `skill/` (Claude skill describing the EE data recipe) | medium: implicit world modelling and self-reflection data (assigned team). **See PR #1 note in §5** |
| AutoElicit @ae90888 (06-24) | OSWorld-based elicitation of unsafe behaviours | none |
| D3-Gym @5c98135 (05-20) | auto-built verifiable environments + RFT models | low: auto-generated evaluators |
| Explorer @209bc48 (02-17) | data/README update; `traj_gen/{task_proposal_agent,task_refiner_agent,task_summarization_flow,trajectory_verifier}.py` | low-medium: exploration + self-proposed tasks + verifier, an environment-discovery loop that produces SFT data rather than a symbolic map |
| Misaligned-Action-Detection @9ce1fee (02-09) | `DeAction/ MisActBench/` | low (guard) |
| cobalt @18ce6ae (02-03) | RL code + LLM-judge scripts | none |
| GUI-Drag, sae-trait-annotation, FREA, LLM-IOAA, RedTeamCUA, Loop-Think-Generalize, MagicBrush, GUI-Agents-Paper-List | unrelated releases or doc updates | none |

---

## 5. Forks, branches, tags and PR heads of the assigned repos (anything newer than the default branch?)

All of this is verified with blobless fetches. Details are in `raw/L/forks_branches_prs.txt`.

- **SkillWeaver**: refs are `main` @f2a63d6 (2025-04-14) and `gh-pages`. There are no tags and no PRs. Of 22 forks, 4 have their own
  commits:
  - **`connorchenn/SkillWeaver`, 17 commits ahead (2025-11-04 to 2025-12-07).** It adds *evolved* WebArena skill
    libraries `skillnet/{cms,gitlab,map,reddit,shopping}/evolved_*_kb_post_code.py`, including
    `12-3-25-gpt-5-evolved_reddit_kb_post_code.py` and `12-5-25-claude-4-5-evolved_reddit_kb_post_code.py`, plus
    Claude and local-model support, token limits and early termination. These are ready-made learned skill libraries. **The SkillWeaver team should look at them.**
  - `simonucl/SkillWeaver`, 7 ahead (to 2025-08-11): Claude model support, login fixes, an example output.
  - `hacking-racoon` (1 commit, Korean docs) and `Jxika` (1 commit, 2026-08-16, Chinese notes, small edits to `attempt_task.py`/`explore.py`): not useful.
- **ACuRL**: `main` only (@fec0b4a, 2026-10-07), no PRs. Fork `yangwan7/ACuRL_osunlp` is 1 ahead: "add minimal
  SeekJudge reward server integration" (2026-07-17; edits `agent_system/environments/{base,env_manager}.py` and
  `scripts/ACuRL/*`). Other forks have no commits.
- **EarlyExperience**: `main` @3810f05 (2026-07-08) and `drogozhang-patch-1`. PR heads #1-#12 are visible.
  **`refs/pull/1/head` = `8725998` ("initial release", 2026-07-06) holds 116 files that the cleanup PR #3 later deleted from main.**
  These include per-environment pipelines, such as `envs/appworld/scripts/run_{probe,proposer,sr,summary}_full.py`,
  `envs/tau-bench/scripts/{propose_alternatives,iwm_rollout,build_iwm_sft,propose_reflections}.py`,
  `envs/{scienceworld,textcraft,travelplanner}/scripts/rollout_{iwm,sr}.py` and `docs/TRAINING_YAMLS/*/{il,iwm_stage1,iwm_stage2,sr}.yaml`,
  as well as `NOTES.md` per environment and `.claude/skills/early-experience-data/`.
  The tree also contains `envs/appworld/.env`, **which I did not open.**
  `/home/user/swm_ext/EarlyExperience_f39f970` suggests the EE team already has a pre-cleanup snapshot. If it is not
  this one, `refs/pull/1/head` is the fullest public version. PR #12 (fork `valado`, 2026-11-26) changes documentation only.
- **WebDreamer**: `main` @e589411 (2025-10-05). Branches `mind2web-live` and `vwa` both point at f3b1418 (2024-11-14), which is older than main.
  PR #9 (fork `Ricardo-M-L`, 2026-10-29) is a one-line async SDK fix. Nothing new.
- **HippoRAG**: `main` @d5c8329 (2026-10-06). `develop` @781608b (2025-06-16) has a "mcp server script" and "demo", both
  superseded by main's Oct-2026 MCP server. There is also `backup-main` and a `legacy` branch, which equals tag `v1.0.0`. Of 55 PR heads,
  the substantive unmerged ones are:
  - #192 "HARP contribution" (Hanane Moussa, 2026-08-07): `harp/code2lora`, `harp/doc-to-lora`, which inject repository/document knowledge into LoRA weights.
  - #184 pluggable vector DBs (Qdrant, ChromaDB).
  - #187 Milvus store.
  - #182 "relation dynamics RFC".
  The 442 forks were sampled (page 1, sorted by update). The most recent ones are third-party and show no sign of author activity.

---

## 6. Personal accounts of lead authors and associated labs (2026, public only)

Lead authors on neocognition.io/research were taken from the site's JS bundle (`assets/index-BK_BRkGx.js`, array `_f`).
Areas and works: Perception (MMMU, SeeAct, UGround, RoboSpatial, BioCLIP), Memory (HippoRAG, HippoRAG 2, **REMem**),
Evaluation (Mind2Web, Mind2Web 2, AgentBench, SWE-Bench Pro, **ApprenticeBench**), Self-Improvement (Early Experience,
SkillWeaver), Reasoning (Grokked Transformers, ARM), Planning (LLM-Planner, WebDreamer, TravelPlanner), Tool Use
(LLMs in the Imaginarium, LLM Middleware), Safety (RedTeamCUA, AutoElicit, WebGuard). The site names co-founders
Yu Su, Xiang Deng and Yu Gu.

| account | 2026 public activity | relevant? |
|---|---|---|
| ysu1989 (Yu Su) | homepage only (2026-08-13) | no |
| entslscheia (Yu Gu) | `arxiv_daily` (paper tracker) | no |
| xiang-deng (Xiang Deng, co-founder) | **`moumantai`** (2026-06-22 → 2026-12-07, MIT): a self-hosted runtime for personal apps where "code defines the reliable behavior; an LLM agent adds language, interpretation, and judgment within those boundaries". Also `moumantai-apps` and `ClawZero` | philosophy match only ("code for the known, agent for the fuzzy"). Not a learner |
| boyuanzheng010 (Boyuan Zheng) | homepage (2026-11-18); latest repo activity is forks of karpathy repos (Nov 2025) | no |
| drogozhang (Kai Zhang) | homepage only; EE work is in the org repo | no |
| bernaljg (Bernal Jiménez Gutiérrez) | nothing since Oct 2025 | no |
| yhshu (Yiheng Shu) | fork of `intuit-ai-research/REMem` (2026-02-27), fork `SeeAct-1`, Swift apps | REMem only |
| Boshi-Wang | homepage only | no. His STE code is `microsoft/simulated-trial-and-error` |
| boyugou (Boyu Gou) | `lorvex` (MCP-first planner), Chrome extensions, `webox-autopilot` (Claude Code automation) | no |
| XueTianci, hsaest, nnnyt, chanhee-luke, xiangyue9607, myfatemi04 | homepages and unrelated projects | no |
| UlyssesXC (Xiangchao Chen, EE release author) | forks of AgentGym, AgentGym-RL, verl-agent (May 2026) | these are the RL stacks EE builds on |
| sunlab-osu (Huan Sun's older lab org) | nothing since 2025-11 | no |
| intuit-ai-research (REMem collaborators) | `REMem` (Feb 2026), **`tool_desc_atomic`** (Apr 2026), `tool-optimizer`, `TOUCAN` fork | REMem, and tool_desc_atomic as an idea |
| **Infini-AI-Lab** (ServeLearnBench) | 53 repos. New since Sep 2026: **`hermit`** (CL / harness adapters, MWM), `ServeLearnBench`, `SED` (Self-Evolving Defense: continual security-policy learning), `singularity-bench`, `Server-Bench`, `Compression-Bench`, `Serving-System-Designer`, `GPULake`, `TVA`, `STAPLE` | **hermit: yes (priority 1)**. SED: peripheral |

2026 arXiv papers by the core group with SWM relevance (`raw/L/arxiv_2026_author_searches.txt`):

| arXiv id | title | code status |
|---|---|---|
| 2602.10356 | ACuRL | public, assigned team |
| 2602.13530 | REMem | public: `intuit-ai-research/REMem` |
| 2606.02461 | **AgentCL** | data public at HF `osunlp/AgentCL`. MemProbe code not found: not in the PDF, the dataset card or web search |
| 2606.02540 | SkillHarm | public |
| 2605.24218 | QUEST | public |
| 2610.04116 | **CUAWright** | public: `microsoft/CUAWright` |
| 2608.11338 | **SpeedRunner** (JHU, includes Bernal Jiménez Gutiérrez) | no code link in the PDF and none found by web search |

---

## 7. Per-repo notes for the unassigned, high-relevance finds

### 7.1 `Infini-AI-Lab/hermit`, method MWM ("MetaWorld Model")
- **Repo/commit:** https://github.com/Infini-AI-Lab/hermit @ `95164814ff01b6c3cdcc16b1d70f401c89432ef4` (2026-12-03). Apache-2.0.
  Contributors by commit count: Haizhong Zheng (≈220 across three identities), Albert Zhao 54, Changyi Yang 21, Ziyu Zhao 22.
  MWM is present from the first commit `4955091` (2026-09-18, `evolvers/mwm/{METHOD,PROMPT}.md`, `maintenance/{docket,hypothesis,journal}.py`).
  Code comments say it was "ported from metaworld" (`examples/clbench_poker/utils/agent/host.py:9`, "metaworld, 2026-09-13").
  The upstream "metaworld" repository is not public (`haizhongzheng/metaworld` and `Infini-AI-Lab/metaworld` asked for credentials, i.e. private or nonexistent).
- **Algorithm (verified in docs/code):**
  - The world model is a git-tracked directory. Its layout is documented in `hermit/adapter/templates/mwm/README.md`:
    - `memory/`: scoped, dated prose entries. The template fields are `scope`, `last_confirmed_t`, `derived_from`, `brief` and `open`.
    - `examples/`: worked examples.
    - `tools/<name>/{TOOL.md,run.py,test.py}`: learned programs with a literal SCHEMA. They run only in a sandbox, and only after their own test passes.
    - `agents/<name>/SPEC.md`: sub-agent roles.
    - `consumption/brief.md`: the host briefing, capped at 30,000 characters.
    - `meta/journal.md` and `meta/cases/`: the open-question docket.
  - The acting host gets a five-part context: framing, briefing, open questions, memory catalog, and how to reach the model.
    It also gets one tool, `wm(name,args)`, with built-ins `memory`, `recall`, `trace` and `run`.
    See `hermit/adapter/templates/mwm/ADAPTER.md` and `mwm_core/wm_iface.py:270 class WorldModelInterface`.
  - After each block of episodes (`data.step_size`), a coding-agent learner session reviews the evidence store (`/evidence`) and revises memory, examples and programs:
    - `hermit/agent/evolver/methods/mwm/evolver.py:127 class MwmEvolver`, `:479 step`, `:499 bootstrap`.
    - Config: `evolver.yaml` (backend codex|claude|pi, `bootstrap: true`, `session_timeout_s: 1800`).
  - The serving code is fixed. A session that edits it is discarded.
  - Admission gates check entry fields, `derived_from` addresses and the recall index (`maintenance/gates.py:296 check`).
- **Evidence of business-knowledge handling (verified):** the first integration note is `docs/mwm-integration-results-2026-09-18.md` at commit `4955091`. It uses fabricated evidence and is explicitly "not a learning benchmark". In it the learner recorded a dated policy change: "retained the earlier 14-day / 5% policy and recorded the later 7-day / 2% observation with scope and time information". It also synthesised a `return_check` program that both Codex and Claude Code hosts called.
- **Claimed results (README, not verified):** `examples/servelearnbench/README.md`, ServeLearnBench retail_l3 (624 serving requests, 8 windows, 537 held-out tests), host GLM 5.3 Flash, one run each. MWM scores H = 45.3 / F = 98.4. The prompt-only adapter scores 18.8 / 97.1. The best leaderboard method (CH) scores 28.7 / 92.0 and Oracle 89.2 / 95.5.
  The NeoCognition blog compares the SWM with "the best continual learning method reported in [the ServeLearnBench] paper". hermit's MWM is newer than that paper and is not in it (I grepped `/home/user/swm_ext/papers/servelearnbench/paper.txt`).
- **Reusable:** the memory and program layout, the `wm` tool contract, the learner contract and gates, and the ServeLearnBench + CL-Bench integrations. CL-Bench is another CL stream to evaluate on.
- **Missing for us:** the learner needs a Codex, Claude Code or Pi CLI session plus a model endpoint (Fireworks GLM by default) and bubblewrap. The retail_l3 run took about 6 h. Our DeepSeek budget would need a backend binding (`MW_MODEL=...`).

### 7.2 `microsoft/CUAWright`, `extensions/skill-factory`
- **Repo/commit:** https://github.com/microsoft/CUAWright @ `35dbcf389ce2d9a77eb22f539c79a1274ea53559` (2026-10-26). MIT.
  Skill Factory was added in `bc26750` (2026-08-03, author "Demi Wang", PR #62).
  Paper: arXiv 2610.04116, authors Yadong Lu, Theodore Lee, Yifei Li, Lawrence Keunho Jang, Tianci Xue, Yu Su, Huan Sun, Ahmed Hassan Awadallah.
- **Algorithm (verified in code/docs):**
  - `learn.py:223 learn` collects runs, recovers answers (`:82 _recover_answer`), infers an output schema (`:25`) and groups runs by task template (`:208`).
  - `update.py:188 _refine` and `:334 evolve` align solves of one template into a parameterized program and replay it. `:82 _replay` supports a strict mode.
  - `gate.py:67 gate` checks against gold or self-verifies against the schema.
  - `route.py:127 route` retrieves a skill, then decides (`decide.py:50`) whether to **run** it model-free, pass it to the agent as a prior (**adapt**), or **skip** it.
  - Example skill: `skill_factory/examples/learned_library/what_is_the_earliest_nonstop_flight_from_2c8dab1/{skill.py,meta.json,replays.json}`. Its `meta.json` has `signature.params`, `output_schema`, `n_solves: 3`, `verified: true` and `grade: "executable"`.
- **Claimed results:** "On WebArena, reuse lifts held-out accuracy 55% → 70%" (README news, 2026-07-21). Not verified.
- **SWM mapping:** this covers the programmatic-skill pillar, including a verification-before-admission discipline. Skill *postconditions* are expressed as output schemas plus replay. There are no explicit preconditions: those are left to the `decide` step's LLM fit check.

### 7.3 AgentCL (dataset only)
- HF `osunlp/AgentCL` (created 2026-05-08, modified 2026-10-01), CC-BY-NC-4.0.
- Streams: AgentBoard BabyAI (dependent pairs), ScienceWorld (conventional + block order), CodeEval-Pro HumanEval/MBPP/BigCodeBench-Lite-Pro (raw subtask → complex task pairs), BrowseComp-Plus (308 subtasks → 100 parents), MMLU-Pro.
- Useful as an **SWM evaluation harness** for "later tasks reuse earlier knowledge" versus "independent held-out (interference)". The paper's MemProbe stores interactions, insights and skills, and filters unreliable experiences during consolidation. That code is not public.

### 7.4 REMem (`intuit-ai-research/REMem` @ `d87840be922c`, Apache-2.0)
- A hybrid memory graph of entities, facts and episodic "gist" traces, with an agent variant (`src/remem/agent/graph_agent.py`, `strategies/`, `tools/`). It is a sibling of HippoRAG, and the HippoRAG team could absorb it.
- For the SWM it is a candidate store for episode recall, analogous to hermit's `recall`/`trace`. It is not a skill or map learner.

### 7.5 Smaller items
- **Explorer** (`OSU-NLP-Group/Explorer` @209bc48, MIT): `traj_gen/task_proposal_agent.py`, `task_refiner_agent.py`, `task_summarization_flow.py` and `trajectory_verifier.py` form a reusable exploration-to-task-proposal loop for building an environment map. It is the OSU ancestor of ACuRL's exploration stage.
- **Middleware** (Yu Gu, EMNLP'24): hand-designed navigation tools over Freebase and BIRD DBs. It is a good reference for what an "environment map" API layer looks like in non-GUI environments.
- **STE** (`microsoft/simulated-trial-and-error` @672459460e59, Boshi Wang): tool learning by imagined trial and error, with short- and long-term memory and continual-learning rounds (`saved_results/CL_round_*.json`). It is an early exploration-plus-memory recipe for API environments.
- **tool_desc_atomic** (`intuit-ai-research/tool_desc_atomic` @4cb9beb5d13b, **no licence**):
  - `ebl.py:176 generate_rules` asks an LLM for a ≤30-word rule per failed or successful trace, appended to the tool description (`:87 make_prompt_generate`).
  - `:265 consolidate_rules` merges the rules.
  - It is a minimal "business knowledge from feedback" baseline. Without a licence it can serve only as an idea.
- **SkillHarm**: the self-mutating-poisoning scenario is a design constraint for any persistent learned-program store.

---

## 8. Ranked shortlist: most useful for reconstructing an SWM learner

| # | repo | contributes | covered by |
|---|---|---|---|
| 1 | **Infini-AI-Lab/hermit (MWM)** | the closest public SWM analogue: dated, scoped knowledge + briefing + docket + tested programs + per-block learner + gates; ServeLearnBench / CL-Bench integrations | **nobody → dedicated audit** |
| 2 | OSU-NLP-Group/SkillWeaver (+ `connorchenn` fork's evolved libraries) | exploration → skill proposal → Python skill synthesis and honing | SkillWeaver team (point them at the fork) |
| 3 | **microsoft/CUAWright skill-factory** | verified, parameterized, model-free code skills; replay and regression gates; run/adapt/skip routing | **nobody → dedicated audit** |
| 4 | Infini-AI-Lab/ServeLearnBench | the CL benchmark used by the SWM blog | ServeLearnBench team |
| 5 | OSU-NLP-Group/ACuRL | exploration → curriculum task generator → CUAJudge feedback loop | ACuRL+EE team |
| 6 | OSU-NLP-Group/EarlyExperience (+ `refs/pull/1/head`) | implicit world-model data (next-state prediction) and self-reflection over alternatives; per-env pipelines | ACuRL+EE team |
| 7 | OSU-NLP-Group/WebDreamer | LLM-as-world-model to simulate action outcomes (counterfactual check before acting) | WebDreamer+Mind2Web team |
| 8 | OSU-NLP-Group/HippoRAG (+ MCP server, Oct 2026) | consolidated long-term memory (KG + PPR) behind an MCP tool | HippoRAG team |
| 9 | AutomationBench / AppWorld / OSWorld | target environments with business policies | benchmark team |
| 10 | Online-Mind2Web (WebJudge), Mind2Web-2 (agent-as-judge) | automatic outcome judges as the feedback signal | Mind2Web family team |
| 11 | **HF osunlp/AgentCL** | dependent / independent task streams to measure reuse vs interference | **nobody → light audit** (can fold into the evaluation/benchmark team) |
| 12 | **OSU-NLP-Group/Explorer** | exploration + task proposal + verifier for environment discovery | **nobody → light audit** (or give to the ACuRL team) |
| 13 | **intuit-ai-research/REMem** | episodic-memory graph (episode recall layer) | **nobody** (suggest the HippoRAG team) |
| 14 | **underfitting-lu/contractskill** (external) | skills with explicit **preconditions, step contracts, success conditions** and verifier-guided local repair: the closest public match to "pre/postconditions + exception handling" | **nobody → dedicated audit (priority 3)** |
| 15 | OSU-NLP-Group/TravelPlanner (Nov-2026 evaluator) | executable constraint/policy checker; an EE environment | partially (EE team) |
| 16 | OSU-NLP-Group/Middleware; microsoft/simulated-trial-and-error | environment-navigation tool layer; exploration-plus-memory tool learning | nobody (low priority) |

Flagged for audits *not* on the assigned list, in priority order:
1. **hermit/MWM**
2. **CUAWright Skill Factory**
3. **ContractSkill**
4. **AgentCL streams** (dataset)
5. **Explorer `traj_gen`**
6. **REMem** (could be folded into the HippoRAG team)

Lower-priority external 2026 work found via the OSU GUI paper list (`papers.yaml`) that matches SWM pieces:
- ActionEngine (arXiv 2602.20502): state-machine memory + programmatic planning. No code link.
- OSExpert (`Lumos-Jiateng/OSExpert`): GUI-DFS exploration → verified unit functions → composed skills.
- SkillShift-Bench (`SkillShift-Bench/SkillShift-Bench`): skill robustness under site evolution.
- SGDR (`plusnli/online-skill-learning`).
- SCAFFOLD (arXiv 2609.05511): recursive parametric skills. No code link.
- RSIAgent (arXiv 2609.15364): causal action-condition-consequence memory from exploration. No code link.

---

## 9. Recommendations for our architecture

- **Verified.** No public OSU or NeoCognition code implements the SWM. The SWM must be assembled: SkillWeaver
  (skill synthesis), ACuRL/Explorer (exploration and task proposal), WebDreamer/EE (state prediction), HippoRAG/REMem
  (memory), and judges (WebJudge, CUAJudge).
- **Verified.** hermit's MWM already fixes a concrete, inspectable format for a "symbolic world model" served to a frozen
  host:
  - Memory entries carry `scope`, `last_confirmed_t` and `derived_from` provenance.
  - Programs are `TOOL.md` + `run.py` + `test.py`.
  - There is a single `wm` tool and an open-questions docket.
  - The learner runs per block, and admission is gated.
  
  Adopt this layout (Apache-2.0) as the baseline storage contract unless the dedicated audit finds problems. Run MWM
  as a **baseline** on ServeLearnBench next to our learner, because its README claims an H score well above the
  ServeLearnBench paper's leaderboard.
- **Verified.** CUAWright Skill Factory gives a tested recipe for promoting a skill only after verification:
  - before distillation, admit only correct solves;
  - after distillation, require a standalone replay of the recorded answers;
  - on every update, run a regression replay;
  - at reuse time, decide run, adapt or skip.
  
  Reuse these gates (MIT) for the programmatic-skill pillar.
- **Strongly supported.** Add explicit preconditions to learned programs, as in ContractSkill, and record the policy
  "version/time" a program assumes, as in MWM's dated scope. Neither SkillWeaver nor Skill Factory has explicit
  preconditions, and the SWM blog emphasises them.
- **Strongly supported.** Evaluate reuse versus interference with AgentCL-style dependent / independent streams in
  addition to ServeLearnBench windows. AgentCL's data is CC-BY-NC: research use only.
- **Inferred.** The NeoCognition SWM and hermit's MWM are probably convergent designs: the same benchmark, the same
  "frozen model + external learned repository" framing, and MWM predates the Dec-2026 blog by about 3 months. Neither cites the
  other, so I cannot tell from public evidence whether they influenced each other.
- **Inferred / risk.** Persistent learned programs are an attack surface (SkillHarm's self-mutating poisoning). Run
  learned programs only in a sandbox after their tests pass, as hermit and Skill Factory both do, and keep the serving
  code immutable to the learner, as MWM's contract does.

## 10. Blockers and gaps
- The GitHub REST API and github.com HTML are blocked for curl in this session (403, "sessions are bound to their
  configured repositories"). The inventory relies on ecosyste.ms (72/72, which matches GitHub's count) plus WebFetch
  cross-checks. Personal-account lists are complete only to page 1 of GitHub's "recently updated" view.
- Forks of HippoRAG (442) were only sampled (one page). Forks of SkillWeaver (22), ACuRL (6), EarlyExperience (2) and
  WebDreamer (3 listed) were checked in full.
- The hermit venv creation was refused by the permission classifier, so nothing was executed. I found no code for
  MemProbe (AgentCL), SpeedRunner or ActionEngine. The upstream "metaworld" repo behind hermit's MWM is not public.
