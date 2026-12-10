# Tier-4 benchmark audit: experiential / continual agent learning (Team J, 2026-12-10)

DIRECTIVE Part 7 §14 (Tier 4) asks us to read the papers **and** the evaluation code of ServeLearnBench, Continual
Learning Exam, CL-Bench and SkillLearnBench, plus other strong benchmarks, and to distinguish contextual from
parametric improvement. This file does that and recommends what to adopt.

## How I verified

- **Existence and licence.** Every benchmark was checked on its arXiv abstract page (versions, licence) and, where
  code exists, by cloning the repository into `dni/teams/J/scratch/` (gitignored). For each clone I recorded the HEAD
  commit and read the LICENSE file. Nothing third-party was installed or executed.
- **Code read directly** (files named per benchmark below):
  - ServeLearnBench, CL-Bench, SkillLearnBench, LifelongAgentBench, StreamBench;
  - the CLE repository, which holds only a README and an evaluation guide;
  - Continual-ARC's README, fetched through the raw/API endpoints because the repository is 2.6 GB.
- **Papers read through their arXiv HTML.** Long papers were read in sections through a fetch tool that answers
  targeted questions, so for each paper I could read only the parts I asked about. Where I could not reach a
  section, the entry says so.
- **Dates.** All the "2026" arXiv identifiers below resolve. Today is 2026-12-10.

## Summary table

"Separates ctx/param" asks whether the benchmark can tell contextual (prompt / memory) gains from weight gains.
"Never-seen" asks whether it tests tasks that are new in kind, not just new instances.

| benchmark | version / commit | licence | measures | separates ctx/param | never-seen tasks | runs on CPU with ≤ 1B models | cost (published) | verdict |
|---|---|---|---|---|---|---|---|---|
| **ServeLearnBench** | arXiv 2610.07792 v1 (2026-10-06); `Infini-AI-Lab/ServeLearnBench` @ `57aa919b5ae7` (2026-10-07) | code Apache-2.0; paper CC BY-NC-SA 4.0 | inferring undisclosed, drifting policies from outcome-only scores while serving; held-out instances per window; damage to correct behaviour (Hidden vs Fully-Specified) | no (all 5 harnesses contextual), but its interface makes adding it trivial | new **instances** of the same active policy; batches and ranked alternatives in L2 / L3 (also present in serving) | not as shipped (tool-calling loop, ≤ 50 calls); **yes with a "Lite" adapter** (banking / retail; rule-based verifier; no LLM judge) | $0.010-0.195 per task; RAG $56-2,602 per model over 9 scenarios | **ADOPT** (banking, then retail; Lite) as external anchor |
| **Continual-ARC** | arXiv 2611.14505 v3 (2026-11-15); `unifyai/continual-ARC` main @ `1abf1eb29e4d` (2026-12-08) | code Apache-2.0; run records CC BY 4.0; Re-ARC MIT; ARC-AGI Apache-2.0 | lifetime skill acquisition with paid demonstrations and retries; frozen post-stream **seen** (memorisation) and **held-out** (generalisation) tests | **yes**: memory harnesses and weight learners on one scale; reset-relative savings; training compute reported separately | **yes** (100 unseen ARC-AGI-1 evaluation tasks) | runs, but ≤ 1B is at floor on ARC grids (untrained Qwen3.5-9B solves 18-31/100) | GPU budgets of $5-10,000 for verified trained runs | **ADOPT the protocol now**; the benchmark itself when the model is ≥ ~2-9B or GPUs are authorised |
| CL-Bench (Continual Learning Bench) | arXiv 2606.05661 v1 (2026-06-04), NeurIPS 2026; `pgasawa/continual-learning-bench` @ `5f8c50eb1e84` (2026-07-18) | Apache-2.0 (code), CC BY 4.0 (paper) | online improvement over tens of instances sharing a latent structure (6 domains); gain = stateful − own-stateless | no (paper: "only context-based memory paradigms were evaluated") | no held-out split; scored on the stream itself | 4 of 6 domains need no Docker; tasks "require frontier-level capability" → ≤ 1B at floor; streams too short for 1,000 experiences | $7.6-62.8 per full run | do not adopt; **borrow the gain metric and the canary** |
| Continual Learning Exam (CLE) | arXiv 2610.33956 v1 (2026-10-25); `haoyu-zhao/Continual-Learning-Exam` @ `eef4ae2cf5ae` (2026-10-27); HF `CLE-Lite` @ `f156002a9f55`; runtime rev `26ab77e5`, data rev `803301ec` | repo: **no LICENSE file**; HF datasets "other / per-task-notice"; Full + Rubrics gated | 120 professional 5-level ladders (600 levels; 16,125 rubric criteria); pass-to-advance; Trial 2 adds rubric-category feedback + 1 revision | no | each level is a new assignment that builds on earlier levels (closest in spirit to §15) | **no**: Docker + Compose, 30 GB per task, Codex solver, LLM judge; frontier best is 47.7 % | hours per level + solver and judge API | do not adopt; borrow the "ladder" idea (our N2) |
| SkillLearnBench | arXiv 2604.20087 v1 (2026-04-22), COLM 2026; `cxcscmu/SkillLearnBench` @ `726e1f79b96b` (2026-10-02) | MIT | quality of skill files generated from one seed instance, used by a frontier solver; 20 tasks / 100 instances | no (skills are text: contextual only) | instances 2+ held out, but **the seed instance is included in the evaluation average** (paper Fig. 2c; `evaluate_skills.py::_collect_specs` excludes nothing) | **no** (Docker; Claude Code solver; tasks far beyond ≤ 1B) | 390-727 k solver tokens per instance | do not adopt |
| LifelongAgentBench | arXiv 2505.11942 v3 (2025-05-30); `caixd-220529/LifelongAgentBench` @ `d6f19b42eb35` (2025-05-30); HF `csyq/LifelongAgentBench` @ `75054b60177d` | **no licence** in repo or dataset card | online accuracy on sequential DB (500), OS (500) and KG (396) tasks with skill overlap; replay of the last k correct trajectories | no (contextual only), though local HF models are wired in | no held-out split; each task scored once, in stream order | no as shipped (MySQL / Ubuntu Docker, a Freebase SPARQL endpoint, 7-8B models on A800s) | GPU (unreported) | do not adopt (licence, Docker) |
| StreamBench | arXiv 2406.08747 v2, NeurIPS 2024 D&B; `stream-bench/stream-bench` @ `cf72f26f033c` (2024-10-24); HF `appier-ai-research/StreamBench` @ `a387d5d86c4f` | Apache-2.0 (code); dataset card has no licence tag; constituent datasets keep their own | prequential accuracy over single-step streams (text-to-SQL, DS-1000, ToolBench, HotpotQA, DDXPlus 1,764) with none / correctness / ground-truth feedback | no | no held-out split (online accuracy) | **yes** (single step; HF models supported) | low | optional sanity stream only (DDXPlus); contamination risk is high for the others |
| Evo-Memory | arXiv 2511.20857 v2 (2026-05-18) | CC BY 4.0 (paper) | streams over 10 existing datasets; ExpRAG / ReMem | no (all memory) | no (evaluated items = stream items) | n/a | n/a | **no code released** (promise only); not adoptable |
| AhaBench | arXiv 2609.05435 v3 (2026-11-20) | CC BY 4.0 | puzzle / taught-computation / vending streams; Aha-Euler scored on held-out inputs; weight updates allowed under common rules | allowed, not demonstrated | partly | n/a | n/a | no code found; watch |
| ContinualSkillBench | arXiv 2608.03874 v3 (2026-10-15) | arXiv non-exclusive licence | in-context skill learning, 5 domains × 100 tasks | no | no | n/a | n/a | no code found |
| AgentCL | NeurIPS 2026 listing only | – | controlled compositional streams + MemProbe for memory designs | no | controlled compositions | – | – | no arXiv or code found; watch (same idea as our N2) |
| "Where should LLM agents adapt at test time?" | arXiv 2611.19700 v1 (2026-11-15) | CC BY 4.0 | a study, not a benchmark: ICL vs GRPO vs SDPO on 109 tasks (SWE-bench Verified, AppWorld, ScienceWorld, BIRD-Critic-SQLite), Qwen3.5-9B | **yes** (the point of the study) | each task is evaluated before adapting to it | no (9B) | – | evidence, not a benchmark |

Seen in searches but not read (out of scope at ≤ 1B or not about learning from experience): SWE-Bench-CL
(2507.00014), EmbodiedCLBench (2610.13021), EvoMemBench (2605.18421).

**Name collision.** `Arc-Computer/CL-Bench` (MIT, CRM workflows, no paper) is a different project from Asawa et
al.'s CL-Bench. Records must cite the arXiv id and the commit.

## Per-benchmark detail (the questions the brief asks)

### 1. ServeLearnBench (SLB) — adopt

**Read:**
- the README and `docs/protocol.md`, `benchmark.md`, `methods.md`;
- `methods/base.py` and `methods/rag.py` (BM25, k = 8, blocks of 12);
- the `engine/verifier.py` contract;
- banking L1's `policy.md`, `windows.json` and `system_prompt.txt`;
- the serving and test JSONL of banking L1 / L2;
- `docs/leaderboard.csv`;
- in the paper: harness definitions, headline numbers and Appendix D.5.

**What it measures.** An agent serves a chronological stream divided into windows, each governed by a hidden
policy: retail store rules, banking thresholds, or a customer's taste. After each serving task it sees only
`Score: n/100`. It is never told the policy, the correct action, the category or the window boundaries. Held-out
test tasks at the end of every window measure what it has learned.

**Scale.** 9 scenarios, 53 windows, 4,508 serving and 3,210 test tasks. The hidden policy changes in three tiers:
- L1: acquisition;
- L2: revision and composition, i.e. batches and ranked alternatives;
- L3: reversals and re-entry.

**Two slices.** Hidden-Dependent tasks need the undisclosed policy. Fully-Specified tasks are determined by the
documents. A good learner raises H without lowering F.

**Contextual vs parametric.**
- The method interface is `context(task) → text appended to the system prompt` plus `update(results)`. All five
  harnesses in the paper are contextual: RAG, Mem0, SkillOpt, Continual Harness, Prime.
- The interface makes the separation easy to add. A weight learner implements `update()` (training a local model)
  and returns `""` from `context()`, which is retrieval-off by construction. Retrieval-on returns its memory text.
- **The paper's own weight attempt failed** (App. D.5). SFT and GRPO with 14B / 32B models could not proceed
  because those models rarely produced successful trajectories under outcome-only rewards. A group of all-zero
  rewards gives GRPO no advantage signal.
- Their conclusion: obtaining informative trajectories is the bottleneck, before the choice of update algorithm
  matters. This is the most important warning for our demonstration (DEMO_DESIGN §3.5).

**Never-seen tasks.**
- Test tasks are disjoint **instances** under the same active policy components. The paper: "transfer to new
  instances rather than memorization".
- L2 batches and ranked alternatives occur in serving as well as test, so composition forms are not novel.
- There are no new task forms, so SLB measures N1-level novelty (DEMO_DESIGN §4) plus retention of documented
  behaviour.

**Leakage risks.**
- **The hidden policies are in the public repository**, including each window's oracle bulletin
  (`dataset/environments/*/windows.json`, `servelearnbench/domains/*/rules.py`). Rules against reading `task.z`,
  `task.answer` or the bundle's `rules` are honour-based (`docs/methods.md`).
- For our base models there is **no pretraining contamination**: SmolLM2 (2024) and Qwen3 (2025) predate the
  release (2026-10). Agents and teams, however, can read the repository. Discovery runs on SLB are therefore not
  sealed, and a sealed variant needs regenerated policies, which is what DEMO_DESIGN's PolicyDesk generator
  provides.
- Pitch is graded by an LLM judge (GLM-5.3 Flash), so we exclude Pitch.
- Timestamps reveal stream position but not window boundaries.

**Damage to correct behaviour is real for memory too.** From `leaderboard.csv`, Blind → RAG Avg-F:

| model | Blind F | RAG F |
|---|---|---|
| Kimi K3 | 98.0 | 89.4 |
| GLM-5.3 | 95.3 | 87.6 |
| DeepSeek V4.1 Flash | 91.1 | 83.3 |
| GPT-5.6 Terra | 97.8 | 91.4 |

Retrieval in context interferes with documented behaviour by 6-9 points. The demonstration therefore has to
measure retention for the memory arm too, not only for the weight arm.

**Headline numbers** (from `leaderboard.csv`):
- Blind Avg-H is 12-15; Oracle is 93-98.
- RAG is 35-46; the best harnesses (CH, Prime) reach 58-73.

Learning from serving is far from solved even for frontier models.

**CPU with ≤ 1B models.**
- As shipped, no. The agent is a native tool-calling loop against an OpenAI-compatible endpoint (50 tool calls, 100
  turns, 256 k output tokens per episode). ≤ 1B models are unreliable tool callers, and multi-turn contexts are
  slow on one CPU thread (DEMO_DESIGN §9 has the measured costs).
- **SLB-Lite** makes it feasible:
  - **Prefetch.** Run the read-only lookups (`get_case_details`, `get_account_details`, `get_merchant_details`,
    `get_payee_details`, `read_docs`) deterministically into one prompt.
  - **Constrained choice.** The model selects among the valid decision strings (approve / deny:reason /
    escalate:reason; one per line for batches).
  - **Unchanged.** The serving streams, test sets and `engine/verifier.py` are used as they are.
- This changes the agent protocol, not the measurement, and it must be reported as "SLB-Lite".
- Banking and retail verification is rule-based and offline. No network is needed.

**Cost.**
- Published, per model over all 9 scenarios: Blind $7-207, RAG $56-2,602, Prime up to $2,930.
- Ours (Lite, 360M, fp32, 1 thread): about 2-5 CPU-hours per banking scenario per arm (DEMO_DESIGN §9).

**Why adopt.**
- It is the only published benchmark whose protocol matches the experiences we care about: outcome-only verified
  feedback; hidden knowledge that must be inferred; held-out tasks; a built-in retention slice; and policy revision
  and reversal.
- It has deterministic graders, a small footprint (14 MB data) and Apache-2.0 code, and it publishes frontier
  baselines.

**Limit.** It cannot by itself show "never-seen tasks". DEMO_DESIGN therefore pairs it with a generator that adds
novel compositions and task forms.

### 2. Continual-ARC — adopt its protocol now, the benchmark later

**Read:**
- the README in full (design, environment, frozen tests, share learned, learner API, verified-run rules);
- the paper's sections on design, metrics, Table 1 and limitations. I did not read the training-compute appendices
  (H, L).

**What it measures.**
- **The stream.** A lifetime stream of 25 ARC tasks × 8 fresh Re-ARC instances (200 rounds). Tasks recur after rests
  of about 30 instances, and a new task arrives every ~4 instances.
- **Actions.** On each instance the learner may buy demonstrations or submit an answer, with retries.
  - A solved instance costs (wrong answers + demonstrations); an unsolved one costs the full budget of 16.
  - Feedback is binary.
- **Frozen tests.** After the stream the learner is frozen and plays two tests from deep copies of its final state:
  - **seen**: 4 fresh instances × 25 stream tasks (memorisation);
  - **held-out**: 100 unseen ARC-AGI-1 evaluation tasks (generalisation).
- **Scores.** Each is the share of its **own reset's** spend that the learner saves. The reset is the same model and
  harness, wiped before each instance.

**Contextual vs parametric: the only benchmark that does this properly.**
- A learner is a black box with `reset / act / observe / end_round` plus `state / restore`. Weight updates, external
  memory, program libraries and prompting all play on one scale.
- Training compute is reported beside the score, never inside it.

**Results (Table 1):**

| learner | S_seen | S_held |
|---|---|---|
| harness notes (Qwen3.5-9B) | −0.01 | −0.01 |
| harness notes (GLM-5.3 Flash) | 0.12 | 0.00 |
| demonstration cache | 0.37-0.44 | −0.01 to −0.02 |
| program library | 0.65-0.81 | 0.03-0.05 |
| **LoRA weights trained by DAgger on Qwen3.5-9B, imitating GLM-5.3 Flash** | 0.57 | **0.29** (0.40 / 0.39 at 2 / 4 users) |

- This is the one published case I found of **weights beating memory on unseen tasks**.
- The weights were trained on a stronger teacher's demonstrations. That is a richer signal than outcome-only
  feedback, and it is not available to our demonstration.

**Never-seen tasks.** Yes, by construction (the held-out ARC evaluation set is never served).

**Leakage risks and the mitigations to copy:**
- Per-run salted task aliases, which stop the free lookup of a famous task id.
- Fresh generator instances, so no cached answer fits.
- Tests played from frozen copies, so nothing learned on one test instance reaches another.
- A private set of 50 unpublished rules for verified submissions.
- Restart determinism: "instance cost to the last digit, in a resumed process as in one never stopped".
- Not addressed: the public ARC tasks are likely in pretraining corpora.

**CPU with ≤ 1B models.** The harness runs, but ≤ 1B models are at floor on ARC grids (untrained Qwen3.5-9B solves
18-31 of 100 held-out tasks). A ≤ 1B result would be uninformative.

**Cost.** Verified runs of trained learners rent GPUs on Modal at $5-10,000 budgets.

**Why adopt the protocol.** Five elements of its design are exactly what the §15 demonstration needs, and
DEMO_DESIGN copies them:
- frozen post-stream tests from deep copies;
- learner vs own reset;
- paid feedback with retries;
- aliasing;
- restart determinism.

Adopt the benchmark itself when the lab can run ≥ ~2-9B models (GPU authorisation). Note that Qwen3-1.7B is
already in the shared cache.

### 3. CL-Bench (Continual Learning Bench) — borrow the metric, not the tasks

**Read:**
- the README;
- `src/interface.py` (`ContinualLearningSystem.respond`, `Observation`, `InstanceOutcome`);
- `src/tasks/schedules.py`;
- the task and system directories;
- the canary string;
- in the paper (HTML, first 100 k characters): the gain metric, domains, models, limitations and Table 1 costs.
  The Sales Prediction appendix was truncated.

**What it measures.** Online improvement across instances that share a latent structure, in six domains:
- codebase adaptation (19 SWE-bench-derived issues);
- blind spectrum monitoring (90 scans);
- cohort studies (20 instances);
- database exploration (40 questions, schema migration after question 20);
- exploitable poker (120 hands);
- sales prediction.

**The gain metric.**
- Per instance: g_t = r_t(stateful) − r_t(same system, stateless).
- Normalised: ĝ = (r̄_sf − r̄_sl) / (r_max − r̄_sl).
- Best system: 22.3 % normalised reward and 25.4 % normalised gain (Sonnet 4.6, naive ICL).
- "Naive ICL outperforms dedicated memory architectures on most tasks."

**Contextual vs parametric.** No. The limitations section says only context-based paradigms and no test-time
training were evaluated. The interface (`respond(query)` with feedback in the next query) would admit a weight
learner, and the stateless twin gives a clean own-reset baseline.

**Never-seen tasks.** No held-out split. Systems are scored on the stream itself, averaged over 5 rollouts with
permuted orders.

**Leakage risks.**
- Codebase adaptation uses public repositories (tablib, tenacity), a pretraining-contamination risk.
- A canary GUID is embedded in task files, which is good practice to copy.

**CPU with ≤ 1B models.**
- Poker, DB exploration (SQLite), cohort studies and spectrum monitoring need no Docker.
- Codebase adaptation and sales prediction do.
- The authors state the tasks need frontier-level capability, and sequences are tens of instances long. That is too
  hard for ≤ 1B and too short for 1,000-experience curves.

**Cost.** $7.6 (ICL, Gemini 3 Flash) to $62.8 (ACE, GPT-5.4) per full run.

**Take.** The stateful-minus-own-stateless gain is the right normaliser. DEMO_DESIGN reports it for every arm.

### 4. Continual Learning Exam (CLE) — not feasible here

**Read:**
- the repository README and `docs/evaluation.md`;
- the paper abstract and project page;
- the HF dataset cards' licence fields.

**What it measures.** Professional workflows built by 50+ experts:
- 120 tasks × 5 connected levels (89 roles, 12 domains).
- Passing a level unlocks the next, and files, state and accumulated experience carry forward.
- Human-authored rubrics are applied by an LLM judge (DeepSeek V4 Flash or GPT-6.1-Sol).
- Trial 1 allows one submission. Trial 2 adds the names of unmet rubric categories and one revision.
- "Gain" = Trial 2 − Trial 1 (median +5.3 pp over 17 configurations; best completion 47.67 %, Opus 5 in Claude
  Code).

**Contextual vs parametric.** No. The solver is a coding harness, and memory is its conversation plus
`/app/cle-memory/`. The gain is within-level revision, not learning across tasks.

**Never-seen tasks.** Each level is a new assignment that depends on earlier ones. This is the closest published
analogue of "a later, different task that needs the acquired knowledge". But carried-over files and memory cannot be
separated from learned knowledge.

**Leakage risks.** Rubrics and reference answers are gated and kept outside the solver workspace, which is good.
Grading depends on the LLM judge, and the published runtime pins its revisions.

**CPU with ≤ 1B models.** No:
- Docker + Compose (this container cannot run Docker);
- 30 GB per task;
- a Codex login for the solver;
- frontier-level professional work.

**Licence.** The repository has **no LICENSE file**. The datasets are "other / per-task-notice", and the full
packages require approval.

### 5. SkillLearnBench — not adopted

**Read:**
- the README and `evaluate_skills.py` (`_collect_specs`, `_build_one`, the subtask range);
- the task tree (e.g. `weighted-gdp-calculation-1..6`, with `solution/` directories);
- the paper's evaluation protocol and headline numbers.

**What it measures.**
- Skills (text plus scripts) are generated from **one seed instance** per task by four methods: one-shot,
  self-feedback, teacher-feedback and skill-creator.
- They are then used by a fixed frontier solver (Claude Sonnet 4.6) in Docker.
- Pass rates are deterministic. Skill and trajectory quality are judged by GPT-5-mini.
- Results: no skill 10.17 %, best method 31.08 %, human-written skills 74.50 %.

**Contextual vs parametric.** Contextual only. "Continual" means iterative refinement within a task, not a stream.

**Never-seen tasks.** Instances 2+ are held out from generation, but evaluation averages include the seed
instance. This is confirmed in the paper (Fig. 2c) and in the code: nothing in `_collect_specs` excludes `-1`.

**Leakage risks.**
- 17 of 20 tasks are adapted from SkillsBench (public).
- Human-authored skills and `solution/` directories ship in the repository.

**CPU with ≤ 1B models.** No: Docker is a hard requirement, the solver is a frontier model, and the tasks include
paper reproduction and security fixes.

**Cost.** The solver uses 390-727 k tokens per instance.

### 6. LifelongAgentBench — not adopted

**Read:**
- the README and configs (all experiments use 7-72B open models through HF or OpenAI clients);
- the `PreviousSampleUtilizationCallback`, which keeps the last k **correct** sessions: recency, not similarity, with
  restore-state support;
- in the paper: task counts, models, results, evaluation method and compute.

**What it measures.** Online accuracy over sequential DB (500 tasks, 22 SQL skills), OS (500 tasks, 29 Bash skills)
and KG (396 GrailQA tasks) streams. Checking is deterministic: SQL result or DB-state hash, an exit-code script,
SPARQL output.

**Key evidence for us.** In-context replay is a strong baseline at 8B. Llama-3.1-8B on DB:

| replayed samples | 0 | 1 | 4 | 16 | 64 |
|---|---|---|---|---|---|
| accuracy | 0.19 | 0.41 | 0.73 | 0.75 | 0.78 |

OS rises only 0.43 → 0.50. KG rises 0.28 → 0.35 and runs out of memory at 16+ samples.

**Contextual vs parametric.** Contextual only. Local HF models are supported, so a weight learner could be added.

**Never-seen tasks.** No held-out split.

**Leakage risks.** KG comes from GrailQA (public). DB tasks were generated by DeepSeek-R1.

**CPU with ≤ 1B models.** Not as shipped: MySQL / Ubuntu Docker, a SPARQL server, and A800 GPUs.

**Licence.** There is **no licence** in the repository or on the dataset card. Reading is fine; derivatives are
legally unclear.

### 7. StreamBench — optional sanity stream

**Read:**
- the README;
- `agents/base.py` (`__call__` + `update(has_feedback, **feedbacks)`; HF models supported);
- `benchmarks/base.py` (three feedback levels);
- `benchmarks/ddxplus.py`;
- the dataset card sizes.

**What it measures.** Prequential (online) accuracy on single-step streams with no, correctness or ground-truth
feedback.

**Contextual vs parametric.** No. The built-in agents are contextual.

**Never-seen tasks.** No held-out split.

**Leakage risks.** High for Spider, BIRD, HotpotQA, DS-1000 and GSM8K, which are public since 2018-2022 and very
likely in SmolLM2 / Qwen3 pretraining. Lower for DDXPlus (synthetic patients, 49 diagnoses).

**CPU with ≤ 1B models.** Yes, and cheap. A DDXPlus stream could serve as a smoke test of a weight learner's online
learning. It cannot show never-seen-task generalisation.

## Synthesis: what these benchmarks jointly establish, and what none of them measures

1. **Context is the bar, and it is high.** Wherever it was tested, simple context-based learning matched or beat
   dedicated memory systems:
   - naive ICL beats Mem0 and ACE (CL-Bench);
   - keeping context ≈ an explicit skill library (ContinualSkillBench);
   - replaying 4-64 correct trajectories takes an 8B model from 0.19 to 0.78 on DB (LifelongAgentBench);
   - BM25 RAG roughly triples Blind's Hidden score (SLB);
   - a demonstration cache saves 37-44 % on seen tasks (Continual-ARC).

   This agrees with the lab's own result: CAM's neural learning never beat retrieval of the same verified
   experience (0/30, `cam_rehab/INTEGRATION_REPORT.md`).

2. **Weights have been tested three times, with a consistent pattern.**
   - (a) Training from outcome-only serving feedback **failed for lack of successful trajectories** (SLB D.5, 14-32B).
   - (b) Weights trained on a stronger teacher's demonstrations **beat every memory system on unseen tasks**
     (Continual-ARC: S_held 0.29-0.40 vs ≈ 0), but not on memorisation, where a program library or cache is as good.
   - (c) Weights **added a little on top of context** (ICL + GRPO 51.6 % vs ICL 49.4 %, Qwen3.5-9B, 2611.19700).

   The common pattern: weights pay off on **generalisation to unseen tasks**, when the **training signal is rich
   enough**, and **in addition to** context, not instead of it. That is where the §15 demonstration should look.

3. **Almost every benchmark tests new instances of rules it has already shown.** Only Continual-ARC (held-out
   tasks) and, partly, CLE (ladders), AhaBench (held-out inputs) and AgentCL (controlled compositional streams) test
   transfer. A benchmark scored only on fresh instances of seen rules is exactly where retrieval and caching are
   strongest. It cannot show "intelligence beyond memory" even in principle. Separating memorisation from
   generalisation needs **frozen post-stream tests whose novelty is guaranteed by construction**.

4. **None of them separates contextual from parametric gains at ≤ 1B on CPU.** No published benchmark reports
   retrieval-on vs retrieval-off inference for a weight learner. Only Continual-ARC puts both kinds of learner on one
   scale, and it is at floor for ≤ 1B models. We have to build the separation ourselves, on a published anchor.

5. **Measurement practices to copy:**
   - score each learner against **its own reset** (CL-Bench gain, Continual-ARC reset);
   - evaluate from **frozen copies**, so test tasks cannot update the learner;
   - **charge for feedback** (attempts, demonstrations);
   - keep the hidden policy **out of the learner's process** and out of anything a team can read (SLB ships it,
     which is acceptable only for discovery);
   - split **Hidden vs Fully-Specified** so damage to correct behaviour is visible, including damage caused by
     retrieval itself (SLB F drops 6-9 points);
   - salt task aliases and embed a canary.

## Recommendation

**Adopt now:**

1. **ServeLearnBench, banking L1 / L2 then retail L1 / L2, through the SLB-Lite adapter.** This is the external,
   published Tier-4 anchor for every candidate:
   - report Hidden and Fully-Specified scores per window;
   - report retrieval-on and retrieval-off;
   - include a restart.

   **Pin:** commit `57aa919b5ae71d60c38a7ed559262447406f1e8b`, the dataset fingerprints, and `slb verify`. Exclude
   Pitch (LLM judge).

   It is right because its feedback is the realistic kind (outcome only, hidden policy), it measures retention of
   correct behaviour, and it runs offline with deterministic graders and a permissive licence. Its weakness (N1
   novelty only) is covered by item 2 and by DEMO_DESIGN's generator.

2. **Continual-ARC's protocol, adopted into the core demonstration (DEMO_DESIGN):**
   - frozen seen and held-out tests from deep copies;
   - reset-relative savings;
   - paid retries;
   - aliases;
   - restart determinism.

   Adopt the benchmark itself, with the main-branch commit pinned, as soon as a ≥ 2B model can be run. It is the
   only published place where weight learners and memory learners meet on unseen tasks.

**Do not adopt as benchmarks:**
- CLE: infeasible here; no licence file.
- SkillLearnBench: solver-bound; the seed instance is in the evaluation.
- LifelongAgentBench: no licence; Docker.
- CL-Bench: at floor for ≤ 1B; no held-out split. Use its gain metric.
- StreamBench: contaminated; no held-out split. Optional DDXPlus smoke test.
- Evo-Memory, AhaBench, ContinualSkillBench, AgentCL: no code.

**Proposed for the coordinator.** Record benchmark versions as `{name, arXiv id + version, repo, commit, dataset
revision, adapter version}` in every LOG.jsonl `config`.
