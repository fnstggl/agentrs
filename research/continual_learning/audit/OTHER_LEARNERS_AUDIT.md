# AUDIT-2: every learner in the repository except `cam_live`, audited against DIRECTIVE Part 1 §2

Auditor: AUDIT-2 (CLR lab), 2026-12-08. The audit was read-only. Nothing outside `research/continual_learning/audit/` and
`kb/` was written. No GPU was used. All runs used `taskset -c 48-55,96-103` with 4 threads.

**Code anchors**
- Main code: commit `c8db8c48a`. `git diff c8db8c48a HEAD` is empty for `src/`, `docs/`, `results/`, `superlearner/` and
  `crucible/`, so every line number is also valid at the worktree HEAD.
- Crucible 5 (C5) branches: `origin/feat/crucible-5-complete` (629584a22), `origin/feat/crucible-5-recovered`
  (79827475f) and `origin/c5c/w3b-*`.
- Crucible 6 (C6): branch `origin/feat/crucible-6-universe`. Code was read at `e44b251e` (2026-12-08 09:51Z). At the
  latest tip read, `8004e13fb` (10:17Z), `crucible6/src` is unchanged and the decision log has one new entry, D6-88.

**Path abbreviations:** `AR/` = `src/agentrs/`, `SL/` = `superlearner/src/superlearner/`, `CU/` = `SL/cam_unified/`,
`CR/` = `crucible/src/crucible/`, `C6/` = `crucible6/src/crucible6/`.

**Evidence tags** follow README rule 5. In addition:
- `[DOC path:line]` = what a document claims.
- `(re-checked)` = the lead auditor personally re-read the code or re-computed the number. Every other code citation
  comes from one of five read-only sub-audits briefed by the lead.

Evidence scripts are in `audit/aud2_scripts/`.

---

## 0. Executive summary

1. **No learner demonstrates retention on genuinely held-out tasks.** 13 learner lines were audited. None is a
   cumulative parametric learner that has been shown to retain capability on tasks it was not trained on.
   - The best retention evidence is the Superlearner CAM's rehearsal lifetimes: 92%/94% (2 seeds) against 66%/65% for
     naive fine-tuning on an "independent check" [EMP-src superlearner/docs/experiments/continual_lifetime.json]. It
     is task-aware (rehearsal and replay are sampled by arm label). "Held-out" means new seeds and worlds of the same 8
     task arms, and 4 of the 112 "untouched" check tasks overlap a meta-search test set.
   - CAM 2.0: 73% plain vs 88% with a replay anchor, single seed, in-distribution instances [DOC docs/CAM2_EXPERIMENTS.md §5].
   - Crucible 6 L4-T passed level 0→1 *forward* transfer (PT-FT 45.94 vs scratch 0.10, 5/5 seeds, 128 sealed worlds).
     It never re-evaluated the source level, so backward transfer and forgetting are unmeasured. Contract v4 §7.4 says
     "Forgetting of the training split is reported (L6 later)", i.e. it defers the forgetting report to the
     not-started L6 (re-checked).
2. **Learning is parametric everywhere, usually beside a frozen pretrained model.**
   - What changes is ordinary Adam/AdamW over all trainable parameters, sometimes with on-policy PPO.
   - Pretrained LLMs are frozen (fingerprinted) in CAM-hybrid, CAM 2.0, CAM Unified, and Superlearner CAM architecture A.
   - The only LLM that was fine-tuned in an executed run is the original platform's Pythia-14M (full fine-tuning,
     `lora: null`). The Superlearner Qwen3-0.6B backbone variants also ran: LoRA, top-4 and full, 1–2 seeds.
   - Fast "in-context" adaptation exists as non-gradient state: GRU/RSSM latents, exact NIG/Kalman layers in CAM7 and CAM
     Unified, ridge/ALPaCA posteriors in C4/C5 `model_based`.
3. **Episodic retrieval wins against matched baselines only where the parametric learner fails outright.**
   - C6 L2 development gate: k-NN over the learner's own transition store scores P = −0.855. Persistence scores −0.886.
     The parametric prediction heads score −1.35 to −1.47, *below uniform* (−1.386) (re-checked).
   - Superlearner: turning memory on at evaluation for the same weights helps (+7/+6 points; PIT `build` +50, 2 seeds).
     But a core *trained* with memory ends 25.4 points [−41.5, −10.3] below one trained without it.
   - CAM Unified's retrieval accuracy is 0.0 in all conditions (chance 0.25).
   - CAM 2.0 memory was never ablated. The original platform's `EpisodicMemory` and `SkillLibrary` were never used in a
     reported run (re-checked).
4. **Outcome verifiers are environment-side in every line.** No learner grades its own reported success. But
   independence is procedural: the same process or uid, in-process evaluation, the training reward equal to the metric.
   Only C6 L2 P-scoring runs the learner in a uid/Landlock/seccomp jail. Confirmed leak channels:
   - The Superlearner env hub returns evaluation-episode summaries (success, progress, return) to the learner process
     (re-checked).
   - C5 `MechExperienceEnv` publishes `task.id` = `family:seed`. From it the hidden mechanism can be rebuilt exactly,
     regime switch included (re-checked code; demo script).
   - CAM v1/v2 put a `FAM_<family>` task-id token in the input. The negotiation TARGET token correlates ρ = 0.75/0.84
     with hidden counterparty parameters.
   - Superlearner goal text is constant per arm, so it acts as a task id.
   - C6 observations carry no law parameters: a swap test gave identical observations. But any in-process learner can
     reach hidden parameters through the call stack (demonstrated).
5. **Plasticity was measured only in the Superlearner CAM, and the measurement contradicts its own documentation.**
   - Under naive training the 40-step probe loss rose from 2.45 to 3.09 (chance 4.98) and the effective rank of the
     state fell from 4.14 to 2.89. With rehearsal it was stable or improved (rank 3.97→4.56) (re-checked).
   - The docs nevertheless headline "No loss of plasticity in six phases" [DOC superlearner/docs/CONTINUAL.md:27].
   - CAM Unified's plasticity monitor cannot see the core's SwiGLU FFNs (`w13/w2` vs `w1/w2/w3`).
   - Nothing else measures dormant units, rank or relearning speed.
6. **Forgetting caused by a fully fine-tuned shared network was measured once, in the original platform.**
   - Content-generation training of the MiniWeb policy network raised MiniWeb imitation NLL from 2.114 to 3.50–3.63
     (seed 0) and from 2.474 to 3.02–3.20 (seed 1), *despite MiniWeb rehearsal* (re-checked,
     `results/content/content_*_s*.json`).
   - The MiniWeb behaviour-cloning stage itself had already driven general-text perplexity of Pythia-14M to 78k (seed 0)
     and 503k (seed 1); the claimed pretrained value is 114.
   - This is the clearest in-repo evidence of catastrophic interference.
7. **Representation drift is unmanaged wherever representations are stored.**
   - CAM 2.0 memory rows store detached core features `f` from the weights at write time, and keys are recomputed from
     them by the current `mem_key` (re-checked).
   - CAM Unified memory keys come from random-init target encoders that are never synced, because
     `memory_sync_every=None`.
   - Superlearner `EpisodicMemory` goal vectors are never re-encoded.
   - C6 `learn/count.py` hashes observation minus a running mean.
   - Stores that keep raw inputs and re-encode them do not drift: Superlearner rehearsal, CAM v1, and CAM 2.0/v2 replay.
8. **Documentation overstates the evidence in every line.** The register in §4 lists 71 discrepancies. Among the most
   consequential:
   - CAM Unified's own checker prints "CLAIMS INCONSISTENT WITH EVIDENCE" (0/147 engineering-complete). The world-model
     EMA target is never updated, and the retriever query never gets a gradient.
   - The Superlearner "uniform" rehearsal reservoir replaces an existing entry with probability cap/(cap+1) ≈ 0.99
     (re-checked).
   - The original platform's continual loop "evaluated against … regression families" had an empty regression suite.
     Its "forgetting 0" is trivially true, because no candidate changed any greedy decision (re-checked).
   - CAM 2.0's limitations doc says next-feature R² is negative, while its experiments doc reports 0.14–0.30.
   - No raw result files are committed for CAM v1/v2/hybrid, CAM 2.0, CAM 6.1 or CAM 7.0 (`runs/` is gitignored), so
     their headline numbers cannot be verified.
9. **Stage 8 is feasible on C6, with conditions.** Details are in `audit/crucible_for_stage8.md`.
   - C6 worlds are a pure function of (config, seed) on numpy only. Generation takes 9–26 ms; a step costs about 1 ms.
   - The C6 L2 prediction-query evaluator supplies exact targets, and there is a replay-plus-invariants verifier.
   - The recipe was rerun independently by the lead: params_hash `80943834c5dfac0f`, 147 ticks, replay verified,
     448 queries.
   - Constraints: no LICENSE anywhere (internal use only), and an in-process import leaks hidden parameters, so a
     process boundary is required.
   - C4/C5 mechanism worlds are a cheaper numpy-only fallback. Their mechanisms are shared only at the motif level.

---

## 1. Inventory of learners audited

| # | learner (package) | docs | committed raw results? | audited by |
|---|---|---|---|---|
| L1 | Original agentrs platform: Pythia-14M LM policy, LM world model, critic, MPC planner, BC/PPO/imagination (`AR/models`, `AR/training`, `AR/planning`, `AR/memory`) | docs/experiments.md, docs/status.md, docs/architecture.md | yes: `results/final`, `wm_study`, `content*`, `tuning`, `pilot` | lead |
| L2 | Continual orchestrator, actor/learner/evaluator processes (`AR/training/continual.py`) | docs/status.md Phase 7, docs/experiments.md | yes: `results/continual/continual_report.json` | lead |
| L3 | Live temporal world model (HN/Bluesky prequential forecasting, `AR/live`, `AR/temporal`) | docs/live_learning.md, docs/temporal_learning.md | partly: `results/live/snapshot_2026-11-10.json`, `results/temporal/*` | lead (brief) |
| L4 | CAM v1 (`AR/cam/{model,learner,train,runtime}.py`) | docs/cam.md | no (`runs/` gitignored) | sub-audit |
| L5 | CAM v2/v2.1 RSSM + dream, CAM-hybrid with frozen Qwen3 (`AR/cam/v2`, `AR/cam/hybrid`) | docs/cam2.md, docs/cam_hybrid.md | no | sub-audit |
| L6 | CAM 2.0, frozen Qwen3-1.7B + 65M CAM + outer search (`AR/cam2`) | docs/CAM2_*.md | no (`runs/cam2` absent on disk) | lead |
| L7 | Pure-CAM "superlearner" (`AR/sl`) | docs/superlearner.md | no (`runs/sl`) | sub-audit (brief) |
| L8 | Superlearner CAM: 19.7M controller, 1.06M WM, optional Qwen3-0.6B backbone (`SL/cam`, `SL/algo`, `SL/continual`, `SL/train`) | superlearner/docs/CONTINUAL.md, STATUS.md, RESULTS.md, LIMITATIONS.md | yes: `superlearner/docs/experiments/*.json` | sub-audit + lead spot checks |
| L9 | Meta-Researcher (`SL/meta`) | superlearner/docs/META_RESEARCHER.md | yes (`meta_continual/`, `exp_e_meta.json`) | sub-audit |
| L10 | CAM 6.1 (`SL/unified`) and CAM 7.0 (`SL/cam7`) | superlearner/docs/CAM61_RESULTS.md, CAM7_RESULTS.md | no ("git-ignored, ephemeral") | sub-audit |
| L11 | CAM Unified: 80.7M (dev) to 1.47B (dom) core + heads on frozen Qwen3 (`CU/`) | superlearner/docs/CAM_UNIFIED_*.md, COMPLETION.json | yes: `superlearner/docs/evidence/**` | sub-audit + lead spot checks |
| L12 | Crucible 4/5 learners: `ppo_gru`, `model_based` (ALPaCA), `meta_np`, `evo_probe`, A2C Lifetime, Pricing/Ad, `ReferenceLearner`, SPSA/PG, C5-only ToolValue/PolicyGroup (`CR/`) | crucible/docs, /workspace/crucible5-audit | yes: `crucible/docs/**/ow_*.json` | sub-audit + lead spot checks |
| L13 | Crucible 6 learners: random, frozen, recurrent PPO, PPO+RND, PPO+count, PopLearner/DP, predictive PopLearner (L2 "world model") (`C6/learn`) | crucible6/docs/{DECISION_LOG, EXPERIMENT_REGISTRY, ACCEPTANCE_MANIFEST} | yes: `crucible6/evidence/raw/**` | sub-audit + lead spot checks |

**What `crucible/` at c8db8c48a actually is.** Its tree is byte-identical to `db7081014` (Nov 26). That is Crucible 4.0
plus partial C5 code. Its status docs and `pyproject` still say 4.0/0.4.0, but `load_all_modules()` imports the v5
packages [CODE CR/__init__.py:5-6,31-35@c8db8c48a].

The most complete C5 is `origin/feat/crucible-5-recovered` (79827475f). It merged all 18 `c5c/w3b-*` branches on Dec 6.
The earlier audit's "16 unmerged branches" (/workspace/crucible5-audit, written 02:23) is therefore stale.

---

## 2. Cross-learner matrix (DIRECTIVE §2 questions)

Legend:
- "P" = parametric, "E" = episodic store used at decision time, "C" = contextual (recurrent state or prompt),
  "F" = non-gradient fast state (closed-form posterior).
- "HO-retention" = retention measured on genuinely held-out tasks.

| learner | trainable / changed by experience | type | memory vs matched baseline | outcome verifier | HO-retention | plasticity measured | known leaks |
|---|---|---|---|---|---|---|---|
| L1 platform | 3 separate fully fine-tuned Pythia-14M nets (policy, WM, critic) | P + C (prompt history) | memory never used in a run | MiniWeb server-side verifier | no; unseen families 0–6% for every config | no | none found (prompt has no family id) |
| L2 orchestrator | policy (PPO, 1 update/cycle), WM, critic | P | – | same | no (regression suite empty) | no | gate reuses one fixed val task set every cycle |
| L3 live WM | Pythia-14M trunk + hazard heads, 47 updates | P | – | real platform outcomes, prequential | n/a | no | n/a |
| L4 CAM v1 | all 12.82M | P + C | no retrieval exists | env verifier | no data | no | `FAM_` token; TARGET correlates with hidden params |
| L5 CAM v2/hybrid | 21.5M (v2), 20.5–23.7M (hybrid, LLM frozen) | P + C (+ training replay) | no retrieval | env verifier | no data | no | as L4; Go-Explore restores hidden snapshots during training |
| L6 CAM 2.0 | 65.24M CAM; Qwen3-1.7B frozen | P + E + C | never ablated | MiniWoB/AppWorld official verifiers | locked test only: 0.083 vs frozen LLM 0.208 | no | none found; VAL families used for selection and reported as "never-trained" |
| L7 pure-CAM SL | GRU, per-trial KV memory, head bank | P + C | not audited | – | – | – | family-qualified hashing, per-family heads |
| L8 SL CAM | 19.7M controller + 1.06M WM (+ backbone variants); 14B generator frozen | P + E (weak) + C | eval-time memory on: +7/+6 pts; trained-with-memory: −25.4 [−41.5, −10.3] | Crucible `GoalVerifier` inside the learner's worker process | no (same 8 arms); in-distribution 92/94% rehearsal vs 66/65% naive | yes: probe loss up, rank down under naive | eval success returned to learner; arm-constant goal text; oracle teacher demos |
| L9 Meta-Researcher | 5-MLP surrogate refit per experiment; code edits | P (surrogate) | – | hub results file | – | – | sees hub eval results |
| L10 CAM 6.1 / 7.0 | 3.56M / 0.53–3.35M | P + F (NIG) | 6.1 memory test failed (doc) | Crucible private reference | no (6.1 held-out −0.066 vs `model_based` +0.170, doc only) | no | family labels used for replay |
| L11 CAM Unified | 59.2M trainable (dev); 1.47B (dom, never trained: OOM) | P + F + E | accuracy 0.0 in all 3 conditions (chance 0.25) | environment evaluators; selfeval/ not wired | none (U-X3 only reached `prepare`) | tools exist but cannot see the core FFNs | upstream `rapid:<family>#<seed>` in archive ids |
| L12 C4/C5 | 1.4k (`model_based`) to 286k (`meta_np`); LLM frozen | P + F | no retrieval memory exists | private CRN-oracle evaluator | forgetting tests only on near-zero gains | no | `MechExperienceEnv` task id → exact hidden mechanism |
| L13 C6 | 267k (PPO) to 1.28M (predictive Pop) | P + C (+ count table) | k-NN −0.855 beats every head (−1.35..−1.47) | sealed salts, replay attribution; L2 jailed | no (L4-T forward only) | indirect only | declared hidden-derived sensors; in-process reach |

---

## 3. Per-learner findings

Each learner is answered against DIRECTIVE §2 (1 trainable, 2 what changes, 3 type, 4 gradients, 5 interaction,
6 drift, 7 memory vs baseline, 8 evaluator, 9 held-out retention, 10 plasticity, 11 privileged information). Items not
listed were not answerable from code or results.

### 3.1 L1 — original agentrs platform (Pythia-14M policy, world model, critic, MPC)

1–2. **Separate networks, fully fine-tuned.** Three separate `LMBackbone` instances, one each for the policy, world model
   and critic [CODE AR/models/policy.py:45-51; AR/models/world_model.py:122-133; AR/models/critic.py:37-47@c8db8c48a]
   (re-checked).
   - Every executed run used `EleutherAI/pythia-14m` with `lora: null`, i.e. full fine-tuning [EMP-src
     results/final/v2_C_s0.json `config.policy.backbone`] (re-checked).
   - LoRA exists only in GPU configs that were never run [CODE AR/models/backbone.py:134-138; configs/models/research_qwen3.yaml:7].
   - docs/CAM2_ARCHITECTURE.md §1.1 describes this line as "with LoRA" (discrepancy D-L1-1).
3. **Parametric plus a prompt context.** The prompt holds the goal, history and inferred section
   [CODE AR/agent/belief.py:74-95] (re-checked).
   - `EpisodicMemory` (SQLite, hashed bag-of-words) [CODE AR/memory/episodic.py:1-8,28-36] and `SkillLibrary` are wired
     into `run_episode(memory=...)` [CODE AR/agent/runtime.py:126-127].
   - No experiment passes a memory; the only instantiation is a unit test [CODE tests/unit/test_data_infra.py:137]
     (re-checked by grep).
4. **Gradients.** The policy log-probability is exact over a validated candidate set [CODE AR/models/policy.py:1-12,54-62].
   - World-model loss = diff NLL + bootstrap-masked ensemble BCE on a *shared* trunk [CODE AR/models/world_model.py:156-168].
   - The critic uses BCE on MC/TD(λ) targets [CODE AR/models/critic.py:56-58].
   - No gradient crosses components.
5. **Interaction.** The MPC planner proposes the top-K actions by π, scores them with the world-model heads plus sampled
   diffs, takes the critic value at leaves, and selects by Q − λU + β log π [CODE AR/planning/mpc.py:1-18,43-63]. The
   world model is used only at decision time; it never trains the policy except through imagination.
6. **Drift:** none from storage. Replay stores raw transitions as text.
7. **Memory/planning vs baselines** [EMP-src results/final/*.json; DOC docs/experiments.md:56-71]:
   - planning on identical weights changed validation by +0.025/+0.025, test by −0.025/0.000, unseen families by 0/0;
   - imagination had no effect;
   - memory was not measured.
8. **Evaluator.** MiniWeb's server-side verifier [DOC docs/status.md:12-24]. The critic "is never used as the verifier"
   [CODE AR/models/critic.py:3-4].
9. **Genuinely held-out tasks.** There are 4 unseen families with disjoint vocabulary, and every configuration scores
   0–6% on them [DOC docs/experiments.md:24-26]. On these families the world model's event NLL is worse than a frequency
   baseline: 0.558 vs 0.309 (re-checked, `results/wm_study/eval_pipeline_wm14m_s0.json`).
   - **Forgetting was measured once:**
     - Content-RL training of the shared policy network raised MiniWeb imitation NLL 2.114→3.504–3.626 (s0) and
       2.474→3.024–3.196 (s1), and MiniWeb success fell 0.30→0.25 (s0) and 0.45→0.30–0.35 (s1). This happened despite
       MiniWeb rehearsal [EMP-src results/content/content_{B..E}_s{0,1}.json] (re-checked).
     - Success here is measured on 20 tasks (2 per family), so one step is 0.05.
     - The MiniWeb behaviour-cloning stage had already destroyed general-language modelling: perplexity at the start of
       content training was 78,349 (s0) and 502,882 (s1), against a claimed 114 for pretrained Pythia-14M
       [EMP-src same files `start/lm_perplexity`].
10. Plasticity: not measured.
11. **Privileged information:** none found. The belief prompt has no family or task id [CODE AR/agent/belief.py:78-95];
    the teacher uses "public info only" [DOC docs/status.md:25].
    - The imagination uncertainty filter never triggered. Its threshold is 0.08 while the ensemble spread is about 0.01
      [DOC docs/status.md:66-69], because the "ensemble" is 5 bootstrap heads on one shared trunk
      [CODE AR/models/world_model.py:94-119]. That design under-represents epistemic uncertainty [HYP].

### 3.2 L2 — continual orchestrator (`AR/training/continual.py`)

The design is sound on paper:
- the actor runs the promoted checkpoint in a separate process;
- the learner ingests Parquet shards with historical replay;
- the evaluator runs in a separate process with a `PromotionGate`;
- rollback is supported
[CODE AR/training/continual.py:1-15,65-118,134-200].

Executed: 6 cycles from the seed-0 BC policy [EMP-src results/continual/continual_report.json] (re-checked):
- Actor success per cycle was 0.344, 0.281, 0.250, 0.344, 0.156, 0.344.
- In every cycle the candidate's `by_family` vector equalled production's exactly (success 0.333 on n=15), and the
  candidate was promoted with "improved by +0.000". The greedy policy's decisions on the 15 gate tasks never changed.
- **The regression suite was empty throughout.** `regression_families = mastered` is built from completed curriculum
  stages, and the stage stayed 0 [CODE AR/training/continual.py:242-246].
- "mean_forgetting 0" is computed from the same 3-task-per-family `val` set each cycle
  [CODE AR/training/continual.py:104,252-254]. With identical decisions it is 0 by construction.
- The gate reuses the identical `task_set("val", …, n_per_family=3)` every cycle [CODE AR/training/continual.py:104]: a
  selection set, not a sealed one.
- The gate threshold `max_family_regression=0.2` [CODE AR/checkpoints/registry.py:36] sits below the per-family
  resolution of 1/3.

### 3.3 L3 — live temporal world model (brief)

- It updates a Pythia-14M trunk in place from real post outcomes: 47 updates, 1,740 optimizer steps
  [EMP-src results/live/snapshot_2026-11-10.json] (re-checked). Scoring is prequential against a stratified baseline.
- Windowed results [DOC docs/live_learning.md:178-191]:
  - after warm-up, Bluesky Brier 0.0893 vs 0.0970;
  - after the feature change, worse than the baseline: 0.0882 vs 0.0740, skill −0.19.
- The snapshot's "overall" skill of +0.36 includes the period when the baseline had not warmed up, so it should not be
  quoted as the result [EMP-src snapshot `scores.overall`] (re-checked).
- No retention or forgetting is measured.
- This is the repo's only learner that does persistent online weight updates on a non-stationary real stream. It is
  relevant to the restart experiment of §16, but has no retention evaluation.

### 3.4 L4 — CAM v1 (`AR/cam`)

1. 12,822,625 parameters, all trainable; V=142 [EMP-ours aud2_scripts/cam1/cam1_params.py; DOC docs/cam.md:19].
2. One AdamW over everything after each collection of ≥4096 steps. There is a rollback-to-best rule [CODE AR/cam/train.py:110,294-298].
3. Parametric plus a within-episode GRU belief. On-policy data is discarded after each update [CODE AR/cam/learner.py:189].
4. **One summed loss** (PPO + value + success + steps + world-model terms) through the shared embedding and belief
   [CODE AR/cam/learner.py:212-234]. The embedding is tied to the decoder, and tokens N0–N20 serve both as action
   levels and as observation bins, so the policy gradient reshapes the observation embeddings
   [CODE AR/cam/model.py:98-101,196-197].
5. **The dynamics head is auxiliary.** It is used to act only in an evaluation-only planner, which conditions on a fixed
   48 h Δt while training uses real Δt (≈4,368 h per product episode) [CODE AR/cam/runtime.py:168-172,222-249,239; AR/cam/learner.py:90].
6. No drift from storage.
7. No retrieval exists.
8. Environment verifiers [CODE AR/cam/envs/negotiation.py:148-151; AR/cam/envs/product.py:243-245].
9. Single seed. The bizdev transfer sets `heldout_families=[]` [CODE scripts/cam_transfer.sh:21]. **No result files exist.**
10. Not measured.
11. **Leaks:**
    - a `FAM_<family>` token is prepended to the observation and goal [CODE AR/cam/runtime.py:145-147];
    - the negotiation TARGET is U(0.72, 0.9) × best_possible, which depends on hidden w_c and r_c
      [CODE AR/cam/envs/negotiation.py:53-55,107]. Spearman(target, best_possible) = 0.748 (train) / 0.841 (test),
      n=1500 each [EMP-ours aud2_scripts/cam1/cam1_leak.py];
    - `cam/audit.py` checks only reward orderings, not information leaks [CODE AR/cam/audit.py:310-341].

### 3.5 L5 — CAM v2 / v2.1 and CAM-hybrid (`AR/cam/v2`, `AR/cam/hybrid`)

1–2. **Sizes and optimizers.**
   - v2: world model 14.66M, actor 2.54M, critic 4.31M, total 21,503,165 trainable, plus 3.52M Polyak targets
     [EMP-ours cam1_params.py; CODE AR/cam/v2/model.py:120-147].
   - Separate AdamW per group, plus SAC α [CODE AR/cam/v2/learner.py:193-199].
   - Hybrid: Qwen3 frozen and fingerprinted [CODE AR/cam/hybrid/semantic.py:44-46,68-73]. The bridge is trained only by
     world-model losses [CODE AR/cam/v2/model.py:73-77,129]. Trainable totals: 20.54M (0.6B), 23.69M (4B, hidden size
     assumed).
3. Parametric plus latent state. The replay (FIFO + protected reservoir) and the Go-Explore archive are training-only;
   nothing is retrieved when acting [CODE AR/cam/v2/data.py:149-164,215-260].
4. **Gradient boundaries are real.** Actor and critic see detached features [CODE AR/cam/v2/learner.py:283-284]. Dream
   uses a no-grad world model with a score-function actor [CODE AR/cam/v2/dream.py:64-71,129-162].
6. **Drift.** Actor and critic inputs change with every world-model step. The c_min truncation ratio mixes new-feature
   current log-probabilities with old-feature behaviour log-probabilities [CODE AR/cam/v2/learner.py:253,295-297]. In
   hybrid PPO, 16 world-model steps run between collection and the actor's next use [CODE AR/cam/v2/train.py:319-356].
9. `bizdev_from_awr` monitored negotiation/product during bizdev training, but **no numbers exist**.
11. **Leaks.**
    - The same `FAM_` token. The parser and LLM front-ends inject it from ground truth [CODE AR/cam/v2/collector.py:157,171,183].
    - Go-Explore restores simulator snapshots with hidden state during training [CODE AR/cam/v2/collector.py:98-107].

### 3.6 L6 — CAM 2.0 (`AR/cam2`)

1. **Size.** 65,242,894 trainable fp32 parameters next to a frozen Qwen3-1.7B [DOC docs/CAM2_ARCHITECTURE.md §2.3]. The
   components are listed there: integration 20.3M, core 8.4M, memory 1.1M, heads 8.2M, LLM control 3.7M, world model 23.6M.
2. **Updates.** Recurrent PPO over whole episodes. The world-model auxiliary loss uses stop-gradient targets
   [CODE AR/cam2/learner.py:281-292]. An assertion checks that parameters change [CODE AR/cam2/learner.py:402].
   - The text-token gradient flows through the frozen LLM into CAM's control vectors only
     [CODE AR/cam2/learner.py:215,260-265].
3. **Parametric, episodic and contextual.**
   - `EpisodicMemory` is a 50k-row fp16 ring of [f.detach(), return-to-go, success, time]
     [CODE AR/cam2/model.py:76-118,226-228] (re-checked). It is written only during training [CODE AR/cam2/trainer.py:269-280].
   - Top-k selection is no-grad [CODE AR/cam2/model.py:200-216].
   - `mem_q`/`mem_key` get gradients only through soft attention over the k retrieved rows [CODE AR/cam2/model.py:241-244].
6. **Representation drift is not handled.** Stored rows hold core features `f` produced by older weights. Keys are
   recomputed from those stale rows by the current `mem_key` each retrieval [CODE AR/cam2/model.py:208-211]. There is
   no re-encoding or versioning (re-checked).
7. **Memory was never ablated.** No config sets `mem_k: 0` [CODE configs/cam2/*; AR/cam2/model.py:49]. The limitations
   doc says so [DOC docs/CAM2_LIMITATIONS.md "Episodic memory … not ablated separately"].
8. Rewards come from MiniWoB/AppWorld's official verifiers. Evaluation asserts no memory writes and an unchanged checksum
   [CODE AR/cam2/trainer.py:403-411].
9. **Retention.** Phase A (8 families) → phase B (8 other families): old-family retention 73% (plain) vs 88% (replay
   anchor), at a cost of ~40% of the new-family gain. Single seed; evaluated on val-seed instances of the *trained*
   families [DOC docs/CAM2_EXPERIMENTS.md §5]. Genuinely held-out: on the locked test of 6 unseen families CAM scores
   0.083, against 0.208 for the frozen LLM alone [DOC docs/CAM2_EXPERIMENTS.md §6].
   - **None of these numbers can be verified.** `runs/cam2` does not exist on this host; only figures are committed.
10. Not measured.
11. No task id in `StepInput` [CODE AR/cam2/featurize.py:3,49-68]. However, the "6 held-out VAL families (never trained
    on)" were used for outer-search selection, so they are not held out from selection.

### 3.7 L7 — pure-CAM "superlearner" (`AR/sl`, brief)

- GRU belief with a per-trial key/value ring memory, cleared between trials [CODE AR/sl/model.py:135-139,178-190].
- World and family identity enters through family-qualified hashing and a per-family head bank with a familiarity gate
  [CODE AR/sl/model.py:45,153-156,257-273; DOC docs/superlearner.md:16]. That is task information in the architecture.
- Results are under `runs/sl` and not committed. Not audited further.

### 3.8 L8 — Superlearner CAM (`SL/cam`, `SL/algo`, `SL/continual`)

1–2. **Components and optimisation.**
   - `CAMController` has 19,667,591 parameters (input 4.81M, encoder 10.65M, recurrent 2.22M, policy 1.77M, critic
     0.22M) [EMP-src superlearner/docs/experiments/continual_lifetime.json `params`].
   - `WorldModel` 1,057,166 [CODE SL/cam/worldmodel.py:31-45].
   - Optional Qwen3-0.6B text backbone: LoRA 1.02M, top-4 blocks 62.9M, or full [CODE SL/cam/backbone.py:110-128].
   - One AdamW with per-group learning rates [CODE SL/algo/continual.py:144-162]. Updates come from PPO, success replay,
     behaviour cloning on scripted-teacher demonstrations, and end-of-phase consolidation
     [CODE SL/algo/ppo.py:137-283; SL/algo/continual.py:339-434].
   - EWC/L2 anchors cover only the controller, not the WM or backbone [CODE SL/algo/continual.py:185-187,437].
3. **Episodic memory.** Top-3 by goal-vector dot product + 0.05·success [CODE SL/cam/memory.py:86-95] (re-checked).
   Retrieved items become context items, argument options and a head feature [CODE SL/cam/agent.py:501-518,549].
4. **Gradients.**
   - The trunk `z` is shared by policy, value, success head and world model; the critic is detached only with
     `detach_critic` [CODE SL/cam/batch.py:153-155].
   - The WM gradient into `z` is scaled by 0.1, but `e_head`/`e_args` receive the full gradient, which reaches the
     input-embedding group and the backbone [CODE SL/cam/worldmodel.py:89-95].
6. **Drift.**
   - Rehearsal stores raw records and re-encodes them (no drift). `wm_fit` re-encodes the buffer.
   - Stored `EpisodicMemory` goal vectors are never re-encoded [CODE SL/cam/memory.py:71-75]. This is not exercised,
     because backbone and memory are never combined in a run.
7. **Memory against baselines** [EMP-src continual_lifetime.json; pit.json; baselines_memory_on_sil_s0.json]:
   - A core trained with memory scores −25.4 [−41.5, −10.3] against one trained without (2 seeds).
   - The same weights with memory on vs off: 47%/44% vs 40%/38%.
   - Frozen core: 21%/20% with memory vs 25%/25% without.
   - PIT `build`: 100% with memory vs 50% weights-only (2 seeds). But the PIT memory controls start from a different base
     learner (`base_mem`) [CODE SL/continual/internalize.py:183-185,208].
8. **Verifier.** Crucible `GoalVerifier` on authoritative world state [CODE SL/world/core.py:55-100]. It runs inside the
   learner's own worker processes [CODE SL/train/rollout.py:23-33]. The "independent check" is the same code path on
   another seed range in a fresh process [CODE SL/continual/verify.py:59-75].
9. **Retention, in-distribution only.** 6 phases × 8 arms.
   - Independent check: 112 tasks (72 in trained worlds, 40 in unseen worlds).
   - Results: rehearsal 4a 92%/94% (2 seeds); 4b 90%/88% (3); naive 66%/65% (3); frozen + memory 25%/25% (3).
   - **Arm outcomes are almost binary.** 75–100% of (list, arm) cells are exactly 0 or 1, so bootstrap intervals over
     tasks overstate precision.
   - Closest to held-out task types: PIT "related, never trained" `build` 29%→88% with observation (24 tasks, 3 seeds).
10. **Plasticity was measured** (re-checked) [EMP-src continual_lifetime.json `conditions.*.plasticity`]:
    - naive: 40-step probe loss 2.45, 2.78, 2.94, 3.27, 2.90, 3.09 (chance 4.98); effective rank 4.14→2.89;
    - memory: 2.21→3.07; rank 4.09→2.89;
    - equal-compute meta rule: 2.77→3.91;
    - rehearsal 4a: 2.25→2.39, rank 3.97→4.56;
    - 4b: 2.69→2.40;
    - dormant fraction 0 everywhere. It is measured only on the encoder FFN `linear1` (τ = 0.025)
      [CODE SL/continual/plasticity.py:80-98].
11. **Privileged information.**
    - Goal text is constant per arm, so it works as a task id [CODE SL/world/tasks.py:124-156].
    - `info()` exposes `task_family`, `world_family` and `split` [CODE SL/world/core.py:123-128]. The scripted teacher
      branches on `task_family` [CODE SL/train/demos.py:205,255].
    - Replay and rehearsal sample by arm label [CODE SL/algo/continual.py:221-234] (re-checked).
    - **The hub returns every summary to the learner**: success, progress and return, including for evaluation tasks.
      Only the task id is masked [CODE SL/world/core.py:259-276] (re-checked).
    - Memory items carry the evaluator's past success flag [CODE SL/cam/agent.py:502-503].

### 3.9 L9 — Meta-Researcher (`SL/meta`)

- **What learns:** a 5-MLP `Surrogate` refit from scratch after every experiment, with UCB proposal selection
  [CODE SL/meta/surrogate.py:79-127]. The LLM is frozen; otherwise "learning" means code edits to candidates.
- **Results** [EMP-src superlearner/docs/experiments/meta_continual/*/post_selection.json; exp_e_meta.json]:
  - The first promoted rule scored 0.644, below a plain control at 0.965.
  - The second rule gained +0.557 on the proxy learner but −21.9 [−32.6, −10.7] on the real learner at half steps.
  - Selector leave-one-out Spearman was 0.127–0.264 (n = 11–12).
- **Selection leaks into the "untouched" set:** the meta post-selection test used list offset 30,000, and 4 of the 112
  "untouched" verification tasks are identical to tasks in it (see discrepancy D-L8-3).

### 3.10 L10 — CAM 6.1 (`SL/unified`) and CAM 7.0 (`SL/cam7`)

- **CAM 6.1** has 3,555,284 trainable parameters (small configuration, CPU count).
  - The world loss trains encoders and core; actor and critic read a detached belief [CODE SL/unified/learning/trainer.py:1-11,206-209].
  - In the "no world-model loss" ablation the world group never steps, so the encoders stay at initialisation
    [CODE SL/unified/learning/trainer.py:356; HYP on the consequence].
  - Fast adaptation uses `EpisodeRegression`.
  - The doc's own verdict is failure: held-out −0.066 vs `model_based` +0.170, and the memory test failed
    [DOC superlearner/docs/CAM61_RESULTS.md:57-69,105-111]. Raw results are git-ignored [DOC CAM61_RESULTS.md:4].
- **CAM 7.0** has 526,062 (small) / 3,351,662 (base) parameters.
  - An exact NIG posterior over learned features serves as in-episode fast state, so no weights change within an episode
    [CODE SL/cam7/model.py:271-276]. One AdamW trains meta-NLL + world + actor-critic [CODE SL/cam7/agent.py:300-336].
  - GAE de-normalises stored values with the *current* return statistics [CODE SL/cam7/agent.py:382-385; HYP small bias].
  - By the docs' own account C-2b/c/d, C-3 and C-4b/c/d failed [DOC superlearner/docs/CAM7_RESULTS.md:47-60]. No
    committed raw results exist.

### 3.11 L11 — CAM Unified (`CU/`)

1. **Size.** Frozen Qwen3 (`requires_grad_(False)`) [CODE CU/semantic/encoder.py:99-103]; LoRA is off in every
   experiment stack [CODE CU/experiments/stack.py:221].
   - U-X1 dev run: CAM 80,696,649 total, 59,248,583 trainable; Qwen3-0.6B frozen
     [EMP-src superlearner/docs/evidence/wave2_recovery/X/src/seed0/config.json].
   - dom scale: 1,466,983,586 trainable. Its optimizer step ran out of memory, so it was never trained
     [EMP-src superlearner/docs/evidence/dom/W1/bench_dom_attempt2_contention.json].
2. **One AdamW** [CODE CU/learn/trainer.py:121-135]. `lr_core`/`lr_heads` are ignored. The run trained world, adapt,
   memory, actor and value losses [CODE CU/learn/integrated.py:201].
   - **The EMA world-model target is never updated** in the agent or experiment path. `update_target` has a single caller,
     in the capabilities adapter [CODE CU/capabilities/stack.py:135-153] (re-checked by grep). The latent target is
     therefore the random-init core.
   - **The retriever query gets no gradient:** `q.detach()` [CODE CU/memory/retrieval.py:359], and `usefulness_loss`
     [CODE CU/memory/retrieval.py:417] is called only from tests (re-checked).
3. **Combination of learning types.**
   - Parametric weights.
   - Per-episode particle beliefs and a Kalman/NIG last layer under `no_grad`, reset every episode
     [CODE CU/core/belief_runtime.py:203-250; CU/agent.py:484-524].
   - A recurrent latent.
   - An episodic archive with exact dot-product top-k [CODE CU/memory/index.py:540-552].
6. **Drift.** Versioning and re-encoding of memory are implemented but off (`memory_sync_every=None`) [CODE CU/agent.py:231].
   Only `build.py` enables them [CODE CU/build.py:131], and no experiment stack does. In logged runs the served keys come
   from the random initial target encoders.
7. **Memory accuracy is 0.0 → 0.0** in the ablated, global and episode-scoped conditions (chance 0.25). One seed, 2 × 32
   evaluation rows [EMP-src superlearner/docs/evidence/wave2_recovery/Y/exp/memory_{ablated,global,episode}_s0.json].
8. **Reward and success come from environment evaluators** [CODE CU/runtime.py:598-601,868; CU/capabilities/envs.py:139-153].
   `selfeval/` is not wired into the runtime.
   - In `observation_only` mode the reward is 0 and `RewardModel` returns zeros [CODE CU/agent.py:741-742;
     CU/selfeval/reward_model.py:44-51], so the actor trains only on its own learning-progress signal (coefficient 0.1)
     [CODE CU/learn/integrated.py:122,143].
9. **No CAM retention data.**
   - U-X3 reached only `prepare`.
   - U-X1/U-X2 contain no CAM rows.
   - The toy-GRU interference study gives retention 0.778 on held-out *worlds of trained families*
     [EMP-src CU/dist/results/interference_toy.json].
10. **Plasticity.** `PlasticityMonitor` is not wired. `find_unit_layers` looks for `w1/w2/w3` while the core SwiGLU uses
    `w13/w2` [CODE CU/memory/plasticity.py:57-58 vs CU/core/blocks.py:53-54].
11. **Privileged information.** Goal tokens hold text, metrics and deadline; `goal_id`/`family` are not embedded
    [CODE CU/semantic/tokenizer.py:448-478].
    - Upstream, the DOM end-to-end run found `rapid:<family>#<seed>` in archive env/goal ids, but not in observations
      [EMP-src superlearner/docs/evidence/dom/W1/e2e_dom_dev.json].
    - Other behavioural results: exploration 8/8 and imagination 6/6 runs collapse to always-safe (3.0 vs 10.0
      achievable), and forced reasoning depth changes 0% of decisions [EMP-src …/Y/exp/{exploration,imagination,reasoning_std}_*].

### 3.12 L12 — Crucible 4/5 learners (`CR/`)

1–5. **Learners.**
   - `ppo_gru`: 35,763 parameters. Set-GRU, Gaussian offsets, PPO with whole-episode BPTT [CODE CR/research/learners/ppo.py:1-46,302-376].
   - `model_based`: 1,426 parameters. Exact Bayesian linear regression *within an episode*, Thompson sampling, coordinate
     search. Only the feature net and the priors train across episodes (ALPaCA) [CODE CR/research/learners/model_based.py:3-55].
   - `meta_np`: 286,279 parameters. Its own docstring calls the positive control "FAILED" [CODE CR/research/learners/meta_np.py:24].
   - A2C `Lifetime` with `FactoredPolicy` [CODE CR/agents/rl.py:1-20,252-299].
   - `ReferenceLearner`: 158,913 parameters (its docstring says "about 0.2M") [CODE CR/experience/reference.py:8-27].
   - `LLMPolicy` is frozen [CODE CR/agents/llm.py:71]. There is no LoRA/PEFT anywhere in `crucible/`.
7. **No retrieval memory exists.** Sealed test, 72 tasks [EMP-src ow_benchmark_sealed_final.json]:

   | learner | score | vs scripted `probe_exploit` (+0.101) |
   |---|---|---|
   | `model_based` | +0.052 | n.s. |
   | `ppo_gru` | −0.217 | worse, p_holm 0.0008 |

   Held-out families: trained − untrained `model_based` −0.014 [−0.064, 0.040]; `meta_np` −0.065 [−0.118, −0.014].
   **The good scores come from within-episode inference, not from cross-episode learning** [EMP-src ow_learners_heldout.json].
   Others:
   - CAM 2.0 in Crucible: 0/8 goals at both checkpoints; the final checkpoint's `invalid_rate` is 1.0 [EMP-src ow_cam_baseline.json].
   - Qwen3-4B equals idle [EMP-src ow_llm_baseline_summary.json].
8. **Evaluator.** The private CRN-oracle evaluator lives operator-side only [CODE CR/mechanisms/evaluator.py:1-19].
   - Sealed seeds come from a salt outside the repo (absent on this host) plus a stack-frame check [CODE CR/research/sealed.py:3-6,42-45].
   - Evaluation runs in-process.
9. **Forgetting tests ran on gains near zero.** PPO "kept fraction" 0.85/1.33/0.90, with CIs as wide as [0.005, 1.47]
   [EMP-src ow_benchmark_internalisation_final.json].
   - C5 SP-11.6c is NOT MET (self-reported, raw log lost).
   - The earlier audit's rerun says 1/4 seeds, against 4/4 claimed. Unresolved (see disagreements).
10. Plasticity: none measured.
11. **The task-id leak, demonstrated.** `MechExperienceEnv` emits a public `rig.episode` event containing `task.id`
    [CODE CR/experience/tier1.py:120@c8db8c48a] (re-checked). In the same process,
    `make_mechanism("scm_regime", 123)` rebuilds a config identical to the environment's, including the hidden regime
    switch [EMP-ours aud2_scripts/c5/leak.py].
    - `experience/leakage.py` uses canaries and cannot detect this, because the hidden config is a pure function of the
      public id.
    - `KernelExperienceEnv` does not leak [EMP-ours aud2_scripts/c5/leak2.py].
    - **Version trap:** the C5 branches switch the default reward mode to `observation_only` (zero reward)
      [CODE CR/experience/modes.py:28-30@629584a22], while c8db8c48a defaults to legacy.

### 3.13 L13 — Crucible 6 learners (`C6/learn`)

1–5. **Learners.**
   - `ppo_rnn`: 266,951 parameters; all weights updated every rollout [CODE C6/learn/ppo_rnn.py:102-156@e44b251e]; the LR
     is annealed to 0 [CODE crucible6/scripts/l1_run.py:207].
   - RND: the predictor and the policy share one optimiser and one global-norm clip [CODE C6/learn/rnd.py:173].
   - Count bonus: a hash of the observation minus a *running mean* [CODE C6/learn/count.py:50], so bucket identity drifts.
   - Predictive PopLearner: 1,275,443 parameters. Its auxiliary prediction loss flows into the shared encoder with no
     stop-gradient [CODE C6/learn/pop.py:204-232]. The policy never consults it; there is no planning
     [CODE C6/learn/pop.py:433,455].
   - `formal_goals` is a type sanitiser, not a learner [CODE C6/learn/formal_goals.py:1-17].
7. **L2 development gate** (16 dev validation worlds, public salt) (re-checked,
   `crucible6/evidence/raw/L2-EL-dev-20261208/score/gate.json`):

   | predictor | P_e |
   |---|---|
   | k-NN over the learner's store | −0.855 |
   | persistence | −0.886 |
   | conditional marginal | −1.211 |
   | marginal | −1.276 |
   | learners A1–A4 | −1.392 / −1.353 / −1.471 / −1.459 |
   | uniform | −1.386 |

   - **The curriculum heads got worse with further training:** after stage 1 they scored −1.037/−1.044, and after the L2
     stage −1.471/−1.459. That is an incidental *forgetting* signal.
   - The gate failed (D6-83) and was classified as "insufficient learner capability" (D6-84).
   - L2 v2 stage 0 found 0 positive-intake agent-episodes out of 82,637 and stopped (D6-87).
8. **L1 and L4 independence is procedural.**
   - The salt is minted after training into a 0700 directory, the commitment is recorded before scoring, and checkpoints
     are hash-checked [CODE C6/evalx/l1a2_sealed.py:60-80,180-226; C6/evalx/l1a2_scoring.py:45-90].
   - The scorer replays REACT credit: 0 mismatches in 7.1M checks for L1-C.
   - Weaknesses: everything runs as root, and the training reward `intake` equals the metric [CODE C6/env/signals.py:59-60,87-104].
   - L2 P is scored in a uid/chroot/Landlock/seccomp jail [CODE C6/evalx/l2/jailed.py:157-172].
9. **Learning gates.**
   - L1-C PASSED-SCOPED: 86.0 vs random 1.6 / frozen 1.7 / WAIT 0.0, on 128 sealed level-0 worlds.
   - **L4-T PASS (D6-88, review pending):** PT-FT 45.94 vs SCRATCH 0.10 (Δ 45.8 [31.2, 63.4], Holm p 0.0002), 5/5 seeds.
     - SHUF-FT − SCRATCH = −0.02 [−0.79, 0.81], so the transfer depends on what was learned at the source.
     - Zero-shot PT is 17.96 [EMP-src crucible6/evidence/raw/L4-T-20261208/score/decision.json@8004e13fb] (re-checked).
     - The held-out split is i.i.d. new worlds of the same generator and level, not held-out mechanisms.
     - **The scored arms contain no source-level (level 0) re-evaluation, so forgetting is not measured** (re-checked by
       listing the `score/eval/*.npz` arms).
10. **Plasticity.** No direct probes. Indirect signals: entropy collapse to WAIT (3.09 → 0.002 in the L1-A pilot), and the
    curriculum-head degradation above.
11. **Privileged information.**
    - `observe` rejects hidden parameters [CODE C6/env/observe.py:52-58].
    - Declared hidden-derived sensors: `blocked` from `species_mass`, and the v3/v4 `assay` channel from `rx_delta_e`
      [CODE C6/env/public.py:22-59].
    - Logged leak defects include C6-ISO-16 (a 32-bit noise key is recoverable; open) and accepted residual timing
      channels of ≥2,000 bit/s (D6-34).

---

## 4. Discrepancy register (documentation vs code or logged results)

Most important first within each learner. "D-" ids are local to this file.

**L1/L2 — original platform**
1. **D-L1-1.** docs/CAM2_ARCHITECTURE.md §1.1 says the original platform is an "LM policy with LoRA". Every executed run is
   full fine-tuning (`lora: null`) [EMP-src results/final/v2_*_s*.json config].
2. **D-L1-2.** "C and D final policy weights were verified bit-identical" [DOC docs/experiments.md:63-65,204]. The result
   files hold identical evaluation metrics but no weight hash or other identity evidence; no committed script checks it
   [EMP-src results/final/v2_{C,D}_s0.json] (re-checked by grep).
3. **D-L1-3.** "General-text perplexity … went higher" during content training [DOC docs/experiments.md:282-286]. For seed 1 it went *down*: 502,882 → 252k–311k [EMP-src results/content/content_{B..E}_s1.json].
4. **D-L2-1.** "Every candidate was evaluated against production on frontier + regression families" [DOC
   docs/experiments.md:141-143]. The regression suite was empty in all 6 cycles (curriculum stage 0)
   [CODE AR/training/continual.py:242-246; EMP-src results/continual/continual_report.json].
5. **D-L2-2.** "Measured forgetting 0" is reported as a finding. It is 0 by construction: candidate and production
   `by_family` vectors were identical in every cycle, and the gate set is a fixed 15-task val set reused every cycle.
6. **D-L1-4.** status.md Phase 8 lists "skills; memory" as implemented for the transfer study. No reported run uses
   `EpisodicMemory` or `SkillExecutor` [CODE grep: only tests/unit/test_data_infra.py:137].

**L3 — live world model**

7. **D-L3-1.** The committed snapshot's "overall" skill (+0.36 Bluesky, +0.18 HN) mixes in the period before the baseline
   warmed up. The doc correctly reports windowed values, including a negative skill (−0.19) after the feature change. The
   snapshot is easy to misquote. Minor.

**L4/L5 — CAM v1, v2, hybrid** (from the sub-audit; citations in its report, summarised here)

8. "Matched ablation C (identical seeds/config)" [DOC docs/cam.md:62], but `ablate_nowm.yaml` has `hours: 4.0` and
   `planning_k: 0`, against 5.5 and 4 in a6000. Training stops on wall-clock time, so the iteration counts are unequal
   [CODE configs/cam/ablate_nowm.yaml:3,19; a6000.yaml:3,19; AR/cam/train.py:307].
9. "Otherwise identical to a6000.yaml" [DOC docs/cam.md:99] vs `hours: 4.0` in product_fix.yaml.
10. "Target is feasible by construction" [DOC docs/cam.md:31-32] is false in 73 of 811 (9.0%) test-only anchored
    negotiation episodes [EMP-ours aud2_scripts/cam1/cam1_leak.py].
11. "The agent sees only goal/observation tokens; tests assert inputs unchanged" [DOC docs/cam.md:42-43] vs the TARGET
    leak. The test covers only observation tokens at reset [CODE tests/cam/test_cam.py:69-86].
12. The checkpoint "worker generator + seed counters" are saved but never restored [CODE AR/cam/train.py:135-137,157-160,176-182].
13. "Same budget of 600k real interactions" [DOC docs/cam2.md:36] vs `max_env_steps: 400000` [CODE configs/cam2/offpolicy.yaml:13].
14. "Three optimizers" [DOC docs/cam2.md:27]: there is a fourth, the SAC α optimizer. Minor.
15. The hybrid architecture description omits that the status vector and elapsed hours enter `encode_obs` directly,
    bypassing the LM [CODE AR/cam/v2/model.py:190-194].
16. Arm D "same information" [DOC docs/cam_hybrid.md:59], but its prompt holds only `history[-6:]`, with no status or
    time inputs [CODE AR/cam/hybrid/semantic.py:182].
17. "PPO's ratios are exact" [DOC docs/cam_hybrid.md:67-68], but actor inputs are stored in fp16 while the behaviour
    log-probability was computed in fp32 [CODE AR/cam/v2/collector.py:254,261-263].
18. The arm-E "reset" re-initialises the embedding as N(0,1), while the original initialisation is N(0,0.02). Minor.
19. Product docstring "1-2 week lag" vs half of signups arriving in the same week [CODE AR/cam/envs/product.py:6,117-121].
20. CAM numbers in docs/cam.md and docs/cam_hybrid.md (iteration-160 results, mismatch ≈2e-7, hybrid history) have no
    committed logs; `runs/` is gitignored. Also, "v2_*.json" in `results/final` refers to the Pythia pipeline, not CAM-v2.

**L6 — CAM 2.0**

21. **Contradiction on world-model quality.** docs/CAM2_LIMITATIONS.md §3: "next-feature R² negative, reward R² near 0".
    docs/CAM2_EXPERIMENTS.md §1: next-feature R² "−3.4 to 0.14–0.30, reward R² … 0.62–0.74".
22. **"0.042 → 0.375 on six never-trained families"** [DOC docs/CAM2_EXPERIMENTS.md Summary]. These are the outer-VAL
    families used for search selection, so they are not held out from model selection. The only truly held-out result is
    the locked test: 0.083 (CAM) vs 0.208 (frozen LLM).
23. **"Continual learning … demonstrated within training processes and across restarts"**
    [DOC docs/CAM2_LIMITATIONS.md §3]. The retention study is single-seed and in-distribution (val seeds of trained
    families). No raw artifacts are on disk (`runs/cam2` absent).
24. **Memory.** The architecture table presents episodic memory as a component (1.1M, "learned query/key retrieval"),
    but it was never ablated, and the stored rows go stale as the encoder trains (§3.6). The docs say "not ablated" but
    do not mention staleness.
25. **The CAM 2.0 architecture audit (Part 1) describes the original platform's continual learning only through the
    Superlearner.** It omits that the platform's own continual loop (L2) never produced a policy change. Minor.

**L8/L9 — Superlearner CAM and Meta-Researcher** (sub-audit; items marked (re-checked) were verified by the lead)

26. **The reservoir is not uniform.** Code comment "every success of an arm equally likely to be kept"
    [CODE SL/algo/continual.py:215] and doc "bounded reservoir" [DOC superlearner/docs/CONTINUAL.md:93]. In fact
    `n = len(lst) = cap` once full, so a new success replaces an existing one with probability cap/(cap+1)
    [CODE SL/algo/continual.py:211-218] (re-checked). The buffer is "most recent wins", not a uniform reservoir.
27. **"Never sees … a score"** [DOC superlearner/docs/CONTINUAL.md:623]. The hub sends evaluation summaries
    (success, progress, return) and per-decision rewards to the learner [CODE SL/world/core.py:259-276] (re-checked).
28. **The "untouched" verification set overlaps** the meta post-selection test in 4 of 112 tasks:
    found/tiny/1030000, list/tiny/1030001, found/bazaar/1030008, list/bazaar/1030009 [EMP-ours aud2_scripts/superlearner/overlap.py;
    CODE SL/meta/researcher.py:292-297; DOC superlearner/docs/CONTINUAL.md:324-329].
29. **"No loss of plasticity in six phases"** [DOC superlearner/docs/CONTINUAL.md:27; STATUS.md:57]. Contradicted
    for unprotected conditions: probe loss 2.45→3.09, rank 4.14→2.89 (naive); 2.77→3.91 (equal-compute meta rule)
    (re-checked).
30. **"Written memory … lowered success wherever it was tested"** [DOC superlearner/docs/STATUS.md:83]. Contradicted by
    eval-time memory-on gains for the same weights (47%/44% vs 40%/38%; PIT build 100% vs 50%).
31. **"Training the controller with memory present from the start was not done"** [DOC superlearner/docs/LIMITATIONS.md:27].
    It was done: lifetime condition 3 and the PIT memory route.
32. **WM gradient share "repr = 0.1"** [DOC CONTINUAL.md:92]. `e_head`/`e_args` receive the unscaled gradient
    [CODE SL/cam/worldmodel.py:93-94].
33. **The frozen-memory PIT control is presented as matched** [DOC superlearner/docs/CONTINUAL.md:23]. It uses a different
    base learner and 2 seeds instead of 3.
34. **Bootstrap intervals over tasks treat near-binary per-arm outcomes as independent.** Examples: "+100 [+100, +100]",
    "33% [22, 47]" [DOC CONTINUAL.md:154; RESULTS.md:297].
35. **World-model "acceptance" accuracy of 90–93% vs a 57–66% majority** [DOC superlearner/docs/STATUS.md:41,53]. Many outcomes are decided by
    the local grounding layer (syntax, unknown tool, loop_blocked) or are always "ok" (wait/propose/skip)
    [CODE SL/grounding/executor.py:79-104; SL/cam/agent.py:683-704]. [HYP] This inflates the world-model claim.
36. "About 15,000 decisions" vs "about 17,000" vs logged 15,819–18,832. Minor.
37. "37 tests: 36 pass" [DOC CAM61_RESULTS.md:84] vs 45 test functions now. Stale.
38. No committed raw results for the CAM7 and CAM 6.1 headline tables.

**L11 — CAM Unified** (sub-audit)

39. **The project's own checker** (`verify_completion`) reports "CLAIMS INCONSISTENT WITH EVIDENCE", 0/147
    engineering-complete. Eleven IMPLEMENTED items cite tests that never ran or failed
    [EMP-ours scratch cu_verify.json, regenerable with `python -m superlearner.verify_completion`].
40. **The manifest rule "a disconnected class cannot count as IMPLEMENTED"** [DOC CAM_UNIFIED_COMPLETION.json:23] is
    violated by DOM-03, DOM-05, SE-01, SE-02, IR-01, A14, E05 and W04.
41. **DOM-01 "~1B genuinely trainable core, measured".** It counts an unwired 163.7M cross-attention, and the dom core's
    optimizer step ran out of memory, so it was never trained.
42. **A12 and ARCHITECTURE §8 "retrieval trained from downstream usefulness; stale keys re-encoded".** The query is
    detached, `usefulness_loss` is never called, and re-sync is off (re-checked).
43. **A03 "iterations change actual decisions"**: changed_vs_trained is 0.0.
44. **A09** is left IN_PROGRESS although all 8 exploration runs and all 6 imagination runs failed empirically.
45. **The world-model docstring "Z_target = stopgrad(EMA-core filter)"** describes a target that is never updated
    (re-checked).
46. **About 18 config switches have no consumer**, including state_gate, wm_ema_target, bptt_steps, ppo_epochs,
    target_kl, lr_core and lr_heads [CODE CU/config.py:217-233].
47. **"observation_only: actor reward = R_psi"** [CODE CU/config.py:168]: R_psi is a zero stub.
48. **"observation_only is the default"** (OB-01): `reward_mode` defaults to "legacy" [CODE CU/config.py:167].
49. **ARCHITECTURE §7**: vtrace.py does not exist; the LP is not noise-corrected; gradient contributions are logged every
    50 updates, not every update.
50. **D08 "7 stages"**: only 5 loss keys are produced.
51. **A14 "dormant units measured"**: the monitor cannot see the core FFNs.
52. **The policy_evaluate docstring** says memory tokens are trained by decision objectives; they are no-grad.
53. **EXPERIMENTS.md lists U-X1–3 as "not declared"**, although pre-registrations were committed. U-X1 promises a
    weights-only CAM evaluation that does not exist.
54. **A05 (Bayes last layer) is IMPLEMENTED** while A13's verifier note says "the Bayes layer is never trained".

**L12 — Crucible 4/5** (sub-audit)

55. Status ledger, README and pyproject say 4.0 / 0.4.0, but the tree is 4.0 plus partial C5, and the C5 packages load at
    runtime.
56. Earlier audit: "16 unmerged w3b branches; no crucible/ commit after Nov 27". Superseded by `feat/crucible-5-recovered`.
57. `agents/learners.py:6` describes price multipliers {0.75…1.35}; the code uses absolute levels of 1–8 cents.
58. `reference.py:8` says "about 0.2M parameters"; the count is 158,913.
59. The `tier1.py` docstring ("Hidden: how levers act") and C5 R.3 ("9 canaries, 0 hits") both contradict the task-id leak.
60. **Internalisation verdict "internalised, 3 of 3" for PPO**, although the trained score is below `hold` and the trained
    mean-action policy ≈ the untrained one.
61. The LLM diagnosis says "every competent reference also failed", while `privileged_reference` succeeded 6/6.
62. "CAM 0 of 8" omits that the final CAM checkpoint has `invalid_rate` 1.0.
63. README: "no learner … beats a scripted experimenter on unseen worlds". On held-out families the *untrained*
    `model_based` ties the scripted experimenter (+0.019).
64. ReferenceLearner Tier-1 trained-vs-frozen: SP-11.6c says 4/4, the earlier audit's rerun 1/4.

**L13 — Crucible 6** (sub-audit; most are stale status text)

65. **Contract v4 §7.4: "Forgetting of the training split is reported (L6 later)"** [DOC crucible6/docs/INTERFACE_CONTRACTS_v4.md:619].
    L4-T, now scored PASS, has no source-level re-evaluation (re-checked). Strictly, this is a deferral to L6 (NOT_STARTED),
    not a violation. But the L4 headline "transfer PASS" carries no retention information. This item was corrected by
    the lead after reading the full sentence; the sub-audit had quoted it without "(L6 later)".
66. **Declared vs actual hyperparameters.** The declared values for L1-A, L1-A2 and L1-C have `anneal_updates: 0`, i.e. a
    constant LR [CODE C6/learn/ppo_rnn.py:95], but the runs annealed [CODE crucible6/scripts/l1_run.py:207].
67. **Two different "episodic SimHash count bonus" definitions** (`learn/count.py` vs `learn/count_bonus.py`). The L1-C
    `ppo_count` pilot used the drifting one.
68. **The registry's L1-C entry** still says "pending independent review" and `updates_per_seed` 3052. The manifest has
    PASSED-SCOPED, and 3060 updates ran.
69. **"D6-13 not implemented"** appears in several places, while E11 PASSED v7. The accurate statement is "implemented but
    not used for L1/L4".
70. **"Hidden params never leave the simulator side"** [DOC crucible6/docs/ARCHITECTURE.md:54-57]. Hidden-derived maps
    (solid, assay, species_seen) reach the observation as declared sensors.
71. **L4 development pilot.** Every arm and seed shares policy key `PRNGKey(5000+e)` [CODE crucible6/scripts/l4_pilot.py:94].
    Frozen seeds 0 and 2 match in 63 of 64 worlds.

---

## 5. Synthesis per DIRECTIVE §2 question (whole repo minus cam_live)

| question | answer |
|---|---|
| Which components have trainable weights? | Every CAM/agent line trains its own network: 1.4k (C4 `model_based`) to 65M (CAM 2.0) actually trained; 1.47B built but never trained (CAM Unified dom). Pretrained LLMs are frozen except Pythia-14M (L1, full fine-tuning) and the Superlearner Qwen3-0.6B backbone variants. |
| Which weights actually change with experience? | All trainable parameters, under one or a few Adam/AdamW optimisers, every update. No line restricts *where* an update lands. Exceptions: EWC/L2 anchors on the Superlearner controller only; frozen-target copies. CAM Unified's EMA target and retriever query never change, by accident. |
| Parametric, episodic or contextual? | Parametric plus recurrent/contextual state everywhere. Closed-form fast state in CAM7, CAM Unified and C4/C5 `model_based`. Decision-time episodic stores in Superlearner CAM, CAM 2.0, CAM Unified and AR/sl (per-trial). None of them is shown to carry capability beyond matched baselines, apart from eval-time memory in Superlearner. |
| How do gradients propagate? | Mostly through one shared trunk: policy, value and world-model auxiliary losses co-train it (CAM v1, Superlearner CAM, CAM Unified, C6 predictive Pop, C6 PPO). Hard detach boundaries exist in CAM v2 (actor/critic on detached features) and CAM 6.1. |
| How do state, action, effect, policy and value interact? | World/effect models are auxiliary representation losses or evaluation-time planners. Where planning was tested it changed ≤ 0–10 decisions, with no net effect (L1, CAM 2.0, CAM Unified, CAM v1). No line uses a learned effect model as the main route to competence. C4/C5 `model_based` is the exception: an exact in-episode effect model *is* its competence. |
| Does representation drift invalidate knowledge? | Yes, potentially, wherever encoded features are stored: CAM 2.0 memory rows, CAM Unified keys, Superlearner goal vectors, the C6 count-hash. It was never measured. Raw-input stores that re-encode (Superlearner rehearsal, CAM v1, CAM v2) avoid it. |
| Does memory retrieval beat matched baselines? | Only (a) C6 L2 k-NN over the transition store vs parametric heads that are below uniform, and (b) Superlearner eval-time memory on fixed weights (+6–7 pts; PIT +50 on 2 seeds with a mismatched base). Training with memory hurt (−25.4). CAM Unified memory: 0. Elsewhere it is unmeasured. |
| Do evaluators verify outcomes independently? | Outcomes always come from environment-side code. But scoring is usually in-process, often with the same code path and uid, and in several places the training reward equals the metric. Only C6 L2 uses an OS-level jail. Leaks are listed in §0 item 4. |
| Retention on genuinely held-out tasks? | **No experiment in the repo measures it.** Retention was measured only on in-distribution instances (Superlearner, CAM 2.0, C4/C5). Held-out-task results measure forward transfer and are mostly negative: L1 0–6%; CAM 2.0 locked test 0.083 < frozen LLM 0.208; C6 L4-T positive forward transfer between levels of one generator. |
| Does CAM lose plasticity? | Measured only in Superlearner CAM: yes for unprotected training (probe loss +26%, rank −30% over 6 phases); no under rehearsal or consolidation. Lifetimes of 15.8k–18.8k decisions are short. |
| Privileged task information? | Yes in several lines: task-id tokens (CAM v1/v2), arm-constant goal text, arm-labelled rehearsal and replay (Superlearner), oracle scripted demos (Superlearner, C5 `PolicyGroup`), the evaluation-summary echo (Superlearner hub), the task-id-to-hidden-mechanism leak (C5), Go-Explore hidden snapshots (CAM v2), selection on "never-trained" families (CAM 2.0). |

---

## 6. Reusable model-based baselines on CPU (deliverable a)

All run with CPU torch/numpy and need no GPU or LLM.

| asset | where | how to instantiate | deps | notes |
|---|---|---|---|---|
| Exact in-episode Bayesian linear effect model + Thompson + coordinate-search planner (ALPaCA) | `CR/research/learners/model_based.py` | `PYTHONPATH=crucible/src`; build tasks with `crucible.research.tasks.make_task(family, seed)`, envs with `crucible.research.envs.MechVecEnv([...], reward_mode="legacy_shaped_reward")`; learner via the `research.learners` registry | numpy, torch | strongest learned baseline in C4/C5; untrained ≥ trained. Also the bar for Stage 8 on C5 worlds |
| CAM 7.0 NIG posterior + knowledge-gradient planner | `SL/cam7/agent.py` `make(spec, seed, device="cpu", scale="small")`; `SL/cam7/posterior.py` | needs Crucible `research.learner.EnvSpec` | torch, crucible | 0.53M parameters |
| Superlearner WM + one-step latent lookahead | `SL/cam/worldmodel.py` `WorldModel(d)`, `.fit`, `.evaluate_model`, `.plan_bonus` | inside `CAMAgent(CAMController(ModelConfig(d=64,…)))`; CPU configs `superlearner/configs/{life_smoke,smoke_cpu}.yaml` | torch, crucible | |
| CAM v1 dynamics + evaluation planner | `AR/cam/model.py` `CAM(CAMConfig(...))`; `AR/cam/runtime.py` `Workers(model,n,families,split).collect(planning=k)` | envs `AR/cam/envs/{NegotiationEnv,ProductEnv,BizDevEnv}` | torch, numpy, pydantic (absent in clr venv; a stub shim is in `aud2_scripts/cam1/cam1_shim`) | planner Δt mismatch (§3.4) |
| CAM v2 RSSM + model-based planning eval + Dreamer | `AR/cam/v2/model.py` `CAM2(CAM2Config())`; `AR/cam/v2/wm_eval.py` `planning_eval(m,fam,n,k,lam,mode="model")`; `AR/cam/v2/dream.py` `Dreamer` | as above | torch, pydantic | |
| LM world model + MPC (policy, WM, critic) | `AR/models/world_model.py` `WorldModel(WorldModelConfig)`, `AR/planning/mpc.py` `MPCPlanner(policy, wm, critic, PlannerConfig)` | MiniWeb env `AR/environments/miniweb` | torch, transformers, pydantic; Pythia-14M download (~60 MB) | heavy for CPU streams |
| Exact tabular MDP credit-assignment suite | `CU/credit/exact.py` (`TabularMDP`, `key_to_door`, `random_tree`, `exact_gradient`), `CU/credit/estimators.py`, `CU/credit/longdelay.py` `LongDelay` | pure functions | torch | exact ground truth for delayed-outcome tests (Stage 5) |
| Toy continual stack | `CU/dist/toyworld.py` `ToyWorld(...)`, `ToyEvaluator`, `TinyRecurrentPolicy`; `CU/dist/interference.py` `run_condition` | | torch | |
| Bayesian/VOI helpers | `CU/learn/math_assist.py` (NIG fit/predict, `knowledge_gradient`, `BanditBaseline`), `CU/selfeval/voi.py` | | torch, numpy | |
| C6 L2 predictive baselines | `C6/evalx/l2/predictors.py` (uniform, persistence, marginal, k-NN) | see `crucible_for_stage8.md` | numpy | k-NN is the baseline to beat on C6 prediction |

**Not standalone:** `CU/world/planner.py` and `CU/world/imagination.py` need a CAM latent world model.

**Recommendation.** For Phase 2 ("online world model baseline"), the two most informative existing baselines are C4/C5
`model_based` (exact Bayesian linear effect model; directly comparable with an RLS/analytic learner) and CAM 7.0's NIG
posterior. Both are cheap.

---

## 7. Implications for the CLR programme

1. **Measurement.** Nothing in the repo measures the R[t, i] matrix on held-out tasks, backward transfer, or plasticity
   at more than 6 points in time. The CLR evaluators must be built fresh (Phase 1). C6's statistics and sealing code
   (`C6/evalx/stats.py`, `C6/evalx/l1a2.py` resampling and Holm, the commitment scheme) can be vendored *as ideas* only,
   because there is no license.
2. **Baselines.** The strongest in-repo baselines are non-gradient within-episode inference (C4/C5 `model_based`, CAM7
   NIG) and non-parametric retrieval (C6 k-NN). Any parametric continual learner must beat these on the same streams;
   beating fine-tuning alone is not enough.
3. **Forgetting mechanism.** The repo's measured forgetting comes from a fully shared, fully fine-tuned trunk updated by
   a single optimiser. Examples: Pythia MiniWeb NLL +1.4 nats under content training; Superlearner naive 66% vs
   rehearsal 92%; the C6 curriculum heads −1.04 → −1.47.
4. **Leak hygiene for our streams.**
   - No task-id tokens and no arm-constant goal strings.
   - Rehearsal must not be sampled by task label unless the setting is declared task-aware.
   - Never return evaluation outcomes to the learner process.
   - Run simulators and evaluators out of process.

---

## Appendix A — what the lead re-checked personally

- `AR/training/continual.py` (full read) and `results/continual/continual_report.json`: all 6 cycles, identical
  `by_family`, empty regression suite.
- `AR/models/{world_model,policy,critic}.py`, `AR/models/backbone.py` (LoRA path), `AR/memory/episodic.py` and its
  callers (unused).
- `results/final/v2_{C,D}_s0.json` configs and final metrics; `results/wm_study/eval_pipeline_wm14m_s0.json` (matches the
  doc table); `results/content/content_*` (NLL, perplexity, MiniWeb success); `results/live/snapshot_2026-11-10.json`.
- `AR/cam2/model.py` memory and retrieval, `AR/cam2/trainer.py` memory writes; `docs/CAM2_*.md` in full.
- `SL/algo/continual.py:205-236` (reservoir, arm-labelled replay); `SL/world/core.py:255-278` (hub summary echo);
  `SL/cam/memory.py:86-95`; `superlearner/docs/experiments/continual_lifetime.json` plasticity series for all 12
  conditions.
- `CU/memory/retrieval.py:355-362` (`q.detach()`); grep showing `usefulness_loss` called only in tests and
  `update_target` called only in `capabilities/stack.py`.
- `CR/experience/tier1.py:112-125` (task id in the public `rig.episode` event).
- C6 DECISION_LOG D6-83, D6-84, D6-88; `L2-EL-dev-20261208/score/gate.json` P_e values;
  `L4-T-20261208/score/decision.json` and its arm list.
- `crucible6/src` unchanged between e44b251e and 8004e13fb; no LICENSE at 8004e13fb.
- Independent rerun of the Stage 8 recipe (`aud2_scripts/c6_stage8/recipe.py`): params_hash `80943834c5dfac0f`,
  147 ticks, `verified: true`, 448 queries, P_primary uniform −1.3863 / persistence −2.1099; 1 min 47 s wall,
  17 CPU-s user.

All other code citations come from read-only sub-audits whose reports cite file:line. Their scratch scripts are copied to
`audit/aud2_scripts/`.
