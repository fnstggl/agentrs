# CAM Reuse — repository-first continual intelligence (branch `feat/cam-reuse`)

Status: **experimental, in progress** (started 2026-11-30). Results are in `RESULTS.md`; provenance of every upstream
component in `UPSTREAM.md`.

## 1. What this is and how it relates to CAM Live

`feat/cam-reuse` branches from `feat/cam-live` at `0000b4b3`, the latest commit whose learning state is backed up
on `backup/cam-live` (live attempt 7's relaunched run, `ckpt_00000095`). CAM Live is untouched: its code is imported
in place (`cam_live/src`, `cam_live/scripts` are put on `sys.path` by `cam_reuse/__init__.py`), never copied or
modified, and CAM Reuse keeps all of its own state under `$CAM_REUSE_HOME` (default `/workspace/cam-reuse`: its own
clone and worktree, venv, Hugging Face cache, experiments, checkpoints, backups). The two architectures stay
independently executable and are compared on the same environment, protocol and statistics.

Reused from CAM Live (imported, not duplicated):

| CAM Live component | used for |
|---|---|
| `scripts/lc_env.py` (ServiceLab) | the controlled environment (unchanged); `envs/servicelab.py` adds only a text interface |
| `scripts/lc_items.py`, `native_format.py` | tool descriptors and Ornith's native tool-call format / parser |
| `nn/backbone.build_backbone(...).embed` | Ornith embeddings of every text (identical to LC's) |
| `credit/checkpoint.py` | atomic, sha256-manifested checkpoints of the Path B lifetime state |
| `predict/lc.realised_return`, `scripts/lc_report.py` | LC's evaluation measure and paired statistics |
| `contracts.py` | `to_cam_live_record` converts CAM Reuse steps into CAM Live `ExperienceRecord`s |

## 2. Diagnosis of CAM Live that this architecture responds to

From CAM Live's own records (`cam_live/docs/LC.md`, `XA`, `LA`, `CB`, the ledger):

* Learned values only ever **reranked** Ornith's candidates inside a KL budget earned by anytime-valid tests; live
  runs had KL <= 2.2e-5 from the prior and 0 argmax changes (no learned influence).
* Values barely distinguished actions: within-decision spread of predicted value 0.015-0.20 vs true 1.35-1.79;
  ranking AUC 0.47-0.55 vs 0.74 for counting (XA). Ornith's *history-free* prior put 0.98 on `inspect` (LC §4).
* LC v2-xl (24 objectives per world, ServiceLab): return gain over the no-update twin grows (+0.07 -> +0.19), 26 vs
  5 of 192 objectives achieved, but outside-experiment (exploit) choices are not better than the prior
  (+0.002 [-0.015, 0.018]); transfer works only on the same mechanics (other mechanics: ranking -0.078).
* Experienced agents were not better than fresh ones; in-run updates interfered with transferred knowledge.

CAM Reuse's responses: (Path A) let experience change **the policy that generates actions** (Ornith's weights via
LoRA), not a reranker; (Path B) a numerical core whose **actor** is trained by imagination with long-horizon
lambda-returns (ARROW/DreamerV3), trained on enough experience across many worlds to learn transferable strategy,
with ARROW's continual replay.

## 3. Architecture

```
                       ┌──────────── common experience contract (experience.py) ────────────┐
 environment ──obs──▶  │ Step: objective, obs, candidate set (semantic texts), executed action, │
 (ServiceLab /         │ behaviour (probs | generated text + token logprobs), next obs, reward, │
  CAM Live harness)    │ verified outcomes, source real/observational/imagined, model versions  │
                       └───────────────┬──────────────────────────────┬─────────────────────────┘
                                       │                              │
        Path A: experiential policy learning            Path B: numerical strategic core
        Ornith-1.5-9B acts (native tool calls)          ARROW (DreamerV3 + continual replay)
        OEL: extract experience (textgame v4)           obs/goal/action = PCA(Ornith embedding)
             -> consolidate into LoRA by on-policy      RSSM world model, imagination actor-critic,
                context distillation (reverse KL,       candidate-scoring actor over the state's
                student top-256)                         candidate set; Plan2Explore option;
        weights-only: LoRA, no experience in context    FIFO + reservoir (LTDM) replay
```

## 4. The experience contract (`src/cam_reuse/experience.py`)

`Step` records one decision with: objective text, environment id, observation, the full candidate set as
`Candidate(text, op, args, provenance)` (actions identified by their canonical text, never by position),
`action` index, `Behaviour` (policy name/version, candidate probabilities for scoring policies, generated text,
token log-probabilities, prompt sha256 and temperature for language-model policies), next observation, status,
failure class, reward, done/achieved, `source` in {real, observational, imagined} (imagined steps are refused by
the store), authorization boundary, predictions, model versions, timestamps. `Feedback` rows are appended later
(delayed / verified) and never rewrite a step. `ExperienceStore` is an append-only SQLite file (WAL).

## 5. Persistent learning state

* Path B: CAM Live checkpoint format (`credit/checkpoint.py`): weight groups `wm`, `ac`, `expl`; optimizer states;
  aux state = both replay buffers (FIFO + LTDM tensors and reservoir priorities), the in-progress chunk, the action
  bank, the projection, numpy / python RNG; counters. `load(weights_only=True)` is the weights-only transfer
  condition (fresh optimisers, empty replay).
* Path A: one PEFT LoRA adapter per lifetime (r = 16 on q/k/v/o, in_proj_qkv, in_proj_z, out_proj), with
  `meta.json` (data, experience sha256, hyperparameters, KL before/after) and the extracted experience text with its
  provenance log (which episode produced which item).
* Durable off-instance backups: GitHub release assets on fnstggl/agentrs tagged `ckpt-camreuse-*`
  (`scripts/backup_state.py`; the repository's LFS storage is nearly full), indexed on branch `backup/cam-reuse`.

## 6. Compatibility changes to upstream code (and what they change)

| # | upstream | change | why | upstream behaviour changed |
|---|---|---|---|---|
| C1 | ARROW `vae.Encoder/Decoder` | replaced after construction by MLPs on symlog vectors | observations are text embeddings, not 64x64 images | reconstruction target is a 160-d vector (PCA of Ornith embeddings), not pixels |
| C2 | ARROW `ActorCritic.actor` | candidate scorer <f(s), g(e_k)>/sqrt(d), masked | open-ended semantic actions, state-dependent candidate sets | policy is a softmax over K(s) candidates instead of 18 fixed actions; the RSSM's action input is the action embedding instead of a one-hot |
| C3 | ARROW `ac.dream_rollout` | goal in AC state; candidate set of the last real context state held fixed over the imagined horizon; sampled candidate's embedding fed to the RSSM; bootstrap V(s_H) | imagined states have no real candidate set; upstream bootstraps from V(s_{H-1}) (ac.py:171) | exact for ServiceLab (state-independent candidate set); an approximation where candidate sets vary |
| C4 | ARROW `replay.py` | dictionary-of-fields storage (+ candidate ids/mask), gather-based minibatch, device-resident | extra fields | none to the FIFO / reservoir / mixture rules |
| C5 | dreamerv3-torch `Plan2Explore` | ensemble of ARROW MLPs on ARROW's latent ([T, N] time axis) | framework | none to the ensemble loss / disagreement reward |
| C6 | ARROW `train.py` schedule | own loop: N parallel environments, k world-model + k actor-critic steps per tick, world-model warm-up before actor-critic | Atari / Procgen specific | replay ratio and data collection differ from the Atari configs |
| C7 | OEL `ray_trainer` / `dp_actor` (verl) | plain transformers + PEFT trainer: LoRA instead of full fine-tuning (lr 1e-6 -> 1e-4), single GPU, HF generate instead of vLLM, teacher = same weights with adapter disabled (upstream: frozen initial model) | verl fork cannot load Ornith (transformers < 5.2) | learning rate / parameterisation; teacher identical in function |
| C8 | OEL teacher template | "game's rules" -> "environment's rules" | wording | none |
| C9 | ARROW `wm.WorldModel` reward head | DreamerV3's twohot symlog reward head (255 bins, zero-initialised output, cross-entropy), option `reward_head="twohot"` | with rare rewards ARROW's MSE head hallucinated reward on imagined states and the actor exploited it (imagined return 1.46 > max 1.0) | reward loss; everything else in `compute_loss` line for line |

CAM-original research code (not upstream, marked as such in the files):

* **Observational learning for the numerical core** (`ArrowLearner.load_observational`, `_bc_step`): other agents'
  episodes from the common experience store (Ornith's, here) go into a third replay buffer next to ARROW's FIFO and
  LTDM (upstream `MultiTypeReplay` supports N buffers; weights `(1-w)/2, (1-w)/2, w`); the world model and the
  imagination actor-critic learn from them like from own experience; an optional behaviour-cloning term (`bc_coef`)
  starts the actor near the observed agent's choices. Observational data is never treated as the learner's own
  on-policy data (the actor-critic only learns in imagination; BC is a separate, switchable term).
* **Grounding of extracted experience** (`scripts/ground_experience.py`): each extracted item is judged by the frozen
  model against the verbatim environment records (SUPPORTED / CONTRADICTED / UNVERIFIED); contradicted items are
  dropped, unverified ones are labelled.
* **Raw-trajectory arms** (`scripts/build_raw_experience.py`): the same consolidation with the verbatim records as
  the teacher context, the comparison the spec asks for (extracted knowledge vs raw trajectories).

## 7. Investigated and not adopted (yet), with the reason

| component | finding | decision |
|---|---|---|
| Agent Lightning (v1.0 server / v0.x LightningStore) | its training path is verl + vLLM; the gateway records `prompt_token_ids`, `response_token_ids`, `response_log_probs` through vLLM extensions. On this host PyPI torch 2.11 / vLLM wheels are CUDA 13 builds (driver: CUDA 12.8); vLLM 0.24.0+cu129 might run by minor-version compatibility (untested). | Not needed for correctness: CAM Reuse already records Ornith's exact generated text, per-token log-probabilities under the sampling distribution, prompt hash and temperature in every `Step`, and consolidation trains the same model on its own samples. Adopt the gateway when Ornith is served by vLLM for throughput. |
| SDPO `compute_self_distillation_loss` | pure torch, vendorable; single-turn, on-policy, teacher = model conditioned on a successful sibling or textual feedback | Next objective to compare on the same trainer (`consolidate.py`) once OEL's effect is measured; ServiceLab is resettable, so on-policy environment feedback for the student's own sampled action is available. |
| Director (manager/worker, goal VAE) | TF2 2022 stack, no LICENSE; portable onto ARROW's latent (~300-400 lines) | Deferred until the numerical core beats random on unseen worlds; no point adding hierarchy to a core that has not learned. |
| AMAGO / TD-MPC2 | AMAGO: fixed discrete heads (p >= 1e-3 clip breaks masking), model-free; TD-MPC2: world model / Q(z, e_k) importable, MPPI assumes continuous actions | Fallback cores if ARROW keeps failing; TD-MPC2's `WorldModel` was driven with candidate embeddings in a probe. |
| AgentEvolver / ACuRL / SkillRL | curriculum / attribution / skill prompts; verl stacks with transformers < 5.2 | Later: curriculum is not the bottleneck yet. |
| continual-dreamer | no LICENSE; its reservoir + recency replay is what ARROW implements | Not used. |

## 8. What the evidence says about the unified architecture (see RESULTS.md; updated as results arrive)

* The strongest competence on ServiceLab comes from **Ornith acting in context**; CAM Live's learned reranking of a
  history-free prior was far below it. Any learned component must add to Ornith-in-context, not replace it.
* **Experience is valuable when kept grounded**: verbatim records of earlier attempts in the same environment raise
  Ornith from ~56 % to ~84 % on unfamiliar objectives there. LLM-written generic lessons (OEL v4) lose this and
  their consolidation harms the policy.
* **Grounded, mechanism-specific extraction beats generic lessons**: facts that the records directly show (which
  variant worked, which prerequisites a component lists) in context: 29 / 32; OEL's "general, not map-specific"
  lessons: 12 / 32. Over a lifetime, re-extracting the facts after every objective gives 50 / 64 vs frozen 30 / 64.
* **Persistent neural knowledge: first positive evidence.** OEL-lesson and SDPO consolidation harm the policy;
  raw-record consolidation is neutral; consolidating the grounded mechanism facts (as the teacher context, on the
  train-feature contexts plus self-posed practice contexts, 30 steps, tail-bucket reverse KL because OEL's default
  top-k KL has a degenerate optimum; 120 steps, lr 2e-4) improves Ornith weights-only on unfamiliar objectives: 25 / 32 vs frozen 51 / 96,
  achieved +0.25 p 0.016, return +0.17 p 0.008 over 8 worlds, with the pre-specified recipe holding on held-back
  worlds (RESULTS R2g).
* **The numerical core (ARROW) is not yet useful**: it does not learn transferable competence from 200k simulated
  steps, with or without Ornith's experience. Its world model may still be useful later as a source of grounded
  predictions; its actor should not control action selection until it beats Ornith-in-context somewhere.

**Recommended unified architecture (from these results):**

1. **Policy:** Ornith (native tool calls), acting with its episode history in context.
2. **Working experiential memory:** the common experience store (verbatim, provenance-tagged records) plus a
   grounded mechanism-fact layer re-extracted from the records after every objective and given in context — the
   component that demonstrably drives improvement today (R2, R4).
3. **Persistent consolidation:** periodically distil the fact layer into a LoRA adapter (repeated cycles keep
   improving the weights-only policy, RESULTS R6, but drift accumulates: gate every cycle) by on-policy context
   distillation with a proper (tail-bucket) KL, on the decision contexts the agent met plus self-posed practice
   contexts, and **accept an adapter only if it beats the frozen policy weights-only on held-out objectives**
   (the gate that OEL- and SDPO-consolidated adapters would have failed). Keep the memory as the source of truth;
   weights are a compressed, verified cache of it that frees context and survives without retrieval.
4. **Numerical core:** research track (world-model predictions as grounded facts, not action selection) until it
   beats Ornith-in-context on some measure.

Not recommended from this evidence: LLM-written generic lessons as the knowledge format; SDPO-style one-step
self-feedback consolidation; letting a learned value or a numerical actor select actions.

## 9. Running

```bash
export CAM_REUSE_HOME=/workspace/cam-reuse HF_HOME=$CAM_REUSE_HOME/hf_home HF_HUB_OFFLINE=1
PY=$CAM_REUSE_HOME/venvs/cam-reuse/bin/python      # see UPSTREAM.md "Python environment"
$PY cam_reuse/scripts/embed_inventory.py                                    # Ornith embeddings (1 GPU job)
$PY cam_reuse/scripts/run_ornith_servicelab.py --mode frozen --worlds 0-7 --objectives all1 --out DIR
SRC=DIR C=CYCLE_DIR bash cam_reuse/scripts/path_a_cycle.sh                  # Path A: extract, consolidate, evaluate
DEVICE=cuda bash cam_reuse/scripts/launch_pathB_mw.sh                       # Path B: multi-world training
$PY cam_reuse/scripts/run_servicelab.py --agent arrow --world 0 --objectives train6 --init CKPT --out DIR
$PY cam_reuse/scripts/report.py frozen=DIR1 lora=DIR2 --pairs lora:frozen --features test
$PY cam_reuse/scripts/backup_state.py NAME PATHS...                         # durable backup
```
