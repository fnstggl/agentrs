# CAM Live: implementation-level audit of how it learns (AUDIT-1)

Auditor: AUDIT-1 (with two read-only sub-auditors: AUDIT-1b for prior experiments, evaluator independence and
memory evidence; AUDIT-1c for the inventory of experience stores). Date: 2026-12-08.
Code: `cam_live/` at commit `c8db8c48a` (branch research/cam-continual-learning; identical to feat/cam-live at the fork).
Data (read-only): the live lineage `/workspace/agentrs/runs/cam_live/live/discord-100-*` (planning run + 24 live
runs, warm-started one from the next), `/workspace/agentrs-lclreval-runs`, `/workspace/agentrs-rf-runs`.
Nothing under those paths was modified. The 9B backbone was never loaded; no credential stores were opened.

Tags follow `README.md`. `[CODE f:l]` means `cam_live/src/cam_live/f` at line l, commit c8db8c48a. `[EMP-ours]` is
a measurement made for this audit (script and output named). `[RUN p]` is a log or checkpoint file read under the
run root. `[DOC p]` is a claim made by CAM's own documentation; it was checked only where stated. Claims relayed from
a sub-auditor are marked (1b) or (1c). They carry that sub-auditor's pointers; I re-checked those marked "verified".

Run numbering follows the operator's notes and the `init/source.json` warm-start links:

| run | directory |
|---|---|
| 18 | `discord-100-live-20261204T071323Z` |
| 19 | `discord-100-live-20261205T073710Z` |
| 20 | `discord-100-live-20261205T204716Z` |
| 21 | `discord-100-live-20261206T025356Z` |
| 22 | `discord-100-live-20261206T054034Z` |

Run 22 is the `current_run` pointer. The script verified all 23 warm-start links: for every link, the init checkpoint
of run k+1 has the same group hashes as the last checkpoint of run k [EMP-ours `audit/cam_live_param_changes.json`
"links"].

---

## Executive summary: CAM's fundamental learning limitations

CAM Live is a frozen 9B LLM (Ornith-1.5-9B) that proposes tool calls in context, plus about 86 M trainable parameters
around it:

- a 55.1 M "experiential" transformer, encoders and decision trunk;
- 8.4 M of heads;
- 21.2 M of LoRA weights and a latent bridge;
- a 0.95 M learned intrinsic reward.

What the code and the checkpoints show:

1. **In deployment, behaviour is set almost entirely by context, not by learned weights.** In run 22:
   - The LCL policy authority `alpha` was 0.0 in 218 of 218 decisions [EMP-ours, `decisions.jsonl`].
   - The learned value U was at most 0.006 in any decision; the median of each decision's largest U was 0.0002.
   - The learned residual of LA moved the backbone prior by total variation 0.0000 (1c).
   - About 70 % of executed actions were chosen by the LLM's in-context generation alone (1c).

   What the agent accumulates and actually uses is therefore contextual and episodic: prompt digests, OWN RECORDS,
   carried notes, plan threads. It is not parametric [CODE agent.py:3582-3615, lcl_agent.py:401-548 (1c)].
2. **Most parametric "learning" is driven by near-zero-information targets, and Adam turns it into full-size
   steps.**
   - 656 of the 717 frequent updates in run 22 are LCL per-decision steps. Their targets are almost all zero:
     - mean target 1.9e-4;
     - 0 verified positives in 717 batches.
   - The median gradient norm of those steps is 1.2e-4, yet each moves the experiential group by a median L2 of 0.10.
     The ratio of weight change to gradient is about 700, against 0.05 for steps on matured outcomes. AdamW is
     invariant to gradient scale [EMP-ours, `learner/learner_updates.jsonl`].
   - These steps make up:
     - 81 % of the summed step length of the core (84 % of the learner-logged steps; the meta-learner's 53 policy
       updates add 4 %);
     - 83 % of the summed probe drift of the belief b.
   - By construction they exclude the retention regulariser. `run_providers` restricts a step to the named provider
     [CODE credit/learner.py:380-400].
3. **Two of the four trainable groups (semantic adapters and reward) barely learn or never learn.**
   - The intrinsic reward R_psi did not change over the whole live lineage: relative change exactly 0. In run 22,
     0 of 217 meta-updates were applied because every verified utility equals 0 [EMP-ours; RUN meta_updates.jsonl].
   - LoRA and the bridge changed by 0.4 % over the whole live lineage, as a relative L2 norm. All 6 slow steps in run
     22 were reverted by the held-out guard. The adapter learning rate sits at its 1/16 floor, and the adapter
     optimizer has no state [EMP-ours `audit/cam_live_optimizer_state.json`].
   - The backbone is frozen.
   - Only the experiential group and the heads move: 5.8 % and 18.8 % relative change over run 1 → run 22.
4. **Forgetting happens, and CAM's own gate sees it only within a run.**
   - Within a run, the promotion gate refused checkpoints for "forgetting" three times and rolled back:
     - twice in the run at 20261201T062427Z;
     - once in run 22.
   - Across warm starts the gate is blind, because the first promotion of every run has no baseline
     [CODE credit/checkpoint.py:948, 972-990].
   - Decision agreement with the frozen reference policy on three earlier task families fell from 1.0 (runs at
     12-01 / 12-02) to 0.25, 0.125 and 0.0 at run 22's first promotion, which was promoted [EMP-ours from RUN
     `learner/promoted/promotions.jsonl`]. These are 24-record sets, so the numbers are coarse.
5. **Weight changes across the lineage behave like a random walk, not like accumulation.**
   - Runs 18→22, experiential group: the cumulative displacement is 2.63 %. The root-sum-square of the five per-run
     displacements is 2.66 %. Successive runs move in almost uncorrelated directions.
   - There is no protected, frozen or isolated parameter subset apart from the backbone and the detached semantic
     projection. No module is versioned [EMP-ours].
   - A rollback restores old weights but discards the optimizer moments. In run 22, Adam step counts are 1-94 after
     the rollback, against up to 2740 at the run's init checkpoint [CODE credit/checkpoint.py:1190-1206; EMP-ours].
6. **Every learned readout sits on a trunk that changes at every decision.**
   - What reads the trunk:
     - heads;
     - the Bayesian fast layer over phi, with forgetting 0.999 per update and a reset at every warm start;
     - retention anchors;
     - the predictor cache.
   - Replay re-encodes raw items through the current network, which is consistent but means nothing old is
     reproduced exactly.
   - The analytic fast layer accumulates evidence across feature bases that keep changing (1c).
   - Retention regularisation constrains only `b` and `z_chosen` on 8 anchors. It runs in 8.5 % of the updates (61 of
     717) and never in the heads [CODE credit/retention.py:47-49, 160-183].
7. **No experiment has shown retention on genuinely held-out tasks.**
   - There is no performance matrix R[t,i] and no backward-transfer measurement.
   - The best positive result, LCL's "held-out transfer" (E8 5-7/8 vs F 0/8), uses held-out goals inside the same
     ServiceLab world. 92 % of the components the test features need are shared with training (1b).
   - It used n = 1 run per arm and a fixed full authority that the deployed gate never grants.
   - Transfer to other mechanics was negative (0/4 vs 1/4).
   - No matched experiment shows that memory or carried context improves task performance (1b).
8. **The weights' spectra are collapsing.**
   - Over the lineage, the stable rank of almost every trained matrix fell steadily. The core mean went from 163 to
     48; the residual output projections went from 67-83 to 8-15.
   - Over the same span, norms (643.3 → 643.6), RMSNorm gains and the dead-unit proxy (0) stayed flat, and the entropy
     effective rank fell only from 0.89 to 0.86 [EMP-ours §10].
   - A few directions are growing. That is consistent with thousands of correlated updates on a near-constant
     target [HYP].
   - Functional plasticity, meaning the ability to fit a new mechanism, has never been measured.
9. **Targets are bootstrapped without a target network, and part of the world model is self-predictive.**
   - LCL's n-step values bootstrap from the online network [CODE predict/lcl.py:388-404].
   - The latent transition head regresses a stop-gradient `b_next` produced by the same network
     [CODE predict/providers.py:54-66, 220-226]. This setup is prone to collapse; CAM's own EU work measured belief
     collapse (pairwise distance 0.52 → 0.05-0.08) [DOC in CODE nn/decision.py:112-117].

**Bottom line for this lab:**

- CAM Live has no mechanism for cumulative parametric knowledge.
- Its weights take unconstrained AdamW steps on degenerate targets.
- Its retention protection is a coarse checkpoint-selection gate that is reset at every warm start.
- The behaviour that matters comes from a frozen LLM reading text memories.

A new continual-learning mechanism therefore has to supply three things: a learning signal that carries information,
a way to protect what was learned, and a path by which learned weights earn decision authority. A better optimizer
alone would not be enough. Plug-in points and a CPU baseline are in §11.

---

## 1. Trainable components and parameter counts

Counts are taken from the run 22 checkpoint `ckpt_00000266` (MANIFEST `n_params`, safetensors headers)
[EMP-ours; RUN `checkpoints/ckpt_00000266/weights/*.safetensors`]. The configuration is `configs/cam_live_lcl_2gpu.yaml`,
which extends `cam_live.yaml` with scale 50m, d_model 768, 6 layers, 12 heads, d_ff 1024, 8 slots, F = 128 and
max_context 256 [CODE ../../configs/cam_live.yaml; RUN run.json].

| group (optimizer) | module | params | trained by | notes |
|---|---|---:|---|---|
| backbone_frozen (none) | Ornith-1.5-9B (Qwen3.5 hybrid: 8 full-attention and 24 Gated-DeltaNet layers, hidden 4096) | ~9 B | nothing | `requires_grad=False` [CODE nn/api.py:19-22] |
| semantic_adapters (AdamW, lr 5e-5 × trust scale, clip 0.5) | LoRA r=32, alpha=32 on q/v_proj (8 layers) and in_proj_qkv (24 layers): 80 tensors | 13,893,632 | slow step: bridge_grounding, world_model_adapters, evaluator_adapters, plus adapter graphs of the frequent losses; guard-gated | B is zero-initialised [CODE nn/backbone.py:218-229] |
| | LatentBridge (b → 8 virtual tokens, cross-attention into 6 decoder layers) | 7,276,672 | same | `xattn.out` zero-initialised [CODE nn/backbone.py:259-273] |
| experiential (AdamW lr 1e-4, wd 0.01 on ≥2-D, clip 1.0, 8-step warm-up) | ExperientialCore (6 pre-norm blocks with time-biased causal self-attention, cross-attention to 8 persistent slots, gated slot write) | 36,615,656 | all frequent losses that reach b, h or z | [CODE nn/core.py:157-291] |
| | ExperienceTokenizer (content, value, time-gap channels) | 6,033,218 | frequent losses | includes `sem_proj` 12288→384→768 (5.01 M), applied with detached weights, so effectively frozen [CODE nn/tokens.py:107-115, 222-226; nn/model.py:114] |
| | DecisionTrunk z = F(b, e_a, e_g) | 4,720,128 | frequent | [CODE nn/decision.py:92-134] |
| | FeatureMap phi = Phi(z, e_q), unit-norm, F = 128 | 3,343,104 | frequent (world, fast_prior) | [CODE nn/decision.py:137-165] |
| | Action / Goal / Query encoders | 621,312 / 590,592 / 765,696 | frequent | [CODE nn/decision.py:35-89] |
| | `lcl_attend` CandidateAttention (registered in the experiential group) | 2,362,368 | lcl, frequent | initialised fresh when LCL arrived (run at 20261130T180728Z: 135 → 143 tensors) [EMP-ours] |
| | FastPrior (learned prior of the Bayesian fast layer) | 33,539 | fast_prior loss | [CODE nn/fast.py:592] |
| heads (AdamW lr 3e-4, wd 0.01, clip 1.0) | predict_world (ensemble outcome heads) | 1,022,954 | world_model | |
| | predict_transition (z → b_next) | 1,977,600 | world_model (transition term) | |
| | predict_evaluator | 783,192 | evaluator (signed verified outcomes only) | |
| | predict_policy (CandidatePolicy) | 702,339 | the meta-learner's intrinsic-reward policy update, which also writes `exp.trunk` [CODE reward/metalearner.py:600-645] | used by the retention metric `decision_agreement` |
| | predict_consequence / predict_content / predict_downstream | 286,975 / 284,448 / 84,195 | consequence (also a per-decision head-only refresh with its own AdamW, lr 1e-3, not checkpointed) / content / downstream | [CODE predict/consequence.py:383-445] |
| | lcl_value, lcl_intent (3-member ensembles), lcl_verified | 790,278 ×2, 198,657 | lcl | [CODE predict/lcl.py:176-192] |
| | credit_cocoa (HindsightModel), credit_rudder (ReturnDecomposer) | 925,696 / 559,361 | cocoa, rudder (latents detached by default) | [CODE credit/providers.py:484-546, 693] |
| reward (Adam lr 1e-4, meta-gradient only) | IntrinsicReward R_psi with its GRU lifetime context | 949,121 | meta-learner only | never offered to the learner [CODE credit/learner.py:414-432] |
| buffers (not trained) | world prior / normaliser, bridge and calibration statistics, reward normalisers | 611,240 | running statistics | |

- **Total persistent trainable:** 85,611,011 parameters, plus 611 k buffers [RUN MANIFEST n_params].
- **Other learned state that is not a neural weight:**
  - the Bayesian fast state, F×F per outcome kind (1.6 MB);
  - LA trust state (10 MB);
  - LCL betting-test state;
  - calibration tables.
  - See §3.

## 2. Which weights actually change with experience

Script: `audit/scripts/cam_param_changes.py`. Output: `audit/cam_live_param_changes.json`, which holds:

- every comparison;
- per-group and per-module ‖Δθ‖ and relative change;
- per-tensor relative change for the detailed comparisons.

Relative change is rel = ‖θ_B − θ_A‖₂ / ‖θ_A‖₂ [EMP-ours].

Checkpoint availability:

- Each run keeps only its 2 newest runtime checkpoints [CODE ../../configs/cam_live.yaml `runtime.keep_checkpoints: 2`].
- Its `init/checkpoint` is the previous run's last checkpoint.
- Runs that attempted a promotion (6 of the 24) also keep their promoted checkpoints, under `learner/promoted/`.

So "first → last within a run" means init → last.

### 2.1 Runs 18-22 (relative change per group)

| comparison | model_version | experiential | heads | reward | semantic_adapters |
|---|---|---:|---:|---:|---:|
| run 18 init → last | m3371.11 → m3497.12 | 0.00816 | 0.0322 | 0 | 0.000219 |
| run 19 init → last | m3497.12 → m3733.12 | 0.00998 | 0.0232 | 0 | 0 |
| run 20 init → last | m3733.12 → m4088.13 | 0.0125 | 0.0462 | 0 | 0.000185 |
| run 21 init → last | m4088.13 → m4173.13 | 0.00524 | 0.00792 | 0 | 0 |
| run 22 init → last | m4173.13 → m4597.13 | 0.0189 | 0.0537 | 0 | 0 |
| run 22 promoted #1 → #2 (refused, "forgetting") | m4503 → m4796 | 0.0136 | 0.0451 | 0 | 0 |
| run 22 rollback (#2 → #3 = #1) | m4796 → m4503 | 0.0136 | 0.0450 | 0 | 0 |
| consecutive runtime checkpoints, run 22 (265 → 266) | | 0.00066 | 0.000098 | 0 | 0 |
| **cumulative run 18 init → run 22 last** | m3371 → m4597 | **0.0263** | **0.0884** | **0** | **0.000383** |
| **cumulative whole live lineage (run 1 init → run 22 last)** | m73.6 → m4597.13 | **0.0579** | **0.188** | **0** | **0.00395** |

Random-walk check: if per-run displacements were uncorrelated, the cumulative experiential displacement over runs
18-22 would be the root-sum-square of the five per-run values, 0.0266. The observed value is 0.0263. The
displacements are therefore close to orthogonal, and the five runs did not push the representation in a consistent
direction [EMP-ours]. For the heads the RSS is 0.082 and the observed value is 0.088, a slight positive correlation.

The whole-lineage numbers are in §2.3.

### 2.2 What does not change

- **Reward group (R_psi).** It did not change in any comparison: relative change exactly 0 over the entire live
  lineage [EMP-ours]. In run 22 every meta-update was skipped: 217 of 217 had `applied: false`, with the reason
  "zero_advantage: all ... query utilities equal their baselines ... utility in [0, 0]" [RUN `meta_updates.jsonl`].
  The verified utility of the discord objective is 0 in every reading.
- **LoRA and the bridge.** Relative change is at most 0.04 % per run and 0.4 % over the lineage.
  - In run 22, 6 slow attempts were made and all were reverted by the guard [RUN `learner/learner_updates.jsonl`;
    (1c)].
  - The adapter optimizer is stored with lr 3.125e-6, which is 5e-5 × the 1/16 backoff floor, and with **no
    per-parameter state** [EMP-ours `cam_live_optimizer_state.json`].
  - Because `proposal_learning` is off, LoRA is never trained on action quality [CODE agent.py:198, 1232-1235].
- **Semantic projection `exp.tokenizer.sem_proj`** (5.0 M). It is frozen by detaching its weights
  [CODE nn/tokens.py:222-226]. The per-module table in §2.3 confirms it never changes; the CPU probe confirms the
  same (§11).
- **Backbone.** Frozen by construction.

### 2.3 Module-level ranking (whole lineage and runs 18-22)

Selected modules. Rel is relative to the start checkpoint; each module aggregates the same sub-module across the 6
core blocks [EMP-ours, `cam_live_param_changes.json` → comparisons `run1init->run22last` and `run18init->run22last`].

| module (group) | whole live lineage rel | runs 18→22 rel | comment |
|---|---:|---:|---|
| core residual output projections `blocks.attn.out` / `ff.w3` / `xattn.out` (exp) | 0.86 / 0.89 / 0.90 | 0.33 / 0.31 / 0.31 | small-norm projections (residual init std); almost replaced over the lifetime |
| core `attn.time_bias` (exp) | 5.3 (from near 0) | 0.59 | learned elapsed-time attention bias |
| core `attn.qkv`, `ff.w1/w2`, `xattn.q/k/v` (exp) | 0.21-0.30 | 0.10-0.13 | |
| core `gate_slot` / `write_attn` / `direct` / `state_read` (exp) | 0.44 / 0.14 / 0.18 / 0.16 | 0.27 / - / - / - | |
| `trunk.ff` / `trunk.wa,wb,wg,ia,isit` (exp) | 0.25 / 0.14-0.19 | 0.10 / - | decision trunk (also written by the meta-learner) |
| encoders `action_enc.proj`, `goal_enc.proj`, `query_enc.proj` (exp) | 0.17 / 0.19 / 0.07 | | |
| `feature_map.*` (exp) | 0.06-0.09 | | basis of the Bayesian fast layer |
| RMSNorm gains (exp) | 0.003-0.05 | 0.002-0.003 | |
| tokenizer value / kind / name embeddings (exp) | 0.006-0.10 | | |
| **`tokenizer.sem_proj` (exp, 5.0 M)** | **0 (exactly)** | **0** | detached, so frozen |
| `lcl_attend.o` / `.q,k,v` (exp) | registered after run 1 init | 0.23 / 0.05 | |
| `lcl_value.body` / `lcl_verified.net` (heads) | (new in run 1) | 0.052 / 0.027 | trained on ~0 targets |
| **`lcl_intent` (heads)** | (new in run 1) | **0 (exactly)** | never received a label (no outcome was achieved) |
| `predict_policy.logit_head` / `.mid` / `.in_z` (heads) | 3.2 / 0.68 / 0.40 | 0.52 / 0.29 / 0.27 | written by the meta-learner's policy update |
| `predict_consequence.members`, `predict_evaluator.out` (heads) | 2.0 / 1.95 | 0.44 / 0.51 | |
| `predict_world.*`, `predict_transition.*` (heads) | 0.12-0.43 | 0.18 (in_z) | |
| `credit_cocoa.members` / `credit_rudder.blocks` (heads) | 0.37 / 0.02 | | |
| **`predict_downstream.*`, `predict_policy.q_head` (heads)** | **0** | **0** | never trained |
| LoRA `lora_B` (all 40) / `lora_A` (adapters) | 0.93 / 0.006 | 0.000383 for the whole group | B started at a small trained value (‖B‖ 0.06-0.09). The absolute change is tiny: ‖ΔB‖ 0.055-0.089 |
| bridge `xattn.out` / `q`, `to_mem` (adapters) | 0.91 / 0.003, 0.002 | | zero-initialised out-projection; ‖Δ‖ 0.065 |
| **R_psi parameters (reward)** | **0** | **0** | its GRU lifetime **state buffer** changes (rel 0.24) and its input normalisers drift (rel 6.7) |

Across all 23 runs, the root-sum-square of the per-run displacements is 5.77 % for the experiential group, against
an observed whole-lineage displacement of 5.79 %. For the heads it is 16.6 % against 18.8 %. The random-walk
character holds over the whole lineage, not only for runs 18-22 [EMP-ours].

Per-run experiential change per 100 frequent updates lies between 0.35 % and 0.93 %, with no trend over the
lineage [EMP-ours, `within_run_init_to_last` rows].

### 2.4 Who moves the weights (run 22, from `learner/learner_updates.jsonl`)

| trigger | updates | providers | median ‖g‖ exp | median ‖Δθ_exp‖ | Δ/‖g‖ | Σ‖Δθ_exp‖ | Σ probe Δb |
|---|---:|---|---:|---:|---:|---:|---:|
| `lcl per-decision` | 656 | lcl only | 1.2e-4 | 0.102 | ~718 | 72.5 | 5.34 |
| `matured_outcomes` | 61 | world_model, fast_prior, content, consequence, retention, lcl (+cocoa / rudder 49, evaluator 12) | 3.93 | 0.211 | ~0.054 | 13.4 | 1.08 |
| meta-learner policy improvement (`N newly rewarded decisions`; not in the learner's log) | 53 | intrinsic-reward policy gradient, R_psi frozen; writes `predict_policy` + `exp.trunk` directly (KL-targeted step, target 0.05) [CODE reward/metalearner.py:600-645, reward/inner.py:111, 138-158] | ~1.0 (pre-step) | 0.033 | | 3.6 | n/a |
| slow adapters | 6 | bridge_grounding, world_model_adapters, ... | | 0 (all reverted) | | 0 | 0 |

LCL batch metrics across the 717 updates:

- `verified_pos` was 0.0 in every batch.
- The mean `y_mean` was 1.9e-4, with a maximum of 2.1e-3.

The value head is being trained to output "nothing ever works". Because AdamW normalises the gradient, each of
those near-zero-gradient steps still moves the core about as far as an informative step [EMP-ours].

The learner applies every frequent step: there is no held-out guard on the frequent timescale. Only the slow adapter
step and the promotion gate can veto [CODE credit/learner.py:1408-1493].

## 3. Parametric, episodic and contextual learning: every store of experience

Inventory by sub-auditor 1c. I verified the rows marked ✓ in code or run files. Classes:

- P = parametric (gradient-trained weights);
- S = statistical or analytic (no gradient);
- E = episodic (raw records);
- C = contextual (text in the LLM prompt).

| store | class | influence on behaviour | bound / eviction | survives restart / warm start |
|---|---|---|---|---|
| Experiential network and heads ✓ | P | candidate scores, LCL U, slot ranking, intention and exploration text. LCL authority alpha is 0, so in run 22 these do not reweight the ordinary policy ✓ | fixed size; new heads are added fresh | ✓ / ✓ |
| LoRA + bridge ✓ | P | conditions every embedding and every generation (latent b passed to `generate_think_act`) [CODE agent.py:1987, 898; nn/backbone.py:1099, 1267 (1c)] | fixed | ✓ / ✓; effectively constant (§2) |
| R_psi + GRU lifetime context ✓ | P | intrinsic reward → policy-update targets | fixed | ✓ / ✓; never updated |
| Optimizer moments ✓ | P-aux | update size | | newest runtime checkpoint and warm start ✓; **discarded on rollback** ✓ [CODE credit/checkpoint.py:1190-1206] |
| Bayesian fast state (per-kind Bayesian last layer on phi; Joseph-form updates; forgetting 0.999; CUSUM change detector) ✓ | S | p_success, q_goal, VOI → LA and exploration | F×F per kind | restart ✓; **reset to the learned prior at warm start and at objective change** [CODE agent.py:4668, 1493 (1c)] |
| LA trust state (knowledge ≤ 512, BayesLinear ≤ 1024) | S | KL-tilt of the backbone prior; TV 0 in run 22 | bounded | ✓ / ✓ |
| LCL betting tests, repertoire ≤ 24 | S | alpha (0 in run 22 ✓), exploration rates | bounded | ✓ / ✓ |
| Experience store (SQLite + blobs) ✓ | E (raw) | replay for every provider, LCL trajectories, context window of b | **no eviction** [CODE credit/replay.py:16-17] | ✓ / **fresh**, apart from 76 copied retention records and obligations [RUN run.json init_from] |
| AnchorSet + RetentionProvider ✓ | E + stored reference outputs | MSE on b and z_chosen of 8 anchors in matured-outcome steps only ✓ | ≤ 256 per family, first come | ✓ / ✓ |
| Retention sets + reference action probabilities ✓ | E ids + cached probabilities | promotion gate (decision_agreement, neg_world_loss) | 24 records per objective | ✓ / ✓ |
| Predictor cache (phi) and meta InnerBatch latents | E/S, stale by design | fast-posterior updates, meta-gradient | ≤ 50 k / ≤ 32 | ✓ / fresh |
| Logs (decisions, events, predictions, journal) | E | not read by the policy, except WAL replay and the source of carried notes | append | ✓ |
| OWN RECORDS, observation digest, reading memory, OUTCOME EVIDENCE, operator block, identity line, open requests | C | proposer prompt (mean 28 k tokens, maximum 32.6 k of 32.8 k) | char budgets (e.g. memory 2,400; evidence 1,500; reading 10,000) | ✓ / mostly fresh |
| Carried notes (`earlier_notes`) | C | proposer prompt; up to 14,000 chars, the whole lineage's notebook | | re-staged at every warm start |
| Committed plan and plan-continuation thread | C | the plan step is the only candidate (47 of 218 decisions); the thread replaces the rebuilt prompt in 141 of 171 deliberations (1c) | ≤ 6 steps, ≤ 8 turns | **lost at restart and at warm start** |
| Intention / exploration text (from LCL heads) | C derived from P | prompt | 400 / 420 chars | rebuilt each decision |
| Persistent core state (slots carried across decisions) ✓ | would be P/S | **disabled** (`persistent_state.enabled` defaults to False) [CODE nn/persist.py:75-76] | | |

Answer to Q3:

- Within a run, CAM learns in all three ways. It takes parametric gradient steps, keeps analytic Bayesian posteriors,
  and stores episodic records.
- What reaches decisions in the live configuration is contextual: text memories in the LLM prompt.
- What survives across runs is the weights (which have no decision authority), the carried notes (contextual) and a
  small retention record set.
- The analytic fast layer, which is the closest thing to exact cumulative learning, is reset at every warm start.

## 4. Gradient flow

**Losses → parameters.** Sources [CODE credit/learner.py:1320-1350, 1408-1493; agent.py:1218-1236;
predict/providers.py:466-494].

| loss (provider) | timescale | reaches | stop-gradient / target construction |
|---|---|---|---|
| `lcl` (value, verified, intent) | frequent: 3 steps per decision via `run_providers`, plus inside matured steps | core, tokenizer (not sem_proj), action / goal encoders, trunk, lcl_attend, lcl heads | n-step targets **bootstrapped from the online network under `no_grad`; no target network** [CODE predict/lcl.py:388-404]. Hindsight relabelling of intermediate verified outcomes [CODE predict/lcl.py:356-364] |
| `world_model` | frequent | world heads, FeatureMap and query encoder (fast term), transition head, core through z and b | transition target `b_next` produced by the same network, **detached** (self-predictive latent target) [CODE predict/providers.py:54-66, 220-226] |
| `fast_prior` | frequent | FastPrior, FeatureMap (ALPaCA-style online NLL) | |
| `content`, `consequence` | frequent (+ consequence head-only refresh: 4 AdamW steps per decision, lr 1e-3, own optimizer not checkpointed, reverted on held-out rise) | heads (+ core where `core_grad`) | [CODE predict/consequence.py:383-445] |
| `evaluator` | frequent | evaluator head and trunk | trains only on outcomes with a valid verifier signature [CODE predict/evaluator.py:1-15 (1b)] |
| `cocoa`, `rudder` | frequent | their heads only | latents detached by default [CODE credit/providers.py:493, 528, 546, 693] |
| `retention` | frequent, but only in steps that include it (61 of 717 in run 22) | core, encoders, trunk | MSE / KL to **stored** reference outputs of b and z_chosen on 8 anchors [CODE credit/retention.py:47-49, 113-140, 160-183] |
| `bridge_grounding`, `world_model_adapters`, `evaluator_adapters` and adapter graphs of frequent losses | slow, every 8 applied frequent updates | LoRA and bridge (the newest 8 context items get an adapter graph) | guard: per-provider held-out loss before / after with z·SE tolerance; fail-closed; exact revert of weights and moments [CODE credit/learner.py:1-31, 1559-1750] |
| intrinsic-reward policy improvement (meta-learner inner update, applied) | per batch of newly rewarded decisions (53 in run 22) | `predict_policy` head **and `exp.trunk`** (`adapt_trunk=True`), written directly, bypassing the learner's AdamW, log and guard | functional SGD with a KL-targeted step size (target_kl 0.05); rewards from R_psi (frozen) and a bootstrap mix [CODE reward/metalearner.py:600-645; reward/inner.py:111, 138-158] |
| meta-gradient | separate | R_psi only | differentiable inner update (inner_lr 1e-2, 2 steps); **skipped when all verified utilities are equal** |

**Balancing.** One provider's share of the experiential gradient norm is capped at 0.9 ("max_share"). PCGrad-style
projection is applied only in the slow step [CODE credit/learner.py:1442-1458, 1202-1234].

**Optimizers.** One AdamW per learner group [CODE credit/learner.py:414-432]:

- β = (0.9, 0.999), eps 1e-8;
- weight decay 0.01 on tensors with ≥ 2 dimensions, 0 on gains and biases;
- per-group gradient clipping: 1.0 / 1.0 / 0.5 [CODE config.py:130-145];
- linear 8-step warm-up per group, then a constant learning rate (`decay_steps` 0);
- live learning rates 1e-4 (experiential), 3e-4 (heads) and 5e-5 (adapters) [CODE ../../configs/cam_live.yaml optim];
- R_psi: separate Adam with lr 1e-4 [CODE reward/metalearner.py:368].

The PyTorch AdamW used here skips parameters whose `.grad` is None. Unused parameters are therefore neither decayed
nor moved [CODE credit/learner.py:1460-1467; PyTorch AdamW semantics].

**Optimizer state at the run 22 checkpoint** [EMP-ours `audit/scripts/cam_optimizer_state.py` →
`cam_live_optimizer_state.json`]:

| group | Adam steps | coordinates with √v̂ < eps | Adam direction at zero gradient: ‖lr·m̂/(√v̂+eps)‖ | weight-decay step ‖lr·wd·θ‖ | ‖θ‖ |
|---|---|---:|---:|---:|---:|
| experiential | 13-94 | 1.6 % | 0.152 | 0.00062 | 643.3 |
| heads | 1-94 | 10.9 % | 0.389 | 0.00036 | 164.9 |
| semantic_adapters | no state | | | | |

A step from momentum alone is about 250 times the weight-decay step. Decay is not what moves the weights.

**Four separate weight-writing paths.** The learner's AdamW (frequent and slow), the consequence head's own AdamW
refresh, the meta-learner's functional policy update (policy head + trunk), and R_psi's Adam. Only the first is in
`learner_updates.jsonl` and under its clipping and balancing. All of them write into the shared trunk or heads.

**Persistence across restarts.**

- Optimizer states are saved by parameter name in the newest runtime checkpoint and carried by warm start. Run 22's
  init checkpoint had heads steps up to 2740 (run 20: 2300 → 2655), so the step counts do continue across runs
  [EMP-ours].
- **A promotion refusal resets them.** The promoted checkpoint keeps no optimizer state, and `promote_learner`
  calls `opt.state.clear()` [CODE credit/checkpoint.py:1190-1206]. After run 22's rollback the moments restarted
  from step 1, and the next steps were full bias-corrected Adam steps.
- The consequence-refresh optimizer is not checkpointed.

## 5. How state, action, effect, policy and value interact

```
items H_t ─tokenizer─▶ x ─ExperientialCore(+slots, persist off)─▶ h [B,T,768], b [B,768]
action text ─tokenizer+ActionEncoder─▶ e_a [B,N,768]     goal ─GoalEncoder─▶ e_g     query ─QueryEncoder─▶ e_q
z = DecisionTrunk(b, e_a, e_g) (+ CandidateAttention(e_a, h))                      [B,N,768]
phi = FeatureMap(z, e_q) (unit norm, last coord constant)                          [B,N,Q,128]
 ├─ world heads (z) + Bayesian fast layer (phi)        → outcome predictions, p_success, VOI
 ├─ transition head (z, dt, b) → b_next (stop-grad target)
 ├─ evaluator (b, z, g) on signed verified outcomes;  downstream value; consequence / content heads
 ├─ policy head (z, b) → retention metric decision_agreement; R_psi inner update
 ├─ LCL: Q(z|g), P_verified(z), I(z|u)  → U(a) → pi_ord ∝ pi_base·exp(alpha (U−E U)/σ)   [alpha = 0 live]
 └─ credit: RUDDER / COCOA heads on detached (z, b)
action choice: pi0 = LLM samples' votes (≈80 %) + LLM log-prob scores + novelty  →  LA residual  →  LCL tilt / probe /
               experiment / recovery modes  → executed action; or a committed-plan step (only candidate)
```

- **One shared representation.** b and z feed every head, so every loss moves the representation that every other
  head reads [CODE nn/decision.py:1-12; learning_api.py:58-94].
- **No separate state, action and effect models.** There is no factored transition model, no causal structure and no
  per-mechanism module. The "effect model" is the world, transition and consequence heads on the shared z.
- **Where the policy comes from.** The policy that acts is the LLM's sampling distribution, tilted by learned values
  only when betting tests grant authority [CODE predict/lcl.py:30-48, 519-560]. In the live lineage they never
  granted it: alpha was 0 in 218 of 218 decisions in run 22, and the consequence level was 0.10 [EMP-ours; (1c)].
- **Value estimators in practice.** These are LCL's bootstrapped Q heads (targets ≈ 0 live), the evaluator, the
  downstream value and R_psi (constant). None influenced ordinary action selection in run 22.

## 6. Representation drift

- **Heads read a moving trunk.** Every frequent update (all 717 in run 22) changes the core and trunk. The probe
  change of b has a median of 0.0065 per LCL step and 0.014 per matured step [RUN learner_updates.jsonl
  `prediction_change`]. No head, fast posterior or calibration table is re-fitted to the new features, apart from
  through its own gradient steps.
  - The Bayesian fast layer accumulates posterior evidence over phi computed by earlier weights. It forgets
    geometrically (0.999 per update), resets on CUSUM change detection, and resets at warm start
    [CODE nn/fast.py:571-590, 704-730, 924-967; (1c)].
- **Replay recomputes latents.** `encode_decisions` re-encodes raw stored items with the current model
  [CODE learning_api.py:58-94]. Stored records carry no latents [CODE contracts.py:520-545 (1c)]. The backbone
  embedding cache is keyed by text and invalidated on any adapter change [CODE nn/backbone.py:633-700 (1c, verified
  in part)].
- **Stale by design.** Anchor reference outputs, retention reference action probabilities, meta InnerBatch latents
  (≤ 32) and the predictor cache (≤ 50 k phi rows) are stale by design. One defect: the goal-embedding cache in
  `feedback/agent_hook.py:63-80` is never invalidated (1c). It affects only an observation-only value model.
- **Protection.** The frozen parts are:
  - the backbone;
  - `sem_proj` (detached);
  - parameters that receive no gradient in a step (skipped by AdamW).

  Nothing is protected by design: there is no parameter isolation, no projection on the frequent timescale, no EWC
  and no frozen module set. Retention is a soft L2 / KL penalty on two latents in 8.5 % of the steps, plus the
  checkpoint gate.
- **Consequence for any analytic or cumulative readout.** The sufficient statistics of an exact learner on phi would
  be invalidated by every frequent step. A cumulative analytic head on CAM needs a frozen or versioned feature map.
  This is the central obstacle to "Architecture A/D on CAM" [HYP].

## 7. Does memory retrieval beat a matched baseline?

No matched evidence exists that it improves task performance (1b):

- **Past-objective records** (EH8 vs E8): 0.367 vs 0.412. The comparison is unpaired, across commits
  [DOC docs/LCL.md:279-293].
- **OWN RECORDS ablation:** one seed, effect in the wrong direction [DOC docs/ST.md:202, 222].
- **Persistent core state:** −0.006 ± 0.006 over 9 pairs [DOC docs/RESEARCH_REPORT.md:119]. It is now disabled.
- **CB2 outcome evidence in the prompt** and **RF "observe"** (−0.14, not significant): no effect
  [DOC RESEARCH_REPORT.md:104-107; RF.md:312].
- **ActionHistoryReadout:** improved held-out prediction only, with full window vs newest 3 items at 0.95-0.98 vs
  0.88-0.92 AUROC, and +0.052 [0.001, 0.110] over a heuristic on one run. It lost on another run [DOC docs/EU.md:94-104].
- **Carried notes:** never evaluated. The operator's own replay (memory note) found carried-note contents stale and
  misleading ("DDG DEAD", "CANNOT create channels").

## 8. Evaluator and verifier independence

- **Live.** The verifier is a separate process under a separate service uid with its own signing key. It is not a
  model, and it judges the task file the operator started it with. The learner holds only a `RemoteVerifier`
  [CODE runtime/verifier_service.py:1-26, 63; runtime/verifier.py:1-6 (1b)].
  - Labels from that path cannot be produced by the learner.
  - The policy chooses which data gets collected, which gives an off-policy gap [DOC LC.md:416-421].
  - Some training targets are not verifier outputs: the world-model rows on self-asked questions and the RF ledger
    (1b) [DOC RF.md:57-61, 111-116].
- **Evaluations (ServiceLab, FeedbackLab).** `SLVerifier` is an in-process object that reads the environment's own
  log. Its default signing key is hard-coded in the same module, so independence holds by convention only
  [CODE eval/servicelab.py:323-397 (1b)].
  - An attribution bug mislabelled health checks: up to 21 of 64 per arm in the non-learning arms
    [DOC LCL.md:118-131].
- **The promotion gate's "independent" metrics** are CAM's own held-out losses and its retention sets. They are
  independent of the training batch, not of CAM.

## 9. Previous continual-learning and retention experiments

(1b; the ServiceLab split was verified in code: `TRAIN_FEATURES` / `TEST_FEATURES`
[CODE eval/servicelab.py:64-65].)

| experiment | what was measured | held out? | result |
|---|---|---|---|
| LCL ServiceLab re-evaluation (`agentrs-lclreval-runs/cur`, `e66`, `super`) | return and achieved goals on 4 test features × 2 passes, frozen weights at fixed full authority (`alpha_fixed=4`, explore 0) | held-out **goals** in the same world. 92 % of the components the test features need are shared with training (1b computed from `World.make`). Not held-out environments | E8 − F +0.286 [0.193, 0.371]; E4 6/8, E8 7/8 vs F 0/8. n = 1 run per arm, and the 8 objectives are not independent. "E8 − E4 −0.109 (p 0.26)" is reported as "preserved", but it is a second pass over the same features, not a test of interference [DOC LCL.md:237-255; RUN cur/w0] |
| LCL, other mechanics (world 1) | the same | genuinely different mechanics | **negative**: E8 0/4 (return 0.000) vs F 1/4. CAM repeated world 0's variant in 63 of 64 decisions [RUN cur/w1; DOC LCL.md:259-268] |
| LC cycles (v2, v2xl) | gain over a no-learning arm, 8 worlds | same-world test features | +0.070 / +0.136. Docs only: runs not on disk. Other mechanics −0.078 [−0.136, −0.021] [DOC LC.md:8-46, 393-424] |
| RF FeedbackLab | "last-200 truth" within the same lifetime | no | +8.7 [−1.4, 18.8]; gated +3.8 [−0.7, 8.3] — inconclusive [DOC RF.md:264-371] |
| RF §6 (unmerged branch) and `agentrs-rf-runs/w0` | relevance AUC; transfer from decoy-trained weights | no | AUC 0.47-0.55 (chance). Results on disk but in no document: RLRfd0 0.070 (0/8), RLRfdz 0.089 (1/8) vs ELRfz 0.414 (5/8) (1b) |
| LL | plumbing | — | measured no transfer [DOC LL.md:149-172] |
| CL-04 debug retention | NLL on held-out A-family worlds after training on B | different worlds of the same family | naive +1.77 ± 0.43 vs retention +0.32 ± 0.13. **The G_cl re-run did not reproduce it** (+2.77 vs −0.02). The naive arm also lacks replay, a confound [RUN docs/evidence/D/diagnostics.json; DOC verification/G_cl.md:169-178] |
| PS A-B-A-C streams, EU §6 | training-stream records; prediction AUC under refresh | partly | PS forgetting −0.001 (training records); EU: refresh without retention 0.947 → 0.50-0.93, with retention 0.87-0.95 (seed 0) [DOC PS.md:352-367; EU.md:220-243] |
| **live promotion gate** | retention metrics on 5 frozen families | records of earlier objectives | the table below [EMP-ours] |

Retention metrics at every promotion attempt in the live lineage [EMP-ours from RUN `learner/promoted/promotions.jsonl`].
AGR is decision agreement with the reference recorded when the set was frozen, on 24-record sets.

| run / ckpt | promoted | cm-live AGR | cm-planning AGR | mech AGR | record-item AGR | webfact AGR |
|---|---|---:|---:|---:|---:|---:|
| 20261201T013144Z #1 | yes | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| 20261201T062427Z #1 | yes | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| 20261201T062427Z #2 | **no** (neg_world_loss drops 0.36-1.11) → rollback | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| 20261201T062427Z #4 | **no** (AGR −0.54 / −0.42; NWL −4.0) → rollback | 0.458 | 0.583 | 1.0 | 1.0 | 1.0 |
| 20261201T231705Z #1 | yes | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| 20261202T204943Z #1 | yes | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| run 20 #1 | yes (no baseline) | 0.958 | **0.125** | 1.0 | 1.0 | 0.875 |
| run 22 #1 | yes (no baseline) | 0.833 | 1.0 | **0.25** | **0.125** | **0.0** |
| run 22 #2 | **no** → rollback | 0.542 | 0.917 | 0.0 | 0.75 | 1.0 |

Findings from the live gate:

- The world-model loss on the old families also worsened across the lineage. For record-item, −6.07 (12-01) became
  −9.00 (run 22 #1); the full table is in the JSON.
- **Privileged information (1b).** No direct label leak was found. Oracle quantities are logged for evaluation only.
- **Structural privilege relative to deployment.** ServiceLab gives a dense, immediate, per-action attributed reward
  (`acceptance_gain.<action>`) and a verified health label for every install [CODE eval/servicelab.py:269, 281].
  Live has nothing comparable.
- **Task boundaries.** Objective ids drive replay mixing and resets. No experiment removes task boundaries.
- **Contamination.** The RF relevance network was refitted on held-out trajectories; this was fixed on the branch
  (1b).

## 10. Plasticity indicators over the lifetime

Script: `cam_param_changes.py`, plasticity pass. Output: `audit/cam_live_plasticity.json`. Points: every 4th run's
init plus runs 18 and 22 and run 22's promoted checkpoints.

Indicators:

- group and module norms;
- effective rank exp(H(σ/Σσ)) and stable rank of every matrix of the core, trunk, feature map, encoders, LCL / policy
  / world / transition heads and the bridge;
- RMSNorm gain statistics;
- a SwiGLU unit "weight-dead" proxy (‖w1_j‖·‖w2_j‖·‖w3_{:,j}‖ < 1e-3 of the median);
- persist_rho;
- ‖B·A‖_F of LoRA.

These are weight-based proxies only. Activation-based dormant-unit fractions need inputs and were not computed.

| point (lineage) | model_version | ‖θ_exp‖ | ‖θ_heads‖ | effective-rank fraction, core blocks (mean) | stable rank, core blocks (mean) | effective-rank fraction, all tracked | SwiGLU weight-dead fraction | RMSNorm gain mean | LoRA ‖BA‖_F total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| planning ckpt_95 (= run 1 init) | m73.6 | 643.32 | 160.3 | 0.8902 | 163.3 | 0.8586 | 0 | 1.000 | 0.065 |
| init of 20261130T233954Z | m433.7 | 644.96 | 176.8 | 0.8887 | 142.1 | 0.8494 | 0 | 1.000 | 0.088 |
| init of 20261201T054306Z | m1127.10 | 644.70 | 177.3 | 0.8835 | 96.8 | 0.8470 | 0 | 1.000 | 0.113 |
| init of 20261203T080614Z | m2233.11 | 644.39 | 178.0 | 0.8742 | 71.7 | 0.8432 | 0 | 1.000 | 0.113 |
| init of 20261203T234638Z | m3003.11 | 644.16 | 178.5 | 0.8655 | 56.2 | 0.8398 | 0 | 1.000 | 0.113 |
| run 18 init | m3371.11 | 644.02 | 178.7 | 0.8640 | 55.0 | 0.8390 | 0 | 1.000 | 0.113 |
| run 19 init | m3497.12 | 643.96 | 178.9 | 0.8636 | 55.4 | 0.8389 | 0 | 1.000 | 0.114 |
| run 22 init | m4173.13 | 643.67 | 179.2 | 0.8614 | 53.3 | 0.8377 | 0 | 1.000 | 0.115 |
| run 22 promoted #1 | m4503.13 | 643.57 | 179.4 | 0.8588 | 50.0 | 0.8365 | 0 | 1.000 | 0.115 |
| run 22 promoted #2 (refused) | m4796.13 | 643.47 | 179.6 | 0.8568 | 46.3 | 0.8357 | 0 | 1.000 | 0.115 |
| run 22 last (ckpt_266) | m4597.13 | 643.55 | 179.4 | 0.8579 | 48.1 | 0.8362 | 0 | 1.000 | 0.115 |

Stable rank by matrix type, planning checkpoint → run 22 last [EMP-ours]:

| matrix | stable rank, start → end | change in effective rank |
|---|---|---:|
| core residual output projections `attn.out` / `ff.w3` / `xattn.out` | 67 / 79 / 83 → 11 / 15 / 8 | −9 % |
| core `attn.qkv` | 310 → 71 | −1 % |
| core `ff.w1` / `ff.w2` | 223 / 223 → 72 / 80 | −1 % |
| core `gate_cand` / `gate_slot` | 128 / 147 → 20 / 23 | |
| `trunk.ff.w3` | 193 → 31 | |
| `predict_policy.in_z` / `.mid` | 56 / 24 → 7.4 / 3.5 | −3 % / −10 % |
| encoders, trunk inputs, feature map, `write_attn` | about 190-195 → 50-110 | below 1 % |

Reading:

- **What is flat** [EMP-ours]:
  - weight norms: experiential 643.3 → 643.6, so weight decay balances growth;
  - RMSNorm gains: mean 1.000, standard deviation below 0.01;
  - no SwiGLU unit is weight-dead (0 of 1024 in every block);
  - the slot retention rho stays at 1.0. It is unused, because the persistent state is disabled.
- **What declines steadily** [EMP-ours]:
  - **Stable rank ‖W‖²_F / σ²_max falls steadily for essentially every trained matrix.** The core mean drops from 163 to
    48 (−71 %) over about 4.5 k applied updates. The decline is monotone in model version.
  - The entropy effective rank falls much less, from 0.890 to 0.858 (core mean) — about −9 % in the residual
    projections and −1 % elsewhere.
  - In other words, a few singular directions grow on top of an otherwise unchanged random bulk. This is the
    signature of many low-rank updates in strongly correlated directions. A near-constant target such as LCL's
    "everything ≈ 0", pushed 656 times per run, would produce exactly that [HYP].
  - Rank collapse of this kind is reported in the plasticity literature as a correlate of lost plasticity. That link
    is for the literature team to verify; I did not check those sources here [HYP].
- **What could not be measured.**
  - Whether CAM's functional plasticity is affected: activation rank, dormant units, fresh-task adaptation speed.
  - That requires running the network on inputs (§ "Could not verify"; Q-AUD1-1).
- **Lifetime context.** The lifetime is short — 4.6 k applied updates, 5.8 % total displacement. Loss of plasticity is
  usually reported over far longer horizons.

## 11. Recommendation: where a continual-learning mechanism plugs in, and the "existing CAM" baseline

### 11.1 Interfaces (from `nn/api.py`)

The tensor contract [CODE nn/api.py:1-23, 47-180]:

| tensor | shape | meaning |
|---|---|---|
| b | [B, 768] | belief |
| h | [B, T ≤ 256, 768] | token latents |
| e_a | [B, N, 768] | actions; `a_mask` [B, N] |
| e_g | [B, 768] | goal |
| e_q | [B, Q, 768] | queries; `q_mask` |
| z | [B, N, 768] | decision latent |
| phi | [B, N, Q, 128] | features (unit norm, last coordinate 1/√128) |

Insertion points, from least to most invasive:

1. **Analytic or cumulative head on phi or z (Architecture A).** Replace or augment `FastBeliefState`
   [CODE nn/fast.py:704]. It is constructed by `model.new_fast_state()` and shared by Predictor and learner
   [CODE agent.py:1246].
   - An exact cumulative ridge / RLS: forgetting 1.0, Cholesky or square-root form, persisted across warm starts
     instead of reset [CODE agent.py:4668].
   - Prerequisite: freeze or version the feature map, i.e. `exp.feature_map` + trunk + core, or a snapshot `phi_v`,
     because every frequent step changes phi (§6).
2. **New head or module.** `model.register_head(name, module, group)` [CODE nn/model.py:320-332] plus a
   `LossProvider` with `name, timescale, weight, eligible(record), loss(model, batch, store)`
   [CODE learning_api.py:121-141], registered with `ContinualLearner.register` [CODE credit/learner.py:367-378].
   - The learner supplies batches through `encode_decisions` (a DecisionBatch of b, h, e_a, z, chosen, propensity).
   - Checkpointing (by parameter name, tolerant loading) is automatic.
   - A protected or expandable module needs its own group, because the learner's AdamW covers every parameter in
     `experiential` / `heads`.
3. **Constrained shared-weight updates (Architecture C).**
   - Wrap `ContinualLearner._frequent_update` [CODE credit/learner.py:1408-1493]. It already has per-provider
     gradients (`grads[name]`) and the parameter list.
   - `_project_update` [CODE credit/learner.py:1202-1234] already projects the **post-AdamW displacement**. It is
     currently used only for the slow step.
   - GEM / A-GEM / OGD / GPM-style projection and a held-out guard belong here. Per-decision `run_providers` steps
     must not bypass them.
4. **Decision authority.** Learned values act only through `lcl_policies` / `tilt`, with alpha granted by betting
   tests [CODE predict/lcl.py:519-560, 629-660], or through LA's residual. A new mechanism that is meant to change
   behaviour has to earn authority there; otherwise it changes nothing in live.
5. **Retention.** `AnchorSet` / `RetentionProvider` [CODE credit/retention.py:62-200] and the promotion gate
   [CODE credit/checkpoint.py:919-999]. Three gaps to fix:
   - extend them to heads;
   - include them in per-decision steps;
   - carry the gate's baseline across warm starts.

### 11.2 The "existing CAM" baseline for controlled benchmarks

`audit/scripts/cam_baseline_probe.py` imports `cam_live/src` read-only, uses no backbone weights and no checkpoints,
and runs on CPU. **Both variants run and complete a forward, backward and AdamW step** [EMP-ours
`audit/cam_baseline_probe.json`].

**(A) Full API, `full_api`.**

- Construction:
  - `CamLiveConfig.debug()` (TinyBackbone: random 2-layer LM, `lora_rank=2`; debug core d_model 64, 2 layers, 4
    heads, d_ff 64, 4 slots, F = 16, max_context 48);
  - `build_model(cfg)`;
  - `predict.heads.attach_heads(model)`;
  - `predict.lcl.attach_lcl_heads(model, LCLConfig(enabled=True))`.
- Inputs: `ExperienceItem` contexts, `ActionSpec` candidates, goal strings, `OutcomeQuery`.
- Shapes: b [3, 64], h [3, 6, 64], z [3, 4, 64], phi [3, 4, 1, 16], LCL Q [3, 4, 3].
- Parameters: 219 k experiential, 923 k heads, 42 k adapters.
- One step with CAM's recipe:
  - gradients reached 78 of 100 experiential tensors and the LCL heads;
  - `sem_proj` unchanged (frozen flag True);
  - the fast state updated.
- Time: 8.4 s (mostly the tiny backbone's construction).
- Use when the benchmark is text-based.

**(B) Standalone `CamBaseline`, `standalone`.** This is the recommended "existing CAM" baseline for vector
benchmarks (Stages 1-6).

- It is CAM's own modules:
  - `ExperientialCore(d_model=64, n_layers=2, n_heads=4, d_ff=64, n_slots=4, state_every=2, gate_bias=-2.0)`;
  - `DecisionTrunk(64, 64)`;
  - `FeatureMap(64, 32, 16)`;
  - `CandidateAttention(64)`;
  - `GoalValueHead(64, 64, 3)`;
  - `FastPrior(16)` + `FastBeliefState(forgetting=0.999, change_h=12)`.
- It is fed a `TokenBatch(x, pad_mask, time[float64 s], kind_ids, values, value_mask)` built from observation vectors.
  Three linear input maps, `obs_proj`, `act_proj` and `goal_proj` (1.5 k params), replace the semantic tokenizer;
  they are the only non-CAM parts.
- Training follows `cam_step` (CAM's recipe):
  - per-group `autograd.grad`;
  - per-group clip at 1.0;
  - 8-step linear warm-up;
  - AdamW lr 1e-4 (representation) / 3e-4 (heads), wd 0.01 on ≥ 2-D tensors.
- Result: 177 k + 25 k params, 0.4 s. The carried slot state changes the value (max |Δ| 0.008).

To be a faithful "existing CAM", a benchmark harness should also reproduce the schedule that drives forgetting in
CAM:

- frequent steps on every matured outcome, with stratified replay (recent 0.30, informative 0.20, success / failure
  0.125 each, delayed 0.15, family 0.10) [CODE credit/replay.py:64];
- additional per-decision value steps without retention;
- the retention penalty on b and z of 8 anchors;
- the promotion / rollback gate with a 0.1 drop threshold.

The probe implements the single-step recipe; the schedule is a [PLANNED] item for the implementation team.

---

## Reproduction

```
cd research/continual_learning
# comparisons (~20 min on the shared lane), then the plasticity pass (single thread: multi-threaded BLAS was 10-60x
# slower on the oversubscribed research lane)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 48-55,96-103 /workspace/venvs/clr/bin/python -I -u \
  audit/scripts/cam_param_changes.py --live /workspace/agentrs/runs/cam_live/live \
  --current discord-100-live-20261206T054034Z --out audit/cam_live_param_changes.json \
  --plasticity-out audit/cam_live_plasticity.json --plasticity-stride 4 --threads 1
#   (--plasticity-only re-runs only the plasticity pass and keeps the comparison JSON)
OMP_NUM_THREADS=4 taskset -c 48-55,96-103 /workspace/venvs/clr/bin/python -I audit/scripts/cam_optimizer_state.py \
  --ckpt /workspace/agentrs/runs/cam_live/live/discord-100-live-20261206T054034Z/checkpoints/ckpt_00000266 \
  --out audit/cam_live_optimizer_state.json
OMP_NUM_THREADS=4 PYTHONPATH=/workspace/agentrs-wt-clr/cam_live/src taskset -c 48-55,96-103 \
  /workspace/venvs/clr/bin/python audit/scripts/cam_baseline_probe.py --out audit/cam_baseline_probe.json
python3 audit/scripts/summarize_param_changes.py audit/cam_live_param_changes.json audit/cam_live_plasticity.json
```

The run-log statistics in §2.4 and the LCL alpha / U numbers come from short inline reads of
`learner/learner_updates.jsonl` and `decisions.jsonl` (regular-expression counts). They are reproducible with the
snippets described in the text.

## Could not verify / limitations

- **Checkpoint coverage.** Only init plus the two newest runtime checkpoints exist per run. Within-run trajectories
  between them are not observable, and updates discarded by rollbacks are visible only as promoted-checkpoint pairs.
- **No functional measurements.** I did not run the experiential network on stored experience, so there are no
  activation statistics, no dormant-unit fractions and no functional drift on held-out records. These need the
  backbone's embeddings or a cached-embedding path, and the backbone was not to be loaded.
- **Size of the bridge's effect on generation.** Not measured (1c).
- **aux.pt** (950 MB: anchors, meta batches, predictor cache) was not opened.
- **LC run outputs** are not on disk; the LC numbers are from the docs (1b).
- **Run numbering 18-22** is from the operator's notes. The directories are named explicitly above.
