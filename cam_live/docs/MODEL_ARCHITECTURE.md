# CAM Live — model architecture as built (DL-02)

**Update 2026-11-29 (DOC refresh).** This version describes the code at HEAD **`5b91847`** (read 2026-11-29 from the
worktree `/workspace/camlive/cam_live`). The working tree had no uncommitted code: `git status` showed only
`docs/CB.md` modified (its §9 results placeholder) and two untracked evidence files. The CB2 code
(`agent.proposer_evidence_chars`, commit 2ec236c; `agent.prior_exec_residual`, commit 5b91847) is committed and is
included; both are off by default. Sections 0-11 were corrected where the code changed after `fdab7d3`; §12 is the
decision path at HEAD with the default of every component, §13 lists where code and workstream documents disagree.
Parameter counts were **not** re-measured at HEAD (§1.5). The previous version described `fdab7d3` (read 2026-11-28
07:16–07:30 UTC) and replaced the one that described `d3ce519`.

What changed in the model code between `fdab7d3` and `5b91847` (201 commits; each item read in the code at HEAD):

* Persistent latent state of the core carried across decisions (PS, `nn/persist.py:PersistentStateChain`, K = 2
  stored anchors, per-slot retention `persist_rho`), **off by default** (`persistent_state.enabled: false`,
  551ff3b) (§3, §10, §11 item 1).
* Semantic projection of the experience tokenizer fixed by default (PS's F1, ccecf59; `representation.
  train_semantic_projection`, default false) and `optim.lr_experiential` 1e-4 in the configuration (PS-2, d6f8534)
  (§3, §7).
* Multi-step latent imagination in selection (IMP): `predict/planner.py:LatentPlanner` searches imagined
  continuations of every candidate; `predict/policy.py:ImaginationCalibration` weights them inside `thompson_policy`
  (§5, §12). Zero-mean randomised prior functions on the latent-transition ensemble (88a9f68). Content-prediction head
  `predict/content.py:ContentHead` (on by default, `PredictConfig.content`).
* History-contrastive predictive coding head `predict/cpc.py:HistoryCPCHead` (CT, 94a4493; section `history_cpc`,
  **off by default**); its learned novelty is recorded per candidate when on (CT-1, f3cd65cd) (§12).
* Learned-reward promotion by prospective, anytime-valid validity evidence with 20 never-trained control rewards
  (RW, `reward/validity.py`; `MetaConfig.promotion_rule = "validity"`, `validity_placebos = 20`); pooled first-order
  outer estimator (`MetaConfig.estimator = "auto"`); realised information value as a bootstrap input (ST-3) (§6).
* Credit units = complete segments of K = 16 top-level decisions inside an open objective (CR, `credit/segments.py`),
  pooled estimand-matched estimator selection (`credit/select.py`), per-decision fallback of the learning credit
  (CR-4) and replay of revised credit in the policy update (CR-3); held-out split by segment (§7).
* Decision rule `backbone_prior` in the configuration (CB-1, 7b9f026): the backbone's own preference over C_t is the
  prior policy; CAM's `thompson_policy` score enters as a residual whose weight is a lower confidence bound fitted on
  verified progress; hierarchical outcome-novelty factor; operator-request tool withheld (`operator_requests =
  "passive"`); OWN RECORDS section of the proposer prompt 2400 characters (§2, §5, §12).
* Goal-free mode's transferable competence learned (`reward/selfgoals.py:TransferEstimator`, 8d82f91).
* Proposer: 4 samples × 2 alternatives × 384 new tokens (ST hotfix a0f3411), window `nn.max_prompt_tokens` 8192
  (e8383fb) (§2).

The mathematics of these mechanisms is in `docs/MATH_NOTES.md` §15.

The rest of this header is the `fdab7d3` version's, kept for the record.

Written from the code. Where `CAM_LIVE_ARCHITECTURE.md` (the design contract), `docs/A/DESIGN.md` or a status file
says something else, the code is described and the difference is listed in §11. Paths are relative to
`cam_live/src/cam_live/`; a component is cited as `file:Class.method` or `file:function`.

What changed in the model code between `d3ce519` and `fdab7d3` and is described below (commit log
`5562e65..fdab7d3`; each item read in the code):

* R_psi's lifetime context is no longer reset at a new objective (KF-E05): `set_objective` calls
  `MetaLearner.new_objective`, not `new_lifetime` (§6, §9, §10). The earlier version said the opposite.
* The live policy update consumes stored retrospective credit (KF-E01): the agent sets the inner loss's credit
  function (§6, §7). The earlier version omitted this.
* The agent's randomised experiments reach the experience store and the credit-estimator selection is run on them
  (DX-1, RC-08 / G2L-6) (§7). As configured it finds no held-out units, so the default stays `simple` (§11).
* Slow-step guard and adapter step (DX rounds 1-2, G2L-4/5/9), stratified record split (INT3A-5), provider
  eligibility without the learner's own flags (G2L-8) (§7).
* Checkpoints: authorization-configuration hash, the authorization in force wins on load (DX-2, G2L-10); optimizer
  state only in the newest kept checkpoint (§8).
* Fast layer: Poisson mode search fixed (G2L-1); prediction-error change detector re-arms (G2D-1) (§4, §5).
* Backbone prompt window `nn.max_prompt_tokens` 6144 (was the preset's 2048); the proposer prompt lists every
  permitted tool and is fitted to the window (§2).

Evidence of every count: `docs/evidence/DOC/param_counts.json` (re-measured at `fdab7d3`, §1.4).

## 0. Components at a glance

| component | code | group |
|---|---|---|
| frozen backbone: ornith-ai/Ornith-1.5-9B by default since 2026-11-29d (`backbone.loader: qwen3_5`); Qwen/Qwen3-4B in `configs/qwen3_4b.yaml` and the built-in defaults | `nn/backbone.py:Qwen35Backbone` (Ornith) / `nn/backbone.py:SemanticBackbone` (Qwen3-4B), built by `nn/backbone.py:build_backbone` | `backbone_frozen` |
| LoRA adapters (q/v, all 36 layers, r 32) | `nn/backbone.py:LoRALinear`, installed in `nn/backbone.py:_Backbone._finish_init` | `semantic_adapters` |
| latent bridge (belief → 8 virtual tokens read by cross-attention in 6 decoder layers) | `nn/backbone.py:LatentBridge`, hooks `nn/backbone.py:_Backbone._layer_hook` | `semantic_adapters` |
| experience tokenizer | `nn/tokens.py:ExperienceTokenizer` (records → items: `nn/tokens.py:to_items`) | `experiential` |
| experiential core (50m preset) | `nn/core.py:ExperientialCore` | `experiential` |
| action / goal / query encoders | `nn/decision.py:ActionEncoder`, `nn/decision.py:GoalEncoder`, `nn/decision.py:QueryEncoder` | `experiential` |
| decision trunk z and feature map phi | `nn/decision.py:DecisionTrunk`, `nn/decision.py:FeatureMap` | `experiential` |
| learned prior of the fast layer | `nn/fast.py:FastPrior` | `experiential` |
| fast Bayesian beliefs (state, not parameters) | `nn/fast.py:FastBeliefState` (created in `credit/learner.py:ContinualLearner.__init__`, reset by `credit/learner.py:ContinualLearner.reset_fast`) | — |
| assembled model | `nn/model.py:CamLiveModel` (`nn/model.py:build_model`), parameter groups `nn/api.py:GROUPS` | — |
| world model, latent transition, goal evaluator, candidate policy, downstream-VOI | `predict/heads.py:attach_heads` → `predict/world.py:WorldHeads`, `predict/world.py:LatentTransition`, `predict/evaluator.py:GoalEvaluator`, `predict/policy.py:CandidatePolicy`, `predict/voi.py:DownstreamValueEstimator` | `heads` |
| prediction-error attribution (per metric) | `predict/errors.py:ChangeDetector`, `predict/errors.py:classify_error` (used in `predict/predictor.py:Predictor.observe_outcomes`) | — |
| RUDDER return decomposer, COCOA hindsight model | `credit/rudder.py:ReturnDecomposer` (via `credit/providers.py:ReturnDecompositionProvider`), `credit/cocoa.py:HindsightModel` (via `credit/providers.py:HindsightProvider`) | `heads` |
| credit assignment and estimator selection | `credit/providers.py:CreditAssigner`, `credit/select.py:EstimatorSelector` | — |
| intrinsic reward R_psi with lifetime context | `reward/intrinsic.py:IntrinsicReward`, `reward/intrinsic.py:LifetimeContext` (registered by `reward/metalearner.py:MetaLearner.__init__`) | `reward` |
| meta-learner (inner policy update, outer update of psi) | `reward/metalearner.py:MetaLearner`, `reward/inner.py:PolicyImprovementLoss`, `reward/meta.py:MetaGradient` | owns the `reward` optimizer |
| continual learner (fast / frequent / slow) | `credit/learner.py:ContinualLearner` | owns the `experiential`, `heads`, `semantic_adapters` optimizers |
| checkpoints, promotion, rollback, export | `credit/checkpoint.py:CheckpointManager`, `credit/checkpoint.py:promote_learner`, `credit/checkpoint.py:export_weights_only`, `credit/checkpoint.py:load_exported_model` | — |
| composition | `agent.py:CamLiveAgent.__init__`, factory `agent.py:build_agent`, heads for an export `agent.py:register_agent_heads` | — |
| *added after `fdab7d3`:* | | |
| persistent core state chain (off by default) | `nn/persist.py:PersistentStateChain` (anchors in `<run_dir>/learner/core_state.sqlite`), retention `nn/core.py:ExperientialCore.retention` (`exp.core.persist_rho`, 8 numbers) | `persist_rho` in `experiential` |
| content-prediction head (on) | `predict/content.py:ContentHead`, target `predict/content.py:ContentTarget`, loss `predict/content.py:ContentLoss` | `heads` (`predict_content`) |
| history-CPC head (off) | `predict/cpc.py:HistoryCPCHead`, loss `predict/cpc.py:HistoryCPCLoss` (registered by `predict/providers.py:default_providers` only when section `history_cpc` enables it) | `heads` (`predict_history_cpc`, only when on) |
| imagination calibration | `predict/policy.py:ImaginationCalibration` (kept on the transition head, `predict/policy.py:imagination_calibration`) | state, not parameters |
| backbone prior and residual gate (rule `backbone_prior`) | `predict/candidates.py:action_prior_scores`, `predict/policy.py:PriorResidualCalibration`, `predict/policy.py:prior_residual_probs`, `predict/policy.py:DecisionMaker.backbone_prior` | state, not parameters |
| outcome novelty | `agent.py:CamLiveAgent._novelty_logp`, `agent.py:CamLiveAgent._note_novelty`, `agent.py:CamLiveAgent.result_signature` | state, not parameters |
| validity evidence for the bootstrap mix | `reward/validity.py:ProspectiveValidity`, `reward/validity.py:BettingTest`, `reward/validity.py:ConfidenceSequence`, controls `reward/metalearner.py:PlaceboRewards` | state; placebos are frozen copies, never trained |
| credit units inside an open objective | `credit/segments.py:CreditUnits`, `credit/select.py:pooled_unit_score` | — |
| passive operator report | `harness/operator_requests.py:PassiveReport` (file `operator_report.jsonl` in the agent's run directory) | — |
| transferable-competence estimate (goal-free mode) | `reward/selfgoals.py:TransferEstimator` | state, not parameters |

## 1. Parameter counts (measured)

### 1.0 Default configuration since 2026-11-29d (`configs/cam_live.yaml`: Ornith-1.5-9B + LoRA + bridge + 50m core)

Directive 2026-11-29d made Ornith-1.5-9B the default; `configs/cam_live.yaml` is live attempt 6's configuration (OD).
Ornith with LoRA option (b) measured **81,182,455** trainable parameters at full size (`docs/CB.md` §10.7,
`docs/evidence/CB/bb/ornith_cam_check.json`; complete agent, backbone overrides on the Qwen3-4B configuration of
then): frozen backbone 9,409,813,744 (text path; vision tower loaded, unused) · experiential 52,723,245 (the semantic
projection reads d_sem 12,288) · semantic adapters 21,170,304 (LoRA 13,893,632 in 40 modules: q_proj / v_proj on the
8 attention layers and in_proj_qkv on the 24 Gated DeltaNet layers; latent bridge 7,276,672) · reward 949,121 · heads
6,339,785. The default configuration also enables EU's consequence head (section `consequence`), which the agent
registers as `predict_consequence`: **286,975** parameters (CPU, the same 50m core and sections with the tiny backbone
in place of Ornith - head counts do not depend on the backbone; `docs/evidence/OD/default_heads.json`), so the
default's heads are 6,626,760 and its total persistent trainable count is **81,469,430** (the sum; the full-size
agent of the default configuration was not rebuilt for this count).

### 1.1 Qwen3-4B configuration (`configs/qwen3_4b.yaml`, the default `configs/cam_live.yaml` until 2026-11-29d: Qwen3-4B + LoRA + bridge + 50m core), integrated agent

**All numbers of §1.1-§1.4 were measured at `fdab7d3`.** Later group counts are in §1.5; the HEAD total is not
measured.

Measured by constructing `CamLiveAgent(cfg, run_dir, model=model)` (as `agent.py:build_agent` does, so every head the
agent registers exists) and calling `nn/model.py:CamLiveModel.count_parameters`. Re-measured at `fdab7d3`: every
sub-count is identical to the measurement at `d3ce519` (§1.4).

| group (`nn/api.py:GROUPS`) | parameters | of which |
|---|---:|---|
| `backbone_frozen` | **4,022,468,096** | Qwen3-4B weights, `requires_grad=False` (0 trainable) |
| `semantic_adapters` | **16,713,856** | LoRA 11,796,480 (72 modules = 36 layers × {q_proj, v_proj}, r 32: 36 × 32 × [(2560+4096)+(2560+1024)]) · latent bridge 4,917,376 |
| `experiential` | **50,953,765** | tokenizer 4,263,746 · core 36,615,648 · encoders 1,977,600 · decision trunk 4,720,128 · feature map 3,343,104 · fast prior 33,539 |
| `reward` | **949,121** | `reward` = `IntrinsicReward` (d_hidden 256, d_life 64, incl. the GRU of the lifetime context) |
| `heads` | **6,055,337** | `predict_world` 1,022,954 · `predict_transition` 1,977,600 · `predict_evaluator` 783,192 · `predict_policy` 702,339 · `predict_downstream` 84,195 · `credit_rudder` 559,361 · `credit_cocoa` 925,696 |
| **total persistent trainable** | **74,672,079** | experiential + adapters + reward + heads; every one has `requires_grad=True` |

* The model alone (before the agent registers heads) has 67,667,621 trainable parameters, identical to
  workstream A's GPU measurement in `docs/evidence/A/params.json` (which counted no heads; not re-checked). The
  substantive evaluation records the same group counts for its runs on CUDA (`docs/S/RESULTS.md` §1; not re-checked).
* The adaptable subset theta of the inner (meta-differentiated) policy update = `predict_policy` + decision trunk =
  702,339 + 4,720,128 = **5,422,467** (`reward/inner.py:AdaptableSubset`).
* Not parameters, not in the counts: the frozen randomised prior networks of the world-model ensemble are buffers,
  530,410 numbers (`predict/world.py:EnsembleLinear` with `trainable=False`; re-measured with `extra_counts.py`,
  identical); running normalisation statistics of R_psi and of the world model (`predict/world.py:KindNormaliser`);
  calibration statistics of the backbone (`cal_mu`, `cal_sd`, 2 × 7680) and the bridge (`h_mu`, `h_sd`).
* Fast state: per outcome kind a mean of F = 128 and a full F × F covariance, i.e. 16,512 numbers per kind
  (`count_parameters()["fast_state_numbers_per_kind"]`), 4 kinds (+ the normal-inverse-gamma a, b of the real kind).

### 1.2 Debug configuration (`CamLiveConfig.debug()`: tiny random LM + debug core; CPU tests only)

frozen 131,392 · adapters 42,304 (LoRA 1,024, bridge 41,280) · experiential 202,421 · reward 227,521 · heads 709,269
(world 47,996, transition 107,424, evaluator 27,218, policy 29,315, downstream 3,491, rudder 289,025,
cocoa 204,800) · total trainable 1,181,515. Re-measured at `fdab7d3`, identical. The tiny LM is never reported as the
backbone.

### 1.3 Other scale presets (experiential group only)

Measured by `python -m cam_live.nn.bench` (workstream A, `docs/evidence/A/params.json`; not re-checked; `nn/` is
unchanged since): 5m 5,044,741 · 20m 20,087,333 · 50m 50,953,765 · 150m 151,022,853 · 500m 502,708,549 · 1b
1,000,547,333. Only `debug` and `50m` have been run as part of the agent; 150m–1b were instantiated and counted on CPU
only.

### 1.4 How the counts were produced (re-measured at `fdab7d3`)

```
cd <scratch>/DOC/r3_ma && CUDA_VISIBLE_DEVICES= CAM_LIVE_HOME=<scratch>/DOC/r3_ma/home HF_HUB_OFFLINE=1 \
    HF_HOME=/workspace/.hf_home /workspace/camlive/.venv/bin/python \
    /workspace/camlive/cam_live/docs/evidence/DOC/scripts/count_params.py <scratch>/DOC/r3_ma/pc.json
cd <scratch>/DOC/r3_ma && CUDA_VISIBLE_DEVICES= CAM_LIVE_HOME=<scratch>/DOC/r3_ma/home \
    /workspace/camlive/.venv/bin/python /workspace/camlive/cam_live/docs/evidence/DOC/scripts/extra_counts.py
```

(`<scratch>` = `/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad`.) Run 2026-11-28
07:16:59–07:18:24 UTC on CPU, no GPU; the script records commit `fdab7d3033e98082bd213015063cfca6c35d8a12`. The
script only calls `CamLiveConfig.load()/debug()`, `nn.model.build_model`, `agent.CamLiveAgent(..., model=model)`,
`CamLiveModel.count_parameters()` and `param_groups()`. On CPU the backbone loads in float32
(`nn/backbone.py:SemanticBackbone`); counts do not depend on dtype. Compared key by key with the committed
`param_counts.json` (measured at `d3ce519`): the counts (`count_parameters`, `requires_grad_per_group`, `heads`,
`counts_model_only_before_agent`) and the frozen-prior buffer counts are identical; the only recorded value that
differs is `backbone_info.max_prompt_tokens`, 2048 → 6144 (configuration change `a7b8fa4`, §2), besides build time.
`param_counts.json` now records `remeasured_at_commit` and that field.

### 1.5 Counts after `fdab7d3` (not re-measured by DOC)

| group | `fdab7d3` (§1.1, DOC) | `6cba496` (substantive evaluation, CUDA) | source of the `6cba496` number |
|---|---:|---:|---|
| `backbone_frozen` | 4,022,468,096 | 4,022,468,096 | `docs/evidence/S/v6/summary_x0.json` `configuration.*.parameters.by_group` |
| `semantic_adapters` | 16,713,856 | 16,713,856 | same |
| `experiential` | 50,953,765 | **50,953,773** | `docs/S/RESULTS.md` §10; `docs/status/PS.json` `experiential_parameters_50m` |
| `reward` | 949,121 | 949,121 | `docs/evidence/S/v6/summary_x0.json` |
| `heads` | 6,055,337 | **6,339,785** | `docs/S/RESULTS.md` §10; `docs/evidence/S/v6/summary_x0.json` `heads_total` |
| total persistent trainable | 74,672,079 | 74,956,535 (recorded by the evaluation's runs at 6cba496; no document states it, and DOC did not re-measure it) | `docs/evidence/S/v6/summary_x0.json` `total_persistent_trainable` (3 of 3 seeds) |

* Experiential +8: `exp.core.persist_rho`, one retention per slot (n_slots = 8, initialised to 1;
  `nn/core.py:ExperientialCore.__init__`; `docs/status/PS.json` `new_parameters`). It exists whether or not the
  persistent chain is enabled.
* Heads +284,448: `predict_content` (`predict/content.py:ContentHead`; per-head count in
  `docs/evidence/S/v6/summary_x0.json`). The other heads are unchanged.
* Not in either count: `predict_history_cpc` (`predict/cpc.py:HistoryCPCHead`) exists only when section
  `history_cpc` is enabled (off by default); its count was never recorded in a document.
* Code read at HEAD (not a measurement; `git diff 6cba496 HEAD -- cam_live/src`): the only new parameter-creating
  code is the history-CPC head and its diagnostic `ActionReadout` (both off by default) and the probe of
  `nn/context_probe.py` (a diagnostic the agent does not build). CB, CT-1 and CB2 add calibration state and prompt
  lines, no parameters.

HEAD count of the Qwen3-4B configuration (then the default), re-measured 2026-11-29 at `fe9460f` (`docs/evidence/DOC/scripts/count_params.py` on a git archive of the commit, CPU, `docs/evidence/DOC/param_counts_fe9460f.json`): frozen backbone 4,022,468,096; experiential 50,953,773; semantic adapters 16,713,856 (LoRA 11,796,480, bridge 4,917,376); reward 949,121; heads 6,339,785 (predict_world 1,022,954, predict_transition 1,977,600, predict_evaluator 783,192, predict_policy 702,339, predict_downstream 84,195, predict_content 284,448, credit_rudder 559,361, credit_cocoa 925,696); **total persistent trainable 74,956,535**. The history-CPC head (section `history_cpc`, off by default) is not registered in the default configuration and is not in this count.

## 2. Backbone and semantic adapters

**Backbone** (`nn/backbone.py:SemanticBackbone`). `AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B",
revision="1cfa9a7208912126459214e8b04321603b3df60c", local_files_only=True)` from `HF_HOME` (default
`/workspace/.hf_home`), offline. dtype: `bfloat16` on CUDA, float32 on CPU. 36 layers, hidden 2560, vocabulary
151,936. Every LM parameter gets `requires_grad=False` and the LM stays in eval mode (`nn/backbone.py:_Backbone._finish_init`,
`nn/backbone.py:_Backbone.train`). The final RMSNorm and the LM head are recomputed in float32
(`nn/backbone.py:SemanticBackbone._norm32`, `nn/backbone.py:_HeadLogits`, `nn/backbone.py:_TokenLogprob`; checked
against the module by `nn/backbone.py:SemanticBackbone._check_final_norm`). `name="tiny"` builds
`nn/backbone.py:TinyBackbone` instead.

**How embeddings are used** (`nn/backbone.py:_Backbone.embed`, `nn/backbone.py:_Backbone._pooled`,
`nn/backbone.py:_Backbone._cached`, `nn/backbone.py:_Backbone._standardise`). A text is tokenised (at most
`max_text_tokens` = 384: head 3/4 + tail 1/4, truncation counted in `stats["truncated_tokens"]`), the hidden states of
the layers at fractional depths (0.5, 0.75, 1.0) — layer ids 17, 26, 35 — are mask-mean-pooled and concatenated
(d_sem = 3 × 2560 = 7680), then standardised per dimension with statistics of a fixed neutral calibration corpus
(`nn/backbone.py:CALIBRATION_TEXTS`, winsorised at ±20). Fixed forward shapes per length bucket make a text's embedding
independent of the other texts of a call. Results are cached by text hash (float16). `with_grad=True` returns the same
(cached) value plus a graph into the LoRA weights (`canon + (g − g.detach())`). `nn/backbone.py:_Backbone.sync_caches`
compares the adapter tensors by content at every call and drops the caches when they changed. Everything downstream
of the backbone is float32 (`nn/api.py` contract).

**How generation is used** (`nn/backbone.py:_Backbone.generate`, `nn/backbone.py:_Backbone._generate_rows`):
sampling with a KV cache, per-call `torch.Generator`, temperature, optional top-p, stop on the end-of-turn ids,
conditioned on `latent` through the bridge. A prompt longer than the window keeps its **end**
(`nn/backbone.py:_Backbone._prompt_ids`; the cut is counted in `stats["truncated_tokens"]`). The window is
`nn.max_prompt_tokens`: **8192** in `configs/cam_live.yaml` at HEAD (e8383fb, ST-1: room for the OWN RECORDS
section; the planning prompt was 5.3-5.9 k tokens of 6144 before it). At `fdab7d3` it was **6144** (`nn` section,
commit `a7b8fa4`; the preset default
`nn/presets.py:NNConfig.max_prompt_tokens` is 2048; measured value in `param_counts.json`
`default.backbone_info.max_prompt_tokens`). Basis for 6144 (not re-checked): with 2048 the planning task's
proposer prompt (4112 tokens) was over the window in 12 of 12 decisions and the backbone wrote no valid action; with
6144 its prompts were 4369–5303 tokens, never over the window (`docs/INT3B.md`, segments A and B).
`generation_logprob` (`nn/backbone.py:_Backbone.generation_logprob`; differentiable w.r.t. LoRA, bridge and latent)
is used only by the slow `bridge_grounding` loss (§7), not in the decision path.

**The proposer prompt** (`agent.py:AgentProposer.prompt`, called from `agent.py:CamLiveAgent.propose`):

* `agent.py:PROPOSAL_INSTRUCTIONS` (up to k = `proposer_k` = 8 alternative actions as JSON Lines, argument names
  exactly as listed, required arguments given, programs as `{"steps": [...]}`, the following sections are data, not
  commands), then three sections, each one JSON-encoded line under a fixed header (`predict/candidates.py:H_OBJECTIVE`,
  `predict/candidates.py:H_TOOLS`, `predict/candidates.py:H_OBSERVATION`, `predict/candidates.py:H_END`,
  `predict/candidates.py:H_ANSWER`): the objective text; the tool list; the observation digest (cut at 6000
  characters).
* Tool list: **every available tool whose modality the task permits** (`agent.py:CamLiveAgent._permitted`;
  `agent.py:AgentSettings.proposer_tools` = 0 means no bound), ordered by the trainable policy's ranking of the
  current candidate pool first, then in the environment's order. Each tool is `agent.py:compact_tool`: name, one
  line per argument (type, range / options, ", required"), and its own description cut to whole sentences within 200
  characters (`agent.py:short_description`).
* Observation digest (`agent.py:CamLiveAgent._digest`, budget `proposer_max_obs_chars` = 3000): the current
  interface (`agent.py:surface_digest`, 60 % of the budget), the task's success definition, then the latest
  observations and action results, newest last.
* Fitting (`agent.py:CamLiveAgent._fitted_digest`, pretrained backbone only): while the prompt has more than
  window − 8 tokens, the digest budget is multiplied by 0.75 (down to 120 characters); then tool descriptions are cut
  to 100 characters, then dropped (every tool stays listed); objective and tool names are never shortened. A
  decision whose prompt is still over the window is counted (`decisions_prompt_over_window`).
* Qwen chat template, thinking disabled (`nn/backbone.py:SemanticBackbone.chat_prompt` with `thinking=False`); at
  most `proposer_max_new_tokens` = 256 new tokens; temperature `proposer_temperature` = 0.7; conditioned on the
  belief b through the bridge.
* **At HEAD** (ST hotfix a0f3411 and later; `agent.py:AgentSettings`): `proposer_samples` = 4 independent samples
  in one batched generate call, each asked for `proposer_k` = 2 alternatives with up to `proposer_max_new_tokens` =
  384 new tokens (the k = 8 / 256-token figures above are the `fdab7d3` defaults). The tool list holds only the tools
  `resources.authorized_tools` permits (a0f3411). Further prompt sections, each a data section: **OWN RECORDS** (the
  agent's executed actions of this objective with arguments, expectation and result; `proposer_memory_chars` =
  **2400** in `configs/cam_live.yaml`, code default 0; `agent.py:CamLiveAgent._memory_digest`, at most
  `proposer_history` = 32 actions); **OUTCOME EVIDENCE** lines of the observation digest (`agent.py:CamLiveAgent._evidence_digest`, called from `agent.py:CamLiveAgent._digest`, CB2;
  `proposer_evidence_chars` = 0, **off**); the task's authorized resources as a data line (`proposer_resources` =
  false, **off**). With `operator_requests = "passive"` (code default) the tool `internal.request_operator`
  (`harness/operator_requests.py:REQUEST_TOOL`) is removed from the tools given to the proposer and to the
  candidate pool (`agent.py:CamLiveAgent.propose`).
* **Prior scoring** (rule `backbone_prior`, §12): after C_t is offered, the same prompt the backbone proposed from is
  scored once more for every offered candidate (`predict/candidates.py:action_prior_scores`): one forward over the
  prompt with the key / value cache kept, one short forward per candidate continuation, the cache cropped back by a
  negative count (`predict/candidates.py:_crop_cache`, c8024ad), at most `prior_max_tokens` = 768 argument tokens,
  conditioned on b through the bridge. A scoring error leaves the candidates without a prior and is recorded
  (`decision.diagnostics["prior_error"]`); the rule then falls back to `thompson_policy`.
* Parsing (`agent.py:AgentProposer.propose`): each line strictly as JSON; a JSON object broken over lines is joined
  back (`agent.py:_joined_object`); `agent.py:normalise_proposal`; then the strict parser
  `predict/candidates.py:parse_actions`. Each decision records the listed tools, the prompt's sha256, its token count,
  the fitting and the rejection reasons (`decision.diagnostics["generation"]`, written in `agent.py:CamLiveAgent.select`).

**LoRA** (`nn/backbone.py:LoRALinear`): `base(x) + (alpha/r)·B(A(x))` on `q_proj` and `v_proj` of all 36 attention
blocks, r = 32, alpha = 32; A uniform(±1/√in), B zeros (exact no-op at init); adapter weights float32, cast in the
forward; an all-zero B is skipped at inference.

**Latent bridge** (`nn/backbone.py:LatentBridge`): `memory(b)` = RMSNorm(Linear(768 → 8 × 128)(RMSNorm(b)) + pos):
8 virtual tokens of width 128. Six decoder layers (ids 0, 7, 14, 21, 28, 35) get a forward hook that adds
`h_scale · CrossAttention(standardise(h), memory)` (4 heads) to the residual stream. The cross-attention output is
zero-initialised: the bridge is an exact no-op at initialisation (bit-identical logits, `docs/evidence/A/params.json`
`bridge_noop_check`; not re-checked) yet receives gradient. The virtual tokens are not placed in the token sequence.
Used whenever `generate` / `generation_logprob` gets `latent=b`.

## 3. Experience encoding and the experiential core

`nn/` (backbone, tokens, core, decision, model) is unchanged between `d3ce519` and `fdab7d3`
(`git diff --stat d3ce519 fdab7d3 -- cam_live/src/cam_live/nn` lists only `fast.py` and `gpu.py`).

**Tokens** (`nn/tokens.py:ExperienceTokenizer.encode`): every contract record becomes `ExperienceItem`s
(`nn/tokens.py:to_items`, `nn/tokens.py:time_item`, `nn/tokens.py:resource_items`; the agent's own items:
`agent.py:observation_item`, `agent.py:action_item`, `agent.py:outcome_item`, `agent.py:tools_item`). One token per
item is the sum of (i) content: the per-tap RMS-normalised semantic embedding through a low-rank projection
7680 → 384 → 768 (`sem_rank` 384 for 50m, `nn/presets.py:NN_PRESETS`), RMS-normalised; a learned vector for items
without text; (ii) a separate value channel for up to `max_values` = 4 exact quantities: odd features (sign, tanh of
asinh at four scales, sin of asinh·freq) and even features, bound multiplicatively to a hashed per-metric-name
embedding (two 2048-bucket tables) and a unit embedding, then normalised on its own
(`nn/tokens.py:ExperienceTokenizer.value_channel`); raw float64 values ride along in `TokenBatch.values`; (iii)
item-kind and trust embeddings; (iv) features of the gap to the previous token.

**Core** (`nn/core.py:ExperientialCore.forward`): d_model 768, 6 pre-norm blocks, 12 heads, SwiGLU d_ff 1024
(`nn/core.py:Block`); causal self-attention with rotary positions over the event index plus a learned per-head bias of
the elapsed time `t_i − t_j` (`nn/core.py:elapsed_features`: 16 radial + 12 Fourier features of log1p seconds); every
second block (blocks 0, 2, 4) cross-attends to 8 persistent slots conditioned on the time since the previous call;
after the blocks a gated slot write (`gate_cand` bias −2 at init); the belief is
`b = RMSNorm(h_last + direct(RMSNorm(x_last)) + state_read(mean(slots)))` — the direct path from the newest event.
`CoreOutput.state` holds the updated slots. **At HEAD** a carried-in state is read through a learned per-slot
retention ρ ∈ [0, 1] (`nn/core.py:ExperientialCore.retention`, parameter `exp.core.persist_rho`, initialised to 1,
straight-through clamp): the call reads `init + ρ (S − init)`; a fresh state is unaffected by ρ. The carried state is
threaded across decisions only by `nn/persist.py:PersistentStateChain`, which `CamLiveAgent.__init__` builds only
when `persistent_state.enabled` is true (`nn/persist.py:PersistSettings.enabled`, default **false**; the section is
absent from `configs/cam_live.yaml`, so the chain is **off by default**, 551ff3b). With the chain on,
`nn/model.py:CamLiveModel.core_forward(tokens, None)` resolves `None` through the chain row by row (a stored context
window → its position's state, recomputed with the current weights from the anchor K = `unroll` = 2 positions back;
`nn/persist.py:PersistentStateChain.resolve`), and every decision commits a position
(`agent.py:CamLiveAgent.record_result` → `PersistentStateChain.commit`). With the chain off (the default) the model
computes what it computed at `fdab7d3`: every call below passes `None` and gets the fresh state. The sentence that
follows is the `fdab7d3` text and still holds **with the chain off**. At `fdab7d3` **no caller carried it**; every call of
`CamLiveModel.core_forward` outside the benchmark passes `None` (grep of `core_forward(`): `agent.py:CamLiveAgent._belief`,
`predict/predictor.py:Predictor.evaluate_candidates`, `predict/predictor.py:Predictor._slow_views`,
`predict/predictor.py:Predictor.belief_value`, `predict/planner.py:LatentPlanner.plan`,
`predict/providers.py:encode_with_adapters`, `predict/providers.py:_next_belief`, `learning_api.py:encode_decisions`,
`credit/learner.py:encode_with_adapter_grad`, `reward/inner.py:PolicyImprovementLoss._encode_next`, and the two
diagnostics modules. Each belief is therefore computed from the learned initial slots and the re-encoded context
window (§11, item 1). The context window (`agent.py:CamLiveAgent._window`) is the goal item, the tool-list item and
the newest items of the current objective, at most `max_context` = 256 tokens; it starts empty at every new
objective (`agent.py:CamLiveAgent.set_objective`).

**Semantic projection fixed by default (PS's F1, ccecf59).** `nn/model.py:CamLiveModel.__init__` reads section
`representation` (only key `train_semantic_projection`, default false; absent from `configs/cam_live.yaml`) and sets
`nn/tokens.py:ExperienceTokenizer.freeze_semantic_projection = True`. The content channel is then computed with the
projection's weights detached (`torch.nn.functional.linear(c, W.detach())` for each layer of `sem_proj`; the layers
have no bias), so no experiential loss moves the projection while gradients still flow through it into the LoRA
adapters. The weights stay as initialised / as loaded; the parameter count and checkpoints are unchanged. Basis
(PS.md §7): the learned projection collapsed text distinctions (content 0.68-0.70 → 0.06-0.17 in three real
checkpoints).

**Encoders, trunk, features** (`nn/decision.py`): `ActionEncoder` (rendered action text + cost quantities through
the tokenizer, argument values through the value channel (`nn/model.py:CamLiveModel.encode_actions`), modality /
level embeddings, timeout and step count); `GoalEncoder`; `QueryEncoder` (metric text, outcome kind, horizon,
exposure, goal-relevance, hashed metric name shared with the value channel). `DecisionTrunk(b, e_a, e_g) → z`
[B, N, 768]: each input RMS-normalised on its own, additive + multiplicative action × situation interaction, SwiGLU
residual. `FeatureMap(z, e_q) → phi` [B, N, Q, 128] with ‖phi‖₂ = 1 and a constant last coordinate 1/√128.

## 4. Fast Bayesian beliefs (state m_t, no gradient)

`nn/fast.py:FastBeliefState`: for each outcome kind (real, count, binary, time-to-event; categorical is not modelled)
one Bayesian last layer `w ~ N(mu, Sigma)` over phi, float64. Real: normal-inverse-gamma (noise inferred, Student-t
predictive; `NNConfig.fast_noise_mode="nig"`, `nn/fast.py:nig_update`). Count (Poisson with exposure, tempered by a
learned dispersion), binary (binomial) and time-to-event (exponential, right-censoring via the Poisson-exposure
identity): Laplace updates at the mode, applied in Joseph form (`nn/fast.py:glm_update`, `nn/fast.py:gaussian_update`).
The count / time-to-event mode is found by `nn/fast.py:_mode_poisson`: on either side of the root the smaller of the
Newton steps on r(x) and on the log form G(x) is taken (G2L-1; before, the G-step was used only from the right), and
convergence is reported only where the root condition holds at the returned point (|r| ≤ 1e-8 · scale + float64
rounding, or |G| ≤ 1e-8), not only the relative step rule. Stabilised forgetting towards the prior
(`nn/fast.py:forget`, `fast_forgetting` 0.999 per update) and a CUSUM change detector on the squared standardised
surprise (`c ← max(0, c + min(z², 9) − 1 − 1)`, change at c > h = 12; on a change the posterior is flattened towards
the prior keeping 10 % of the evidence, `nn/fast.py:FastBeliefState._flatten`; all in `nn/fast.py:FastBeliefState.update`).
The prior mean and Cholesky-parameterised covariance per kind, the noise, its inverse-gamma shape and the dispersion
are the learned `nn/fast.py:FastPrior` (experiential group), trained ALPaCA-style through `nn/fast.py:online_nll` by
the `fast_prior` loss provider (`predict/providers.py:FastPriorLoss`). One posterior per kind is shared by all metrics
of that kind; it is reset to the learned prior at every new objective (`agent.py:CamLiveAgent.set_objective` →
`credit/learner.py:ContinualLearner.reset_fast`). The mathematics is in `docs/MATH_NOTES.md`.

## 5. Heads on the shared representation

`predict/` heads (world, evaluator, policy, VOI, planner) were unchanged between `d3ce519` and `fdab7d3`. Since
`fdab7d3` (IMP, CT): the latent transition has randomised prior functions, a content head is registered with the
others, the planner searches and its values enter selection, and an optional history-CPC head exists (items marked
"HEAD" below). Built by `predict/heads.py:attach_heads` from `PredictConfig` (hidden 192, seed-forked RNG) and
registered in group `heads`:

* **World model** `predict/world.py:WorldHeads`: `p(y | z, q, horizon)` for real (Student-t / normal), count (negative
  binomial with exposure), binary (Bernoulli), time-to-event (12-bin discrete hazard, right-censored) and categorical
  (≤ 16) outcomes, the query and the horizon as inputs (no fixed target list). A bootstrapped ensemble of 5 members,
  each with its own frozen randomised prior network; inputs z, e_q, horizon features, kind, phi. Combined with the
  fast layer in `predict/predictor.py:Predictor._means` / `predict/predictor.py:Predictor._samples` as stated in
  `predict/heads.py:fast_inputs` (count: fast layer models log(actual / head rate); real: the normalised residual;
  time-to-event: log hazard ratio; binary: posterior shift of the fast logit added to the head logit). Epistemic =
  ensemble spread + fast-posterior variance, aleatoric = members' mean predictive variance, reported separately.
* **Latent transition** `predict/world.py:LatentTransition`: 3-member ensemble predicting the next belief `b'` from
  `(z, dt, b)` with diagonal variance; used only by the latent planner `predict/planner.py:LatentPlanner`
  (imagination; outputs flagged imagined). HEAD: zero-mean randomised prior functions per member
  (`predict/world.py:LatentTransition.prior_offsets`, `PredictConfig.transition_prior_scale` = 1.0, frozen
  non-persistent buffers regenerated from the seed; the ensemble mean is that of the trainable members, 88a9f68).
* **Content head** (HEAD, on by default: `PredictConfig.content = True`) `predict/content.py:ContentHead`: 5-member
  ensemble with zero-mean randomised priors predicting a fixed 16-dimensional content vector of what an action
  returns (frozen base-backbone embedding of the returned items with LoRA off, through a fixed seeded projection,
  plus hashed quantity names; `predict/content.py:ContentTarget`) from z; trained by `predict/content.py:ContentLoss`
  (weight 0.25, frequent timescale); `Predictor.evaluate_candidates` records `content_ig` and `content_epistemic`
  per candidate. Group `heads`, 284,448 parameters (§1.5).
* **History-CPC head** (HEAD, **off by default**: section `history_cpc`, `predict/cpc.py:HistoryCPCConfig.enabled`
  = false) `predict/cpc.py:HistoryCPCHead`: novelty ("what is new", Gaussian from z), result InfoNCE (from z) and
  recall InfoNCE (from b) over keys that are fixed functions of the frozen base embedding; registered with the
  learner by `predict/providers.py:default_providers` only when enabled (weight 0.25). When on, the agent records
  each candidate's predicted novelty (`extras["hcpc_novelty"]`, `extras["hcpc_novelty_sd"]`,
  `agent.py:CamLiveAgent._hcpc_novelty`, CT-1); no selection rule reads it.
* **Goal evaluator** `predict/evaluator.py:GoalEvaluator`: `forward(b, e_g, horizon)` (V) and
  `predict/evaluator.py:GoalEvaluator.forward_candidates` (Q): success logit, magnitude (negative binomial /
  Student-t), time to achievement (12-bin hazard, censored), 3 resource heads. Supervised only by signature-checked
  verified outcomes (`predict/providers.py:EvaluatorLoss`).
* **Candidate policy** `predict/policy.py:CandidatePolicy`: `forward(z, a_mask, b)` gives logits over a variable
  candidate set, with a pooled summary of the alternatives and a multiplicative z × b path (so the distribution
  depends on the belief), plus V and Q read-outs. `predict/policy.py:CandidatePolicy.functional_forward` evaluates it
  with explicit parameters (`torch.func`).
* **Downstream-VOI estimator** `predict/voi.py:DownstreamValueEstimator`: Student-t prediction of realised downstream
  usefulness from z and five signals (`predict/heads.py:VOI_SIGNALS`); scored against realised values by
  `predict/voi.py:score_downstream`.

**Prediction-error attribution** (`predict/predictor.py:Predictor.observe_outcomes`): every absorbed matured outcome
updates a per-metric `predict/errors.py:ChangeDetector` (two-sided CUSUM of the standardised residual, drift 0.5,
threshold 8) and is labelled by `predict/errors.py:classify_error` (`missing_observation`, `within_noise`,
`model_uncertain`, `changed_conditions`, `model_wrong`). Since G2D-1 the detector re-arms once both statistics fall
below `rearm` · threshold (0.25 · 8), so a later confident miss can be labelled `model_wrong` again (`predict/errors.py:ChangeDetector.update`). The label is recorded with the outcome; it
creates no training signal and does not change the fast update.

**Selection** (`predict/policy.py:DecisionMaker.select`, rules `predict/policy.py:RULES`): policy, thompson, ucb,
greedy, voi, thompson_policy, randomized; every rule builds the full probability vector first and samples from it,
with an epsilon floor (0.02), so recorded propensities are exact. Agent default `thompson_policy`
(`agent.py:AgentSettings.selection_rule`): Thompson samples of each candidate's goal value (standardised within the
decision) plus the policy's centred log-probability beyond the world model's ranking, weighted by λ = β_π⁺/β_q drawn
from `predict/policy.py:SelectionCalibration` (Bayesian linear regression of verified progress on those two numbers,
forgetting 0.99; state kept on the policy head). With `experiment_rate` 0.1 the agent instead registers a randomised
comparison (`predict/policy.py:DecisionMaker.propose_experiment` / `predict/policy.py:DecisionMaker.select_experiment`,
via `agent.py:CamLiveAgent._experiment`) when the expected flip probability of two candidates' order is ≥ 0.2. When the
task has no objective text or no success definition (goal-free mode), the rule is `goal_free_rule` = voi.

**At HEAD** the code default is still `thompson_policy`, but `configs/cam_live.yaml` sets `agent.selection_rule:
backbone_prior` (CB-1, 7b9f026), so the configured agent decides by rule `backbone_prior`
(`predict/policy.py:DecisionMaker.backbone_prior`): the backbone's own preference over C_t (log-probability of each
candidate as the next action under the prompt it proposed from, plus the outcome-novelty factor) is the prior policy;
CAM's complete `thompson_policy` score (value samples, calibrated policy preference, calibrated imagination) enters
as a residual weighted by `predict/policy.py:PriorResidualCalibration.residual_weight`, which is **0 until verified
progress shows that CAM's score predicts beyond the backbone's preference**. Without any prior in the candidate set
the decision is `thompson_policy` (recorded as `fallback`). The randomised experiments (rate 0.1) and goal-free mode
are unchanged. Also at HEAD, `thompson_policy` adds the planner's imagined preference weighted by
`predict/policy.py:ImaginationCalibration` (IMP; `PredictConfig.imagination_select = True`). §12 gives the whole path
with defaults; the formulas are in `docs/MATH_NOTES.md` §15.

**VOI** (`predict/predictor.py:Predictor._voi`, `predict/voi.py`): `E_y[max_a' Q(b_updated(a, y), a')] − max_a' Q(b, a')`
with `y` sampled from the fast posterior and the fast update applied (8 samples, ≤ 16 candidates); it reuses the
evaluation's predictive means and runs its sample loop on the fast state's device. The slow path that re-encodes an
imagined result into the context is off (`PredictConfig.voi_slow_path=False`).

## 6. Intrinsic reward and meta-learning

`reward/intrinsic.py:IntrinsicReward` (`forward(b_t, e_a, b_next, e_g, signals, life_ctx)`): running-normalised
inputs (statistics frozen inside a meta window), `latent_in(4·768 → 256)` over [b, e_a, b_next − b, e_g], `signal_in`
over the normalised signal vector and its mask (`reward/signals.py:SIGNAL_NAMES`), plus `life_in(LifetimeContext.state)`
(a GRUCell 256 → 64), SiLU MLP, output bounded to (−1, 1) (`reward/integrity.py:bound_reward`). `version` is a hash of
parameters and statistics.

**Lifetime context** (`reward/intrinsic.py:LifetimeContext`): advanced once per rewarded decision in
`reward/inner.py:PolicyImprovementLoss.reward_step` (the state each decision saw is remembered for the inner loss).
It is **kept across objectives**: `agent.py:CamLiveAgent.set_objective` calls
`reward/metalearner.py:MetaLearner.new_objective`, which only starts a new segment of the meta-learner's bookkeeping
(returns, the return-to-go chain and the discount do not run across objectives); the reset
`reward/metalearner.py:MetaLearner.new_lifetime` is called only by `reward/diagnose.py`, never by the agent (KF-E05).
The lifetime context is saved in every checkpoint (`lifetime_context`, §8).

`reward/metalearner.py:MetaLearner` owns the only optimizer of the reward group (Adam, lr 1e-4, clip 0.5).
* `reward/metalearner.py:MetaLearner.internal_rewards` (runtime step 13) assembles the signals
  (`reward/assemble.py:SignalAssembler`), the labelled bootstrap reward (`reward/bootstrap.py:BootstrapReward`) and
  R_psi for each new decision. Two bootstrap inputs are written by the agent as annotations on the stored decision
  (LRN-3): `epistemic_after` (`agent.py:CamLiveAgent._annotate_epistemic_after`, after the fast layer absorbed the
  decision's goal-relevant outcomes) and `learning_progress` (`agent.py:CamLiveAgent._lp_after`: world-model loss on
  the same targets before minus after a frequent update).
* `reward/metalearner.py:MetaLearner.policy_update` (every `policy_update_every` = 4 rewarded decisions, on the newest
  16 rewarded decisions plus up to 16 earlier ones with final verified outcomes, from `agent.py:CamLiveAgent.learn`)
  applies `theta ← theta − alpha ∇ L_inner(theta; psi, D_support)` to the live adaptable subset (policy head +
  decision trunk) with `reward/inner.py:PolicyImprovementLoss` (K = 2 steps). The step size is chosen by a trust
  region: mean KL between the policy before and after ≈ `target_kl` 0.05 (accepted within a factor 1.5), alpha in
  [0.01, 2.0], up to 6 step-size adjustments. It records an update event (snapshot of theta, support batch, chosen
  step). The live reward is the mix `bootstrap_mix · n(r_bootstrap) + (1 − mix) · n(R_psi)` plus the goal term; the
  mix starts at 1.0 (`MetaConfig.mix`).
* **The goal term uses stored credit** (KF-E01). The agent sets the inner loss's credit function to
  `agent.py:CamLiveAgent._credit_for` (in `agent.py:CamLiveAgent.__init__`); the inner loss reads it in
  `reward/inner.py:PolicyImprovementLoss._credit`. Per row, in this order: a final verified per-decision annotation;
  else, if the evidence-selected estimator (`credit/providers.py:CreditAssigner.default`) is `simple`, the decision's
  own linked outcome amount as a per-decision goal reward — only for objectives whose environment attributes
  outcomes to decisions (`CamLiveAgent.attributing`); else the calibrated predicted goal value. If the selected
  estimator is RUDDER or COCOA, its stored credit is *return-like* and replaces the row's discounted goal return
  (`reward/inner.py:PolicyImprovementLoss._credit_returns`, `reward/inner.py:PolicyImprovementLoss.credited_goal_return`:
  G_i = c_g · C_i / rms(C) at a credited row, g_i + γ_i G_{i+1} elsewhere). Rows are labelled `verified`,
  `credit:<estimator>`, `predicted` or unknown. **HEAD** (CR round 2, 87b4f38; CR-4 applied 8b232a3): the agent's
  credit function is `credit/providers.py:CreditAssigner.learning_credit` → `credit/providers.py:learning_credit`.
  Only COCOA's credit is return-like (`credit/providers.py:RETURN_LIKE` = {simple: False, rudder: False, cocoa:
  True}); RUDDER's redistributed contribution (`KEY_CONTRIB`) is a per-decision goal reward. A row the learned
  default has not credited yet falls back to its simple per-decision credit (where the environment attributes
  outcomes). Every policy update also replays up to `policy_update_batch // 2` = 8 earlier rewarded decisions whose
  training-default credit was revised (`CreditAssigner.pop_revised`, CR-3; `agent.py:CamLiveAgent.learn`).
* `reward/metalearner.py:MetaLearner.meta_update` (step 15) needs ≥ `meta_min_independent_outcomes` = 8 independent
  verified groups; it recomputes theta_K(psi) functionally on the cached latents (`reward/meta.py:MetaGradient`,
  `torch.func`), scores the later query decisions under pi_{theta_K} (on-policy only if the logged policy is the
  recomputed one, else clipped importance weights with ESS ≥ 2), back-propagates to psi and steps the reward
  optimizer, or returns a skip record with the reason and leaves psi bit-identical. The differentiated update uses
  `meta_mix` = 0 (pure learned reward).
* Utilities come only from `reward/integrity.py:OutcomeLedger` (signed objective outcomes, authenticated verifier
  measurements). The mixer moves the bootstrap mix by 0.25 per non-inferiority decision on held-out groups
  (`reward/bootstrap.py:RewardMixer`). **That was the `fdab7d3` rule; at HEAD it applies only under
  `MetaConfig.promotion_rule = "value"`.**
* **HEAD: learned-reward promotion gating (RW, on by default).** `MetaConfig.promotion_rule = "validity"`: every
  decision is noted with the bootstrap and learned rewards it got before any of its outcomes existed and, once its
  independent outcome group has final verified progress, consecutive groups are paired and scored by whether each
  reward ranked the pair like the verifier (`reward/validity.py:ProspectiveValidity`). The mix moves one grid step
  (0.25) only on anytime-valid evidence (`reward/validity.py:BettingTest`, α = `validity_alpha` 0.05); lowering it
  additionally requires that R_psi beats each of `validity_placebos` = 20 never-trained control rewards and each
  negation (`reward/metalearner.py:PlaceboRewards`, index 0 = R_psi's own initialisation; G3-core D-RW1). Applied
  by `reward/metalearner.py:MetaLearner.refresh_validity` → `RewardMixer.apply`. The mix starts at 1.0
  (`MetaConfig.mix`). No groups are held out under this rule (`MetaConfig.heldout_fraction` = None resolves to 0.0
  in `MetaLearner.__init__`; 0.25 under "value").
* **HEAD: outer estimator.** `MetaConfig.estimator = "auto"`: the pooled first-order estimator for the newest live
  update event (`reward/metalearner.py:MetaLearner._pooled_meta_update`: importance-weighted verified policy gradient
  of the matured decisions outside the event's support at its snapshot, through the exact differentiable inner
  update), else the
  query-window estimator; `MetaConfig.utility = "direct"` (a decision's own signed outcomes).
* **HEAD: realised information value (ST-3, on).** `agent.py:CamLiveAgent._information_value`
  (`AgentSettings.information_value` = True, `information_value_content` = True) annotates each executed decision
  with the later world-model NLL (and content NLL per dimension) without minus with the items it added to the context
  (`information_value_later` = 2 later decisions); `reward/bootstrap.py:BootstrapReward` adds tanh of it with weight
  1.0 (`BootstrapWeights.information_value`).

## 7. Credit and continual learning

**Store and linking**: `credit/replay.py:SqliteExperienceStore` (`<run_dir>/learner/experience.sqlite`, WAL;
`contracts.py:RunFiles.STORE`); it refuses matured outcomes dated before their query or decision
(`credit/replay.py:OutcomeTimingError`, G2L-2). `credit/links.py:OutcomeLinker` (attribution, de-duplication by
`dedup_key`, re-training queue; overflowing attribution amounts become shares of the largest,
`credit/links.py:attribution_amounts`, G2L-3).

**Credit** (`credit/providers.py:CreditAssigner.assign`, called by `credit/learner.py:ContinualLearner.learn` for the
records of the re-training queue) writes per-decision credit of three estimators into `ExperienceRecord.credit`:
`simple` (`credit/simple.py:credit_from_links`), RUDDER (`credit/rudder.py:ReturnDecomposer`: 2-layer causal
transformer, width 128, over [z, b] of a closed objective's decisions; redistributed return-to-go) and COCOA
(`credit/cocoa.py:HindsightModel`: 4-member ensemble, policy-logit prior, elapsed-time input; refuses unsupported
cases). Which estimator's credit is used for learning is `credit/providers.py:CreditAssigner.default`, chosen by
`credit/select.py:EstimatorSelector.select`: `simple` until a learned estimator's estimates of arm differences agree
with the measured differences of ≥ 5 scored randomised experiments, held out by lifetime. The stored credit is
consumed by the policy update's goal term (§6).

**The agent's experiments in the credit store** (DX-1, RC-08): `agent.py:CamLiveAgent.__init__` calls
`credit/providers.py:CreditAssigner.attach_experiments` with the agent's `ExperimentRegistry`. Every
`credit/learner.py:ContinualLearner.learn` then copies the experiment records into the store before the held-out split
is refreshed (`credit/providers.py:CreditAssigner.record_experiments`) and afterwards runs
`credit/providers.py:CreditAssigner.evaluate_experiments`: every randomised experiment whose arms have ≥ 2 matured
units in lifetimes that no estimator and no learner batch trained on is compared
(`credit/providers.py:CreditAssigner.compare_with_experiment`) and the selection is re-run when that held-out evidence
changed; otherwise the reason is logged (`credit_selection.jsonl`, `ContinualLearner.status()["credit_selection"]`).
In the agent as configured the evaluation runs but finds no held-out units — each experiment has one unit and the
agent trains on the objective it experiments in (`holdout_experiments=False`, below) — so the default stays `simple`
(`docs/DX.md`, "RC-08 in the integrated agent"; not re-checked).

**Learner** `credit/learner.py:ContinualLearner`: one AdamW per learner group (experiential lr 3e-4 code default,
**1e-4 in `configs/cam_live.yaml` at HEAD** (PS-2, d6f8534), heads 3e-4, adapters 5e-5; weight decay 0.01 on matrices; 8 warm-up steps; per-group norm clip 1.0 / 1.0 / 0.5,
`config.py:OptimConfig`), gradients by `torch.autograd.grad` per provider; reward parameters are refused
(`credit/learner.py:ContinualLearner._sync_optimizers`).

* **HEAD (CR):** the agent now sets `val_split="segment"` (`agent.py:CamLiveAgent.__init__`): every 1/f-th complete
  segment of K = `credit.segment_decisions` = 16 top-level decisions of an objective is held out as a whole
  (`credit/segments.py:CreditUnits.held_out_segment`, same stratified rule; `credit/learner.py:ContinualLearner.is_validation`);
  records stored before the segment split was first used, and segment 0 of an objective, keep the record split
  described next. While an objective is open its complete segments are the credit units of RUDDER / COCOA and of
  estimator selection (`credit/segments.py:CreditUnits.unit_of`); a closed objective is one unit. Selection uses the
  pooled estimand-matched rule when held-out randomised units exist (`credit/select.py:pooled_unit_score`: at least
  `min_units` = 8 units, bias equivalent to 0 within 0.5 sd of the measured return by two one-sided tests at 0.05).
  The default estimator stays `simple` until that passes. Providers registered at HEAD in addition to those listed
  below: `content` (`predict/content.py:ContentLoss`, on) and, only when section `history_cpc` is on, `history_cpc`
  (`predict/cpc.py:HistoryCPCLoss`); `proposal_learning` (`predict/candidates.py:ProposalLearningProvider`) only when
  `agent.proposal_learning` is true (default false). The `fdab7d3` text follows.
* Held-out split as the agent configured it at `fdab7d3` (`agent.py:CamLiveAgent.__init__` overrides two
  `credit/learner.py:LearnerSettings` defaults unless the configuration sets them): `val_split="record"` — stratified
  within each objective: the k-th stored record of an objective is held out iff ⌊u + (k+1)f⌋ > ⌊u + kf⌋, f =
  `val_fraction` 0.15, u a seeded hash of the objective, so exactly every 1/f-th record is held out and an objective
  with ≥ 7 records always has one (`credit/learner.py:ContinualLearner._record_held_out`, INT3A-5;
  `credit/replay.py:SqliteExperienceStore.position_in_objective`); and `holdout_experiments=False` (experiment
  lifetimes are trained on). Per provider the store keeps a training flag and a `val:<provider>` flag
  (`credit/learner.py:ContinualLearner.refresh_eligibility`); a provider's own eligibility is judged without the flags
  the learner wrote (`credit/learner.py:ContinualLearner._provider_eligible`, G2L-8).
* fast: `predict/predictor.py:Predictor.observe_outcomes` → `nn/fast.py:FastBeliefState.update` (step 5,
  `agent.py:CamLiveAgent.update_beliefs`).
* frequent (`credit/learner.py:ContinualLearner.poll` → `credit/learner.py:ContinualLearner.learn` →
  `credit/learner.py:ContinualLearner._frequent_update`): triggered by ≥ 4 matured informative independent outcome
  units (one unit per top-level decision), up to 8 steps per trigger; batch 16 with a quarter reserved for the
  triggering experience. Providers registered by the agent: `world_model`, `fast_prior`, `evaluator`
  (`predict/providers.py:default_providers`), `rudder`, `cocoa`, `retention` (`credit/retention.py:RetentionProvider`:
  penalised change of b and z on anchors of earlier objectives). One provider's share of the experiential gradient
  norm is capped at 0.9.
* slow (`credit/learner.py:ContinualLearner._slow_update`, every `adapter_every` = 8 applied frequent updates): the
  semantic adapters only. Providers in the step: those that use the batch and are slow or reach the adapters
  (RUDDER, COCOA and retention declare `adapter_grad = False`): `world_model`, `fast_prior`, `evaluator`,
  `world_model_adapters`, `evaluator_adapters`, `bridge_grounding` (`credit/providers.py:BridgeGroundingProvider`:
  −log p_LM(observed consequence text | action, belief via bridge)). This list was printed at `fdab7d3` by the same
  predicate on the debug agent (CPU): `CUDA_VISIBLE_DEVICES= CAM_LIVE_HOME=<dir> .venv/bin/python -c "import
  tempfile,os; from cam_live.config import CamLiveConfig; from cam_live.agent import CamLiveAgent;
  a=CamLiveAgent(CamLiveConfig.debug(), tempfile.mkdtemp(dir=os.environ['CAM_LIVE_HOME'])); print([p.name for p in
  a.learner.providers if getattr(p,'uses_batch',True) and (p.timescale=='slow_adapters' or
  getattr(p,'adapter_grad',True))])"`.
  Batch of 4 records encoded with a graph into the adapters for the newest 8 context items
  (`credit/learner.py:encode_with_adapter_grad`). The step, in order:
  1. Held-out losses before the step on each provider's fixed validation sample (32 records, seeded), split into 8
     chunks (`credit/learner.py:ContinualLearner._validation_cells`). No provider with held-out records: the step is
     **deferred** (not taken).
  2. Losses and adapter gradients; every model buffer and every provider's target scaler are snapshotted before and
     restored after this evaluation, so the slow step changes the adapters only
     (`credit/learner.py:ContinualLearner._running_state`, `credit/learner.py:ContinualLearner._restore_running_state`;
     DX round 2). COCOA's held-out loss is computed without bootstrap weights (deterministic). A loss without held-out
     records of its own is excluded; if none is left the step is deferred.
  3. Combination: PCGrad between conflicting adapter gradients plus the 0.9 share cap
     (`credit/learner.py:ContinualLearner._balance_adapter_grads`). COCOA, which reads the representation but does not
     train the adapters, adds a sensitivity gradient on its own training records
     (`credit/providers.py:HindsightProvider.adapter_sensitivity_loss`, via
     `credit/learner.py:ContinualLearner._reader_sensitivity`).
  4. Clip 0.5, AdamW step with lr 5e-5 × warm-up × trust-region scale (`credit/learner.py:ContinualLearner._set_lr`);
     then the applied update is projected so that its first-order change of every protected provider's loss is
     ≤ 0 (`credit/learner.py:ContinualLearner._project_update`, up to 4 passes).
  5. Verdict per provider (`credit/learner.py:ContinualLearner._guard_verdict`,
     `credit/learner.py:ContinualLearner._provider_verdict`): mean paired change d over the chunks; tolerance =
     min(0.01, 0.05·|L|, max(2·SE(d), floor)), never below the floor min(floor, 0.05·|L|), floor = max(1e-4·|L|,
     1e-7·max(1, |L|)) (G2L-9); the provider's summed change over accepted steps since the reference (last
     promoted checkpoint) must stay ≤ max(0.02, 0.02·|L|); a loss that cannot be computed after the step rejects
     it. The step is kept only if every judged provider accepts.
  6. Rejected: undone exactly (adapter weights, AdamW moments, learning rates, step count) and the next adapter step
     is halved (down to 1/16); accepted: the scale grows by 1.5 (up to 1). The scale and the drift are checkpointed
     with the learner state and survive promotions (`credit/learner.py:ContinualLearner.set_slow_reference`).
* every update writes a `LearningUpdateRecord` (hashes before/after, per-group deltas, behavioural probe, losses,
  guard verdict).

The policy head has no loss among these providers; it changes only through `MetaLearner.policy_update`. The decision
trunk changes through both the learner (experiential group) and `MetaLearner.policy_update`.

## 8. Checkpoints, promotion, rollback, export

* Format (`credit/checkpoint.py:capture_state`, `credit/checkpoint.py:save_checkpoint_at`): atomic directories
  (temp → fsync → rename) with weights per group as safetensors, optimizer state by parameter name, fast state,
  lifetime context, RNG, `state.json`, a manifest with hashes and `nn/model.py:CamLiveModel.arch_signature`; also the
  store's experiment records (written back on restore if the store lacks them) and pending outcome queries (checked
  against the store and reported; `credit/checkpoint.py:_restore_store_records`). Tolerant loading of added heads
  (`credit/checkpoint.py:load_weights`, reported). The agent's checkpoint (`agent.py:CamLiveAgent.save`, called by the runtime's
  `runtime/loop.py:LiveRuntime._commit`) adds the meta-learner, predictor, goal-free and RNG state.
* **Authorization configuration** (DX-2, CL-10): `agent.py:CamLiveAgent.save` stores
  `credit/checkpoint.py:auth_config_hash` of the current task (sha256 over `credit/checkpoint.py:AUTH_FIELDS`:
  resources, interfaces, limits, data permissions, stop conditions, mode, origin). `agent.py:CamLiveAgent.load` passes
  the hash of the task in force to `credit/checkpoint.py:restore_learner`; when it differs, the agent counts
  `auth_config_changed_on_load`, records it in `restore_report` and **keeps the task in force** — the checkpoint's old
  task and limits are not restored (G2L-10). An agent restored before it has a task compares when the runtime sets one
  (`agent.py:CamLiveAgent.set_objective`).
* Promotion (`agent.py:CamLiveAgent.promote` → `credit/checkpoint.py:promote_learner` →
  `credit/checkpoint.py:CheckpointManager.promote`, every 24 frequent updates and at the end of an objective) is gated
  on held-out provider validation and retention metrics; without any held-out loss the refusal says so ("no held-out
  evidence", `PromotionDecision.held_out`). A promotion resets the slow-step drift reference. A refusal rolls back to
  the last promoted checkpoint except R_psi, its optimizer and (unless decision agreement on earlier objectives is a
  reason) the policy head.
* Retention on disk: the agent's `CheckpointManager` keeps the newest 2 and the newest promoted checkpoint; optimizer
  state is kept only in the newest kept checkpoint (`keep_optim` = 1, `credit/checkpoint.py:CheckpointManager.prune`
  → `credit/checkpoint.py:strip_optimizer_state`). A rollback to a checkpoint without optimizer state starts the
  learner's optimizers fresh (`optimizer_state_reset` in the report).
* Weights-only export: `agent.py:CamLiveAgent.export_weights` (refused below the storage minimum) →
  `credit/checkpoint.py:export_learner_weights` → `weights.safetensors` + `config.json`, rebuilt by
  `credit/checkpoint.py:load_exported_model` with `register_heads=agent.register_agent_heads`.

## 9. Data flow of one decision

`runtime/loop.py:LiveRuntime.step` calls the agent in the order of spec 15.1 (steps 6–12 in
`runtime/loop.py:LiveRuntime._decide_and_act`). Function names at `fdab7d3`; the cells marked **HEAD** were
corrected for `5b91847` (configured defaults: rule `backbone_prior`, persistent chain off, history-CPC off).

| step | call | what happens (functions) |
|---|---|---|
| 1 objective | `CamLiveAgent.set_objective(learner_view(task))` (`runtime/tasks.py:learner_view`) | authorization-hash comparison after a restore; for a new objective: `_close_objective_bookkeeping` (retention anchors, open experiments concluded), promotion attempt for the old one, `MetaLearner.new_objective` (lifetime context kept), `ContinualLearner.reset_fast`, `Predictor.forget_goal_views`, ledger registration, empty context, goal item into the store |
| 2–3 observation | `CamLiveAgent.ingest(observations)` (`runtime/loop.py:LiveRuntime._ingest`) | `_note_obs` (items via `_put`, interactive surface), `_resolve_observed`, `OutcomeLinker.reconcile(events=...)` |
| 4 outcomes | `CamLiveAgent.reconcile(outcomes, verified)` (`runtime/loop.py:LiveRuntime._measure`, `runtime/loop.py:LiveRuntime._verify`) | `OutcomeLinker.reconcile` (dedup, links, re-training queue), `Predictor.resolve` (scores registered predictions), outcome items, matured outcomes buffered, `_experiment_outcome`, `_annotate_verified_delta`; `_verified` → signature check → `MetaLearner.admit_objective`, evaluator supervision, objective outcome stored and its trajectory queued for re-training |
| 5 belief | `CamLiveAgent.update_beliefs()` | `Predictor.observe_outcomes` → `FastBeliefState.update` (fast `LearningUpdateRecord`, error labels via `ChangeDetector`); `_annotate_epistemic_after`; `Predictor.belief_value` → b and the evaluator's success probability; **HEAD:** `_refresh_prior_calibration` feeds `PriorResidualCalibration` with every `backbone_prior` decision whose verified progress became final |
| 6 candidates | `CamLiveAgent.propose(tools, k)` | **HEAD:** with `operator_requests` passive the operator-request tool is withheld; tools outside `resources.authorized_tools` are not offered; after `_offer`, under rule `backbone_prior`, `predict/candidates.py:action_prior_scores` scores every offered candidate under the prompt it was proposed from. `fdab7d3`: tools item; b = `_belief` (`core_forward(tokenize(window), None)`; with the persistent chain on, `None` resolves to the chain's state); `predict/candidates.py:schema_candidates`, `agent.py:grounded_candidates`, `_skill_candidates` → `_feasible` → `policy_distribution` ranks the pool → permitted tools ordered by that ranking → `_fitted_digest` → `AgentProposer.propose` (`model.generate(prompt, latent=b)` through the bridge, `normalise_proposal`, `parse_actions`) → `_feasible` → `_offer` (C_t ≤ 16, inclusion probabilities) |
| 7–8 prediction | `CamLiveAgent.evaluate(C_t)` | `Predictor.evaluate_candidates`: tokenize → `core_forward` → b; `encode_actions` → e_a; `encode_goals` → e_g; `decision_latent` → z; `GoalEvaluator`; `CandidatePolicy`; queries `_queries_for` → `world_batch` (`encode_queries`, `features` → phi, `WorldHeads`) → `_means` / `_samples` with the fast state → `_voi`; every prediction registered in the hash-chained `PredictionRegistry` (and written to disk by the runtime) before execution; `_keep_goal_view`; **HEAD:** `_hcpc_novelty` (recorded; empty when `history_cpc` is off); per candidate `extras["novelty_logp"]` (`_novelty_logp`) and `extras["prior_logp"]` = backbone prior + novelty; `LatentPlanner.plan` whenever `HorizonController.allowed()` ≥ 1 (always: `min_horizon` 1), its continuation values written to the candidates' extras (`IM_MEAN`, `IM_SAMPLE<p>`, `IM_HORIZON`) and read by the selection rule (at `fdab7d3`: recorded only) |
| 9 selection | `CamLiveAgent.select(evals)` | with probability 0.1 (≥ 2 candidates, expected flip probability ≥ 0.2): `DecisionMaker.propose_experiment` → `_experiment` → `DecisionMaker.select_experiment`; else `DecisionMaker.select(mode=selection_rule)` — **HEAD:** `backbone_prior` as configured (prior ⊕ residual-weighted `thompson_policy` score incl. imagination; `fallback` to `thompson_policy` when no candidate has a prior), `thompson_policy` at `fdab7d3` → `Decision` with every candidate's probability, inclusion probabilities, generation diagnostics and `selection.prior_residual` (z_bb, z_cam, z_exec of the chosen candidate) |
| 10–11 execution | runtime | `env.validate_action`, `PolicyEngine.authorize`, `runtime/loop.py:LiveRuntime._execute` (or the approval queue) — no model code |
| 12 outcome | `CamLiveAgent.record_result(decision, result)` (`runtime/loop.py:LiveRuntime._absorb`) | action item, `Predictor.adopt_queries` / `commit`, `SqliteExperienceStore.append(ExperienceRecord)`, `mark_for_retraining`, immediate outcomes resolved and buffered; **HEAD:** `PersistentStateChain.commit` (chain on only), `_note_novelty` (result signature, also for queued results), `_report_limitation` (passive operator report), decision queued for the prior calibration, execution outcome fed to the CB2 execution calibration (rule `backbone_prior`, not for results awaiting approval) |
| 13 reward | `CamLiveAgent.internal_rewards()` | `MetaLearner.internal_rewards` → `PolicyImprovementLoss.reward_step` (signals, bootstrap reward, R_psi, lifetime context advanced) written to the records |
| 14 credit + update | `CamLiveAgent.learn(budget)` | `ContinualLearner.poll` → `_lp_before` → `ContinualLearner.learn` (`CreditAssigner.record_experiments`, `CreditAssigner.assign`, `refresh_eligibility`, frequent updates with a slow update every 8th, `CreditAssigner.evaluate_experiments`) → `_lp_after`; `MetaLearner.policy_update` (goal term with `_credit_for`) every 4 rewarded decisions; `_measure_planner`; `promote` every 24 frequent updates; **HEAD:** `_information_value` (ST-3), replay of revised credit (`pop_revised`, CR-3) |
| 15 meta | `CamLiveAgent.meta_learn(budget)` | `MetaLearner.meta_update` (applied or skipped with reason) |
| 16 save | `CamLiveAgent.save(path)` (`runtime/loop.py:LiveRuntime._commit`) | storage guard, store flush, learner checkpoint with authorization hash |

## 10. What is shared, what is per objective

Kept across objectives: all trainable weights (backbone adapters, experiential core, heads, R_psi), optimizer states,
the learned fast prior, R_psi's lifetime context (KF-E05), the selection calibration, the slow-step trust-region
scale and drift, the experience store, registries. Reset at a new objective: the fast posteriors (to the learned
prior), the context window, pending goal views of the predictor, per-objective bookkeeping (the meta-learner's
return segment, `CamLiveAgent.lifetime` counter, active goals, objective operations). The experiential core carries
no recurrent state between calls (§3) **in the default configuration**. HEAD: with `persistent_state.enabled` the
chain's positions run over the agent's whole lifetime, objectives included (`nn/persist.py` module docstring), so the
core state is also kept across objectives; a weights-only export carries no chain. Also kept across objectives at
HEAD: the prior-residual and execution calibrations (on the policy head), the imagination calibration (on the
transition head), the pooled outcome-novelty prior (`novelty_pool`), the validity evidence and placebo rewards of the
meta-learner, the passive operator report. Reset per objective at HEAD: the per-action novelty history
(`novelty_hist`, `agent.py:CamLiveAgent.set_objective`), the OWN RECORDS / OUTCOME EVIDENCE contents (both list this
objective's executed actions).

## 11. Not implemented, or different from the design (`CAM_LIVE_ARCHITECTURE.md` §2–5)

1. **Persistent core slots: implemented, off by default (HEAD).** The design's `m_t` = core slots + fast state, with
   a gated slot update "carrying state between calls". At `fdab7d3` every caller passed `state=None` (KF-E04). At HEAD
   `nn/persist.py:PersistentStateChain` carries the state across decisions (K = 2 transitions recomputed with the
   current weights from a stored float16 anchor, gradients through those K transitions; decision-time and replayed
   beliefs are the same function), but it is built only with `persistent_state.enabled: true`; the default is
   false (551ff3b; PS's evidence showed no measurable benefit: full size −0.006, SE 0.006, 9 pairs, `docs/status/PS.json`;
   G3-core: the spec-1.3 requirement "is **not met by default**", `docs/verification/G3_core.md` §3(b)). So in the
   default configuration the state between decisions is still the re-encoded context window (≤ 256 tokens of the
   current objective) plus `FastBeliefState`; across objectives only weights, the learned prior, R_psi's lifetime
   context and the calibration states carry anything.
2. **Latent bridge = cross-attention only.** Virtual prefix tokens are read by cross-attention in 6 layers; they are
   never inserted into the token sequence (change request A-2). Design allowed both; only the cross-attention form
   exists.
3. **Fast layer scope.** One posterior per outcome kind, shared by all metrics of that kind (not per metric or
   query); categorical outcomes are head-only; time-to-event is constant-hazard; binary outcomes are combined with the
   head by a posterior-shift approximation. In A's comparison the learned-prior layer is worse than a GRU baseline at
   support < 3 for Gaussian targets and only level with it for counts (`docs/status/A.json` scientific_failures; not
   re-checked).
4. **The live policy step is applied by the meta-learner, not by the continual learner**, with a trust-region step
   size and the live bootstrap mix (1.0 at start, i.e. bootstrap reward only), while the differentiated update uses
   the pure learned reward (`meta_mix` 0) from the same snapshot and is evaluated by importance weighting. The design
   says "the same update is what the continual learner actually applies to the live policy"; it is the same function
   (`reward/inner.py:PolicyImprovementLoss`), with a different mix and step size unless the mix reaches 0.
5. **Selection (HEAD).** The code default is `thompson_policy` (added by LRN; not in the design's list, which it
   combines); the configured rule is `backbone_prior` (CB-1, not in the design either: the pretrained backbone's
   preference is the prior policy and CAM's learned score only corrects it with verified evidence, §12). Imagined
   planner values are no longer recorded only: `thompson_policy` adds them with the learned
   `ImaginationCalibration` weight (`predict/policy.py:DecisionMaker.thompson_policy`; `PredictConfig.imagination_select`
   = True). Under the configured `backbone_prior` they act only through CAM's residual score, whose weight is 0 without
   verified evidence, so imagination's share of the actual decision is 0 in that state (every `Bp` objective of CB's
   rounds and its sustained run: `cam_residual_share_tv` 0.0 in 9 of 9, while imagination's share inside CAM's own
   score was 0.031-0.063; `docs/evidence/CB/decision_sources.json`). VOI is computed and recorded and used only
   by the goal-free rule `voi`.
6. **Credit default stays `simple` in the agent.** Estimator selection is wired (DX-1) and runs after every learning
   update, but as configured it never has held-out units (one unit per experiment, experiment lifetimes trained on:
   `holdout_experiments=False`; `docs/DX.md`). So RUDDER's and COCOA's credit is computed, stored and trained, but does
   not enter the policy update; `simple` credit enters it only for objectives whose environment attributes outcomes
   to decisions (§6). The record-level split also lets RUDDER / COCOA train on whole trajectories that contain
   held-out records (`docs/DX.md`, "Still open (round 2)"). **HEAD (CR):** segments of 16 decisions make held-out
   units possible inside one open objective and the selection pools units over experiments, but it needs at least 8
   held-out randomised units; 0-2 per 64-decision run were measured, and they accrue at about experiment_rate ×
   val_fraction = 1.5 per 100 decisions (`docs/CR.md` §4.2), so the selection never acted and the default is still `simple`. RUDDER credit reached the update input only when forced
   (`docs/CR.md` §4.3).
7. **VOI** is computed through the fast-layer update on phi; the slow path (imagined result entering the context)
   exists but is off by default.
8. `nn/model.py:CamLiveModel` does not override `nn/api.py:LatentModelAPI.decision_trunk` (it returns `None`);
   `reward/inner.py:AdaptableSubset` reaches the trunk through `model.exp.trunk` instead.
9. **Not run / not established**: Qwen3-8B (configuration change only, never loaded); presets 150m–1b never trained
   (`docs/status/A.json` not_done). Adapter learning on the real configuration now takes place — in the substantive
   evaluation's X0 (evaluation learner settings, not the defaults) 34 of 37 slow steps were kept, 2 reverted, 1
   deferred (`docs/S/RESULTS.md` §3; not re-checked) — but whether it, or the bridge, improves decisions is not
   established; spec 12A.10's comparison with the skill library is not shown (`docs/verification/G2_integration.md`
   R2.5, CU-22). `generation_logprob` on the bf16 trunk differs from float32 by up to 0.36 nats on a one-token
   completion; features phi are ill-conditioned at initialisation on real inputs (Gram eigenvalue ratio 2.3e4)
   (`docs/status/A.json`; not re-checked). The reward meta-update applied 4 of 123 times in X0 (`docs/S/RESULTS.md`
   §3); whether learning improves decisions is not established (`docs/INTEGRATION.md` §8).
10. Matches the design: frozen bf16 backbone with LoRA on q/v (11.8 M), bridge an exact no-op at init, multi-depth
    cached embedding invalidated on adapter change, separate value channel, causal core with time-aware attention and
    direct current-event path, 50m preset ≈ 50 M (50.95 M), shared trunk and feature map, exact / Laplace fast updates
    in float64 with forgetting and change detection, learned ALPaCA prior, per-group clipping, ensembles with
    separately reported epistemic / aleatoric uncertainty, three learning timescales with a held-out slow guard that
    fails closed, R_psi's lifetime context not reset at objective boundaries (since KF-E05; the version describing
    `d3ce519` listed this as a difference), stored retrospective credit used by the policy update (since KF-E01),
    atomic checkpoints with promotion, rollback, authorization hash and weights-only export.

## 12. The decision path at HEAD (`5b91847`) and the default of every component

`configs/cam_live.yaml` at HEAD sets only `seed`, `device`, `home`, `backbone`, `nn.max_prompt_tokens` (8192), `core`,
`optim` (incl. `lr_experiential` 1.0e-4), `storage`, `runtime` and `agent` (`selection_rule: backbone_prior`,
`proposer_memory_chars: 2400`). It has no `predict`, `reward`, `credit`, `persistent_state`, `representation` or
`history_cpc` section, so every other value below is the code default (read in the code at HEAD).

**One decision, in order** (`agent.py:CamLiveAgent.propose` → `evaluate` → `select`):

1. Candidates: schema walker, grounded candidates, skills and the backbone's proposals (4 samples × 2 alternatives,
   prompt with OWN RECORDS); the operator-request tool withheld (passive); C_t ≤ 16 offered (`_offer`).
2. Backbone prior: `predict/candidates.py:action_prior_scores` gives each offered candidate
   `prior = head_lp + tail_lp / max(1, n_tail)` under the prompt it was proposed from (§2; `docs/MATH_NOTES.md` §15.1).
3. Evaluation: `Predictor.evaluate_candidates` (world model, evaluator, policy, VOI, content IG); history-CPC novelty
   (only when on); outcome novelty `novelty_logp` and `prior_logp = prior + novelty_logp`; `LatentPlanner.plan`
   (search over imagined continuations, horizon from the value criterion).
4. Selection (`DecisionMaker.backbone_prior`): CAM's score s = the full `thompson_policy` score (value samples +
   calibrated policy preference + calibrated imagination); p = mean over samples of softmax((l + w · sd(l) · zc) / T),
   l = `prior_logp`, zc = s standardised per sample, w = `PriorResidualCalibration.residual_weight()`; floor 0.02;
   CB2 can add `w_exec · sd(l) · z_exec` to l (off). With probability 0.1 a randomised experiment instead.
5. After the result: novelty history, passive report, prior / execution calibration queues; learning as in §7.

| component | `configs/cam_live.yaml` | code default (where) | in effect by default | evidence state (pointer) |
|---|---|---|---|---|
| selection rule `backbone_prior` (CB-1) | `agent.selection_rule: backbone_prior` | `thompson_policy` (`agent.py:AgentSettings.selection_rule`) | **on** (goal-free mode: `voi`; no prior in C_t: `thompson_policy`) | backbone-written choices 59/79 (Bp) vs 24/73 (B); improvement "One seed per round" (`docs/CB.md` §5). Not independently verified |
| backbone prior scorer, temperature, argument cap | — | `prior_temperature` 1.0, `prior_max_tokens` 768 (`AgentSettings`); `predict/candidates.py:action_prior_scores` | **on** with the rule (needs `use_backbone` = True) | real model: cached scorer within 0.42 / 0.69 nats pairwise of a full forward (`docs/CB.md` §5) |
| CAM residual weight (LCB gate on verified progress) | — | `prior_kappa` 1.0; prior sd (1, 0.5, 0.25) (`predict/policy.py:PriorResidualCalibration`) | **on**; weight **0** until verified progress exists | weight 0 in every measured decision, beta_cam 0.05 ± 0.24 (`docs/CB.md` §5); only non-zero verified progress: each SW objective's solving decision (`docs/CB.md` §9.2, uncommitted) |
| outcome-novelty factor (hierarchical Beta-Bernoulli) | — | `novelty` True, `novelty_strength` 2.0 (`AgentSettings`; `agent.py:CamLiveAgent._novelty_logp`) | **on** (enters the prior only under `backbone_prior`; recorded for every candidate) | CPU ablation "no consistent effect"; real model "not established" (`docs/CB.md` §5) |
| CB2 execution residual | — | `prior_exec_residual` False | **off** (the execution calibration is still fed and recorded) | results pending (`docs/CB.md` §9.3 placeholder, uncommitted) |
| CB2 outcome-evidence digest | — | `proposer_evidence_chars` 0 | **off** | results pending (`docs/CB.md` §9.3) |
| authorized resources as a digest line | — | `proposer_resources` False | **off** | PLANWEB: 2 of 4 objectives visited the stand-in, 1 page each (`docs/CB.md` §8; staging task variant, not the flag alone) |
| OWN RECORDS section | `agent.proposer_memory_chars: 2400` | 0 | **on** (2400 characters) | "none established" (`docs/ST.md` §5.3) |
| `expected` field in the output format | — | `proposer_expected` False | **off** | — |
| operator requests | — | `operator_requests` "passive" | **passive** (tool withheld; `PassiveReport`) | Bp: 0 operator requests on every objective (`docs/CB.md` §5) |
| proposal learning (generator trained on own actions) | — | `proposal_learning` False | **off** | 5 of 7 slow steps reverted; effect on repetition "not established" (`docs/CB.md` §8) |
| `thompson_policy` score with `SelectionCalibration` | — | on (used as CAM's score inside the residual) | **on**, decides only with residual weight > 0 or as fallback | — |
| imagination in selection (`LatentPlanner`, `ImaginationCalibration`) | — | `planner` True (`AgentSettings`); `imagination_select` True, `imagination_continuation` "search", `imagination_criterion` "value", `max_imagination_horizon` 4, `imagination_particles` 8 (`predict/heads.py:PredictConfig`) | **on** inside CAM's score; under `backbone_prior` its share of the decision is 0 while w = 0 | full size: replay of live decisions share_tv 0.004 (max 0.031), argmax changed 0 of 24; one paired T1 pair on 0.024 vs off 0.11, both failed (`docs/IMP.md` §3.5); S X1 E − Eimag0 +0.4 (bootstrap −7.5 to 8.8, p = 1.0) (`docs/S/RESULTS.md` §10) |
| randomised prior functions of the transition ensemble | — | `transition_prior_scale` 1.0 (`PredictConfig`) | **on** | — |
| content head and loss | — | `PredictConfig.content` True | **on** | IMP's content target; D-IMP2 fixed in 19579a4, not re-verified (`docs/status/IMP.json`) |
| history-CPC head and loss (CT) | — | `history_cpc.enabled` False (`predict/cpc.py:HistoryCPCConfig`) | **off** (nothing computed; no head) | held out: history adds 0.12 nats, CI [−0.03, 0.27] (`docs/CT.md` §4.3) |
| persistent core state chain (PS) | — | `persistent_state.enabled` False (`nn/persist.py:PersistSettings`) | **off** (`persist_rho` exists, unused) | full size −0.006 (SE 0.006, 9 pairs) (`docs/status/PS.json`) |
| fixed semantic projection (F1) | — | `representation.train_semantic_projection` False (`nn/model.py:CamLiveModel.__init__`) | **on** (projection fixed) | not independently verified (no verification report after 6cba496 covers it) |
| experiential learning rate (PS-2) | `optim.lr_experiential: 1.0e-4` | 3e-4 (`config.py:OptimConfig`) | **1e-4** | probe value cue learned 3 of 3 at experiential 1e-4 / heads 3e-4 with F1, suppressed at 3e-4 / 3e-4; real environment "Not established" (`docs/PS.md` §7.1, §7.5) |
| learned-reward promotion by validity evidence (RW) | — | `promotion_rule` "validity", `validity_placebos` 20, `validity_alpha` 0.05, mix start 1.0 (`reward/metalearner.py:MetaConfig`) | **on** | learned R_psi promoted 0 of 12 within 600-1200 decisions, debug scale, round 2 (`docs/RW.md` §0, §R2); mix 1.0 in every real run (`docs/RW.md` §5) |
| outer estimator | — | `estimator` "auto", `utility` "direct" (`MetaConfig`) | **pooled first-order, query fallback** | one real hold: 4 of 36 meta-update calls applied, all by the query-window fallback; "the pooled estimator never had a pool" (`docs/RW.md` §5) |
| realised information value (ST-3) | — | `information_value` True, `information_value_content` True, `information_value_later` 2 (`AgentSettings`); weight 1.0 (`reward/bootstrap.py:BootstrapWeights`) | **on** (bootstrap input) | \|IV\| ≤ 5.79e-4 nats over 33 real-model values (`docs/verification/G3_act.md` §1.5) |
| segment credit units (CR) | — | `credit.segment_decisions` 16 (`agent.py:CamLiveAgent.__init__`), `val_split` "segment" | **on** | forced-RUDDER real run (round-1 code, segments of 4): RUDDER credit on 28 of 39 records while the objective was open, no COCOA credit (`docs/CR.md` §5) |
| credit-estimator selection (pooled, estimand-matched) | — | `min_units` 8, `margin_sd` 0.5, α 0.05 (`credit/select.py:EstimatorSelector`) | **on**; default stays `simple` | never acted (0-2 held-out units per 64 decisions, `docs/CR.md` §4.2) |
| learning-credit fallback (CR-4) and revised-credit replay (CR-3) | — | `fallback_simple` True (`credit/providers.py:CreditAssigner`); replay `policy_update_batch // 2` = 8 (`agent.py:CamLiveAgent.learn`) | **on** | rudder − simple +3.4 ± 2.4 (n = 5), "no detectable effect" (`docs/CR.md` §3.3) |
| goal-free transferable competence (SG) | — | `reward/selfgoals.py:TransferEstimator` (prior 1/2, strength 2) | **on** whenever goal-free mode is active (task without objective text or success definition) | paired LabWorld −5.3 [−14.7, +5.0] (`docs/SG.md` §11) |
| randomised experiments | — | `experiment_rate` 0.1, `experiment_min_flip` 0.2 | **on** (rule `randomized`) | — |

## 13. Where the code at HEAD and a document disagree

* `docs/CB.md` §2 says the outcome-novelty factor is "0 for an action never executed". Since bd26a0e
  `agent.py:CamLiveAgent._novelty_logp` is hierarchical: it is 0 only for an *operation* not yet executed in the
  objective; a new argument setting of an executed operation gets log m_op, the operation's novelty rate. (`docs/CB.md`
  §9.1 describes the hierarchical form.)
* `predict/planner.py` module docstring: "every further step takes ... the candidate whose value at the imagined
  belief is highest (`imagination_continuation = "greedy"`)". The default is `"search"`
  (`predict/heads.py:PredictConfig.imagination_continuation`), as `docs/IMP.md` §2 states.
  `predict/imagination.py:HorizonController.__init__` defaults to `criterion="latent"`, but the planner passes
  `PredictConfig.imagination_criterion` = `"value"` (`predict/planner.py:LatentPlanner.__init__`).
* `docs/MODEL_ARCHITECTURE.md` (`fdab7d3` text, kept above where marked) said persistent slots are not carried,
  imagined values are recorded only, RUDDER credit is return-like, the bootstrap mix is moved by the non-inferiority
  rule, the split is by record, the window is 6144 and the proposer asks 8 alternatives in 256 tokens; each is
  corrected in place for HEAD.
* The 6cba496 evaluation's own agent settings (`docs/evidence/S/v6/summary_x0.json` `agent_settings`:
  `proposer_k` 4, `proposer_max_new_tokens` 512, `selection_rule` `thompson_policy`) are evaluation settings, not the
  defaults of that commit or of HEAD.
