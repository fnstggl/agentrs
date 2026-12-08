# REHAB-A proposed KB lines (for kb/claims.md, kb/open_questions.md, kb/disagreements.md; coordinator merges)

Format: kb/SCHEMA.md. Experiments: experiments/CAM-REHAB-A{1..4}/ (registry experiments/CAM-REHAB-A/REGISTRY.jsonl);
results: results/cam_rehab/A/. All [EMP-ours] lines are single-team results on a CPU-sized research copy (316 k
trainable parameters, frozen 9B backbone replaced by a fixed proxy; FAITHFULNESS.md), not yet independently rerun.

## Claims

- [C-REHABA-1] Every DIRECTIVE Part 5 §30 integration symbol exists at c8db8c48a with the interface the audit
  describes (FastBeliefState nn/fast.py:704, new_fast_state nn/model.py:312, register_head nn/model.py:320,
  LossProvider learning_api.py:122, ContinualLearner._frequent_update credit/learner.py:1408, _project_update :1202,
  run_providers :380, AnchorSet credit/retention.py:59, RetentionProvider :152, promote credit/checkpoint.py:919,
  promote_learner :1147); run_providers restricts a step to the named providers, so per-decision LCL steps never
  include the retention provider; the promotion baseline is the last promotion of the same checkpoint root
  (checkpoint.py:948), so the first promotion after a warm start is compared with nothing. — [CODE, see
  cam_rehab/A/SYMBOLS.md]
- [C-REHABA-2] The live LCL setting is steps_per_decision = 3 (configs/cam_live.yaml:208; dataclass default 2 at
  predict/lcl.py:85) and the live gate thresholds are max_retention_drop 0.1 / max_validation_drop 0.5
  (agent.py:327-328; PromotionGates defaults 0.02 / 0.0 at credit/checkpoint.py:794-795). — [CODE]
- [C-REHABA-3] A CPU-sized research copy of CAM Live's learning stack (CAM modules byte-identical from c8db8c48a, full
  schedule incl. 3 per-decision LCL steps, matured updates, retention anchors, promotion gate, warm starts, betting
  authority) reproduces the audit's run-22 signature in a live-like regime with no attainable verified outcome:
  per-decision LCL steps carry 86.6 % [86.4, 86.8] of summed experiential step length (live 81 %) and 87.4 % of belief
  probe drift (live 83 %); LCL target mean 5e-4 with no verified positive in any batch; weight-change / gradient-norm
  ratio ~4.5e3 for LCL steps vs 5.8e-3 for matured steps; authority alpha = 0 in 100 % of decisions; core stable rank
  falls to 0.31 [0.26, 0.37] of its initial value (live 48/163 = 0.29). 3 seeds x 8 warm-started runs. — [EMP-ours]
  experiments/CAM-REHAB-A1, results/cam_rehab/A/CAM-REHAB-A1/summary.json
- [C-REHABA-4] In the same research copy with informative verified outcomes, per-decision LCL steps still carry
  92.8 % of summed step length (the share is set by the 3-steps-per-decision schedule) but are informative (target mean
  0.18, verified positives in 95 % of batches, Δ/‖g‖ 5.5e-3); the betting test grants alpha > 0 in 16-65 % of
  decisions (per seed). Live alpha = 0 is therefore consistent with the absence of verified positives, not with an
  unpassable authority mechanism. — [EMP-ours] CAM-REHAB-A1 informative arm; live interpretation [HYP]
- [C-REHABA-5] CAM's promotion gate misses degradation across warm starts by construction and in practice: in the
  research copy every granted first promotion after a warm start (5/5 per seed in the sparse arm, 7/7 in the
  informative arm, 3 seeds each) would have been refused by CAM's own retention metrics had the previous run's
  baseline been carried. Within runs the same decision-agreement metric refused 4-10 promotions per lifetime even when
  all learned values were ~3e-7 (argmax over near-ties), each refusal rolling back weights and clearing AdamW moments.
  — [EMP-ours] CAM-REHAB-A1 (summary.json counterfactual_carried_baseline); [CODE credit/checkpoint.py:948, 1186-1206]
- [C-REHABA-6] The decline of weight stable rank in CAM's core is not specific to near-zero targets at research scale:
  it falls to ~0.31 (sparse) and ~0.35 (informative) of its initial value, mostly in the first run; activation-based
  dormant SwiGLU units appear only in the sparse regime (3.9-5.9 % vs <= 2.3 %). — [EMP-ours] CAM-REHAB-A1; qualifies
  the audit's [HYP] in §10
- [C-REHABA-7] At matched budgets on controlled decision tasks with verified outcomes (5 seeds, 120 episodes), the CAM
  research copy's parametric learning improves held-out normalised return over frozen by +0.94 [0.57, 1.31] and over
  its own initial state by +0.60 [0.24, 0.96] when it acts at fixed authority, but does not beat a kNN episodic
  retrieval baseline (-0.06 [-0.45, 0.33]; success +0.00 [-0.03, 0.04]); combining both adds +0.13 [-0.26, 0.53];
  an in-context proxy adds +0.09 [-0.05, 0.23]. — [EMP-ours] experiments/CAM-REHAB-A2,
  results/cam_rehab/A/CAM-REHAB-A2/summary.json
- [C-REHABA-8] In the same setting existing CAM's betting-gated authority withholds most of the learned improvement:
  learned full-authority policy minus ordinary policy = +0.55 [0.29, 0.81] normalised return; alpha = 0 in 55 %
  [19, 91] of decisions. — [EMP-ours] CAM-REHAB-A2 cam_live
- [C-REHABA-9] In the CAM research copy every NEURAL-PARAMETER write goes through `CamLearner.apply_step` or
  `rollback` (exact attribution over 1,611 agent events, 1,323 steps, 2 rollbacks: no other write), and the frozen
  proxy is bitwise unchanged in all six A1 final states; but learned NON-parameter state — the LCL betting tests that
  set authority, the fast posterior, retention anchors and sets, promotion history, optimizer moments, replay / action
  RNGs and the context / retrieval memories — is written outside it. INTERFACE.md v1.2 corrects the v1 statement
  ("no other write path") accordingly; D-REHABB-1 is resolved in REHAB-B's favour. — [CODE camrehab/agents.py,
  learner.py] [EMP-ours] results/cam_rehab/A/write_path_check.json
- [C-REHABA-10] Direct functional plasticity of the CAM research copy after a live-like or an informative 8-run
  lifetime (aged) vs fresh initialisation, on a fresh task of a new world with CAM's schedule: no fresh-task learning
  metric is worse with a CI excluding 0 (within-decision action ranking is better after the informative lifetime,
  +0.12 [0.05, 0.18] AUC); in a supervised fresh-target probe the aged-sparse model starts 9.7 nats above the target
  floor (saturated "nothing works" value head), removes ~70 % of it in 25 steps and ends +0.0020 [0.0005, 0.0035]
  nats above the fresh model after 300 steps. Core stable rank 65-69 % lower and 5 % dormant units did not predict
  a plasticity loss. n = 3 seeds. — [EMP-ours] experiments/CAM-REHAB-A3 (+ registered deviation: probe v2)
- [Q-REHABA-1] Does the absence of measurable plasticity loss survive live scale (768-d, 86 M parameters, 4.6 k
  applied updates per lineage) and longer lifetimes, and is the aged models' faster early fitting only the missing
  warm-up (schedule step carried, moments cleared by rollback)? — open
- [C-REHABA-11] Parameter-group ablations of the CAM research copy (freeze / reset-to-init / remove, 3 seeds, controlled
  tasks): only the decision path measurably contributes — removing the DecisionTrunk costs -0.46 [-0.54, -0.37]
  normalised return and -0.34 [-0.53, -0.16] within-decision ranking, freezing it -0.09 [-0.15, -0.03] verified
  AUROC, freezing (= removing) CandidateAttention -0.06 [-0.09, -0.02] AUROC. Training the ExperientialCore, tokenizer,
  feature map, fast prior, world and transition heads and the retention provider has no detectable effect on any
  decision or verified-prediction metric (all CIs include 0). Mapped to live: 46.8 M of the 54.1 M modelled live
  parameters sit in groups without a detectable contribution (plus 21.2 M adapters the audit found untrained).
  Limitation: tasks nearly Markov in the current observation (little need for history). — [EMP-ours]
  experiments/CAM-REHAB-A4, results/cam_rehab/A/param_map.json
- [C-REHABA-12] Across 321 evaluated learned-model states (A1, A2, A4), held-out behavioural improvement correlates with
  within-decision discrimination of verified outcomes (Spearman +0.63 [0.45, 0.75]) and pooled verified AUROC
  (+0.57 [0.32, 0.79]), but not with the calibration of the learned value Q against the true value (-0.02
  [-0.30, 0.28]), world-model MSE (-0.09 [-0.38, 0.08]) or fast-layer MSE (-0.08 [-0.42, 0.16]); 30 / 321 states
  predict well (pooled AUROC >= 0.65) yet do not improve behaviour (<= 0.1). Cluster bootstrap over 11 (experiment,
  seed) clusters. — [EMP-ours] results/cam_rehab/A/item7_audit.json
- [Q-REHABA-2] On tasks that require integrating long histories (non-Markov, delayed effects), does training the
  ExperientialCore become decision-useful, or does a frozen / random core plus a trained decision path still suffice?
  — open (A4 used nearly Markov tasks)
- [Q-REHABA-3] Why does a kNN episodic retrieval baseline match the parametric CAM learner at 120 episodes (A2)? Is
  there any budget or task family on which CAM's parametric learning beats retrieval (generalisation to unseen
  regions / families)? — open
- [D-REHABA-1] Audit §10 hypothesis "the stable-rank decline is produced by thousands of updates on a near-constant
  target" vs CAM-REHAB-A1: the decline is as large with informative targets (0.35 vs 0.31 of initial) and REHAB-B
  finds it tracks the number of AdamW steps — the near-constant target is not necessary; dormant units, however, appear
  only with near-zero targets — open (research scale only)
