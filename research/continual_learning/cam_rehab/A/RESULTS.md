# REHAB-A results: faithful CAM research baseline, controlled tasks, measurement and ablation suite

DIRECTIVE Part 6 items 5, 6, 7, 9 and Part 5 §30 Stage A (+ the Stage F conditions that do not need REHAB-B).
Status: complete for A1-A4 (2026-12-08 ~23:40 UTC). Numbers are from `results/cam_rehab/A/*/summary.json`.

**Summary.** (1) A faithful CPU-sized research copy of CAM Live's learning stack reproduces the audit's run-22
signature in a live-like regime: per-decision LCL steps carry 87 % of step length with targets ~5e-4 and no verified
positive, authority alpha = 0 in 100 % of decisions, core stable rank falls to 0.31 of its initial value, and every
granted first promotion after a warm start would have been refused with a carried baseline (§1). (2) With
informative verified outcomes the same learner is decision-useful when allowed to act (+0.94 [0.57, 1.31] normalised
return over frozen) but no better than kNN episodic retrieval (-0.06 [-0.45, 0.33]), and CAM's betting gate withholds
+0.55 [0.29, 0.81] of it (§2). (3) No functional plasticity loss was detected after either lifetime despite a 65-69 %
stable-rank drop; the live-like lifetime leaves a saturated value head (§3). (4) Only the decision path (trunk,
candidate attention, verified head) measurably contributes; no detectable contribution from training the 36.6 M-
parameter core or the auxiliary heads on these tasks (§4). (5) Behaviour tracks within-decision discrimination of
verified outcomes, not world-model accuracy or value calibration (§5).

Every number below is [EMP-ours] from a registered experiment (experiments/CAM-REHAB-A{1..4}/manifest.json, registry
experiments/CAM-REHAB-A/REGISTRY.jsonl), produced by the scripts in `cam_rehab/A/scripts/` from raw per-seed
artifacts in `results/cam_rehab/A/<EXP>/<cell>/seed<k>/`. Intervals are 95 % t-intervals over seeds unless stated.
Scope: a CPU-sized research copy (316 k trainable parameters vs 85.6 M live; FAITHFULNESS.md) on controlled
environments; not yet independently rerun. Nothing here touched live CAM.

## 0. What was built

- **Research copy of CAM's learning stack** (`cam_rehab/common/camrehab/`, built on `audit/scripts/cam_baseline_probe.py`):
  CAM modules imported byte-identically from c8db8c48a, the full update schedule (per-decision LCL steps, matured
  outcomes with stratified replay, retention penalty on anchors, promotion gate with rollback, warm starts, fast
  Bayesian layer, betting-test authority). Faithful parts and the 13 simplifications: `FAITHFULNESS.md`.
  Symbols: `SYMBOLS.md`. API for REHAB-B: `INTERFACE.md`.
- **Controlled decision environments** (`camrehab/envs.py`) on IMPL-W's causal worlds (`clr.worlds.WorldFamily`):
  directional-threshold objectives, 6 proposed actions per decision, horizon 6, verified outcomes delivered 2
  decisions late. Informative regime: uniform-random policy 0.31 vs true-model planner 0.62 success (dev seeds);
  sparse (live-like) regime: objective beyond the state clip, success impossible, verified label = success.
- **Sealed evaluator** (`Evaluator`) in the parent process; the learner runs in a separate spawned OS process
  (`camrehab/harness.py`) and receives only public events. Held-out evaluation on fixed sealed episodes with common
  random numbers; normalised return 0 = uniform random, 1 = true-model planner (noise-free, depth-2 lookahead over the
  actual proposals).

## 1. CAM-REHAB-A1 — reproduction of the audit's failure modes (Stage A; brief deliverable 4)

Design: `cam_live` agent (faithful schedule and betting-test authority), 8 warm-started runs, 4 task families cycled,
3 seeds per arm. Sparse arm = live-like (objective unattainable, verified label = success; 24 episodes x 6 decisions
per run). Informative arm = reachable objectives (40 episodes per run). After every run an independent evaluation of
all 4 families (32 sealed episodes with the ordinary and with the learned full-authority policy, 48 sealed prediction
states). Raw: `results/cam_rehab/A/CAM-REHAB-A1/<arm>/seed<k>/` (logs/updates.jsonl has every applied step);
summary: `CAM-REHAB-A1/summary.json`; figure `fig_spectra.png`. Means over 3 seeds, 95 % t-interval; live values from
audit/CAM_LIVE_AUDIT.md §2.4, §5, §9, §10.

| failure mode | live run 22 (audit) | research copy, sparse (live-like) | research copy, informative | reproduces? |
|---|---|---|---|---|
| per-decision LCL share of summed experiential step length | 81 % (core) | **86.6 %** [86.4, 86.8] (core 87.5 %) | 92.8 % [92.7, 92.9] | yes |
| LCL share of summed probe drift of b | 83 % | **87.4 %** [87.3, 87.6] | 93.4 % | yes |
| median weight change / gradient norm, LCL vs matured steps | ~718 vs ~0.054 | **4.5e3** (per seed 2.5e3, 6.0e3, 5.1e3) vs 5.8e-3 | 5.5e-3 vs 3.4e-3 | yes (sparse only) |
| median ‖Δθ_exp‖ LCL / matured step | 0.102 / 0.211 (ratio 0.48) | 0.0088 / 0.0194 (ratio 0.45) | 0.0181 / 0.0202 | yes |
| LCL target mean; batches with a verified positive | 1.9e-4; 0 of 717 | **5.0e-4; 0 %** of batches | 0.18; 95 % | yes (sparse) |
| updates that include the retention provider | 8.5 % | 7.0 % | 6.5 % | yes |
| decisions with authority alpha = 0 | 218 / 218 | **100 %** (all seeds) | 63 % (per seed 84 %, 35 %, 69 %) | yes (sparse); **no** in the informative regime |
| largest learned value U per decision (median) | <= 0.006 (max) | 3e-7 | 0.58 | yes (sparse) |
| first promotion after a warm start has no baseline | yes (run 20, run 22) | 7 / 7 warm starts per seed | 7 / 7 | yes |
| warm-start first promotions GRANTED that CAM's own gate would refuse with a carried baseline | run 22 #1 (AGR 1.0 -> 0.25 / 0.125 / 0.0) | **5 of 5 granted** (every seed) | **7 of 7 granted** (every seed) | yes |
| mean stable rank of core block matrices, end / start | 48 / 163 = 0.29 | **0.31** [0.26, 0.37] (17.1 -> 5.0-5.8) | 0.35 [0.33, 0.38] | yes, in both regimes |
| dormant SwiGLU units (activation-based, tau = 0.1) | not measured | 0 -> 3.9-5.9 % | 0 -> 0-2.3 % | new measurement |

Findings beyond the reproduction [EMP-ours unless tagged]:

1. **Step-length dominance is a property of the schedule, the information content is a property of the regime.**
   Three per-decision LCL steps against roughly one matured step per 3.5 decisions give LCL ~87-93 % of the summed
   step length in BOTH regimes. What separates the live-like regime is that those steps carry no information
   (target mean 5e-4, no verified positive) while AdamW still moves the weights by about half the length of an
   informative step (gradient norm 2.6e-6 vs 3.4: ratio Δ/‖g‖ ~10^3-10^4 times larger).
2. **The stable-rank decline is not specific to near-zero targets.** Core stable rank falls to ~31 % (sparse) and
   ~35 % (informative) of its initial value, mostly during the first run. The audit's hypothesis that the decline is
   caused by the near-constant LCL target [HYP, audit §10] is therefore not supported as the sole cause at this scale;
   activation-based dormant units, in contrast, appear only in the sparse regime (4-6 % vs <= 2 %).
3. **Authority is not structurally impossible.** With informative verified outcomes the ordinary betting test grants
   alpha > 0 in 16-65 % of decisions (per seed); live alpha = 0 is consistent with the absence of verified positives
   rather than with a defect of the betting machinery [HYP for live].
4. **The promotion gate is blind across warm starts AND noise-driven within runs.** Every granted first promotion
   after a warm start (5/5 sparse, 7/7 informative per seed) would have been refused by CAM's own retention metric
   with the previous run's baseline. Within runs the same metric (decision agreement = argmax of the learned values on
   24 records) refused 4-10 promotions per lifetime, including in the sparse regime where every value is ~3e-7 (an
   argmax over near-ties), and every refusal rolled back weights and cleared the AdamW moments.
5. **No cumulative behavioural improvement over the informative lifetime.** Mean learned-policy normalised return
   over the 4 families fluctuates (per seed ranges -0.47 to +0.65) without a trend across 8 runs, while the
   verified-outcome AUROC rises from ~0.53 to ~0.70 (see item 7).

## 2. CAM-REHAB-A2 — decision usefulness at matched budgets (Part 6 item 6; Stage F conditions that need no REHAB-B)

Design: one informative family per seed (5 seeds), 120 learning episodes per condition on identical episode streams
(matched objective budget; executed decisions differ by <= 9 %: 585-637 on average), held-out evaluation at 0 / 30 /
60 / 90 / 120 episodes on 48 sealed episodes with common random numbers, plus 48 sealed prediction states. Conditions:
`frozen` (uniform over proposals = frozen-backbone prior proxy), `context` (in-context proxy: kernel estimate over the
last 24 verified decisions), `retrieval` (kNN over the whole episodic store), `parametric` (CAM research copy, faithful
schedule, LCL tilt of uniform at fixed authority 4 = CAM's own `alpha_fixed` evaluation switch), `combined` (context
prior tilted by mean(U_param, U_retrieval)), `cam_live` (existing CAM: context prior + LCL tilt with betting-test
authority, probe 0.1, experiment 0.15) and `param_init` (parametric with the update schedule disabled: parametric
knowledge at its initial state). Evaluation never explores and never learns. Raw: `results/cam_rehab/A/CAM-REHAB-A2/`;
`summary.json`, `fig_usefulness.png`. References (sealed episodes, mean over seeds): uniform random 0.33 success,
true-model planner 0.48.

| condition | held-out success at 120 ep. | normalised return at 120 ep. | AUC of normalised return (5 checkpoints) |
|---|---:|---:|---:|
| frozen | 0.30 [0.20, 0.41] | -0.22 [-0.53, 0.10] | -0.22 |
| context-only (proxy) | 0.33 [0.19, 0.46] | -0.13 [-0.41, 0.16] | -0.09 |
| retrieval-only | 0.46 [0.22, 0.71] | 0.79 [-0.03, 1.60] | 0.48 |
| parametric (fixed authority) | 0.47 [0.20, 0.73] | 0.73 [0.24, 1.21] | 0.62 |
| combined | 0.46 [0.25, 0.68] | 0.86 [0.17, 1.55] | 0.69 |
| existing CAM (betting authority) | 0.39 [0.18, 0.60] | 0.29 [-0.10, 0.69] | 0.26 |
| parametric at initial state | 0.34 [0.22, 0.46] | 0.13 [-0.27, 0.51] | 0.12 |

Paired differences (same seed, same sealed episodes, 5 seeds; normalised return | raw success):

| contrast | Δ normalised return | Δ success | Δ AUC |
|---|---:|---:|---:|
| parametric - frozen | **+0.94 [0.57, 1.31]** | +0.16 [-0.01, 0.33] | +0.84 [0.37, 1.30] |
| parametric - context | +0.85 [0.42, 1.29] | +0.14 [-0.00, 0.29] | +0.71 [0.22, 1.21] |
| parametric - parametric at init | +0.60 [0.24, 0.96] | +0.13 [-0.05, 0.30] | +0.50 [0.25, 0.76] |
| retrieval - frozen | +1.00 [0.28, 1.72] | +0.16 [0.00, 0.32] | +0.70 [0.29, 1.11] |
| **parametric - retrieval** | **-0.06 [-0.45, 0.33]** | +0.00 [-0.03, 0.04] | +0.14 [-0.07, 0.34] |
| context - frozen | +0.09 [-0.05, 0.23] | +0.02 [-0.01, 0.05] | +0.12 [0.02, 0.23] |
| combined - parametric | +0.13 [-0.26, 0.53] | -0.00 [-0.06, 0.05] | +0.07 [-0.01, 0.15] |
| existing CAM - context | +0.42 [0.03, 0.81] | +0.06 [-0.03, 0.15] | +0.36 [0.07, 0.64] |
| existing CAM: learned (full-authority) policy - its ordinary policy | **+0.55 [0.29, 0.81]** | | |

Findings [EMP-ours, research copy, controlled tasks, 5 seeds]:

1. **The CAM research copy's parametric learning is decision-useful when it is allowed to act**: +0.94 [0.57, 1.31]
   normalised return over frozen and +0.60 [0.24, 0.96] over the same architecture at its initial state (raw success
   +0.13 to +0.16, intervals touching 0). Pre-registered hypothesis part 1 holds.
2. **It is not better than a non-parametric episodic retrieval baseline** at the same budget (-0.06 [-0.45, 0.33];
   success +0.00 [-0.03, 0.04]), and combining the two adds nothing measurable (+0.13 [-0.26, 0.53]). On these tasks
   the 316 k-parameter learner has not shown any advantage that a kNN over its own experience lacks.
3. **The in-context proxy (24-decision window) barely helps** (+0.09 [-0.05, 0.23]; AUC +0.12 [0.02, 0.23]).
4. **Existing CAM's authority mechanism withholds most of the learned improvement**: its learned policy at full
   authority would score +0.55 [0.29, 0.81] above what its ordinary (betting-gated) policy delivers; alpha was 0 in
   55 % [19, 91] of decisions. Existing CAM still beats context-only (+0.42 [0.03, 0.81]), so pre-registered hypothesis
   part 2 ("cam_live does not differ from context-only") is **refuted** in this informative regime — consistent with
   A1 finding 3.
5. Normalised return is a ratio to the oracle-random gap of each seed's family; raw success differences are smaller
   and their intervals reach 0. Both are reported; conclusions 1-4 are stated for the pre-registered metric.

Not done here (Stage F items that require REHAB-B's learner): "new learner disabled / enabled". Context-only and
retrieval-only are proxies (no LLM): a kernel estimator restricted to a 24-decision window, and kNN (k = 16) over all
verified decisions in the frozen proxy feature space.

## 3. CAM-REHAB-A3 — direct functional plasticity (Part 6 item 5)

Design: three starting states per seed (3 seeds) — `aged_sparse` and `aged_informative` (final A1 states: weights,
schedule step 3,148; their AdamW moments are empty because CAM's rollback cleared them, see FAITHFULNESS.md §3) and
`fresh` (new initialisation) — adapt with CAM's faithful schedule at fixed authority to a fresh task family of a NEW
world (world_seed 1: different parent structure and mechanism library), 80 episodes, sealed evaluation every 20
episodes; plus a supervised probe: fit random-teacher targets on 512 decision inputs of that family through all
trainable parameters with CAM's recipe for 300 steps, held-out BCE on 128 inputs. The probe was rerun as v2
(registered deviation: v1 clamped probabilities and froze saturated heads); v1 numbers are superseded.
Raw: `results/cam_rehab/A/CAM-REHAB-A3/` (`summary.json`, `probe_v2/`, `fig_plasticity.png`). Aged minus fresh,
paired by seed, mean [95 % CI], n = 3:

| metric (fresh task) | aged_sparse - fresh | aged_informative - fresh |
|---|---:|---:|
| AUC of held-out normalised return (5 checkpoints) | -0.14 [-0.79, 0.51] | -0.18 [-0.59, 0.24] |
| AUC of verified-outcome AUROC | +0.01 [-0.12, 0.15] | +0.05 [-0.01, 0.12] |
| AUC of within-decision ranking (Spearman of U vs true value) | +0.04 [-0.16, 0.25] | **+0.12 [0.05, 0.18]** |
| AUC of world-model accuracy (-MSE) | +0.01 [-0.05, 0.06] | +0.03 [-0.01, 0.06] |
| probe: excess BCE over the target-entropy floor at step 0 | 9.13 (9.66 vs 0.52) | 0.19 (0.71 vs 0.52) |
| probe: excess BCE after 50 steps | +0.24 [0.05, 0.43] | -0.20 [-0.51, 0.12] |
| probe: excess BCE after 300 steps | **+0.0020 [0.0005, 0.0035]** (0.006 vs 0.004) | +0.0035 [-0.0005, 0.0074] |
| weight / activation proxies at the start | core stable rank 5.4 vs 17.2; dormant 5.0 % vs 0 % | 6.1 vs 17.2; 0.8 % vs 0 % |

Findings [EMP-ours, research scale, n = 3, low power for the decision metrics]:

1. **No measurable loss of functional plasticity after either lifetime** in fresh-task adaptation under CAM's schedule:
   no AUC difference has a CI excluding 0 except a POSITIVE one (aged_informative ranks candidate actions better,
   +0.12 [0.05, 0.18]: transfer from the earlier world). Decision-return AUCs are too noisy to conclude (CIs ±0.4-0.65; point estimates favour the fresh model, -0.14 and -0.18), and both aged models end the probe slightly above the fresh one (+0.002 to +0.0035 nats).
2. **The weight-spectrum and dormant-unit proxies did not predict functional plasticity here**: core stable rank was
   65-69 % lower and 5 % of SwiGLU units dormant (aged_sparse), yet the aged models fitted fresh targets as fast as or
   faster than fresh ones (aged models start at full learning rate, fresh ones with CAM's 8-step warm-up — a
   difference that is part of the "aged" state, not removed here).
3. **The live-like lifetime leaves a saturated value head**: aged_sparse starts the probe 9.7 nats above the floor
   (it predicts ~1e-7 for everything), removes ~70 % of that excess in 25 steps, and after 300 steps retains a small
   but consistent extra excess (+0.0020 nats [0.0005, 0.0035]). Cost of the near-zero-target lifetime = a large
   initial misfit, not a slower learner.
4. Consistent with REHAB-B (cam_rehab/B/RESULTS.md, [EMP-ours] of another team): the stable-rank decline tracks the
   number of AdamW steps, and bootstrapped per-decision steps are inefficient rather than harmful.

## 4. CAM-REHAB-A4 — which parameter groups contribute to useful learning (Part 6 item 9)

Design: condition `parametric` (fixed authority 4), one informative family per seed, 80 learning episodes, 3 seeds;
then 48 sealed held-out episodes with the learned policy + 48 prediction states. Interventions: **freeze** (group never
trained), **reset** (group restored to its initial values after training the full model), **remove** (structural
bypass: trunk -> RMS-normalised e_a + b + e_g; CandidateAttention off; core with 0 blocks; or provider removed:
world / transition / fast_prior / retention / lcl_verified incl. its U term). Live parameter counts per group:
`results/cam_rehab/A/param_map.json` (copied CAM modules instantiated at live width reproduce the audit's counts
exactly; modelled groups = 54.06 M of the 85.61 M live parameters; not modelled: LoRA + bridge 21.17 M, R_psi 0.95 M,
other heads 4.42 M, frozen sem_proj 5.01 M). Raw: `results/cam_rehab/A/CAM-REHAB-A4/`, `summary.json`.
Full model after 80 episodes: normalised return 0.53 [0.39, 0.66] (gain over its initial state +0.57 [0.14, 0.99]),
verified AUROC 0.76, within-decision Spearman 0.44 (gain +0.51 [0.20, 0.82]).

Change vs the full model (mean [95 % CI], n = 3; **bold** = CI excludes 0):

| group (live params) | freeze: Δ norm. return / Δ verified AUROC / Δ within-rank | reset after training: same three | remove: same three |
|---|---|---|---|
| trunk (4.72 M) | -0.12 [-0.28, 0.04] / **-0.09 [-0.15, -0.03]** / -0.06 | -0.12 [-0.25, 0.00] / -0.13 [-0.26, 0.01] / -0.08 | **-0.46 [-0.54, -0.37]** / -0.19 [-0.42, 0.04] / **-0.34 [-0.53, -0.16]** |
| lcl_attend (2.36 M) | -0.08 / **-0.06 [-0.09, -0.02]** / -0.02 (freeze = remove: zero-initialised output) | +0.03 / -0.01 / 0.00 | as freeze |
| lcl_verified head (0.20 M) | — | -0.21 [-0.95, 0.53] / -0.03 / -0.08 | -0.35 [-1.07, 0.37] / -0.19 [-0.65, 0.27] / -0.23 |
| lcl_value head (0.79 M) | +0.00 [-0.40, 0.40] / +0.00 / -0.10 | -0.07 / 0.00 / +0.04 | — |
| encoders (1.98 M) | -0.09 [-0.63, 0.46] / -0.05 / -0.05 | -0.05 / -0.07 / -0.09 | — |
| core_blocks (31.86 M) | -0.08 [-0.74, 0.58] / -0.02 / -0.05 | +0.06 / -0.01 / +0.01 | +0.09 [-0.23, 0.41] / -0.07 [-0.28, 0.14] / 0.00 |
| core_state (4.75 M) | +0.09 [-0.01, 0.19] / +0.01 / +0.10 | +0.05 / +0.01 / +0.02 | — |
| tokenizer (1.02 M) | -0.03 / -0.03 / -0.05 | +0.04 / 0.00 / +0.02 | — |
| feature_map (3.34 M) | -0.01 / -0.01 / -0.02 | 0 exactly (not on the decision path) | — |
| fast_prior (0.03 M) | — | 0 exactly | +0.08 [-0.06, 0.22] / -0.01 / 0.00 |
| world (1.02 M) | — | 0 exactly | -0.20 [-0.64, 0.25] / -0.04 / -0.08 (world MSE **+0.05**) |
| transition (1.98 M) | — | 0 exactly | -0.06 [-0.74, 0.62] / -0.06 / -0.10 |
| retention provider (no params) | — | — | -0.19 [-0.49, 0.12] / -0.01 / +0.07 |

Findings [EMP-ours, research scale, controlled tasks, n = 3]:

1. **Measurable contributions come from the decision path only**: the DecisionTrunk (removing it costs -0.46
   [-0.54, -0.37] return and -0.34 within-decision ranking; freezing it costs -0.09 verified AUROC) and
   CandidateAttention (freezing / removing costs -0.06 AUROC). The verified head matters on average (-0.35 return when
   removed) but with wide intervals.
2. **No detectable contribution from training the ExperientialCore (36.6 M live parameters), the tokenizer, the
   feature map, the fast prior, the world and transition heads, or the retention provider**: freezing, resetting or
   removing each leaves every decision and verified-prediction metric within CIs that include 0 (freezing the persistent
   slot machinery is even +0.09 [-0.01, 0.19]). In live-parameter terms, groups with no detectable decision
   contribution = 46.8 M of the 54.1 M modelled parameters (core blocks 31.9 M, core state 4.8 M, feature map 3.3 M,
   encoders 2.0 M, transition 2.0 M, tokenizer 1.0 M, world 1.0 M, value head 0.8 M, fast prior 0.03 M), on top of
   the 21.2 M adapters the audit found effectively untrained. "No detectable" is not "no": n = 3, intervals wide.
3. **Caveat that limits transfer to live CAM**: these controlled tasks are almost Markov in the current observation,
   so integrating history (the core's job) is rarely needed; a frozen random core suffices here. The result supports
   "the shared experiential architecture is unnecessarily complex for verified-outcome decision learning on such
   tasks" [EMP-ours] and is a hypothesis for live tasks with long histories [HYP].
4. Removing the world-model provider degrades only the world model (MSE +0.05); auxiliary world / transition / fast
   prior losses do not measurably shape decision-relevant features here.

## 5. Item 7 — prediction accuracy vs learned value calibration vs behavioural improvement

Data: 321 evaluated (condition / cell, seed, checkpoint, family) points with a learned CAM model: A1 informative (every
checkpoint x family), A2 (parametric, combined, cam_live learned policy, 5 checkpoints), A4 (all cells: init, trained,
reset). Behaviour = held-out normalised return of the policy acting on the learned values. Spearman correlations with
a cluster bootstrap over (experiment, seed) clusters (11 clusters, 2,000 resamples). `results/cam_rehab/A/item7_audit.json`,
`fig_item7.png`, script `audit_item7.py`.

| learned quantity | what it measures | Spearman with behaviour |
|---|---|---:|
| verified-outcome AUROC, pooled over decisions | prediction accuracy | **+0.57 [0.32, 0.79]** |
| verified-outcome AUROC within a decision (among the 6 candidates) | action discrimination | **+0.63 [0.45, 0.75]** |
| Spearman of U with the true candidate value, within a decision | decision-relevant ranking | **+0.57 [0.32, 0.75]** |
| regret of argmax U | decision-relevant ranking | **-0.38 [-0.59, -0.26]** |
| verified-outcome Brier / ECE | calibration of P_verified | **-0.44 [-0.62, -0.27]** / **-0.32 [-0.43, -0.18]** |
| learned value Q: ECE / Brier against the true planner value | value calibration | -0.02 [-0.30, 0.28] / -0.09 [-0.38, 0.15] |
| world-model MSE (next observation) | prediction accuracy | -0.09 [-0.38, 0.08] |
| fast Bayesian layer MSE (verified progress) | prediction accuracy | -0.08 [-0.42, 0.16] |

Findings [EMP-ours]:

1. **Behavioural improvement tracks the discrimination of verified outcomes among the candidate actions, not world-model
   accuracy, fast-layer accuracy or the calibration of the learned value Q** (Q is an n-step bootstrapped value of the
   behaviour policy; its calibration against the true value is unrelated to behaviour, rho -0.02).
2. **Good pooled prediction is not sufficient**: 30 of 321 points have pooled AUROC >= 0.65 but normalised return
   <= 0.1; 11 have pooled AUROC >= 0.65 with within-decision AUROC <= 0.55 (state-level base rates learned, actions
   not discriminated).
3. **Accurate learned values only change behaviour if they have authority**: in A2 the existing CAM's learned policy
   would have scored +0.55 [0.29, 0.81] more than the betting-gated policy it executed (§2). In the live-like regime
   (A1 sparse) authority is 0 throughout and U ~ 3e-7, so no learned quantity can influence behaviour at all.
4. CAM's own retention metric (argmax agreement) is a poor proxy for capability: in A1 it triggered refusals with
   near-tie values; REHAB-B independently found agreement drops in 20/27 attempts vs verified-capability drops in 5/27
   (cam_rehab/B/RESULTS.md).
5. Implication for CAM's metrics: the audit-style indicators (weight change, rank, world loss, held-out provider
   losses) are not evidence of useful learning; the decision-relevant test is within-decision verified-outcome
   discrimination plus a held-out behavioural test at the authority actually granted.

## 6. Limitations, deviations and what was not done

- **Scale and substrate.** 316 k trainable parameters (0.4 % of live), frozen 9B backbone replaced by a fixed random
  proxy, 13 documented simplifications (FAITHFULNESS.md); controlled tasks are nearly Markov in the current
  observation; 3-5 seeds; single team, not independently rerun. Every claim above is about the research copy.
- **Evaluator isolation.** Separate spawned learner process receiving only public events, but not the stronger
  `clr.evalx.learner_proc` isolation (scrubbed environment, uid 65534) and not `clr.evalx.sealed` salts: the
  evaluator's private streams are derived from a formula in the scripts (recorded as a deviation in every manifest).
  BENCH's E-B10 (same `clr.worlds` substrate) was not adopted: it is a supervised transition stream + continuous-action
  control (CEM) without action proposals, delayed verified outcomes or LCL-compatible objectives; a port of the
  harness transport to evalx is the natural next step.
- **Registered deviations.** A3 probe v1 -> v2 (clamp artifact); lane / CPU changes (A1-A4); the in-place edit of
  the lane script (lanes restarted; no cell ran twice — every cell has exactly one DONE.json and was claimed by lock).
- **Normalised return** divides by each family's planner-random gap (0.15-0.47 success); it amplifies noise; raw
  success / return are reported alongside in the summaries.
- **Not done:** Stage F "new learner enabled / disabled" (REHAB-B's learner); a weight-snapshot random-walk check
  across warm starts (per-run snapshots were not saved); live-scale runs; Part 6 items 1-4, 8, 10 (REHAB-B / later).

## 7. Reproduction

```
cd research/continual_learning
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CAMREHAB_CPU=<cpu>
PYTHONPATH=src:cam_rehab/common taskset -c <cpu> /workspace/venvs/clr/bin/python -m camrehab.selftest
taskset -c <cpu> /workspace/venvs/clr/bin/python cam_rehab/A/scripts/a1_lifetime.py --seeds 0,1,2 --arms sparse,informative
taskset -c <cpu> /workspace/venvs/clr/bin/python cam_rehab/A/scripts/a2_usefulness.py --seeds 0,1,2,3,4
taskset -c <cpu> /workspace/venvs/clr/bin/python cam_rehab/A/scripts/a3_plasticity.py --seeds 0,1,2
taskset -c <cpu> /workspace/venvs/clr/bin/python cam_rehab/A/scripts/a3_probe_v2.py --seeds 0,1,2
taskset -c <cpu> /workspace/venvs/clr/bin/python cam_rehab/A/scripts/a4_ablation.py --seeds 0,1,2
# (or cam_rehab/A/scripts/run_lane.sh <cpu> fwd|rev|mid|alt on several CPUs: cells are claimed by lock)
for s in param_map analyze_a1 analyze_a2 analyze_a3 analyze_a4 audit_item7 check_write_paths; do
  taskset -c <cpu> /workspace/venvs/clr/bin/python cam_rehab/A/scripts/$s.py; done
```
Wall time on one shared CPU: A1 ~6-10 min per cell (6 cells), A2 ~8 min per seed, A3 ~2.5 min per cell, A4
~1-3 min per cell (51 cells).
