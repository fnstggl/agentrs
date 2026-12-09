# CAM architectural variants: CAM-ensdis-1 (WS-CAMV, recovery round R1)

**Status: DESIGN (committed before any code or run), then DEVELOPMENT PILOT. Nothing here is registered or
confirmatory.** CAM-improved variants are registered only after CAM-baseline has Phase 2 numbers (D6-90 ruling 3);
implementation and development pilots may proceed now (D6-101 ruling 5). No number in this file is evidence of
discovery or of intelligence.

* Governing text: RECOVERY_DIRECTIVE section 5 (a change to the algorithm is a separate registered variant) and
  section 11 (active experimentation: select actions that distinguish competing predictions and reduce meaningful
  uncertainty; avoid objectives that merely reward novelty, prediction noise or uncontrollable randomness; compare
  active information-seeking with passive collection and curiosity baselines); D6-101 rulings 1, 3, 4, 5; D6-90
  ruling 3; D6-95 / D6-96 (adapter 6.0, C6-CAM-1).
* Why: docs/DIAGNOSIS_PHASE2.md (H1: the declared `intake` signal rewards none of the thermal, ignition, mixing and
  catalysis D3 events, and punishes or competes with some; H2: PPO memorises start-pose routes on intake) and
  docs/CAM_AUDIT.md (CAM-baseline has a 3-member world-model ensemble used only as an auxiliary loss; its disagreement
  is computed nowhere at decision time; there is no intrinsic reward, planner or causal predictor).
* Branch `c6/camv-1` (from origin/feat/crucible-6-universe 2ec9be891). Lane 32-33, 38-39, 88-89, 94-95 (four
  physical cores). Run root `/workspace/crucible6-runs/camv/` (3 GB cap).

## 1. The variant

**Name and version: `CAM-ensdis-1`** ("CAM with an experimentation drive from its own ensemble disagreement",
version 1). `CAM-baseline` stays exactly as it is: the vendored sl core at 190daabe6 (VENDOR.json unchanged) and the
default `CamAdapter` are not edited. The variant is a subclass in a new file (`learners/cam_variants.py`); its
checkpoints carry their own variant name and configuration, so a CAM-baseline learner refuses them and the reverse,
and results of the two are never pooled.

### 1.1 The intrinsic signal

CAM's world model (vendored `model.py`, `SLCore.wm`) is an ensemble of E = 3 independently initialised MLPs
`f_k(h, read, a) -> R^192` (640 -> 384 -> GELU -> 192), each predicting the embedding of the NEXT observation from the
belief `h` (GRU, 384), the episodic-memory read (128) and the action's label embedding `a` (128). All three are
trained on every real non-terminal transition by CAM's own PPO (`learner.py:121-127`, MSE to the detached next
embedding, coefficient 0.5). The embedding is the output of CAM's perception, which ends in a LayerNorm.

At every training decision t, for every actor, after CAM's unchanged decision procedure has sampled its action a_t:

1. **Action-conditioned disagreement.** For every candidate action c of the actor's action space (the 22 physical
   ids of the v1 profile; the same label embeddings CAM's pointer head scores), with the decision's belief state:

       d_t(c) = (1 / 192) * sum_j Var_k[ f_k(h_t, read_t, emb(c))_j ]     (unbiased variance over the 3 members)

   This is the same quantity `predict_action_effect` already reports as `ensemble_disagreement`
   (CAM_ADAPTER section 4).
2. **Controllable part (action-marginal subtracted).**

       u_t = d_t(a_t) - (1 / |C|) * sum_{c in C} d_t(c)

   i.e. how much MORE uncertain the ensemble is about the consequence of the action the agent chose than about the
   consequence of an average action it could have taken in the same belief state.
3. **Normalisation.** `r_int_t = clip(u_t / sigma_t, -5, 5)`, where `sigma_t = sqrt(mean of u^2 over every training
   decision so far, this step's included)` (a cumulative, not exponential, root mean square; float64 running sums,
   updated only from active training transitions, never in evaluation mode; part of the checkpoint and of
   knowledge_state()).
4. **Combination with the declared reward.** Only the reward that PPO's GAE and value targets see changes:

       r_PPO_t = r_declared_t + beta * r_int_t,   beta = 0.05, constant (no schedule)

   Everything that is an INPUT to CAM stays the declared reward: the belief's previous-reward input and the memory
   write (`r_feat`), and the world model's reward-head target. The replay therefore reproduces the collection-time
   computation exactly, as in CAM-baseline (sl's `mismatch` statistic), and the agent's observation stream is the
   same as CAM-baseline's.

Implementation of the extra forward pass: the first layer of each member is linear, so
`W1 [h; read; a] + b = W1_hr [h; read] + b + W1_a a`; the belief part is computed once per actor and the action part
once per candidate, then the GELU and the second layer run on the |C| x n combinations. The chosen action's d_t(a_t)
is read from the same tensor (consistent with the marginal; it differs from `SLCore.wm`'s fused call only in
floating-point summation order). No random number is drawn, no state is written: CAM's actions, RNG stream and every
other quantity of the decision are those of CAM-baseline.

### 1.2 Why disagreement, and why the action-marginal is subtracted (epistemic, controllable uncertainty)

* **Ensemble disagreement targets epistemic, not aleatoric, uncertainty.** Each member is trained by MSE on the same
  real transitions, so in regions with data every member converges toward the conditional mean of the next
  embedding. Irreducible randomness in the outcome raises every member's ERROR but not their DISAGREEMENT, which goes
  to zero as data accumulate (Pathak et al. 2019, "Self-supervised exploration via disagreement"; Sekar et al. 2020,
  Plan2Explore). Disagreement stays high where the model has seen little: rare (state, action) pairs. A prediction-
  error bonus (ICM, the `ppo_icm` arm) rewards irreducible noise forever; disagreement does not.
* **Decay with visitation is built in.** The members are trained on every transition the agent makes, so the
  disagreement of a (state, action) region falls as the agent visits it. The cumulative (not windowed) normaliser
  keeps part of that absolute decay in the reward: when the model has resolved most of what the agent does, r_int
  shrinks relative to its history rather than being re-inflated to unit scale.
* **Subtracting the action-marginal removes uncontrollable uncertainty.** Any uncertainty that does not depend on the
  agent's own action (the other agent's moves, spontaneous world dynamics, uncertainty that comes from the belief
  state itself, e.g. right after a reset or near death) is shared by all candidate actions and cancels in u_t. What
  remains is uncertainty the agent can SELECT by choosing an action: uncertainty about the consequence of its own
  intervention. This is the "select actions that distinguish competing predictions" clause of RECOVERY_DIRECTIVE
  section 11 in its minimal form: the ensemble members are the competing predictions, and the drive selects the
  action on whose consequence they differ most.
* **The uniform (not policy-weighted) marginal keeps the drive state-seeking.** Under a uniform marginal the expected
  intrinsic reward of a state under the current policy is positive exactly where the policy can pick actions whose
  consequences are more uncertain than average; the value function then carries the agent toward such states
  (for example, facing matter it has not yet heated or reacted). A policy-weighted marginal would make every state's
  expected intrinsic reward zero.
* **Known limitations (stated, not fixed in version 1).** The members share their input representation and their
  minibatches (sl trains them identically except for initialisation), so their disagreement is correlated and may
  under-estimate epistemic uncertainty. The target (CAM's perception embedding) moves as the representation learns,
  which itself creates transient disagreement. An action with a genuinely random consequence still attracts the
  agent until the members have converged on its mean. Terminal transitions carry no next-embedding target (sl's
  `valid` mask), so the ensemble is never trained on "this step ends the episode"; that uncertainty is common to all
  actions near death and is removed by the marginal only to the extent that it is action-independent.

### 1.3 Fixed before any pilot (never tuned on results)

| quantity | value | why this value |
|---|---|---|
| beta | 0.05 | a competent intake policy earns a declared return of about 6 per agent-episode (DIAGNOSIS 4.7d: 6.3-6.7). With |r_int| about 1 and about 135 decisions per episode, an agent that always picks the most uncertain action would collect an intrinsic return of order 0.5 x 135 x 0.05, about 3: the same order as, and below, competent intake. A single rewarded REACT (>= 0.5) outweighs 10 maximal intrinsic steps, so the drive cannot buy more than intake pays |
| normaliser | cumulative RMS of u over all training decisions | scale-free start; keeps the natural decay of epistemic uncertainty (1.2) |
| clip | [-5, 5] after normalisation | bounds rare outliers |
| marginal | uniform over every valid candidate action of the decision | 1.2 |
| schedule / annealing | none (constant beta) | the disagreement's own decay is the annealing; no extra knob |
| what the reward is added to | GAE rewards and value targets only | 1.1 step 4 |

### 1.4 What is unchanged

* The network: `SLCore` with base.yaml's model section, every parameter and its initialisation (25,521,102 trainable
  parameters, the same RNG stream). No head, no parameter and no loss term is added.
* The backbone: none (Track A, trained from scratch).
* The learner: sl's `PPO` (exact segment replay, GAE lambda 0.95, clip 0.2, value clip 0.2, entropy 0.01, value 0.5,
  world-model loss 0.5, 2 epochs, minibatches of 32 rows, target KL 0.05, Adam 3e-4, grad clip 1.0), one value head.
  The variant wraps sl's `PPO` in a subclass that hands GAE the combined reward and hands the replay the declared one;
  the vendored method bodies run unchanged.
* The adapter: 6.0 collection (epoch-aligned 32-step chunks of active transitions, dropped open chunks counted,
  CAM_ADAPTER 3.5c), the observation and action codecs, one-episode trials, declared reward as the only reward input,
  the reward contract, frozen evaluation (FrozenView; evaluation mode never computes or normalises the signal unless
  a diagnostic flag is set by an evaluator-side probe, and never changes knowledge_state()).
* Hyperparameters: none changed. Packing for the pilot (torch threads 2, one physical core + hyperthread per run) is
  the WS-PERF / WS-EXP cam60 configuration, used identically for the CAM-baseline arm.

### 1.5 Compute accounting

* Extra work per decision: E members x (n x 512 x 384 + |C| x 128 x 384 + n x |C| x (384 + 384 x 192)) multiply-adds
  for n actors and |C| candidates: about 11 MFLOP per decision at |C| = 22, about 6 % of CAM's 0.19 GFLOP acting
  cost per decision (estimate; measured numbers in section 4). It runs inside `act()` under the adapter's dispatch-mode FLOP counter, so it is counted in
  `inference_flops` like every other acting FLOP. No extra training FLOPs (no new loss), no imagined or replayed
  transitions, no planning FLOPs.
* Every update's metrics report the intrinsic statistics (section 3.3), so the drive's activity is visible in each
  run record.

### 1.6 Scope of version 1

* Single-slot discrete action spaces (<= 24 ids, no parallel symbol channel), which covers every Family A world.
  For sl's sequential slot grammars the action-marginal over complete actions is not defined in version 1:
  `initialize` raises `UnsupportedLayout`.
* Adapter 6.0 only (5.0 is kept only to reproduce the Phase 2 pilot).

## 2. Hypothesis and falsification (development pilot)

**H-ENSDIS-1.** CAM-baseline has no reason to produce the four mechanism types the declared signal does not reward
(H1). An experimentation drive from CAM's own controllable ensemble disagreement (a) concentrates CAM's experimental
actions on mechanism-relevant interactions with reactive matter, and thereby (b) raises the rate at which CAM itself
causes the thermal, ignition, mixing and catalysis primary manifestations above CAM-baseline's, (c) on worlds it has
not trained on and from start cells it has not trained from, (d) without lowering intake below CAM-baseline by more
than the D3 margin.

Pre-declared readings (development; 2 learner seeds per arm, so only large effects can be read):

| prediction | measured as | supports H | falsifies H (development reading) |
|---|---|---|---|
| P1 mechanism | in training on A2-mixed worlds, between 1e5 and 1e6 transitions: share of positive intrinsic reward falling on mechanism-relevant decisions divided by their share of decisions (lift); "mechanism-relevant" = APPLY_HEAT or GRASP with a reactant of the world's law in the front cell, REACT or RELEASE with a reactant carried (evaluator-side context; section 3.4) | lift > 1 with the bootstrap CI excluding 1 in both seeds | lift <= 1 (CI including or below 1): the disagreement does not target mechanism interactions, so the drive cannot explain any behavioural gain |
| P2 behaviour | at 1e6, held-out A2 worlds: CAM-ensdis caused rate minus CAM-baseline's per type (hierarchical bootstrap, worlds shared, seeds per arm) | CI lower bound > 0 for at least one of thermal, ignition, mixing, catalysis | CI upper bound < 0.05 (the D3 margin) for all four |
| P3 no intake cost | the same for intake | CI lower bound > -0.05 | CI upper bound < -0.05 |
| P4 not memorised | P2's differences on familiar~moved and familiar worlds beside held-out (D6-101 ruling 3) | gains on held-out and moved, not only familiar | gains only on familiar layouts |
| D3 | WS-DX's integrated D3 verifier per type at the final checkpoint (2 seeds = the verifier's minimum) | a VERIFIED non-intake type would be the first discriminating result (DIAGNOSIS O1) | reported as measured; REJECTED is a valid result |

Comparators: CAM-baseline on adapter 6.0 (passive collection: the same learner without the drive) and `ppo_icm`
(the curiosity baseline: recurrent PPO with an ICM prediction-error bonus, WS-WM, exactly as WS-EXP's amendment B
arm). A gain of CAM-ensdis over CAM-baseline that ppo_icm also shows over random would say "any intrinsic bonus";
a gain ppo_icm does not show would favour the controllable-disagreement design. Reward-only failures on the four
non-intake types are "objective-limited" (D6-101 ruling 1); every result is reported per type.

## 3. Development pilot protocol (fixed before any pilot run)

Experiment id `c6-camv-dev-pilot-1`, DEVELOPMENT. Driver `experiments/camv/camv_pilot.py`.

### 3.1 Arms (same worlds, observation, actions and declared signal)

| arm | learner | path | notes |
|---|---|---|---|
| `camed` | `CamEnsDisAdapter` (CAM-ensdis-1, adapter 6.0, impl fast, threads 2) | ObjectRunner | this variant |
| `cam60` | `CamAdapter("CAM-baseline", adapter_version="6.0")`, impl fast, threads 2 | ObjectRunner | passive-collection control; identical to WS-EXP's cam60 configuration |
| `ppo_icm` | `make_curiosity_learner("ppo_icm", cfg, seed, L1_PPO)`, ICM defaults | FusedRunner | curiosity control, exactly WS-EXP amendment B |

* Signal: `intake` (env.signals; D6-22), training and frozen evaluation.
* 32 world slots x 2 agents = 64 actors; v1 observation (grid 7 x 7 x 17, vec 33), 22 physical action ids.
* MKL_DYNAMIC=FALSE, tcmalloc preloaded for CAM, `CUDA_VISIBLE_DEVICES=""`, `JAX_PLATFORMS=cpu`, every process under
  taskset on one physical core + its hyperthread (32/88, 33/89, 38/94, 39/95).

### 3.2 Worlds

* **A2-mixed (primary; Family A v2, calibrated, LEARNABILITY 6.4).** New development pools under the run root:
  `train` = the first 200 dev seeds of A2-mixed / train; `heldout` = A2-mixed / test-same, 16 per type (80);
  `familiar` = the first 8 train worlds of each type (40, a subset of train); `familiar~moved` = the familiar worlds
  with both agents moved to other free reachable cells with new headings (`disc_variants.agent_redraw_reachable`,
  evaluator-side, deterministic RNG). Every requested and used seed is checked pairwise disjoint across sets
  (`env.pool.assert_disjoint`) and against the D3 world blocks.
* **A v1 A-mixed (continuity with the Phase 2 pilot).** WS-EXP's pools, READ-ONLY, verified against WS-EXP's
  manifest (sha256): `train` (200), `heldout` (80), `familiar` (40), plus `familiar~moved` built here. The A v1
  comparators are WS-EXP's own runs, read-only: `cam60` (CAM-baseline adapter 6.0, its seeds as they finish) and
  `ppo_icm` (3 seeds at 1e6); only `camed` is trained here on A v1.
* D3 worlds: WS-DX's per-type development blocks (`discovery.scoring.HeldOut`, val / test-novel / train-store) at a
  start index past every pool used here, A2-<type> for A2, A-<type> for A v1; the training seeds are passed as
  `exclude_seeds` (refused on overlap).

### 3.3 Budgets, seeds, checkpoints, records

* Seeds 0 and 1 per arm and family (`camed` and `cam60` on A2; `camed` on A v1; `ppo_icm` on A2).
* Budget 1e6 active transitions (dead and padded slots never counted). Log-spaced checkpoint targets
  0, 1e4, 3e4, 1e5, 3e5, 1e6 (CAM checkpoints only at update boundaries, as in WS-EXP's pilot).
* Frozen evaluation at every checkpoint, in process (a fresh learner from the checkpoint bytes under FrozenView;
  knowledge_state() checked unchanged): `heldout` (80 worlds x 2 episodes), `familiar` (40 x 2), `familiar~moved`
  (40 x 2); 256 ticks, both agents acting, no respawn, attributed detector (`disc_metric.attributed_detector`); per
  world mean over episodes and agents alive at the start; return, caused, caused_ticks, ep_len, survived, energy at
  the end, react tries / successes, world trigger rate; overall and per type.
* Disk (3 GB cap; a CAM checkpoint is about 0.33 GB): evaluated checkpoints are deleted after their evaluation with
  sha256 recorded, except the latest (resume) and the final one (D3).
* Run records: `crucible6.run_record` v2 (telemetry.writer) per run, state file with the exact resume command.

### 3.4 Intrinsic-signal concentration (the mechanism P1 needs)

* Learner side (the variant's own numbers, in every update's metrics): mean d, mean u, sigma, mean and mean absolute
  r_int, and per physical action id the count and mean r_int of the segment's decisions.
* Evaluator side, during training (`VecEnv(..., step_observer=...)`, record in info["ev"] only, outside
  LEARNER_BATCH_KEYS; the learner's r_int is read from the learner after each step; nothing flows back): per active
  actor-step the action, whether it succeeded, the world's mechanism type, and the context: reactant of the world's
  live law in the front cell, reactant carried, any matter in the front cell, and whether the agent caused the
  primary manifestation (attributed detector).
* Report per window (1e4-1e5, 1e5-3e5, 3e5-1e6) and type: the share of positive intrinsic reward and the share of
  decisions in each (action group x context) cell; the lift of the mechanism-relevant cells (P1); mean r_int on
  relevant vs other decisions; and the same action-group shares for CAM-baseline (its behaviour without the drive).

### 3.5 Scoring and statistics

* Per (arm, family, split, type): mean over seeds and worlds; arm differences with the hierarchical bootstrap
  (`evalx.l1a2.hierarchical_replicates`: worlds resampled with one draw shared by the arms, seeds resampled per arm),
  2,000 replicates, percentile CI95.
* D3 with WS-DX's integrated scoring (`discovery.scoring.score_checkpoints`, protocol levels.VERIFIER, CAM on the
  object path with its learner's own adapter version) at the final checkpoint for `camed` and `cam60` on A2 (and on
  A v1 where both arms have 2 seeds at 1e6); `ppo_icm` likewise.
* Development only: no confirmatory claim, no change of any criterion after seeing results, censored runs reported.

## 4. Results

Development data. Negative results are reported as such. Nothing here is registered or confirmatory.

### 4.1 Software verification (implementation; not evidence about learning)

* **CAM-baseline untouched.** No vendored file, VENDOR.json or `cam_adapter.py` is edited; `sl_import.load()`
  verifies every vendored sha256; `CamAdapter("CAM-baseline")` still builds sl's own `PPO` class; training
  CAM-baseline before and after constructing and training a CAM-ensdis-1 learner in the same process gives identical
  actions, parameters and Adam state (`test_vendor_and_cam_baseline_are_untouched`). An AST check refuses any
  assignment to an attribute of the adapter or vendored modules in `cam_variants.py`.
* **Drive off = CAM-baseline, bit for bit.** With `intrinsic={"coef": 0}` the signal is still computed and reported,
  and over 96 steps with scripted deaths (adapter 6.0 drops) every action, every update's statistics (pg, vf, ent, wm,
  kl, clipfrac, mismatch, adv_std, ret_mean, rows, discarded transitions), every parameter digest and every Adam-state
  digest equal CAM-baseline's; the experience records are equal on all of CAM's keys. The same holds with the
  combined-reward plumbing forced on at coefficient 0 (the PPO subclass swaps rewards for GAE and replay), so the
  plumbing itself is exact (`test_drive_off_is_bit_identical_to_cam_baseline[off, off-through-r_ppo-path]`).
* **Drive on.** Actions are identical to CAM-baseline's up to the first update (the drive acts only through PPO's
  reward); parameters differ from the first update on; sl's replay `mismatch` stays below 1e-6 at every update
  (exact replay, because the replay sees the declared reward the belief saw); the normaliser counts exactly the active
  training decisions.
* **Signal as specified.** The split-layer disagreement equals `SLCore.wm` evaluated per candidate (rtol 1e-4);
  u = d(chosen) - mean over candidates exactly; sigma is the cumulative RMS over active decisions; r_int is clipped
  and zero for inactive actors. With every member's action columns zeroed (predictions independent of the action),
  u = 0 for every actor although the disagreement itself is positive: action-independent uncertainty earns nothing.
* **Phase-1 acceptance** (tests/test_v5_conformance.py style): learner inputs and actions identical with the
  evaluator stream on and off; every action valid; ObjectRunner training updates parameters; save -> load -> save
  byte-identical (also mid-segment, into a learner of another seed) and identical acting after restore; FrozenEvaluator
  and FrozenView evaluation leave knowledge_state() (normaliser included) unchanged; the frozen control
  (learning False) never changes parameters, Adam state or the normaliser; exact accounting: observed = learned +
  dropped + open + complete-not-yet-learned; the extra forward pass is counted in inference_flops. CAM-baseline
  refuses CAM-ensdis-1 checkpoints and vice versa (and different coefficients refuse each other).
* **Pilot driver.** The evaluator-side concentration observer leaves learning byte-identical (checkpoint bytes with
  and without it) and its join with the learner's own r_int is checked at every step (same active mask, same actions;
  a mismatch would stop the run) (`tests/test_camv_pilot.py`).
* **In the pilot itself:** the frozen evaluations of `camed` and `cam60` at checkpoint 0 (same seed, so the same
  initial network) are identical world for world on all three sets for both seeds: evaluation of the variant acts
  exactly as CAM-baseline at equal weights.

Tests run (taskset on the lane, `-p no:cacheprovider`): `tests/test_cam_variants.py` 13 passed;
`tests/test_camv_pilot.py` 2 passed; `tests/test_discovery_isolation.py`, `tests/test_evalx_l2_isolation.py`,
`tests/test_cam_adapter_vendor.py` 18 passed. No existing source file was modified, so no other module imports
changed code.
