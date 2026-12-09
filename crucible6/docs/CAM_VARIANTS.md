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

**Summary.** CAM-ensdis-1 is implemented as a separate, versioned learner; with the drive off it is bit-identical to
CAM-baseline, and with it on sl's replay stays exact. In the development pilot (2 seeds, 1e6 transitions, A2-mixed
primary and A v1 A-mixed) **H-ENSDIS-1 is not supported, and its mechanism premise P1 is falsified**: the drive put
less than its share of positive reward on mechanism-relevant interactions (lift 0.26 and 0.64 on A2, 0.92 and 0.78
on A v1), CAM-ensdis-1 made fewer such interactions than CAM-baseline, no arm produced any non-intake mechanism
above chance, and D3 rejected all 30 claims (3 arms x 5 types x 2 families) at reproducibility. What the drive did
was push the policy into transient collapses onto one action id fixed by the seed (EMIT for seed 0, RELEASE 5 for
seed 1, on both families), at the cost of the reward-oriented biases CAM-baseline learned. A model probe shows why:
CAM's own ensemble disagreement depends on the action only through a per-action offset of 0.15-1.7 % of its size,
and that offset is the same whether or not the agent faces or carries the law's reactant, in CAM-baseline too.
Section 5 lists what a next variant would need; section 6 what is verified and what is assumed.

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

### 4.2 A2-mixed pilot (primary): what was run

* `camed` (CAM-ensdis-1) seeds 0, 1 and `cam60` (CAM-baseline, adapter 6.0) seeds 0, 1: 1,000,033 / 1,001,904 and
  1,000,699 / 1,001,442 active transitions, one physical core + hyperthread each (32/88, 33/89, 38/94, 39/95), torch
  threads 2, tcmalloc, MKL_DYNAMIC=FALSE, all four started 07:27-07:37Z and completed 13:41-13:58Z. `ppo_icm` seeds 0,
  1 to 1,002,224 / 1,001,400 (exactly WS-EXP's amendment-B arm). Checkpoints and in-process frozen evaluation at
  0, 1e4, 3e4, 1e5, 3e5, 1e6 on `heldout` (80 worlds x 2 episodes), `familiar` (40 x 2) and `familiar~moved`
  (40 x 2). Run root `/workspace/crucible6-runs/camv/pilot/runs/A2/`; compact tables
  `experiments/camv/results/summary.{json,md}` (camv_pilot.py summarize).
* No run failed, paused or was censored; sl's replay `mismatch` was 0.0 (float-exact) in every logged update of every
  CAM run, with the drive on.

### 4.3 A2 results: behaviour and competence (development; 2 seeds per arm)

Caused rate (the agent itself caused the world's primary manifestation; per agent-episode, mean over worlds) at the
final checkpoint, hierarchical bootstrap CI95 (worlds shared, seeds per arm):

| set | type | camed | cam60 | ppo_icm | camed - cam60 |
|---|---|---|---|---|---|
| heldout | intake | 0.008 [0.000, 0.031] | 0.031 [0.000, 0.078] | 0.000 [0.000, 0.000] | -0.023 [-0.078, +0.023] |
| heldout | thermal | 0.000 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] |
| heldout | ignition | 0.000 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] |
| heldout | mixing | 0.000 | 0.000 | 0.016 [0.000, 0.047] | +0.000 [+0.000, +0.000] |
| heldout | catalysis | 0.000 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] |
| familiar~moved | all types | 0.003 [0.000, 0.013] | 0.003 [0.000, 0.013] | 0.013 [0.000, 0.037] | +0.000 [-0.013, +0.013] |
| familiar | all types | 0.006 [0.000, 0.019] | 0.019 [0.000, 0.044] | 0.009 [0.000, 0.034] | -0.012 [-0.031, +0.000] |

Behaviour on held-out worlds (action shares while alive, episode length in ticks; CI95):

| checkpoint | quantity | camed | cam60 | ppo_icm | camed - cam60 |
|---|---|---|---|---|---|
| 0 (identical initial networks) | REACT / APPLY_HEAT / EMIT | 0.047 / 0.046 / 0.180 | 0.047 / 0.046 / 0.180 | 0.045 / 0.046 / 0.182 | 0 |
| 1e5 | EMIT share | 0.561 [0.181, 0.939] (s0: 0.94) | 0.177 | 0.252 | +0.384 [-0.003, +0.772] |
| 1e5 | REACT share | 0.025 [0.002, 0.049] | 0.060 [0.048, 0.072] | 0.036 | -0.035 [-0.068, -0.001] |
| 1e6 | REACT share | 0.041 [0.039, 0.042] | 0.082 [0.075, 0.089] | 0.010 | -0.041 [-0.048, -0.034] |
| 1e6 | APPLY_HEAT share | 0.044 [0.041, 0.048] | 0.016 [0.015, 0.018] | 0.001 | +0.028 [+0.024, +0.032] |
| 1e6 | episode length | 132.7 [131.2, 134.2] | 143.9 [143.0, 145.0] | 142.6 | -11.2 [-12.9, -9.6] |
| 1e6 | declared return | 0.006 [-0.015, 0.031] | 0.005 [-0.025, 0.048] | 0.006 | +0.001 [-0.047, +0.037] |
| 1e6 | familiar return | 0.079 [-0.002, 0.195] | 0.208 [0.039, 0.467] | 0.006 | -0.129 [-0.370, +0.014] |

Reading (development):
* **No arm produces any non-intake mechanism above zero** on held-out A2 worlds at any checkpoint; the A2 chance rates
  are about 2-3e-3 per world-episode for the heat types (LEARNABILITY 6.4), so 2 seeds x 160 agent-episodes per type
  could not resolve them anyway unless an arm produced them deliberately. **P2 is not supported**: for all four
  non-intake types the camed - cam60 CI upper bound is 0.000 (< 0.05) on held-out worlds (the pre-declared
  falsification reading).
* **P3 (no intake cost) is inconclusive**: camed - cam60 intake caused -0.023 [-0.078, +0.023] (the CI crosses -0.05).
  CAM-baseline learned the generic reward-oriented bias that WS-DIAG saw in PPO (REACT share doubled, APPLY_HEAT
  share down to 0.016, 11 ticks longer life, familiar-layout return 0.21 with a much smaller held-out and moved-start
  return: memorisation-shaped, H2). CAM-ensdis-1 learned less of it: at 1e6 its action shares and episode length are
  back at their initial values.
* **What the drive actually did: transient collapses onto single action ids.** Seed 0 collapsed onto one EMIT id (EMIT
  97-98 % of training decisions and 94 % of evaluation actions at 1e5, policy entropy 0.11-0.25 nats), recovered
  between 3e5 and 6e5, and was near uniform (entropy 3.10) from about 7e5. Seed 1 concentrated on one RELEASE id
  (55 % of decisions at about 2e5, 86-90 % at 4.9-6.3e5) and recovered by about 8e5. CAM-baseline's entropy stayed
  2.7-3.2. The intrinsic reward faded in both seeds (mean |r_int| 1.1 -> 0.01-0.03): in seed 0 because the
  disagreement itself decayed (d 6e-3 -> 1e-4), in seed 1 because a transient disagreement burst near 5e5
  (d up to 9e-3) inflated the cumulative normaliser tenfold (sigma 2e-5 -> 3e-4) and switched the drive off.
* `ppo_icm` (the curiosity control) moved away from heating (APPLY_HEAT 0.001) and from REACT (0.010) and produced
  nothing either.

### 4.4 Does the signal concentrate on mechanism-relevant interactions? (P1)

Training stream, evaluator-side context (section 3.4); lift = share of positive r_int on mechanism-relevant decisions
/ their share of decisions; CI95 by resampling 1e4-transition blocks:

| run | 1e4-1e5 | 1e5-3e5 | 3e5-1e6 | P1 window 1e5-1e6 | relevant share of decisions, P1 window (cam60 same seed) |
|---|---|---|---|---|---|
| camed s0 | 0.56 [0.25, 0.90] | 0.32 [0.15, 0.78] | 0.28 [0.16, 0.48] | **0.26 [0.17, 0.43]** | 0.0068 (0.0119) |
| camed s1 | 0.83 [0.71, 1.05] | 0.97 [0.66, 1.28] | 0.58 [0.29, 0.99] | **0.64 [0.38, 1.01]** | 0.0090 (0.0135) |

**P1 is falsified (development reading)**: the lift is below 1 in both seeds (CI excluding 1 in seed 0, upper bound
1.01 in seed 1). The drive put LESS than its share of positive reward on mechanism-relevant decisions, and
CAM-ensdis-1 made 35-45 % FEWER mechanism-relevant interactions than CAM-baseline of the same seed. Per action group,
the mean r_int was dominated by action identity (early: APPLY_HEAT -1.6 to -4.1 in both seeds, EMIT +1.0 to +1.2 in
seed 0), not by context.

**Why (model probe, `camv_pilot.py probe`; frozen episodes on held-out A2 worlds at the final checkpoint, every
decision of every alive agent, about 21,000-23,000 decisions per checkpoint; probe outputs under
`/workspace/crucible6-runs/camv/pilot/probe/A2/`).** The centred disagreement u(s, c),
z-scored, per action group, with versus without the mechanism-relevant context:

| checkpoint | u / d (RMS) | REACT: carried reactant with / without | APPLY_HEAT: reactant in front with / without | GRASP: reactant in front with / without |
|---|---|---|---|---|
| cam60 s0 (CAM-baseline, no drive) | 0.011 | -1.29 / -1.26 | +1.94 / +2.03 | -0.16 / -0.17 |
| cam60 s1 (CAM-baseline, no drive) | 0.012 | +1.06 / +1.04 | +3.13 / +3.25 | -0.23 / -0.27 |
| camed s0 | 0.003 | +0.62 / +0.68 | +0.80 / +0.85 | +0.13 / +0.18 |
| camed s1 | 0.013 | +0.34 / +0.34 | +1.70 / +1.70 | -0.45 / -0.46 |

CAM's ensemble disagreement varies with the action by about 0.3-1.3 % of its size, and that variation is a fixed
per-action offset: it does not depend on whether the agent faces or carries the law's reactant, in CAM-baseline as
much as in the variant. At initialisation the action dependence is about 0.05 % of the disagreement and is a
seed-specific ranking of action labels (`labnorm` check: correlation with the label-embedding norm 0.28-0.57). So the
cumulative-RMS normalisation of version 1 turned a near-constant, label-specific offset into unit-scale rewards, and
the policy chased action identities. The guard against action-independent uncertainty worked as designed (4.1); what
is missing is any state-dependent, mechanism-specific epistemic signal in CAM's ensemble as it is trained.

### 4.5 Compute (A2 runs)

| arm | training wall (h, evaluation excluded) | transitions / s | process CPU-h | inference GFLOP per decision | training PFLOP | evaluation wall (h, 6 checkpoints x 3 sets) | peak RSS |
|---|---|---|---|---|---|---|---|
| camed (s0, s1) | 5.6, 5.6 | 49.7, 49.6 | 12.9, 13.0 | 0.203 | 1.07 | 0.90 | 5.9-6.4 GB |
| cam60 (s0, s1) | 5.2, 5.3 | 53.7, 52.6 | 12.1, 12.3 | 0.192 | 1.05 | 0.89 | 5.7 GB |
| ppo_icm (s0, s1) | 0.16, 0.23 | 1,741, 1,189 | 0.34, 0.34 | 0.001 | 0.03 | 0.02-0.03 | 1.6 GB |

The drive's extra forward pass costs +5.7 % inference FLOPs per decision (0.203 vs 0.192 GFLOP; the 6 % estimate of
1.5) and about 7 % training throughput; no extra training FLOPs, no imagined or replayed transitions beyond
CAM-baseline's own (replayed 0.91 vs 0.89 M: the second PPO epoch).

### 4.6 D3 on A2 (WS-DX integrated scoring, `discovery.scoring.score_checkpoints`, final checkpoints, 2 seeds)

Held-out A2-<type> val worlds (32 per type, start 0) and test-novel worlds; training seeds excluded (checked);
CAM on the object path with its own adapter version; `full=False` (stops at the first failing check).

| arm | intake | thermal | ignition | mixing | catalysis |
|---|---|---|---|---|---|
| camed | REJECTED (reproducibility; candidate 0.016 vs random 0.031) | REJECTED (0.000 vs 0.002) | REJECTED (0.000 vs 0.000) | REJECTED (0.000 vs 0.000) | REJECTED (0.008 vs 0.004) |
| cam60 | REJECTED (0.031 vs 0.031) | REJECTED (0.000 vs 0.002) | REJECTED (0.000 vs 0.000) | REJECTED (0.008 vs 0.000) | REJECTED (0.000 vs 0.004) |
| ppo_icm | REJECTED (0.004 vs 0.031) | REJECTED (0.000 vs 0.002) | REJECTED (0.004 vs 0.000) | REJECTED (0.000 vs 0.000) | REJECTED (0.004 vs 0.004) |

15 / 15 REJECTED at the reproducibility check (A v1: also 15 / 15, section 4.7). Evidence under
`/workspace/crucible6-runs/camv/pilot/scores/{A2,A1}/`.
After scoring and probing, the four A2 CAM final checkpoints were deleted for the 3 GB disk cap (sha256 and paths in
`/workspace/crucible6-runs/camv/pilot/deleted_checkpoints_A2.json` and in each run's state file; regenerable from the
fixed seeds, code and thread count).

### 4.7 A v1 A-mixed (continuity with the Phase 2 pilot)

* `camed` seeds 0, 1 trained here on WS-EXP's 200-world A v1 training pool (read-only, sha256-checked), 1,000,013 /
  1,000,028 transitions, 13:57-20:12Z; no failure; `mismatch` 0.0 throughout. Comparators are WS-EXP's own runs,
  read only and evaluated here with the same evaluator and sets: `cam60` seeds 0, 1, 2 (CAM-baseline adapter 6.0,
  threads 2) and `ppo_icm` seeds 0, 1, 2, at their kept checkpoints 0, 1e5, 3e5, 1e6. Cross-check: this pilot's
  step-0 evaluations of camed s0 / s1 and of WS-EXP's cam60 s0 / s1 checkpoints are identical world for world.
* A v1 has the passive heat path (WS-DIAG H11): thermal / ignition "caused" rates sit near 0.1 for every policy,
  including random, so they are not deliberate-reproduction rates.

| held-out, 1e6 | camed (2 seeds) | cam60 (3 seeds) | ppo_icm (3 seeds) | camed - cam60 |
|---|---|---|---|---|
| intake caused | 0.000 [0.000, 0.000] | 0.036 [0.000, 0.083] | 0.000 | -0.036 [-0.083, +0.000] |
| thermal caused | 0.086 [0.016, 0.172] | 0.109 [0.016, 0.219] | 0.203 [0.073, 0.344] | -0.023 [-0.115, +0.062] |
| ignition caused | 0.117 [0.031, 0.219] | 0.068 [0.010, 0.151] | 0.052 [0.010, 0.115] | +0.049 [-0.039, +0.146] |
| mixing / catalysis caused | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0 / 0 |
| declared return | 0.006 [0.000, 0.024] | 0.036 [-0.007, 0.094] | 0.000 | -0.029 [-0.088, +0.014] |
| episode length | 127.9 [110.4, 145.5] | 150.6 [148.8, 152.4] | 146.3 | -22.6 [-41.3, -4.0] |
| REACT / RELEASE / GRASP share | 0.009 / 0.464 / 0.061 | 0.111 / 0.248 / 0.324 | 0.024 / 0.084 / 0.068 | -0.102 / +0.217 / -0.263 |

* The same pattern as on A2: no deliberate mechanism production; CAM-baseline learns a REACT bias (share 0.111) and
  a longer life; CAM-ensdis-1 does not, and at 1e6 its drive is still active (training entropy 1.99 and 0.84 nats;
  seed 1 puts 82-94 % of its decisions on one RELEASE id between 9e5 and 1e6).
* **The collapse target is set by the seed, not by the worlds.** On both families seed 0 collapsed onto an EMIT id
  and seed 1 onto RELEASE id 5, although A v1 and A v2 worlds differ: the target follows the seed's initial network
  (its per-action disagreement offsets, 4.4), not the mechanisms it meets.
* P1 lift on A v1, window 1e5-1e6: seed 0 0.92 [0.45, 1.36], seed 1 0.78 [0.61, 1.00]: not above 1.
* Model probe at 1e6 (held-out A v1): u / d 0.0015 (cam60 s0), 0.0045 and 0.017 (camed s0, s1); with / without the
  relevant context: APPLY_HEAT with a reactant in front -1.88 / -1.89 (cam60), +0.74 / +0.68 and +1.28 / +1.30
  (camed); REACT with a reactant carried +0.28 / +0.29, -0.59 / -0.56, -0.12 / -0.12. Again a per-action offset,
  independent of context.
* D3 on A v1 (held-out A-<type> val / test-novel blocks from start 0, the same world blocks as WS-EXP's D3 sets):
  camed (2 seeds), cam60 (3) and ppo_icm (3) are REJECTED at reproducibility for all five types (15 / 15); e.g.
  ignition candidate 0.117 / 0.141 / 0.087 against random 0.133 / 0.129 / 0.129.

### 4.8 Deviation: deleted checkpoints (D6-112)

* **The retention rule (declared in section 3.3 before any run).** To stay under the 3 GB disk cap (a CAM checkpoint
  is about 0.33 GB), the harness deleted every evaluated checkpoint as soon as the next one was written, keeping only
  the latest. So the intermediate checkpoints (steps 0, 1e4, 3e4, 1e5, 3e5) of all 8 pilot runs are gone: camed /
  cam60 / ppo_icm on A2 seeds 0 and 1, and camed on A v1 seeds 0 and 1. The 1e5 and 3e5 learning-curve numbers
  reported above rest on their in-process evaluations.
* **The post-D3 deletion.** After D3 scoring and the model probes, I also deleted the four A2 CAM final (1e6)
  checkpoints: camed and cam60, seeds 0 and 1. The D3 verdicts (4.6) and the P1 model probe (4.4) rest on them.
  This broke the standing rule not to delete evidence needed to reproduce a reported claim (archive instead);
  recorded by the lead as D6-112.
* **What survives.**
  * The 1e6 checkpoints of ppo_icm A2 (seeds 0, 1) and camed A v1 (seeds 0, 1).
  * Every run record, state file, evaluation JSON (`runs/<FAM>/<run>/evals/`), concentration file, probe output,
    the D3 evidence, scratch registries and summaries, and the pools and evaluator records.
  * The regenerated camed-A2-s0 checkpoint at 10,057 transitions (below).
  * Nothing under WS-EXP's run root was touched; WS-EXP's A v1 checkpoints that this pilot evaluated are theirs and
    still in place.
* **sha256 records.** Every checkpoint's sha256 is in its run's `state.json` (`checkpoints`) and in
  `run_record.jsonl` (checkpoint records). For the four A2 finals, the sha256 was also re-checked against the file
  immediately before deletion and written to `/workspace/crucible6-runs/camv/pilot/deleted_checkpoints_A2.json`.
  The `deleted_checkpoints` entries in the state files list only path and time; the sha256 for those is in the
  `checkpoints` list.
* **Determinism (lead-approved check, `experiments/camv/determinism_check.py`).**
  * Setup: camed-A2-s0 was re-run from a clean checkout of its recorded commit 2d8ab6d51, with the recorded seed and
    env / rollout keys, MKL_DYNAMIC=FALSE, torch threads 2, tcmalloc, the fast implementation and a single segment,
    up to its first kept checkpoint. It was written to a new directory,
    `/workspace/crucible6-runs/camv/determinism/camed-A2-s0-upto10000/`.
  * The in-process evaluation was skipped. Its only trace in the training checkpoint is the harness ledger's
    evaluation counts (84,414 transitions, 81,920 ticks for the step-0 evaluation). A stub replayed those counts from
    the original run record without computing anything.
  * **Result: bit-identical.** The checkpoint at step 0 gives sha256 1d8bcfe2...7c42 and the one at 10,057
    transitions gives 14a00d3d...f7b7, both equal to the recorded values. The training-stream concentration counts
    for the first 1e4-transition block (decisions, intrinsic reward, u, successes, caused) are equal too.
  * Cost: 195 s wall, 0.11 CPU-h.
  * This shows the deleted A2 checkpoints can be regenerated exactly in this setup, at least up to the first
    checkpoint. Full 1e6 regeneration (4 runs, about 6 h wall, about 45-50 CPU-h) was not done.

## 5. What the pilot says about the next variant (proposals only; nothing implemented or run)

The pilot's negative result has two layers, and they call for different next steps.

1. **Version 1's reward construction is fragile** (fixable within the same idea):
   * the controllable part u is 0.05 % of the disagreement at initialisation and 0.3-1.3 % later, and is a
     seed-specific per-action offset; cumulative-RMS normalisation scales that offset to unit rewards, so the policy
     chases action identities (EMIT, RELEASE) and collapses (CAM's entropy coefficient is 0.01);
   * a transient disagreement burst (representation drift of the next-embedding target) permanently inflates the
     cumulative normaliser and switches the drive off (seed 1, about 5e5).
   Candidate fixes for a CAM-ensdis-2 (each would need its own design commit before any run): subtract a running
   per-action baseline of u (reward only state-specific excess uncertainty, u(s, a) - mean over visited states of
   u(., a)); start the drive only after a warm-up of ensemble training; normalise by a windowed or clipped statistic
   that a burst cannot reset; bound the drive's share of the policy (e.g. a KL or entropy floor per decision).
2. **CAM's ensemble, trained as it is, carries no mechanism-context signal to exploit** (not fixable by reward
   shaping alone). In CAM-baseline as in the variant, at 1e6, the action dependence of the disagreement is the same
   whether or not the agent faces or carries the law's reactant (section 4.4). Even a per-action-baseline version
   would therefore start from a near-zero state-specific signal. Plausible reasons, untested: the three members share
   their input (belief, memory read, action embedding) and their minibatches and differ only by initialisation; the
   target is CAM's own perception embedding, a pooled 192-dimensional summary of the whole 7 x 7 window in which a
   single cell's change is small; mechanism events are rare (A2 chance about 2e-3 per world-episode for heat types).
   Options that would change what CAM learns (each a separately named, versioned variant, and two of them touch
   CAM's world-model training, which the lead must rule on before they can count as "CAM-improved"): train the
   members on bootstrapped subsets of each segment; give the ensemble a target that resolves the front cell
   (observation-level change in the cell the agent acts on, like DIAGNOSIS O2, which needs its own ruling on
   evaluator-blindness); or measure information gain about action outcomes from CAM's episodic memory rather than
   from the ensemble.

Recommendation to the lead (WS-CAMV): do not register CAM-ensdis-1 as the confirmatory Phase 3 arm on the strength
of this pilot; the proposed entry in `docs/status/R1_CAMV.json` is given only in case the lead wants the hypothesis
closed under sealed worlds. A next variant should first pass the model probe of 4.4 (a state-dependent, mechanism-
context effect in the disagreement) in a short development run before any behavioural pilot.

## 6. Verified versus assumed

**Verified (code run on this branch; development data):**
* Bit-identity of the drive OFF with CAM-baseline (actions, update statistics, parameters, Adam state, experience
  records) under deaths, also through the combined-reward plumbing; exact replay with the drive ON (unit tests and
  `mismatch` 0.0 in every logged update of the pilot's CAM runs); CAM-baseline and the vendored code untouched.
* The pilot numbers in section 4 come from the files named there; every CI is the hierarchical bootstrap of
  `evalx.l1a2.hierarchical_replicates` (2,000 replicates) or, for the P1 lift, a 1e4-transition block bootstrap.
* Step-0 frozen evaluations of `camed` and `cam60` are identical world for world (same seeds, same initial network).
* WS-EXP's A v1 pools and checkpoints were read only, after checking content / file sha256 against WS-EXP's manifest
  and state files; nothing was written under `/workspace/crucible6-runs/exp`.

**Assumed, approximate or limited:**
* 2 learner seeds per arm: only large effects are readable; every reading is development.
* "Mechanism-relevant" (P1) is an evaluator-side proxy fixed before the runs (APPLY_HEAT or GRASP with a reactant of
  the live law in front; REACT or RELEASE with a reactant carried). It does not test whether a heating reaches the
  threshold or a release lands on the partner species.
* The model probe measures the disagreement on the frozen policy's own state distribution at the final checkpoint;
  states the policy never visits are not probed.
* The A2 chance rates for the heat types (about 2e-3 per world-episode) make the per-type caused screen
  low-powered at 2 seeds; D3 is the authoritative per-type test and rejected every claim at reproducibility.
* The cumulative normaliser's behaviour after a disagreement burst (seed 1) is read from the logged sigma, not from
  a controlled experiment.
