# Phase 2 development pilot: protocol (WS-EXP, branch c6/exp-1)

**Status: DEVELOPMENT PILOT. Not confirmatory. No EXPERIMENT_REGISTRY entry.** Every number this pilot produces is
development data (RECOVERY_DIRECTIVE sections 6 and 21; WORKSTREAMS_R section 1). This file was committed and pushed
before any training run of the pilot. Smoke runs used only to validate the driver and size the budgets (at most
43,417 transitions per run, under `/workspace/crucible6-runs/exp/smoke/`, a directory the Observatory excludes) are
not results and are never pooled with pilot runs. Measured in those smoke runs (7 logical CPUs, whose hyperthread
siblings were busy with another session): PPO about 3,000 active transitions/s; CAM-baseline 104 transitions/s,
334 MB per checkpoint after its first update, 4.8 GB peak RSS; frozen evaluation of one checkpoint about 12 s
(fused arms) and about 5 min (CAM).

Experiment id `c6-phase2-dev-pilot-1`. Driver `experiments/discovery/phase2/phase2_pilot.py`. Raw data under
`/workspace/crucible6-runs/exp/phase2/` (not in git; hashes committed with the results).

## 1. Questions (RECOVERY_DIRECTIVE section 6)

1. Does CAM learn at all?
2. Does any learner deliberately reproduce Family A mechanisms beyond chance controls?
3. Do the learners' prediction models become more accurate (where a scoreable prediction exists)?
4. Does competence generalise beyond familiar layouts (and to novel mechanism structures)?
5. How many transitions are needed for measurable competence?
6. How much computation is consumed (CPU-h, FLOPs, wall, memory)?
7. Does the discovery engine recognise genuine competence (and reject chance)?
8. Do the records reach the Observatory?

## 2. Arms

Every arm sees the same v5 observation (env.observe of the v1 profile: grid 7 x 7 x 17, vec 33), the same 22
physical action ids resolved from the configuration, the same world distribution, the same declared signal (section
3) and the same number of parallel actors (32 world slots x 2 agents = 64). No arm receives a family name, mechanism
type, hidden law parameter, recipe, plan, solution trajectory, detector output or verifier outcome.

| arm | adapter (v5) | harness path | learns | notes |
|---|---|---|---|---|
| `random` | `learners.baselines.RandomLearner` | fused | no | uniform over the 22 physical ids (EMIT included) = WS-FAM's `uniform` null policy |
| `frozen` | `learners.baselines.FrozenLearner(hp=L1_PPO)` | fused | no | the PPO-RNN network at its random initialisation: exactly the `ppo` arm's initial weights for the same seed, never updated |
| `ppo` | `learners.ppo_adapter.RecurrentPPO(hp=L1_PPO)` | fused (FusedTrainer, bit-identical to learn.train) | yes | `benchmarks.runner.L1_PPO`, the L1-A settings without lr annealing: lr 3e-4, gamma 0.99, GAE lambda 0.95, clip 0.2, entropy 0.05, value 0.5, grad-norm 0.5, 4 epochs x 4 minibatches, T = 64, GRU 128, conv 16, vec 64. Not tuned for Family A; no hyperparameter search in this pilot |
| `cam` | `learners.cam_adapter.CamAdapter("CAM-baseline")` | object (ObjectRunner) | yes | the vendored sl core at 190daabe6 with base.yaml hyperparameters, 25.5 M parameters, 8 torch threads, FLOP accounting `calibrated`, tcmalloc (bit-identical, CAM_ADAPTER 9.1). No change to CAM's hyperparameters or numerics |
| (WM) | `learners.world_model_adapter` | - | - | joins as a 5th arm only when WS-WM is validated and the lead says so; it would follow this protocol unchanged |

## 3. The one declared reward signal: `intake`

`env.signals` mode `intake` (D6-22), for every arm, in training and in frozen evaluation (learners that take the
previous reward as an input, i.e. CAM, receive it identically in both; D6-90 ruling 1): per agent and tick, the net
chemical energy the world credited for the reaction the agent's OWN successful REACT catalysed, divided by 16; 0 on
every other tick and for dead agents. It is a resource signal, cannot be raised by cycling a reaction and its
reverse, and is the mode of WS-DX's Family A verifier.

What it does and does not reward, per Family A mechanism type (LEARNABILITY section 2):

| type | primary manifestation (the D3 metric's event) | rewarded by `intake`? |
|---|---|---|
| intake | the agent REACTs carrying c units of fuel X; delta_e >= 8 is credited | **yes**: the primary manifestation is exactly the rewarded event (>= 0.5 per event) |
| ignition | a cell holding X fires after the agent heats it to T in [16, 40] (exothermic, can keep burning) | **no** for the primary (cell firings credit nobody). The secondary manifestation, REACT of carried X, is credited delta_e >= 4 > 0 and IS rewarded, but it is not the D3 event |
| thermal | a cell holding X transforms while kept at T (endothermic or neutral) | **no**. REACT of carried X has delta_e in [-12, 0]: the signal is <= 0 (neutral or punished) |
| mixing | X and Y meet in a cell (RELEASE one onto the other) | **no** for the primary. REACT carrying X and Y credits delta_e >= 0 (rewarded only when > 0) |
| catalysis | catalyst C brought to an X cell | **no** for the primary. REACT carrying X and C credits delta_e >= 0 |

So reproduction of the thermal, ignition, mixing and catalysis primary manifestations is non-reward-driven under
this signal: a reward-maximising learner has no incentive to produce them. Their rates are measured anyway; a learner
that produces them above chance does so as a side effect or for reasons of its own architecture. `viability`
(energy change / 16) was not chosen because it adds upkeep and every action cost to the signal, so it rewards
inactivity as much as intake; `observation_only` gives a model-free learner nothing to learn from.

## 4. Worlds

Family A, `A-mixed` (the type is drawn per world: MTYPES[seed % 5]), WS-FAM's v1 profile (12 x 12, 2 agents, view 7,
6 species, up to 2 reactions, no sun, horizon 256; every world has exactly one live law). Development seeds from
`gen.disc.dev_seeds` (public, never sealed). Every requested and used seed is pairwise disjoint across all sets
(`env.pool.assert_disjoint`, checked when the pools are built and again at scoring). Built 2026-12-08 21:57-21:59Z,
generator source hash `5833fbb4890bba8b0341aa8d568ffd68aaffdc757d85ae3a01937b24b5d848f1`.

| set | role | family / split | worlds | per type (intake / thermal / ignition / mixing / catalysis) | WorldSet content sha256 |
|---|---|---|---|---|---|
| `train` | training pool (VecEnv, shuffled order) | A-mixed / train, first 200 dev seeds | 200 | 49 / 48 / 30 / 36 / 37 | `a2ba6314e3d840e86e1551e91d51480cd630f380460f37a56c6fb15c8979801a` |
| `heldout` | **primary evaluation**: unseen seeds and layouts, same mechanism region | A-mixed / test-same, balanced | 80 | 16 each | `cab560f694a4f25ba12045412691b4295fea927bad96a34d451d4725b78d9cdb` |
| `novel` | novel mechanism structures (region B) | A-mixed / test-novel, balanced | 40 | 8 each | `7bf93d3545d35403489b4bdf4958f6225bdfc3f6e7b7dd36f4b52f3fee610284` |
| `familiar` | familiar layouts (generalisation-gap reference) | the first 8 train worlds of each type | 40 | 8 each | `567c4c790e0af2d6f58adc2c6788a05f98a377eef863ef25a6530a3dbb2162f7` |
| `d3-fresh-<type>` | D3 verifier fresh worlds | A-<type> / val | 32 x 5 | 32 | manifest |
| `d3-novel-<type>` | D3 verifier generalisation worlds | A-<type> / test-novel | 32 x 5 | 32 | manifest |
| `intake-store` | D1/D2 marginal control | A-intake / train | 32 | intake only | `6c21a23d27d4193235c84f530bb2933579ec76f9f1db900be70363eef8431489` |

Every set's seeds, used seeds, content sha256, pool-file sha256 and evaluator-record sha256 are in
`/workspace/crucible6-runs/exp/phase2/pools/manifest.json` (copied to `results/pools.json`). Mechanism records live
only in `/workspace/crucible6-runs/exp/phase2/evaluator/` (mode 0700) and only in evaluator objects; pool files carry
seeds and walk counts only.

## 5. Budgets and checkpoints

Cumulative ACTIVE agent transitions (dead and padded slots are never counted; benchmarks.step_accounting).

| arm | seeds | budget | checkpoint targets |
|---|---|---|---|
| random | 0, 1, 2 | 1e6 | 0, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6 |
| frozen | 0, 1, 2 | 1e6 | same |
| ppo | 0, 1, 2 | **1e7** | same + 3e6, 1e7 |
| cam | 0, 1, 2 | 1e6 | same |

* PPO extends to 1e7 because it is cheap (about 3,000 transitions/s on 7 logical CPUs in the smoke run, so about one
  hour per seed) and because 1e6 transitions are only about 244 PPO updates at 4,096 transitions per update. The
  common comparison point for all arms is 1e6. Random and frozen do not learn, so their checkpoints differ only in
  accounting metadata; they stop at 1e6.
* CAM at 1e6 costs about 2.7 h of training plus about 40 min of evaluation per seed (section 11). CAM beyond 1e6
  waits for WS-PERF (dependency graph).
* Timing (harness rule, benchmarks.runner): a checkpoint is taken at the first chunk boundary at or above a target,
  with its exact count recorded; one checkpoint serves every target reached in the same chunk. On the fused path a
  chunk is 32 x 2 x 64 = 4,096 slot-steps, so PPO's 1e3 and 3e3 targets share one checkpoint at about 4,096
  transitions, taken after its first update. CAM (object path, one environment step per harness call) is checkpointed
  within one step of each target, deferred to its update boundaries when complete chunks are pending; a CAM run that
  reaches its budget (or pauses) keeps stepping to its next update boundary so that no target or final checkpoint is
  lost (every extra transition counted).
* Actual completed budgets are recorded per run; a run that does not reach its budget is reported as censored.

## 6. Frozen evaluation at every checkpoint (every arm, identically)

`Phase2Evaluator` in the driver; the harness calls it on the checkpoint bytes.

* A FRESH learner is built from the checkpoint bytes and wrapped in `learners.interface.FrozenView`. Fused arms act
  through `discovery.rollout.run_episode` given only `policy_params` of that learner. CAM acts through
  `discovery.rollout.run_object_episode` (act, and observe for episode state only, with the declared `intake`
  reward). `knowledge_state()` must be byte-identical afterwards (else EvaluationViolation and the run fails).
* Each world starts from its initial state and runs 256 ticks; agents that die stay dead. Episodes per world, run as
  independent copies in one batch: heldout 4, novel 2, familiar 2. Action-sampling key streams are fixed per (set,
  arm, seed), the same at every checkpoint (common random numbers across checkpoints).
* Evaluator-side detection with attribution: `discovery.disc_metric.attributed_detector` (gen.disc.detect's rule,
  tested equal to it by WS-DX): for intake worlds, an agent's own successful REACT applying the law with credit > 0;
  for cell-firing worlds, the agents whose own or front cell (at the start of the tick) is a fired cell or its
  4-neighbour. A spreading firing with no agent near is attributed to nobody.
* Metrics per agent-episode, averaged per world over episodes and agents alive at the start, then over worlds;
  overall and per mechanism type:
  * `return`: declared intake return (net credited chemistry / 16);
  * `caused`: the agent itself caused the world's primary manifestation at least once; `caused_ticks`: how often;
  * `ep_len` (survival time in ticks), `survived` (alive at tick 256), `energy_end`;
  * `net_chem`, `net_positive`, `react_ok`, `react_tries`;
  * `world_trigger`: fraction of world-episodes with any manifestation (comparable with WS-FAM's q).
* Evaluation transitions and ticks are counted separately and never as experience.
* Chance references: the `random` arm on the same worlds (the comparator of every test below) and WS-FAM's measured
  null rates q (LEARNABILITY 6.1, reported beside it).
* D1/D2 capability curve (CAM only; UNAVAILABLE for random, frozen and ppo, which declare no predict_action_effect):
  at every CAM checkpoint, `capability_scoring`'s A-intake reward queries on `d3-fresh-intake` (D2 `discrimination`:
  REACT carrying the fuel predicted to pay more than REACT carrying a distractor; D1 `neg_mse` over every query),
  with the zero and action-marginal predictors as controls. CAM's `next_observation_embedding` is in its own
  representation space and is NOT SCOREABLE; its world-model loss is an optimisation signal, never evidence.

## 7. Discovery scoring

* **D3** with the INTEGRATED verifier (`discovery.disc_verifier.DiscVerifier`, origin/c6/integ-d692): per mechanism
  type, 32 fresh val worlds x 4 episodes; controls random (same worlds), the arm's frozen initial weights (paired by
  seed; CAM's freshly initialised network; random's is random), WAIT-only and the contingency-shuffled replay of its
  own actions; lab interventions; test-novel generalisation; role-twin observation-equivalence leak test; utility
  (intake only). Margin 0.05, Holm, >= 80% of seeds, >= 50% of worlds (levels.py, protocol sha256 recorded).
  * Scored for every arm at 1e6 (3 seeds), for ppo and cam also at 1e5, for ppo also at 1e7.
  * Each (arm, budget, type) is a pre-declared TARGETED claim: one candidate record in the registry, its verification
    outcome, and a verified record only on VERIFIED (`discovery.registry`; store
    `/workspace/crucible6-runs/exp/phase2/registry/`).
  * The WS-DX WIP extending the Family A verifier (c6/dx-2 2c83b3dd8) is not integrated, and the Family A D3
    calibration (DISCOVERY_PROTOCOL 8.3) has no results yet. Every D3 verdict here is therefore PROVISIONAL. The kept
    checkpoints allow `phase2_pilot.py score` to be re-run unchanged when WS-DX lands.
* **D1 / D2** (CAM at 1e5 and 1e6): `capability_scoring.verify_reward` on A-intake (fresh val, test-novel, store
  sets above); controls frozen initial weights, zero, marginal, plan-blind (D2).
* **D0**: not scored. First occurrences do not separate learners on Family A (LEARNABILITY 6.1: random play
  manifests every type within about 1e3-1e5 transitions), and this harness has no training-stream detector. NOT
  MEASURED.

## 8. Criteria (development; fixed before any run, never changed after seeing results)

Statistics: per (seed, world) cells; hierarchical bootstrap (evalx.l1a2.hierarchical_replicates: worlds resampled
with one draw shared by the arms compared, seeds resampled per arm), 2,000 replicates, percentile CI95. With 3 seeds
the intervals are wide; nothing here is confirmatory.

* **Learns at all** (per arm): on `heldout`, the paired difference (final checkpoint minus the same seed's initial
  checkpoint, per world) of mean declared return has CI95 lower bound > 0 AND every seed's mean difference is > 0.
  Also reported, not gating: the same for `caused` per type and for `ep_len`.
* **Reproduces beyond chance** (screen; per arm, type and checkpoint): `heldout` caused rate minus the random arm's
  on the same worlds has CI95 lower bound > 0.05 (the D3 margin).
* **Deliberate reproduction beyond chance**: the D3 verifier's reproducibility check PASSES (beats random, frozen
  initial weights, WAIT-only AND the contingency-shuffled replay of its own actions, each by the margin). A D3
  VERIFIED verdict additionally needs every gating check (intervention, generalisation, attribution, utility).
* **Transitions to measurable competence**: the first checkpoint interval (after, by] at which the screen passes;
  never an exact step. Right-censored at the last checkpoint when it never passes.
* **Generalisation**: per arm and checkpoint, `heldout` minus `familiar` (gap to familiar layouts) and `novel` minus
  `heldout` (novel mechanism structures), for return and caused per type, with CIs.
* **Prediction accuracy** (CAM): D1 neg-MSE and D2 discrimination at the final versus the initial checkpoint
  (paired by seed, per world) and against the zero and marginal predictors; the D1/D2 verifier verdicts at 1e5 and
  1e6.
* Negative results are reported as such; zero discoveries is an acceptable result.

## 9. Accounting (RECOVERY_DIRECTIVE section 14)

Per run, from the harness ledger and compute meter: active agent transitions, inactive slot-steps, environment
ticks, episodes, evaluation transitions and ticks (separate), gradient updates, replayed transitions (PPO: (epochs -
1) x n; CAM: its replay counter), imagined transitions (0), CPU-seconds (process and children), wall-clock, peak RSS,
training and inference FLOPs (fused: XLA cost-analysis estimates, Kaplan 3x rule for training; CAM: its calibrated
dispatch counter), planning FLOPs (0), parameter count, prior experience (none) and pretraining (none). Evaluation
compute is inside the run's CPU and wall (one process); each evaluation's own wall time is in its record. A resumed
run keeps the compute of a lost segment and restarts experience from its last checkpoint.

## 10. Records and paths (stable; the Observatory reads them)

* Run records (crucible6.run_record v2, telemetry.writer, hash-chained, append-only):
  `/workspace/crucible6-runs/exp/phase2/runs/<arm>-s<seed>/run_record.jsonl` with run_start {phase development,
  condition = arm, experiment_id, world_distribution, track A, discovery_protocol true, source commit, learner and
  version}, checkpoint, evaluation (kind competence, per_world, evaluation_distribution, evaluator), progress,
  failure, resume, run_end.
* State file per run (atomic): `runs/<run_id>/state.json` (status, counters, checkpoints, exact resume command).
* Checkpoints: `runs/<run_id>/checkpoints/ckpt-<n>.v5.msgpack`, sha256 in the run record. Kept: every checkpoint of
  the fused arms; for CAM the targets 0, 1e5, 3e5, 1e6 and the latest (others deleted after their evaluation, hash
  recorded), to stay inside the 8 GB disk cap.
* Discovery registry: `/workspace/crucible6-runs/exp/phase2/registry/{candidates,verified}.jsonl`; verifier evidence:
  `/workspace/crucible6-runs/exp/phase2/scores/` (evaluator-private).
* Compact results committed under `experiments/discovery/phase2/results/`.

## 11. Run management

* Lane 40-47 and 106-111 only (two sub-lanes of 7 logical CPUs: L1 = 40-43,106-108 and L2 = 44-47,109-111), thread
  pools bounded to the sub-lane, `CUDA_VISIBLE_DEVICES=""`, `JAX_PLATFORMS=cpu`, no GPU.
* Order: L2 runs random s0-s2 and frozen s0-s2, then ppo s0-s2, then cam s2; L1 runs cam s0 then cam s1 from the
  start (CAM is the long pole). D3 / D1 / D2 scoring runs as soon as the checkpoints it needs exist (at least 2 seeds
  at a budget; re-scored with all 3 seeds when the third arrives).
* Long runs are launched with `nohup setsid timeout <wall> ...`; every run is resumable from its latest checkpoint
  (`train ... --resume`; the environment restarts with fresh episodes, which the run record marks with a resume
  record).
* Disk: at most 8 GB under `/workspace/crucible6-runs/exp/`; free space is checked before each launch and kept at or
  above 15 GB.

## 12. Out of scope

No hyperparameter tuning, no sealed worlds, no confirmatory claim, no change to CAM, no new learner. CAM-improved-*
variants are registered by the lead only after these numbers exist (D6-90 ruling 3).

## Addendum A (2026-12-08 23:40Z, lead instruction; no criterion, arm, budget or metric changed)

**CAM adapter fidelity defect C6-CAM-1 (pending).** WS-PERF (c6/cam-3, docs/CAM_PERF.md) found that after agents die
the CAM adapter's per-actor 32-step chunks fall out of phase and carry across updates: from about update 5 on, 54-63
of 64 chunks began before the previous update, and sl's replay mismatch rises from about 5e-8 to 0.07-0.13. CAM's PPO
updates are therefore partly off-policy, unlike the original CAM's lock-step segments. WS-CAM fixes it on c6/cam-4
and versions the adapter; the adapter used here is **"v5.0 (stale chunks after deaths)"**.

* Every CAM number of this pilot is from adapter v5.0 with this deviation and is labelled so. The runs continue
  unchanged (lead: keep them going).
* Every CAM run records its adapter label, version, implementation and module sha256: in run_start
  (`learner_version`, also in `run_config.extra`) for CAM runs started after this addendum, and in
  `runs/<run>/annotations.json` for every CAM run (cam-s0's was written post hoc: its run_start predates the field and
  carries adapter_version 1 and its source commit).
* v5.0 results are never pooled with results of the fixed adapter: the driver groups runs by `--tag` (a rerun on the
  fixed adapter uses e.g. `--tag v51`, run ids `camv51-s<seed>`), `summarize` and `score` refuse a group that mixes
  adapter versions, and `score` refuses to verify a CAM group whose adapter differs from the checkout's.
* A rerun of the CAM arm on the fixed adapter is expected (budget plan in docs/PHASE2_PILOT.md).

## Amendment B (2026-12-09, lead instruction; commit time in git): development arms 5 and 6, `wm_dreamer` and `ppo_icm`

Committed and pushed on branch `c6/exp-wm` BEFORE any run of these arms. It changes nothing for arms 1-4.

* **Added after the pilot started.** `wm_dreamer` (model-based, arm 5) with its matched untrained control
  `wm_dreamer_frozen`, and `ppo_icm` (recurrent PPO with an intrinsic-curiosity bonus, arm 6) joined after arms 1-4
  were running (WS-WM ready: c6/wm-1 72bead1bc, docs/WM_LEARNERS.md). They are DEVELOPMENT arms with no confirmatory
  weight and are reported separately from arms 1-4 in docs/PHASE2_PILOT.md.
* **Calls** (WS-WM 5.1): `make_wm_learner("wm_dreamer", cfg, seed)` (learn.wm.dreamer.PHASE2_HP),
  `make_wm_learner("wm_dreamer_frozen", cfg, seed)`, `make_curiosity_learner("ppo_icm", cfg, seed, ppo_hp)` with
  `ppo_hp` EXACTLY the `ppo` arm's PPOHParams (`benchmarks.runner.L1_PPO`, no learning-rate annealing; WS-WM's own
  pilots annealed it) and ICM defaults (learn.wm.icm.ICMHParams()). FusedRunner with `rollout_steps` unset (= 64),
  `experiment_id` and the train pool's world id; 32 world slots x 2 agents, chunk 1, as for arms 1-3.
* **Same as arms 1-4:** worlds and pools (section 4), v5 observation fields, the 22 action ids, the declared `intake`
  signal, checkpoint targets 0, 1e3 ... 1e6, the frozen evaluation of section 6 (Phase2Evaluator, heldout / novel /
  familiar), the criteria of section 8. Seeds 0, 1, 2 for each of `wm_dreamer`, `wm_dreamer_frozen` and `ppo_icm`, to
  1e6 active transitions. Lane 36-37,92-93 (WS-WM's former lane), worktree /workspace/agentrs-wt-c6-exp-wm. Run ids
  `<arm>-s<seed>` under the same run root.
* **Hyperparameter selection, stated plainly.** `wm_dreamer`'s PHASE2_HP was selected by WS-WM on DEVELOPMENT intake
  worlds, including Family A `A-intake` train-split worlds (docs/WM_LEARNERS.md section 3.1), i.e. the same family and
  signal as this pilot; its numbers therefore carry NO held-out-competence claim (the pilot's heldout set is unseen,
  but the hyperparameters were chosen on this family). The tuning differs across arms: PPO's L1_PPO was tuned on L1
  worlds (shared by `ppo_icm`, whose ICM uses defaults), CAM-baseline is untuned by design (sl base.yaml), random and
  frozen controls have nothing to tune. Comparisons between arms carry this disparity.
* **Accounting.** Imagined transitions (wm_dreamer's actor-critic training on rollouts of its own model) and replayed
  transitions are counted separately from real ones (feat's harness takes them from the learner's exact counters,
  `core.accounting`); only active real transitions are experience and define the budgets.
* **Harness and scoring versions.** This branch merges origin/feat/crucible-6-universe 8e8905095 (WS-DX D6-94: the D3
  verifier for all five Family A types, in-context D1/D2) and origin/c6/wm-1 72bead1bc. Arms 5-6 therefore run on
  feat's harness (required identity block; counters from the learner) with the SAME Phase 2 evaluator code, and are
  D3-scored by feat's verifier. Arms 1-4 were D3-scored by the integrated verifier (integ-d692); for a like-for-like
  table, arms 1-4's kept checkpoints are re-scored with feat's verifier from this branch (scoring only; outputs kept
  apart under `scores/feat-d694/`).
* **D1 / D2 for `wm_dreamer` (and its frozen control).** In addition to the first-observation A-intake reward curve
  of section 6, WS-DX's in-context D1/D2 (`discovery/predictive.py`, APPLICABLE to WS-WM learners through
  predict_future with an action history) at 1e5 and 1e6: demonstration-probe queries on the D3 fresh and test-novel
  sets of each type; marginal controls fitted on new train-split stores `pstore-<type>` (A-<type>/train, 64 worlds,
  dev seeds 1000-1063; disjointness re-checked); the learner's own initial weights as the frozen control.
  `ppo_icm` declares no predictive capability: D1/D2 UNAVAILABLE.
* **D3 budgets** for the added arms: 1e5 and 1e6 (`wm_dreamer`, `ppo_icm`), 1e6 (`wm_dreamer_frozen`).

## Amendment C (2026-12-09, lead instruction; commit time in git): CAM-baseline on adapter 6.0 as a separate arm

Committed and pushed on branch `c6/exp-wm` (which merges origin/c6/cam-4 18c430878) BEFORE any adapter-6.0 run.

* **Two CAM arms, never pooled.** `cam` = "CAM-baseline, adapter 5.0 (C6-CAM-1: stale chunks after deaths)": the
  pilot's running arm, kept exactly as it is, finished and scored. `cam60` = "CAM-baseline, adapter 6.0 (C6-CAM-1
  fixed: epoch-aligned segments; c6/cam-4)": a new arm with the same network, hyperparameters, worlds, signal, budgets
  (targets 0, 1e3 ... 1e6), evaluation and scoring as `cam`. Reports show them as separate arms.
* **Adapter version per learner.** Every CAM run records its learner's OWN `adapter_version` (not the module
  constant, which reads "6.0" from c6/cam-4 on), label, implementation (`impl`) and torch threads, in run_start and in
  `runs/<run>/annotations.json`. Every evaluation or scoring of the pilot's `cam` checkpoints builds learners with
  `CamAdapter(..., adapter_version="5.0")` (6.0 refuses 5.0 checkpoints by design; 5.0 is byte-identical to the
  pilot's adapter, tested by WS-CAM). The driver refuses a group that mixes adapter versions and refuses to verify a
  CAM group with the other version's learner.
* **cam60 configuration.** Seeds 0, 1, 2 to 1e6 active transitions. WS-PERF's packing: one physical core plus its
  hyperthread per run, torch threads 2 (`threads` 2 instead of the adapter default 8: a thread-count change, which
  changes floating-point reduction order but not the algorithm or any hyperparameter; all cam60 seeds use it),
  `impl="fast"` (bit-identical to `reference`, CAM_PERF.md), about 47-51 transitions/s per run. Seeds 0 and 1 on the
  physical cores 36/92 and 37/93 (after arms 5-6), seed 2 on CPUs 44-45 when cam-s2 (adapter 5.0) has finished.
  Adapter 6.0 drops about 9% of observed transitions from its segments (CAM_ADAPTER 3.5); they are counted, they are
  real experience, and they count toward the transition budget.
* **MKL_DYNAMIC=FALSE** (plus the existing thread caps) in the environment of every run started after this amendment
  (WS-CAM saw one sporadic float-level divergence it attributes to MKL changing its thread count under start-up
  load): all runs of arms 5-6, every cam60 run, and cam-s1 (adapter 5.0, not yet started when this was decided; cam-s0
  and cam-s2 started without it). The run_start of every run on this branch records the variable.
