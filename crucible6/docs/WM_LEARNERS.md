# WS-WM learners: audit, fixes, competence (R1, 2026-12-08)

Scope: the model-based and curiosity learners of WS-WM (`src/crucible6/learn/wm/*`,
`src/crucible6/learners/{world_model_adapter,curiosity_adapter}.py`) recovered on `c6/wm-1` (head c0138fd20, merged
into `c6/integ-d692`), validated and finished for the Phase 2 comparison (RECOVERY_DIRECTIVE 4 "WS-WM", 11, 14;
INTERFACE_CONTRACTS_v5; DISCOVERY_DIRECTIVE Part III).

Everything measured here is DEVELOPMENT data (learnability-ladder level-0 training pool, never sealed, one learner seed
per arm, not registered). A passing test is software evidence only.

## Summary

* **Audit.** `wm_dreamer` is genuinely model-based (recurrent latent dynamics trained on replayed real transitions;
  actor and critic trained only on imagined rollouts of that model; imagined, replayed and real transitions are
  separate exact counters). `wm_mpc` plans with CEM over the same learned model. `ppo_icm` is a real ICM learner.
  `ppo_rnd` is the existing PPO + RND under a numerics-preserving accounting wrapper. None is PPO renamed.
* **Fixed** (section 1.5): evaluation-mode violations, the fused harness's PPO-only accounting, missing scoreable
  prediction keys for WS-DX, oversized checkpoints, lost lifetime-experience meta, no frozen control, two-call
  construction. After merging c6/li-1 (60268de42) the adapters keep WS-LI's evaluation / seed / knowledge-state
  semantics.
* **Competence** (development, one seed per arm; section 3): with the R2 configuration (`PHASE2_HP`) wm_dreamer learns
  Family A intake about as fast as recurrent PPO (5.1 vs 5.9 credited energy per episode at 2M real transitions;
  random 1.1). It does not learn L0 intake within 2.5M (PPO 15-22, PPO + ICM 12-14). The c0138fd20 defaults learned
  neither. Diagnosis (section 2): rare rewards were invisible to the reward head at replay ratio 1; on L0 the reward
  sign is per-world hidden chemistry that a model would have to identify within the episode.
* **Cost** (section 4): wm_dreamer (PHASE2_HP) 2,783 real transitions/s (22,685 imagined/s) on 2 physical cores,
  99 CPU-s per 1e5 real, about 6 min and 0.28 CPU-h per 1e6 real, which is about the cost of recurrent PPO (88 CPU-s
  per 1e5 real). ppo_icm 120 CPU-s per 1e5 real. wm_mpc costs 4x more.
* **Readiness** (section 5): `ppo_icm` ready; `wm_dreamer` (PHASE2_HP, with its frozen control) software-ready,
  competent on A-intake only. Exact factory calls are in 5.1.


## 1. Audit (code read line by line, tests run, behaviour measured)

### 1.1 `wm_dreamer` (`learn.wm.dreamer.DreamerLite`): genuinely model-based

| question | finding | where |
|---|---|---|
| learned recurrent latent dynamics? | yes: RSSM after DreamerV3 at CPU scale: GRU deterministic state h (128), 8 x 8 categorical stochastic state z (1% unimix), prior p(z\|h), posterior q(z\|h, e); encoder 2 x conv3x3 + MLP; decoders for the egocentric grid and the internal vector; reward (two-hot symlog) and continuation heads | `learn/wm/model.py`, `_wm_loss` |
| trained on real transitions? | yes: only on sequences replayed from a ring buffer of the learner's own last 8 real rollouts (the batch FusedTrainer / the object path hands to `update`; valid-masked) | `_rb_insert`, `_rb_sample`, `_wm_loss` |
| policy / value trained on imagined rollouts of that model? | yes, exclusively: `imag_starts` posterior states of the replayed batch are rolled `horizon` steps through the prior with the actor; lambda-returns from the model's predicted rewards and continuations and a slow critic; actor = REINFORCE + entropy with return normalisation, critic = two-hot regression. No real reward or real transition reaches the actor-critic loss; there is no PPO surrogate | `_imagine`, `lambda_returns`, `_ac_loss` |
| imagined transitions counted separately? | yes: exact int counters (two int32 words) in the learner state: real (`agent_environment_transitions`), consumed, replayed (re-presentations beyond a stored sequence's first use, tracked per sequence), imagined (`train_steps x imag_starts x horizon` per update), planning model steps / value evaluations; imagined and replayed are never added to real | `learn/wm/common.py`, `_update_ex` |
| inputs | the learner batch keys grid, vec, first, action, reward, done, valid, init_hidden only (traced); no evaluator-side import | `tests/test_wm_dreamer.py` |
| "PPO renamed"? | no | |

### 1.2 `wm_mpc` (`DreamerMPC`)

Learns exactly as `wm_dreamer`; acts by a cross-entropy-method planner over its OWN learned model (actor-guided first
iteration, refitted per-step categorical distributions, predicted discounted reward + critic bootstrap). Planner model
steps and value evaluations are counted (planning FLOPs), separately from training and from real experience. No
simulator access: the planner only calls `_model_step` on the learner's latent state.

### 1.3 `ppo_icm` (`learn.wm.icm.PPOICM`): a real intrinsic-curiosity learner

Recurrent PPO (the PPO-RNN network with two value heads) plus an ICM (Pathak et al. 2017): feature encoder phi trained
ONLY by the inverse-dynamics loss (tested: zero gradient from the forward loss), forward model in phi space, intrinsic
reward = forward prediction error of the learner's own consecutive observations and its own action, 0 across episode
boundaries and for dead slots, normalised by a running std of the discounted intrinsic return (Burda et al. 2019);
advantage = A_ext + int_coef A_int. The environment signal is never modified (`reward_ext_mean` kept apart from
`reward_int*`). Tests show the bonus decays on learnable transitions.

### 1.4 `ppo_rnd`

The existing `learn.rnd.PPORND` under the accounting wrapper `learn.wm.curiosity.Accounted` (numerics bit-identical to
the unwrapped learner, tested).

### 1.5 Defects found and fixed in this round

| id | defect | consequence | fix |
|---|---|---|---|
| WM-R1-1 | the v5 adapter ignored evaluation mode: `observe` appended to the training buffer under FrozenView; `knowledge_state` defaulted to `save_checkpoint` (recurrent state, action key) | FrozenEvaluator object path: buffer insertion during evaluation, and EvaluationViolation on every evaluation | fixed independently by WS-WM and by WS-LI (c6/li-1 60268de42); merged keeping WS-LI's semantics: evaluation mode = episode state only, a different actor set starts fresh, `knowledge_state` = core header + core state without the recurrent state (weights, optimisers, update RNG and count, replay buffer, normaliser, exact counters) + number of pending steps; WS-WM adds: a frozen core buffers nothing either |
| WM-R1-2 | `benchmarks.runner.FusedRunner` (integ-d692) derived gradient updates and replay from PPO arithmetic (`hp.update_epochs`) | the fused harness crashed on DreamerLite (no `update_epochs`); for the curiosity learners the training FLOPs were null (ICM/RND modules unaccounted) | first a WS-WM subclass (CountedFusedRunner, c5c56e00f); superseded at the merge of c6/li-1 60268de42, whose FusedRunner takes the deltas of the core's own exact counters (`core.accounting`) and cross-checks the core's real-transition count against the harness's; the subclass was removed (it would have counted twice) |
| WM-R1-3 | `predict_action_effect` returned no top-level `reward` | WS-DX's capability scorer (`discovery.capability_scoring.CapabilityPredictor`) raises "no scoreable reward" | `reward` (declared-reward units), `next_observation`, `next_observation_std` added |
| WM-R1-4 | checkpoints carried the raw replay buffer (256 actors: ~229 MB) | disk cap (2 GB) exceeded by a handful of log-spaced checkpoints | deterministic zlib compression; `checkpoint_replay=False` option (declared in the header) |
| WM-R1-5 | WM checkpoints dropped the harness's experience meta (also reported by WS-LI) | a restored learner started its next run with prior experience 0 | `meta` (the harness's `ExperienceLedger.to_meta()`) saved in and restored from the checkpoint; tested through FusedRunner (lifetime count carried into a fresh learner) |
| WM-R1-6 | no frozen control for the architecture | Phase-1 "frozen control does not change" not testable | `WorldModelLearner(..., frozen=True)`: same random init, never updated, buffers nothing |
| WM-R1-7 | adapters had to be built and initialised in two calls; a checkpoint loaded into a learner built with another seed re-saved differently | factories for WS-EXP / WS-DX awkward; DX's scorer builds `make(seed)` then loads | `WorldModelLearner(hp, config=cfg, seed=s)`, `CuriosityLearner(kind, hp, ..., config=cfg, seed=s)`; the checkpoint's seed is adopted on load (WS-LI's rule: the core is rebuilt for it; WS-WM keeps the frozen flag through the rebuild) |
| WM-R1-8 | **competence**: wm_dreamer did not learn L0 intake (c0138fd20, 3M agent-steps: training-pool ep_chem_net at the random level) | not a fair Phase 2 arm | diagnosis and fix: section 3 |

## 2. Why `wm_dreamer` did not learn L0 intake (diagnosis, development data)

Setting: learnability-ladder level 0, intake signal (credited chemical energy of the agent's own successful REACT / 16),
256-world training pool, 64 world slots x 4 agents, rollout 64. Prior result (c0138fd20, 3.03M agent-steps, one
seed): training-pool ep_chem_net 0.8-2.3 per 0.5M bucket against the uniform-random policy's 1.79, while recurrent PPO
(records, same pool and keys) reached 18-21 at 3M and PPO+ICM 13.5. The actor's entropy stayed at 2.9-3.09 nats
(uniform over 22 actions = 3.09): the policy never left uniform.

Data (`scripts/wm_diagnose.py collect`, /workspace/crucible6-runs/wm/diag2): uniform-random behaviour on the same pool,
split BY WORLD: 224 training worlds (853,127 real transitions), 32 held-out worlds (243,424). Every actor stream starts
at a world reset.

### 2.1 The reward of a REACT is not a function of the current observation

`scripts/wm_diagnose.py reward` (group means fitted on one half of the REACT transitions, scored on the other half):

| split | REACTs | non-zero (pos / neg) | R2 by carried matter (the observation) | R2 by world and carried matter | repeated success in the same episode: same sign / other sign |
|---|---|---|---|---|---|
| train worlds | 38,800 | 3,388 (1,803 / 1,585) | -0.09 | 0.35 | 451 / 3 |
| held-out worlds | 11,009 | 1,146 (606 / 540) | -0.02 | 0.41 | 125 / 1 |

Positive and negative outcomes are almost balanced and their sign is set by the world's hidden chemistry (which carried
species is a fuel, which reaction is endothermic). Across worlds the expected reward of "carry X and REACT" is about
zero; inside an episode the outcome is reproducible. A learner can only exploit L0 intake by identifying the world's
chemistry from its OWN experience (the energy change after its earlier REACTs; the abundance of the fuel near it) and
remembering it within the episode. Recurrent PPO learns this from real returns. A world model has to represent it in its
latent state to make it visible in imagination.

### 2.2 The c0138fd20 world model did not represent it

Held-out one-step prediction (`learn.wm.evaluate.heldout_metrics`: the model filters each actor's own observations and
predicts o_{t+1}, r_t and the continuation from (s_t, a_t) without seeing o_{t+1}; mean squared error in observation
units; 241,881 scored rows on the 32 held-out worlds):

| model | grid: model / persistence | grid changed entries: model / persistence | vec: model / persistence | energy: model / persistence | carry_total: model / persistence | reward at events: mean prediction (pos / neg), MSE model / zero |
|---|---|---|---|---|---|---|
| c0138fd20 online run (3.03M agent-steps), checkpoint | 0.0139 / 0.00718 | 0.0518 / 0.212 | 0.00226 / 0.0729 | 0.000796 / 1.53e-05 | 0.00188 / 8.54e-05 | 0.0051 / 0.00216 (true 1.89 / -2), 5.99 / 6 |
| offline fit, defaults (head on (s_t, a_t)) | 0.0134 / 0.00718 | 0.049 / 0.212 | 0.00206 / 0.0729 | 0.000479 / 1.53e-05 | 0.0018 / 8.54e-05 | 0.00866 / 0.00789 (true 1.89 / -2), 6 / 6 |
| offline fit, head_input next | 0.0135 / 0.00718 | 0.0483 / 0.212 | 0.002 / 0.0729 | 0.00045 / 1.53e-05 | 0.00065 / 8.54e-05 | 0.0147 / 0.0148 (true 1.89 / -2), 6 / 6 |
| offline fit, head_input both | 0.0135 / 0.00718 | 0.0487 / 0.212 | 0.00199 / 0.0729 | 0.000487 / 1.53e-05 | 0.000737 / 8.54e-05 | 0.0162 / 0.0174 (true 1.89 / -2), 6 / 6 |
| offline fit, head_input both, vec_coef 25 | 0.0178 / 0.00718 | 0.0814 / 0.212 | 0.00146 / 0.0729 | 0.000213 / 1.53e-05 | 0.000111 / 8.54e-05 | 0.0139 / 0.014 (true 1.89 / -2), 6 / 6 |

Offline fits (`scripts/wm_diagnose.py fit`): the world model alone (the learner's own `_wm_loss`), 1,500 Adam steps of 8 whole 512-step actor streams of the 224 training worlds (6.1M rows), then the same held-out scoring. They are capacity probes on fixed behaviour data, not training regimes.

* The model beats persistence where the next observation is a direct function of the action (last_action, last_ok;
  vec MSE 0.0023 vs 0.073) and on the grid entries that change (0.052 vs 0.212), so it has learnt real dynamics.
* It tracks the agent's OWN energy and carried matter worse than persistence (energy 8e-4 vs 1.5e-5; carry_total 1.9e-3
  vs 8.5e-5): the 8 x 8 categorical latent spends its capacity on the 833-entry grid reconstruction; the internal
  vector (33 entries) is reconstructed coarsely.
* It predicts about zero reward at every REACT event (mean prediction +0.005 at events of mean +1.89 and +0.002 at
  events of mean -2.00; correlation 0.08): with near-zero imagined returns the actor's REINFORCE signal is noise and the
  entropy term keeps it uniform.
* It never predicts an episode end (continuation recall of done 0.0 at 0.6% done rows).

### 2.3 What the fixes target

| change (hyperparameter) | targets | evidence |
|---|---|---|
| `head_input="both"`: reward and continuation of transition t read from (s_t, a_t) AND from the model's own predicted next state (h_{t+1}, z_{t+1} ~ prior; never o_{t+1}, so valid at auto-reset boundaries and identical in imagination) | the consequence of an action (energy change) is supervised densely through the dynamics (KL to the posterior, which reconstructs the internal vector), not only through the rare reward loss | offline: alone it changes little on L0 (2.2 table); `next` alone fails the toy contextual bandit (reward 0.26 vs 0.93 for `current`; `both` 0.84), hence `both` |
| `vec_coef=25` (internal-vector reconstruction weighted to the grid's size, 833 / 33 entries) | the latent spends its capacity on the 833-entry grid; the body state (energy, carry) that intake depends on was reconstructed coarsely | offline (D vs C): carried-matter error 7.4e-4 -> 1.1e-4 (persistence 8.5e-5), energy 4.9e-4 -> 2.1e-4; grid error up (0.0135 -> 0.0178) |
| `repval_coef=0.3` (DreamerV3's replay value loss: the critic also regresses on lambda-returns of the replayed REAL sequences; the actor still learns only in imagination) | a channel for real returns into the imagined lambda-returns through the critic bootstrap | online R1 vs default (section 3) |
| `rew_event_weight=30` (reward-loss weight 1 + 30 on transitions with a non-zero environment signal; a declared sparse-event prior) | under the near-uniform initial policy, rewarded transitions are 0.03% (A-intake) to 0.4% (L0) of the replayed rows: at replay ratio 1 the two-hot reward head learns to predict 0 everywhere, imagination has no return and the actor never leaves uniform | online R2 (section 3): the reward head starts predicting the events (training replay: mean prediction at events 0.99-1.31 at updates 91-111 against 0.00-0.05 before) and the actor's entropy falls |

The model-based learner trains its world model on each real transition about once (8 model steps x 32 sequences x 64
steps = 16,384 rows per 16,384-transition rollout: replay ratio 1; DreamerV3 uses 32-1,024). That is the CPU budget;
the reward head therefore needs the sparse-event weighting to see the rare rewards at all.

## 3. Competence sanity checks (development data, one learner seed per arm)

Measure: training-pool, training-time `ep_chem_net` (chemical energy credited to the agent's own successful REACTs over
an episode; the intake signal x 16), episode-weighted per bucket of REAL transitions (exact: `valid_frac` x slot steps
per update), mean episode length in brackets (`scripts/wm_report.py curves`; files
/workspace/crucible6-runs/wm/report/A_curves.json, L0_curves.json). Same pools, world slots, rollout length and env /
rollout keys (10000 + seed / 20000 + seed) for every arm of a table. One seed per arm: differences of 1-2 between
buckets are within run-to-run noise (the random arm alone moves by 0.3-0.6).

### 3.1 Family A intake (`A-intake` development 'train' split, 256 worlds; 128 world slots x 2 agents; horizon 256)

| arm | 0.4M | 0.8M | 1.2M | 1.6M | 2M |
|---|---|---|---|---|---|
| uniform random | 0.96 (133) | 1.21 (133) | 1.22 (133) | 1.09 (133) | 1.13 (133) |
| recurrent PPO (L1 hyperparameters, lr annealed over the run) | 1.47 (134) | 2.37 (134) | 2.78 (134) | 3.75 (135) | 5.87 (136) |
| wm_dreamer c0138fd20 defaults | 1.20 (133) | 1.43 (133) | 1.10 (133) | 1.11 (133) | 1.18 (133) |
| wm_dreamer R1 (head both, vec_coef 25, repval 0.3) | 0.83 (133) | 1.05 (133) | 1.23 (133) | 1.57 (133) | 1.66 (134) |
| wm_dreamer R2 = R1 + rew_event_weight 30 (PHASE2_HP) | 1.29 (134) | 2.00 (144) | 3.40 (145) | 4.01 (146) | 5.12 (147) |
| wm_dreamer R3 = c0138fd20 defaults + rew_event_weight 30 (attribution) | 1.17 (133) | 0.97 (135) | 1.41 (143) | 0.99 (146) | 1.13 (145) |

Recurrent PPO and wm_dreamer R2 both learn A-intake (5.9 and 5.1 at 2M real transitions against 1.1 for random); the
c0138fd20 defaults and R1 do not (R1 marginally). R2's reward head predicts the rewarded events on its own replay
(mean prediction at events 0.99-1.31 at updates 91-111) and its actor leaves uniform (entropy 3.09 -> 0.7-2.9,
unstable). Its episodes are longer than PPO's (147 vs 136 steps). Attribution run R3 = the c0138fd20 defaults + rew_event_weight 30 only: 1.17 / 0.97 / 1.41 / 0.99 / 1.13 per 0.4M bucket (no intake learning; episodes lengthen to 145 steps as with R2): the event weighting alone is not enough, the R1 changes alone are not enough, their combination learns A-intake in this seed.

### 3.2 Learnability-ladder level 0 intake (256-world training pool; 64 world slots x 4 agents; horizon 512)

| arm | 0.5M | 1M | 1.5M | 2M | 2.5M | 3M |
|---|---|---|---|---|---|---|
| uniform random | 1.29 (130) | 1.08 (129) | 1.73 (130) | 1.57 (130) | 1.43 (129) | 1.69 (130) |
| recurrent PPO seed 0 (records, CPUs 80-95) | 0.85 (131) | 2.48 (131) | 9.55 (135) | 12.12 (137) | 15.31 (141) | 18.97 (145) |
| recurrent PPO seed 1 (records) | 1.56 (130) | 7.11 (133) | 13.88 (142) | 16.81 (146) | 22.03 (146) | 23.36 (148) |
| PPO + ICM seed 0 (c0138fd20 era, CPUs 50-51,106-107) | 1.56 (140) | 1.74 (143) | 3.39 (143) | 6.40 (142) | 12.32 (149) | 14.37 (152) |
| wm_dreamer c0138fd20 defaults (seed 0) | 1.43 (130) | 2.11 (131) | 1.76 (134) | 1.41 (133) | 2.34 (134) | 1.82 (134) |
| wm_dreamer R1 | 1.59 (130) | 0.92 (130) | 3.08 (131) | 1.64 (130) | 0.47 (129) | - |
| wm_dreamer R2 (PHASE2_HP) | 0.91 (137) | 2.59 (125) | 2.61 (141) | 0.23 (140) | 2.45 (138) | - |

Recurrent PPO (12-17 at 2M) and PPO + ICM (6.4 at 2M, 14.4 at 3M) learn L0 intake; no wm_dreamer configuration does
within 2.5-3M real transitions (all within the random arm's range). Reason (section 2.1): on L0 the sign of a REACT's
reward is set by each world's hidden chemistry (near-balanced +/- across worlds) and has to be identified from the
agent's own experience within the episode. Recurrent PPO learns that from real returns; the world model would have to
represent the within-episode contingency to make it visible in imagination, and at replay ratio 1 it does not. R2's
event weighting makes the reward head fit the events' world-averaged value (about zero), so imagination still has no
return to climb.

### 3.3 World-model prediction on held-out worlds (learner's own one-step predictions vs persistence)

Held-out worlds, uniform-random behaviour data (A-intake: the 'val' split, 125,944 scored rows, 29 rewarded events;
L0: pool[224:256], 241,881 rows, 1,146 events). MSE in observation units; `learn.wm.evaluate.heldout_metrics`.

| worlds | model | grid: model / persistence | grid entries that change: model / persistence | internal vector: model / persistence | energy: model / persistence | carry_total: model / persistence | reward at events: mean prediction / truth (positive events) | done recall |
|---|---|---|---|---|---|---|---|---|
| A-intake | wm_dreamer c0138fd20 defaults, 2M | 0.025 / 0.0097 | 0.152 / 0.596 | 0.00107 / 0.0724 | 0.000416 / 7.75e-06 | 0.000158 / 6.18e-06 | 0.000238 / 2.56 | 0 |
| A-intake | wm_dreamer R1, 2M | 0.0297 / 0.0097 | 0.175 / 0.596 | 0.000502 / 0.0724 | 0.000159 / 7.75e-06 | 1.67e-05 / 6.18e-06 | 0.0155 / 2.56 | 0.106 |
| A-intake | wm_dreamer R2 (PHASE2_HP), 2M | 0.0322 / 0.0097 | 0.206 / 0.596 | 0.000738 / 0.0724 | 0.000157 / 7.75e-06 | 5.02e-05 / 6.18e-06 | 0.0753 / 2.56 | 0.0194 |
| L0 | wm_dreamer c0138fd20 defaults, 3M | 0.0139 / 0.00718 | 0.0518 / 0.212 | 0.00226 / 0.0729 | 0.000796 / 1.53e-05 | 0.00188 / 8.54e-05 | 0.0051 / 1.89 | 0 |
| L0 | wm_dreamer R1, 2.5M | 0.0202 / 0.00718 | 0.0909 / 0.212 | 0.0016 / 0.0729 | 0.000279 / 1.53e-05 | 0.000121 / 8.54e-05 | -0.146 / 1.89 | 0.0959 |
| L0 | wm_dreamer R2 (PHASE2_HP), 2.5M | 0.021 / 0.00718 | 0.0933 / 0.212 | 0.00173 / 0.0729 | 0.000364 / 1.53e-05 | 0.000132 / 8.54e-05 | -0.606 / 1.89 | 0.00389 |

Every model beats persistence on the entries that change (grid: about 4x lower error; internal vector: 50-100x,
mostly the action-determined entries) and is worse than persistence overall on the grid (it blurs the static entries)
and on the slowly drifting energy. On held-out random-behaviour data none predicts the reward of the rare rewarded
events (R2's model learnt rewards in the states its own policy visits; 29 held-out A-intake events are too few to say
more), and episode ends are rarely predicted. These are the learner's own predictions (predict_future /
predict_action_effect use the same model): WS-DX should expect them to beat persistence on changed entries and the
internal vector, and should not expect calibrated reward predictions on off-policy states.

## 4. Throughput and cost (dedicated measurement, whole lane)

`/workspace/crucible6-runs/wm/pilots-r1/throughput.sh`: L0 intake, 64 world slots x 4 agents = 256 actors, rollout 64,
chunk 5, 15 updates, taskset 36-37,92-93 (2 physical cores, 4 logical; nothing else on the lane), XLA intra-op
threads 4, one host device. Steady state = updates 6-15 (after the compiling first chunk); CPU = process user + system
over the same updates (`scripts/wm_throughput.py`). FLOPs: XLA cost analysis x the learner's exact counters (a
gradient step = 3 x forward).

| learner | real transitions / s | imagined / s | CPU-s per 1e5 real | wall per 1e6 real | CPU-h per 1e6 real | training / planning / inference FLOPs per real transition | parameters | peak RSS |
|---|---|---|---|---|---|---|---|---|
| wm_dreamer, PHASE2_HP | 2,783 | 22,685 | 99 | 6.0 min | 0.28 | 1.87e+07 / 0 / 1.34e+06 | 804,347 | 2.31 GB |
| wm_dreamer, c0138fd20 defaults | 2,973 | 24,198 | 91 | 5.6 min | 0.25 | 1.54e+07 / 0 / 1.34e+06 | 755,195 | 2.22 GB |
| wm_mpc, PHASE2_HP (CEM 2 x 16 x 5 per step) | 702 | 5,787 | 427 | 23.7 min | 1.19 | 1.89e+07 / 1.07e+08 / 1.35e+06 | 804,347 | 2.37 GB |
| ppo_icm (L1 PPO + ICM) | 2,428 | 0 | 120 | 6.9 min | 0.33 | 2.84e+07 / 0 / 1.08e+06 | 582,878 | 1.87 GB |
| ppo_rnd (L1 PPO + RND) | 2,556 | 0 | 113 | 6.5 min | 0.31 | 2.49e+07 / 0 / 1.09e+06 | 587,720 | 1.69 GB |
| recurrent PPO (same harness, reference) | 2,821 | 0 | 88 | 5.9 min | 0.25 | 1.31e+07 / 0 / 1.1e+06 | 266,951 | 1.43 GB |

The model-based learner costs about the same per real transition as recurrent PPO here because it trains its world model on each real transition about once (replay ratio 1) and imagines 8 x 1,024 x 15 = 122,880 latent transitions per 16,384 real ones (7.5 per real transition); CEM acting (wm_mpc) multiplies the cost by about 4. First-chunk wall times including XLA compilation: 37-50 s (wm_mpc 131 s). Source: /workspace/crucible6-runs/wm/report/throughput.json.

Pilot runs on 2 logical CPUs with a second run on the sibling core reached 1,100-2,100 real transitions/s (manifests in
/workspace/crucible6-runs/wm/pilots-r1/*/manifest.json); the dedicated numbers above are the reference.

## 5. Readiness for Phase 2 (for WS-EXP)

All four learners pass Phase-1 acceptance as software (tests below). Competence on the development sanity worlds:

| learner | software | competence (development, one seed) | recommendation |
|---|---|---|---|
| `ppo_icm` | ready | learns L0 intake (6.4 at 2M, 14.4 at 3M real; PPO 12-17 / 19-23) | add as the curiosity arm |
| `ppo_rnd` | ready | L0 viability (ladder records, viability signal): episode length 285 vs random 129; no intake run this round | optional second curiosity arm |
| `wm_dreamer` (PHASE2_HP) | ready | learns A-intake (5.1 at 2M real; PPO 5.9, random 1.1); does not learn L0 intake within 2.5M | add as the model-based arm WITH its frozen control (`wm_dreamer_frozen`) and the label "development competence: Family A intake yes (1 seed), L0 intake no"; its learning is less stable than PPO's (actor entropy oscillates) |
| `wm_mpc` | ready | not run to competence (same learning as wm_dreamer; acting by CEM costs 24 min and 1.2 CPU-h per 1e6 real transitions, 4x wm_dreamer) | not for Phase 2 at this budget |

### 5.1 Exact calls

```python
from crucible6.benchmarks.runner import FusedRunner, FrozenEvaluator, RunConfig, L1_PPO
from crucible6.learn import PPOHParams
from crucible6.learners.world_model_adapter import make_wm_learner
from crucible6.learners.curiosity_adapter import make_curiosity_learner

# model-based arm (learn.wm.dreamer.PHASE2_HP) and its matched untrained control
make_wm = lambda: make_wm_learner("wm_dreamer", cfg, seed)               # cfg: the Family A WorldConfig (pool.cfg)
make_wm_frozen = lambda: make_wm_learner("wm_dreamer_frozen", cfg, seed)
# curiosity arm: the SAME PPOHParams object as the recurrent-PPO arm (only the learner's own bonus differs)
ppo_hp = PPOHParams(**L1_PPO)
make_icm = lambda: make_curiosity_learner("ppo_icm", cfg, seed, ppo_hp)

rc = RunConfig(run_id=..., out_dir=..., experiment_id=..., world_id=..., max_transitions=10**6, chunk=5)
# rollout_steps: leave None (= hp.n_steps = 64; the Dreamer replay sequence length must equal the rollout length)
res = FusedRunner(make_wm(), fe_train, rc, evaluator=FrozenEvaluator(fe_eval, make_wm)).run()
```

* FusedRunner takes gradient updates, replayed and imagined transitions and FLOPs from the learner's exact counters
  (`core.accounting`) and checks its real-transition count against the harness's. Imagined and replayed transitions
  are ledger entries of their own, never experience.
* The object path (`ObjectRunner`) works too (one jitted act per step; updates every 64 steps).
* Constraints: v1 / v2 observation layouts (Family A, ladder); in v3 parallel worlds the adapters emit silent symbols
  (no symbol heads; declared). The replay buffer of 256 actors holds 131,072 transitions in float16 (about 229 MB of
  RAM); v5 checkpoints carry it zlib-compressed: 38.3 MB per checkpoint with a full 256-actor replay (2.5 s to save),
  9.1 MB with `checkpoint_replay=False` (declared in the header; a learner restored from it starts with an empty
  buffer). Measured on L0 data (/workspace/crucible6-runs/wm/report/ckpt_size.log).
* Expected cost per 1e6 real transitions on this lane (2 physical cores): see section 4 (wm_dreamer PHASE2_HP about
  6 min wall, 0.28 CPU-h; ppo_icm about 6.9 min wall, 0.33 CPU-h; recurrent PPO 5.9 min, 0.25 CPU-h). FLOPs per real transition (training / inference) in the table.
* D1 / D2 (WS-DX): `capabilities()` = predict_future, predict_action_effect, plan; the predictions carry a scoreable
  `reward` and `next_observation` (+ std). Section 3.3 says what to expect of them.

## 6. Tests (software evidence only)

| module | what it shows |
|---|---|
| `tests/test_wm_v5_acceptance.py` (new) | on a real small world, for wm_dreamer, wm_dreamer (head both), wm_mpc, ppo_icm, ppo_rnd: only LEARNER_BATCH_KEYS reach the core; actions valid against the configuration's ids (validated every step); learner state independent of the evaluator side; byte-identical checkpoint round trip and identical continuation (also when loaded into a learner built with another seed); header mismatches refused; replay-free checkpoints smaller and declared; parameters change under update (every component of the model-based learner); the frozen control never changes and buffers nothing; FrozenView changes episode state only; FrozenEvaluator object and fused paths; FusedRunner ledger = the core's exact counters (real, gradient, replayed, imagined; FLOPs; planning only for wm_mpc), lifetime experience carried by the checkpoint; ObjectRunner ledger = UpdateReports; predict_action_effect as WS-DX's scorer calls it (ok, scoreable reward, knowledge unchanged, invalid ids fail); the Phase 2 factories |
| `tests/test_v5_conformance.py` (WS-LI) | the cross-adapter conformance of every adapter, WS-WM's four included |
| `tests/test_wm_{adapters,dreamer,icm,predict}.py` | the c0138fd20 learner tests (learning a contextual bandit, exact counters, isolation, ICM properties, predictions, CEM) |

Run after the li-1 merge: `pytest -n 2 tests/test_v5_conformance.py tests/test_wm_v5_acceptance.py tests/test_wm_adapters.py
tests/test_wm_dreamer.py tests/test_wm_icm.py tests/test_wm_predict.py`: 69 passed; `test_phase2_factories`: 1 passed.

## 7. Open issues

* One learner seed per arm everywhere; the A-intake result of R2 needs seeds 1-2 before it is more than a pilot, and
  R2's actor entropy oscillates (0.7-2.9) where PPO's declines smoothly.
* L0 intake is not learned by any model-based configuration. Candidate remedies, untested: replay ratio > 1 (more model
  training per real transition: CPU cost grows about linearly in the world-model share), longer replay sequences so
  the model sees earlier REACT outcomes of the same episode, explicit within-episode memory in the model state.
* The held-out reward predictions of every model on random-behaviour data are poor (section 3.3); WS-DX's D1 / D2
  scoring of these learners should expect weak reward predictions off-policy.
* `PHASE2_HP` was chosen on development pilots of the same worlds it was then evaluated on (A-intake train split,
  L0 training pool); no sealed or held-out-world competence claim is made.
* The fused PPO-family arms here use the L1 hyperparameters with learning-rate annealing over the run's updates; the
  harness's `L1_PPO` has no annealing; WS-EXP should give the curiosity arm exactly the PPO arm's PPOHParams.
