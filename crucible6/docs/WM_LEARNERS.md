# WS-WM learners: audit, fixes, competence (R1, 2026-12-08)

Scope: the model-based and curiosity learners of WS-WM (`src/crucible6/learn/wm/*`,
`src/crucible6/learners/{world_model_adapter,curiosity_adapter}.py`) recovered on `c6/wm-1` (head c0138fd20, merged
into `c6/integ-d692`), validated and finished for the Phase 2 comparison (RECOVERY_DIRECTIVE 4 "WS-WM", 11, 14;
INTERFACE_CONTRACTS_v5; DISCOVERY_DIRECTIVE Part III).

Everything measured here is DEVELOPMENT data (learnability-ladder level-0 training pool, never sealed, one learner seed
per arm, not registered). A passing test is software evidence only.

__RESULTS__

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
