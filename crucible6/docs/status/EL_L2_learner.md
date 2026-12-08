# EL: L2 learner side (D6-72)

Branch c6/el9. This note covers only the learner side: no evaluator code, nothing proposed for a run, nothing
registered. The throughput measurements below are development data, not evidence.

## 1. What exists now

| piece | where | notes |
|---|---|---|
| v4 training runner | `scripts/l2_train.py` | Training role only. Arms: `predictive`, `action_blind`, `modelfree`. M4 family dev pools; R2 crash resume (`m3_resume`); data parallel; optional transition store. |
| action-blind flag | `PopLearner(predictive=True, action_blind=True)` | The head is given WAIT for every planned action, in the auxiliary loss and in `predict`. Declared in the header and the priors. A blind checkpoint never loads as a sighted one. |
| transition store | `learn.pop.TransitionStoreSpec`, `make_pop_train(store=...)` | Learner-side samples of the learner's own rollouts for WS-N's episodic k-NN. Training is unchanged (tested bit-identical). |
| prediction-loss stride (cost option) | `PopLearner(pred_stride=s)`, `l2_train.py --pred-stride s` | The auxiliary loss uses windows starting every s-th step. Default 1 is unchanged. Declared when s != 1. |
| tests | `tests/test_l2_learner.py` | See section 4. |

Hyperparameters (`l2_train.HP`):
* PPO is `l1_common.PPO` (the L1 / L4 recipe), lr annealed over `--updates`.
* Symbol-entropy coefficient 0.005, as in the M3 pilots; it applies only if the world has speech.
* Prediction head: PopLearner defaults (coefficient 0.5, horizons 1 and 2, 4 bins).
* 64 world slots; population `shared` by default (one parameter set for both agent bodies, as the L1 learners), or
  `--population independent`. See section 5.

## 2. Interfaces for WS-N (evaluator side)

* **Checkpoints.** A run directory holds `ckpt_UUUUU.msgpack` and `final.msgpack` (`PopLearner.save`).
  * Rebuild the learner from `meta.json`:
    `l2_train.make_learner(cfg, arm, seed, planned_updates, population, hp_overrides, pred_stride)`, with
    `cfg = gen.families4.family_config(family)`.
  * The header check refuses any other construction.
  * Query with `PL.predict(ls, obs_history, rec_state, plan, h)`. For an action-blind learner, `predict` ignores the
    plan by construction.
* **Transition store.** `transitions/tr_<last update:05d>.msgpack`, one per chunk.
  * Format: msgpack `{header: json {last_update, n}, fields: {...}}`. Read it with
    `flax.serialization.msgpack_restore`.
  * Fields, over the kept windows in (device, update, sample) order:

    | field | type | content |
    |---|---|---|
    | `bins` | uint8 [N, 7, 7, 36] | `nets.obs_bins` of the agent's grid at t |
    | `vec` | float32 [N, 183] | the agent's vector observation at t |
    | `actions` | int32 [N, 2] | the agent's own actions t, t+1 |
    | `target_h1`, `target_h2` | uint8 [N, 7, 7, 36] | bins at t+1 and t+2 |
    | `t`, `slot`, `agent`, `update`, `device` | int32 [N] | where and when the window was sampled |

  * Window rule: the same as the head's training windows (all steps valid, no episode start inside).
  * Sampling key: `fold_in(update rollout key, 0x57A3)`.
  * `transitions/STORE.json` declares all of this.
  * Size: about 6.05 KB per window. At k = 16 per device, 4 devices and 20M agent-steps that is about 0.95 GB per
    run. The density (k) is WS-N's choice.

## 3. Measured v4 throughput (development; CPUs 40-47, 4 XLA devices x 2 threads)

* World: M4-thermal (12x12, 2 agents; obs 7x7x36 / 183; 56 actions).
* Pool: 64 dev worlds (`families4.dev_seeds(..., tag="l2/train-dev/v1")`).
* Update size: 64 slots x 2 agents x 64 steps = 8,192 agent-steps.
* "Steady" excludes the first two chunks: the first compiles, and the second is about 30% slow in every arm.

| arm | params | s / update | agent-steps / s | CPU-h per 1M agent-steps |
|---|---|---|---|---|
| predictive (100 updates) | 1,275,443 | 4.50 | 1,820 | 1.22 |
| predictive (40 updates) | 1,275,443 | 4.29 | 1,910 | 1.16 |
| predictive + store k=16 | 1,275,443 | 4.56 | 1,795 | 1.24 |
| predictive, pred_stride 4 | 1,275,443 | 2.08 | 3,937 | 0.56 |
| model-free | 284,963 | 1.30 | 6,286 | 0.35 |
| action-blind (20 updates; warm-up chunks only) | 1,275,443 | 6.18 | not steady | same graph as predictive |

* **The prediction head dominates the cost.** Its decoder emits 7 x 7 x 36 x 4 = 7,056 logits per window for 2
  horizons on every training window. This makes predictive training about 3.5x model-free. A stride of 4 halves it.
* The store costs at most about 6%, within run-to-run noise.
* CPUs 40-47 share hyperthreads with 96-103 (WS-CD's lane, busy during the measurement). These are shared-machine
  numbers.
* Intake stayed at about 0 over the first 100 updates (0.8M agent-steps). That is an observation, not a result.
* Raw records: `evidence/raw/L2-throughput-20261208/`.
  * Committed: identity, meta, timing, curves, logs, STORE.json and run scripts.
  * The full directories (checkpoints, 882 MB) stay in `/workspace/crucible6-runs/l2-throughput/`.
    `MANIFEST.sha256` lists every file.

**Consequence for EL_L2_design section 8** (its v4 cost was a guess):

| item | old estimate (CPU-h) | measured cost (CPU-h) |
|---|---|---|
| dev pilots, 2 seeds x predictive x 20M | 12-20 | about 49 (stride 1) or about 23 (stride 4) |
| full run, 5 seeds x {predictive, model-free, shuffled-mechanism predictive} x 20-50M | about 180 | about 280-700 (stride 1) or about 150-370 (stride 4) |
| an action-blind arm (5 seeds x 20-50M) | not counted | +120-300 (stride 1) or +55-140 (stride 4) |

Pools are extra, as in the note.

## 4. Tests (tests/test_l2_learner.py)

* **Action-blind.**
  * `action_blind` needs `predictive=True`.
  * `predict` is identical for any plan.
  * On the echo toy (the next grid encodes the action), a sighted head learns the effect of its plan and a blind one
    cannot.
  * It is declared in the header and the priors; a blind checkpoint is refused by a sighted learner.
* **Store.**
  * Training with the store on is bit-identical to training with it off (carry and every metric).
  * Every stored window satisfies the window rule, including no episode start inside.
  * On the echo toy, `target_h1` / `target_h2` equal the bins implied by the stored own actions.
  * Windows within an update are distinct; a too-short rollout is refused.
* **Runner** (subprocess, 2 admitted M4-thermal worlds, toy hyperparameters):
  * A run stopped after its first chunk (`--deadline`) and re-invoked reproduces the uninterrupted run byte for
    byte: every compared file and every transition shard.
  * A different identity (arm) is refused before any write.
  * A torn store write (`.tmp`) is set aside.
  * Under data parallelism each device samples its own windows.
* **Stride.** Declared, still learns the echo, gives a different loss; invalid uses are refused.

## 5. Open points for the lead (before the L2 proposal)

1. **Cost.**
   * Option A: accept about 1.2 CPU-h per 1M agent-steps for the predictive arms.
   * Option B: declare `pred_stride` 4 (about 0.56).
   * Option C: restrict the head's training targets to the registered cells and channels. That needs the registered
     cells first (WS-N).
   * The choice changes the learner, so it must be fixed before any pilot that informs the gate.
2. **Population.** `shared` (one network for both agent bodies, the L1 convention; twice the data per network)
   or `independent` (two learners per run, each scored). The default is `shared`.
3. **Training pools.** The runner trains on M4-thermal dev pools until WS-CD's L2 family variant exists. That variant
   plugs in as another `--family`. The identity records the pool content hash either way.
4. **The action-blind baseline is a trained arm** (it needs its own training runs). Its cost is in the table above.
