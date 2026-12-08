# Crucible 6.0 interface contracts v5: the learner-environment contract (WS-LI, D6-88)

Governing text: DISCOVERY_DIRECTIVE.md Part III sections 3, 4, 6 and 11 (the learner interface, the learning loop
and experience accounting). Status: PROPOSED by WS-LI (branch c6/li-1), pending the lead's review. Implementation:
`crucible6.env.observation`, `crucible6.env.capabilities`, `crucible6.env.experience`,
`crucible6.learners.interface`; tests `tests/test_v5_observation.py`, `tests/test_v5_actions.py`,
`tests/test_v5_isolation.py`.

## 0. Scope, versioning and compatibility

* v5 is a **learner-facing** contract. It does not change any world: the world schemas, transition semantics,
  action ids and `env.observe` layouts of contracts v1.1-v4 are untouched. A v5 observation is a lossless
  re-labelling of what `env.observe` already computes; a v5 action is a schema action id plus, where the world has a
  parallel channel, the v3 utterance.
* Identifiers: learner protocol `crucible6.learner/v5` (`learners.interface.CONTRACT_VERSION`); run-record schema
  `crucible6.run_record` version 1 (section 7; owned jointly with WS-OBS).
* Every existing learner of `crucible6.learn` (random, frozen, ppo_rnn, ppo_rnd, ppo_count) is wrappable without a
  change to its numerics: the v5 fused path IS `learn.train.FusedTrainer` (section 5.3). `learn.pop.PopLearner`
  (v3 parallel worlds, factorised action and symbol heads) is mapped in section 3 but has no v5 adapter yet (9.2).
* A layout change in `crucible6.schema` that adds an observation channel fails `ObservationLayout` until that channel
  is assigned to a v5 field here (an unknown name is an error, never silently absorbed).

## 1. Principles (Part III section 3)

1. A learner's inputs are the observation fields of section 2 and the transitions of section 4. Nothing else: no
   hidden params (`schema.HIDDEN_PARAMS`, `env.public.WITHHELD`), world seeds, law or VM programs, global state
   (tick, ledgers, other agents' energy or profiles), evaluator labels, solution trajectories, verifier outcomes,
   family names or task descriptions.
2. Each observation field is derived exclusively from what the embodied agent senses: it is computed by
   `env.observe` from `public_params` and the world-side physical maps the contracts already declare (solidity,
   EL-C1; v3 sensing, contract v3 4.1-4.3). Section 2.4 lists the exact data dependencies, verified by a data-flow
   audit.
3. Evaluator-side ground truth (the environment's `info`, pools, generators' hidden mechanism descriptions,
   verifier outputs) lives in evaluator-side records only (section 4.3).
4. Learners interact continuously; nothing tells them what to discover. The declared signal mode is the only
   environment-provided reward.

## 2. Observation

### 2.1 Fields

| field | what it is | channels (v1 / v2 / v3 / v4 names, `schema.obs_grid_channels` / `obs_vec_fields`) |
|---|---|---|
| `sensory_grid` | egocentric window of physical cell properties | grid: `terrain_t`, `matter_k`, `heat`, `blocked`, `agent`, `out_of_bounds` (v1); `excited`, `refractory` (v2); `unseen` (v3) |
| `internal_state` | the body's own state | vec: `energy`, `denergy`, `heat_here`, `carry_total`, `carry_k` (v1); `compass_d`, `recv_energy`, `recv_units`, `profile_p` (v3) |
| `previous_action` | what the agent did last tick | vec: `last_action_a` one-hot (v1; grows with n_actions); `own_utter_b_s` (v3, own last utterance) |
| `previous_action_success` | whether that action took effect | vec: `last_ok` |
| `received_symbols` | symbols sensed from other agents | grid: `signal_s` (v1; v3 emit mode), `msg_b_s` (v3 parallel); vec: `heard_q_b_s` (v3, `hear_far`) |
| `instrument_readings` | instrument outputs of the body | grid: `assay` (v3 4.3); vec: `reading_q_i`, `reading_neg`, `reading_bit_b` (v4 MEASURE) |
| `visible_artifact_state` | perceivable state of artifacts (v2 6.1: bonds, marks; v4 3.8: records) | grid: `bond_fwd`, `bond_right`, `mark_v` (v2), `record` (v4); vec: `read_l_s` (v4, record read by READ) |

Classification choices (where the directive's names do not settle it): `heat_here` (temperature at the agent's own
cell) and `compass_d` (own facing) are body sensations, so `internal_state`; received gifts (`recv_energy`,
`recv_units`) change the body, so `internal_state`; a record read by READ is the content of an artifact, so
`visible_artifact_state`; the v1 `signal_s` channel marks any alive agent in the cell that emitted s, which at the
window centre includes the observer's own EMIT (contract v1 5); it is kept whole in `received_symbols`.

The rules are regular expressions over channel names (`env.observation.GRID_RULES`, `VEC_RULES`). They are
disjoint, every channel of every v1-v4 layout matches exactly one, and the seven fields partition the packed
observation (tested on eight configurations).

### 2.2 Representation

```python
layout = ObservationLayout(cfg)          # resolved from the WorldConfig
o5 = layout.split(obs)                   # obs = {"grid": f32[..., V, V, C], "vec": f32[..., D]} (env.observe / VecEnv)
obs == layout.merge(o5)                  # exact inverse, bit for bit (gathers only; numpy, jax, under jit)
```

`Observation` is a NamedTuple of the seven fields. A field is a `FieldValue(grid, vec)`: `grid` f32[..., V, V, c]
(channels in canonical order) or None, `vec` f32[..., d] or None. A field with no channel in the configuration is
**ABSENT**: `None`, with the reason in `layout.absent` (never zero-filled, never invented). Leading axes are actors
(any shape, e.g. [B, A] or [N]). The packed form `{"grid", "vec"}` is the canonical wire format of the v5
observation (what jitted rollouts and `learn.base` learners consume); a learner may use either form. `check_packed`
rejects a dict with any key besides `grid` and `vec`.

Channels that exist in a layout but are 0 by construction in a configuration are mapped, not removed, and reported
in `layout.describe()[field]["constant_zero"]`: `signal_s` in v3 parallel mode (speech arrives in `msg_b_s`),
`assay` when no profile has the assay sensor, `compass_d` when no profile has the compass.

### 2.3 Resolved layouts

Shapes follow from the WorldConfig (V = cfg.view, K = n_species, S = n_symbols, B = m3.bandwidth, Q = K + 4,
L = m4.record_len). Index ranges refer to the packed axes.

**v1: WorldConfig() and ladder levels 0-3 (L1, L2-v1, L4 worlds)**: packed grid [7, 7, 17], vec [33]

| field | grid channels (indices) | shape | vec entries (indices) | shape |
|---|---|---|---|---|
| sensory_grid | terrain_0 .. out_of_bounds (0-12) | [7, 7, 13] | | |
| internal_state | | | energy, denergy, heat_here, carry_total, carry_0..5 (0-1, 3-10) | [10] |
| previous_action | | | last_action_0 .. last_action_21 (11-32) | [22] |
| previous_action_success | | | last_ok (2) | [1] |
| received_symbols | signal_0 .. signal_3 (13-16) | [7, 7, 4] | | |
| instrument_readings | ABSENT | | | |
| visible_artifact_state | ABSENT | | | |

**v2: WorldConfig(m2=M2Config())**: packed grid [7, 7, 25], vec [47]

| field | grid channels (indices) | shape | vec entries (indices) | shape |
|---|---|---|---|---|
| sensory_grid | terrain_0 .. out_of_bounds, excited, refractory (0-12, 19-20) | [7, 7, 15] | | |
| internal_state | | | energy .. carry_5 (0-1, 3-10) | [10] |
| previous_action | | | last_action_0 .. last_action_35 (11-46) | [36] |
| previous_action_success | | | last_ok (2) | [1] |
| received_symbols | signal_0 .. signal_3 (13-16) | [7, 7, 4] | | |
| instrument_readings | ABSENT | | | |
| visible_artifact_state | bond_fwd, bond_right, mark_1 .. mark_4 (17-18, 21-24) | [7, 7, 6] | | |

**v3: WorldConfig(m2=M2Config(), m3=M3Config())** (parallel channel, B = 2): packed grid [7, 7, 35], vec [69]

| field | grid channels (indices) | shape | vec entries (indices) | shape |
|---|---|---|---|---|
| sensory_grid | terrain_0 .. refractory, unseen (0-12, 19-20, 25) | [7, 7, 16] | | |
| internal_state | | | energy .. carry_5, compass_0..3, recv_energy, recv_units, profile_0 (0-1, 3-10, 54-57, 66-68) | [17] |
| previous_action | | | last_action_0 .. last_action_42, own_utter_0_0 .. own_utter_1_3 (11-53, 58-65) | [51] |
| previous_action_success | | | last_ok (2) | [1] |
| received_symbols | signal_0..3 (0 in parallel mode), msg_0_0 .. msg_1_3 (13-16, 26-33) | [7, 7, 12] | | |
| instrument_readings | assay (34; 0 without an assay profile) | [7, 7, 1] | | |
| visible_artifact_state | bond_fwd, bond_right, mark_1..4 (17-18, 21-24) | [7, 7, 6] | | |

**v4: WorldConfig(m2=M2Config(), m3=M3Config(), m4=M4Config())**: packed grid [7, 7, 36], vec [183]

| field | grid channels (indices) | shape | vec entries (indices) | shape |
|---|---|---|---|---|
| sensory_grid | as v3 (0-12, 19-20, 25) | [7, 7, 16] | | |
| internal_state | | | as v3 (0-1, 3-10, 67-70, 79-81) | [17] |
| previous_action | | | last_action_0 .. last_action_55, own_utter_* (11-66, 71-78) | [64] |
| previous_action_success | | | last_ok (2) | [1] |
| received_symbols | as v3 (13-16, 26-33) | [7, 7, 12] | | |
| instrument_readings | assay (34) | [7, 7, 1] | reading_q_0 .. reading_q_11, reading_neg, reading_bit_0..23 (82-118) | [37] |
| visible_artifact_state | bond_fwd, bond_right, mark_1..4, record (17-18, 21-24, 35) | [7, 7, 7] | read_0_0 .. read_15_3 (119-182) | [64] |

A configuration with `n_symbols = 0` has `received_symbols` ABSENT. A non-world spec (toy FunctionalEnv) maps its
whole grid to `sensory_grid` and its whole vec to `internal_state`.

### 2.4 Isolation: verified data dependencies

`tests/test_v5_isolation.py` traces VecEnv's per-world observation function (`observe` on `public_params` with the
world-side solidity map, or the v3 sensing input) and walks the jaxpr backwards from its outputs (calls are analysed
recursively; loops and conditionals conservatively, so absence is a proof). Measured on this branch:

| configuration | params the learner input depends on | state fields |
|---|---|---|
| v1, v2 | `species_mass` (only through the boolean solidity map, EL-C1) | exactly `env.observe.STATE_KEYS_READ` (+ `STATE_KEYS_READ_V2`) |
| v3, v4 (default profiles) | `species_mass`, `profile_species_mask` (only its effect: zeroed matter channels, v3 4.1), `agent_profile` (public) | the v1-v4 read lists (agent_signal unused in parallel mode) |
| v3 with an assay body | the above + `rx_reactants`, `rx_catalyst`, `rx_delta_e` (the declared assay instrument, v3 4.3) | as v3 |

Never: the world seed, any other law (`species_comp/mu/cond/mobility`, `rx_products`, `rx_activation`, `rx_cond`,
v2 species laws, `vm_material`), the sun and source maps, `tick`, `agent_age`, ledgers, `agent_respawn`. Two further
tests: worlds whose hidden params (every WITHHELD key but the solidity route, the world seed included) are replaced
by random canaries give bit-identical v5 observations; a spy learner under the unchanged FusedTrainer receives only
packed `{"grid", "vec"}` observations and a batch with only `LEARNER_BATCH_KEYS`.

## 3. Action

```python
Action(physical_action_id: int32[...], communication_symbols: int32[..., Bw] | None)
space = env.capabilities.action_space(cfg)   # never a hard-coded count
```

* `physical_action_id` in `0 .. schema.n_actions(cfg) - 1`; `space.names` / `space.kinds` are
  `schema.decode_action` (v1: 22 ids in the default world; v2: 36; v3: 43; v4: 56; docs/ACTION_SPACES.md).
* `communication_symbols`: `Bw = schema.utter_bandwidth(cfg)` positions over `0 .. cfg.n_symbols` (0 = silent) in
  v3 parallel worlds (contract v3 3.3, 3.5); **ABSENT** (`None`) when `Bw = 0`. In v1 / v2 worlds and v3 emit mode
  the channel is the `EMIT(s)` physical action (`space.channel == "emit"`, `space.emit_ids()`); in parallel mode the
  EMIT ids remain valid ids that are charged and fail (ruling L12).
* `space.validate(action)` raises `InvalidAction` for an id outside the range, a non-integer id, a communication
  field in a configuration without one, a missing one where it exists, a wrong `Bw` or a symbol outside `0..S`.
  `space.sample(key, lead_shape)` is uniform over exactly the valid ids (and symbols).
* Mapping to the environment: `VecEnv.step(physical_action_id[B, A])` or `step(physical_action_id,
  communication_symbols)` in parallel worlds (`utter[B, A, Bw]`); `learn.pop.PopLearner.act` already returns
  `(actions, utter)` in this form.

## 4. Transition

### 4.1 Fields

```python
Transition(observation_t, action_t, observation_t_plus_1, declared_reward, terminated, truncated, active)
```

* Batched over actors. `active` (the agent was alive when it acted; VecEnv `info["valid"]`) is the packing mask:
  inactive slots (dead agents, slots awaiting respawn, padding) hold no transition, are never counted as experience
  (section 6) and never enter a loss. `declared_reward` is 0 there.
* `declared_reward`: the experiment's declared signal mode (`env.signals`), nothing else.
* `terminated = active & done & ~horizon_hit` (the agent died, or every agent of its world died);
  `truncated = active & done & horizon_hit` (the world reached the experiment's horizon). `horizon_hit` comes from
  the harness's own world clock (`env.experience.EpisodeClock`, mirroring VecEnv's `t`). Known approximation: an
  agent dying exactly on the horizon tick is reported as truncated (env v1 does not expose alive_next).
* Auto-reset: where `done`, `observation_t_plus_1` is the first observation of the next episode in that slot
  (purejaxrl convention, as VecEnv returns it). The final observation of an ended episode is not exposed by env v1
  (9.3); learners must not bootstrap across `terminated | truncated`.

### 4.2 Packed (fused) form

Jitted learners receive transitions as the batch `learn.train.FusedTrainer` builds: `grid`, `vec` (o_t), `action`,
`reward`, `done` (= terminated | truncated), `valid` (= active), `first` (episode start), the learner's own
`logp`, `value`, `init_hidden`, `last_value`, and the final next observation `last_grid` / `last_vec`
(o_t+1 of row t is row t+1). `env.experience.LEARNER_BATCH_KEYS` is the closed list of allowed keys;
`check_learner_batch` rejects anything else.

### 4.3 Evaluator side

`EvaluatorRecord(info, horizon_hit)`: VecEnv's `info` (`ep_done`, `ep_return`, `ep_len`, `ep_energy_*`,
`ep_react_ok`, `ep_chem_net`, `world_done`, `chem_step`, `born`, `heard_count`, `sent`, `reach`, `trial_done`,
`trial_episode`; `EVALUATOR_INFO_KEYS`) and the episode clock. It feeds accounting, metrics and discovery detection;
it is never passed to `act`, `observe` or `update`.

### 4.3.1 Evaluator-side event stream (lead request for WS-DX / WS-FAM, 2026-12-08)

`VecEnv(..., evaluator_events=True | {"detector": det})` (jax backend, v1 worlds; off by default, nothing computed
then) adds `info["ev"]`: per tick, from the pre-tick state, with the functions and dtypes of the WS-DX rollout engine
(names agreed with WS-DX, `env.experience.EV_*`): `actions, valid, ok, credited, r_star, react_tried, denergy, energy,
pos, dir, carry_units` [B, A] (pos [B, A, 2]); `rx_cell, rx_agent` [B, R]; `slot_world, tick` [B]; with a WS-FAM
mechanism detector (`gen.disc.detect.jax_detector` signature, episode memory zeroed at world resets)
`disc_trigger, disc_observed, disc_stage` [B] and, for a 5-output detector, `disc_agents` [B, A]. The harness writes
it with `env.experience.EvaluatorStream` (an evaluator-private directory, mode 0700: header.json, pool_params.npz,
chunk-NNNNNN.npz with `transition_index` [T, B] = the learner's exact lifetime active-transition count at the start of
each tick, index.jsonl with a sha256 per chunk; append-only). On the fused path the arrays leave the jitted chunk as a
side output (`FusedTrainer(info_sink_keys=("ev",))`; default None = the unchanged computation) and go only to the
writer. Tests: learner inputs (observations, batch keys, parameters, optimiser and recurrent state, actions) are
bit-identical with the stream on and off on the fused training, fused rollout-only and object paths; with events on,
the 300-step world stream still equals the pre-change golden digest.

### 4.4 Trials: k episodes in the same world (lead ruling, 2026-12-08)

`VecEnv(..., trial_episodes=k)` (jax backend, v1 and v3 functional paths; `FunctionalEnv.trial_episodes`): a world
slot whose world resets restarts the SAME pool world from its initial state until it has run k episodes there, then
takes the next pool world. k = 1 (default) is the previous rule with the identical code path (tests: equal step by
step, and 300-step streams bit-identical to the pre-change code, `test_v5_vecenv_golden.py`). With k > 1 the info adds
`trial_done` [B] (the slot's next episode is in another world) and `trial_episode` [B]. Episode boundaries are
unchanged (`done`, terminated / truncated). The harness tells the learner when a trial ends with
`reset_trial_state(mask)` (with k = 1, at every new world); what is reset at an episode end versus a trial end is the
learner's declared policy (e.g. recurrent state every episode, cross-episode memory at trial ends). Phase 2 uses
k = 1; Phases 4-5 and CAM's cross-episode-memory variant use k > 1. The reference backend refuses k > 1.

## 5. Learner protocol (Part III section 4)

### 5.1 Methods (`learners.interface.Learner`)

| method | contract |
|---|---|
| `initialize(config, seed)` | fresh learner; observation layout and action space resolved from `config` |
| `act(observation) -> Action` | one call for every actor (Observation or packed form, leading actor axes); uses the episode starts set by `reset_episode_state` |
| `observe(transition)` | the batched Transition of the last act; only active slots are experience |
| `update(budget) -> UpdateReport` | learns within `UpdateBudget(gradient_steps, training_flops, planning_flops, imagined_transitions, wall_seconds)` (None = the learner's own schedule; bounds are never exceeded); reports `performed`, `gradient_updates`, `consumed_transitions`, `replayed_transitions`, `imagined_transitions`, `training_flops`, `planning_flops`, metrics. An on-policy learner whose budget cannot cover one update discards that rollout and says so (`skipped_reason`, `discarded_transitions`) |
| `save_checkpoint() -> bytes` | every persistent learner variable (weights, optimiser, recurrent state, RNG, memory); deterministic: save, load, save is byte-identical. An on-policy adapter saves only at update boundaries (no half rollout in a checkpoint) |
| `load_checkpoint(bytes)` | validates the header (learner, version, layout, action count, hyperparameters) |
| `reset_episode_state(mask=None)` | the masked actors ended an episode: episode-specific state (recurrent state, episodic memory) is reset per the learner's declared policy; accumulated knowledge is kept |
| `reset_trial_state(mask=None)` | the masked actors ended a trial (section 4.4); default: nothing beyond `reset_episode_state` |
| `set_evaluation_mode(on)` / `evaluation_mode` | frozen evaluation (5.4): act / observe update episode state only |
| `knowledge_state_sha256() -> str` | sha256 of `knowledge_state()` (what a verifier compares before and after a frozen evaluation; through FrozenView too) |
| `knowledge_state() -> bytes` | deterministic bytes of everything evaluation must not change (weights, optimiser, long-term memory, buffers; not episode state, not the action-sampling RNG). The default `save_checkpoint()` is only right for learners without episode state |
| `describe_architecture() -> dict` | `ARCHITECTURE_KEYS`: `learner`, `contract_version`, `declared_priors`, `parameter_count`, `external_memory` {kind, bytes, ...}, `training_mechanisms`, `compute_counters` (`COMPUTE_COUNTER_KEYS`: gradient_updates, replayed_transitions, imagined_transitions, training_flops, planning_flops, inference_flops), `capabilities`, `trains` |

### 5.2 Optional capabilities

`predict_future(observation_history, candidate_action_sequence, horizon)`, `predict_action_effect(observation,
action)`, `plan(observation, budget)`, `propose_goal(observation)`, `discover_skill(trajectories)`,
`consolidate(budget)`. A learner declares what it implements in `capabilities()` (a subset of
`OPTIONAL_CAPABILITIES`); model-free learners declare none. `call_capability(learner, name, ...)` returns
`CapabilityResult(status)`:

* `unavailable`: not declared (nothing is called; the default methods raise `CapabilityUnavailable`);
* `failed`: declared, and the call raised (a declared capability raising `CapabilityUnavailable` is an
  inconsistent declaration and counts as failed);
* `ok`: declared and returned a value (its scientific validity is judged by the evaluator, not here).

### 5.3 Fused path (batched, jitted)

A learner whose acting and update are pure JAX functions returns a `FusedCore` from `fused_core()`: the functional
API of `learn.base.LearnerBase` (`init`, `initial_hidden(n)`, `policy_params`, `policy_step(params, hidden, obs,
first, key)`, `policy_value`, `update_ex(params, opt_state, extra, batch, rng)`, `init_extra`, `store_extra`,
`save`, `load`, `trains`). The harness (`benchmarks.runner.FusedRunner`) compiles rollout and update into one jitted scan over
all actors of all worlds: for a training learner it runs `learn.train.FusedTrainer` itself (so the numerics are those
of the existing path, bit for bit; tested), for a non-training learner a rollout-only scan built from
`learn.train.make_rollout`. There is no per-action Python. Learners without a fused core run through the object path
(`benchmarks.runner.ObjectRunner`: one batched `act` / `observe` / `update` call per environment step for all actors).
Adapters of the existing learners: `learners.baselines.RandomLearner` (uniform over the valid ids; symbols too in v3
parallel worlds, object path), `FrozenLearner` (learn.ppo_rnn.Frozen: RecurrentPPO's initial weights for the same seed,
never updated), `ConstantLearner` (scripted Track D diagnostic, e.g. WAIT-only), `learners.ppo_adapter.RecurrentPPO`
(learn.ppo_rnn.PPORNN). A v5 checkpoint (`crucible6.learner_checkpoint/v5`) wraps the core's own `save` bytes with
the adapter header, action-sampling key, pending episode starts and accounting meta (lifetime experience).

Checkpoints and evaluation (Part III 12). The harness checkpoints at the log-spaced cumulative real-transition budgets
1e3, 3e3, ..., 1e8 (`step_accounting.LOG_BUDGETS`), cut to the run's maximum and, with a wall limit, to the
throughput measured after warm-up (a `schedule` record lists the censored budgets): at the first chunk boundary whose
cumulative count reaches a budget (the exact count is recorded; budgets reached in the same chunk share one
checkpoint), plus the initial and final states. The granularity is one chunk (chunk x T x actors slot-steps); budgets
below one chunk are served by the first chunk's checkpoint and recorded with its actual count.

Measured throughput (development measurement, 2026-12-08, `python -m crucible6.benchmarks.runner throughput`):
ladder level-0 worlds (`ladder.level_cfg(0)`, 64-world training pool, `ladder.train_seeds`, never sealed), 64 world
slots x 4 agents = 256 actors, T = 64, chunk = 5, viability signal, horizon 512, 8 logical CPUs (taskset 28-31,84-87,
4 physical cores), one XLA host device, XLA_FLAGS `--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8`,
150 s wall limit per learner. Steady state = active transitions per second of chunk wall time after the first
(compiling) chunk; checkpoints are excluded from it.

| learner | steady active transitions / s | first chunk incl. compile (s) | active transitions in 150 s | process CPU s | peak RSS |
|---|---|---|---|---|---|
| RandomLearner | 19,183 | 8.2 | 2,779,329 | 428 | 0.47 GB |
| FrozenLearner (L1-A network, conv 16, GRU 128) | 10,812 | 11.6 | 1,575,471 | 503 | 0.65 GB |
| RecurrentPPO (L1-A hyperparameters, no lr annealing) | 3,155 | 39.4 | 459,613 | 569 | 1.32 GB |

At these rates on this lane, 1e6 real transitions cost about 5.3 min (PPO), 1e7 about 53 min and 1e8 about 8.8 h per
learner seed; the 1e8 budget is reachable for a few seeds only. Run records:
/workspace/crucible6-runs/li/throughput/throughput-{random,frozen,ppo}-L0-*/run_record.jsonl.

### 5.4 Frozen evaluation

Lead ruling (2026-12-08): the declared reward is the learner's own training signal, so a learner that takes the
previous reward as an input (CAM does) receives it identically in training and in frozen evaluation.

* `FrozenView(learner)` switches the learner to evaluation mode and forwards `act`, `observe`, `reset_episode_state`
  and `reset_trial_state`; under it they update episode state only (recurrent state, per-episode memory,
  previous-reward inputs): no weight or optimiser update, no replay / buffer insertion, no long-term memory write. It
  blocks `update`, `load_checkpoint`, `consolidate`, `discover_skill`, `initialize`, `set_evaluation_mode` and
  attribute writes (`EvaluationViolation`); `close()` leaves evaluation mode.
* `benchmarks.runner.FrozenEvaluator(fe_eval, make_learner, path="auto"|"fused"|"object")`: every evaluation
  rollout uses a FRESH learner loaded from the checkpoint bytes (nothing persists across evaluation rollouts or flows
  back into training); `knowledge_state()` must be byte-identical after the rollout (`EvaluationViolation`
  otherwise). Object path: FrozenView act / observe / episode and trial resets every step, exactly as in training;
  fused path: a jitted rollout given only the policy params of the fused core (a fused core keeps all episode state in
  its recurrent state). With trials the default rollout is k x horizon steps and the metrics cover each world slot's
  first trial, overall and per episode index. Evaluation transitions are counted separately (section 6).
* Tests (`test_v5_trials_eval.py`): weights and optimiser state bit-identical before and after an evaluation with
  observe forwarded, no buffer insertion, recurrent state does move; a previous-reward learner chooses identical
  actions in training and in evaluation while its persistent log grows only in training; a learner that learns
  during evaluation is caught.

## 6. Experience and compute accounting definitions (Part III section 11)

* A **real transition** is one active agent taking one action and receiving its resulting observation:
  `agent_environment_transitions = sum(active)`. Dead agents, slots awaiting respawn and padding are not counted.
  64 worlds x 4 active agents x 1,000 ticks = at most 256,000.
* `environment_ticks`: world-slot steps (B per batched step), counted separately.
* `evaluation_transitions` / `evaluation_environment_ticks`: frozen-evaluation experience (never training data).
* `imagined_model_transitions`: steps of a learner's internal model rollouts; never real experience.
* `replayed_transitions`: re-presentations of already-observed real transitions to an update beyond their first use
  (replay buffers; for PPO, the `update_epochs - 1` extra passes over each rollout batch). Never new experience.
* `gradient_updates`: optimiser steps (PPO: `update_epochs x n_minibatches` per update).
* `training_flops`, `planning_flops`, `inference_flops`: estimated where measurable (the method is recorded with
  the number), otherwise null; replay, imagination and planning are included in compute.
* `cpu_seconds` (process user + system), `gpu_seconds` (0 when no GPU device exists in the process, else measured
  or null), `wall_clock_seconds`, parameter count and peak RSS.
* Experience is reported as **lifetime** (all environmental experience of this learner's weights, across worlds and
  runs), **current world** (since it entered the current world distribution), with **prior environmental
  experience** (inherited from a loaded checkpoint) and **pretraining** (data outside Crucible; none for Track A)
  kept separate.

Implementation: `benchmarks.step_accounting` (StepCounters, ExperienceLedger, budgets, run record) and
`benchmarks.compute_accounting` (ComputeMeter, XLA-cost-analysis FLOP estimates). On the fused path active counts are
exact (FusedTrainer's float32 `valid_frac` x T x N is an exact integer for T x N < 2^22, checked; the rollout-only scan
returns the integer); terminated / truncated are split on the object path only (null on the fused path).

## 7. Run records

One append-only, versioned JSONL file per run (`schema: "crucible6.run_record"`, `schema_version`), records typed
`run_start`, `progress`, `checkpoint`, `evaluation`, `run_end`, `failure`; fields of Part IV 26.1 that are not
measured by a run are present as null with status `NOT_MEASURED`, never estimated. Every line carries `seq` and
`prev_sha256` (sha256 of the previous line), so edits, removals and truncation are detected (`read_run_record`).
Lead ruling (D6-88 follow-up): there is one telemetry schema, `crucible6.telemetry` (WS-OBS), whose v1 is this
harness's original record and v2 adds optional fields. The harness writes through `crucible6.telemetry.RunRecordWriter`
(schema_version 2, every record validated, flock, hash chain, NOT_MEASURED convention); `benchmarks.step_accounting`
re-exports `RunRecordWriter`, `read_run_record` and the schema names. Every run declares `RunConfig.experiment_id`
(required) and its phase (`development`, or `confirmatory` with `registry_entry`); run_start carries
`experiment_id`, `phase`, `registry_entry`, `track` (from the declared priors) and `world_distribution`.

## 8. Tests (this contract)

| test file | what it shows |
|---|---|
| test_v5_observation.py | partition of the packed layout by the seven fields on 8 configurations (v1-v4, ladder level 0, silent, hear-far + assay); config-resolved shapes; ABSENT rules; disjoint rules; bit-exact round trip (numpy, jax, jit); rejection of extra keys and absent fields; equality with VecEnv's observations and the world's agent values |
| test_v5_actions.py | ids, names, bandwidth and costs from the configuration (v1-v4); known counts (22 / 36 / 43 / 56); validation of ids and symbols; uniform sampling over exactly the valid ids; the environment accepts validated actions |
| test_v5_isolation.py | data-flow audit with positive controls (section 2.4); canary indistinguishability of hidden params and world seed; spy learner on the unchanged FusedTrainer; no world-side or evaluator import in `crucible6.learners` |
| test_v5_harness.py | wrapped PPO bit-identical to FusedTrainer (params, optimiser, RNG, whole carry) with frozen evaluations interleaved; chunking does not change numerics; byte-identical save / restore / save for random, frozen, PPO and identical acting after restore; every PPO update changes parameters (fused and object paths), the frozen control never does; update budgets respected; frozen evaluation cannot change weights or memory (FrozenView, serialisation check, a cheating learner caught); evaluation transitions separate; log-spaced checkpoints at the first reaching boundary; lifetime experience carried by checkpoints across worlds; throughput cut records censored budgets |
| test_v5_trials_eval.py | lead rulings of 2026-12-08: k = 1 trials equal the old rule step by step; k = 3 trials repeat the same world (hand-checked slot worlds, trial flags, restart observation); reset_trial_state at trial ends; FrozenView forwards observe with weights / optimiser bit-identical; previous reward identical in training and evaluation; FrozenEvaluator object and fused paths, fresh learner per rollout, cheating learner caught; first-trial metrics per episode index |
| test_v5_evaluator_stream.py | stream names equal WS-DX's; values agree with the world, the info and the learner's own observation; learner inputs bit-identical with the stream on and off (three paths); no stream key in a learner batch; exact transition indices, sha256-indexed append-only files, mode 0700; detector hook (4 and 5 outputs) and its episode memory; v1 / jax only; knowledge_state_sha256 |
| test_v5_vecenv_golden.py | 300-step VecEnv streams (v1 and v3, resets and pool cycling) bit-identical to the pre-change code (digests from 8004e13fb), with and without `trial_episodes=1`; k = 2 changes the stream |
| test_v5_accounting.py | exact counts equal a hand count (52 active transitions, 8 inactive slot-steps, 20 ticks, 6 episodes, 5 terminated, 1 truncated) on both paths; PPO gradient-update, replay and FLOP arithmetic; CPU / wall / RSS / GPU counters; ledger lifetime vs current world vs prior; budget schedule; run record append-only, hash-chained, tamper-evident, resumable; capabilities ok / unavailable / failed; describe_architecture of every adapter; v3 parallel random symbols |

## 9. Open questions and known limitations

1. Process isolation (E11-grade: separate uid, jail) is unchanged by v5; v5 states what may cross the boundary,
   `crucible6.iso` enforces it for jailed runs.
2. v3 parallel worlds: `learn.pop.PopLearner` already acts with `(actions, utter)`; a v5 adapter and fused harness
   path for factorised action + symbol heads is not yet implemented (FusedTrainer has a single action head).
3. The final observation of an ended episode is not exposed by env v1 (auto-reset). Learners needing it (truncation
   bootstrapping, some world models) need an env extension (e.g. an evaluator-free `final_obs` output); proposed,
   not done.
4. Death on the horizon tick is labelled truncated (4.1).
5. Classification choices in 2.1 (heat_here, compass, received gifts, record reads) are WS-LI's reading; the lead may
   rule otherwise without any change to the packed layout.
