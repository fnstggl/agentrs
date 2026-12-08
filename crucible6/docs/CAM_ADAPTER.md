# CAM adapter (WS-CAM, Phase B)

The real CAM baseline chosen in `docs/CAM_AUDIT.md` is the pure-CAM superlearner core `agentrs.sl` at `190daabe6`.
This document is how it is connected to Crucible's v5 learner protocol, and every modification that needed.

* Code:
  * `src/crucible6/learners/cam_adapter.py`: `CamAdapter`, `VARIANTS`, `ABSENT_MECHANISMS`, `MODIFICATIONS`;
  * `src/crucible6/learners/cam/`: `sl_import.py`, `codec.py`, `util.py`, `vendor/`.
* Tests: `tests/test_cam_adapter.py`, `tests/test_cam_adapter_vendor.py`.
* Branch: `c6/cam-1`.

**Status: development.**

* `c6/cam-1` is rebased onto WS-LI's pushed v5 contract, `origin/c6/li-1` 2442e0a46
  (`docs/INTERFACE_CONTRACTS_v5.md`).
* `CamAdapter` subclasses `learners.interface.Learner`. It returns `env.capabilities.Action`, validated by the
  configuration's `action_space`, and `interface.UpdateReport`.
* It reads observations through `env.observation.ObservationLayout`, which takes the packed form or the seven named
  fields.
* The tests use `env.experience.split_step` / `EpisodeClock` as the object-path harness and
  `validate_architecture_description`, `call_capability` and `FrozenView` from the contract.
* No discovery or benchmark result exists yet.

## 1. How CAM's code gets in: a verbatim copy, pinned

The six files of `src/agentrs/sl/` that the core needs are copied byte for byte from commit
`190daabe6d2ea901df42c73c401ea16e0e9d93cc` into `learners/cam/vendor/agentrs/sl/`:

* `__init__`, `world`, `featurize`, `model`, `runner`, `learner`.

Not copied:

* `train.py`, the trainer and queue for the original worlds;
* `worlds/`, the original world adapters.

`vendor/VENDOR.json` records each file's source path, sha256, size and git blob id.

* `sl_import.load()` verifies every hash at import. It refuses a foreign `agentrs` package. It puts the vendor
  directory on `sys.path` only while importing, and checks that each module came from the vendor directory.
* `tests/test_cam_adapter_vendor.py` compares the bytes with `git show 190daabe6:src/agentrs/sl/*.py` whenever the
  commit is reachable.

**Why a verbatim copy rather than an import from the read-only worktree.**

* A worktree path such as `/workspace/agentrs-wt-c6-cambase` exists on one machine. A Crucible run must reproduce
  from the repository alone, on any host and in CI, so a dependency on a machine-local path is not acceptable.
* The copy is pinned three ways, by commit, sha256 and git blob, and is never edited.
* `describe_architecture()["source"]` reports the commit and hashes.
* The read-only worktree remains the reference used for the audit and for running sl's own tests.

The vendored code imports only `numpy`, `torch` and the standard library. `torch==2.14.1+cpu` is already in the
committed Crucible lockfile (`docs/env/requirements-crucible-venv.txt`). No new venv was needed and nothing was
installed anywhere.

## 2. What is CAM's own and unchanged

| CAM part | vendored code | used by the adapter as |
|---|---|---|
| network | `model.py` `SLCore` (perception, belief GRU, episodic memory, skills, pointer policy, value, world-model ensemble) | built from `configs/sl/base.yaml`'s `model` section |
| featurizer | `featurize.py` `featurize`, `collate`, `label_ids` (hashing) | applied to the `Obs` the codec builds |
| resets / modes | `runner.py` `apply_resets`, `uses_memory`, `learner_discount` | called exactly as `Runner` calls them |
| reward contract | `world.py` `RewardContract` | native-only weights (section 3.6) |
| learner | `learner.py` `PPO` (segment replay, GAE, clipped PPO, world-model loss, Adam) | `update()` calls `PPO.update(segment)` unchanged |
| decision procedure | `runner.py:177-268` (`Runner._act`) | `CamAdapter._decide` reproduces it line for line for one decision of every actor |
| consequence half | `runner.py:278-342` | `CamAdapter.observe` / `_commit` |
| bootstrap values | `runner.py:365-381` (`Runner.bootstrap_values`) | `CamAdapter._boot` |

### Why the decision procedure is reproduced rather than called

`Runner._act` owns the world: it observes, decides, executes, advances time and reads consequences in one call. In
Crucible the harness owns the world. The decision half therefore runs in `act()` and the consequence half in
`observe()`.

### Exactness of the split

The learner replays every segment from its stored start state with its own code. Before any gradient step it must
reproduce the logged log-probabilities. sl's `mismatch` statistic measures this.

| check | mismatch |
|---|---|
| unit test | < 1e-4 |
| adapter in a real Crucible VecEnv | 4.0e-8 |
| sl's own Runner, same machine | 4.0e-8 |

## 3. Disclosed modifications

`describe_architecture()["modifications"]` returns the same list.

### 3.1 Observation encoder: no change to the network; a world-adapter codec

sl never reads raw arrays. A world adapter builds an `Obs`, as Melting Pot's did with its 2x2-RGB image cells.
`learners/cam/codec.py` `ObsCodec` uses only the packed v5 observation `{"grid", "vec"}` and the configuration's public
layout (`schema.obs_grid_channels`, `obs_vec_fields`, `obs_shapes`).

**Grid to image cells.**

* sl's image pathway takes cells of exactly 12 uint8 features (`featurize.py:16` `CELL_F`, `model.py:68`).
* Each window cell's C channels are split into P = ceil(C / 12) pages. The V·V·P (cell, page) items go in row-major
  order on the smallest G x G grid with G² ≥ V·V·P. Unused items are 0.
* sl's position embedding is a free learned vector per index (`model.py:69`), so the layout adds no spatial prior.
  This applies both to the original 2-D layout and to this one.
* Values are quantised to 8 bits, round(255·clip(x, 0, 1)). Crucible's grid channels are normalised to [0, 1]; the
  adapter counts saturated values (`grid_values_saturated`). There were none in the measured run.
* The sizes:

  | layout | C | P | G | image cells |
  |---|---:|---:|---:|---:|
  | v1 default (V = 7) | 17 | 2 | 10 | 100 |
  | v2 | 25 | 3 | 13 | 169 |
  | v3 parallel | 35 | 3 | 13 | 169 |
  | v4 | 36 | 3 | 13 | 169 |

* A layout needing G > 16, sl's `SLConfig.grid`, is refused with `UnsupportedLayout`. It is never truncated.

**Vec to named numbers.**

* Each field name is hashed and its value gets symlog / Fourier features.
* `last_action_*` and `own_utter_*` are not passed as numbers, because sl feeds the previous action to the belief
  itself, as the label embedding of the chosen action (`model.py:195` `prev_a`). That carries the same information.
* sl reads at most 48 numbers. Further fields go, in order, into 16-feature entities `vec_block_j`. Only v4
  reaches that: 183 vec fields give 48 numbers + 5 entity blocks, after excluding `last_action_*` / `own_utter_*`.

**Goal.** sl's goal input is a constant empty `Obs`, because Crucible gives no task description. The world-family
token is the constant string `crucible6`. It is the same for every world and carries no information.

### 3.2 Action head: no change to the network; labels from the configuration

The pointer head scores hashed label embeddings, so new worlds need no new output layer (`model.py:131-133`,
`runner.py:216-268`). `ActionCodec` resolves the labels from `schema.action_factors(cfg)`:

* **Up to 24 ids and no parallel symbol channel** (v1 default: 22 ids): one sl "discrete" space with one label per
  physical id.
* **Otherwise** (v2: 36 ids; v3 parallel: 43 ids + 2 symbol positions): sl's own "sequential" grammar of slots.
  * The slots are the action type, then its argument when the type has more than one id, then one slot per symbol
    position over 0..S.
  * sl's `MAX_CAND = 24` (`featurize.py:17`) limits each slot to 24 choices.
  * Every completed sequence maps to exactly one valid v5 action; tested for every id.
  * This changes how the action probability factorises (type × argument), which is a mild structural prior. sl
    already used slots for compositional actions.

### 3.3 Symbol head: none added

In v1 / v2 worlds and v3 emit mode, `EMIT(s)` is a physical id and `communication_symbols` is absent. In v3
parallel-channel worlds the symbols are extra grammar slots (3.2). Their label embeddings are part of the action
embedding that enters the belief and the world model, as for any multi-slot sl action.

### 3.4 Trials of one episode

* sl's base learner ran trials of 3 episodes of the same world, with memory kept across them (mode full).
* A Crucible learner cannot know whether its next episode is the same world, so `trial_episodes = 1`: belief and
  memory are cleared at every episode start, as sl clears them at a trial start.
* A harness that runs same-world trials can set `trial_episodes` and call `reset_episode_state` only at trial
  boundaries.
* With trials of one episode, CAM-no-cross-episode-memory and CAM-trial-objective are identical to the baseline.

### 3.5 Segments of active transitions

sl collects lock-step segments, T = 32 steps x every stream. Crucible agents die and their slots stay inactive until
the world resets, and the v5 contract counts only active transitions. So:

* **Inactive slots.** A slot that turns out inactive in `observe()` is rolled back: belief, memory, skill and pending
  flags return to their state before `act()`. It contributes no transition.
* **Chunks.** Each actor collects its own 32-step chunk of active transitions. The chunk keeps its starting state,
  which is exactly sl's `pre` state, after resets. It also keeps the boundary state for the bootstrap value.
* **Update cadence.** An update runs when as many complete chunks exist as there are actors. That is the same amount
  of data as sl's segment with that many streams, and identical when nothing dies. The rows go to `PPO.update`
  unchanged.
* **Data per update.** At 64 actors it is 2,048 transitions and 4 gradient steps (2 epochs x 2 minibatches of 32
  rows).
* **Dead actors.** One actor may contribute consecutive chunks while others are dead. PPO treats rows as independent
  streams, so this is valid; the row's start state is its collection-time state.

### 3.6 Reward contract: declared reward only

sl's `RewardContract` adds verifier progress shaping, a success bonus and violation costs from `evaluate_goal`. No
verifier output may reach a Crucible learner, so the weights are those sl used for Melting Pot: native 1, success 0,
shaping 0, violation 0, time cost 0, γ 0.99. The reward is the harness's declared reward, nothing else.

### 3.7 Smaller items

* **Episode cap.** sl's `max_episode_steps` cap (2000) is an environment rule there. Crucible's horizon applies here.
* **RNG.** The model is built and sampled under an adapter-owned torch / numpy RNG stream (`util.OwnRNG`); sl itself
  seeded the global generators after building the model. This gives reproducibility and byte-identical checkpoints
  without touching other code's RNG.
* **`act()` with no `observe()` in between**, which can happen under frozen evaluation. The step is committed with
  reward 0 and is not recorded as experience (`acts_without_observe` counter). Under such an evaluation sl's
  previous-reward input is 0. This is worth agreeing with WS-LI.
* **Threads.** `torch.set_num_threads(8)` in `initialize`, a process-global setting.
* **CPU only.** `initialize` raises if CUDA is visible.

## 4. The v5 protocol

| v5 | CamAdapter |
|---|---|
| `initialize(config, seed)` | builds the codecs from the configuration's public layout, `SLCore`, `PPO` and the reward contract |
| `act(observation)` | packed `{grid, vec}` (checked by `ObservationLayout.check_packed`) or a v5 `Observation` (merged by the layout) → `env.capabilities.Action(physical_action_id[...], communication_symbols[..., Bw] or None)` with the observation's leading axes, validated by `action_space(cfg).validate` before it is returned |
| `observe(transition)` | reads only `declared_reward`, `terminated`, `truncated` (both end the episode, as sl ends one on timeout), `active` and `observation_t_plus_1` (bootstrap input) |
| `update(budget)` | sl's PPO on the complete chunks; honours `budget.gradient_steps` (skips rather than exceed it) |
| `save_checkpoint` / `load_checkpoint` | section 6 |
| `reset_episode_state(mask)` | marks those actors for a new trial at their next decision (sl's reset: belief, memory, skill, previous action and reward); keeps weights, optimiser and collected chunks |
| `describe_architecture()` | WS-LI's `ARCHITECTURE_KEYS`, plus source, variant and hypothesis, absent mechanisms, modifications, codecs and hyperparameters |
| `capabilities()` | `{"predict_action_effect"}` |

## 5. Variants (switches, each with a hypothesis)

Prior evidence is cited from `docs/superlearner.md` (feat/superlearner b9f5e30be) unless noted.

| variant | switch | hypothesis | prior evidence |
|---|---|---|---|
| CAM-baseline | none | reference: the unmodified core | CAM_AUDIT section 5 |
| CAM-no-world-model | `wm_coef: 0` | the world-model auxiliary loss shapes the representation; without it discovery needs more environment steps | sl A_NPV_nowm transfer −0.352 (n = 1, not separable from seed noise); CAM 6.1 world-model loss +0.127 over its own ablation |
| CAM-no-episodic-memory | `mode: gru` | the key/value memory lets CAM use earlier evidence without gradient steps; without it within-episode adaptation and discovery are slower. This is CAM's only external memory, so it is the directive's CAM-no-continual-memory | A_NPV_gru −0.203 (n = 1) |
| CAM-no-cross-episode-memory | `mode: episode` | carrying belief and memory across a same-world trial helps; identical to baseline at `trial_episodes = 1` | A_NPV_episode +0.015 (n = 1) |
| CAM-no-skills | `model.skills: 1` | learned skills speed discovery of multi-step mechanisms | amendment 4: no skills better at 150 k; A_NPV_noskill −0.066; skills measured near-inert |
| CAM-no-adaptation | `mode: none` | the recurrent belief matters under the egocentric window | sl's own "none" evaluation control |
| CAM-trial-objective | `learner.episode_returns: false` | trial-level returns credit information gathering; identical to baseline at `trial_episodes = 1` | amendment 4: slowed mastery |

**Mechanisms that do not exist, so their ablations do not exist** (`ABSENT_MECHANISMS`; asking for them raises):

* CAM-no-planning: sl has no planner.
* CAM-no-causal-prediction: the world model is the only action-conditioned predictor, so its ablation is
  CAM-no-world-model.
* No intrinsic reward and no goal proposal.
* No lifelong external memory.

`CAM-improved-*` variants come only after the baseline has results, each as a registered hypothesis (CAM_AUDIT
section 9).

## 6. Checkpoints

`save_checkpoint()` writes msgpack with sorted keys (`learners/cam/util.py` `pack`) of:

* a JSON header: variant, adapter version, vendored commit and sha256, configuration, codec descriptions, seed;
* every parameter;
* Adam's state;
* the adapter-owned torch / numpy RNG states;
* every actor's belief, memory, skill, pending flags and episode counters;
* the discount reference;
* the counters;
* every open and complete chunk with its states;
* a pending acted-but-unobserved step.

Save → load → save is byte-identical, including from a learner with a different seed. Both learners then act
identically (tested). Loading refuses a checkpoint whose variant, configuration, layout or vendored code differs.

## 7. Accounting

`describe_architecture()["compute_counters"]`:

| counter | what it counts |
|---|---|
| `gradient_updates` | Adam steps |
| `replayed_transitions` | presentations beyond first use (contract v5 section 6). Rows x T are counted around every call of sl's `_replay` without changing it, minus the update's consumed transitions; for PPO that is the second epoch, unless target KL stops it |
| `imagined_transitions` | 0 |
| `planning_flops` | 0 |
| `training_flops`, `inference_flops` | exact counts of matmul, attention and encoder-layer FLOPs (forward and backward), from a torch dispatch-mode counter. It covers torch's registry plus the CPU SDPA and `nn.TransformerEncoderLayer` fast-path kernels; the two code paths count identically (tested). Elementwise ops are not counted |

Also reported:

* `observed_transitions`, `decisions`, `inactive_rollbacks` and `acts_without_observe`;
* external memory in bytes: per-actor belief + episodic memory of about 200 KB, and the experience buffer.

## 8. Isolation

* `act()` accepts only `{grid, vec}` with the layout's shapes. Any extra key, such as params, state, seed or info,
  raises.
* `observe()` reads only the transition fields listed in section 4. The test uses an object that raises on anything
  else.
* The adapter and codec import only `crucible6.schema`, `crucible6.config` and WS-LI's v5 modules. They never mention
  hidden parameters or the evaluator; this is a static test.
* Hidden laws reach CAM only through observations. Two worlds with the same state but different hidden chemistry
  give identical CAM inputs and, under the same seed, identical decisions (tested).
* No live-CAM code, harness, network, browser, account, authorisation or credential is imported or referenced. The
  vendored files are pure torch. The adapter never builds a pretrained backbone.

## 9. Compute and resources (development measurement, CAM_AUDIT section 6)

Default v1 world, 64 actors, CPU lane 32-35/88-91, 8 threads:

| quantity | value |
|---|---|
| inference | 0.19 GFLOP and 1.6 ms per decision |
| update | 1.17 GFLOP and 14 ms per learned transition |
| throughput | about 60 environment steps / s per lane |
| peak RSS | 4.1 GB |

## 10. Tests

All tests run on CPU.

`tests/test_cam_adapter_vendor.py` (4):

* manifest and hashes;
* bytes equal the git objects of `190daabe6`;
* modules load from the vendor directory;
* tampered or foreign code is refused.

`tests/test_cam_adapter.py` (18):

* `describe_architecture` reports priors, parameter count (25,521,102 at the baseline configuration), memory, compute
  and capabilities;
* variants are switches with hypotheses, and absent mechanisms are refused;
* `act()` accepts only the packed observation;
* hidden laws reach CAM only through observations;
* `observe()` reads only the transition fields;
* the adapter imports no world or evaluator internals;
* action validity for v1-discrete (22 ids), v2-sequential (36), v3-parallel-symbols (43 + 2 symbols) and v4 (56 + 2):
  every id round-trips and acted ids and symbols pass `action_space(cfg).validate`;
* frozen evaluation from checkpoint bytes through `FrozenView`: it acts and resets; observe and update raise; no
  weight changes and no experience is collected;
* the observation codec is lossless up to 8-bit quantisation;
* parameters change under update with exact replay, and a frozen control does not change them;
* the gradient-step budget is respected;
* an inactive actor is rolled back and is not experience;
* checkpoints are byte-identical and resume exactly;
* `predict_action_effect` has no side effects;
* the FLOP counter sees both code paths.

The learning tests use a small CAM configuration (d = 32) for speed. The parameter-count and FLOP tests build the
full baseline configuration.

## 11. Open issues

1. **WS-LI's harness runner** (`benchmarks.runner`, not yet pushed). CAM runs on the object path: it is torch, so it
   has no `fused_core`.
   * The frozen-evaluation rule, previous reward 0 when `observe` is blocked (section 3.7), should be agreed with
     WS-LI.
   * v3 parallel worlds: the contract (9.2) has no harness path yet for factorised action + symbol heads. CAM already
     emits both.
2. **Benchmark on Family A** once WS-FAM calibrates it: CAM-baseline vs random vs recurrent PPO, at least 5 seeds.
   Phase 2 must be registered in EXPERIMENT_REGISTRY.json first.
3. **Throughput.** About 60 steps/s per lane limits CAM to about 1e6 steps per seed per 5 h. Matched-compute
   comparisons will show this cost.
