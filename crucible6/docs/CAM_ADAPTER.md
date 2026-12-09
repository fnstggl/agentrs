# CAM adapter (WS-CAM, Phase B)

The real CAM baseline chosen in `docs/CAM_AUDIT.md` is the pure-CAM superlearner core `agentrs.sl` at `190daabe6`.
This document is how it is connected to Crucible's v5 learner protocol, and every modification that needed.

* Code:
  * `src/crucible6/learners/cam_adapter.py`: `CamAdapter`, `VARIANTS`, `ABSENT_MECHANISMS`, `MODIFICATIONS`,
    `ADAPTER_VERSIONS`;
  * `src/crucible6/learners/cam/`: `sl_import.py`, `codec.py`, `util.py`, `fastpath.py`, `vendor/`.
* Tests: `tests/test_cam_adapter.py`, `tests/test_cam_adapter_vendor.py`, `tests/test_cam_adapter_chunks.py`,
  `tests/test_cam_perf.py`.
* Branches: `c6/cam-1` (adapter), `c6/cam-2` (speed), `c6/cam-3` (exact fast path), `c6/cam-4` (adapter 6.0,
  section 3.5).
* **Adapter version: 6.0** (epoch-aligned segments, section 3.5). The Phase 2 development pilot
  (c6-phase2-dev-pilot-1) ran adapter 5.0, whose rows go stale after deaths (defect C6-CAM-1). 5.0 stays selectable
  only to reproduce that pilot. Results of the two versions are not pooled.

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

### 3.4 Trials of one episode (lead ruling: Phase 2 uses one-episode trials)

* sl's base learner ran trials of 3 episodes of the same world, with memory kept across them (mode full).
* A Crucible learner cannot know whether its next episode is the same world, so `trial_episodes = 1`: belief and
  memory are cleared at every episode start, as sl clears them at a trial start.
* **Harness-driven trials.** For WS-LI's k-episode same-world trials (Phase 4/5), set `trial_episodes: null`. Then:
  * `reset_episode_state(mask)` starts an episode inside the trial (sl's `newep`: previous action and reward
    cleared, belief and memory carried);
  * `reset_trial_state(mask)` starts a trial (sl's trial start: belief, memory and skill cleared). It also marks the
    last recorded step as the trial's end, which is sl's `trial_end` and cuts the bootstrap of the trial objective.
* With `trial_episodes = 1`, `reset_episode_state` is `reset_trial_state`.
* With trials of one episode, CAM-no-cross-episode-memory and CAM-trial-objective are identical to the baseline.
  They are declared so and are not run in Phase 2 (lead ruling).

### 3.5 Segments of active transitions (adapter 6.0; defect C6-CAM-1 in 5.0)

The adapter has two selectable segment-collection versions, `CamAdapter(..., adapter_version=...)`:

| version | status | rule |
|---|---|---|
| **6.0** | default, the CAM-baseline adapter from c6/cam-4 on | epoch-aligned segments (3.5c) |
| 5.0 | only to reproduce the Phase 2 development pilot (c6-phase2-dev-pilot-1) | per-actor chunks carried across updates (3.5b) |

The version is part of the learner's identity, not of its configuration: it is in the checkpoint header (5.0 keeps the
pilot's header value `adapter_version: 1`, 6.0 writes `"6.0"`), in `describe_architecture()["adapter_version"]` and
`["segment_collection"]` (hence in every run record's `run_start.architecture`), and in every update's metrics. A
learner refuses a checkpoint of the other version, so results of the two are never pooled silently.

#### 3.5a What the original does (sl at 190daabe6; ground truth)

Read from the vendored files (`learners/cam/vendor/agentrs/sl/`) and, read-only, `git show 190daabe6:src/agentrs/sl/train.py`
(not vendored).

1. **The loop.** `SLTrainer.train_iter` (train.py:420-444) is `seg = self.runner.collect(c.seg_len)` with the model in
   eval mode (427-429), then `stats = self.learner.update(seg, ...)` in train mode (430, 438). `seg_len` is 32
   (configs/sl/base.yaml). One `Runner` lives for the whole run (train.py:265, 422-425): the next segment continues
   the same worlds and recurrent state. Every iteration counts `seg_len x runner.n` interactions (440).
2. **A segment is lock-step.** `Runner.collect(T)` (runner.py:354-363) calls `_act` T times. Each `_act` makes one
   decision for **every** stream (runner.py:179, `index` over all streams; 272-275 executes all of them). sl has no
   inactive stream: every stream decides at every step. The segment is `T` steps x `n` streams, plus:
   * `start`: the state before the first decision, after its resets (`pre`, runner.py:189-194);
   * `boot`: the value of each stream's next state under the same weights, zero where the next decision starts a new
     trial (`bootstrap_values`, runner.py:365-381).
3. **Episode ends inside a segment.** A stream is not cut at an episode end; it continues into the next episode in
   the same segment.
   * A world ends its episode when every controlled agent reports done in the same step (runner.py:309-316). In a
     multi-agent world where only some agents are done, nothing is reset (`continue`, runner.py:315-316), and the
     done agents' streams keep acting in the running world.
   * When the episode ends, the next trial is a new task (`pending_reset` + `pending_newep`, runner.py:325-337) or the
     next episode of the same task (`reset_world`, `pending_newep`, runner.py:338-342).
   * The reset is applied at the stream's next decision, inside the segment, by `apply_resets` (runner.py:186-189,
     420-430), and recorded as that step's `newtrial` / `newep` flags (runner.py:346). The learner's replay applies
     the same resets at the same step (learner.py:81), so the row runs straight through episode and trial boundaries.
   * `trial_end` (runner.py:350) cuts the GAE bootstrap (learner.py:21-32, 188), and with `episode_returns` so does
     `done` (learner.py:189-190). Nothing is cut out, padded or masked.
4. **What one update may use.** Exactly the segment just collected, nothing older and nothing later. `PPO.update`
   (learner.py:181-238) computes GAE and normalises advantages over the whole segment, then runs 2 epochs of
   minibatches of `mb_streams` rows. Each minibatch replays its rows from `seg["start"]` under the current weights
   (`_replay`, learner.py:64-152). The weights at the first minibatch are the ones that collected the segment, so
   `mismatch` (learner.py:209-211, the mean |log-prob difference| of the first minibatch) is pure floating-point
   replay error, about 4e-8 (section 2). KL early stopping (learner.py:233) sees only the update's own policy change.
5. **Alignment.** Segments are aligned to updates by construction (collect T, update, collect T, ...). No decision is
   learned twice, none is skipped, and no segment straddles an update. The next segment's start state is the
   runner's state, computed under the previous weights; that is state, not data, and is replayed from as stored.

#### 3.5b Why Crucible needs a change, and adapter 5.0's defect

Crucible differs from sl in two ways:

* **Agents die and their slots pause.** In VecEnv an agent that dies is absent (`valid` false) until its world
  resets, when every agent is dead or at the horizon. A paused slot makes no decision, and contract v5 counts only
  active transitions.
* **sl's PPO has no mask.** Every row must be exactly `seg_len` steps of real decisions. A dead slot can be neither a
  decision nor padding: padding would enter every loss term and the replayed recurrence.

So a stream's decisions are its active steps, and each actor reaches 32 decisions at its own pace.

**Adapter 5.0 (the pilot's).**

* Each actor collects its own 32-step chunk of active transitions. Dead slots are rolled back. A chunk continues
  across its actor's dead gap, which is exact (the rollback holds the state, and the gap ends in a new episode whose
  resets are recorded as in 3.5a.3).
* An update ran as soon as as many complete chunks existed as actors, at any step, and open chunks were kept.
* Once an actor dies, actors fall out of phase. The trigger then fires off the grid on which the surviving actors'
  chunks close, so their open chunks straddle the update. The next update learns rows begun under earlier weights.
* Measured by WS-PERF on Family A (64 actors; CAM_PERF.md 8): updates 1-4 had no stale chunk and `mismatch` 4-5e-8.
  From update 5 on, 54-63 of 64 rows began before the previous update (up to two updates back), and `mismatch` was
  0.07-0.13.
* PPO's ratio still used each step's behaviour log-probability, so the updates were valid but partly off-policy.
  `mismatch` no longer tested replay, and KL early stopping saw the lag.
* This is defect C6-CAM-1.

#### 3.5c Adapter 6.0: epoch-aligned segments

An *epoch* is the time between two updates. The rules:

1. **Chunks.** As in 5.0: per-actor chunks of exactly `seg_len` active transitions. A chunk's start state is sl's
   `pre` of its first decision and its boundary state is the actor's state after its last decision. Dead slots are
   rolled back and never recorded. A chunk continues across its actor's own dead gap, as above.
2. **A chunk never outlives its epoch.** Every chunk opens after the previous update (`_Chunk.born` records the
   update count; 6.0 raises if a row with `born` < updates were ever presented to an update).
3. **When an update runs.** At the end of a training step whose count since the previous update is a multiple of
   `seg_len` (the *grid*), once at least `rows_per_update` (default: the number of actors) complete chunks exist.
   * On the grid, every actor that acted throughout the epoch has just closed a chunk. Only actors put out of phase
     by a death (they died, or were dead at the epoch start and revived) can hold an open chunk.
   * If too few rows exist on a grid point, collection continues to the next grid point (rows only accumulate;
     nothing is dropped between grid points).
   * `update()` also refuses while a decision is pending (act() without observe()).
4. **What the update learns.** All complete chunks of the epoch, as one sl segment (`PPO.update` unchanged).
5. **What is dropped.** The chunks still open at the update are dropped. Their transitions were observed (the
   harness counts them as experience) but are never presented to a loss. They are counted in
   `segment_dropped_transitions` and in each update's `discarded_transitions`.
6. **No deaths, no difference.** Without deaths every actor closes a chunk on every grid point. 6.0 then runs
   exactly sl's loop (collect 32 x n, update) and is bit-identical to 5.0 (tested).

Consequences, all tested (tests/test_cam_adapter_chunks.py):

* No row straddles an update. sl's replay is exact at every update, after deaths too: `mismatch` stays at
  float32 replay error: at most 1.5e-7 over 110 full-configuration updates on Family A with real deaths
  (9.3), 1e-8 to 6e-8 with the small test configuration. It is again a test of exact replay.
* Active-transition accounting stays exact: observed = learned + dropped + still open + complete-not-yet-learned.
  No dead slot is recorded.

**Residual deviations from sl, unavoidable with dead slots and an unmasked PPO:**

* **Dropped transitions.** The partial chunks of out-of-phase actors at each update are not learned. sl learns every
  decision. The alternatives are worse:
  * learning them later makes rows off-policy (5.0's defect);
  * padding them adds fake steps to the loss and the recurrence;
  * waiting for every actor to close a chunk discards the excess of the others.
  * The update is placed on the grid so that only out-of-phase actors lose data.
  * Measured on Family A: 9.2-9.4 % of observed transitions (9.3). Agents there die every ~135 ticks, and the first
    to die waits for its partner.
  * A possible refinement, not implemented: rows could be joined across actors at trial boundaries. A trial start
    clears belief, memory, previous action and reward; the previous skill enters only the forced termination term,
    which is masked. So such joins would replay exactly, and a dead actor's tail could complete another actor's
    chunk. This is estimated, not measured, to recover only about a third of the drop. Rows would then mix actors,
    a further departure from sl's per-stream rows.
* **Rows per update and update cadence.** sl's segment always has n rows, one per stream, every 32 steps. In 6.0:
  * an epoch is 32 steps with n rows while all actors are in phase;
  * after a death it typically lasts 64 steps, with up to about 2n rows. Surviving actors then contribute two
    consecutive chunks; the second starts from the collection-time state after the first, as sl's next segment
    would. Out-of-phase actors' complete chunks are included too.
  * Adam steps per learned transition are unchanged (2 epochs x rows / 32). The deviation is a larger, less frequent
    update around deaths: advantage normalisation and KL early stopping run over that larger segment.
  * On Family A, 80-84 % of epochs lasted 64 steps, with 101-102 rows on average (9.3).
  * Updating every 32 steps with fewer rows would keep sl's cadence. It would drop an out-of-phase actor's partial
    chunk at every grid point instead of letting it complete across the gap, roughly 2.5x the loss (estimate). The
    row threshold `rows_per_update` stays configurable.
* **A row may span an actor's dead gap.** Its decisions are consecutive for the actor but not in environment time.
  The gap always ends in a new episode with the resets sl applies at an episode end (with one-episode trials, a new
  trial clears belief and memory). This is the Crucible counterpart of sl's "the stream continues into the next
  episode in the same row". sl has no counterpart of the pause itself.
* **Environment side, not the adapter.** In sl's multi-agent worlds a done agent keeps acting until the world resets
  (3.5a.3). A dead Crucible agent cannot act. That is a property of the worlds.

5.0 and 6.0 share everything else: codecs, decision procedure, rollback, resets, PPO and hyperparameters.

#### 3.5d Impact (development data)

Section 9.3. In summary:

* 5.0's rows were 87-88 % stale, and its `mismatch` reached 0.2. 6.0 replays exactly at every update (at most
  1.5e-7).
* 6.0 drops about 9 % of observed transitions and makes fewer, larger updates.
* At 2e5 transitions no learning difference is detectable (n = 2).

### 3.6 Reward contract: declared reward only

sl's `RewardContract` adds verifier progress shaping, a success bonus and violation costs from `evaluate_goal`. No
verifier output may reach a Crucible learner, so the weights are those sl used for Melting Pot: native 1, success 0,
shaping 0, violation 0, time cost 0, γ 0.99. The reward is the harness's declared reward, nothing else.

### 3.7 Smaller items

* **Episode cap.** sl's `max_episode_steps` cap (2000) is an environment rule there. Crucible's horizon applies here.
* **RNG.** The model is built and sampled under an adapter-owned torch / numpy RNG stream (`util.OwnRNG`); sl itself
  seeded the global generators after building the model. This gives reproducibility and byte-identical checkpoints
  without touching other code's RNG.
* **Frozen evaluation (lead ruling).** `set_evaluation_mode(True)`; FrozenEvaluator runs act / observe every step.
  * `observe()` updates only CAM's episode state: belief, per-trial episodic memory, skill, and the previous action
    and reward. The reward is the declared reward, the same input CAM gets in training.
  * Nothing becomes experience, `update()` refuses, and the learner's running statistics do not move.
  * `knowledge_state()` (weights, optimiser, experience buffers, discount reference) is unchanged by the rollout
    (tested).
  * Memory is reset at every evaluation episode start, so nothing persists across evaluation episodes.
  * Turning evaluation mode off restores the training actors' episode state, RNG and accounting calibration, so an
    interlude on the training learner leaves it byte-identical to a twin that never evaluated (tested).
  * `act()` twice without `observe()` raises.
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
| `reset_episode_state(mask)` | a new episode at the next decision (sl `newep`); with `trial_episodes = 1` a new trial (section 3.4) |
| `reset_trial_state(mask)` | a new trial: belief, memory, skill, previous action and reward cleared as sl clears them; the last recorded step ends the trial; weights, optimiser and chunks kept |
| `set_evaluation_mode(on)` / `evaluation_mode` | section 3.7 |
| `knowledge_state()` | bytes of weights, optimiser state, open and complete chunks, discount reference; no episode state, RNG or counters |
| `buffered_steps()` | steps in complete chunks not yet learned (0 after every update). Partial chunks are saved exactly, so the harness may checkpoint with them |
| `config`, `meta` | the configuration; `{"experience": <harness ledger meta, saved in checkpoints>, "counters": ...}` |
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
* the counters, the FLOP calibration and the harness's experience meta;
* every open and complete chunk with its states (6.0: and the update count at which it began);
* 6.0 only: the number of training steps since the last update (the update grid, 3.5c);
* a pending acted-but-unobserved step;
* whether the goal embedding was cached; it is restored without FLOPs, so accounting resumes identically;
* any saved training episode state while in evaluation mode.

Save → load → save is byte-identical, including from a learner with a different seed, and mid-segment (open and
complete chunks, dead actors). Both learners then act and update identically (tested).

Loading refuses a checkpoint whose adapter version, variant, configuration, layout or vendored code differs. The
accounting-only keys `flops` and `flops_recalibrate` are excluded from that check.

A 5.0 learner writes exactly the pilot adapter's bytes and loads the pilot's checkpoints (tested against the pilot's
code, 4ae05cd9c). A 6.0 learner refuses them with a message naming `adapter_version="5.0"`. So frozen evaluation of a
pilot checkpoint needs `CamAdapter(..., adapter_version="5.0")`.

## 7. Accounting

`describe_architecture()["compute_counters"]`:

| counter | what it counts |
|---|---|
| `gradient_updates` | Adam steps |
| `replayed_transitions` | presentations beyond first use (contract v5 section 6). Rows x T are counted around every call of sl's `_replay` without changing it, minus the update's consumed transitions; for PPO that is the second epoch, unless target KL stops it |
| `imagined_transitions` | 0 |
| `planning_flops` | 0 |
| `training_flops`, `inference_flops` | matmul, attention and encoder-layer FLOPs (forward and backward) from a torch dispatch-mode counter. It covers torch's registry plus the CPU SDPA and `nn.TransformerEncoderLayer` fast-path kernels; the two code paths count identically (tested). Elementwise ops are not counted. Modes below |

FLOP modes (`flops`, instrumentation only; numerics are identical in every mode, tested):

* `exact`: every call is counted. Costs about 20-30 % of update time.
* `calibrated` (default): the first act / update and every 64th act / 16th update are counted exactly. In between,
  the measured cost per decision, or per replayed row-step, is scaled by the work done. The goal embedding and the
  bootstrap forward are always counted exactly.
  * FLOPs are exactly linear in those units for discrete action spaces, so the totals equal `exact`'s (tested).
  * For slot grammars the slot count per row varies slightly, so the totals are approximate there.
* `off`: the counters are null.

Also reported:

* `observed_transitions`, `evaluation_transitions`, `decisions` and `inactive_rollbacks`;
* 6.0: `segment_dropped_transitions`, the observed transitions whose chunk was still open at an update (3.5c). Every
  update's `UpdateReport.metrics` carries `discarded_transitions` (same meaning, that update), `stale_rows`
  (rows begun before the previous update: always 0 in 6.0), `max_updates_spanned`, `rows`,
  `planned_gradient_updates`, `early_stopped` (KL early stopping cut the second epoch), `epoch_training_steps` and
  `adapter_version`. In both versions `consumed_transitions` = rows x 32 and only active transitions are recorded;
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

## 9. Compute and throughput (development measurements, lane 32-35/88-91, 8 threads)

### 9.1 Throughput: numerics-preserving speedups (c6/cam-2)

**Profile of the c6/cam-1 code** (64 actors, default v1 world):

* The PPO update is about 85 % of wall time. Of one 2,048-transition update (22.6 s without FLOP counting):
  * backward 15.7 s, forward 6.2 s;
  * `aten::mm` / `addmm` 26 %, `copy_` 14 %, `fill_` 10 %. The copies and fills come mostly from fresh large
    allocations: memory-ring clones, dense hash-table gradients.
  * Python overhead under 3 %.
* The exact FLOP counter (a Python dispatch mode on every op) added 21 % to the update.
* Acting is dominated by the transformer fast path (1.5 of 2.6 s).

**Changes.** None touches CAM's math, hyperparameters or the vendored files.

1. **Allocator.** Run the process with `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4`.
   * This is the system's tcmalloc (Ubuntu `libtcmalloc-minimal4`, already installed; nothing was installed).
   * The update falls from 22.6 s to 12.4 s, with a bit-identical result.
   * It must be set when the process starts. `describe_architecture()["allocator"]` reports what the process uses.
2. **FLOP accounting `calibrated`** (section 7). It replaces counting every op; the reported totals are equal for
   discrete action spaces.
3. **Goal-embedding cache.** The goal input is constant, so its embedding is recomputed only when the weights or the
   actor count change. The cached tensor is bit-identical to a recomputation (tested).
4. **Next-observation features** are built only for the actors whose chunk closes on that step.

Tried and rejected:

* **4 or 6 threads.** Slower (24.9 s / 26.5 s vs 22.6 s), and not bit-identical.
* **Exact sparse gradients for the two hash tables.** They cost 2.4 s per update, but gradient-norm clipping would
  then reduce in a different order, so the result would not be bit-identical.
* **torch.compile and bf16.** Not bit-identical.
* **glibc malloc tunables.** −5 to −13 %, superseded by tcmalloc.

**Acceptance.** A fixed-seed run (default v1 world, seed 0, 65 steps, 2 updates) produced:

* bit-identical actions at every step;
* bit-identical parameters after each update;
* sl's replay mismatch unchanged at 4.0e-8 / 4.2e-8 (64 actors) and 4.5e-8 / 4.9e-8 (256 actors).

This held for the old code, the new code and the new code with tcmalloc. The sha256 values are in
`/workspace/crucible6-runs/cam/ab_*.json`.

**Throughput.** Transitions/s include the environment step; the first update is a FLOP-calibration update.

| actors | before (c6/cam-1, glibc, exact FLOPs) | after (c6/cam-2, tcmalloc, calibrated FLOPs) | speedup |
|---:|---:|---:|---:|
| 64 | 58.3 / s (act 1.71 ms/decision, update 14.7 ms/learned transition) | 112.4 / s (act 1.17 ms, update 7.0 ms; steady state 6.05 ms) | 1.93x |
| 256 | 57.8 / s (act 1.80 ms, update 15.4 ms) | 121.3 / s (act 1.00 ms, update 7.1 ms; steady state 6.2 ms) | 2.10x |

* **Steady state.** After the calibration update, about 125-135 transitions/s per lane.
* **What that buys.** 1e7 transitions per seed take about 21-23 h on one lane instead of about 47 h. 1e8 remains out
  of reach per lane.
* **What limits it.** CAM's own update is the remaining limit: about 1.17 GFLOP per learned transition (2 epochs of
  recurrent replay through a 2-layer transformer over about 110 tokens), at about 190 GFLOP/s on 4 cores.

### 9.1a Exact fast path (WS-PERF, c6/cam-3)

`CamAdapter(..., impl="fast")`, the default since c6/cam-3, is bit-identical to the code path above (kept as
`impl="reference"`): exact hash-table gradient accumulation and attention in-projection backward
(`learners/cam/fastpath.py`) and act-time state sharing. About 1.13x end to end at 64 actors on Family A; equivalence
evidence, profile, CPU scaling and sizing in `docs/CAM_PERF.md`.

### 9.2 Resources

| quantity | value |
|---|---|
| inference | 0.19 GFLOP per decision |
| update | 1.17 GFLOP per learned transition |
| peak RSS | 4.1 GB with glibc, 4.4-4.7 GB with tcmalloc |

### 9.3 Adapter 6.0 vs 5.0: paired impact study (DEVELOPMENT data, 2 seeds)

**Setup.**

* Driver: `bench/cam_chunks_impact.py`. Summary with learning curves in 25k-transition bins:
  `bench/results/cam_chunks_impact_20261209.json`. Raw logs: `/workspace/crucible6-runs/cam/cam4/impact/`.
* CAM-baseline, unchanged apart from the adapter version, on the Phase 2 pilot's training environment:
  * its Family A train pool (A-mixed, 200 development worlds; npz sha256 `0cbf26b3...`, checked);
  * VecEnv, 32 world slots x 2 agents = 64 actors, signal `intake`, horizon 256, order shuffle, env key 1000 + seed;
  * per step, ObjectRunner's order: act, step, observe, resets, update.
* 2 learner seeds x {5.0, 6.0} x 2e5 active transitions, the four runs concurrent, each on one physical core + its
  hyperthread (CPUs 32/88, 33/89, 34/90, 35/91), torch threads 2, tcmalloc.
* Return and lifetime are evaluator-side (VecEnv info `ep_return`, `ep_len` at each agent episode end). They are
  never shown to the learner.
* Pairing: the seed-0 pair is bit-identical up to its first death (update statistics equal through update 3). The
  seed-1 pair already differed at update 1. That was a run-to-run floating-point difference in the 6.0-s1 process,
  not an adapter difference: four fresh processes of the same configuration (both versions, four CPU pairs) all
  reproduced 5.0-s1's update 1 exactly. Open issue 5 in section 11.

| quantity (per run, 2e5 transitions) | 5.0 s0 | 6.0 s0 | 5.0 s1 | 6.0 s1 |
|---|---:|---:|---:|---:|
| updates | 96 | 55 | 95 | 55 |
| rows per update, mean (range) | 64.8 (64-78) | 100.9 (64-126) | 64.9 (64-83) | 102.3 (64-126) |
| epochs of 32 / 64 steps | - | 11 / 44 | - | 9 / 46 |
| Adam steps | 445 | 394 | 454 | 388 |
| rows begun before the previous update (stale) | 88.1 % | 0 | 87.1 % | 0 |
| updates with a stale row (first one) | 92 (update 5) | 0 | 91 (update 5) | 0 |
| max updates a row spanned | 3 | 0 | 3 | 0 |
| sl replay `mismatch`, median / max | 0.042 / 0.20 | 6.1e-8 / 1.2e-7 | 0.034 / 0.23 | 9.0e-8 / 1.5e-7 |
| updates with `mismatch` > 1e-6 | 92 of 96 | 0 of 55 | 91 of 95 | 0 of 55 |
| observed transitions learned | 99.5 % | 88.8 % | 98.6 % | 90.0 % |
| dropped (open chunk at an update) | - | 18,396 (9.2 %) | - | 18,809 (9.4 %) |
| approx KL, mean over updates | 0.0165 | 0.0062 | 0.0184 | 0.0164 |
| clip fraction, mean | 0.141 | 0.060 | 0.151 | 0.188 |
| KL early-stop rate | 3.1 % | 0 % | 4.2 % | 5.5 % |
| agent episodes | 1,457 | 1,427 | 1,470 | 1,491 |
| declared return per agent episode, all / second half (SE) | 0.032 / 0.050 (0.017) | 0.034 / 0.036 (0.015) | 0.051 / 0.048 (0.018) | 0.024 / 0.015 (0.009) |
| lifetime in ticks, all / second half (SE) | 134.7 / 136.8 (0.3) | 136.4 / 139.7 (0.3) | 133.0 / 132.6 (0.3) | 131.0 / 129.2 (0.4) |
| throughput, observed / learned transitions per s | 47.1 / 46.9 | 50.9 / 45.2 | 47.9 / 47.2 | 51.1 / 46.0 |
| wall s (update s) | 4,245 (3,494) | 3,929 (3,179) | 4,176 (3,425) | 3,913 (3,150) |

**What it shows.**

1. **Fidelity: it matters.**
   * Under 5.0, 87-88 % of all rows were begun under earlier weights, from update 5 on, up to three updates back.
     sl's replay `mismatch` (median 0.03-0.04, up to 0.23) measured that policy lag, not replay error.
   * 5.0's PPO was therefore a partly off-policy variant of sl's. Its KL and clip-fraction statistics, and the KL
     early stopping, included the lag. In seed 0, removing the lag lowers mean KL 2.7x and clip fraction 2.4x
     (about 10x in the later bins). Seed 1 does not show this; its 6.0 run's policy kept changing more (n = 2, no
     conclusion).
   * Under 6.0 every update replays exactly (`mismatch` 1.5e-7 at most over 110 updates, the full 25.5 M-parameter
     configuration, real Family A deaths). This is sl's own property.
2. **Cost of exactness in Family A.**
   * Agents die every ~135 ticks, and the first-dying agent of a world waits for its partner, so about 14-15 actors
     are out of phase at a typical update.
   * Their open chunks, 9.2-9.4 % of all observed transitions, are dropped (3.5c, residual deviations).
   * Updates become fewer and larger: 55 updates of about 101 rows, mostly 64-step epochs, instead of 95-96 updates
     of about 65 rows.
   * Adam steps per learned transition are the same: 2.2e-3 in 6.0, 2.3e-3 in 5.0.
   * Observed throughput is 8 % higher because less is learned. Learned transitions per second are about 3 % lower.
3. **Learning outcome at 2e5 transitions: no detectable difference.**
   * Declared return is sparse: 1.4-2.1 % of agent episodes have a non-zero return.
   * Return and lifetime differ between the versions by no more than they differ between the seeds:
     * second-half return: 6.0 minus 5.0 = -0.014 (seed 0), -0.033 (seed 1), with SEs of 0.01-0.02;
     * second-half lifetime: +2.9 (seed 0), -3.4 (seed 1) ticks.
   * Neither version shows clear learning at this budget.
   * With n = 2, nothing here supports a claim that either version learns better or worse.
   * The case for 6.0 is fidelity to the reference algorithm, not measured performance.

## 10. Tests

All tests run on CPU.

`tests/test_cam_adapter_vendor.py` (4):

* manifest and hashes;
* bytes equal the git objects of `190daabe6`;
* modules load from the vendor directory;
* tampered or foreign code is refused.

`tests/test_cam_adapter.py` (24):

* `describe_architecture` reports priors, parameter count (25,521,102 at the baseline configuration), memory, compute
  and capabilities;
* variants are switches with hypotheses, and absent mechanisms are refused;
* `act()` accepts only the packed observation;
* hidden laws reach CAM only through observations;
* `observe()` reads only the transition fields;
* the adapter imports no world or evaluator internals;
* action validity for v1-discrete (22 ids), v2-sequential (36), v3-parallel-symbols (43 + 2 symbols) and v4 (56 + 2):
  every id round-trips and acted ids and symbols pass `action_space(cfg).validate`;
* the observation codec is lossless up to 8-bit quantisation;
* parameters change under update with exact replay, and a frozen control does not change them;
* the gradient-step budget is respected;
* an inactive actor is rolled back and is not experience;
* checkpoints are byte-identical and resume exactly;
* `predict_action_effect` has no side effects;
* the FLOP counter sees both code paths;
* `knowledge_state` is unchanged by a frozen evaluation rollout. Memory is reset at every evaluation episode start.
  Act twice without observe is refused;
* evaluation-mode observe never touches weights or buffers. Training afterwards is byte-identical to a twin that
  never evaluated;
* trial and episode resets: harness-driven and one-episode trials, and trial-end marking;
* FLOP modes exact / calibrated / off give identical parameters, and calibrated totals equal exact totals;
* the goal-embedding cache is bit-identical to recomputation;
* `knowledge_state` excludes episode state;
* end to end through WS-LI's harness (c6/li-1 160cc1940). `ObjectRunner` trains CAM with log-spaced checkpoints, and
  `FrozenEvaluator` (object path) evaluates each checkpoint with a fresh CAM. Its knowledge_state check passes and
  the training learner is untouched.

`tests/test_cam_adapter_chunks.py` (14), segment collection (3.5):

* forced deaths, three scripts covering every phase of the update grid for both deaths and revivals, 8 actors,
  `seg_len` 4, at least 10 updates each. At every update: no stale row, `mismatch` < 1e-6, the update on the grid.
  Accounting is exact (observed = learned + dropped + open + complete; dead slots = rollbacks).
* positive control: 5.0 on the same scripts produces stale rows with `mismatch` > 1e-4. That is what the 6.0 tests
  would catch.
* without deaths 6.0 and 5.0 are bit-identical and 6.0 drops nothing;
* a checkpoint mid-segment (open and complete chunks, a dead actor) is byte-identical after load and resumes exactly;
* the versions refuse each other's checkpoints and report their version; unknown versions are refused;
* `update()` waits for the grid and refuses while a decision is pending;
* `impl="fast"` == `impl="reference"` under forced deaths (actions, update statistics, every checkpoint);
* 5.0 == the pilot's own adapter (git 4ae05cd9c), byte for byte for both implementations: actions, statistics,
  parameters, every checkpoint. Pilot checkpoints load into 5.0.
* real Family A deaths (A-mixed, intake), 2 worlds x 2 agents, `seg_len` 8, 400 steps: more than 10 updates, exact
  replay and no stale row at every one; 5.0 goes stale on the same run.

The learning tests use a small CAM configuration (d = 32) for speed. The parameter-count and FLOP tests build the
full baseline configuration. The full configuration's per-update replay on Family A is in 9.3.

## 11. Open issues

1. **WS-LI's object-path runner.** CAM runs on it: it is torch, so it has no `fused_core`.
   * Tested end to end with FrozenEvaluator, including FrozenView's forwarded `observe` and trial resets.
   * Request: launch scripts should set the tcmalloc `LD_PRELOAD` for CAM runs (9.1).
2. **v3 parallel worlds.** The contract (9.2) has no harness path yet for factorised action + symbol heads. CAM already
   emits both.
3. **Benchmark on Family A** once WS-FAM calibrates it: CAM-baseline vs random vs recurrent PPO, at least 5 seeds.
   Phase 2 must be registered in EXPERIMENT_REGISTRY.json first.
4. **Pilot results were collected with adapter 5.0** (C6-CAM-1, 3.5b). They are reproducible with
   `adapter_version="5.0"` and must not be pooled with 6.0 results. Evaluating or scoring pilot checkpoints needs a
   5.0 learner; a 6.0 learner refuses them. WS-EXP's `learner_version()` reads the module constant `ADAPTER_VERSION`,
   which is now "6.0". It should read the learner's `adapter_version`, or the run record's
   `architecture.adapter_version`.
5. **Run-to-run floating-point reproducibility (observation; not caused by 6.0 and not investigated further).**
   * One of the four impact runs (6.0 seed 1, CPUs 35/91) differed from the others at its first update: `mismatch`
     4.73e-8 against 3.93e-8.
   * Four fresh processes of the same configuration reproduced 3.93e-8 bit for bit on four CPU pairs, including
     35/91.
   * So the difference is sporadic, not CPU-dependent. Hypothesis, untested: a library choosing a different thread
     count or kernel under the concurrent start-up load (e.g. MKL_DYNAMIC). Fixing MKL_DYNAMIC=FALSE would test it.
   * Bit-identity claims (CAM_PERF.md) hold for the runs that were compared. A single run can still diverge at
     float level.
6. **1e8-transition curves.** At about 130 transitions/s per lane these stay out of reach for CAM. Anything faster
   changes the numerics, for example bf16, torch.compile or exact-but-reordered sparse table gradients, and would
   need the lead's ruling and a re-baselining.
