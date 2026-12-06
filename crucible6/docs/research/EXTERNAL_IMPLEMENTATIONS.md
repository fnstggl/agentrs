# Crucible 6.0: survey of external implementations

Date: 2026-12-06. Scope: decide what Crucible 6.0 reuses from existing systems: code, design, ideas only, or nothing.
The two backends are a simple reference backend (for correctness) and a batched JAX backend. Compute is CPU-only: 88 usable cores, 24-111.

How this was produced:
- Each repo was shallow-cloned into `/workspace/crucible6-work/research/src/<name>/`, and its source was read there.
  Metadata-only clones (license file and last commit, no checkout) are in `src/_meta/`.
- The existing vendored copies were read in place: `/workspace/vendor-src/{dreamerv3,plan2explore,LightZero}`.
- Benchmarks ran in private venvs under `/workspace/crucible6-work/research/venv/`:
  - `venv/craftax`: jax 0.10.2, flax 0.12.8, optax 0.2.9, CPU jaxlib.
  - `venv/dreamer`: jax 0.4.33 CPU, as DreamerV3 pins it.
- Every run used `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS<=8` and `taskset` on sub-ranges of cores 24-111.
- Benchmark scripts and raw JSONL results are in `/workspace/crucible6-work/research/bench/`.
- Caveat: the machine was shared, with load average about 35 and some cores in 56-111 busy. Treat the throughput numbers as ±20%.

---

## 0. Verdict table

| # | System | Version / commit (date) | License | Maintenance | Reuse verdict | Main integration risk |
|---|---|---|---|---|---|---|
| 1 | Craftax | v1.7.0, `d8499d3` (2026-10-27) | MIT | active (bug-fix only by policy) | **Design** (state pytree, fixed-capacity entity pools, optimistic resets, egocentric obs slicing) + **code** for wrappers | Dense fixed map, hand-coded named recipes; 25–105 s compile on CPU |
| 1b | Craftax_Baselines (PPO, PPO-RNN, RND, ICM, E3B) | `7ce36fa` (2026-06-16) | MIT | low-activity | **Code** (copy + strip wandb/orbax) | pins `jax[cuda12_pip]`, `orbax-checkpoint==0.5.0`, wandb import at top |
| 1c | PureJaxRL | `31756b1` (2024-09-09) | Apache-2.0 | dormant | **Code/design** (Anakin-style train loop, vmap over seeds) | none significant |
| 2 | JaxMARL | v0.2.0, `3f4f3d3` (2026-11-30) | Apache-2.0 | very active | **Design** of multi-agent API; **code** for IPPO-RNN / MAPPO-RNN / IC3Net baselines | dict-keyed agents; baselines share parameters across agents (no independent-learner option) |
| 3 | DreamerV3 | v3.3.1, `e01491f` (2026-10-03) | MIT | active | **Code** as an external world-model baseline (size1m/size12m only on CPU) | Python-side env loop (not JAX-native), pins jax 0.4.33 + numpy<2; slow on CPU (measured) |
| 4 | DeepMind Alchemy | v1.0.0, `68a2625` (2023-04-05) | Apache-2.0 | dormant | **Design/ideas** for hidden-law generator + **code idea** for ideal-observer evaluation | Unity version needs Docker (impossible here); only `symbolic_alchemy` is usable |
| 5a | POET / Enhanced POET | `8669a17` (2020-04-20) | Apache-2.0 | unmaintained | **Ideas only** (minimal criterion, PATA-EC novelty, transfer) | Fiber + gym[box2d] + neat-python stack is dead |
| 5b | jaxued (DR, PLR, ACCEL, PAIRED) | v0.0.2, `0f8f128` (2025-09-09) | Apache-2.0 (declared in pyproject; no LICENSE file) | maintained, low churn | **Code** (`LevelSampler`) + **design** (`UnderspecifiedEnv.reset_to_level`) | Craftax example uses the old `craftax.constants` import layout (stale) |
| 5c | minimax | `d053054` (2024-08-24) | Apache-2.0 | dormant | Ideas only (superseded by jaxued for our use) | heavier abstraction |
| 5d | SFL (Sampling For Learnability) | `8b14e2e` (2025-10-21) | Apache-2.0 | maintained | **Design** (learnability score p(1−p)) | needs a binary success signal |
| 5e | XLand-MiniGrid (XLand in JAX) | v0.9.3, `0d306d1` (2025-12-16) | Apache-2.0 | maintained | **Design** (laws-as-data in params pytree, goal/rule production trees, ruleset generator) | rule interpreter is a `lax.switch` that evaluates every branch under vmap (their own comment; we measured 3.4× cost) |
| 6 | EGG | v0.1.0, `54eb11c` (2025-05-06) | MIT | low-activity | **Code-as-reference**: reimplement topsim/posdis/bosdis/MI in numpy, use EGG doctests as golden tests | torch/scipy/editdistance dependency stack |
| 7 | MuJoCo MJX | mujoco-mjx 4.1.1 in `d233278` (2026-12-05) | Apache-2.0 | very active | **Nothing** | 3-D rigid-body physics; irrelevant to a discrete 2-D lattice |
| 8a | Lean 4 | v4.36.0 `611c117` (stable), v4.37.0-rc2 `97c12b4`; master `1798f21` (2026-12-04) | Apache-2.0 | very active | **Not in the loop**; optional external export/cross-check only | huge toolchain, implicit `Init` library, no exact step accounting |
| 8b | Metamath (mmverify.py; metamath-knife) | mmverify `63a2aa3` (2025-06-07); knife `76fc9f7` (2025-05-07) | MIT; MIT/Apache-2.0 | maintained | **Design** of the kernel (own ~400-LOC implementation) + **code** as differential-test oracles | none significant |
| 9 | Stringmol, Lenia/Flow-Lenia, Avida, Tierra, Chemlambda, Gray-Scott, Polyworld, Biomaker CA, JaxLife | see §9 | GPL-2.0 / MIT / none / LGPL-3.0 / GPL-2.0 / APSL-2.0 / Apache-2.0 / none | mixed | **Ideas only** (Biomaker CA: design of conflict resolution + sparse agent compute) | copyleft or missing licenses → never copy code |
| 10 | RND / ICM / E3B (Craftax_Baselines), Plan2Explore (vendor), LightZero (vendor), Stoix + mctx | see §10 | MIT / Apache-2.0 | mixed | RND/ICM/E3B **code**; Plan2Explore **ideas**; LightZero **optional**; Stoix+mctx **code** for JAX-native MuZero | Plan2Explore is TF1.14 (dead); LightZero is PyTorch + pinned DI-engine |

---

## 1. Craftax (and Craftax_Baselines, PureJaxRL)

**What it is.** Craftax is a JAX re-implementation and extension of Crafter, a 2-D open-world survival and crafting game. It follows the gymnax interface. There are two games: Craftax-Classic, which matches Crafter, and Craftax, a 9-floor dungeon version. Paper: arXiv:2402.16801 (ICML 2024).
- Repo: https://github.com/MichaelTMatthews/Craftax, cloned at `src/Craftax`.
- Baselines: https://github.com/MichaelTMatthews/Craftax_Baselines, cloned at `src/Craftax_Baselines`.
- PureJaxRL: https://github.com/luchris429/purejaxrl, cloned at `src/purejaxrl`.

**Version / license / maintenance**
- Craftax: v1.7.0 (`pyproject.toml`), commit `d8499d3da008f21c8b67404aae72551c9b1d636a` (2026-10-27), MIT.
- `MAINTENANCE.md` says the game itself only changes in exceptional circumstances; bugs keep being fixed.
- The baselines are MIT. Their `requirements.txt` pins `jax[cuda12_pip]` and `orbax-checkpoint==0.5.0`, and they import `wandb` at module top.

### World-step structure (read from source)
- **State is one flat pytree.** It is a `flax.struct.dataclass` named `EnvState` (`craftax/craftax/craftax_state.py`). It holds:
  - dense maps: `map[level, 48, 48]`, `item_map`, `mob_map`, `light_map`;
  - scalars: player position, direction, intrinsics, attributes;
  - an `Inventory` dataclass with **named** fields such as `wood`, `stone` and `pickaxe`;
  - entity pools as fixed-capacity arrays with masks: `Mobs(position, health, mask, attack_cooldown, type_id)`, with capacities set in `StaticEnvParams` (e.g. `max_melee_mobs=3`, `max_growing_plants=10`);
  - an RNG key and a timestep.
- Parameters come in two kinds:
  - `EnvParams` holds traced numeric knobs.
  - `StaticEnvParams` holds shapes and capacities. These are Python-static and closed over by the env object.
- **The step is a fixed pipeline of pure functions.** `craftax_classic/game_logic.py:craftax_step` (line 1657) runs, in order: `do_crafting` → `do_action` (mine/attack/eat/drink) → `place_block` → `move_player` → `update_mobs` → `spawn_mobs` → `update_plants` → `update_player_intrinsics` → `cap_inventory` → `update_health`.
  - The reward is the change in the achievement count plus 0.1 × the change in health.
  - Every sub-step is branchless: masked arithmetic and `jax.lax.select`, with `lax.scan`/`fori` over the fixed-capacity mob arrays.
- **Auto-reset vs optimistic reset.**
  - The gymnax `EnvironmentAutoReset.step` (`environment_base/environment_bases.py`) computes `reset_env` (a full world generation) on every step and selects it when `done`.
  - `OptimisticResetVecEnvWrapper` (`Craftax_Baselines/wrappers.py:83`) generates only `num_envs/reset_ratio` fresh worlds per step (ratio 16 by default) and scatters them into done slots.
  - **Measured (below):** on CPU, auto-reset is 21× slower than the raw step (439 vs 9,338 SPS on 1 core). World generation costs about 20× a step.
- **Observations.** The symbolic obs is an egocentric `dynamic_slice` of the padded map, one-hot encoded (`craftax_classic/renderer.py:render_craftax_symbolic`). Mobs are scattered into extra channels with `lax.scan` over each pool. Inventory and intrinsics are appended.
  - Classic: a 7×9 view × (17 block types + 4 mob channels) = 1323, plus 22 = **1345 floats**.
  - Full Craftax: **8268 floats**.
  - A pixel renderer also exists, built from texture-atlas lookups.
- **World generation is dense and fixed-size.** It uses Perlin/fractal noise (`craftax_classic/world_gen.py`, `craftax/world_gen/`). There are no chunks and no streaming.

### How crafting is encoded (must NOT be copied)
- There is **no recipe table**. Each recipe is hand-written code in `do_crafting` (`craftax_classic/game_logic.py:399`).
- A recipe is a dedicated named action, e.g. `Action.MAKE_STONE_PICKAXE = 12`. Its preconditions are hard-coded, e.g. `inventory.wood >= 1 & inventory.stone >= 1 & is_near_block(CRAFTING_TABLE)`.
- It is applied as `inventory.x - k * is_crafting` and sets a named achievement bit.
- This is exactly the named-recipe crafting that Crucible 6 forbids: the item names, recipes and actions are all baked into code and the action space.
- **Reusable idiom only:** "compute every candidate update, commit it with a mask". In Crucible the candidates must come from *generic* operations, such as combining materials in a cell or activating an artifact, evaluated against *data* (reaction tables and law programs), never from per-recipe code.

### Throughput levers in Craftax
1. Everything is in one jitted program: env step, policy and PPO update together (PureJaxRL "Anakin" style).
2. vmap over thousands of envs, and `lax.scan` over rollout steps and over update epochs and minibatches.
3. Fixed shapes and masks instead of dynamic entity lists.
4. Optimistic resets, which amortise the expensive world generation.
5. `vmap(train)` over seeds. This gives independent learners for free.
6. Symbolic observations, so there is no rendering in the training loop.

### PPO-RNN baseline (purejaxrl-style)
- File: `Craftax_Baselines/ppo_rnn.py`.
- Network: Dense(512) → GRU (flax `nn.scan` over time, carry reset on `done`) → actor MLP (2×512) and critic MLP (2×512).
- Hyperparameters: 64 steps × 1024 envs, 4 epochs × 8 minibatches, γ=0.99, λ=0.8, lr 2e-4 annealed, optimistic resets at ratio 16.
- Leaderboard in the Craftax README (Craftax-1B, % of max): PPO-RNN 15.3, PPO 11.9, RND 12.0, ICM 11.9, E3B 11.0.
- The paper reports Craftax-Classic PPO at 1B steps in under 1 hour on one RTX 4090.
- **Our CPU measurements are in §11.** Summary:
  - PPO-RNN with layer 512 runs at 363 SPS on 1 core and 2.6k SPS on 8 cores.
  - With layer 128 it runs at 2.1k SPS on 1 core.
  - An 8-agent independent population runs at 12.6k SPS aggregate on 8 cores.
- **Implication:** 1M-step experiments take minutes on CPU, and 100M-step experiments are feasible overnight on 88 cores. Craftax-1B-scale runs need a GPU or much smaller networks.

### Integration notes for Crucible
- **Adopt** the gymnax-compatible functional API, `reset(key, params) / step(key, state, action, params)`. Expose an `auto_reset=False` variant plus Crucible's own optimistic-reset or world-pool wrapper. The baselines then run unchanged.
- **Adopt** Craftax's static/traced parameter split. Capacities belong in a static config; law tables and generator genomes belong in traced params, which can be vmapped.
- **Copy (MIT)**: `wrappers.py` (`LogWrapper`, `OptimisticResetVecEnvWrapper`, `BatchEnvWrapper`) and `ppo_rnn.py`, `ppo_rnd.py`, `models/icm.py`. A wandb/orbax-free copy that runs is at `bench/ppo_rnn_nowandb.py`.
- **Do not adopt**:
  - the named inventory fields; use counts over material/composite ids, i.e. multiset slots;
  - the named craft actions;
  - the dense fixed-size multi-level map.
- **Risks**:
  - XLA CPU compile time is 25–105 s per configuration for Craftax's large hand-written step. A uniform data-driven kernel compiles in 1–3 s (§11).
  - Large per-mechanic code makes the reference and batched backends diverge. Keep mechanics few and data-driven.

## 2. JaxMARL

**What it is.** JaxMARL is a JAX multi-agent RL library: about 11 envs (MPE, SMAX, Overcooked v1/v2, Hanabi, STORM, coin game, switch riddle, traffic junction, predator-prey, JaxNav and others) plus IPPO, MAPPO, IQL/VDN/QMIX and CommNet/IC3Net baselines.
- Repo: https://github.com/FLAIROx/JaxMARL, cloned at `src/JaxMARL`. Paper: arXiv:2311.10090.
- v0.2.0 (`jaxmarl/__init__.py`), commit `3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f` (2026-11-30), Apache-2.0, Python ≥3.11. It is very active: v0.2.0 brought breaking renames (`State.step`, `State.done`), jaxtyping annotations and CI.
- `edits.md` is a full-repo audit listing confirmed bugs, e.g. the QMIX/VDN-RNN bootstrap masks. Read it before trusting any baseline numbers.

**API** (`jaxmarl/environments/multi_agent_env.py`)
- `MultiAgentEnv(num_agents)`:
  - `reset(key) -> (obs: Dict[str, Array], state)`
  - `step(key, state, actions: Dict[str, Array], reset_state=None) -> (obs, state, rewards, dones, infos)`
- `step` auto-resets when `dones["__all__"]`, by computing a reset and selecting.
- `reset_state` lets a curriculum inject a specific level. This is useful for us.
- Other members: `get_avail_actions(state)` (action masks), `observation_space(agent)`, `action_space(agent)`, `agent_classes`.
- Base `State(done, step)`.

**Baselines** (`baselines/IPPO`, `baselines/MAPPO`, `baselines/learned-communication`)
- All are single-file, PureJaxRL-derived and Hydra-configured.
- **IPPO shares one network across all agents** (README: "Parameters are shared between agents"). There is no flag for independent parameters; we grepped and found none.
- MAPPO adds a centralised critic on a `world_state` built by a wrapper (`mappo_rnn.py:30-55`).
- `ic3net.py` implements CommNet, IC3Net and the IC/IRIC no-communication controls. Communication there is a differentiable mean of hidden states, not in-world messages.

**Reuse for Crucible**
- **Design:** the functional multi-agent step, avail-action masks, `reset_state` injection, `LogWrapper`-style per-agent episode stats.
- **Do not adopt** the dict-of-agent-names layout as the core format. A population whose size varies over time needs an **agent axis with an alive mask**: `obs[A, ...]`, `actions[A]`, `alive[A]`. Provide a thin `JaxMARLView` adapter that produces dicts for running their baselines.
- **Code:** `ippo_rnn.py` and `mappo_rnn.py` as starting points. Change them for *independent* learners:
  - stack the parameters with a leading agent axis;
  - `vmap` the network apply and the optax update over that axis (`in_axes=0` on params and optimizer state).
  - Agents then learn independently but are computed in one batched kernel.
  - Our population benchmark (§11) shows `pmap/vmap(train)` scales near-linearly per agent on CPU.
- **Communication baselines:** IC3Net/CommNet are *not* "emergent communication with no supplied semantics" in Crucible's sense, because they use a differentiable channel. Keep them only as an upper-bound control. Crucible's channels are in-world signals that agents emit and perceive as actions and observations.
- **Risks:**
  - the breaking API churn in v0.2.0, so pin the commit;
  - MAPPO's centralised critic uses privileged state, so label it "privileged baseline", not "from-scratch".

## 3. DreamerV3 (and lighter world-model baselines)

**What it is.** DreamerV3 is a world-model agent: an RSSM learned from experience, with actor-critic trained in imagination. Paper: arXiv:2301.04104.
- Vendored at `/workspace/vendor-src/dreamerv3`, origin https://github.com/danijar/dreamerv3.
- v3.3.1 (`setup.py`), commit `e01491fad6434b2245a3b8ca201dd7faedcc458c` (2026-10-03), MIT.
- `requirements.txt` pins `jax[cuda12]==0.4.33`, `numpy<2`, `elements`, `ninjax`, `portal`, `granular` and `scope`, which are all danijar's own packages.

**CPU feasibility**
- Config `dreamerv3/configs.yaml`:
  - The default model is `size200m`: deter 8192, units 1024.
  - Presets go from `size1m` (deter 512, units 64, ~0.79M parameters, as printed by our run) up to `size400m`.
  - `jax.platform: cuda` is the default; `--jax.platform cpu` works.
  - `multicpu` uses `jax.mock_devices: 8` to split policy and train devices over host devices.
- **Measured:** `size1m`, dummy env with 64×64 image plus vectors, 4 envs, train_ratio 32, 8 cores, float32 compute.
  - Compile plus initialisation took about 2 min. One train step is 8.9e10 FLOPs (batch 16 × length 64).
  - Throughput in steady state: **fps/train ≈ 210–235 replayed steps/s and fps/policy ≈ 7 env steps/s**. The first window, which includes prefill, showed 25.
  - So 1M env steps at train_ratio 32 is about 1.7 days on 8 cores even for the 1M-parameter model. Larger presets are not practical on CPU.
  - Symbolic (vector-only) observations remove the CNN and will be several times faster, but this was not measured.
- **Wrapping a custom env:**
  - Implement `embodied.Env` (`embodied/envs/dummy.py` is the template):
    - `obs_space` is a dict of `elements.Space`, and must include `reward`, `is_first`, `is_last` and `is_terminal`;
    - `act_space` is a dict that includes `reset: bool`;
    - `step(action) -> obs dict`, which resets when `action['reset']` is set.
  - Register it in `dreamerv3/main.py` (the env table near line 218, e.g. `'dummy': 'embodied.envs.dummy:Dummy'`).
  - The driver steps Python env objects (optionally in `portal` subprocesses). For the batched backend, write a host-side adapter: one jitted `step_batch` call per tick, fanned out to N lightweight `embodied.Env` views in lockstep.
- **Exploration:** the vendored DreamerV3 has **no** Plan2Explore/disagreement module; grep for `disag|expl_behavior` finds nothing. DreamerV2 had one.

**Lighter world-model baselines (checked)**
- **Stoix** (https://github.com/EdanToledo/Stoix, `8fff19c`, 2026-03-18, Apache-2.0) is Anakin-style pure JAX. It includes AlphaZero, **MuZero**, Sampled Mu/AlphaZero and SPO, plus PPO, PQN, R2D2 and others.
  - It is native to the Jumanji API, so a Crucible env needs a Jumanji-style adapter.
  - MuZero learns a value-equivalent model, not an observation model, but it is the fastest JAX-native model-based learner available.
- **mctx** (https://github.com/google-deepmind/mctx, `428bfb7`, 2026-10-05, Apache-2.0) is DeepMind's JAX MCTS (MuZero/Gumbel-MuZero policies). It is the planner Stoix uses.
- **LightZero** (vendored, v0.2.0, `003772de`, Apache-2.0) is PyTorch + DI-engine (pinned commit). It has MuZero, EfficientZero, UniZero, Stochastic and Gumbel MuZero. It is CPU-feasible at toy scale through a Python env API. It is an optional cross-framework check, not a primary baseline.
- No maintained, JAX-native, end-to-end-jitted DreamerV3 port for gymnax/Craftax was found.
  - jax_muzero (Hwhitetooth, MIT, `b8ab362`, 2022) is stale.
  - The transformer-world-model paper on Craftax-Classic (arXiv:2502.01591) does not appear to ship code.
  - Recommendation: write a **small JAX RSSM ("Dreamer-lite")** inside the Anakin loop later, following DreamerV3's recipe: symlog, two-hot, KL balancing with free nats, percentile return normalisation. Use the vendored DreamerV3 as the reference for checking correctness.

## 4. DeepMind Alchemy (dm_alchemy)

**What it is.** Alchemy is a meta-RL benchmark. Each episode samples a hidden "chemistry", and the agent must infer it by experimenting with stones, potions and a cauldron. Paper: arXiv:2102.02926.
- Repo: https://github.com/google-deepmind/dm_alchemy, cloned at `src/dm_alchemy`.
- v1.0.0, commit `68a26254b5c0f15e84fa0c15d66bf0c626ede8e0` (2023-04-05), Apache-2.0. Dormant.
- The 3-D task is a Unity build run in **Docker, which is impossible on this unprivileged container**.
- `dm_alchemy/symbolic_alchemy.py` is a pure-Python `dm_env` version (with bots and trackers) and is usable.

**The generator (read from `types/graphs.py`, `types/stones_and_potions.py`)**
- **Latent space:** stones sit at vertices of the cube {−1,1}³ (8 latent states). Potions are the 6 latent moves (dimension × direction).
- **Structure prior:** a *constraint* per axis says which edges exist, e.g. `['X','-1','1']`: an edge along axis 0 exists only when axis 1 is −1 and axis 2 is +1.
  - `possible_constraints()` enumerates them all and keeps those whose graph is connected and reaches every vertex.
  - `graph_distr()` gives **equal mass to each constraint count (0–3)** and spreads it uniformly within each count. This stratifies the prior by complexity: 1/4 for 0 constraints, 1/48 of that for each 2-constraint graph, and so on.
  - `bottleneck{1,2,3}_constraints` are hand-made hard cases.
- **Perceptual remapping** hides the latent structure:
  - `StoneMap`: per-axis reflections (8);
  - `PotionMap`: permutation of dimensions × directions (48 combinations);
  - optional 45° rotations.
- **Reward:** `RewardWeights(coefficients, offset, bonus)` is linear in the latent coordinates, plus a bonus at the all-ones vertex.
- **Ideal observer** (`ideal_observer/ideal_observer.py`, README in that directory):
  - It keeps an exact Bayesian posterior over world states (graph × potion map × stone map), starting from the prior and pruning on each observed outcome.
  - It then runs an exhaustive depth-first search over action sequences for the expected-value-optimal policy.
  - `symbolic_alchemy_bots.py` provides an `IdealObserverBot` and `RandomActionBot`.
  - `symbolic_alchemy_trackers.py:BeliefStateTracker` records belief states, which the paper used to probe agents.

**What Crucible should borrow**
1. **The generator recipe, as design.**
   - Pick a small latent structure, i.e. a law family in Crucible's typed law language.
   - Put a *complexity-stratified prior* over law programs: equal mass per complexity level, uniform within a level, as in `graph_distr`.
   - Apply a *random perceptual relabelling* (permute material ids, observation channels and action-effect bindings) so that nothing transfers by surface identity.
   - Keep hand-made "bottleneck" laws as a hard evaluation set.
2. **Ideal-observer evaluation.** For every *small* generated law family, the generator can enumerate its finite hypothesis space. Crucible can then compute:
   - (a) the exact posterior given the agent's own experimental history, i.e. its information gain per experiment;
   - (b) an ideal-observer reward upper bound;
   - (c) **hidden-law identification accuracy:** ask the agent through the experiment interface to predict outcomes of held-out interventions, and score its predictions against the true law and against the ideal observer's posterior predictive.
   - This is the right baseline for "did the learner discover the law".
3. **Representation probes, as an idea.** Use `BeliefStateTracker`-style logging of ground-truth latent variables so the evaluator can fit linear probes from agent memory to the hidden law.
- **Do not reuse the code.** It is numpy and Python, tied to the Alchemy cube, with enumeration via precomputed maps. Re-derive a generic "finite hypothesis space + exact Bayesian filter" helper in the reference backend.
- **Risk:** exact ideal observers explode combinatorially. Restrict them to probe-sized law families: ≤10⁵ hypotheses, as in Alchemy, where 109 graphs × 48 potion maps × 8 stone maps ≈ 4×10⁴.

## 5. Open-ended curricula: POET / Enhanced POET, XLand, UED (PAIRED, PLR, ACCEL), jaxued, minimax, SFL

**POET / Enhanced POET**
- Repo: https://github.com/uber-research/poet, cloned at `src/poet`. Papers: arXiv:1901.01753, arXiv:2003.08536.
- Commit `8669a17e6958f80cd547b2de61c51d4518c833d9` (2020-04-20), Apache-2.0. Effectively unmaintained.
- Stack: Fiber (Uber's distributed runtime, unmaintained), `gym[box2d]` BipedalWalker with CPPN terrain, `neat-python`, and an evolution-strategies optimiser (`poet_distributed/es.py`).
- **Ideas worth keeping** (`poet_distributed/poet_algo.py`):
  - Paired (environment, agent) niches.
  - The **minimal criterion**, `pass_mc`: admit a child environment only if the current agents' score lies in `[mc_lower, mc_upper]`.
  - **PATA-EC** environment novelty (`update_pata_ec`): rank all agents' clipped scores on an environment and measure novelty as the distance between rank vectors.
  - Periodic **transfer** of agents between niches (direct and fine-tuned, `transfer()`).
  - An archive and capacity-limited niche removal.
  - CPPN-encoded environments (Enhanced POET).
- **Code: nothing.**

**XLand / XLand-MiniGrid**
- DeepMind XLand (arXiv:2107.12808) is closed source.
- Its JAX re-creation, **XLand-MiniGrid**: https://github.com/corl-team/xland-minigrid, cloned at `src/xland-minigrid`, v0.9.3, `0d306d1` (2025-12-16), Apache-2.0. Paper: arXiv:2312.12044.
- **Laws are data:**
  - `RuleSet(goal, rules, init_tiles)` (`types.py`) is a pytree of small int arrays.
  - It lives in `EnvParams`, so `vmap` over params means `vmap` over universes.
  - Each rule is an int vector of length 7 (`MAX_RULE_ENCODING_LEN`): `[rule_id, args...]`.
- **Task generation:** `scripts/ruleset_generator.py` samples a goal and then a *backward production-rule tree* of rules that must fire in sequence. The pre-sampled benchmarks contain up to 3M rulesets, with train/test splits by ruleset.
- **Rule interpreter cost.** `core/rules.py:check_rule` scans over rules and `lax.switch`es on `rule_id`. Their own comment says "this is very costly, will evaluate all rules under vmap". Our micro-benchmark confirms that pattern costs 3.4× a table lookup (§11).
- **Reuse:**
  - **design**: laws-as-data in params, backward goal-tree generation for *solvable-by-construction* probe tasks, benchmark splits by law;
  - **not** the switch interpreter.

**UED algorithms**
- PAIRED (arXiv:2012.02096): a regret-based adversary generates levels. It needs a second RL agent (the generator), and it is unstable.
- PLR and Robust PLR (arXiv:2010.03934, arXiv:2110.02439) replay levels prioritised by regret estimates: positive value loss (PVL) or MaxMC.
- ACCEL (arXiv:2203.01302) is Robust PLR plus *small mutations* of high-regret levels.
- SFL (arXiv:2408.15099, NeurIPS 2024):
  - It shows that the common regret proxies track success rate rather than regret, and replaces them with **learnability p(1−p)**.
  - It outperforms PLR, ACCEL and DR on MiniGrid, XLand-MiniGrid and JaxNav.
  - It is the curriculum used by Kinetix (MIT, `80ee9c2`, 2026-09-24).
  - Code: https://github.com/amacrutherford/sampling-for-learnability (`8b14e2e`, Apache-2.0).

**jaxued**
- Repo: https://github.com/DramaCow/jaxued, cloned at `src/jaxued`, v0.0.2, `0f8f128` (2025-09-09). Apache-2.0 per `pyproject.toml`, though the repo root has no LICENSE file. Paper: arXiv:2403.13091.
- Single-file DR, PLR/ACCEL and PAIRED (`examples/maze_*.py`).
- `src/jaxued/level_sampler.py:LevelSampler` is a purely functional buffer: a dict of a levels pytree, scores, timestamps and episode count.
  - Insert and update functions: `insert(_batch)`, `update(_batch)`.
  - Sampling: `sample_replay_level(s)`.
  - Weights: rank or top-k prioritisation blended with staleness (`staleness_coeff`).
  - Scores: `utils.py:max_mc`, `positive_value_loss`.
- `UnderspecifiedEnv` interface: `reset_to_level(rng, level, params)`, `step`; plus an `AutoReplay` wrapper.
- The Craftax example (`examples/craftax/craftax_plr.py`, `mutators.py`) shows ACCEL on Craftax world states. Its mutators *swap tiles* in the generated map. **Its imports use the pre-1.5 Craftax module layout** (`craftax.constants`, `craftax_classic.*`), so it is stale against Craftax v1.7.0.

**minimax**
- Repo: https://github.com/facebookresearch/minimax (`d053054`, 2024-08-24, Apache-2.0, arXiv:2311.12716).
- It has DR, PLR, ACCEL and PAIRED runners with heavy batching abstractions. Dormant since 2024, and superseded for our purposes by jaxued.

**Which fits a JAX world best → see Recommendation (d).**

## 6. EGG (Emergence of lanGuage in Games)

- Repo: https://github.com/facebookresearch/EGG, cloned at `src/EGG`. v0.1.0, `54eb11c` (2025-05-06), MIT. PyTorch; requires torch, scipy, editdistance, scikit-learn and wandb.
- **Metrics** (`egg/core/language_analysis.py`):
  - `TopographicSimilarity.compute_topsim(meanings, messages, meaning_distance_fn='hamming', message_distance_fn='edit')`: the Spearman correlation between pairwise meaning distances (`scipy.spatial.distance.pdist`) and message distances. Edit distance is normalised by mean length.
  - `Disent.posdis(attributes, messages)` (positional disentanglement) and `Disent.bosdis(attributes, messages, vocab_size)` (bag-of-symbols disentanglement), from Chaabouni et al. 2020 (arXiv:2004.09124). Both use `gap_mi_first_second`: the mutual-information gap between the best and second-best attribute, normalised by symbol entropy.
  - `MessageEntropy` / `calc_entropy`, and `mutual_info`.
- More helpers in `egg/zoo/compo_vs_generalization/intervention.py`: `information_gap_position`, `information_gap_vocab`, `topographic_similarity`.
- The doctests are good golden tests: perfect posdis 0.978656 on a two-attribute toy, and bosdis = 1.0 on the Chaabouni appendix example.
- **Reuse:** reimplement in numpy, about 150 LOC with no torch. Port the doctests as unit tests that must reproduce EGG's numbers.
- **Not in EGG, but needed for Crucible's in-world channels:**
  - Lowe et al. 2019 (arXiv:1903.05168): speaker consistency / positive signalling, positive listening, causal influence of communication (CIC).
  - Jaques et al. 2019 (arXiv:1810.08647): social influence.
  - Context independence (Bogin et al. 2018, arXiv:1809.00549).
  - Tree reconstruction error (Andreas 2019, arXiv:1902.07181).
  - Channel ablation and intervention: drop in task return when the channel is zeroed, shuffled or delayed.
- **Integration caveat:** Crucible supplies no semantics, so the "meaning" attributes for topsim/posdis must be *evaluator-side privileged features*, e.g. the materials or law outcomes in the sender's field of view at emission time. They must never be visible to agents.

## 7. MuJoCo MJX

- Lives in the MuJoCo repo: https://github.com/google-deepmind/mujoco (`mjx/`). Package `mujoco-mjx` 4.1.1 in `mjx/pyproject.toml` at `d233278` (2026-12-05); latest release tag 4.1.0. Apache-2.0.
- It is a JAX re-implementation of MuJoCo's articulated rigid-body and contact dynamics.
- **Verdict: nothing to reuse.** Crucible's substrate is a discrete 2-D lattice with an artificial chemistry. There are no joints, contacts, inertia or continuous collision.
- The only overlap is generic JAX idioms that Craftax and gymnax already provide: the static `Model` vs dynamic `Data` split, and vmap over worlds.
- If a continuous-physics side world is ever wanted, Kinetix/Jax2D (MIT) is the better 2-D candidate. It is out of scope for 6.0.

## 8. Proof kernel: Lean 4 vs a small self-contained kernel

**Lean 4** (https://github.com/leanprover/lean4; Apache-2.0)
- Stable v4.36.0 is tag commit `611c117`. The latest RC is v4.37.0-rc2 (`97c12b4`, 2026-12-02). Master is `1798f21` (2026-12-04). Very active.
- Pros:
  - an industrial-strength dependent type theory;
  - small trusted kernel relative to the system;
  - external re-checkers exist (lean4checker, nanoda, lean4lean).
- Cons for a *strict from-scratch, no-libraries, resource-bounded* track:
  1. **Toolchain size.** It needs the full elan/lake toolchain, hundreds of MB, plus a process launch per check, which is slow and hard to embed in a JAX loop.
  2. **"No libraries" is hard to enforce.** `Init` (Nat, Eq, tactics, `simp`, `decide`, `omega`…) loads by default. `prelude` mode exists, but the elaborator and tactic framework are themselves enormous prior knowledge.
  3. **Resource bounds.** `maxHeartbeats` and `maxRecDepth` bound the *elaborator* in units of about 1000 small allocations. We found no documentation that kernel checking honours an exact, deterministic step budget, so an external wall-clock/memory cap would be needed. That is non-deterministic.
  4. **Action space.** Agents would have to emit Lean surface syntax.
- **Verdict:** keep Lean as an *optional export target*. Theorems proved in Crucible's kernel can later be translated and cross-checked. It should not be the in-world kernel.

**Metamath-style kernel (recommended)**
- Metamath's whole proof check is: substitute variables in referenced axioms and theorems, evaluate an RPN proof on a stack, check disjoint-variable conditions, compare with the claimed statement.
  - The logic (axioms, syntax constructors, inference rules) is **data**: a `.mm` database.
  - So Crucible can *generate* axiom systems: propositional or equational calculi, or axioms derived from a world's own law language.
  - The kernel never changes.
- Implementations checked:
  - **mmverify.py** (https://github.com/david-a-wheeler/mmverify.py, cloned at `src/mmverify.py`, `63a2aa3`, 2025-06-07, MIT): 708 lines of Python, with compressed proofs and file inclusion.
    - We ran it on the Metamath book's `demo0.mm` (`bench/mm/demo0.mm`). It accepted theorem `th1 |- t = t`.
    - It **rejected** the same proof attached to a wrong statement `|- t = r` with `MMError: Stack entry ['|-','t','=','t'] does not match proved assertion ['|-','t','=','r']`.
  - **metamath-knife** (https://github.com/metamath/metamath-knife, `76fc9f7`, 2025-05-07, MIT or Apache-2.0): a fast Rust verifier, useful as a second, independent oracle.
  - `set.mm` (https://github.com/metamath/set.mm, CC0) is a large public-domain corpus for stress-testing the checker only. It is *not* given to agents.
- **Verdict:** implement Crucible's own Metamath-subset kernel, ~300–500 LOC in the reference backend. Its features:
  - **explicit integer resource bounds** with deterministic accounting: maximum proof length, stack depth, expression length, substitution size, and total symbol operations;
  - **world-generated axiom databases**, with no library;
  - proofs that are sequences of label ids, a natural discrete action space for learners;
  - **differential testing** against mmverify.py and metamath-knife on generated databases and on `set.mm` subsets.
- An alternative is a tiny LCF-style natural-deduction or term-rewriting kernel in Python. It is possible, but its soundness surface is larger and it has no external oracle to test against. Metamath wins on auditability.

## 9. Artificial chemistry / artificial life systems (design ideas)

| System | Version / commit | License | Ideas for Crucible (no code reuse unless noted) |
|---|---|---|---|
| **Stringmol** (https://stringmol.york.ac.uk/, code https://github.com/franticspider/stringmol) | v0.2.2, `52b5625` (2021-02-17) | GPL-2.0 | Molecules are opcode strings that act as **both program and data**. Binding probability comes from Smith-Waterman sequence alignment, so composition determines reactivity *and* behaviour. Energy flux drives the reactions. → In Crucible, compositional matter can carry a short code string. Use fixed-length strings with a Hamming- or prefix-match binding score (alignment is too expensive under vmap). |
| **Lenia / Flow-Lenia** (https://github.com/Chakazul/Lenia; https://github.com/erwanplantec/FlowLenia, arXiv:2212.07906) | Lenia `adfc542` (2022-03-16); FlowLenia `dce428c` (2024-02-08) | MIT; **no license file** | Flow-Lenia makes **mass conservation** a hard invariant (reintegration tracking). Its *parameter embedding* carries the update rule inside the matter, giving multi-species, locally varying laws. → Make conservation a hard invariant in Crucible and check it in tests; laws can be attached to materials. Continuous CA, so ideas only. |
| **Avida** (https://github.com/devosoft/avida) | `47f13da` (2025-01-27) | LGPL-3.0+ (avida-core) | Digital organisms run a **bounded virtual CPU** with heads and registers. Computing logic functions (NOT…EQU) earns CPU time ("merit"). → Template for the bounded deterministic VM, with fixed instruction budget and fair time slicing. The logic-task ladder is a ready grounded-computation probe suite. |
| **Tierra** (Ray 1991; legacy C) | n/a | not evaluated | A shared-memory soup, template-addressed jumps, a reaper and a CPU-time slicer. → Per-tick instruction budgets per VM; addressing by template instead of absolute addresses; garbage reclamation of dead structures. |
| **Chemlambda** (https://github.com/chorasimilarity/chemlambda-gui) | `8df1324` (2021-11-26) | GPL-2.0 | Local graph-rewrite "chemistry" in which lambda-calculus reduction *emerges* from molecule rewrites. → Evidence that a small set of local rewrite rules can be Turing-complete. Graph molecules do not fit a lattice, so ideas only. |
| **Gray-Scott reaction–diffusion** | equations | n/a | A two-field PDE (feed and kill) with a rich pattern zoo. → A cheap **continuous field layer** for energy, heat, chemical gradients or signal propagation (a convolution under JAX). This gives channels physics without semantics. |
| **Polyworld** (https://github.com/polyworld/polyworld) | `99debe8` (2025-09-21) | APSL-2.0 | An agent energy economy: metabolic cost scales with activity *and brain size*, and agents see and mate. → Energy accounting for agents and artifacts; population dynamics. |
| **Biomaker CA** (https://github.com/google-research/self-organising-systems, `self_organising_systems/biomakerca`, arXiv:2307.09320) | `3d5547c` (2026-01-09) | Apache-2.0 | **The most relevant JAX design** (`env_logic.py`). Cells *propose* `ExclusiveOp`s on targets, and **one random proposal per target wins**, which resolves conflicts under vmap. `ParallelOp`s cover commutative effects such as energy transfer. `compute_sparse_agent_cell_f(..., n_sparse_max)` argsorts the active agent cells, computes only the first `n_sparse_max`, and scatters back, giving sparse computation with fixed shapes. Nutrients and energy are conserved. → Adopt these three patterns as design (Apache, so small code borrowing is allowed with attribution). |
| **JaxLife** (https://github.com/luchris429/JaxLife, arXiv:2409.00853) | `28d97fe` (2024-08-11) | **no license file** | Agents program **robots by sending messages**, and the robots are Turing-complete (Rule 110 demo). Agents evolve by natural selection; there are terrain and weather systems. → Programmable artifacts driven by agent signals = Crucible's "activate artifact + grounded computation". Ideas only (no license). |

## 10. Intrinsic motivation baselines and continual-learning evaluation

**Code available, read here:**
- **RND, ICM, E3B**: in Craftax_Baselines (MIT, JAX/flax, gymnax API).
  - `ppo_rnd.py` covers RND (arXiv:1810.12894).
  - `ppo.py` provides ICM through `--train_icm`, with modules in `models/icm.py` (arXiv:1705.05363), and E3B through `--use_e3b` (arXiv:2210.05805).
  - `models/rnd.py` holds the RND network.
  - **Directly reusable**: copy and strip as was done for `ppo_rnn.py`.
- **Plan2Explore** (vendored at `/workspace/vendor-src/plan2explore`, https://github.com/ramanans1/plan2explore, `f8ba930` 2022-03-07, Apache-2.0, arXiv:2005.05960).
  - It is TensorFlow 1.14, Python 3.6-era: `tensorflow-gpu==1.14.0`, `dm-sonnet==1.27`, `numpy==1.15.4`. It is unrunnable today.
  - **Ideas only**: the intrinsic reward is the disagreement (variance) of an ensemble of one-step latent predictors, computed in imagination. Reimplement it on the future JAX RSSM as an ensemble head. DreamerV3 (vendored) lacks it.
- **LightZero** (vendored, v0.2.0, Apache-2.0, PyTorch): MuZero-family agents. Optional; prefer Stoix + mctx for JAX-native.

**Continual-learning evaluation protocols (adopt as the evaluation design)**
- **Accuracy matrix.** Build R[i, j] = performance on regime j after training through regime i, where a regime is a law set or world-generator distribution. Report:
  - ACC (average final performance);
  - **BWT** (backward transfer, i.e. forgetting);
  - **FWT** (forward transfer), as in GEM (arXiv:1706.08840).
  - Continual World (arXiv:2105.10919) is the RL protocol to copy: fixed task sequences, transfer measured against single-task reference runs.
- **Plasticity probes.** Measure learning speed on a fresh regime after long training (Dohare et al., Nature 2024, "Loss of plasticity in deep continual learning"). Track network-health statistics during training: dormant-neuron fraction (arXiv:2302.12902), feature effective rank and weight norm (arXiv:2303.01486).
- **Non-stationarity schedule** as an experiment-interface parameter: abrupt switches, gradual drift, and recurring regimes (for "re-learning is faster"). Survey: Khetarpal et al., arXiv:2012.13490.
- **Non-episodic operation.** Crucible is persistent, so evaluate with frozen-policy probes on forked world snapshots, not with episode resets.

---

## 11. Measured numbers (CPU only)

All runs used uniform-random actions unless a learner is named, `OMP_NUM_THREADS=1` (8 for Dreamer) and `JAX_PLATFORMS=cpu`. "pmap" means envs or agents split over D XLA host devices (`--xla_force_host_platform_device_count=D`) on D pinned cores. Best of 3 timed repetitions after compile. Raw data: `bench/results_env.jsonl`, `bench/results_ppo.jsonl`, `bench/results_lattice.jsonl`, `bench/dreamer_size1m.log`.

**Craftax env step only** (script `bench/bench_craftax_env.py`)

| Env | Envs | Reset mode | Parallelism | Cores | Compile + first (s) | Env steps/s |
|---|---|---|---|---|---|---|
| Craftax-Classic-Symbolic | 64 | auto (world gen every step) | vmap | 1 | 67 | **439** |
| Craftax-Classic-Symbolic | 64 | none (raw transition) | vmap | 1 | 25 | **9,338** |
| Craftax-Classic-Symbolic | 64 | optimistic (ratio 16) | vmap | 1 | 38 | **5,088** |
| Craftax-Classic-Symbolic | 1024 | optimistic | vmap (1 device) | 8 | 30 | **8,449** |
| Craftax-Classic-Symbolic | 1024 | optimistic | pmap, D=8 | 8 | 27 | **24,773** |
| Craftax-Classic-Symbolic | 4096 | optimistic | pmap, D=32 | 32 | 23 | **76,155** |
| Craftax-Symbolic (full) | 64 | none | vmap | 1 | 68 | **3,750** |
| Craftax-Symbolic (full) | 64 | optimistic | vmap | 1 | 105 | **1,625** |
| Craftax-Symbolic (full) | 1024 | optimistic | pmap, D=8 | 8 | 64 | **7,831** |

Takeaways:
- Auto-reset world generation dominates the cost: about 20× a step.
- One XLA CPU device does not use extra cores well: 1.7× on 8 cores.
- Splitting over host devices scales near-linearly: about 3,100 SPS/core for Classic at 8 cores and 2,400 SPS/core at 32 cores (the 32-core run shared the machine with other jobs).

**Learners** (scripts `bench/bench_ppo_rnn.py`, `bench/bench_ppo_pop.py`, both using the wandb-free copy of Craftax_Baselines `ppo_rnn.py`; Craftax-Classic-Symbolic, 64-step rollouts, 4 epochs × 8 minibatches)

| Learner | Config | Cores | Compile (s) | Total env steps/s (incl. learning) |
|---|---|---|---|---|
| PPO-RNN (GRU), layer 512 | 64 envs | 1 | 59 | **363** |
| PPO-RNN (GRU), layer 128 | 64 envs | 1 | 50 | **2,117** |
| PPO-RNN (GRU), layer 512 | 256 envs | 8 (vmap) | 30 | **1,839** |
| PPO-RNN (GRU), layer 512 | 1024 envs | 8 (vmap) | 24 | **2,597** |
| 8 independent PPO-RNN agents (pmap over agents), layer 128 | 8 × 64 envs | 8 | 36 (incl. first run) | **12,594 aggregate** |
| DreamerV3 size1m (0.79M params), dummy 64×64 image env | 4 envs, train_ratio 32, batch 16×64 | 8 | about 120 (init + compile) | **≈ 7 env steps/s in steady state** (fps/policy 6.7–7.3; fps/train 212–234; the first window with prefill showed 24.7/186) |

DreamerV3 numbers come from the `fps/*` metrics in `bench/dreamer_size1m.log` and `bench/dreamer_logs/size1m_dummy/metrics.jsonl`. The run was stopped after about 3.3k agent steps, once the throughput was steady. That is about 1.7 days per 1M env steps at train_ratio 32. A lower train_ratio or vector-only observations would cut this, but neither was measured.

**Crucible-style sparse chunk lattice prototype** (script `bench/bench_chunk_lattice.py`)
- Setup: a pool of 16×16 uint8 chunks with a neighbour table. Each step runs 4 pair passes (horizontal and vertical, even and odd) with cross-chunk halo gather and write-back. The law is per-world data.
- Correctness check: a swap-only law must conserve every material count. This test **caught a halo-slicing bug in the first draft**: `dynamic_slice` clamps out-of-range starts. The fixed version passes, `conservation_ok True`, for 16 and 64 chunks per world.

| Law evaluation | Worlds × chunks (cells/world) | Parallelism / cores | Compile (s) | World-steps/s | Mcell-updates/s |
|---|---|---|---|---|---|
| dense pair-reaction table (gather) | 64 × 16 (4,096) | vmap / 1 | 1.7 | 15,272 | **62.6** |
| dense table | 16 × 64 (16,384) | vmap / 1 | 1.8 | 3,924 | **64.3** |
| 16 typed rules via `lax.switch` (XLand-style) | 64 × 16 | vmap / 1 | 3.4 | 4,542 | **18.6** |
| dense table | 512 × 16 | pmap D=8 / 8 | 1.2 | 87,388 | **357.9** |
| `lax.switch` rules | 512 × 16 | pmap D=8 / 8 | 2.7 | 34,755 | **142.4** |

Takeaways:
- Compile laws to tables or a small fixed opcode set. Do not dispatch per typed rule with switch under vmap: it is 3.4× slower on 1 core and 2.5× slower on 8.
- A uniform data-driven kernel compiles in about 2 s, against 25–105 s for Craftax's hand-coded step.

---

## 12. Recommendations

### (a) JAX world-step pattern for the batched backend
1. **Functional, gymnax-compatible API with an agent axis.**
   - `reset_to_level(key, level, params) -> (obs, state)` and `step(key, state, actions[A], params) -> (obs[A], state, reward[A], done, info)`.
   - These follow jaxued's `UnderspecifiedEnv` and JaxMARL's `reset_state`, with arrays instead of dicts.
   - Ship adapters for gymnax/PureJaxRL, JaxMARL dicts, Jumanji/Stoix and DreamerV3 `embodied.Env`.
2. **Three-way parameter split**, following Craftax and XLand-MiniGrid:
   - `StaticConfig` (Python-static): chunk size S=16, chunk-pool capacity K, agent/artifact/VM/signal capacities, VM instruction budget, law-table sizes.
   - `Params` (traced, vmappable): the compiled law tables (pair reactions [M,M,·], unary transforms, energy deltas), law-program bytecode, and the generator genome.
   - `State` (traced, per world).
   - `vmap` over `Params` then runs *different universes* in one batch.
3. **State pytree layout** (one `struct.dataclass`):
   - `chunks: uint8/uint16[K, S, S, F]`: material id, energy and signal channels.
   - `chunk_xy: int32[K, 2]`, `chunk_live: bool[K]`, `nbr: int32[K, 4 or 8]` (−1 = void).
   - Sorted chunk keys for `jnp.searchsorted` lookup when allocating. Free slots come from `argmin(chunk_live)`.
   - Fixed-capacity entity pools with `alive` masks (Craftax `Mobs` pattern):
     - `agents` (pos, dir, energy, inventory as `(material_id, count)[slots]` multisets, never named items);
     - `artifacts` (structure hash, anchor, program pointer);
     - `vms` (pc, registers, small memory, remaining budget);
     - `signals`.
   - `key`, `t`.
4. **Sparse chunks are two-level.**
   - The device holds a **working set** of K chunks around the agents.
   - The persistent unbounded world lives host-side, in the reference backend's chunk store. Chunks are paged in and out at segment boundaries, never inside the jitted step.
   - Inside the step, cross-chunk interaction uses only neighbour-table gathers, i.e. the halo exchange the prototype validated.
5. **Step = scan-free fixed pipeline.**
   - (i) agent actions → proposals → **conflict resolution per target cell** (Biomaker CA `ExclusiveOp`: one random winner per target via scatter-max of random priorities);
   - (ii) substrate update by **Margolus/checkerboard pair passes with table gathers** and conservation-preserving laws;
   - (iii) the generic `activate(artifact)` runs the bounded VM for a fixed B instructions (`fori_loop`, masked) on only the activated artifacts, gathered with Biomaker's `n_sparse_max` argsort trick;
   - (iv) energy bookkeeping;
   - (v) egocentric observations: gather 3×3 chunks around each agent, then `dynamic_slice`.
6. **Batching.**
   - `vmap` over worlds, with agents as an axis inside each world.
   - `lax.scan` over T steps.
   - `pmap`/`shard_map` over **XLA host devices**: one device per 1–8 cores. This was 2.9× faster than single-device vmap at 8 cores.
   - Population learners: `vmap` or `pmap` over agent parameter stacks.
7. **Resets.**
   - Never run world generation inside every step.
   - Use an optimistic-reset wrapper (Craftax) or a **pre-generated world pool** refilled asynchronously, which suits a persistent world.
8. **Determinism and parity.**
   - Integer-only substrate arithmetic and threefry keys derived from `(world_seed, t, cell)`.
   - The reference backend reproduces the batched backend bit-exactly on small worlds.
   - Conservation and parity tests run in CI. The conservation test has already caught one real bug.

### (b) From-scratch learner baselines, in order
1. **Random**: uniform and sticky-random, written in-house in a few lines.
2. **Recurrent PPO (GRU)**.
   - Copy `Craftax_Baselines/ppo_rnn.py` (MIT); the cleaned copy is at `bench/ppo_rnn_nowandb.py`. PureJaxRL `ppo_rnn.py` (Apache) is the reference.
   - Use layer 128–256 on CPU; layer 512 is 6× slower.
   - Multi-agent: JaxMARL `ippo_rnn.py` (Apache) **modified for non-shared parameters** (vmap over an agent-param axis).
   - Add **RND / ICM / E3B** from Craftax_Baselines as exploration variants.
3. **World-model learner.**
   - (i) **DreamerV3** (vendored, MIT) at `size1m`/`size12m` through an `embodied.Env` adapter over the reference backend. It is the standard, but slow on CPU (measured), so budget it for small studies.
   - (ii) **MuZero via Stoix + mctx** (Apache, JAX-native, Anakin) for high-throughput model-based runs.
   - (iii) Later, an in-house JAX Dreamer-lite RSSM with a Plan2Explore-style ensemble-disagreement head.

### (c) Proof kernel
- Build an in-house **Metamath-subset kernel**:
  - generated axiom databases and no libraries;
  - RPN label-sequence proofs;
  - explicit integer budgets on proof length, stack depth, expression length and substitution work;
  - deterministic step accounting.
- Differential-test it against **mmverify.py** (MIT) and **metamath-knife** (MIT/Apache).
- Lean 4 serves only as an optional external export and cross-check.

### (d) Curriculum algorithm
- Use **ACCEL-style replay with mutation (jaxued `LevelSampler`, Apache) scored by SFL learnability p(1−p)**.
  - A "level" is a world-generator genome: law program, terrain/noise parameters and seed. A mutation is a small edit to the law program or terrain.
  - Where there is no binary success signal, fall back to PVL/MaxMC scores (jaxued `utils.py`).
- Generate probe tasks **backward from goals** (XLand-MiniGrid ruleset generator) so they are solvable by construction.
- For the population-level outer loop, add POET's **minimal criterion** and **PATA-EC novelty** (ideas only).
- Defer PAIRED: it needs an RL generator over law programs and is unstable.

### (e) Emergent-communication metrics
- Port **EGG's topsim, posdis, bosdis, message entropy and MI** to numpy, with EGG's doctests as golden tests.
- Add causal and behavioural measures for in-world channels:
  - Lowe et al. speaker consistency / positive signalling, positive listening and **CIC**;
  - Jaques social influence;
  - context independence;
  - channel-ablation return deltas.
- Compute "meanings" only from evaluator-side privileged features.

---

## Appendix: paths
- Clones: `/workspace/crucible6-work/research/src/{Craftax,Craftax_Baselines,purejaxrl,JaxMARL,dm_alchemy,poet,jaxued,minimax,EGG,xland-minigrid,mmverify.py}`; metadata-only clones in `src/_meta/`.
- Vendored (read in place): `/workspace/vendor-src/{dreamerv3,plan2explore,LightZero}`.
- Benchmarks: `/workspace/crucible6-work/research/bench/`:
  - `bench_craftax_env.py`, `bench_ppo_rnn.py`, `bench_ppo_pop.py`, `bench_chunk_lattice.py`;
  - `ppo_rnn_nowandb.py`, `cb_wrappers.py` (MIT copies);
  - `run_batch{1..4}.sh`, `results_*.jsonl`;
  - `mm/demo0.mm`, `dreamer_size1m.log`.
- Venvs: `/workspace/crucible6-work/research/venv/{craftax,dreamer}` (CPU-only, private).
