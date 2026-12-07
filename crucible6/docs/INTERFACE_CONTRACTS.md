# Crucible 6.0 interface contracts (v1.1, milestone M1)

v1.1 (2026-12-06, D6-11): rulings C1-C4 of workstream CD and the batched params layout; changes are marked [v1.1].

Owner: the technical lead. Changing anything here needs a DECISION_LOG entry and a version bump of the affected
contract; implementations cite the section they implement. Code-level source of truth for names, dtypes and shapes:
`crucible6/src/crucible6/{config,schema,rng}.py`.

## 1. Package layout and ownership

```
crucible6/src/crucible6/
  config.py schema.py rng.py      lead (contract code)
  gen/        world generator: chemistry, terrain, sources, admission          WS-D (+K later)
  ref/        reference backend (numpy, clear loops, correctness)              WS-C
  jaxb/       batched backend (JAX: jit, vmap over worlds, scan over ticks)    WS-M
  kernel/     canonical serialisation, run store, checkpoint/replay/fork,      WS-B
              trace levels, metering
  env/        experience interface: observe, signals, episode API, wrappers    WS-E
  learn/      learners: random, frozen, recurrent PPO (Track A), adapters      WS-L
  evalx/      experiment registry, protocols, statistics, acceptance runners   WS-N
  iso/        process isolation for untrusted learners (later milestone)        WS-O
crucible6/tests/   test_<package>_*.py, owned by the package's workstream
crucible6/docs/    lead + P
```
Python >= 3.11, numpy, jax[cpu] (x64 enabled inside `jaxb` only via `jax.config.update("jax_enable_x64", True)`
at import), flax/optax for learners. Every module imports only from packages to its left in the dependency order
`config/schema/rng -> gen -> ref | jaxb -> kernel -> env -> learn -> evalx`; `kernel` may import `ref` (replay).

## 2. World generation (`crucible6.gen`)

```python
params = gen.generate(cfg: WorldConfig, seed: int) -> dict[str, np.ndarray]   # schema.param_fields order
state0 = gen.initial_state(cfg, params, seed: int) -> dict[str, np.ndarray]   # schema.state_fields order
report = gen.admit(cfg, params, state0) -> {"admitted": bool, "checks": {...}}
```
Deterministic in (cfg, seed): every draw uses `rng.hash4(np, seed, 0, STREAM_GEN, counter)` (or STREAM_INIT for
placement) with an explicit counter; never `np.random`.

**Chemistry.** `n_atoms` atom types with hidden base energy `atom_e[a]` in [1, atom_energy_max] and mass
`atom_m[a]` in [1, 10]. `n_species` species, each a distinct nonzero composition vector over atoms with total size
in [1, max_atoms_per_species]; at least one species per atom type is monatomic only if the draw produces it (no
forced structure). `species_mu[k] = comp[k] . atom_e + bond[k]`, bond drawn in [-bond_energy_max, bond_energy_max],
then shifted so every mu >= 1. `species_mass[k] = comp[k] . atom_m`. `species_cond[k]` in [0, 4],
`species_mobility[k]` in {0, 0, 1, 2} (drawn). Candidate reactions: all pairs (reactant multiset, product multiset)
of total size <= 2 + 2 with coefficients <= max_coeff such that `comp^T reactants == comp^T products` (atoms
conserved exactly) and reactants != products; enumerate deterministically, then draw `n_reactions` without
replacement (fewer if fewer candidates; record the count). Each drawn reaction gets activation in
[0, activation_max] and, with probability p_catalysed, a catalyst species not among its reactants or products.
`rx_delta_e = mu . reactants - mu . products`. The richness of the candidate set grows with the budget; there is no
template list of reaction kinds.

**Terrain and processes.** Integer value-noise terrain (rock where noise < rock_fraction quantile), soil/floor
otherwise; deposits of random species (1..deposit_max units) in deposit_fraction of non-rock cells; `n_sources`
renewable sources on non-rock cells, each emitting 1 unit of one species every `period` ticks at
`(tick + phase) % period == 0`; sunlight map: sun_fraction of cells get 1..sun_max per tick (a smooth band, not
uniform noise, so gradients exist). `terrain_cond = [8, 1, 12]` (floor, rock, soil).

**Initial state.** Agents placed on distinct passable non-solid cells chosen by STREAM_INIT, `dir` from the same
stream, `energy = agent_energy_init`, empty carry, all other agent fields 0, `agent_last_action = A_WAIT`,
`agent_last_ok = 1`. Initial heat = 0 everywhere. Ledgers 0.

**Admission** (no scripted solution required): (a) well-formed: every reaction conserves atoms; dtypes/shapes per
schema; (b) stable: a no-agent run of 2,000 ticks on the reference backend never exceeds 2**30 in any cell field
and conserves energy and atoms exactly (section 3.4); (c) nondegenerate: in that run at least one spontaneous
reaction fires and the heat field is not constant; (d) intervention opportunity: some exothermic reaction
(`rx_delta_e > react_cost`) has all reactants obtainable (present in deposits/sources, or producible by a
spontaneous reaction from obtainable species within 2 steps); (e) observable consequence: that reaction's energy
gain exceeds `react_cost + basal_cost` so an agent can perceive it through `agent_last_denergy`. A world failing
any check is rejected and the next generator seed is tried (record rejections and reasons).

## 3. Transition semantics (`ref.step`, `jaxb.step`) — the core contract

```python
state1, events = step(cfg, params, state0, actions)   # actions: int32[A], one flat action id per agent slot
```
Pure function; `state0` is not mutated (reference returns copies). Dead agents' actions are ignored. [v1.1] Action
ids must be valid (`0 <= a < n_actions`); the reference raises on an invalid id, the batched backend's behaviour on
invalid ids is undefined, and callers (VecEnv, learners) guarantee validity. Equivalence is tested on valid ids.
The agent-order seed is `params["seed"]`.
*Amended by D6-70 (C6-ISO-15):* `step(cfg, params, state, actions[, utter], *, noise_key=None)`. `noise_key` is
read only by v4 worlds with `measure_noise > 0` (contract v4 3.4) and ignored otherwise. The jaxb params layout may
carry it as `noise_key` (not a schema param: never hashed, serialised or stored; `to_numpy` drops it).

[v1.1] **Params layouts.** The canonical params (schema.param_fields, what `gen` returns, what `ref` consumes and
what `kernel.canon.params_hash` hashes) have per-world lengths R (reactions) and S (sources). The batched backend
uses a padded layout: `rx_*` padded to `R_max = cfg.chemistry.n_reactions` and `src_*` to `S_max = cfg.n_sources`
with inert entries plus masks `rx_valid` / `src_valid` (int32, 1 = real; real entries form a prefix); padded
entries never fire or emit. `jaxb.layout.pad_params` / `unpad_params` convert exactly. Note [v1.1]: with each
reaction side limited to 2 units, `max_coeff > 2` has no effect (coefficient 2 means one species twice). Integer
arithmetic only; `>>` is arithmetic shift on non-negative values; division never appears.

### 3.1 Order of operations within one tick t = state0["tick"]
1. **Basal upkeep.** For every alive agent: `c = min(basal_cost, energy)`; `energy -= c`; `heat[pos] += c`.
2. **Agent actions** in order `rng.agent_order(xp, seed, t, A)` (conflict resolution: earlier agents act first and
   see the effects of earlier agents within the tick). For agent i (alive):
   * `cost = action_cost(a)`. If `energy < cost`: the action fails (no effect, nothing charged).
   * Otherwise charge first: `energy -= cost; heat[pos] += cost` (work is dissipated as heat where the agent stands),
     then apply the effect. If the effect fails, the cost stays charged.
   * Front cell `f = pos + DIRS[dir]`. A cell is **solid** if `terrain == ROCK` or `matter . species_mass >=
     solid_mass`. A cell is **occupied** if an alive agent other than i stands on it.
   * `MOVE`: succeeds iff f is in bounds, not solid, not occupied; then `pos = f`.
   * `TURN_L` / `TURN_R`: `dir = (dir + 3) % 4` / `(dir + 1) % 4`; always succeeds.
   * `GRASP(k)`: f in bounds, `terrain[f] != ROCK`; `n = min(grasp_units, matter[f,k], carry_cap - sum(carry))`;
     succeeds iff n > 0; moves n units cell -> carry.
   * `RELEASE(k)`: f in bounds, `terrain[f] != ROCK`, f not occupied; `n = min(grasp_units, carry[k])`; succeeds
     iff n > 0; moves n units carry -> cell (a cell may become solid: agents build).
   * `REACT`: the agent catalyses its carried matter: the first reaction r in index order with `carry >=
     rx_reactants[r]` (elementwise), `rx_catalyst[r] == -1 or carry[catalyst] >= 1`, and `energy + rx_delta_e[r]
     >= 0` is applied once: `carry += products - reactants; energy += rx_delta_e[r]`. Activation thresholds do not
     apply inside an agent. Succeeds iff some reaction applied. Then `energy = min(energy, agent_energy_cap)`; any
     excess above the cap is released as heat at `pos` (conservation).
   * `APPLY_HEAT`: `n = min(heat_units, energy)`; f in bounds and not ROCK; succeeds iff n > 0; `energy -= n;
     heat[f] += n`.
   * `EMIT(s)`: always succeeds; sets `signal_next[i] = s + 1`.
   * `WAIT`: succeeds; no effect.
   * Record `last_action = a`, `last_ok`.
3. **Signals.** `agent_signal = signal_next` (0 for agents that did not emit this tick).
4. **Deaths.** Alive agents with `energy == 0` die: `alive = 0`; their carry is added to `matter[pos]`; carry = 0.
5. **Environment processes**, over all cells:
   1. Sunlight: `heat += sun`; `ledger_energy_in += sum(sun)`.
   2. Sources: for each source s with `(t + phase[s]) % period[s] == 0` and `terrain != ROCK` at its cell:
      `matter[y,x,species] += 1`; `ledger_atoms_in += species_comp[species]`; [v1.1] the emitted unit's chemical
      energy is external input too: `ledger_energy_in += species_mu[species]` (and `events["energy_in"]` counts
      sunlight plus emitted chemical energy).
   3. Spontaneous reactions: for each cell independently, for r = 0..R-1 in order: if `matter >= reactants`,
      catalyst present (`matter[catalyst] >= 1` or none), `heat >= rx_activation[r]`, and `heat + rx_delta_e[r] >=
      0`: apply once (`matter += products - reactants; heat += rx_delta_e[r]`). Cells with an alive agent on them
      react too (agents stand on matter). ROCK cells hold no matter and never react.
   4. Heat diffusion: per-cell conductance `g_c = min(16, terrain_cond[terrain] + sum_k species_cond[k] *
      min(matter[k], 3))`; edge conductance `g = min(g_a, g_b)` for every horizontal and vertical neighbour pair
      (no wraparound); flow from a to b `f = sign(d) * ((|d| * g) >> cond_shift)` with `d = heat_a - heat_b`, all
      flows computed from the pre-diffusion field and applied simultaneously. (With cond_shift = 7 and g <= 16 each
      edge moves at most 1/8 of the difference, so no cell goes negative.)
   5. Mobile matter: for each species k with mobility m > 0 and each edge between two non-ROCK cells:
      `f = sign(d) * ((|d| * m) >> mobility_shift)`, `d = matter_a[k] - matter_b[k]`, simultaneous, exact.
   6. Radiation: `loss = heat >> rad_shift`; `heat -= loss`; `ledger_energy_out += sum(loss)`.
6. **Bookkeeping.** [v1.1] `agent_last_denergy = energy_after - energy_before_tick` for every agent that was alive
   at the start of the tick, including agents that died during it (their energy_after is 0, so the loss at death is
   visible to the viability signal); 0 for agents already dead before the tick;
   `agent_age += 1` for alive agents; `tick += 1`.

### 3.2 Events (batched record of one tick)
`events` is a dict of fixed-shape arrays (so it vmaps): `actions[A]`, `ok[A]`, `died[A]`, `rx_cell_count[R]`
(spontaneous reaction firings per reaction), `rx_agent_count[R]` (agent-catalysed firings), `energy_in`,
`energy_out`, `atoms_in[NA]`. Trace levels decide what the kernel keeps (section 4).

### 3.3 Equivalence
`jaxb.step` must equal `ref.step` bit for bit on every field for any params/state/actions of the schema. The
equivalence suite runs >= 20 generated worlds x 300 ticks of random actions (including deaths, solid cells,
catalysed reactions, simultaneous movement conflicts) and compares `kernel.canon.state_hash` every tick.

### 3.4 Invariants (acceptance E2)
With `E(state) = sum(heat) + sum(alive-or-dead agent energy) + sum_cells matter . mu + sum_agents carry . mu` and
`atoms(state) = sum_cells matter . comp + sum_agents carry . comp`, for every tick:
`E(s_t) = E(s_0) + ledger_energy_in - ledger_energy_out` and
`atoms(s_t) = atoms(s_0) + ledger_atoms_in - ledger_atoms_out`, exactly. Also: no negative quantity anywhere; at
most one alive agent per cell; an agent never moves INTO a solid cell. (RELEASE targets an unoccupied front cell,
so agents cannot bury each other; a source, a spontaneous reaction or a death may still make the cell under an
agent heavy: the agent stays where it is and cannot re-enter that cell once it leaves. Documented behaviour.)

## 4. Kernel (`crucible6.kernel`)

```python
canon.serialize(fields: dict, schema: list) -> bytes      # header "C6S1", schema version, then per field in order:
                                                          # name, dtype, shape, little-endian C-order bytes
canon.state_hash(state, cfg) -> str                       # sha256 hex of serialize(state, schema.state_fields)
canon.params_hash(params, cfg) -> str
store = RunStore(root)                                    # one directory per run; no database per event
store.init(cfg, seed, params, meta) -> run_id             # writes manifest.json (cfg json, seed, spec hash,
                                                          # params hash, code commit, schema version)
store.checkpoint(state, learner_state=None) -> sha        # content-addressed blobs/<sha>.c6s (+ learner blob)
store.load(sha) -> state
store.append(tick0, actions[T, A], events_summary)        # chunked action log (npy) + per-chunk summaries
store.replay(from_sha, to_tick, backend="ref") -> state   # re-executes recorded actions; verifies every recorded
                                                          # checkpoint hash on the way; raises on divergence
store.fork(sha, branch: str) -> run_id                    # new run sharing history up to sha (counterfactuals)
```
Trace levels: 0 = actions only (always kept: replay needs them), 1 = + per-chunk summaries (accounting totals,
reaction counts), 2 = + per-tick events, 3 = + per-tick state hashes. Checkpoints every N ticks (config of the run).
Learner state (params, optimizer, recurrent state, RNG) is checkpointed beside the world state with its own hash.
**Metering:** world transitions never read clocks; computation inside the world (later: VM instructions, artifact
execution) is metered by deterministic operation counts. Wall time and host resource use are recorded only in run
metadata, never in state. Nondeterministic external inputs (none in M1) would be recorded as explicit events.

## 5. Experience interface (`crucible6.env`)

```python
obs = env.observe(xp, cfg, params_public, state) -> {"grid": f32[A, V, V, C], "vec": f32[A, D]}
r   = env.signal(xp, cfg, mode, state_prev, state_next) -> f32[A]
```
`observe` is backend-generic (written against the array API shared by numpy and jax.numpy). `params_public` is the
params dict with every `schema.HIDDEN_PARAMS` key removed (`sun`, `src_species/y/x` positions are physically
observable only through local consequences; they are passed only because the window shows matter/heat, never the
maps themselves — `observe` must not read `sun` or sources). Window: V x V cells centred on the agent, rotated so
the agent faces up (row 0 = ahead). Channels per `schema.obs_grid_channels`: terrain one-hot; matter_k =
log2(1 + units) / 8; heat = log2(1 + heat) / 16; blocked (solid); agent (another alive agent); out_of_bounds;
signal_s (an alive agent in the cell emitted s last tick). Vector per `schema.obs_vec_fields`: energy / 1000;
denergy / 32 (clipped to [-1, 1]); last_ok; log2(1 + heat_here) / 16; carry_total / carry_cap; carry_k / carry_cap;
last_action one-hot. Nothing else (no species properties, no reaction tables, no ids, no time-to-horizon).

Signal modes (environment-provided, declared per experiment): `observation_only` (0), `viability`
(`agent_last_denergy / 16`), `survival` (1 per tick alive). Intrinsic rewards are computed by learners, never by
the environment. Episode API (micro-worlds):

```python
E = env.VecEnv(cfg, backend="jax", n_worlds=B, mode="viability", world_seeds=iterable, horizon=cfg.horizon)
obs = E.reset(key) ; obs, r, done, info = E.step(actions[B, A])
```
An agent's episode ends at death or horizon; a world resets when all agents are done (new world seed from the
iterator; training and sealed evaluation seed sets are disjoint and declared in the experiment registry).

## 6. Learners (`crucible6.learn`), Track A for M1

`learn.random_policy`, `learn.frozen(init_seed)` (randomly initialised network, never updated), and
`learn.ppo_rnn` (recurrent PPO from random init: conv encoder over the grid + MLP over vec + GRU core, purejaxrl
style, one shared policy over agents as independent actors). Interface:

```python
L = Learner(cfg, seed); ls = L.init(); a, ls = L.act(ls, obs, key); ls, metrics = L.update(ls, batch)
L.save(ls) -> bytes ; L.load(bytes) -> ls ; L.param_count() ; L.declared_priors() -> dict  (Track A: architecture,
initialisation, hyperparameters only; no pretrained weights, no demonstrations, no language)
```

## 7. Evaluation (`crucible6.evalx`)

Experiment registry (`docs/EXPERIMENT_REGISTRY.json`): every experiment is registered (hypothesis, metric,
thresholds, seeds: training world seeds, sealed evaluation world seeds, learner seeds; controls; budget) BEFORE it
runs; results append raw-metric file paths, code commit, hardware, wall time. Statistics: paired bootstrap 95% CI
over evaluation worlds, >= 5 learner seeds, Holm correction across controls.

## 8. Isolation model (target; M1 status in PROGRESS)

Processes: orchestrator (holds secrets, registry, sealed seeds) -> simulator (world + params) -> evaluator (sealed
probes) ; learner processes receive observations and send actions over a pipe, run as a separate uid with no
read access to the repository, params, stores or seeds (Landlock/seccomp from the C5 sandbox where usable), no
network. M1 trains Track A baselines in-process (our own code, which only reads `observe` output); this is
documented as not yet satisfying E11.
