# Mode B: the persistent open-ended Universe runner (WS-PERSIST, R1)

Governing text: RECOVERY_DIRECTIVE.md sections 7 (Mode A vs Mode B), 8 (compositional primitives, no hard-coded
achievement actions), 14 (exact accounting) and 16 (long-horizon persistent experiments); DISCOVERY_DIRECTIVE.md
Part III 17 (persistent continual learning stream) and Phase 7 (open-ended evolution). Contracts reused unchanged:
INTERFACE_CONTRACTS v1.1 (kernel store, section 4), v2 (bonds, excitation, marks, artifacts), v3 (communication,
TRANSFER, pooled PUSH, respawn 3.9), v4 (MEASURE, INSCRIBE / READ records), v5 (the learner-environment contract).

Status: DESIGN (this file is committed before the code). Implementation: package `crucible6.universe`, tests
`tests/test_universe_*.py`, CLI `scripts/universe_run.py`. Everything this workstream produces is ENGINEERING
infrastructure. A Mode B run verifies mechanics; it is never by itself evidence of learning, discovery or open-ended
progress.

## 0. What Mode B is, and what it is not

Mode A (the controlled laboratory) runs learners on pools of generated worlds that are reset after every episode
(VecEnv auto-reset at the horizon or when every agent is dead), so every episode starts from a world's initial state.
Mode B keeps ONE world alive for the whole experiment: no reset of its physical or technological state ever happens.
Agents die and are born (the v3 respawn rule), learners keep learning online between rollouts, and every artifact,
inscription, displaced unit of matter, depleted deposit and accumulated heat carries forward to every later tick.

Mode B is not a task. The learner receives no task list, historical progression, technology tree, named achievement,
evaluator goal, family name, mechanism description or success criterion. Its inputs are exactly the v5 observation
fields and the experiment's declared signal mode (section 9). Everything the runner measures about artifacts,
reactions, communication and transmission is computed evaluator-side and written to evaluator-side files.

## 1. Shared with Mode A (same laws and primitives)

| layer | Mode A (families A-C, Phase 2) | Mode B (this runner) |
|---|---|---|
| transition | `crucible6.ref.step` (v1 profile for families A-C); `jaxb` bit-identical | the same `ref.step` dispatcher (v1..v4 worlds); `jaxb` optional, bit-identical (cross-backend replay) |
| world generation | `gen` chemistry / terrain / sources / m2-m4 generators; families select laws from `gen.chemistry` candidates | `gen.generate_admitted(cfg, seed)` (the same generators and admission), or any explicit `(cfg, params, state0)`, including a Family A-C `DiscWorld` |
| observation | `env.observe` + `env.public` (sensing_v3, cell_solid), v5 packed `{grid, vec}` | identical functions, identical layouts |
| signal | `env.signals.signal(mode)` declared per experiment | identical (default `viability`) |
| learners | v5 adapters, `learn.pop.PopLearner` (factorised action + symbol heads) | `PopLearner` (independent groups) for recurrent PPO; uniform random over `env.capabilities.action_space` |
| accounting | `benchmarks.step_accounting` (StepCounters, active transitions only) | the same definitions, kept per agent slot, per mind and per population (section 6) |
| records | `telemetry` run_record v2 | the same writer and schema; extra evaluator-side JSONL for long-horizon world statistics |
| persistence | `kernel.store` checkpoint / replay / fork | the same store; utterances are packed into the logged action code (section 7.1) |
| artifacts | `artifacts.tracker`, `artifacts.probe` (removal, placebo) | the same tracker (evaluator side, every tick) and removal modes in counterfactual branches |

A Mode B world is an ordinary world of the existing physics. The default Mode B configuration (section 2) is a v4 world
(m2 + m3 + m4 set), the strict superset of the Mode A v1 profile: with `m2 = m3 = m4 = None` the same code computes
exactly the v1 transition the families use. The runner also accepts a Family A-C world (`gen.disc.generate`) and runs
it persistently (no reset); those v1 worlds have no respawn and no renewable sources, so the population dies out and
the world then only evolves by its own environmental processes. That is a valid persistence test, not the default.

### 1.1 Primitive inventory (directive section 8) and gaps

Every primitive section 8 lists already exists in a v4 world, so Mode B adds NO new primitive and NO hard-coded
achievement action:

| section 8 primitive | where it lives |
|---|---|
| movement, orientation | MOVE, TURN_L, TURN_R (v1) |
| grasp, transport, release | GRASP(k), RELEASE(k), carry store (v1) |
| chemical transformation | REACT (agent-catalysed), spontaneous reactions with activation / catalysis / generated conditions (v1, v2.1) |
| heating, energy exchange | APPLY_HEAT, heat field with composition-dependent conduction, sun, radiation (v1) |
| attach, detach, push structures | ATTACH(rel), DETACH(rel), PUSH, pooled PUSH (v2, v3) |
| material excitation | ACTIVATE, excitable / inhibiting species, refractory dynamics (v2) |
| measurement | MEASURE(q) (v4), assay sensor profile (v3) |
| marking, inscription | MARK(v) (v2), INSCRIBE / READ records that move with matter (v4) |
| communication | parallel utterances B symbols per tick, or EMIT (v3) |
| resource transfer | TRANSFER_M(k), TRANSFER_E (v3) |

Gaps found while designing Mode B, and the decision for each:

1. **No age-based mortality.** Agents die only of energy exhaustion. Generational turnover therefore arises from the
   physics, not from a schedule. A lifespan rule would be a new world rule; nothing in the plain persistent condition
   needs it, so it is NOT added (section 8 requires a justification no current experiment provides).
2. **Births are an explicit external energy source** (v3 3.9, M7: `respawn_energy` booked in `ledger_energy_in`),
   not a draw from a world reservoir (v3 open question 7). A closed-economy population would need a new rule; NOT
   added. Mode B reports birth energy separately in its resource statistics so the inflow is never hidden.
3. **The kernel store logs `int[T, A]` actions only**, while v3 parallel-channel worlds also take utterances
   `int[A, B]`. Solved without any world or store change by a bijective packed action code (7.1); the store's own
   replay, verify and fork then cover utterances too.
4. **Renewable resources** are the existing sun (heat) and generated renewable matter sources (`src_*`, period and
   phase); deposits are nonrenewable. Mode B uses exactly these; no regeneration rule is added.
5. **The VM (EXEC)** is reference-backend only and off by default (M2 L11). Mode B keeps it off by default.

## 2. The world

A Mode B world is declared by a `UniverseSpec` (canonical JSON, sha256 = the universe identity):

* `world`: `{"source": "generated", "cfg": <WorldConfig JSON>, "seed": s}` (params and state0 from
  `gen.generate_admitted`) or `{"source": "family", "family": name, "seed": s, "split": "train"|"val"}`.
* Default configuration (development): 20 x 20, 6 agents, view 7, default chemistry (K = 6, R = 8), sun on 35 % of
  cells, 6 renewable sources, 10 % deposit cells; `m2 = M2Config()` (bonds, push, excitation, marks, contact
  conduction, generated reaction conditions), `m3 = M3Config(respawn=True)` (parallel channel B = 2, comm range 3,
  TRANSFER, pooled PUSH, respawn delay 32, birth energy = agent_energy_init), `m4 = M4Config()` (MEASURE, records of
  length 16). 56 action ids + 2 symbol positions over 0..4.

## 3. What persists, and what does not

The world never resets. Every state field of the world's schema carries forward from tick to tick and is restored
bit for bit from any checkpoint:

| persists | state fields / store | notes |
|---|---|---|
| physical state | `cell_terrain`, `cell_matter`, `cell_heat`, `cell_excite` | matter moved, reacted, depleted or deposited stays where the physics leaves it |
| artifacts | `cell_bond` (bonded structures), `origin` motion via PUSH | identity is evaluator-side (`artifacts.tracker`, ruling L4); the structure itself is world state |
| environmental modifications | `cell_mark`, `cell_record`, matter arrangements | marks and records are inscriptions; records move with their matter (v4 3.5) |
| communication records | world: `agent_utter` (one tick), `agent_speech` (own FIFO), marks, records; evaluator: the action log holds every utterance ever sent | speech is one-tick by physics (v3 3.6); persistent communication is inscription |
| resources | `ledger_energy_in/out`, `ledger_atoms_in/out`, deposits in `cell_matter`, sun / sources in params, agent energy and carry | regeneration (sun, sources) and depletion (deposits, REACT) exactly as the physics computes them |
| population state | `agent_alive/pos/dir/energy/carry/age/respawn`, `agent_reading/read` | dead slots wait `respawn_delay` ticks and are born again (v3 3.9) |
| learned weights | PopLearner parameters, optimiser state, RNG per mind; mind table | in every joint checkpoint (kernel store learner blob) |
| knowledge transmission | whatever crosses between minds through the world (records, marks, artifacts, utterances, transfers) | measured by evaluator-side hooks (section 10) |

What does NOT persist, by design:

* **Speech beyond one tick.** Delivery is a function of the end-of-tick state (v3 3.6); an utterance not heard in the
  next observation is gone from the world. Persistent communication must be built from marks and records (physics,
  not a Mode B rule). The evaluator keeps the full utterance history in the action log.
* **A learner's episode state across its body's death.** When a slot dies, its episode ends (`terminated`); when it is
  born again its first action carries `first = True`, which resets the recurrent state (the purejaxrl / VecEnv v3
  convention). Accumulated knowledge (weights, optimiser) is what the newborn policy condition decides (section 4).
* **Half rollouts.** Joint checkpoints are taken only at learner update boundaries, so no partially filled rollout
  buffer is ever in a checkpoint (v5 5.1 rule for on-policy adapters). A resume therefore restarts exactly at a
  boundary.
* **Per-tick events at trace level 1.** The main line stores actions every tick and per-chunk event sums plus
  end-of-chunk state hashes; per-tick events and states are regenerated exactly by replay (trace 2 / 3 are available
  for short runs and branches).
* **Learner blobs of intermediate checkpoints** may be pruned after the run moves past them (section 11), with their
  hashes recorded. World states of every checkpoint are kept, so replay and counterfactual branching remain possible
  from every checkpoint.
* **Artifact identity inside the world.** The world transition never knows that an artifact exists (ruling L4).

## 4. Agents entering and leaving

* **Leaving:** an agent leaves its body only by death (energy exhaustion; v1 rule). Its episode ends with
  `terminated = True` on the death tick. Nothing else removes an agent.
* **Entering:** with `m3.respawn`, a dead slot is born `respawn_delay` ticks later at a hash-ordered free cell with
  `respawn_energy` (an explicit, ledgered source), empty carry and age 0 (v3 3.9). The physics decides when; the
  runner never adds, removes or moves a body.
* **Which learner state a newborn gets** is a learner configuration (v3 3.9: "not a world rule"), declared in the
  `UniverseSpec` as `newborn` and recorded in the store manifest, run_start and every epoch line. Never silent.
  * `inherit` (default): the slot's mind continues. Weights, optimiser state and accumulated experience carry over;
    only episode state (recurrent state) resets. Knowledge persists inside the individual.
  * `newcomer`: the slot gets a NEW mind with freshly initialised weights, optimiser and RNG (seed derived from the
    learner seed and the new mind id), and the retired mind's unconsumed rollout rows are discarded (counted as
    discarded transitions). Knowledge can then survive the individual only through the world: artifacts, marks,
    records, matter arrangements, utterances of living agents, transfers. This is the cultural-transmission condition.
  * Not implemented, and not to be used silently: copying weights from another mind ("inheritance" through a
    non-physical channel). It would bypass the world and would need its own declared condition.
* **Population kinds** per slot are declared (`slots`: `"ppo"` or `"random"`). Random minds sample uniformly over the
  configuration's valid action ids and symbols (`env.capabilities.action_space(cfg).sample`). PPO minds are the
  independent groups of one `learn.pop.PopLearner` (one parameter set, optimiser and RNG per slot; the only route
  between learners is the world, ruling M10).

## 5. Online learning without world reset

* The runner alternates: act for `rollout` ticks (T, default 64) with every mind, then one update per trainable mind
  on its own valid rows (factorised PPO, `PopLearner.update`), then continue in the SAME world. The world clock never
  stops for an update.
* Transition flags per slot and tick (identical to VecEnv v3 without a horizon): `valid` = alive at the start of the
  tick; `done` = (valid and dead after the tick) or born on the tick; `first` of the next row = done. There is no
  truncation in Mode B (no horizon); the rollout boundary is bootstrapped with the value of the next observation
  (a continuing task).
* Reward = the declared signal mode only (`env.signals.signal`); 0 for slots not alive at the start of the tick.
* Acting randomness is derived from (learner seed, tick) by the harness and handed to the minds as an opaque seed, so
  acting is a deterministic function of (learner state, observation, tick); no RNG state needs to be checkpointed
  beyond the minds' own training RNGs.
* Frozen evaluation (branches, section 8) restores the minds from a checkpoint and never updates them.

## 6. Accounting (directive section 14, contract v5 section 6)

All counters are exact integers maintained by the harness:

| counter | definition |
|---|---|
| `world_ticks` | ticks of the main line (one world) |
| `slot_steps` | world_ticks x n_agents |
| `agent_environment_transitions` (active) | sum over ticks of agents alive at the start of the tick; dead / awaiting-respawn slots are never counted |
| `inactive_slot_steps` | slot_steps - active |
| per slot | active transitions, births, deaths |
| per mind | lifetime active transitions (all experience its weights acted on), transitions consumed by its updates, discarded transitions, updates, gradient updates, replayed transitions (PPO: (update_epochs - 1) x consumed), bodies inhabited, created at tick, retired at tick |
| per population | sums over minds; by kind (ppo / random) |
| incremental | every epoch line carries the per-mind and population deltas since the previous epoch; a capability analysis can take the increment between any two checkpoints from the cumulative counters |
| `evaluation_transitions` | branch rollouts (evaluator side); never experience, never in the main line's counters |
| prior experience | 0 for a fresh universe (Track A, no pretraining); a mind restored from a checkpoint carries its lifetime counters |

Lifetime vs incremental: `inherit` minds accumulate lifetime experience across bodies; `newcomer` minds start at 0
at birth, so "experience of the population" and "experience of the current individuals" differ and both are
reported. Imagined transitions are 0 (no model-based learner here) and replayed transitions are never counted as new
experience. CPU seconds, wall seconds and peak RSS come from `telemetry.writer.compute_block`; FLOPs are NOT
MEASURED (null).

## 7. Determinism: checkpoint, restore, replay

### 7.1 Packed action code

The kernel store logs `int32[T, A]`. In a v3 parallel-channel world one tick's input is `(a[A], u[A, B])` with
`a in [0, N)` and `u in [0, S]`. The runner logs `packed = a + N * sum_b u[b] (S + 1)^b` (int32; refused if
N (S + 1)^B >= 2^31) and replays with a step function that decodes it and calls `ref.step(cfg, params, state, a, u)`
(or `jaxb`). Emit-mode and v1 / v2 worlds log `a` unchanged. The code is a bijection (tested), so the store's replay,
verify and fork apply to utterances as well.

### 7.2 Checkpoints and resume

* The main line is a `kernel.store` run (`<dir>/store`, run id `main`) driven by `kernel.runner.run` in segments of
  `checkpoint_every` ticks (a multiple of `rollout` and of `epoch_ticks`). Each joint checkpoint holds the world state
  blob and one harness blob: the minds' learner state (PopLearner bytes + mind table + next `first` flags) and the
  evaluator state (artifact tracker, epoch accumulators, telemetry outbox), in separate sections (the learner section
  is the only part a mind ever loads).
* `<dir>/universe_state.json` (atomic write) records tick, last checkpoint sha, status, CPU and wall totals and the
  exact resume command. A killed run is resumed by re-invoking the same command: `kernel.store.resume()` returns the
  last joint checkpoint covered by the committed log, the minds and the evaluator state are restored from it, and the
  run continues bit-identically (same chunks, same checkpoints, same final hash as an uninterrupted run; tested).
* Telemetry is written after each segment's checkpoint is committed, deduplicated by tick, so a crash never leaves a
  telemetry line for an uncommitted tick and a resume never duplicates one.

### 7.3 Replay

`store.replay(sha, to_tick, step_fn=codec.step_fn)` re-executes the logged packed actions from any checkpoint and
verifies every checkpoint hash, chunk-end hash and chunk summary on the way (trace 1), and per-tick events / state
hashes at trace 2 / 3. Replay does not need learner state: it is open-loop on the recorded actions, so it reproduces
the world exactly whatever the learners were.

## 8. Evaluator-side counterfactual branching

`crucible6.universe.branch.Evaluator(<dir>)` opens the main store READ-ONLY and writes only under `<dir>/branches`
(a separate kernel store root). It never writes, locks or appends to the main line.

* `branch(sha, name, intervention=None, horizon=H, policy=...)`: start from checkpoint `sha`, apply the intervention
  (if any) to a copy of the state, and run H ticks into a new branch run whose manifest names the parent run, sha,
  tick and intervention. Policies:
  * `recorded`: open loop on the main line's logged actions (and utterances) for the same ticks;
  * `frozen`: closed loop with the minds restored from the checkpoint's learner section, acting on the branch's own
    observations, never updated (evaluation transitions only); the same per-tick acting seeds as the main line;
  * `wait`: every agent WAITs, silent.
* Interventions reuse `artifacts.probe.removal` (modes `unbond`, `excise`, `relocate`, `unrecord`, `scramble`) on a
  footprint given as cells or as an artifact id resolved through the checkpoint's tracker state.
* `compare(sha, intervention, horizon, policy)` runs the factual (null) and the counterfactual branch and reports the
  first divergence tick per observable (the O1-O6 groups of `artifacts.probe`), outcome totals (reactions per law,
  agent energy, births, deaths) and the probe sink. `probe(sha, intervention, horizon=H, policy=...)` runs
  `artifacts.probe.probe_with_controls` (null and placebo controls, structured verdict) in memory.
* Guarantees (tested): branching never changes a byte of the main line's files; the main line continues and verifies
  after branching; a null `recorded` branch reproduces the main line; a null `frozen` branch reproduces the main line
  until the main line's next learner update.

## 9. Learner isolation

The population layer (`crucible6.universe.population`) receives per tick only: the packed v5 observation
`{"grid": f32[A, V, V, C], "vec": f32[A, D]}` (checked with `env.observation.ObservationLayout.check_packed`), the
`first` flags, an opaque acting seed, and after the tick the declared reward, `done` and `valid` (the v5 `active`
mask). Its update batches contain only `env.experience.LEARNER_BATCH_KEYS`. It never receives params (hidden or
public), world state, tick, tracker output, epoch statistics, family names, mechanism records or anything from the
evaluator. The module imports no world-side or evaluator package (static test). Observations are computed world-side
by `env.observe(np, cfg, public_params(params), state, sensing=sensing_v3(...))` exactly as `VecEnv` does.

## 10. Long-horizon telemetry

Every `epoch_ticks` (default 1024) the evaluator writes one line to `<dir>/telemetry/universe_epochs.jsonl` and one
`progress` record to `<dir>/telemetry/run_record.jsonl` (run_record v2, readable by the Observatory loader); a
`checkpoint` record follows each segment, `run_end` closes a completed run. Epoch statistics:

* **artifacts** (tracker): live count, created / dissolved / merged / split this epoch, age distribution of live
  artifacts, survivors from earlier epochs, bonded cells; lineage of retired ids is archived to
  `telemetry/artifact_lineage.jsonl` (keeps the checkpointed tracker state bounded);
* **inscriptions / modifications**: marked cells, record cells and non-blank record symbols, records written / read,
  reads of a record authored by another slot; matter displacement from the initial state (L1);
* **reactions and mechanisms**: spontaneous and agent-catalysed firings per law, excitation firings, bond units made
  and broken, pushes, MEASURE readings;
* **resource stocks**: matter per species in cells and carried, total heat, total agent energy, ledgers (sun inflow,
  radiation outflow, birth energy, atoms in / out) and their per-epoch deltas;
* **communication**: non-silent symbols sent, symbol histogram and entropy, mean receivers per utterance
  (`heard_count`), TRANSFER_E / TRANSFER_M gifts;
* **population**: alive per tick (mean), births, deaths, minds alive, mind ages and lifetime experience;
* **learners**: updates, gradient updates, mean declared reward, PPO loss components;
* **knowledge-transmission hooks**: pluggable evaluator callables `hook(ctx) -> dict` evaluated at each epoch end
  (built-ins, attributed to minds through the slot -> mind map: reads of a record inscribed by another mind, reads of a
  record whose author mind is retired, uses and modifications of an artifact by a mind that is not among its
  builders, and uses of an artifact all of whose builder minds are retired).

These are inputs for G15 (open-ended learning) and the supplementary "functional artifact survival and reuse" and
"population-level knowledge transmission" graphs. Mode B runs are NOT marked `discovery_protocol`: they are not D0-D5
discovery experiments, so the Observatory's discovery figures do not count them.

## 11. Bounds and resumability

Every run has a tick target, a wall limit (`--wall-limit` checked between segments, plus an outer `timeout`), a disk
cap (the universe directory is measured between segments; the run stops with status `disk_cap` before exceeding
it), the 15 GB free-disk reserve check, an atomic state file and fixed-interval checkpoints. Learner-blob retention:
the latest `keep_last` checkpoints and every checkpoint at a multiple of `keep_every_ticks` keep their learner blob;
older intermediate learner blobs are deleted after the run has moved past them, with their sha256 recorded in
`<dir>/pruned_learner_blobs.jsonl`. Long runs are launched with `nohup setsid timeout ... taskset -c <lane>`.

## 12. Declared research conditions

| condition | state | what it is |
|---|---|---|
| `plain_persistent` | implemented | one persistent world, declared population and newborn policy, declared signal mode; no task, curriculum, challenge or intervention of any kind on the main line |
| `autonomous_curriculum` | declared, NOT implemented | a generator-side process that changes the world between epochs (e.g. UED-style budget changes); would be logged as explicit, recorded interventions in its own condition |
| `learner_generated_challenges` | declared, NOT implemented | learners propose challenges that are recorded as world forks (ARCHITECTURE.md layer 9) |

The runner refuses an unknown or unimplemented condition. The condition is part of the universe identity (spec hash),
the store manifest, run_start (`condition`) and every epoch line. The main line is never edited after creation: every
change to the world comes from `ref.step` (or the bit-identical `jaxb`); interventions exist only in evaluator
branches.

## 13. Engineering demo (development; mechanics only)

One generated world in the default configuration, 6 slots (4 recurrent PPO minds, independent; 2 random minds),
`newborn = inherit`, signal `viability`, rollout 64, epoch 1024 ticks, checkpoint every 16384 ticks, a few hundred
thousand ticks on CPUs 104-105 under `nice`, under `/workspace/crucible6-runs/persist/`. It verifies that the runner
sustains a long horizon with deaths, births, online updates, artifacts and records persisting, exact accounting,
resumable checkpoints, replay and branching. It is labelled engineering evidence, never learning evidence.

**Result (2026-12-08/09, development, ENGINEERING EVIDENCE ONLY)**: `/workspace/crucible6-runs/persist/demo-20261208`
(experiment `PERSIST-DEMO-20261208`, universe `persist-863011362f4c`, code 9e5d21a04).

* 524,288 world ticks without a reset; 2,620,576 active agent transitions (525,152 inactive slot-steps), 16,411 deaths
  and 16,411 births (every slot turned over thousands of times), 32,768 mind updates (131,072 gradient steps,
  5,641,440 replayed transitions, never counted as experience); about 1.9 h wall, about 2.3 CPU-h, 66 MB on disk.
* Persistence: live artifacts grew from 16 (first epoch) to 289; the oldest live artifact at the end was created at
  tick 132 (age 524,156 ticks, through every death); 348 record cells and 272 marked cells at the end; matter
  displaced from the initial state L1 = 233,781 units.
* Resumability: SIGKILL at about tick 41,000 (mid-segment), resumed with the recorded command; the 18 regenerated log
  files of ticks 32,768-41,984 are byte-identical to the abandoned ones.
* Replay: the whole main line (recorded on `jaxb`, across the kill) replays bit-identically on the reference backend
  (32 checkpoint hashes, 512 chunk-end hashes and 512 chunk event summaries verified).
* Counterfactual branch (frozen minds, checkpoint 507,904, horizon 1,024): excising the oldest artifact (one cell of
  matter carrying a record) removed 1,024 firings each of two spontaneous reactions in the counterfactual branch (O2,
  O3 diverge at the first tick; agents, O1, unchanged over the horizon); the frozen minds' knowledge was unchanged;
  the main line was not touched. No functional-artifact claim is made: no placebo controls were run on this branch.
* Uncontrolled observation, not a result: PPO bodies died less often than random bodies (6,775 vs 9,642 bodies over
  4 vs 2 slots) and the mean declared reward moved from -0.23 to -0.06. There is no frozen or fresh control, one seed
  and no registration; this is not learning evidence.
* The Observatory loader reads the run record (rendered offline: run COMPLETED, 2,620,576 transitions, "not a
  discovery-protocol run"); the deployed service watches `/workspace/crucible6-runs/exp` only.

## 14. Implementation notes (as built)

| module | side | content |
|---|---|---|
| `universe.spec` | harness | `UniverseSpec` (declared conditions, sha256 identity), `default_world_config`, `resolve_world` (gen / gen.disc) |
| `universe.codec` | harness | `ActionCodec` (7.1), `make_step(cfg, "ref" or "jaxb")` (kernel StepFn) |
| `universe.population` | LEARNER | `Population`: minds of every slot; one compiled acting program (keys, every PPO mind, every random mind), compiled values and factorised PPO update (`learn.pop`); `replace` (newcomer); save / load / knowledge bytes |
| `universe.accounting` | harness | `Accounting`: exact counters per slot, per mind, per population; snapshot / delta / StepCounters view |
| `universe.telemetry` | EVALUATOR | `EpochStats`: tracker, per-tick accumulators, epoch lines, transmission built-ins, hooks, bounded lineage |
| `universe.runner` | harness | `Universe` (create / open / run / finish), `world_observation`, blob container, state file, retention |
| `universe.branch` | EVALUATOR | `Evaluator` (branch / compare / probe / verify_branch), `FrozenPolicy` |
| `scripts/universe_run.py` | CLI | create / run / status / verify / branch / summary (presets `demo`, `smoke`) |

* **Numerics of the minds.** Importing the batched world backend (`jaxb`) switches JAX to 64-bit defaults process-wide,
  which changes the minds' floating-point results in the last bits. Every JAX computation of `Population` therefore
  runs under `jax.enable_x64(False)`, so the minds compute identically whatever the process imported (tested: crash
  resume after another test imported `jaxb` is bit-identical).
* **A mind without experience is not updated.** The vmapped update covers every PPO group; a group whose rollout holds
  no valid row (dead for the whole rollout) gets its parameters, optimiser state and RNG restored, so Adam momentum
  never moves a mind that had no experience. The accounting counts updates and gradient updates only for minds that
  consumed rows.
* **Hooks** (`Universe.create(..., hooks={name: fn})`, `Universe.open(..., hooks=...)`) are evaluator code, not state:
  pass the same hooks on every open of a universe, or their epoch entries change at the reopen.
* **Measured cost** (development, CPUs 104-105, one process, default configuration, 4 PPO minds with GRU 64 / conv 16,
  2 random minds, rollout 64, `jaxb` world step): about 14 ms per tick in steady state (world step about 3 ms with
  the device transfers, acting about 3 ms, observation about 2 ms, tracker and epoch statistics about 3 ms, update
  amortised about 2 ms); about 45 s of compilation at start. With the reference step the world step costs about
  6 ms. The `demo` preset therefore uses `jaxb` for the main line; replay verification of the same log with `ref` is
  the cross-backend check.

## 15. Open issues

1. Mode B runs are single-world; a population of related worlds (directive 16) is several independent universes
   (one directory each) until a shared-population design is needed.
2. The tracker runs every tick in Python (about 1 ms per tick on 20 x 20); larger worlds may need a sparser schedule.
3. Lifespan turnover and closed-economy births are not available (gaps 1-2).
4. G15 currently reads only discovery-protocol runs; plotting Mode B epoch statistics needs an Observatory view
   (WS-OBS) that reads `universe_epochs.jsonl`.
