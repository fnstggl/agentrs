# `crucible6.jaxb`: batched JAX backend (workstream M)

Implements INTERFACE_CONTRACTS v1.1 section 3.1/3.2 bit for bit (3.3), vectorised over cells and vmapped over worlds.
Importing the package enables JAX x64 (`tick` and the ledgers are int64; grid and agent fields stay int32).

```python
from crucible6 import gen, jaxb
p = gen.generate(cfg, seed); s = gen.initial_state(cfg, p, seed)          # canonical numpy params/state
pj, sj = jaxb.to_jax(cfg, p), jaxb.to_jax(cfg, s)                          # padded params, same state fields
s1, ev = jaxb.step(cfg, pj, sj, actions)                                   # int32[A]; cfg is a static jit argument
S1, EV = jaxb.batch_step(cfg, P, S, actions)                               # every field + actions: leading axis B
sT, evs = jaxb.rollout(cfg, pj, sj, actions_seq)                           # int32[T, A], lax.scan; evs [T, ...]
ST, EVS = jaxb.batch_rollout(cfg, P, S, actions_seq)                       # time-major int32[T, B, A]; EVS [T, B, ...]
P = jaxb.stack([pj0, pj1, ...]); jaxb.unstack(P); jaxb.broadcast(pj, B)    # batch helpers
jaxb.to_numpy(cfg, tree)                                                   # params unpadded; batched -> list of dicts
```
`keep_events=False` on the rollouts returns `None` for events. Events have the 3.2 fields; `rx_cell_count` /
`rx_agent_count` keep the `R_max` padding (always 0 there) unless `to_numpy(cfg, ev, n_reactions=R)` truncates them.
Dtypes: `actions/ok/died/rx_*` int32, `energy_in/energy_out/atoms_in` int64.

## Params layout (adopted by contract v1.1 as the batched params layout)

Canonical params (`schema.param_fields`, what `gen` returns and `ref` consumes) have per-world lengths R and S. The
batched layout pads them to cfg-derived maxima so that every world of a config has identical shapes and mixed
chemistries batch together:

| fields | padded length | padding value | mask |
|---|---|---|---|
| `rx_reactants`, `rx_products` (R, K) | `R_max = cfg.chemistry.n_reactions` | 0 | `rx_valid` int32[R_max] |
| `rx_activation` | R_max | INT32_MAX | |
| `rx_catalyst` | R_max | -1 | |
| `rx_delta_e` | R_max | 0 | |
| `src_species`, `src_y`, `src_x`, `src_phase` | `S_max = cfg.n_sources` | 0 | `src_valid` int32[S_max] |
| `src_period` | S_max | 1 | |

Real entries form a prefix (mask = 1). Padded reactions never fire (the mask is checked) and are inert by value too
(zero reactants and products, no energy change); padded sources never emit (mask checked). `pad_params` /
`unpad_params` convert exactly (`to_numpy(cfg, to_jax(cfg, p)) == p` field for field, tested). Params with more
reactions/sources than the maxima are rejected (`ValueError`); pass `rmax`/`smax` to `to_jax` for a larger layout.

## Semantics notes

* Agents act sequentially in `rng.agent_order(jnp, params["seed"], tick, A)` (lax.scan over the ordered slots); each
  action type is computed branch-free and committed with masks (no `lax.switch`).
* Spontaneous reactions: each cell runs r = 0..R-1 in order, each applied at most once (contract 3.1 step 5.3).
* v1.1 rulings implemented: C1 (source emission adds `species_mu` to `ledger_energy_in` / `events["energy_in"]`),
  C4 (`agent_last_denergy` for every agent alive at the start of the tick, deaths included).
* Invalid action ids (outside `[0, n_actions)`) are undefined behaviour in jaxb (contract v1.1); `ref` raises.
* Overflow: `ref` raises if a grid/agent quantity leaves int32; jaxb cannot raise inside jit and would wrap. Admission
  keeps worlds below 2**30, so this only matters for hand-made extreme states. Intermediate products are exact:
  `(|d| * g) >> s` is computed as `(|d| >> s) * g + (((|d| & (2**s-1)) * g) >> s)` in int32, the solidity mass and
  ledger sums in int64.

## Implementation / performance notes

* `cell_matter` is held as species-major planes [K, H, W] inside the step; `step`/`batch_step` transpose at entry and
  exit, the rollouts once around the scan.
* The reaction loop is unrolled (R_max <= 32, else lax.scan) and each reaction's cell condition is materialised with
  `lax.optimization_barrier`. Without it XLA re-derives the K-plane condition inside every consumer fusion (K times
  per cell for the matter update, compounding across reactions): 3-10x slower. Same trick for diffusion flows.
* Multi-core: XLA host devices (`--xla_force_host_platform_device_count=D`, D = cores) + `shard_map` over the world
  axis (worlds are independent, no communication); see `crucible6/bench/bench_jaxb.py` and `bench/results/`.
* World chunking (`chunk=` on `batch_step` / `batch_rollout`): worlds are processed in sequential groups (lax.map over
  vmapped groups); results are identical (tested). `chunk="auto"` (default) chunks only where it measurably helped
  (review finding C6-M-1; `bench/results/jaxb_20261206_run3_chunks.json`): never on a single XLA device (explicit
  chunks were 1.4-2.4x slower there), and with several host devices only for per-device batches of >= 65536 cells,
  in groups of 4 worlds (1.2-2.8x faster there). The decision uses `jax.device_count()` and the per-device batch at
  trace time; pass `chunk=None` to disable.

## Contract v2 worlds (M2; `core_v2.py`)

`cfg.m2` set (v2 config and fields from `crucible6.config` / `crucible6.schema`; jaxb reads them only through
`m2spec.py`) dispatches statically to `core_v2._step_internal_v2`; v1 worlds keep the v1 program unchanged.
Implemented: ATTACH/DETACH (L2 refund), PUSH (bounded flood of exactly N bond dilations on the (2N+3)^2 window around
the front cell, translation of matter/bonds/excitation/marks/origin by window dynamic slices, inside the agent scan,
branch-free for every slot), ACTIVATE (stim), MARK, excitation update (L1 contact conduction, L5 firing cost, L6
per-cell thresholds, inhibition re-arm), excitation-coupled reactions, L14 most specific REACT, sealed mobile matter,
structural integrity, v2 events (`act_front`, `act_dir`, `origin`, `ex_fired`, `bond_units_made`,
`bond_units_broken`, `push_mass`, `vm_steps`/`vm_status` = 0). Disabled layers: charged and fail (L12).
Not in jaxb: the VM (L11; worlds with `m2.vm` raise NotImplementedError). L15 condition programs (`rx_cond`, padded
with all-NOP rows): evaluated once per tick with `crucible6.law.eval_jax` on the snapshot at the start of the cell
reaction stage (amendment v2.1 1.2; fields and masks materialised), ANDed into every cell reaction; agent REACT ignores
them; `law_conditions=False` skips the evaluation at trace time. Cost: `bench/results/jaxb_20261206_law_conditions_cost.json`
(+65-92 us/world-tick at 32x32/4, +134-410 us at 64x64/16; the evaluation itself 17 / 38 us). Layout: `rx_ex_drop` is padded like the other reaction fields;
internally `cell_bond` is [2, H, W].

Tests: `crucible6/tests/test_jaxb_v2.py` (jaxb v2 == `ref.step` v2 on 20 worlds x 300 construction-biased ticks; v2
oracle coverage; reduction; batched; invariants; `-m slow`: per-toggle runs and 24 x 300 per config).

Throughput (`bench/results/jaxb_20261206_run5_v1_v2.json`, CPUs 96-103, shared host): v2 runs at 0.15-0.41x of v1 at
32x32/4 and 0.08-0.24x at 64x64/16 (1 device or 8 host devices; B = 16..1024), 1.3-27x faster than ref v2 on one core. The
overhead is PUSH: the bounded flood and the window translation are evaluated branch-free for every agent slot each
tick (a world with push off costs about the same as v1). Directions not yet taken: a bit-parallel flood (window rows
as uint32 masks), packing bonds/excitation/marks into one plane for the window write-back, static-shift translation.

## Other modules

* `oracle_v2.py`: v2 contract oracle (the architect's prototype world with the lead rulings applied), with v2 coverage
  counters; a second reading next to ref v2.
* `m2spec.py`: the v2 names (config, action ids, fields) jaxb uses, read from `config` / `schema`.
* `oracle.py`: an independent loop-level reading of the contract (NOT the reference backend). Used to test jaxb before
  ref existed and as a second reading to expose contract ambiguities; it reports branch coverage.
* `worlds.py`: schema-valid stress worlds (solid cells, clustered agents, low energies, near-cap energies, carried
  reactants/catalysts, sources on rock, large ticks, fewer reactions than R_max) and `crowd()` for generated worlds.

Tests: `crucible6/tests/test_jaxb_equivalence.py` (fast by default; `-m slow` for the long variant).

## Contract v3 worlds (M3; `core_v2.py` with static `m3` gates, `observe_v3.py`)

`cfg.m3` set (v3 config/schema from `crucible6.config` / `crucible6.schema`, read through `m3spec.py`) on a v2 base:
parallel channel (`step(cfg, params, state, actions, utter)`, utterances charged right after each agent's action;
EMIT charged-and-fails), emit control mode, TRANSFER_M/E, pooled PUSH (intents in the action scan, step 2b a
`lax.while_loop` over the unresolved intents in agent order), respawn (3.9/M7), delivery (range, receiver profile,
line of sight on the Bresenham line, sender spoke) and the v3 events. v1/v2 worlds keep their programs. Tests:
`tests/test_jaxb_v3.py` (== ref v3, 20 worlds x 300 ticks + respawn/emit, coverage, reduction, batched).
`observe_v3.observe_batch(cfg, params, state, agent_major=False)`: all agent slots of B worlds in one call ([A, B, ...]
with `agent_major=True` for independent learners); ruling M14: a heard sender in a cell the receiver does not sense
(outside V or beyond its radius) is counted in the heard_far summary when hear_far is on, otherwise not perceived. Throughput: `bench/results/jaxb_20261206_run6_agents_v1_v2_v3.json`
and `jaxb_20261206_observe_v3.json`.

## Contract v4 worlds (M4; `core_v2.py` with static `m4` gates, `observe_v3.py`, `m4spec.py`)

`cfg.m4` set (contract v4 with rulings N1-N15; names from `crucible6.config` / `crucible6.schema` after the schema4
patch, read through `m4spec.py`) on a v3-on-v2 world, bit-equal to `ref.step4.step_v4` (CD):

* MEASURE(q), q < Q = K + 4 (heat, matter_k, excite, deg, mass), on the in-bounds front cell (ROCK included) at the
  agent's turn in the action scan; needs `M4Config.instruments` and the body's `SensorProfile.instruments`;
  [OPT] noise `measure_noise = n`: + u - n, u = rng.uniform_int(noise_key, tick, STREAM_ENV, 2^30 + slot, 2n + 1)
  (V4-5). `noise_key` (C6-ISO-15) is the run's uint32 MEASURE-noise key, held simulator-side and supplied by the
  orchestrator: it rides in the params layout as `m4spec.NOISE_KEY` (`params_to_jax(cfg, p, noise_key=k)`,
  `to_jax(..., noise_key=k)`, `with_noise_key`; [B] in a batch) and ref takes it as `ref.step(..., noise_key=k)`. It is
  not a schema param (never hashed, serialised or stored; `to_numpy` drops it; `env.public` withholds it from
  observe) and the world seed never enters the draw. measure_noise > 0 without a key refuses to trace (ValueError;
  ref, which can, raises at the first successful MEASURE instead); measure_noise 0 ignores any key.
* Speech FIFO `agent_speech` [A, L_rec] after the signals (pooled PUSH 2b), before deaths: every agent alive at that
  point appends the frame it actually sent (parallel: `agent_utter` as charged; emit: its signal symbol), oldest
  first from position 0 (L_rec // B_s frames, the rest 0); dead agents zeroed; not updated with records off (V4-6).
* INSCRIBE dictates the START-of-tick buffer onto a non-ROCK matter front cell: cost inscribe_cost + inscribe_cost x
  non-blank symbols (per-symbol part unaffordable: fails, base kept); READ needs the marks flag and a non-blank
  record; VERIFY is charged `verify_step_cost` and fails (N10). Events measure_q / inscribed / read_ok /
  verify_status / verify_steps (the last two always 0).
* Records `cell_record` [H, W, L_rec] never enter the action scan or the PUSH windows. PUSH moves a cell's whole
  content (matter, bonds, excitation, mark, origin, record) as one unit, and the only other in-scan change is
  INSCRIBE, so the record of a cell after step 2b is the start-of-tick record of its content's origin unless an
  INSCRIBE wrote that content during the scan. One int32 "writer id" plane (slot + 1 of the last writer, 0 = none)
  rides with the content exactly like `origin` in BOTH PUSH paths (v2 sequential window, pooled while-loop window);
  READ looks the front record up from (origin, writer) at the agent's turn, and the record grid is rebuilt once per
  tick after 2b (one gather of L_rec x H x W). 5.7 integrity then clears records on emptied cells.
* Performance note: the per-agent scalar reads of MEASURE / READ (heat, excitation, bonds, origin, writer at the
  front) are tied to the carry planes with `lax.optimization_barrier` before the agent's own in-place updates;
  without it XLA copied the whole batched planes every agent step to keep the old values. Bench history (v4 / v3,
  `bench/results/jaxb_20261206_run{7,8,9}_*.json`): run7 records carried through the scan 0.33-0.76x; run8
  writer-id plane 0.64-0.92x; run9 final 0.81-0.92x pooled PUSH, 0.79-0.91x sequential PUSH (as the M4 families).
* Refused: `formal_bridge = True` (NotImplementedError; contract 3.10, N10) and B_s > L_rec with records on
  (ValueError; contract issue M-V4-1: the FIFO has no frame and ref raises inside the step).

The v1, v2 and v3 programs are unchanged: `bench/jaxb_program_hashes.py` gives identical jaxpr / StableHLO hashes for
v1, v2, v3 (parallel + pooled, emit + sequential PUSH + respawn) before and after M4. Observation v4 (3.6) is appended
by `observe_v3.observe_one` (grid `record`; vec `reading_q_*`, `reading_neg`, `reading_bit_*`, `read_{l}_{s}`;
layout from schema). Tests: `tests/test_jaxb_v4.py` (== ref v4: 20 worlds x 300 ticks with coverage of every v4 rule,
four variants, reduction to v3, batched == single, refusals; `-m slow` for 3 x 24 x 300),
`tests/test_jaxb_obs_v4.py`.
