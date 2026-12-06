# Crucible 6.0 interface contracts v3 (milestone M3: communication and multi-agent) - ADOPTED with lead rulings

Status: adopted 2026-12-06 (D6-25) from the architect's draft (c6/arch b0867cc55; prototypes in
docs/research/M3_PROTOTYPES/: with scripted Track D policies, communication pays in all three configurations -
scout/forager +184.6 [138.8, 227.9], expert/novice +68.4 [51.1, 87.2], AND-gated pair +14.3 [12.6, 15.9] vs channel
ablation). The draft text below is binding except where the rulings in section L3 override it.

## L3. Lead rulings
* **M1** parallel channel (B symbols per tick alongside the action) is the M3 default; `emit` mode is kept only as a
  control configuration.
* **M2** rock blocks utterances (line of sight on the lattice; configurable, default ON).
* **M3** no fixed voice id by default (identity must be inferred from position/behaviour); an optional per-body voice
  id is a declared experiment configuration.
* **M4** default signal for L3 experiments: `team_intake` declared as a COOPERATIVE objective (MASTER_SPEC Part 15);
  individual `intake` is a separate, separately reported condition.
* **M5** the assay instrument is an optional, declared body capability (a local measurement of reaction energy),
  OFF in strict Track A configurations unless the experiment declares it; experiments using it say so.
* **M6** pooled PUSH (forces add) with single-agent pushes deferred after the agent phase applies to v3 worlds only;
  v1/v2 worlds keep their semantics bit for bit.
* **M7** respawn energy comes from an explicit source booked in `ledger_energy_in` (conservation accounting).
* **M8** marks and speech share one alphabet by default (spoken symbols can be written down: cultural
  transmission); separate alphabets are a configuration.
* **M9** meaning functions are authored by the evaluation workstream and registered with each experiment BEFORE it
  runs; the PRIMARY L3 statistics are meaning-free (task benefit vs channel-ablated/shuffled/random/matched-compute
  controls, causal influence of received messages on listener actions); EGG metrics characterise the code and are
  secondary.
* **M10** shared-policy runs are report-only and never count as evidence that two learners agreed on a protocol (L3
  requires independently learning agents).
* **M11** chunked delivery for populations >= 1,000 is deferred to M7.
* **M12** (added 2026-12-06, D6-26; CD issue V3-5) line of sight runs from SENDER to RECEIVER on the integer-error
  Bresenham line of `ref.step3.bresenham` (err = dx - dy; e2 = 2 err; x steps when e2 > -dy, then y steps when
  e2 < dx); the cells strictly between are checked and any ROCK blocks. Lines are not symmetric (32 of the 120
  offsets within Chebyshev 5 give different cell sets in the two directions): a documented property of the world.
  Oracles reproduce sender->receiver with their own code.
* **M13** (added 2026-12-06, D6-26; CD issue V3-9) `events["heard_count"][j]` = number of senders i with a non-silent
  end-of-tick frame (agent_utter; agent_signal in emit mode) and reach(i -> j). Silent senders in reach are not
  counted.
* **M14** (added 2026-12-06, D6-27; WS-M issue M-V3-2) the "window" of 3.6 is the receiver's SENSED window: the
  cells of the V x V window at Chebyshev distance <= r_p of its profile. A heard sender whose cell is not sensed
  (outside V, or inside V beyond r_p, where every channel is 0 and unseen = 1) appears in the `heard_{q}_{b}_{s}`
  quadrant summary when hear_far is on for the world (M3Config.hear_far, a world setting: "auto" = on iff
  comm_range > view // 2 or unlimited), and is not perceived otherwise. Hearing does not depend on sight. (Erratum
  2026-12-06: the first text said "if the profile has hear_far"; hear_far is not a profile field. Meaning unchanged:
  delivery already requires the receiver's profile to have messages.)
* **M15** (added 2026-12-06, D6-28; lead's comparison of the two independent observation implementations) emit-mode
  observation: delivery (3.6, M12-M14) applies to `agent_signal` frames exactly as to utterances. The base grid
  channels `signal_{s}` show only delivered frames, at the sender's sensed cell; delivered senders outside the sensed
  window go to `heard_{q}_0_{s}` when hear_far is on. The observer's own last frame appears in `own_utter_0_{s}`
  and never in the grid. B_obs = 1 in emit mode (`schema.obs_bandwidth`); no `msg_*` channels. In parallel mode
  `signal_{s}` is all zero. Observation layouts are `schema.obs_grid_channels` / `obs_vec_fields` (v3 appended per
  section 4.2). The reduction property of section 0 concerns state fields; the emit-mode observation is not the v1/v2
  observation (range, line of sight and profiles filter signals; the own signal moves to the vec).

# Crucible 6.0 interface contracts v3: DRAFT (milestone M3: multi-agent learning and communication)

Status: architect's draft for the technical lead's review (2026-12-06). It is not binding until the lead adopts it
with a DECISION_LOG entry. It extends INTERFACE_CONTRACTS_v2.md (adopted, D6-16, with rulings L1-L15), the v2.1
law amendment, D6-17 (artifacts live in `crucible6.artifacts`), D6-21 (functionality is a placebo-distribution
test) and D6-22 (the `intake` signal). Everything not restated here is unchanged.

Tags: **[CORE]** is required for M3 acceptance (E7, and the L3/L8 machinery). **[OPT]** is an optional per-world
toggle, off by default. **[OPEN]** is a question for the lead (section 11). Every rule ends with a *Rationale* tied
to MASTER_SPEC (MS) parts. Prototype evidence is in `docs/research/M3_PROTOTYPES/` (section 10).

What v3 adds:
* **Communication substrate.** A physical channel with range, bandwidth, cost and message sequences. Inscriptions
  (v2 marks) serve as persistent, shared records.
* **Information asymmetry** from bodies (sensor profiles), geography and per-world laws.
* **Joint action** from physics: pooled force, plus AND-gated v2 mechanisms.
* **TRANSFER:** giving matter or energy to another agent.
* **Population configurations:** shared vs independent learners, newcomers, respawn.
* **An evaluator-side communication science layer:** meanings, EGG metrics, causal influence, controls, and
  transmission to new agents.

What v3 does **not** add, in any track: a vocabulary, a grammar, symbol meanings, a message parser, a reward for
communicating, or a scripted task. The world never interprets a symbol (MS 10).

## 0. Compatibility and versioning

* `WorldConfig` gets `m3: M3Config | None = None`. With `m3 = None` a world is exactly a v1 or v2 world, unchanged.
* With `m3` set, `SCHEMA_VERSION_V3 = 3` is used in the spec hash and serialisation. v3 state, params, actions,
  events, observation channels and vec fields are **appended** after the v1 (+ v2, if `m2` is set) ones. `m3`
  does not require `m2`, but marks (records) and pooled PUSH exist only when `m2` provides them.
* Reduction property [CORE] (equivalence suite): with `channel = "emit"`, `comm_range = view // 2`,
  `utter_cost = emit_cost`, one default profile, `push_pool = False`, `respawn = False` and no TRANSFER ids
  used, a v3 world reproduces its base (v1 or v2) world bit for bit on every base field. The v3 fields stay
  constant.
*Rationale: MS 4 (versioned schemas); MS 22 (every milestone stays runnable); ablations need fixed action/obs
layouts.*

## 1. Principles applied to every rule

1. **The channel is physics, not a protocol.** A symbol is an integer in [1, S] that costs energy, travels a
   bounded distance and lasts one tick. No symbol has a referent, and no sequence has a structure the world
   checks (MS 10: "do not define a vocabulary", "do not hard-code grammar").
2. **Asymmetry comes from the world, not from task scripts.** Different bodies sense different things, agents are
   in different places, and laws (what is fuel, what is gated) differ per world. A world family may make
   asymmetry *likely*; nothing tells an agent what to say or to whom (MS 10: "different agents possess different
   useful information and no individual has access to everything").
3. **Joint action is a consequence of physics.** Forces add (pooled PUSH). AND-gated v2 mechanisms need
   coincident activation. Heating rates and carry capacities are per body (MS 10 "joint action, coordination";
   MS 13 "cooperative production").
4. **Giving is a primitive; exchange is not.** TRANSFER moves matter or energy from the giver to the agent it
   faces. There is no taking, no market, no contract (MS 13: money, markets and institutions are constructions,
   not starting conditions).
5. **Meanings live only in the evaluator.** Every metric that needs a "meaning" uses a registered evaluator-side
   function of world state. Learners never see it (MS 18; EXTERNAL_IMPLEMENTATIONS §6 caveat).
6. **Track separation.** Track A learners get only `observe` output (+ declared priors). Shared-policy populations
   are a separate configuration from independent learners and are never reported as "two learners agreeing on a
   protocol" (MS 13, MS 16).

## 2. Configuration (`config.M3Config`, frozen; part of world identity)

| Field | Default | Meaning |
|---|---|---|
| `channel` | `"parallel"` | `"emit"`: v1 EMIT(s) is the channel (one symbol per tick, replaces the action). `"parallel"`: every agent submits an utterance of B symbols alongside its action each tick, and EMIT ids are disabled (L12 semantics) |
| `bandwidth` | 2 | B, symbols per tick per agent (parallel; 1..4). Emit mode: 1 |
| `comm_range` | 3 | Chebyshev radius at which an utterance is heard; -1 = unlimited. 3 = v1 visibility (view 7) |
| `utter_cost` | 1 | energy per non-silent symbol, dissipated as heat at the speaker's cell |
| `hear_far` | auto | vec summary of senders heard but outside the window (on iff comm_range > view // 2 or unlimited) |
| `profiles` | (default,) | tuple of `SensorProfile` (4.1) |
| `agent_profile` | all 0 | profile index per agent slot |
| `obs_profile_id` | True | one-hot of own profile in vec (body self-knowledge; a declared prior) |
| `transfer` | True | TRANSFER_M(k) / TRANSFER_E enabled (disabled: charged and fail) |
| `transfer_energy`, `transfer_cost` | 16, 1 | energy moved per TRANSFER_E; action cost of either TRANSFER |
| `push_pool` | True (if m2.push) | pooled PUSH (3.8) replaces v2's immediate PUSH |
| `teams` | all 0 | team id per slot: used only by the `team_intake` signal and by evaluation (never observed) |
| `respawn`, `respawn_delay`, `respawn_energy` | False, 32, agent_energy_init | [OPT] population turnover (3.9) |
| `placement` | `"random"` | `"random"` or `"split"` (profiles start in disjoint regions; 5) |
| `boulder_fraction`, `boulder_mass_range` | 0.0, (900, 1500) | [OPT] generator: loose heavy matter that needs pooled force (5) |
| `profile_species_frac` | 1.0 | for a profile with `species_visible = "draw"`: fraction of species it perceives, drawn per world (4.1) |

The alphabet size stays `cfg.n_symbols` (S; default 4; M3 families use 4-8). Symbol 0 is silence in every
position.

## 3. Schema v3 and transition semantics

### 3.1 State fields (appended)
| Field | dtype | Shape | Meaning |
|---|---|---|---|
| `agent_utter` | int32 | [A, B] (B = 0 in emit mode) | the utterance sent during the last tick (0 = silent, s + 1) |
| `agent_recv_energy` | int32 | [A] | energy received by TRANSFER_E during the last tick |
| `agent_recv_units` | int32 | [A] | matter units received by TRANSFER_M during the last tick |
| `agent_respawn` | int32 | [A] | [OPT] ticks until a dead slot respawns (0 otherwise) |

### 3.2 Params fields (appended)
| Field | dtype | Shape | Hidden? |
|---|---|---|---|
| `profile_species_mask` | int32 | [P, K] | hidden (world-side body configuration; drawn when `species_visible = "draw"`) |
| `agent_profile` | int32 | [A] | public (equal to the config; a body knows its own profile only via `obs_profile_id`) |

### 3.3 Actions (appended after the base ids) and the step signature
With `c` = the base `n_actions` (v1 or v2): `TRANSFER_M(k) = c + k` for k < K, `TRANSFER_E = c + K`;
`n_actions = c + K + 1`. In parallel mode the EMIT(s) ids remain and are charged and fail (L12).
`schema.action_factors` gains (`"TRANSFER_M"`, k) and (`"TRANSFER_E"`, 0).

```python
state1, events = step(cfg, params, state0, actions, utter=None)   # utter: int32[A, B], 0..S; required (zeros =
                                                                   # silent) in parallel mode, None in emit mode
```
*Rationale: talking is not a turn-consuming action in parallel mode, so learners can act and speak in the same
tick (the standard emergent-communication setting). It still costs energy, so it is not free (MS 10
"communication costs"). Emit mode keeps the v1 action-exclusive channel for comparison.*

### 3.4 Order of operations within one tick (base order, v3 steps in bold)
1. Basal upkeep.
2. Agent actions in `rng.agent_order`, unchanged, **with TRANSFER (3.7)**. **PUSH records an intent when
   `push_pool` is on (3.8).** **Right after agent i's own action, its utterance (3.5).**
3. **2b. Pooled PUSH resolution (3.8).**
4. Signals: `agent_signal` as v1 (emit mode). **`agent_utter = utter_next`, `agent_recv_* = recv_next`.**
5. Deaths (v1), **then respawn countdown and births (3.9) [OPT]**.
6. Environment processes (v2 5.1-5.8, unchanged).
7. Bookkeeping (v1.1).

### 3.5 Utterances [CORE]
Emit mode: EMIT(s) keeps its v1 semantics, with `utter_cost` as its action cost, and is delivered by 3.6.
Parallel mode: for each alive agent i, at its turn and after its action has been charged and applied: `n = count(utter[i] > 0)`
and `c = n * utter_cost`. If `energy_i >= c`: `energy_i -= c`, `heat[pos_i] += c` (the position after its
action), and `utter_next[i] = utter[i]`. Otherwise `utter_next[i] = 0`, nothing is charged, and the whole
utterance is lost (no partial messages). Dead agents: 0. Values outside [0, S] are a caller error (as invalid
action ids). There is no end-of-message token; silence (0) is available in every position and over time.
**Message sequences** are the temporal stream `agent_utter(t)` of B-symbol frames.
*Rationale: bounded bandwidth (B per tick) and per-symbol cost make "how much to say" a resource decision. All
structure (sequences, delimiters, compositional codes) must be built by agents (MS 10).*

### 3.6 Delivery [CORE]
Delivery is a pure function of the end-of-tick state, evaluated by `observe`: receiver j hears sender i (i != j,
both alive) iff `max(|y_i - y_j|, |x_i - x_j|) <= comm_range` (or `comm_range = -1`) and j's profile has
`messages = True`. A heard utterance appears (section 4.2) in the grid at the sender's cell if that cell is in j's
window, otherwise in the `heard_far` vec summary. Nothing is queued: an utterance not heard in the observation
that follows the tick is gone. Persistent communication uses marks (v2 MARK; records persist, move with matter
and are readable by anyone who sees them).
*Rationale: local communication with a configurable range (MS 10). One-tick persistence plus marks separates
speech from records (persistent inscriptions, shared records). Line-of-sight obstruction is left to [OPEN Q2].*

### 3.7 TRANSFER [CORE]
Target: the alive agent j != i standing on i's front cell; without one, the action fails (cost charged).
* `TRANSFER_M(k)`: `n = min(grasp_units, carry_i[k], carry_cap - sum(carry_j))`. Succeeds iff n > 0;
  `carry_i[k] -= n; carry_j[k] += n; recv_units_next[j] += n`.
* `TRANSFER_E`: `n = min(transfer_energy, energy_i - 1)` (after the action cost; a giver keeps at least 1).
  Succeeds iff n > 0: `energy_i -= n; energy_j += n`. If `energy_j > agent_energy_cap`, the excess goes to heat at
  pos_j. `recv_energy_next[j] += n - excess`.
There is no taking primitive, and the receiver's consent is not needed (a gift).
*Rationale: MS 13 "resource transfer", the base of exchange, teaching-by-provisioning and specialisation.
Giving-only keeps theft out of the primitive set; reciprocity, exchange and debt are agent constructions. The
receiver senses gifts (3.1, 4.2), so a transfer is perceivable.*

### 3.8 Pooled PUSH [CORE when m2.push]
With `push_pool`, a PUSH in step 2 only charges `push_cost` and records the intent `(i, f_i, d_i)` (front cell and
facing at the action). Step 2b processes intents in agent order. For an unresolved intent i:
1. `C` = v2 flood from f_i on the current state (fail the intent if the v2 seed condition fails or `|C| > N`).
2. Group `G = {j unresolved : d_j = d_i and f_j in C}` (i included). All of G is marked resolved.
3. The v2 conditions hold with force `|G| * push_force` (agents on C, destinations, collisions), and
   `mass(C) <= |G| * push_force`.
4. Every member pays `w = 1 + (mass(C) >> (push_mass_shift + ceil_log2(|G|)))` (heat at its own cell). If any
   member has `energy < w`, the whole group fails.
5. On success C translates exactly as in v2 3.5.3 (origin map updated), and every member gets `last_ok = 1`.

A single agent's push is the special case |G| = 1, deferred to 2b. Mechanics prototype: a 1200-mass bonded
boulder (push_force 800) does not move under v2 sequential PUSH by two agents or under one pooled intent, and moves
under two simultaneous pooled intents, at 19 energy each, with exact invariants.
*Rationale: joint action that emerges from physics (forces add), not a "cooperate" button (MS 10, MS 13). Cost:
the same bounded flood as v2, once per intent rather than per slot (D6-20 names the per-slot flood as v2's
dominant cost, so 2b also helps jaxb).*

### 3.9 Respawn [OPT]
For a dead slot with `respawn`: when the slot dies, `agent_respawn = respawn_delay`; it decrements each tick in
step 5. At 0 the slot is born at the first cell in a `rng.hash4(seed, tick, STREAM_ENV, cell)`-ordered list that
is passable, unoccupied and non-solid. It starts with `energy = respawn_energy`, empty carry, dir from the same
stream, age 0 and utterance 0. `ledger_energy_in += respawn_energy` (an explicit source: "birth"), and
`events["born"][j] = 1`. Whether a newborn slot gets a fresh learner (newcomer) or keeps its policy is a learner
configuration (6), not a world rule.
*Rationale: MS 10 "stability across changing social populations" and "cultural transmission" need turnover. The
energy source is explicit (MS 6 accounting).*

### 3.10 Invariants and events
The energy identity is unchanged (utterance cost becomes heat; TRANSFER conserves; births are ledgered). Atoms are
unchanged (TRANSFER_M moves carry). At most one alive agent per cell (births pick unoccupied cells).
`0 <= agent_utter <= S`.
Events appended: `utter[A, B]` (as sent), `heard_count[A]` (senders heard, end of tick), `transfer_e[A]` /
`transfer_units[A]` (given), `push_group[A]` (resolution group id, -1 none), `born[A]`.

### 3.11 Equivalence and the batched backend
`jaxb.step` must equal `ref.step` bit for bit on every v3 field. Utterance costs live inside the agent scan
(O(B) per agent). Delivery is an [A, A] distance mask in `observe` (A <= 64 in micro/meso; a chunk hash at macro
scale). Pooled PUSH is a `lax.scan` over intents in agent order, with the v2 window flood for intent slots only.
Suite: the v2 suite + 20 v3 worlds x 300 ticks with random utterances, transfers and multi-agent pushes, plus the
Track D episodes of section 10 replayed on both backends.

## 4. Bodies, observations and information asymmetry

### 4.1 Sensor profiles [CORE]
`SensorProfile(radius, species_visible, heat, excitation, bonds, marks, agents, messages, compass, assay)`:
`radius <= view // 2` (cells beyond it are unseen). `species_visible` is `None` (all), a tuple of species indices,
or `"draw"` (the generator draws `round(profile_species_frac * K)` species per world into the hidden
`profile_species_mask`). The other entries are booleans: heat, excitation, bonds, marks, agents, messages,
`compass` (own facing in the world frame), and `assay` (4.3). Default profile: radius = view // 2, everything
visible, compass and assay off, which is exactly the v2 observation.
*Rationale: "multiple agents with different observations", "private and shared information" (MS 10); "object
and field measurements that are physically available to the agent" (MS 7). Bodies differ in sensors, never in
labelled knowledge.*

### 4.2 Observation v3 (appended to v2 section 5)
* All agents share one tensor shape (V = cfg.view). For agent j with profile p, a window cell at Chebyshev
  distance > r_p has every channel 0 and `unseen = 1`. A channel group switched off by p is 0 in every cell; for
  matter, only species with `profile_species_mask[p, k] = 0` are zeroed.
* New grid channels: `unseen`; `msg_{b}_{s}` (b < B, s < S: the sender in that cell, within range, sent symbol s
  in position b last tick; parallel mode); `assay` (log2(1 + assay) / 8, nonzero only for assay profiles).
* New vec fields: `compass_{0..3}` (zeros without the compass sensor); `heard_{q}_{b}_{s}` (`hear_far` only:
  senders heard outside the window, by egocentric quadrant q in {ahead, right, behind, left}, decided by the
  dominant axis of the rotated displacement with ties to ahead/behind; count / 3 clipped to 1); `own_utter_{b}_{s}`
  (what I said last tick); `recv_energy` (/ 32, clip 1); `recv_units` (/ 4, clip 1); `profile_{p}` (if
  `obs_profile_id`).
* Nothing else: no sender identity beyond position, no team labels, no meanings, no other agent's energy.

### 4.3 The assay sensor (private knowledge of hidden laws)
`assay(c) = max(0, max over reactions r with matter[c] >= rx_reactants[r] and (rx_catalyst[r] = -1 or
matter[c, rx_catalyst[r]] >= 1) of rx_delta_e[r])`. It is the energy an agent REACT on this cell's contents could
release at best. It is an *instrument reading* of a law outcome, available only to assay bodies. Other bodies must
discover the same fact by experiment or be told.
*Rationale: the cleanest form of "hidden reaction knowledge observable only by some agents". It is a measurement,
not a label, and it is per cell and per world.*

### 4.4 Visible vs hidden (v3 additions)
| Visible (to bodies that have the sensor) | Hidden / evaluator-only |
|---|---|
| utterances of agents in range (grid or quadrant summary), own last utterance, received gifts, compass, assay readings, unseen mask | profile_species_mask, other agents' profiles/teams/energy, meanings, comm logs, metric values, the identity of a learner behind a slot |

## 5. World families for M3 experiments (generated, parameterised; not tasks)
Each family is a generator configuration: profiles, placement, budgets. Worlds are drawn per seed, admitted as v2
(plus the checks below), and evaluated on sealed seeds. A family is admitted only if a Track D pair *with* the
channel beats the same pair *without* it on validation worlds (the prototype in section 10 shows such pairs exist).
* **F1 scout / forager (private location).** A far-sighted profile that sees species, and a short-sighted
  forager. Resources come in sparse patches; `placement = "split"`.
* **F2 assay / novice (private law knowledge).** An assay profile and plain profiles. Candidate-rich chemistry
  (several species, few exothermic). Which species is fuel varies per world.
* **F3 joint production.** Generator `boulder_fraction > 0` (heavy loose matter between agents and resources,
  pooled force needed), high activation ranges (two heaters needed), and v2 excitation-gated chemistry (AND
  structures are agent-built in generated worlds; designed only in Track D engineering tests).
* **F4 complementary bodies (exchange).** `species_visible = "draw"` with low `profile_species_frac`: each body
  perceives different reactants, and a reaction needs both. TRANSFER and communication are the routes; nothing
  forces either.
Admission additions: (a3) a meaning registered for the family must be non-constant across admitted worlds (so the
channel can carry information); (b3) the Track D with-channel vs without-channel ceiling gap is recorded per world
(never gating individual worlds, only the family).

## 6. Learner populations (`crucible6.learn`, experiment configuration; not world identity)
```python
spec = PopulationSpec(mode="independent" | "shared" | "groups", groups=[[0, 1], [2, 3]], arch={group: ...},
                      agent_id_input=False, train_mask=[1, 1, 0, 1])
PL = PopLearner(cfg, spec, seed); ls = PL.init()
(actions[B, A], utter[B, A, Bw]), ls = PL.act(ls, obs, key, first=...)   # factorised heads: action + B symbol heads
ls, metrics = PL.update(ls, batch)                     # each group's params trained only on its own agents' data
ls = PL.reinit(ls, slots, seed)                        # newcomers (transmission tests)
PL.policy_dist(ls_snapshot, obs, rec_state)            # evaluator-only probe for causal influence (no update)
```
* **independent:** one parameter set per slot (params stacked on an agent axis, vmapped forward and update, as in
  EXTERNAL_IMPLEMENTATIONS §2), separate optimiser states, separate RNG. For E11-grade runs, each learner is its
  own isolated process and uid (ISOLATION_DESIGN). The only route between learners is the world.
* **shared:** one network drives every body (with `agent_id_input` declared if used). It is labelled
  "shared-policy population" in every report, and its protocols are never cited as two learners converging.
* **groups:** shared within a group, independent across groups (heterogeneous architectures allowed per group).
* `VecEnv` v3: `step(actions[B, A], utter[B, A, Bw]) -> obs, r[B, A], done[B, A], info`.
* Signal modes: `intake` per agent (D6-22); **`team_intake`** = mean intake over the agent's team (a declared
  incentive alignment, environment-provided like the others, never a reward for communicating); `viability`,
  `observation_only` as before. Each experiment declares its mode; the registry records it.
*Rationale: MS 13 ("independently learning populations, shared-policy populations and heterogeneous learner
architectures as separate experimental configurations"), MS 16.*

## 7. Records: marks as the persistent channel
No new primitive. v2 MARK writes symbols 1..n_marks into matter, and records persist, move and can be destroyed.
For M3 the evaluation treats marked artifacts (singleton or bonded, v2 6.1) as **records**. Record effect = the
D6-21 placebo-distribution removal test applied to marks: erase the marks only, at matched placebo cells.
`n_marks` is raised to S for M3 families so the same alphabet is usable in speech and writing (independent
alphabets are an [OPEN] alternative).

## 8. Evaluation layer for L3, L8, E7 (`crucible6.evalx.comm`) [CORE]

### 8.1 Logs and meanings
* **Comm log** (kernel trace level >= 2, or rebuilt by replay): per tick, sent `utter[A, B]`, the delivery matrix
  (sender -> receiver, from end-of-tick state), positions, actions, `transfer_*`, and marks written.
* **Meaning functions** are registered per experiment *before* any run:
  `MeaningFn(state, params, sender, tick) -> tuple[int, ...]` (discrete attributes; e.g. the quantised direction
  of the nearest resource patch relative to a named listener, the fuel species of the world, the excitation of a
  pad, an event the sender saw k ticks ago). They are computed by the evaluator only and stored outside
  learner-readable paths. A meaning must not be computable from the listener's own observation at emission time
  ("referential" requires informational asymmetry), and the registry records why.

### 8.2 Metrics (exact; numpy, golden-tested against EGG's doctests)
Message unit: at an emission tick t of sender i (any non-silent symbol), `msg = flatten(agent_utter_i(t-W_m+1 ..
t))` with window W_m (registered; default 1), silence included as symbol 0.
* `H(M)`: plug-in entropy (bits). `I(M; Z)`: plug-in mutual information with the registered meaning; its null is
  `P = 1000` seeded permutations of Z (p = (1 + #{null >= obs}) / (1 + P)). Report `I / H(Z)`.
* `topsim`: Spearman ρ between pairwise Hamming distances of meanings and Levenshtein / mean-length distances of
  messages (EGG `compute_topsim`). Seeded subsample n <= 600; null by permuting Z.
* `posdis`, `bosdis`: EGG `gap_mi_first_second` over positions / symbol counts (symbol 0 ignored in bosdis);
  require >= 2 attributes; a permuted-Z control is always reported.
* Speaker-side (sent) and listener-side (delivered) versions of each. Listener-side is what control conditions
  change.
* **Causal influence of communication (CIC, Lowe et al. 2019):** for listener j at tick t with a delivered
  message m: `CIC = mean over t and K = 8 counterfactual m' ~ P_hat(M) of JS(π_j(. | o_t, h_t) || π_j(. | o_t[m
  -> m'], h_t))`, using the recorded recurrent state, through `PL.policy_dist` (no update). Deterministic Track D
  listeners report the **flip rate** (the fraction of interventions that change the argmax action).
* Optional: speaker consistency `I(m_t; a_{t+1})`, Jaques social influence, context independence.

### 8.3 Task-level controls (C0-C5) and matched compute
Outcome Y is registered per experiment (e.g. the team's net chemical energy per episode, conversions of a gated
machine, time to first gain).
* **C0 intact.**
* **C1 channel ablated:** receivers get silence. Senders still choose, pay and log, so energy is matched.
* **C2 shuffled:** each sender's delivered stream is replaced by the stream the same slot sent at the same ticks
  of another episode (a seeded derangement over evaluation episodes). Marginals are kept; contingency is broken.
* **C3 random:** each non-silent delivered utterance is replaced by an i.i.d. draw from the channel marginal
  (all senders pooled; per-sender marginals collapse to identity for role-fixed protocols, found in prototype 3).
* **C4 delayed** by k ticks (optional; probes timing use).
* **C5 matched-compute no-comm training:** the same learners, budget, seeds and worlds, trained with C1 from step
  0. This separates "communication helps" from "the comm-trained learner is just better trained".
Controls C1-C3 are applied at evaluation only, on the same checkpoints, worlds and seeds as C0 (paired).

### 8.4 What is being claimed: distinctions required by MS 10
| Claim | Test (all vs permutation nulls and C1-C3) |
|---|---|
| arbitrary signalling | H(M) > 0, but I(M; Z) not above the null for any registered Z |
| referential communication | I(M; Z) > null, where Z is invisible to the listener; listener CIC > 0; Y(C0) > Y(C1..C3) |
| compositional generalisation | posdis/bosdis/topsim > permuted control, **and** Y on held-out attribute combinations (worlds whose Z-combinations never occurred in training) > C1 |
| absent / historical phenomena | I(M; Z_past) > null where Z_past was observable to the sender >= k ticks before emission and not since |
| teaching of an unknown skill | the listener performs a never-before-successful action sequence (e.g. first exothermic REACT of a species) sooner after messages than under C1 (first-success latency) |
| transmission to newly initialised agents | T1-T3 below |
| stability across changing populations | the cross-play matrix (speakers of run a x listeners of run b), and Y under respawn turnover |

**Transmission protocols:**
* **T1 (newcomer).** After population training, `reinit` one slot. Its learning curve over budget b is compared
  with (i) a newcomer in a C5 population and (ii) a fresh population at equal steps (sample-efficiency gain).
* **T2 (adoption).** The newcomer's `I(M; Z)` under the incumbents' code, and incumbents' Y when the newcomer
  speaks (cross-play).
* **T3 (chains).** Iterated replacement over G generations: does the protocol persist (I(M; Z) and the
  code-mapping overlap with generation 0)?

### 8.5 Decision rules (structure; numbers fixed in the registry before runs)
* **L3:** (a) Y(C0) − max(Y(C1), Y(C2), Y(C3)) > δ_Y (Holm over controls; hierarchical bootstrap over seeds x
  sealed worlds); (b) I(M; Z) above the permutation null (p < 0.01) for the registered Z; (c) mean CIC > 0 with
  its CI lower bound > 0; (d) *learned*, not innate: Y_trained(C0) > Y_init(C0) and > Y of C5 by δ_Y. Two or more
  **independent** learners (or groups); shared-policy results are reported separately. >= 5 seeds.
* **L8:** collective learning is causally improved. The area under the learning curve (registered budget) of C0
  populations exceeds C5 and marks-disabled populations by δ. A mid-training channel ablation reduces later Y.
  Records: the D6-21 removal test on marks written by agents reduces other agents' Y beyond the placebo
  distribution.
* **E7 (engineering, Track D, section 9):** passes on both backends.
* Statistics: as L1-A2/L1-C (hierarchical bootstrap, Holm, minimum effects, sealed evaluation seeds held by the
  evaluator).

## 9. E7 engineering acceptance (Track D)
1. **Delivery:** a scripted utterance is heard by exactly the agents within comm_range in the next observation,
   and its cost is charged (both backends; the prototype check passes).
2. **Shared artifact:** two agents move a component only one cannot (pooled PUSH) and jointly drive a designed
   AND-gated machine. Artifacts record both as users (v2 6.3 attribution).
3. **Persistent record:** a mark written by agent A is perceived by agent B after A's death, and after
   checkpoint, restore and replay (E1/E12 machinery).
4. **TRANSFER** conserves energy and atoms, and the receiver's `recv_*` fields show it.

## 10. Prototype evidence (`docs/research/M3_PROTOTYPES/`; real v2 `ref.step`; CPUs 104-111; Track D only)
`m3proto.py` wraps the adopted v2 reference transition with the v3 layer (utterances with range/bandwidth/cost,
delivery conditions C0-C3, sensor-profile perception, TRANSFER_E, pooled PUSH as a pre-step phase). Track D scripts
read **only** their own profile's perception plus delivered messages. Invariants are checked every tick: 0
failures in all runs.

**`asymmetry.py` → `asymmetry_results.json`.** 96 world seeds per condition, paired over seeds; 95% bootstrap CIs.

| Family (horizon) | Outcome | C0 intact | C1 ablated | C2 shuffled | C3 random | C0 − C1 [CI95] |
|---|---|---|---|---|---|---|
| scout/forager (150) | forager net chem | 379.2 | 194.6 | 157.5 | 16.7 | +184.6 [138.8, 227.9] |
| expert/novice (40) | novice net chem | 448.6 | 380.2 | 351.5 | 299.1 | +68.4 [51.1, 87.2] |
| AND pair (100) | chamber conversions | 19.5 | 5.2 | 10.7 | 15.2 | +14.3 [12.6, 15.9] |

All C0-vs-control differences have sign-flip p < 0.001.
* **Scout/forager:** the forager found food in 91/96 episodes intact vs 50/96 ablated (median first gain at tick
  21 vs 94.5). Team net after communication costs: +325 intact vs −38 ablated.
* **Expert/novice:** median first gain at tick 7 vs 13.5. Communication cost 10 per episode.
* **AND pair:** conversions occurred in 96/96 episodes intact vs 27/96 ablated. An ablated "activate every tick"
  strategy reaches the same 5.2 conversions at 3.8x the activation energy (874 vs 232).
* **Listener causal influence (flip rate):** 0.80 over 2,591 interventions (scout/forager).

**Process findings that matter for learners:** (i) a one-tick delivery lag makes naive sign codes oscillate;
the working scripted code needed a deadband. Learners face the same timing problem. (ii) For role-fixed protocols
the per-sender random control degenerates to identity, hence C3 draws from the pooled channel marginal. (iii) The
gain from private law knowledge is large only when time is the binding resource: with a 60-tick horizon and an
exhaustible 8-unit deposit the gap shrank to +7.5, so families must keep outcomes rate-limited.

**`commetrics.py` → `commetrics_results.json`.** The numpy ports reproduce EGG's doctests: topsim 1.0 (both
distances); posdis 0.978656 on EGG's seeded sample (torch-regenerated), also with zero padding; bosdis 1.0 on the
Chaabouni example; entropy checks. Applied to the scripted logs (speaker side; meanings evaluator-side;
permutation nulls with 200 MI / 100 topsim permutations):

| Protocol (emissions) | I(M;Z)/H(Z) | MI null p99 (bits) | topsim (null max) | posdis | bosdis |
|---|---|---|---|---|---|
| scout code (v, h), 2,596 | 1.00 (2.64 bits) | 0.021 | 1.00 (0.019) | 0.93 | 0.33 |
| same, random messages (C3) | 0.005 | 0.022 | 0.004 (0.016) | 0.001 | 0.001 |
| same information recoded holistically (one symbol per pair) | 1.00 | 0.020 | 0.73 (0.015) | 0.07 | 0.23 |
| expert species code, 960 | 1.00 (1.99 bits) | 0.016 | 1.00 (0.009) | n/a (1 attribute) | n/a |
| same, random messages (C3) | 0.003 | 0.017 | −0.002 (0.011) | n/a | n/a |

The metrics separate referential-and-compositional (MI 1, posdis 0.93), referential-but-holistic (MI 1, posdis
0.07, topsim 0.73) and uninformative (MI at the null). bosdis is low for the scout code because both positions
reuse the same symbols, so a bag of symbols loses which position meant which axis.

**`mechanics.py` → `mechanics_results.json`.**
* Range-4 delivery reaches exactly the 2 agents in range, at 2 energy for 2 symbols.
* TRANSFER_E: 16 units moved, energy conserved.
* Pooled PUSH as in 3.8.

**Limits:** these are scripted (Track D) policies with privileged *design* but honest *perception*. They prove the
configurations reward communication, not that any learner will discover it. Today's single-agent Track A learners
reach about 1.3% of the Track D ceiling on the easiest level (EL_intake.md), so M3 learning experiments should
start on F1/F2 with level-0-style densities and the `team_intake` signal.

## 11. Open design questions for the lead
1. **Parallel vs emit channel as the M3 default.** The draft uses parallel: speaking costs energy but no action
   turn, and the action/obs spaces grow by B·S. Is emit kept only as a control?
2. **Line-of-sight.** Should rock (or solid matter) block utterances (radio vs sound)? Off in the draft; Bresenham
   per pair costs O(A²·r).
3. **Sender identity.** Receivers see the sender's position only (no persistent id), so "who said it" must be
   tracked by agents. Add an optional per-slot "voice" channel (a fixed random symbol per body)?
4. **`team_intake`** as the M3 default signal for L3 (an aligned incentive, declared) vs individual `intake`
   (communication must pay for the speaker too, which is harder and more realistic)?
5. **Assay sensor.** Acceptable as a body capability (privileged instrument), or must law knowledge asymmetry come
   only from experience and geography?
6. **Pooled PUSH defers single-agent pushes to 2b** (a v2 semantic change while push_pool is on). Accept, or keep
   immediate single pushes and pool only on failure (order-dependent)?
7. **Respawn energy** is an explicit external source. Should births draw from a world reservoir instead
   (population size limited by resources)?
8. **Marks alphabet** = S (shared with speech) vs separate alphabets.
9. **Meaning registry:** who authors MeaningFns (the evaluator workstream, sealed like probes)? Should a
   meaning-agnostic measure (e.g. I(M; listener's next action), CIC only) be the primary L3 statistic, with
   meanings secondary, to avoid experimenter-chosen semantics?
10. **Shared-policy runs:** report-only, or excluded from L3 entirely?
11. **Population scale:** [A, A] delivery and per-intent floods are fine at A <= 64. Macro-scale (A >= 1000) needs
    chunked delivery. Defer to M7?
