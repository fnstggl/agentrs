# Crucible 6.0 interface contracts v2 (milestone M2) — ADOPTED with lead rulings

Status: adopted 2026-12-06 by the technical lead (D6-16) from the architect's draft (c6/arch 5b5340c28, prototypes
in docs/research/M2_PROTOTYPES/). The draft text below is binding EXCEPT where the rulings in section L override it.
Implementations cite both the draft section and the ruling id. v1.1 remains binding for everything v2 does not change.

## L. Lead rulings (override the draft where they conflict)

* **L1 Contact conduction is CORE (on by default).** Excitation also propagates between edge-adjacent cells that are
  not bonded when both cells' conductor content exceeds a hidden per-world contact threshold, with weight 1 (bonds
  keep their strength weight). Rationale: mechanical switches (a pushed block closing a circuit) are a key
  interaction between the mechanical and signalling layers (MASTER_SPEC Part 3). The threshold limits noise from
  sparse loose matter.
* **L2 DETACH returns the stored bond energy to the detaching agent** (capped at agent_energy_cap; any excess is
  heat at the agent's cell). Bonds are an energy store that agents may build and use; no energy is created (ATTACH
  pays action cost + bond energy, DETACH pays action cost, so every round trip loses energy). Bond energy released
  by dissolution or melting (not by an agent) is heat at the owner cell, as drafted.
* **L3 PUSH**: N = 8 default; an alive agent standing on any cell of the component makes the push fail; no
  transitive pushing in M2 (ride-along and conveyors are a meso-scale extension).
* **L4 Artifact identity is evaluator/kernel-side** (draft section 6), never a world-state field and never observed.
* **L5 Excitation costs energy**: every firing (driven or spontaneous) moves 1 energy unit from the cell's heat to
  the radiation sink (`ledger_energy_out`), in addition to the drafted borrow-and-return of `ex_energy`. A cell
  without at least `ex_energy + 1` heat cannot fire. Signals therefore cost energy and oscillators need a heat
  source (MASTER_SPEC Part 10: communication costs).
* **L6 Firing thresholds are composition-dependent per cell**: `th_cell = max(1, ex_threshold_base - sum_k
  species_excitability[k] * min(matter[k], 3))` with hidden integer `species_excitability` (may be negative =
  inhibitory material); bond-strength weights stay as drafted. Material behaviour then arises from composition
  (MASTER_SPEC Part 6).
* **L7 Inhibition re-arms refractoriness**: adopted as drafted. **L8** refractory period per world (composition-
  dependent timing deferred).
* **L9 Marks** as drafted (n_marks = 4, MARK(0) erases, marks need matter and move with it, perceived directly).
* **L10 Functional criterion** as drafted (O1-O3, open loop, unbond mode, null and placebo controls mandatory);
  the horizon N (default 64) is fixed per experiment in the registry before any probe runs.
* **L11 VM** via a separate EXEC action, bootstrap by `vm_material`, reference backend only in M2 (Track B
  experiments use it; Track A strict-mode configs disable EXEC). **L12** disabled layers keep their action ids;
  the actions are charged and fail (fixed action space across toggles).
* **L13 Action ids stay flat**; `schema.action_factors(cfg)` additionally returns, per id, (action type, argument)
  so learners may use factorised heads. ATTACH/DETACH relative directions are not merged.
* **L14 REACT chooses the most specific applicable reaction** (fixes review finding C6-REACT-1): among reactions
  applicable to the agent's carry, the one with the largest total reactant units wins, ties by lowest index. Any
  reaction is reachable by carrying exactly its reactants (and catalyst). Applies to agent REACT only (in v2
  worlds; v1 worlds keep index order). Cell reactions keep index order.
* **L15 Generated local mechanisms: a typed, bounded law-expression language (MASTER_SPEC Part 6; review finding
  C6-E6-1).** Every reaction gets a generated integer CONDITION expression over local physical quantities that
  must be true (non-zero) for the reaction to fire in a cell, in addition to its activation threshold. Expression
  language v1: integer constants; reads of the cell's heat, excitation state, matter[k], bond count, and the sum of
  a field over the 4 neighbours; operators + - * (saturating to int32), >> (by constant), min, max, <, ==, and, or,
  not, if-then-else; depth <= D and size <= S from the chemistry budget (larger budgets -> structurally richer
  conditions). Expressions are params (hidden), stored as fixed-length postfix bytecode (padded with no-ops) so
  both backends evaluate them identically (reference: direct evaluation; batched: a fixed-length stack evaluation
  vectorised over cells). Agent REACT ignores cell conditions (as it ignores activation). E6 is then measured on
  expression and network structure (a fingerprint that includes condition-expression shape), never on
  reaction-shape counts alone. Workstream D2 specifies the exact grammar, bytecode and generator in a contract
  amendment v2.1 before implementing.

# Crucible 6.0 interface contracts v2: DRAFT (milestone M2: construction, artifacts, grounded computation)

Status: architect's draft for the technical lead's review (2026-12-06). It is not binding until the lead adopts it
with a DECISION_LOG entry. It builds on the lead's DESIGN_M2.md and extends INTERFACE_CONTRACTS.md v1.1. Sections
that are not restated here (layout, kernel store, experience API, learners, evaluation, isolation) are unchanged.

Tags: **[CORE]** is required for M2 acceptance (E3/E4/E5). **[OPT]** is an optional per-world toggle, off by
default. **[OPEN]** is a question for the lead (all collected in section 10). Every rule ends with a one-line
*Rationale* tied to MASTER_SPEC (MS) parts. Prototype evidence is in `docs/research/M2_PROTOTYPES/` (section 9).

Deviations from DESIGN_M2.md, each argued where it occurs:
1. The artifact id is **not** a world-state field. It lives in a kernel-side tracker that consumes a per-tick
   `origin` event (6.1). This keeps the transition free of evaluator state and lets lineage be rebuilt by replay.
2. Excitation weights come from **bond strength**, and the firing threshold is one hidden per-world constant
   (3.6). Bond strength therefore doubles as a synaptic weight, so the AND/OR distinction is a property of the
   arrangement, not of a species.
3. An inhibitory input re-arms a cell's refractory period. Prototype 2 needed this for a phase-independent reset.
4. The VM is started by a separate `EXEC` action, not by overloading ACTIVATE. This keeps grounded and abstract
   computation separate (MS 9).

* **L16 (rulings on workstream CD's v2 issues, 2026-12-06).** V2-1: L6 is implemented with a new signed hidden
  per-species param `species_excitability` (drawn in [-1, 1] with probability `p_excitability`, else 0) and a hidden
  base `ex_threshold_base` (replacing `ex_threshold`); `species_excit` still decides whether a cell is excitable at
  all. V2-2: the section-0 reduction property (a v2 world with every layer off equals the v1 world) holds UP TO L14
  (agent REACT uses the most-specific rule in v2 worlds). V2-3..V2-10: CD's readings in docs/status/CD.json are
  adopted as written (contact uses >= with weight 1 on unbonded edges; the L5 unit is booked to ledger_energy_out at
  firing time; a disabled layer's state stays frozen; the VM details as implemented in ref).

## 0. Compatibility and versioning

* `WorldConfig` gets one new field, `m2: M2Config | None = None`. With `m2 = None` a world is a **v1 world**: its
  JSON omits the field, its spec hash keeps the prefix `crucible6/world/v1/`, and its schema, action ids and
  transition are exactly v1.1. Existing seeds, hashes, stores and learners stay valid.
* With `m2` set, the world is a **v2 world**. `SCHEMA_VERSION = 2` is used in its spec hash and canonical
  serialisation. State, params and actions are the v1 fields and ids followed by the v2 additions **appended**, so
  every v1 field keeps its position and every v1 action id keeps its meaning.
* Reduction property [CORE] (tested, 3.9): a v2 world in which every toggle is off reproduces every v1 state field
  bit for bit when given only v1 action ids. So does a world with every toggle on but no bondable, excitable or
  inhibitory species and no v2 action. *Rationale: MS 4 (versioned schemas), MS 22 (every milestone stays
  runnable); ablations need identical action spaces.*

## 1. Principles applied to every rule

* **No named components.** There is no type in code for a wire, gate, lever, machine or recipe. The simulator knows
  bonds, excitation, marks and the v1 chemistry. Function comes from *arrangement + composition + the same local
  rules* (MS 5: "consequences from the resulting arrangement ... not from a predefined recipe"; MS 8, MS 9A).
* **Laws hidden, states visible.** Species properties and thresholds are hidden params. Bonds, excitation states
  and marks are physical states and are observable (MS 7). Agents learn which compositions bond, conduct, inhibit
  or catalyse only from consequences.
* **Exact accounting.** All new energy stores (bond energy, excitation energy, VM metering) are explicit terms of
  the energy invariant. Integers only. No division (shifts only) (MS 6, MS 25).
* **Bounded cost.** Every new rule is O(H·W) per tick or has a fixed cap (PUSH flood: N dilations of a
  (2N+1)² window; VM: a fixed step cap). There is no data-dependent unbounded loop in the transition (MS 4, MS 17).
* **Complexity from agents.** The substrate is a small set of generic primitives. No rule detects a structure and
  does something special with it, and the generator never places structures (MS 25: authored vs emergent).

## 2. Configuration (`config.M2Config`, frozen dataclass, all integers/bools)

| Field | Default | Meaning |
|---|---|---|
| `bonds` | True | [CORE] ATTACH/DETACH, structural integrity (3.8) |
| `push` | True | [CORE] PUSH rigid motion (3.5.3) |
| `excitation` | True | [CORE] excitation layer + ACTIVATE (3.6) |
| `ex_chem` | True | [CORE] excitation-coupled activation (3.7) |
| `marks` | True | [CORE] MARK + mark observation channels (3.5.5) |
| `contact_conduction` | False | [OPT] unbonded neighbours conduct excitation if both are contact conductors (3.6) |
| `vm` | False | [OPT] abstract computation: EXEC + metered VM (section 7) |
| `bond_max` | 4 | max strength of one bond (units) |
| `bond_energy` | 4 | energy stored per bond strength unit (paid by ATTACH, released as heat) |
| `push_max_cells` | 8 | N: largest pushable component (cells); also the flood iteration count |
| `push_force` | 800 | largest pushable component mass (`matter . species_mass` summed); 2 x solid_mass, so single solid cells (doors) move |
| `push_mass_shift` | 5 | PUSH work = 1 + (mass >> push_mass_shift) |
| `n_marks` | 4 | mark alphabet: cell_mark in [0, n_marks], 0 = blank (VM worlds need >= 16) |
| `spark_energy` | 4 | energy ACTIVATE moves from the agent into the front cell's heat (>= max ex_energy) |
| `act_stim` | 8 | excitation input ACTIVATE adds to the front cell this tick (>= 2 x bond_max) |
| `attach_cost`, `detach_cost`, `push_cost`, `activate_cost`, `mark_cost`, `exec_cost` | 1 each | action costs (charged first, dissipated as heat at the agent's cell, as v1) |
| `bond_aff_max` | 3 | species_bond_aff drawn in [0, bond_aff_max] |
| `p_bondable`, `p_excitable`, `p_inhibitor`, `p_econd`, `p_ex_sensitive` | 0.5, 0.5, 0.34, 0.25, 0.5 | generator probabilities (section 4) |
| `bond_threshold_range` | (2, 6) | hidden `bond_threshold` |
| `bond_melt_range` | (192, 384) | hidden `bond_melt_heat` (sunny equilibrium heat is about 64..192) |
| `ex_min_range`, `ih_min_range`, `econd_min_range` | (2, 6) each | hidden excitability / inhibition / contact thresholds |
| `ex_threshold_range` | (2, 3) | hidden firing threshold (must be <= bond_max so wires exist; >= 2 so AND is expressible by weights) |
| `ex_refractory_range` | (1, 3) | hidden refractory period |
| `ex_energy_range` | (1, 4) | hidden heat stored per excited cell |
| `ex_fire_heat_range` | (128, 320) | hidden heat at which a resting excitable cell fires by itself |
| `vm_max_len`, `vm_stack`, `vm_max_steps`, `vm_instr_cost`, `vm_call_depth`, `vm_bootstrap` | 32, 8, 64, 1, 2, "genesis" | section 7 |

Every field is part of world identity (spec hash). The toggles are static: in the batched backend they remove code
paths at trace time, so disabled layers cost nothing.

## 3. Schema v2 and transition semantics

### 3.1 State fields (appended after the v1 fields, in this order)

| Field | dtype | Shape | Meaning, range |
|---|---|---|---|
| `cell_bond` | int32 | [H, W, 2] | `[y, x, 0]` = strength of the bond (y,x)-(y,x+1) (east), `[y, x, 1]` = (y,x)-(y+1,x) (south); 0 = none, 1..bond_max. Always 0 on the east column / south row |
| `cell_excite` | int32 | [H, W] | 1 = excited, 0 = rest, -r..-1 = refractory (counts up to 0); 0 on ROCK |
| `cell_mark` | int32 | [H, W] | inscription 0..n_marks (0 = blank); nonzero only on cells holding matter (tick boundary) |

Notation: for 4-neighbours a, b the **edge owner** is the one with the smaller linear index (y·W + x). `bond(a, b)`
reads `cell_bond[owner, 0]` for horizontal and `cell_bond[owner, 1]` for vertical edges. `deg(c)` = sum of the
strengths of c's (up to 4) bonds. `bondN/E/S/W(c)` = strength of c's bond toward that neighbour (0 at the border).

### 3.2 Params fields (appended), all hidden

| Field | dtype | Shape | Drawn (section 4) |
|---|---|---|---|
| `species_bond_aff` | int32 | [K] | 0 w.p. 1 - p_bondable, else [1, bond_aff_max] |
| `species_excit` | int32 | [K] | 0 w.p. 1 - p_excitable, else [1, 3] |
| `species_inhib` | int32 | [K] | 0 w.p. 1 - p_inhibitor, else [1, 3] |
| `species_econd` | int32 | [K] | all 0 unless contact_conduction; then 0 w.p. 1 - p_econd, else [1, 3] |
| `rx_ex_drop` | int32 | [R] | 0 w.p. 1 - p_ex_sensitive, else [1, activation_max] (padded to R_max with `rx_valid` in the batched layout, as v1.1) |
| `bond_threshold`, `bond_melt_heat`, `ex_min`, `ih_min`, `ex_threshold`, `ex_refractory`, `ex_energy`, `ex_fire_heat`, `econd_min` | int32 | () | uniform in their ranges |
| `vm_material` | int32 | () | [OPT] -1 (genesis) or a species index (section 7) |

All of these are added to `schema.HIDDEN_PARAMS` and to `env.public.WITHHELD`.

**Derived per-cell quantities** (pure functions of the current matter; saturating like v1 heat conductance):
`sat(c, k) = min(matter[c, k], 3)`; `holds(c) = sum_k matter[c, k] > 0`;
`aff(c) = sum_k species_bond_aff[k] * sat(c, k)`; `exv(c) = sum_k species_excit[k] * sat(c, k)`;
`ihv(c) = sum_k species_inhib[k] * sat(c, k)`; `ecv(c) = sum_k species_econd[k] * sat(c, k)`.
`excitable(c) = terrain != ROCK and exv(c) >= ex_min`. `inhibitory(c) = ihv(c) >= ih_min`.
*Rationale: material properties arise from composition (MS 6). Saturation bounds the values and stops "more of
the same" from being an unbounded knob.*

### 3.3 Actions (appended after EMIT; v1 ids unchanged)

With `b = 6 + 2K + S` (the v1 `n_actions`) and `M = n_marks`:

| Id | Action | Cost |
|---|---|---|
| b + rel, rel in {0 left, 1 ahead, 2 right} | `ATTACH(rel)` | attach_cost (+ bond_energy stored on success) |
| b + 3 + rel | `DETACH(rel)` | detach_cost |
| b + 6 | `PUSH` | push_cost (+ work on success) |
| b + 7 | `ACTIVATE` | activate_cost (+ spark_energy on success) |
| b + 8 + v, v in [0, M] | `MARK(v)` (v = 0 erases) | mark_cost |
| b + 9 + M | `EXEC` [OPT] | exec_cost (+ metered instructions) |

`n_actions = b + 10 + M` (K = 6, S = 4, M = 4: 22 v1 ids, 36 in total). An action whose layer is toggled off
is charged its cost and fails (`last_ok = 0`). The action space is the same for every toggle setting, so
ablations do not change learner architectures. Relative directions: for an agent facing `d`, the **target edge**
of ATTACH/DETACH(rel) is (f, g) with `f = pos + DIRS[d]` and `g = f + DIRS[(d + (3, 0, 1)[rel]) % 4]` (left,
ahead or right of f, never the agent's own cell).
*Rationale: MS 7 lists attach/detach, apply force, activate an accessible artifact, read/modify a record as
elementary primitives. One parameterised action per primitive, never one per invention (MS 8).*

### 3.4 Order of operations within one tick (v1.1 3.1 with v2 steps inserted; **new** in bold)

1. Basal upkeep (v1).
2. Agent actions in `rng.agent_order` (v1 conflict resolution). The v1 actions are unchanged. **ATTACH, DETACH,
   PUSH, ACTIVATE, MARK and EXEC (3.5, section 7)** act immediately on the working state, so later agents see
   their effects. ACTIVATE (and VM `EXC`) write into a transient `stim[H, W]` (int, zero at tick start, not a
   state field) that step 5.3 consumes. PUSH maintains the transient `origin[H, W]` map (3.5.3), which is emitted
   as an event.
3. Signals (v1). 4. Deaths (v1).
5. Environment processes, over all cells:
   1. Sunlight (v1). 2. Sources (v1, incl. C1 energy ledger).
   3. **Excitation update** (3.6), simultaneous.
   4. Spontaneous reactions (v1), **with excitation-coupled activation** (3.7).
   5. Heat diffusion (v1).
   6. Mobile matter (v1) **on edges whose two cells are non-ROCK and unbonded (`deg = 0`)** (3.8).
   7. **Structural integrity** (3.8): bond validity, melting, marks and excitation on emptied cells.
   8. Radiation (v1).
6. Bookkeeping (v1.1).

*Rationale: excitation runs after the agents and before the reactions. A stimulus applied at tick t therefore
fires the cell in the same tick, the excited cell's reactions are coupled in the same tick, and the excited state
is what the agent observes next (one-tick causal latency, as for v1 heat). Integrity runs after every
matter-changing step, so the tick-boundary invariants in 3.9 hold.*

### 3.5 Agent actions (step 2; v1 charging: if energy < cost the action fails uncharged; otherwise charge first,
the cost goes to heat at the agent's cell and stays charged if the effect fails)

#### 3.5.1 ATTACH(rel) [CORE]
Succeeds iff f and g are in bounds and both are non-ROCK; `holds(f)` and `holds(g)`;
`aff(f) + aff(g) >= bond_threshold`; `s = bond(f, g) < bond_max`; and `energy >= bond_energy` after charging.
Effect: `bond(f, g) = s + 1`; `energy -= bond_energy` (that energy is now stored in the bond).
An occupied f or g is allowed (agents stand on light matter).
*Rationale: MS 5 "attachment and connectivity", MS 6 "bonding and structural composition". Which materials glue
together is a hidden compositional law. Repeated ATTACH strengthens a bond: a bond is both a durability and a
signal-weight knob, the same quantity serving two physical roles.*

#### 3.5.2 DETACH(rel) [CORE]
Succeeds iff f, g in bounds and `bond(f, g) >= 1`. Effect: `bond(f, g) -= 1`; `heat[owner(f, g)] += bond_energy`.
*Rationale: separation (MS 5). Released bond energy becomes local heat (DESIGN_M2). It does not go back to the
agent, so bonds are not a lossless battery [OPEN Q2].*

#### 3.5.3 PUSH [CORE]: bounded rigid motion
Let `d = DIRS[dir]` (away from the agent) and `N = push_max_cells`.
1. Seed: f in bounds, non-ROCK, and `holds(f) or deg(f) > 0`; otherwise fail.
2. Component discovery (**flood**, identical on both backends): `M_0 = {f}`; for k = 1..N:
   `M_k = M_{k-1} U {c : c is a 4-neighbour of some a in M_{k-1} and bond(a, c) >= 1}`.
   Fail if `|M_N| > N`. Otherwise `C = M_N`, which is exactly f's bond-connected component: a component of size
   <= N has eccentricity <= N-1, and each dilation of a proper connected subset adds at least one cell.
   Implementations may stop early at a fixed point, and may compute on the (2N+1)x(2N+1) window centred on f
   (M_N never leaves it). Both give the same set (prototype 1). An unbonded loose cell has C = {f}.
3. Conditions (fail if any is violated): no alive agent (the pusher included) stands on a cell of C; for every
   c in C, `c + d` is in bounds and non-ROCK, and if `c + d` is not in C then it does not hold matter, has `deg = 0`,
   has `cell_excite = 0`, and no alive agent stands on it; `mass(C) = sum_{c in C} matter[c] . species_mass <=
   push_force`; and `energy >= w` with `w = 1 + (mass(C) >> push_mass_shift)` after charging.
4. Effect: `energy -= w; heat[pos] += w`. Translate `cell_matter`, `cell_bond` (the bonds owned by cells of C,
   which are exactly C's internal bonds, because C is bond-closed), `cell_excite`, `cell_mark` and `origin` of
   every cell of C by d, simultaneously. Vacated cells (in C but not in C + d) become empty: matter 0, owned bonds
   0, excite 0, mark 0, origin -1. Heat stays with the location. No other component is pushed (no transitive
   pushing). The agent does not move.
5. `origin[H, W]` starts each tick as the identity map (linear indices) and is moved by every successful push. It
   says where each cell's content was at the tick's start (-1 = none) and is emitted as `events["origin"]`.

*Rationale: MS 5 "movement, collision, contact; momentum or simplified movement dynamics". Rigid motion of bonded
structures makes doors, sliding blocks, gates and conveyors possible as arrangements (DESIGN_M2 rule 2). The cap N
bounds cost. Larger structures do not move, which is documented (prototype 3: a 9-cell machine fails with N = 8).
Mass-dependent work keeps "moving matter" a resource decision. Measured cost: section 9, P1. N = 8 adds about 12
µs per world-tick at 32x32 with 4 agents (+11% of the v1 jaxb step); N = 16 adds about 80 µs (+76%) [OPEN Q3].*

#### 3.5.4 ACTIVATE [CORE]
Succeeds iff f in bounds, non-ROCK and `energy >= spark_energy` after charging. Effect: `energy -= spark_energy`;
`heat[f] += spark_energy`; `stim[f] += act_stim`. Whether f fires is decided in 5.3 (it fires iff it is excitable
and at rest and its net input stays >= ex_threshold). `last_ok` reports delivery; the firing is a visible
consequence.
*Rationale: "activate an accessible artifact" (MS 7) through the same physics as everything else: an energy spark
plus a stimulus. The "interface" of an artifact is whichever of its cells an agent excites (MS 8: generic
invocation, no per-invention action).*

#### 3.5.5 MARK(v) [CORE]
Succeeds iff f in bounds, non-ROCK, `holds(f)`. Effect: `cell_mark[f] = v` (v = 0 erases). Marks carry no
energy, have no physical effect, move with their matter under PUSH, and are cleared when the cell's matter is gone
(5.7). Reading is perception (section 5).
*Rationale: "read or modify an accessible persistent record" (MS 7) and symbolic records as artifacts (MS 8). The
meaning of a mark is never supplied (MS 10, M3). Marks need a substrate, so records are material and can be moved,
destroyed or copied at a cost.*

### 3.6 Excitation update (step 5.3) [CORE]
Inputs: the pre-step `cell_excite` e, the working matter, heat after 5.1-5.2, bonds, and `stim`. For every cell c:

```
src(n)   = 0 if e(n) != 1 else (-1 if inhibitory(n) else +1)
in(c)    = stim(c) + bondN(c)*src(N(c)) + bondE(c)*src(E(c)) + bondS(c)*src(S(c)) + bondW(c)*src(W(c))
           [OPT contact_conduction: + sum over unbonded 4-neighbours n of
            ex_threshold * src(n) * (ecv(c) >= econd_min and ecv(n) >= econd_min)]
fire(c)  = e(c) == 0 and excitable(c) and heat(c) >= ex_energy and
           (in(c) >= ex_threshold or (heat(c) >= ex_fire_heat and in(c) >= 0))
e'(c)    = 1                    if fire(c)
         = -ex_refractory       if e(c) == 1
         = -ex_refractory       if e(c) <= 0 and in(c) < 0          (inhibition re-arms refractoriness)
         = e(c) + 1             if e(c) < 0
         = 0                    otherwise
heat'(c) = heat(c) - ex_energy*[fire(c)] + ex_energy*[e(c) == 1]
```
All cells are updated simultaneously from the pre-step values. Cells with no neighbour across the border receive no
input from outside. `events["ex_fired"] = count(fire)`.

Properties used by circuits (shown constructible in prototype 2): a pulse moves one cell per tick along bonds of
strength >= ex_threshold. A refractory period >= 1 makes a moving pulse unidirectional. A cell whose input bonds
each have strength below ex_threshold but sum to at least ex_threshold computes AND (OR when each input alone
reaches it). An inhibitory relay subtracts its bond strength (A AND NOT B). A ring of L cells sustains a
circulating pulse iff L >= ex_refractory + 2 (memory). Inhibition-induced refractoriness lets a two-inhibitor
reset clear the ring at any phase.
*Rationale: MS 9A asks for "stateful components, signal propagation, switching, memory and compositional
connectivity as part of the physical substrate" with no named components. Excitable media
(Greenberg-Hastings/Wireworld family) are the smallest local rule set known to support wires, gates and memory.
Here every ingredient is a composition-derived property or a bond. Excitation borrows heat (a cold structure does
not conduct) and returns it on recovery, so energy is conserved exactly. Signalling needs a powered (warm) medium,
which couples information to the energy layer. The heat-triggered firing makes thermal sensors and pacemakers
constructible [OPEN Q5, Q6, Q7].*

### 3.7 Excitation-coupled reactions (step 5.4) [CORE]
The v1 spontaneous-reaction loop is unchanged except that, for each cell c and reaction r, the activation test
uses `act(c, r) = max(0, rx_activation[r] - rx_ex_drop[r])` if `ex_chem` and `e'(c) == 1` (excited after 5.3),
else `rx_activation[r]`. No reaction is applied more than once per cell per tick. Energy accounting is v1
(`rx_delta_e` into the cell's heat).
*Rationale: DESIGN_M2 rule 4. A structure of wires plus a reaction chamber is a machine whose behaviour comes from
its arrangement and the matter in it. Which reactions are "electrically driven" is a hidden per-reaction law
(`rx_ex_drop`), so electro-chemistry is discovered, not supplied (MS 6 "energy-dependent, state-dependent
transformations"). Prototype 3: 10 activations converted 12 X+Y -> Z in a chamber that stays idle without them.*

### 3.8 Sealing and structural integrity (steps 5.6, 5.7) [CORE]
* **5.6 Sealing.** The v1 mobile-matter flow runs only on edges whose two cells are non-ROCK and have `deg = 0`.
  Bonded matter is immobile, and bonded cells are walls for mobile matter, so containers and pipes are
  constructible. With no bonds this is exactly v1.
* **5.7 Integrity**, computed from the field after 5.6, with all releases applied at once. For every edge (a =
  owner, b) with `s = bond(a, b) > 0`:
  `valid = holds(a) and holds(b) and aff(a) + aff(b) >= bond_threshold`.
  If not valid: `bond = 0` and `heat[a] += s * bond_energy` (dissolution: matter removed by grasping, reactions or
  flow, or converted into a non-gluing species). Else, if `max(heat[a], heat[b]) >= bond_melt_heat` (pre-release
  heat): `bond = s - 1` and `heat[a] += bond_energy` (melting, one unit per tick).
  Then, for every cell with `holds = 0`: `cell_mark = 0`; if `e == 1` add ex_energy to its heat; `e = 0`.
  `events["bond_units_broken"]` counts released units.

*Rationale: durability and permeability (MS 5). Chemistry can dissolve structures and heat can melt them, so
artifacts live inside the same physics and can decay, be destroyed or be maintained. Nothing about a structure is
protected by fiat.*

### 3.9 Invariants (E2 for v2) [CORE]
With `E_v2(s) = E_v1(s) + bond_energy * sum(cell_bond) + ex_energy * count(cell_excite == 1)` and atoms(s) as v1
(bonds and excitation carry no atoms): `E_v2(s_t) = E_v2(s_0) + ledger_energy_in - ledger_energy_out` and the v1
atom identity hold exactly every tick. At every tick boundary:
`0 <= cell_bond <= bond_max`; no bond on the border edges; every bonded cell holds matter and every bond satisfies
the validity condition of 5.7; `-ex_refractory <= cell_excite <= 1` and `cell_excite = 0` on empty or ROCK cells;
`cell_mark != 0` only on cells holding matter; plus all v1 invariants. Reduction property (section 0) is part of
the equivalence suite. Prototypes: 0 invariant failures over every tick of every run, including counterfactual
branches (P2, P3), and 0 mismatches against `crucible6.ref.step` in the reduction test (P4).

### 3.10 Events (fixed shapes, appended)
`act_front[A, 2]` (the front cell at the agent's action time, -1 for dead agents), `act_dir[A]`, `origin[H, W]`
int32 (3.5.3), `ex_fired` int32, `bond_units_made` int32, `bond_units_broken` int32, `push_mass[A]` (0 unless a
push succeeded), and [OPT vm] `vm_steps[A]`, `vm_status[A]`. Trace levels as v1.1. `origin` is consumed online by
the artifact tracker and persisted only at trace level >= 2. Lineage can always be rebuilt by replay (6.6).

### 3.11 Equivalence and the batched backend
`jaxb.step` must equal `ref.step` bit for bit on every v2 field (v1.1 3.3 extended). Implementation contract:
* PUSH inside the agent `lax.scan`: the window flood with exactly N dilations (`fori_loop`, shifted copies via pad,
  no scatters; the bond planes are pre-padded once per tick). Translation uses dynamic slices of the padded planes.
  Like every v1 action, it is evaluated branch-free for every agent slot.
* Excitation and integrity: elementwise with neighbour shifts (the `_net_change` pattern). ATTACH/DETACH: the
  edge owner and channel are arithmetic on (f, g).
* Suite: >= 20 generated v2 worlds x 300 ticks of random actions with a construction-biased mix (random actions
  rarely build), **plus** the Track D construction episodes of prototypes 2-3 replayed on both backends.
  State hash compared every tick.

## 4. Generation v2 (`crucible6.gen`)
New draws use new phases (`PHASE_M2_SPECIES = 14`, `PHASE_M2_REACTIONS = 15`, `PHASE_M2_SCALARS = 16`,
`PHASE_M2_VM = 17`), so every v1 param of a v2 world equals that of the v1 world with the same seed. Draw rules are
in the table in 3.2. Admission adds, only for the enabled toggles (Ω = the v1 obtainable-species set):
* (m1) `bonds`: some k in Ω has `6 * species_bond_aff[k] >= bond_threshold` (two 3-unit cells of k can bond).
* (m2) `excitation`: some cell composition over Ω (<= 3 units each of <= 2 species) is excitable and bondable to
  a copy of itself (a wire is constructible), and `ex_threshold <= bond_max`.
* (m3) `ex_chem`: some reaction with `rx_ex_drop > 0` has all reactants in Ω.
* (m4) stability: the 2,000-tick no-agent run conserves `E_v2` exactly. Report (do not gate) the fraction of
  ticks with `ex_fired > 0` and whether an inhibitory excitable composition exists (needed for NOT/latches).
No scripted solution is required (MS 6). A rejected world records the failed check, as in v1.

## 5. Observations v2 (`crucible6.env.observe`)
Grid channels **appended** after the v1 channels: `bond_fwd`, `bond_right` (strength / bond_max of the bond
between the window cell and its neighbour one step ahead / to the right in the agent's frame; bond4[y, x, d] in
world frame, gathered at `dir` and `(dir + 1) % 4`), `excited` (e = 1), `refractory` (e < 0), and `mark_1 ..
mark_M` (one-hot; blank = all zero). The vector fields are unchanged (the `last_action` one-hot grows with
n_actions).

| Visible (physical state) | Hidden (laws and evaluator state) |
|---|---|
| bonds and their strengths, excitation / refractory flags, marks, matter, heat (v1) | species_bond_aff/excit/inhib/econd, rx_ex_drop, all scalar thresholds (bond_threshold, bond_melt_heat, ex_min, ih_min, ex_threshold, ex_refractory, ex_energy, ex_fire_heat, econd_min), vm_material |
| own energy change, last_ok (did ATTACH/PUSH/ACTIVATE take?) | component masses, artifact ids, lineage, tracker state, probe results |

The refractory length is measurable by watching (a law knowable through consequences, as heat diffusion is). The
artifact id is never in any observation, `params_public` or learner-readable file (E11).

## 6. Artifacts: identity, lineage and functional effect (kernel / evaluator side) [CORE]

### 6.1 Definition and placement
An **artifact** is a connected component of the bond graph over the support `S_t = {c : deg(c) > 0 or
cell_mark(c) > 0}` (a marked unbonded cell is a singleton artifact: a record). Loose matter is not an artifact.
The tracker is a pure function `(TrackerState, state_{t+1}, events_t) -> (TrackerState', records)`. The world
transition never reads it, learners never see it, it runs online in the kernel or post hoc by replay, and it gives
identical results from either backend's states.
*Why not the draft's `art_id` state field:* ids written by the kernel into the world state would make physics
state hashes depend on whether tracking ran (JAX training without tracking would diverge from tracked replays).
Ids moved by the step but assigned elsewhere would make the "transition" span two functions. The `origin` event
gives the tracker exactly the motion information it needs [OPEN Q4].

### 6.2 Labelling [CORE]
Canonical label `λ(c)` = minimum linear index of c's component. Algorithm (prototype 1, identical on numpy and
JAX): `L_0(c) = idx(c)` on S (BIG elsewhere). Each iteration: `L <- min(L, L of bonded neighbours)`, then pointer
jumping `L <- L[L]`. Stop at a fixed point or after `cap = H*W` iterations, which guarantees convergence. With
pointer jumping, measured iterations were at most 68 on random 64x64 fields and 63/127 on adversarial
32x32/64x64 spirals (diameter H·W-1 without jumping). Any exact algorithm yields the same λ.

### 6.3 Tracking across ticks [CORE]
TrackerState: `art int64[H, W]` (persistent id, 0 = none), `part int64[H, W]` (id of the artifact a cell's content
first belonged to), `next_id int64` (starts at 1; ids are never reused). Per tick:
1. Advect through motion: `P(c) = art[origin(c)]`, `Q(c) = part[origin(c)]` (0 where origin = -1).
2. For each previous id p and component κ: `n(p, κ) = |{c in κ : P(c) = p}|`. `heir(p) = argmax_κ n(p, κ)`,
   ties broken by the smallest λ(κ). "A split keeps the id on the larger part."
3. Components in increasing λ: `I(κ) = {p : heir(p) = κ}`. If I is non-empty: `id(κ) = min I` ("a merge keeps
   the older id"), and if |I| > 1 emit `merge(id, absorbed = I \ {id})`. Otherwise `id(κ) = next_id++`. If κ
   contains cells with P > 0 (fragments whose heir is elsewhere), emit `split(id, parents)`, else `create(id)`.
4. Previous ids with no heir: `dissolve(p)`.
5. `art'(c) = id(κ(c))` on S, else 0. `part'(c) = Q(c)` if `Q(c) > 0` and c is in S, `id(κ(c))` if `Q(c) = 0`
   and c is in S, else 0.
6. Attribution from events: for each agent i with `ok`, act_front f and action a: ATTACH/DETACH/RELEASE/GRASP/MARK
   are `build` on `art'(f)`; ACTIVATE/EXEC are `use` on `art'(f)`; PUSH is `use` on `art'(f + DIRS[act_dir])`.
   Emitted as `modify(id, agent, n)` / `use(id, agent, n)`, aggregated per tick.
7. Each record carries: tick, kind, id, parents / absorbed, agents, size, bond units, composition (sum of matter,
   [K]), mark count, and `shape_hash` (sha256 of the canonical relative layout: sorted (dy, dx, matter, bond E/S,
   mark) from the component's min corner, minimised over the 4 rotations, for copy detection).
Initialisation at a run's first tracked tick labels pre-existing components as `create` with no builders.
Prototype 3: wire `create(1)`; chamber `create(2)`; incorporation `merge(1, absorbed [2])`, builders {0: 12, 1: 2};
a pushed pile keeps its id through the origin map.
*Rationale: MS 8 (persistent identity, provenance, dependencies, lineage) and MS 4 (persistent objects, causal
provenance), with no artifact type in the world.*

### 6.4 Counterfactual removal probe ("functional artifact", E5) [CORE]
`probe(store, sha_t0, footprint F, mode, horizon N, actions)`. F is `art == a` at t0 (or `art == a and part == b`
for a sub-artifact b of a). The kernel forks the run at t0 (`store.fork`) into a factual branch A (replay) and a
counterfactual branch B with `removal(s_t0, F, mode)`:
* `unbond`: every bond with an endpoint in F is set to 0, excitation and marks in F are cleared, matter and heat
  stay. The stored bond and excitation energy goes to an **explicit probe sink** (`ledger_energy_out`, recorded in
  the fork manifest as `probe_sink`), not into heat, so removal adds no thermal perturbation.
* `excise`: unbond, and the matter in F is removed (`ledger_atoms_out`, chemical energy to `ledger_energy_out`).

Both branches run N ticks with the same actions: `open_loop` (the recorded actions of the factual run; the E5
default) or `closed_loop` (the same learner checkpoints and RNG keys, which measures behavioural adaptation;
reported separately). Observables per tick: **O1** agent energy, alive, position, carry; **O2** `rx_cell_count`,
`rx_agent_count`; **O3** matter on cells outside F; **O4** heat outside F and **O5** excitation outside F (reported
only). `first_divergence[O]` = first tick where A and B differ.
**functional(a) iff O1, O2 or O3 diverges within N.** Unbond is the E5 test: it removes the *arrangement* and
keeps the material. Excise is reported but is weaker, because removing reactants trivially changes reactions. The
world is deterministic, so any divergence is causal and the noise floor is zero. Mandatory controls in every
E5/L5 report: (i) null removal (F empty) gives no divergence (determinism check); (ii) a placebo, either the
removal of a matched inert artifact or an equal-size region of loose matter, gives no divergence. Effect sizes:
Δ reactions, Δ agent energy, L1 matter difference outside F.
Prototype 3: composite unbond is functional (O2 at tick 7, O1 at tick 45; 12 vs 0 reactions; harvested Z 6 vs 0).
The inert pile (unbond and excise) and the null removal give zero divergence. Invariants are exact in every
counterfactual branch.
*Rationale: MS 8: "Track whether new artifacts actually affect future world transitions. Merely recording the
existence of an artifact is insufficient." MS 25: artifact quantity is not useful invention.*

### 6.5 Dependency depth and reuse (evaluation, `evalx`)
`merge(a absorbs b)` creates the edge a -> b. The edge is **functional** if the unbond probe with footprint
`art == a and part == b` is functional for a. `depth(a) = 1 + max depth over a's functional dependencies` (0 if it
has none). It is computed at evaluation checkpoints, not online. **Reuse:** a `use` by an agent that is not among
a's builders, or an incorporation (a's id absorbed by a merge caused by an ATTACH of an agent outside builders(a)).
Prototype 3: wire part and chamber part are each functional inside the composite (depth 1).

### 6.6 Interfaces
```python
tr = kernel.artifacts.Tracker(cfg); ts = tr.init(state)          # evaluator side; never in learner processes
ts, records = tr.step(ts, state_next, events)                     # per tick (online) or via store.replay (post hoc)
tr.summary(ts, state) -> {id: {...}} ; kernel.artifacts.footprint(ts, id, part=None) -> bool[H, W]
evalx.probe.removal(cfg, params, state, F, mode) -> state'        # explicit probe-sink accounting
evalx.probe.run(store, sha, F, mode, horizon, actions="open_loop" | policy) -> report (6.4)
```
Lineage records go to `runs/<id>/artifacts.jsonl`. TrackerState is checkpointed as a content-addressed blob beside
the world checkpoint, so a resume is exact (E12). In batched training the tracker either runs per world with
`lax.map` (121 µs per world-tick at 32x32 dense; vmapped while_loops are ~6x slower on CPU because of batched
gathers) or, by default, post hoc from replays of selected worlds.

## 7. Abstract computation: the metered VM [OPT]
A separate mode (`vm = True`), never mixed into the grounded layer's rules. When used, it is reported as Track B
(an engineered tool), never as discovering computation (MS 9B, MS 25).
* **Program = a strip of marked, bonded cells.** EXEC by an agent facing d: `p_0 = f`, and `p_j = f + j·d` while
  p_j is in bounds, non-ROCK, holds matter, `bond(p_{j-1}, p_j) >= 1` and `j < vm_max_len`. The strip length L
  is at least 1 (f must hold matter, and contain vm_material if `vm_bootstrap = "material"`). The port is
  `q = p_L` (absent if out of bounds). Opcode = `cell_mark[p_pc]`.
* **Machine state** (transient; only marks persist): pc, int32 stack of depth vm_stack, a call stack of depth
  vm_call_depth, and a step counter.
* **Metering:** before each instruction, if `energy < vm_instr_cost` halt (fuel). Otherwise `energy -=
  vm_instr_cost` and `heat[f] += vm_instr_cost`. At most vm_max_steps instructions per EXEC. Execution is atomic
  within the agent's action, in agent order. Deterministic integer semantics: results are clamped to [-32768,
  32767].
* **Instruction set** (mark value: op): 0 NOP; 1 HALT; 2 LIT (push mark of p_{pc+1}, pc += 2); 3 DUP; 4 DROP;
  5 SWAP; 6 CALL (run the strip headed at the port q, in direction d, as a subroutine sharing stack and fuel:
  composition by physical juxtaposition of an *unbonded* gap); 7 ADD; 8 SUB; 9 LT; 10 EQ; 11 JZ and 12 JMP
  (relative offset `mark(p_{pc+1}) - (n_marks >> 1)`; target outside the strip is an error); 13 RD (pop i, push
  mark(p_i), i <= L, where i = L is the port); 14 WR (pop i, pop v, `mark(p_i) = clamp(v, 0, n_marks)` if p_i holds
  matter); 15 SNS (pop k; push `min(matter[q, k], 255)` for k < K, `min(heat[q], 255)` for k = K, `e(q)` for
  k = K+1); 16 EXC (ACTIVATE the port: spark from the agent and stim, consumed in 5.3). Running off the strip
  ends the program (or returns from CALL). Errors (stack, address, no port) halt; side effects so far persist.
  `ok` = halted without error after at least 1 instruction; `events vm_steps, vm_status` (halt / end / fuel /
  limit / error).
* **Capabilities:** reads the marks of its strip(s) and port and the port's matter, heat and excitation. Writes
  marks on its strip and port and the port's stimulus. It has no access to params, other cells, other agents,
  clocks, the host, the filesystem, the network or the evaluator (it is interpreted inside the simulator: 
  ISOLATION_DESIGN 2). Programs are persistent world artifacts (tracked like any other). Copying one costs MARK
  actions or WR instructions. With 16 opcodes, a stack and writable marks it is general within its bounds.
* **Bootstrap** (MS 9B): `vm_bootstrap = "genesis"` (any head cell) or `"material"` (the head cell must contain
  the hidden species `vm_material`, which the generator may choose among reaction *products*, so access to
  computation arrives through chemistry). Recorded in the experiment config.
* **Backends:** reference first. jaxb support (fori_loop over vm_max_steps with lax.switch inside the agent scan)
  is optional at M2. Until it exists, vm worlds declare `backend = "ref"`.

## 8. Acceptance mapping (M2)
* **E3**: a Track D controller builds a bonded structure from loose matter with elementary actions; the tracker
  emits `create` with builders (prototypes 2-3 pass in the prototype world).
* **E4**: a second controller ATTACHes the first structure into a larger one with no simulator change; the
  tracker emits `merge` (prototype 3).
* **E5**: removal probe (6.4, unbond, open loop) is functional for the composite, with zero divergence for the null
  removal and the inert placebo (prototype 3).
* **E2** extended by 3.9; **E7** partially (shared artifacts and marks; communication itself is M3).
* **L5** (registered before runs): Track A learners whose benefit is reachable only through a construction.
  Metric: functional artifacts (6.4) per world vs random/frozen controls, plus reuse and depth (6.5). Expect it to
  be hard. Report failures honestly. The prototypes show constructibility, not learnability (MS 25: "theoretical
  universality vs practical learnability").

## 9. Prototype evidence (`docs/research/M2_PROTOTYPES/`, CPU, 8 cores 104-111, no GPU)
* **P1 `ccl.py` -> `ccl_results.json`.** Labelling numpy == JAX on 486/486 fields (random densities, incl.
  percolating, plus snakes and spirals). PUSH flood numpy == JAX full-grid == JAX window on 3840/3840 seeds.
  Labelling iterations (pointer jumping): mean 4.6-31.8, max 68 on random fields; snake 36/69, spiral 63/127
  (32/64). Cost, 64 worlds vmapped (µs per world-tick):

  | | PUSH flood in an A=4 agent scan, N=8 | same, N=16 | v1 jaxb step (yardstick) |
  |---|---|---|---|
  | 32x32 | 12 | 80 | 105 (A=4) |
  | 64x64 | 21 | 172 | 239 (A=16) |

  Tracker labelling, 32x32 / 64x64 dense: numpy 3.2 / 13.2 ms (sparse 0.42 / 2.4 ms); JAX single 0.19 /
  0.85 ms; lax.map 121 / 644 µs per world; vmapped while_loop 698 / 2680 µs per world.
* **P2 `excitation_circuits.py` -> `excitation_results.json`.** One scripted builder, elementary actions only:
  743 ticks, 743 actions, 74 cells, 138 bond units. Results: a wire carries a unidirectional pulse at 1 cell/tick;
  the AND, OR and A-AND-NOT-B truth tables are all correct (two agents drive the inputs); a latch (2x2 ring +
  directional set + two-inhibitor reset) works for ex_refractory 1 and 2 (period-4 output after set, silent after
  reset, reset kills the ring at all 8 phase offsets) and **fails for 3** (L = 4 < r + 2). The working geometry
  depends on a hidden, discoverable law. Finding: on the bipartite grid, one source cannot excite two adjacent
  targets simultaneously (the path lengths have odd parity), so the reset must inhibit the downstream ring cell
  one tick before the upstream one. Builders must discover such timing constraints. 0 invariant failures.
* **P3 `machine_probe.py` -> `machine_results.json`.** Wire (agent 0) + 2-cell chamber (agent 1) + incorporating
  bond: ids create(1), create(2), merge(1, [2]). 10 activations, 12 conversions X+Y -> Z; idle control 0
  (chamber heat <= 84 < activation 100). Probes: composite, wire part and chamber part are functional; inert pile
  (unbond, excise) and null removal show zero divergence; depth 1. PUSH: the pile moved with its id kept, a push
  into an obstacle failed, a 9-cell push failed.
* **P4 `compat_check.py` -> `compat_results.json`.** The v2 tick vs `crucible6.ref.step`, 6 generated worlds x
  300 ticks: 0 mismatches with toggles off, and 0 with toggles on but zero v2 params.
* Limits: the prototype world (`m2world.py`) is a reference-style transcription of this draft, not the jaxb
  implementation. The circuits use hand-chosen params (one hidden-law instance). Contact conduction, the VM and
  observations are not prototyped.

## 10. Open design questions for the lead
1. **Contact conduction (core or optional?).** Without it, a pushed block cannot close a circuit (no mechanical
   switches); switching is chemical, thermal or by ATTACH/DETACH. With it, loose conductive matter conducts and
   adds noise. Draft: optional, off.
2. **Bond energy on DETACH**: heat at the owner cell (draft) or returned to the agent (a lossless battery, an
   exploitable energy store)?
3. **PUSH scope**: N = 8 default (cost). Agents standing on a component make the push fail (draft) or ride along
   (vehicles and conveyors; more state coupling)? No transitive pushing?
4. **Artifact ids kernel-side** (this draft) vs a world-state field (DESIGN_M2)?
5. **Excitation energetics**: borrow-and-return makes oscillators in warm media free (no net cost per pulse).
   Accept, or add a net per-firing transfer (e.g. the store returned to a neighbour, or consumption of an
   excitable species)?
6. **One hidden firing threshold + bond-strength weights** (draft) vs composition-dependent per-cell thresholds?
7. **Inhibition re-arms refractoriness** (needed for robust reset in P2): adopt, or find a weaker rule?
8. **Refractory period** per world (draft) or per composition (richer timing, more hidden params)?
9. **Marks**: n_marks = 4 default; erase = MARK(0); marks need matter and move with it. A separate RECORD_READ
   action is not needed (marks are perceived). Agree?
10. **Functional criterion**: O1-O3 only (heat-only effects excluded), open loop, horizon N = 64 default,
    unbond as the E5 mode. Agree, and fix N per experiment in the registry?
11. **VM**: separate EXEC action (draft) vs ACTIVATE overload (DESIGN_M2); bootstrap by `vm_material`; jaxb
    support deferred.
12. **Disabled actions** are charged and fail (same action space across toggles, draft) vs removed from the
    encoding.
13. **Action-space growth**: 22 -> 36 ids at the default budget; a learner-side factorised head may be needed for
    L5. Any reason to merge ATTACH/DETACH rels?
