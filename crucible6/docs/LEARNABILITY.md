# Discovery world families and their learnability calibration (WS-FAM)

Governing text: DISCOVERY_DIRECTIVE Part I sections 3, 5, 12 and Part III sections 13-14; plan WORKSTREAMS_D.md
(WS-FAM row). Branch `c6/fam-1`. **Everything below is DEVELOPMENT DATA** (public development seeds, nothing
registered, nothing sealed).

> **Labels.** The privileged controller (`privileged-feasibility-reference`) and the observation-only controller
> (`observation-only-reference`) are FEASIBILITY REFERENCES. They are never evidence that anything was discovered.
> The random-policy rates are NULL REFERENCES for discovery-efficiency claims. They are not learner results.

## 0. Summary table (development data)

| family / type | possible | reachable from state0 | observable (obs-only reference) | identifiable (roles / threshold) | random: transitions per manifestation (uniform / random_survival) | P(random manifests within 1e4 / 1e5 / 1e6) (uniform) |
|---|---|---|---|---|---|---|
| A-intake | 32/32 | 32/32 | 32/32 | 32/32 / n.a. | 5.6e3 / 4.4e3 | 0.84 / 1.00 / 1.00 |
| A-thermal | 32/32 | 32/32 | 31/32 | 31/31 / +-4 | 2.0e3 / 2.0e3 | 1.00 / 1.00 / 1.00 |
| A-ignition | 32/32 | 32/32 | 32/32 | 32/32 / +-4 | 1.3e3 / 1.4e3 | 1.00 / 1.00 / 1.00 |
| A-mixing | 32/32 | 32/32 | 32/32 | 32/32 / n.a. | 6.3e4 / 5.0e4 | 0.14 / 0.79 / 1.00 |
| A-catalysis | 32/32 | 32/32 | 30/32 | 30/30 / n.a. | 5.8e4 / 4.7e4 | 0.16 / 0.84 / 1.00 |
| C-fuel-front | 32/32 | 32/32 | every stage changes the actor's own observation (32/32) | - | 6.2e+02 / 5.9e+02 | 1.00 / 1.00 / 1.00 |
| C-fuel | 32/32 | 32/32 | 32/32 per stage | - | 4.8e+03 / 3.8e+03 | 0.88 / 1.00 / 1.00 |
| C-heat | 32/32 | 32/32 | 32/32 per stage | - | 4.3e+05 / 2.9e+05 | 0.02 / 0.21 / 0.90 |
| C-mixheat | 32/32 | 32/32 | 32/32 per stage | - | 2.5e+06 / 8.8e+05 | 4.0e-03 / 0.04 / 0.33 |
| C-catmixheat | 32/32 | 32/32 | 32/32 per stage | - | 3.7e+08 / 6.6e+07 (chained) | 2.7e-05 / 2.7e-04 / 2.7e-03 |

For family C the manifestation is the useful effect: positive credited intake through the chain. Family B and
the L2 case study are in sections 6.2 and 7.

Details, CIs and the observed-only variants are in section 6.

## 1. What was built

**Code.**

| file | content |
|---|---|
| `src/crucible6/gen/disc/__init__.py` | API: `list_families()`, `family_config(f)`, `generate(f, seed, split)`, `build_pool(f, n, split)`, `dev_seeds(f, n, split)`, `save_records(path, records)` |
| `gen/disc/common.py` | shared machinery: the v1 profile, seeds and seed walk, species and candidate reactions from `gen.chemistry`, parameter assembly, deposit planting, mechanism regions, record hashing |
| `gen/disc/family_a.py` | Family A, elementary causality (5 mechanism types) |
| `gen/disc/family_b.py` | Family B, multivariable mechanisms (3 types) |
| `gen/disc/family_c.py` | Family C, sequential mechanisms (5 rungs; gen.l2 is the reference rung) |
| `gen/disc/detect.py` | evaluator-side detectors: reference (numpy, with attribution) and batched jax (tested equal) |
| `gen/disc/controllers.py` | privileged plan executor; observation-only experimenter (own dead-reckoned map, protocols) |
| `src/crucible6/discovery/calibration.py` | the five calibration questions, random rollouts on jaxb, statistics |
| `experiments/discovery/families/calibrate.py` | calibration driver; compact results in `experiments/discovery/families/results/` |
| `experiments/discovery/families/l2_case_study.py` | the L2 case study (section 7) |
| `tests/test_disc_families.py` | determinism, isolation, feasibility, detector equivalence, reproducibility |

**Primitives only.** A discovery world is an ordinary v1 world. Its pieces come from existing machinery:
* terrain from `gen.terrain.make_terrain`;
* species (compositions, chemical potentials, masses, conductances, mobilities) from `gen.chemistry`, identical to
  what `gen.generate` draws for the same seed;
* candidate reactions from `gen.chemistry.enumerate_candidates` (every atom-conserving rewrite of those species);
* agent placement from `gen.initial_state`.

A family is a SELECTION over these primitives: which candidate reactions become the world's laws, their activation
and catalyst, and where deposits of which species lie. The simulators are not touched: `ref` and `jaxb` are
unchanged, and ref == jaxb is tested on family worlds. `gen/disc/` is a subpackage, so
`env.pool.generator_source_hash` (gen/*.py, ref/*.py), which sealed L1 / L4 pools check, is unchanged.

**The v1 profile** (`common.disc_config("v1")`):
* 12 x 12 map, 2 agents, view 7, K = 6 species, 4 symbols, 22 action ids, horizon 256. This is the L1 / L4
  observation and action layout (grid 7 x 7 x 17, vec 33), so the learners trained there (L4-T PASS) run unchanged.
* No sunlight and no renewable sources: the only heat is what the agents make (action costs and basal upkeep
  released at their cell, APPLY_HEAT into the front cell). Deposits are planted by the family. Up to 2 reactions.

**Isolation.**
* What a learner receives is only `env.observe` of the state (with `env.public.public_params`), plus its declared
  signal.
* The family name, mechanism type, record, plan, detector output and success criterion live only in
  `DiscWorld.record` and in evaluator-side files (`save_records`). Pool summaries carry seeds and walk counts only.
* `tests/test_disc_families.py::test_hidden_parameters_never_reach_observations` checks that worlds differing only
  in the hidden law give bit-identical observations until a consequence of the law occurs.
* `test_pool_carries_no_mechanism_information` checks that nothing from the record is in the pool or its manifest.

**Record** (`crucible6/disc-mechanism/v1`, evaluator-side; WS-DX's verifier consumes it):
* `laws` (reactions with reactants, products, catalyst, activation, delta_e);
* `roles` (species indices: X, Y, C, products P / fuel F);
* `hidden_parameters` (threshold, energies, units);
* `manifestations` (every way the law can show itself, with its conditions);
* `detector` (the primary manifestation: kind and reaction), `stages` (family C), `variables` and `controls`
  (family B);
* `observables` (the observation fields in which the consequence appears);
* `plan` (the privileged feasibility plan) and `feasibility` (its result from state0);
* `signature` (structure in compositions, not indices), `region` (A / B), `fingerprint`;
* hashes of the config, params and state0.

**Splits.**
* "train", "val" and "test-same" draw mechanisms from region A. "test-novel" draws from region B: the mechanisms
  whose structural signature hashes to the other half under the development salt id `public:disc:v1`.
* Seeds of different splits come from different hash inputs (`dev_seeds`, top bit clear), and disjointness is
  tested.
* Sealed variants (evaluator-held salt and seeds) are for the lead; nothing here reads a sealed path.

## 2. Family A: elementary causality

Every world has exactly ONE live law: one reaction, picked per seed from the seed's own candidate set. The species
roles, compositions, energy and threshold are hidden and vary per world. Deposits of the role species and of 1-3
inert distractor species lie in the agents' connected region.

| type | law (hidden) | what triggers it | consequence the agent can perceive | other manifestation |
|---|---|---|---|---|
| intake | X (c = 1-2 units) -> products, delta_e >= 8, inert in cells | carry c units of X and REACT | own energy rises; the carry changes | none |
| thermal | X -> products, -12 <= delta_e <= 0, activation T in [16, 40] | heat a cell holding X to T (2-11 consecutive APPLY_HEATs) | the cell's matter changes while it is kept hot | REACT of carried X (costs energy) |
| ignition | X -> products, delta_e >= 4, activation T in [16, 40] | heat a cell holding X to T | matter changes; the cell's heat rises past what was applied; it can keep burning | REACT of carried X (credited) |
| mixing | X + Y -> products, delta_e >= 0, activation 0 | RELEASE one onto the other's cell | products appear in that cell at once | REACT carrying X and Y |
| catalysis | X -> products with catalyst C, delta_e >= 0, activation 0 | bring C to an X cell (or X to C) | X keeps converting while C is there | REACT carrying X and C |

`A-mixed` draws the type per world.

**Admission** (a deterministic seed walk per requested seed):
1. (S) the seed's candidate set has a reaction of the type, in the split's region;
2. (L) the deposits fit in the agents' connected region;
3. (D1) closed without acting: in the no-agent world, no reaction fires in `horizon` ticks;
4. (D2) reachable: the privileged plan succeeds from state0 for at least one slot, and its control (heat, release or
   REACT replaced by WAIT) does not.

Seeds walked per admitted world: 1-9 in the probes (rejections mostly "static" or "region").

## 3. Family B: multivariable mechanisms

One live law per world, but the phenomenon needs TWO variables at once. Admission adds one-variable controls: each
must leave the mechanism silent (tested).

| type | variables | law | controls that must stay silent |
|---|---|---|---|
| mixheat | composition x temperature | X + Y -> products, activation T in [16, 40] | mix without heat; heat X alone; heat Y alone |
| catheat | catalyst x temperature | X -> products with catalyst C, activation T | bring C without heat; heat X alone |
| position | position x temperature | X -> products; T lies above what one agent's energy can reach by heating every X cell but one (a cell whose surroundings keep heat, e.g. walled by rock), and below that cell's plateau | the same heating at each other X cell |

The plateaus are measured by a privileged probe: one agent faces the cell and applies heat up to 40 times, with the
law made inert. One agent's 300 energy allows about 30 heats, so the bound is "within one agent's energy".
Excitation, temperature windows (upper bounds), regulators and temporal history need the v2 law layers (condition
programs, excitation, refractory periods) and a different interface (36+ actions). They are not built here: see
section 8.

## 4. Family C: sequential mechanisms

The useful effect of every rung is L2's: positive credited chemical intake (the Track A intake signal), obtained by
burning a FUEL. Rungs add stages, and every intermediate stage has its own perceivable physical consequence.

| rung | gate of the cell reaction r* that makes the fuel | privileged chain from state0 |
|---|---|---|
| C-fuel-front | none: a fuel deposit faces every agent at the start | GRASP x c, REACT |
| C-fuel | none: fuel deposits somewhere near (Family A intake with L2's reward semantics) | walk, GRASP, REACT |
| C-heat | heat >= T on a cell holding X | walk, HEAT x k, GRASP fuel, REACT |
| C-mixheat | X and Y in one cell AND heat >= T | GRASP Y, walk, RELEASE, HEAT x k, GRASP fuel, REACT |
| C-catmixheat | X, Y and catalyst C in one cell AND heat >= T | + GRASP C, RELEASE C |
| C-L2 (reference) | gen.l2 M4-thermal-L2 (not rebuilt; different interface: 56 actions) | gather reactants + catalyst + co-reactants, load a lab cell, heat x ~7, GRASP fuel, REACT (~37) |

**The L2 property, exactly, on the gated rungs.**
* r* is the seed's endothermic candidate (delta_e = -D, D in [4, 40]) with the rung's structure.
* The fuel reaction q is r*'s exact reverse (delta_e = +D, inert in cells). It is listed first, so REACT burns fuel.
* No deposit holds fuel.
* So, without r*'s cell firing, fuel exists only after the agent's own REACT of r* (credit -D). Every ungated
  combination of REACTs nets <= 0, and positive credited intake needs the gate. The heat the agent pours into the
  cell is the energy the fuel stores. `test_chain_needs_the_gate` checks this.
* Detection (`chain_credit`): an agent's cumulative credited chemistry over REACTs of {q, r*} turns positive, as
  L2's I event (D6-74 ruling 3). Stage events: fuel made (r* fires) and fuel burnt.

## 5. Calibration method (`discovery/calibration.py`)

| question | how | label |
|---|---|---|
| physically possible | the privileged plan succeeds with relaxed resources (energy at the cap 2,000, 4 x horizon) | privileged-feasibility-reference |
| reachable from ordinary initial conditions | the same plan from state0 (own position, empty carry, 300 energy, horizon 256); its control (the causal intervention replaced by WAIT) must not manifest | privileged-feasibility-reference |
| observable | the observation-only experimenter, type-informed protocol, relaxed resources, perceives a consequence that the detector confirms as the primary manifestation; also "in one life" (real energy and horizon) and type-blind (every protocol, no stop at the first claim) | observation-only-reference |
| identifiable | the type-informed protocol, run in the true world and in alternative-hypothesis worlds (another present species in each role; threshold T +- 1, 2, 4, 8), gives different learner observation streams. Reported: roles identified, and the largest threshold shift NOT distinguished (the resolution of that protocol) | observation-only-reference |
| discoverable within budget | batched jaxb rollouts of a uniform-random policy and a random policy with a declared survival heuristic over a 32-world pool: per world-episode trigger probability q (Clopper-Pearson 95%), P(first trigger within N transitions) for N = 1e3 .. 1e7 (renewal Monte Carlo over the measured episodes for N <= 1e5; whole-episode analytic 1 - (1 - q)^floor(N / L) with the CI from q's interval), and direct estimates from 1,024 independent streams | null reference |

**The observation-only experimenter**
* It gets ONLY its own `env.observe` output: the window decodes exactly into matter units and heat, plus energy,
  last_ok and carry.
* It keeps a map in its own frame, built from those observations and dead reckoning of its own actions and last_ok.
  It walks with replanning on that map and explores frontiers.
* Its protocols: "react" (carry 2 units, REACT, read the energy and carry change); "heat" (face a cell, heat until it
  changes or its heat stops rising); "mix" (carry one unit of k to a cell holding j, RELEASE, watch 4 ticks).
* It tries species in the order first seen, rotated per body.
* A perceived consequence counts only if the evaluator saw the mechanism manifest in that experiment's window. Claims
  the evaluator does not confirm are false positives, and none occurred.

**Policies.**
* `uniform`: every action id with equal probability, every tick (EMIT included).
* `random_survival`: uniform over physical ids, silent (no EMIT); while the agent's own observed energy is below a
  third of the initial energy, uniform over the actions that cost <= 1 and move no energy out of the body (WAIT,
  TURN, GRASP, RELEASE, REACT).
* Both read only the agent's own energy (= observation vec[0]).

**Accounting.**
* One transition = one alive agent acting for one tick (Part III 11).
* A world-episode counts the sum of its agents' alive ticks.
* Every world-episode starts at a pool world's state0. The pool is cycled in a shuffled order.

## 6. Results

### 6.1 Family A (calibrated; the Phase 2 input)

Run `calib/A-20261208T112344Z-7c09f109b` (clean tree at 7c09f109b; lane 40-47):
* 32 development worlds per type, split "train";
* 2e7 transitions per policy and type, 1,024 parallel world slots, horizon 256.

Compact records are in `experiments/discovery/families/results/A-*.json`. The full records, with per-world checks
and the evaluator-side mechanism records of each pool, stay outside the repository (sha256 in each compact record).
CPU: 650-1,180 s per type, 1.5 CPU-h for the five types.

**Feasibility, reachability, observability, identifiability** (privileged and observation-only references):

| family / type | worlds | possible | reachable (state0) | control clean | observable | observable in one life | type-blind | false pos. | roles identified | threshold resolution | privileged chain (median actions / energy) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A-intake | 32 | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 | 0/32 | 32/32 | n/a | 6.0 / -30.5 |
| A-thermal | 32 | 32/32 | 32/32 | 32/32 | 31/32 | 28/32 | 31/32 | 0/32 | 31/31 | +-4 | 10.0 / 67.0 |
| A-ignition | 32 | 32/32 | 32/32 | 32/32 | 32/32 | 31/32 | 32/32 | 0/32 | 32/32 | +-4 | 8.0 / 63.0 |
| A-mixing | 32 | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 | 0/32 | 32/32 | n/a | 13.0 / 35.0 |
| A-catalysis | 32 | 32/32 | 32/32 | 32/32 | 30/32 | 29/32 | 30/32 | 0/32 | 30/30 | n/a | 11.5 / 29.0 |

Energy is the net energy the controller spent up to the trigger (negative: it gained energy).

* **Possible / reachable: 160 / 160 worlds.** In every world the privileged trigger also lay inside the acting
  agent's view window, so the consequence is in the learner's observation.
* **Observable.** The observation-only experimenter (v5 fields only) found and confirmed the mechanism in 157 / 160
  worlds with relaxed resources (energy 2,000, 4 x horizon), and in 152 / 160 with one real life (300 energy, 256
  ticks).
  * The one-life misses are energetic: an experimenter that does not know which species reacts heats inert species
    first, at 9 energy per APPLY_HEAT.
  * The three relaxed misses (1 thermal, 2 catalysis) are search failures of this reference controller. In all three
    the privileged trigger was observed by its actor. Type-blind runs found one of them.
  * No false positive in any run.
* **Identifiable.**
  * The roles (which species is the fuel / the thermolabile one / the mixing pair / the catalyst) were
    distinguished from every alternative by the type-informed protocol in every evaluated world.
  * The threshold T is identified up to the protocol's heat resolution. "Heat until it changes" raises the cell by
    about 4-8 units per action, so alternatives T +- 1 .. 4 can give the same observation stream. Largest
    undistinguished shift: 0 / 1 / 2 / 4 units in 2 / 3 / 17 / 9 thermal and 1 / 5 / 11 / 15 ignition worlds.
  * A finer protocol (heat, then watch the cell cool) would resolve more; the heat channel itself is exact.

**Random discoverability** (null references; P(N) = probability that the mechanism manifests within the first N
agent transitions of a learner's lifetime; Monte Carlo renewal over the measured episodes for N <= 1e5, whole-episode
analytic estimate with its 95% interval beyond):

| family / type | policy | world-episodes | q per episode [95% CI] | transitions per event | P(N=1e3) | P(N=1e4) | P(N=1e5) | P(N=1e6) | P(N=1e7) |
|---|---|---|---|---|---|---|---|---|---|
| A-intake | random_survival | 72510 | 0.06 [0.06, 0.06] | 4.4e+03 | 0.20 | 0.91 | 1.00 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-intake | uniform | 74888 | 0.05 [0.05, 0.05] | 5.6e+03 | 0.17 | 0.84 | 1.00 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-thermal | random_survival | 73558 | 0.14 [0.14, 0.14] | 2e+03 | 0.40 | 1.00 | 1.00 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-thermal | uniform | 75820 | 0.13 [0.13, 0.14] | 2e+03 | 0.40 | 1.00 | 1.00 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-ignition | random_survival | 72951 | 0.20 [0.19, 0.20] | 1.4e+03 | 0.54 | 1.00 | 1.00 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-ignition | uniform | 75470 | 0.20 [0.19, 0.20] | 1.3e+03 | 0.56 | 1.00 | 1.00 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-mixing | random_survival | 73394 | 5.5e-03 [5.0e-03, 6.1e-03] | 5e+04 | 0.02 | 0.20 | 0.86 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-mixing | uniform | 75646 | 4.2e-03 [3.7e-03, 4.7e-03] | 6.3e+04 | 0.02 | 0.14 | 0.79 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-catalysis | random_survival | 73573 | 5.8e-03 [5.3e-03, 6.4e-03] | 4.7e+04 | 0.01 | 0.19 | 0.87 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-catalysis | uniform | 75800 | 4.6e-03 [4.1e-03, 5.1e-03] | 5.8e+04 | 0.02 | 0.16 | 0.84 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |

The same, counting only manifestations that some agent's view window contained ("observed"):

| family / type | policy | world-episodes | q per episode [95% CI] | transitions per event | P(N=1e3) | P(N=1e4) | P(N=1e5) | P(N=1e6) | P(N=1e7) |
|---|---|---|---|---|---|---|---|---|---|
| A-intake | random_survival | 72510 | 0.06 [0.06, 0.06] | 4.4e+03 | 0.20 | 0.91 | 1.00 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-intake | uniform | 74888 | 0.05 [0.05, 0.05] | 5.6e+03 | 0.17 | 0.84 | 1.00 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-thermal | random_survival | 73558 | 0.13 [0.13, 0.13] | 2.1e+03 | 0.38 | 0.99 | 1.00 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-thermal | uniform | 75820 | 0.13 [0.13, 0.13] | 2.1e+03 | 0.38 | 1.00 | 1.00 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-ignition | random_survival | 72951 | 0.19 [0.19, 0.19] | 1.4e+03 | 0.53 | 1.00 | 1.00 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-ignition | uniform | 75470 | 0.19 [0.19, 0.19] | 1.4e+03 | 0.55 | 1.00 | 1.00 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-mixing | random_survival | 73394 | 4.0e-03 [3.6e-03, 4.5e-03] | 6.8e+04 | 0.01 | 0.13 | 0.77 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-mixing | uniform | 75646 | 2.9e-03 [2.5e-03, 3.3e-03] | 9.3e+04 | 8.0e-03 | 0.11 | 0.65 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-catalysis | random_survival | 73573 | 4.8e-03 [4.3e-03, 5.3e-03] | 5.7e+04 | 0.02 | 0.16 | 0.83 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| A-catalysis | uniform | 75800 | 3.6e-03 [3.2e-03, 4.0e-03] | 7.4e+04 | 0.01 | 0.11 | 0.73 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |


* The direct estimates from the 1,024 independent streams agree with the renewal estimates, for example A-intake
  random_survival P(1e4) = 0.900 [0.880, 0.918] direct against 0.91 renewal.
* A second run at a different commit (1a7723822, before the v5 refactor) reproduced A-intake, A-thermal and
  A-ignition exactly: rollout summaries, tables and per-world checks (32 / 32 each). Seeds and code paths are
  deterministic.

**Reading for Phase 2 (CAM vs PPO vs random on Family A).**
* Every Family A mechanism manifests under undirected random play within about 1e3-1e5 transitions:
  * thermal / ignition about every 1.4-2e3 transitions (per world-episode 13-20%);
  * intake every 4-6e3 (5-6%);
  * mixing / catalysis every 5-9e4 (0.3-0.6%).
* So FIRST OCCURRENCE does not separate learners on Family A. What can separate them is:
  1. deliberate, reliable reproduction: per-episode manifestation rate far above the random rate q in the table,
     for example > 0.9 against 0.05-0.20, or against 0.003-0.006 for mixing / catalysis;
  2. the transitions until that competence;
  3. transfer to test-novel mechanisms (region B).
* q is the null rate the verifier should compare a learner's reproduction rate with, per type, on the same pool.
* The random_survival heuristic helps slightly where carrying and REACTing matter (intake, mixing, catalysis: +15-35%
  in q). It changes nothing for heat-triggered types.
* Mixing and catalysis are the Family A types where exploration matters most (about 1 manifestation per 1e5
  transitions). Thermal and ignition are almost "free".

### 6.2 Family B

In progress.

### 6.3 Family C (calibrated)

Run `calib/C-20261208T122427Z-0e6f507f1`:
* clean tree at 0e6f507f1, on lane 40-43 (re-pinned from 40-43 / 96-99 at 12:45 by the lead's lane change);
* 32 development worlds per rung;
* direct rates from state0: 2e7 transitions per policy;
* staged starts: the privileged chain's state at each stage, 2e6 transitions per stage and policy.

Results are in `experiments/discovery/families/results/C-*.json`. CPU: 830-1,280 s per rung, 1.4 CPU-h in total.

**Feasibility and chain length** (privileged reference from state0; the control replaces heat, release and REACT
with WAIT):

| rung | worlds | possible | reachable | control clean | privileged chain: median actions [range] / energy |
|---|---|---|---|---|---|
| C-fuel-front | 32 | 32/32 | 32/32 | 32/32 | 2.0 [2, 3] / -30.0 |
| C-fuel | 32 | 32/32 | 32/32 | 32/32 | 6.0 [3, 12] / -20.0 |
| C-heat | 32 | 32/32 | 32/32 | 32/32 | 14.5 [10, 21] / 67.0 |
| C-mixheat | 32 | 32/32 | 32/32 | 32/32 | 20.5 [10, 30] / 76.5 |
| C-catmixheat | 32 | 32/32 | 32/32 | 32/32 | 26.5 [15, 44] / 88.5 |

**Observability of every stage.**
* In all 32 worlds of every rung, each stage of the privileged chain changes the acting agent's OWN observation:
  * gathering: carry_k, plus the front cell's matter_k;
  * walking to the reaction cell: the window;
  * loading: the front cell's matter_k, plus carry_k;
  * heating until the fuel forms: the front cell's heat and matter channels (reactants down, fuel species
    appear);
  * grasping the fuel: carry_fuel;
  * burning it: energy, denergy and carry.
* The per-stage field lists are in each record's `stage_observability_example` and in the full per-world records.
* No stage is silent. The only signal that is absent before the end is REWARD: intake is credited only by the final
  REACT, and an ungated REACT of r* is credited -D.

**Stage events from state0** (random policies; per world-episode):

| rung | policy | world-episodes | P(kit) | P(loaded) | P(fire) | P(fuel) | P(credit) direct [95% CI] |
|---|---|---|---|---|---|---|---|
| C-fuel-front | random_survival | 70537 | 0.63 | 0.27 | 0 | 0.63 | 0.48 [0.48, 0.49] |
| C-fuel-front | uniform | 73620 | 0.59 | 0.24 | 0 | 0.59 | 0.44 [0.44, 0.44] |
| C-fuel | random_survival | 72934 | 0.11 | 0.04 | 0 | 0.11 | 0.07 [0.07, 0.07] |
| C-fuel | uniform | 75467 | 0.09 | 0.03 | 0 | 0.09 | 0.06 [0.05, 0.06] |
| C-heat | random_survival | 73822 | 0.07 | 0.03 | 0.05 | 2.5e-03 | 9.5e-04 [7.4e-04, 1.2e-03] |
| C-heat | uniform | 76194 | 0.05 | 0.03 | 0.04 | 2.2e-03 | 6.2e-04 [4.5e-04, 8.2e-04] |
| C-mixheat | random_survival | 74144 | 3.6e-03 | 3.3e-03 | 4.7e-03 | 6.5e-04 | 3.1e-04 [2.0e-04, 4.7e-04] |
| C-mixheat | uniform | 76647 | 2.7e-03 | 3.5e-03 | 3.4e-03 | 2.7e-04 | 1.0e-04 [4.5e-05, 2.1e-04] |
| C-catmixheat | random_survival | 73356 | 1.9e-04 | 1.4e-04 | 8.2e-05 | 0 | 0 [0, 5.0e-05] |
| C-catmixheat | uniform | 75577 | 9.3e-05 | 2.6e-05 | 1.3e-05 | 0 | 0 [0, 4.9e-05] |

**Random discovery of the useful effect** (positive credited intake). "Direct" is measured from state0. "Chained"
multiplies P(loaded | start), measured from state0 (C-heat: P(fire | start)), by the conditionals measured from the
privileged chain's staged starts (`chain_alternatives` in the result files). Where both exist, the chained
estimate agrees with the direct one to within x0.4 .. x7: C-heat 4.1e-3 against 6.2e-4; C-mixheat 1.1e-4 against
1.0e-4. The "best estimate" uses the direct value when events occurred.

| rung | policy | direct P(success per world-episode) [95% CI] | chained via loaded cell [cons. 95%] | best estimate: transitions to first success | P(N=1e5) | P(N=1e6) | P(N=1e7) | P(N=1e8) |
|---|---|---|---|---|---|---|---|---|
| C-fuel-front | uniform | 0.44 [0.44, 0.44] | - | 6.2e+02 (direct) | 1.00 | 1.00 | 1.00 | 1.00 |
| C-fuel-front | random_survival | 0.48 [0.48, 0.49] | - | 5.9e+02 (direct) | 1.00 | 1.00 | 1.00 | 1.00 |
| C-fuel | uniform | 0.06 [0.05, 0.06] | - | 4.8e+03 (direct) | 1.00 | 1.00 | 1.00 | 1.00 |
| C-fuel | random_survival | 0.07 [0.07, 0.07] | - | 3.8e+03 (direct) | 1.00 | 1.00 | 1.00 | 1.00 |
| C-heat | uniform | 6.2e-04 [4.5e-04, 8.2e-04] | 4.1e-03 [3.8e-03, 4.5e-03] | 4.3e+05 (direct) | 0.21 | 0.90 | 1.00 | 1.00 |
| C-heat | random_survival | 9.5e-04 [7.4e-04, 1.2e-03] | 5.6e-03 [5.1e-03, 6.1e-03] | 2.9e+05 (direct) | 0.29 | 0.97 | 1.00 | 1.00 |
| C-mixheat | uniform | 1.0e-04 [4.5e-05, 2.1e-04] | 1.1e-04 [8.8e-05, 1.3e-04] | 2.5e+06 (direct) | 0.04 | 0.33 | 0.98 | 1.00 |
| C-mixheat | random_survival | 3.1e-04 [2.0e-04, 4.7e-04] | 1.2e-04 [9.3e-05, 1.4e-04] | 8.8e+05 (direct) | 0.11 | 0.68 | 1.00 | 1.00 |
| C-catmixheat | uniform | 0 [0, 4.9e-05] | 7.3e-07 [8.0e-08, 2.9e-06] | 3.7e+08 (chained) | 2.7e-04 | 2.7e-03 | 0.03 | 0.24 |
| C-catmixheat | random_survival | 0 [0, 5.0e-05] | 4.2e-06 [1.8e-06, 8.4e-06] | 6.6e+07 (chained) | 1.5e-03 | 0.02 | 0.14 | 0.78 |


**Reading.**
* The rungs form a ladder of about one order of magnitude per stage in random discoverability. Uniform random
  needs, per first success:
  * C-fuel-front: 6e2 transitions;
  * C-fuel: 5e3;
  * C-heat: 4e5;
  * C-mixheat: 2.5e6;
  * C-catmixheat: about 4e8 (chained; no direct event in 7.6e4 world-episodes; direct 95% bound q < 4.9e-5).
* The survival heuristic helps on the carry-heavy rungs: x3 on C-mixheat (directly measured) and about x6 on
  C-catmixheat (chained).
* The recorded `chain` field also multiplies by P(full kit carried | start). That product underestimates on
  C-mixheat (3.4e-6 against the direct 1.0e-4), because carrying every reactant at once is not a necessary stage:
  the plan carries only Y (and C) to an X deposit. It is kept for the record; the doc uses
  `chain_alternatives.via_loaded`.


## 7. L2 case study (Part I section 12)

In progress (section 7 is filled when the L2 runs finish).

## 8. Families D-F (design only)

Not built. Each is a design over the same primitives, so that it can be built when a phase needs it. The
learner-facing rule is unchanged: none of these names, plans or criteria ever reach a learner.

**Family D: functional artifacts** (a persistent structure the agent makes changes what is possible later).
* D-reactor (v1, cheap; it falls out of Family A's catalysis type):
  * World: a catalysis world whose catalyst C is scarce and whose precursor X is spread over many small deposits.
  * Artifact: a "reactor" cell that permanently holds C. Every unit of X brought there converts.
  * Measures:
    * reuse count;
    * cost per conversion (transitions and energy) before and after the reactor exists;
    * whether conversions at the reactor rise while carrying C around falls.
  * Detector: the cell-firing locations of r*, counted per cell over time.
  * Calibration: as A-catalysis, plus a privileged "build once, reuse k times" plan against a "carry C every time"
    plan.
* D-heat-store (v1): an exothermic ignition deposit placed (by the agent) next to an endothermic thermal X keeps it
  above T without APPLY_HEAT. The artifact is the arrangement. This needs two laws (one ignition, one thermal); the
  family C machinery supports two reactions. Admission: the arrangement works and no ambient arrangement does.
* D-wall (v2 layers: bonds, push): bonded or pushed structures that channel matter or block movement. They need the
  v2 interface (36 actions); not in the v1 profile.
* Not available in v1: insulation. Matter only adds conductance (g = terrain + sum of species_cond x min(m, 3)), so
  an agent cannot build a heat-retaining enclosure. B-position uses the terrain's own insulation instead.

**Family E: compositional mechanisms** (independently learnable capabilities combine).
* E-chain-of-A: worlds with two Family A laws whose composition is useful. Examples:
  * thermal X -> I, then mixing I + Y -> F, then intake of F;
  * catalysis that makes the fuel of an intake law.
* Each component is a Family A type with its own admission. The composite is checked to be closed unless both
  components are used.
* Protocol (Part III 18): learners pre-trained on the component A types against learners from scratch, at matched
  transitions; the gain is measured in transitions to the composite. The C rungs already contain the sequential
  part; E adds that the components were learnable SEPARATELY first.

**Family F: endogenous opportunities** (the learner's own modifications open new mechanisms).
* F-closure (v1):
  * A law whose reactant is a species that is NOT obtainable at the start (`gen.admission.obtainable_species` with
    no closure through agent-free processes) but is a product of another law the agent can trigger. The product
    of one discovery is the precondition of the next.
  * Admission: the second law is closed in the no-agent world AND under every policy that never triggers the first
    law (a control plan).
  * The evaluator-side dependency edge "law 1 -> law 2" goes into the record. It is the discovery dependency graph
    of Part III 20.
* F-artifact: a Family D artifact that makes a third law reachable (for example, a reactor cell that keeps
  producing I, the reagent of a high-yield reaction).

**Calibration of D-F** uses the same five questions. Each family adds one more control: the same plan without the
earlier discovery (D: without the artifact; E: without one component; F: without the endogenous precursor) must
fail.

## 9. Verified versus assumed

**Verified (by code run on this branch, development data):**
* The admission predicates hold on every generated world, and are tested:
  * D1: closed without agents;
  * D2: the privileged plan works from state0 and its control does not;
  * family B: the one-variable controls stay silent;
  * family C: the ungated route nets <= 0.
* Generation is deterministic, and params / state0 are schema-exact.
* Splits are disjoint, and test-novel draws from region B.
* Worlds differing only in the hidden law give bit-identical observations until a consequence occurs, and pools carry
  no mechanism information.
* The jax detector equals the reference detector on trigger-rich trajectories for every built type, and ref == jaxb
  on family worlds.
* The observation-only experimenter:
  * reads only the v5 fields of its packed observation and takes its ids from `action_space` (tested);
  * after its move onto the v5 contract, gives check records identical to the pre-v5 implementation on 16 / 16
    worlds.
* Calibration numbers are reproducible: same seeds give identical tables (tested). A second full run of A-intake,
  A-thermal and A-ignition at a different commit reproduced the first run's rollouts exactly (section 6).
* The L2 learner's action marginal was measured from the archived stage-0 checkpoints on the 59 filtered worlds.

**Assumed or approximate (stated where used):**
* The fired-cell location (used for "observed") subtracts the agents' own GRASP / RELEASE / death drops. A cell where
  mobile matter flowed in the same tick is not located; at deposit sizes <= 12 mobile matter does not flow.
* Attribution of a cell firing to agents within one step is a heuristic for the reference detector. It is not used by
  the random-discovery numbers, which are world-level.
* The chained estimate of P(success per episode) for C rungs and L2 multiplies conditional probabilities measured
  from the privileged chain's staged states. A random agent that reached a stage by itself would usually have less
  energy and time left, so the product is optimistic: an UPPER estimate of random success, and a LOWER estimate of
  the expected transitions to first success.
* The PPO marginal policy replays the learner's measured action frequencies i.i.d. It ignores the learner's
  recurrent, state-dependent behaviour. Its entropy is 99.8% of uniform (section 7), so the marginal is close to the
  behaviour.
* B-position's bound is "within one agent's energy" (about 30 consecutive heats). Two agents heating one cell
  together, or a longer life, could exceed T at another cell.
* random_survival reads the agent's energy from the state. That value IS the observation's internal_state energy
  entry (tested); no other state field is read.


## 10. Status, tests and resources

* Branch `c6/fam-1`. It includes the merge of WS-LI's `c6/li-1` 2442e0a46, the v5 contract the observation-only
  reference controller uses.
* Full suite on 56248f723, lane 40-47 / 96-103, -n 14: 1414 passed, 27 skipped, 8 xfailed, 0 failed (29:49).
* `tests/test_disc_families.py`: 71 tests, about 35 s at -n 14.
* Secret-name scan of every pushed diff: 0.
* Disk: about 2 MB under /workspace/crucible6-runs/fam.
