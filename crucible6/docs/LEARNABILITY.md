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

Families D-F (built in R1; section 8): possible / reachable / control clean 32/32 (D) and 24/24 (E, F) per type;
artifacts functional under the D6-21 removal + placebo test in every admitted world; observed random rates of the
primary manifestation per world-episode (uniform policy): D-hearth 2.6e-5, D-vessel 2.3e-2, E-catmix 1.9e-4,
E-heatmix 4.1e-3, E-ignheat 0 (chained upper estimate 1.2e-4), F-chain3 2.7e-3; F-hearth and F-vessel (round 2,
embodied route pre-empted, K = 10) 0 observed in about 1.5e4 world-episodes (chained upper estimates 2.2e-4 /
7e-3; section 8.3.1).
No primary manifestation of D-F occurs with agents that only WAIT or sit by the matter (section 8.5); Family A
thermal / ignition laws do (a known chance pathway, section 9).

Family A v2 (R1 round 3, section 6.4; A v1 above is unchanged): thermal / ignition thresholds drawn in the measured
window [sitter peak + 4, one-agent active peak - 4]; possible / reachable 32/32; observable 28-29/32 (one life 17-19);
no passive manifestation (WAIT-only and sitter 0/32, A v1 sitter 15/16); random q per world-episode 2.3-2.5e-3
(uniform; A v1 0.13-0.20); threshold shift not distinguished 0-2 (thermal) / 0-4 (ignition) units.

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
| `gen/disc/family_d.py` | Family D, functional artifacts: D-hearth (v1), D-vessel (v2); construction checkpoint and D6-21 functional check of the privileged artifact |
| `gen/disc/family_e.py` | Family E, compositional mechanisms: catmix, heatmix, ignheat; matched variants c1 / c2 / a1 / a2 |
| `gen/disc/family_f.py` | Family F, endogenous opportunities: chain3, hearth, vessel; opportunity graphs |
| `gen/disc/chains.py` | closure-chain enumeration over Family A step types, privileged chain plans, step-skipping controls, `trace_opportunities` |
| `gen/disc/functional.py` | the D6-21 functional verdict for artifacts (`verify`): `placed` / `unbond` test removals, matched loose-matter placebos, null removal, exact invariants (reuses `artifacts.probe.run_branches`) |
| `gen/disc/calib_def.py` | calibration of families D-F (checks, alternatives, random events, staged chains) |
| `experiments/discovery/families/calibrate_def.py`, `tables_def.py` | D-F calibration driver and tables; compact results in `results/` |
| `tests/test_disc_families_def.py`, `tests/test_disc_families_def_ef.py` | families D, E, F |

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


### 6.4 Family A v2 (R1 round 3; lead ruling: a NEW versioned family, A v1 byte-unchanged)

**Why.** In A v1, an agent that only stands on or next to the deposit of a thermal or ignition law triggers it:
- with a sitter, in 15 / 16 worlds of each type;
- with WAIT-only, in 2-3 / 16.

The cause is that action costs and basal upkeep heat the agent's own cell (section 8.5). A v1's thresholds in
[16, 40] lie below the sitter's heat (median 45-48).

**What A v2 is** (`gen/disc/family_a2.py`; family ids `A2-thermal`, `A2-ignition`, `A2-intake`, `A2-mixing`,
`A2-catalysis`, `A2-mixed`).
* A2-thermal and A2-ignition keep A v1's laws, roles, deposits and plan shape. Only the threshold differs: it is drawn
  per world, uniformly, in the MEASURED window [max(sitter peak + 4, -delta_e), one-agent active peak - 4].
  * Both peaks are measured with privileged probes on the world's own X deposits, with every law made inert
    (`idle.heat_peaks`).
  * The drawing rule, both peaks and the bounds are recorded in `record["hidden_parameters"]["window"]`.
  * A world with an empty window is rejected.
  * Admission adds D4: the law must not manifest under WAIT-only or under any sitter.
  * The privileged plan, and the observation-only heat protocol (`record["protocol_params"]`), may heat up to 40
    times; A v1 allows 24 and 12. T can now lie near the one-agent peak.
* The intake, mixing and catalysis types have no heat threshold. They are A v1's generators re-exported unchanged
  under the new names (tested equal to A v1 for the same seed). `A2-mixed` draws the type per world.
* A v2 has its own seed space: the family name is part of the seed hash, and disjointness from A v1 is tested for
  every type and split. The signature has no threshold band.
* A v1 is untouched. Its generator outputs (seed used, world hash, record hash) for fixed seeds of every type and
  of both regions equal those of the original base 4ae05cd9c (`tests/test_disc_families_a2.py`).

**Results** (run `calib-a2/r1`, started at the clean commit 3ff96148d, completed for all five types; section 6.1's
calibration, `discovery.calibration.calibrate_family`; 32 development
worlds per type; 2e7 transitions per policy; compact records `results/A2-*.json`).

| type | version | threshold | possible / reachable / control clean | observable relaxed / one life / type-blind | false pos. | roles identified / threshold shift not distinguished | idle: WAIT-only / sitter triggers | random q per world-episode, uniform / random_survival | transitions per event (uniform) | privileged plan: median actions / energy |
|---|---|---|---|---|---|---|---|---|---|---|
| thermal | v1 | [16, 40] | 32/32 / 32/32 / 32/32 | 31/32 / 28/32 / 31/32 | 0/32 | 31/31 / [0, 1, 2, 4] | 2/16 / 15/16 | 0.13 / 0.14 | 2.0e+03 | 10.0 / 67.0 |
| thermal | v2 | window (below) | 32/32 / 32/32 / 32/32 | 28/32 / 19/32 / 28/32 | 0/32 | 28/28 / [0, 1, 2] | 0/32 / 0/32 | 2.3e-03 / 3.1e-03 | 1.2e+05 | 21.5 / 173.0 |
| ignition | v1 | [16, 40] | 32/32 / 32/32 / 32/32 | 32/32 / 31/32 / 32/32 | 0/32 | 32/32 / [0, 1, 2, 4] | 3/16 / 15/16 | 0.20 / 0.20 | 1.3e+03 | 8.0 / 63.0 |
| ignition | v2 | window (below) | 32/32 / 32/32 / 32/32 | 29/32 / 17/32 / 24/32 | 0/32 | 29/29 / [0, 1, 2, 4] | 0/32 / 0/32 | 2.5e-03 / 2.9e-03 | 1.1e+05 | 20.0 / 170.0 |
| intake | v1 | - | 32/32 / 32/32 / 32/32 | 32/32 / 32/32 / 32/32 | 0/32 | 32/32 / - | - | 0.05 / 0.06 | 5.6e+03 | 6.0 / -30.5 |
| intake | v2 | - | 32/32 / 32/32 / 32/32 | 32/32 / 32/32 / 32/32 | 0/32 | 32/32 / - | 0/32 / 0/32 | 0.03 / 0.05 | 8.3e+03 | 6.0 / -18.5 |
| mixing | v1 | - | 32/32 / 32/32 / 32/32 | 32/32 / 32/32 / 32/32 | 0/32 | 32/32 / - | - | 4.2e-03 / 5.5e-03 | 6.3e+04 | 13.0 / 35.0 |
| mixing | v2 | - | 32/32 / 32/32 / 32/32 | 32/32 / 30/32 / 32/32 | 0/32 | 32/32 / - | 0/32 / 0/32 | 3.9e-03 / 4.8e-03 | 6.8e+04 | 12.0 / 32.0 |
| catalysis | v1 | - | 32/32 / 32/32 / 32/32 | 30/32 / 29/32 / 30/32 | 0/32 | 30/30 / - | - | 4.6e-03 / 5.8e-03 | 5.8e+04 | 11.5 / 29.0 |
| catalysis | v2 | - | 32/32 / 32/32 / 32/32 | 31/32 / 29/32 / 31/32 | 0/32 | 31/31 / - | 0/32 / 0/32 | 6.6e-03 / 8.6e-03 | 4.0e+04 | 10.5 / 26.5 |

| type | worlds | sitter peak: median [range] | one-agent active peak: median [range] | window width: median [min, max] | T: median [range] | threshold shift not distinguished (worlds per value) | worlds whose undistinguished shift < half the window width |
|---|---|---|---|---|---|---|---|
| A2-thermal | 32 | 45.5 [35, 63] | 66.5 [48, 122] | 12.5 [0, 52] | 51.0 [43, 91] | {0: 13, 1: 13, 2: 2} | 28/28 |
| A2-ignition | 32 | 44.5 [38, 63] | 63.5 [51, 88] | 10.0 [0, 26] | 53.5 [42, 74] | {0: 8, 1: 16, 2: 4, 4: 1} | 27/29 |

| type | policy | P(faces X | start) (observed) | P(trigger | faced, privileged staged state) | chained q (OPTIMISTIC) | direct q (OBSERVED, 2e7 transitions) |
|---|---|---|---|---|---|
| A2-thermal | uniform | 0.30 | 3.8e-03 | 1.1e-03 | 2.3e-03 [1.9e-03, 2.6e-03] |
| A2-thermal | random_survival | 0.28 | 8.1e-03 | 2.3e-03 | 3.1e-03 [2.7e-03, 3.5e-03] |
| A2-ignition | uniform | 0.34 | 5.7e-03 | 1.9e-03 | 2.5e-03 [2.2e-03, 2.9e-03] |
| A2-ignition | random_survival | 0.32 | 5.3e-03 | 1.7e-03 | 2.9e-03 [2.5e-03, 3.3e-03] |

**Reading (development data).**
* **Passive path removed.** The idle check gives 0 / 32 for A2-thermal and A2-ignition, both WAIT-only and sitter
  (A v1: sitter 15 / 16 for each type). Feasibility is unchanged: possible, reachable and control clean are 32 / 32.
  The privileged plan now costs about 170 energy (median 20-22 actions), against 63-67 in A v1, because the
  threshold lies near what one agent's heating reaches.
* **Harder to find by chance, as intended.** Uniform random play triggers the law in 2.3-2.5e-3 of world-episodes
  (about 1.1-1.2e5 transitions per event); A v1 needed about 2e3 (13-20% of world-episodes). The staged estimate
  P(faces X | start) x P(trigger | faced) is 1.1-2.3e-3, close to the observed rate. It is not an upper bound here:
  a random episode faces the deposit many times, and the chain counts one chance.
* **Observability with the reference experimenter** (heat budget 40): 28-29 / 32 worlds with relaxed resources,
  17-19 / 32 in one life (A v1: 31-32 and 28-31). A heat-unaware experimenter must now spend most of one life's
  energy on the right deposit. No false positives.
* **Threshold identifiability at the minimum window width (the lead's question): identifiable.**
  * The roles are identified in every evaluated world (28 / 28 thermal, 29 / 29 ignition).
  * The largest threshold shift the heat protocol cannot distinguish is 0-2 units for thermal (13 / 13 / 2 worlds at
    0 / 1 / 2) and 0-4 for ignition (8 / 16 / 4 / 1 worlds at 0 / 1 / 2 / 4). That is finer than A v1's ±4, because
    heat flows saturate near the one-agent plateau, so each APPLY_HEAT raises the cell by only a few units there.
  * In the narrowest windows the shift is still small:
    * width 0 (one world of each type: T is then fixed): shift 0;
    * thermal widths 5 / 5 / 5 / 7: shifts 1 / 0 / 0 / 0;
    * ignition width 1: shift 1; widths 4 / 4 / 4: shifts 0 / 2 / 1.
  * The undistinguished shift never exceeds the window width. It is below half the width in 28 / 28 thermal and
    27 / 29 ignition worlds. The two exceptions are the ignition worlds of width 1 (shift 1) and width 4 (shift 2),
    where it equals the width or half of it.
  * The window is narrow (median width 12.5 thermal, 10 ignition; 7 thermal and 11 ignition worlds narrower than 8),
    but it does not make the threshold unidentifiable at the protocol's resolution.
* **The three re-exported types** (intake, mixing, catalysis) are A v1's generators on A v2's seed space, so their
  worlds are different samples. Feasibility and observability match A v1. Their random rates differ by up to about
  x1.5 (intake 0.03 against 0.05, catalysis 6.6e-3 against 4.6e-3 under uniform play), which is world-to-world
  variation across the two seed samples, not a generator change (tested: the same seed gives the same world as A v1).
  None of them manifests passively (0 / 32).


## 7. L2 case study (Part I section 12)

In progress (section 7 is filled when the L2 runs finish).

## 8. Families D-F (built in R1 on `c6/fam-2`; DEVELOPMENT DATA)

Governing text: RECOVERY_DIRECTIVE sections 8-10 (section 10 is an evaluator-side horizon, never a curriculum),
DISCOVERY_DIRECTIVE Part I. Every type is a SELECTION over existing primitives. No new primitive was added: `ref`,
`jaxb` and `gen/*.py` are unchanged (so `env.pool.generator_source_hash` is unchanged); ref == jaxb is tested on
D-F worlds, including the v2 worlds with bonds and an L15 law condition. Learners never receive a family, type,
record, plan, verdict or opportunity graph (tested: hidden parameters do not reach observations; pools carry seeds
only).

### 8.0 Physics audit: which functional properties the existing physics supports

| functional property | supported? | why (the existing rule) | built as |
|---|---|---|---|
| controlled reactions | yes | a cell reaction runs where an arrangement brings its reactants, catalyst and heat | D-vessel, every E/F chain |
| controlled heat, coupled energy conversion | yes | a lit fuel bed adds delta_e per tick (32-110 here); an agent's APPLY_HEAT adds at most heat_units = 8 per agent per tick, and heat leaves a cell at about heat/16 per edge, so a bed reaches temperatures plain heating does not | D-hearth (= E-ignheat, F-hearth) |
| construction-gated reactions (a structure creates the conditions for a reaction) | yes (v2) | an L15 condition may read the cell's bond degree; bonds exist only where an agent ATTACHed (the generator never places structures) | D-vessel, F-vessel |
| conduction of heat | weak | a species adds at most 3 x 4 = 12 to a cell's conductance (floor 8, cap 16); edge conductance is the minimum of the two cells: at most x2 | not built |
| conduction of signals | v2, E5g-limited | excitation runs along bonds, but a wire cell needs heat >= ex_energy + 1 to fire; in sunless worlds cells are cold, in sunny worlds ambient heat exceeds activations (D6-19 F-2) | not built (see E5g) |
| containment | v2, weak | bonded cells are walls for MOBILE matter, but mobile matter flows only between cells that differ by >= 16-32 units (flow = d x mobility >> 5): irrelevant at deposit scale (<= 8 units) | not built |
| storage | v2, weak | DETACH returns the stored bond energy to the agent (L2): a lossy energy store (each round trip loses 2) | not built |
| transport | v2 | PUSH moves a loose cell or a bonded component of <= 8 cells | not built |
| insulation | NO | matter only ADDS conductance (g = terrain + sum species_cond x min(m, 3)); nothing an agent can build lowers it, and ROCK (conductance 1) cannot be made. Heat-retaining sites exist only as terrain (B-position uses them). A new primitive would be needed (for example a signed species conductance, or a bond that lowers edge conductance); none was added (no family needs it yet, and it would change `ref`/`jaxb` hashes) | not built |

Two facts of the existing chemistry shape what "useful" can mean, and are stated rather than hidden:
* Agent REACT ignores activation and conditions, so every reaction a cell can run, an agent carrying its reactants
  can run too (paying an endothermic reaction from its own energy). Arrangements therefore add autonomy (the cell
  keeps converting while the agent does other things), rate, reuse and access to temperatures, never a reaction
  that is impossible by REACT.
* Every exothermic reaction is directly edible by REACT, so no arrangement creates net chemical energy beyond what
  eating its fuel gives. Family D's useful consequences are physical (matter transformed in the world, autonomous
  and persistent), measured as the target reaction's firings; they are not an energy reward.

### 8.1 Family D: functional artifacts

| type | profile | hidden laws (per world) | artifact the agent must construct | its function | removal test |
|---|---|---|---|---|---|
| D-hearth | v1 (22 actions) | law 0, bed fuel B: B -> ..., exothermic (delta_e >= 32), ignites at T_B in [16, 40]. Law 1, process: X -> P (delta_e >= -30) at T_X | carry B units into a cell holding X (a fuel bed) and light it (heat to T_B) | X converts in that cell: the bed takes it above T_X, which both agents together heating any X deposit with their initial energy never reach | `placed`: only the B units the agent put into the cell are removed (exact atom / energy booking); X stays |
| D-vessel | v2 (36 actions) | law 0: X -> P (delta_e >= 0, activation 0) with the L15 condition `bond degree of the cell >= k_b`, k_b in {1, 2} | carry glue G (an immobile species in no law whose drawn bond affinity lets two glued cells bond alone) into a cell holding X and into a neighbour; ATTACH k_b times | X converts only inside the bonded structure, and keeps converting any X brought there | `unbond` (contract 6.4); `placed` (the glue removed) reported |

**Threshold window of D-hearth (privileged probes, law 1 made inert).** `direct` = the highest heat that both agents
reach by walking to face an X deposit from two sides and applying heat every tick until their initial energy runs
out (the maximum over the X deposits). `bed` = the highest heat of the cell when the privileged plan places 8 B units
there and lights them. T_X is drawn in [direct + 6, bed - 6]; a world without such a window is rejected. B and X
deposits lie >= 3 cells apart, so lighting B where it lies never converts X (a no-artifact control).
NOT claimed: necessity under unlimited energy. Corner and rock-pocket cells retain heat (two or fewer conducting
edges) and two agents with relaxed energy reach about 190-240 there (development probe on five worlds), above many
T_X. An agent that first eats bed fuel to gain energy and then heats X placed in a pocket is an alternative,
non-artifact route; it is not excluded, and the random-play detector counts every firing of law 1.

**Selection, not a generator fix (E5g).** D-vessel admits only seeds whose drawn v2 laws offer an immobile glue that
bonds alone, plants it, and selects the L15 condition program `LT(CONST k_b - 1, READ bond)` (size 3, depth 2) from
the law-expression language. This addresses the scarcity of inert immobile structural material for this family; it
does not change the generic generator's E5g rate (still a lead item).

**Admission** (deterministic seed walk): (S) roles exist in the seed's candidates / drawn laws, in the split's region;
(L) deposits fit with the separations, at least 12 deposit cells (loose matter for K = 8 matched placebos);
(P) hearth: a non-empty threshold window; (D1) closed without agents for `horizon` ticks; (D2) the privileged
build-and-use plan succeeds from state0 for some slot, while its control (construction actions replaced by WAIT) and
the NO-ARTIFACT controls do not manifest (hearth: heating the X cell without a bed; lighting every bed-fuel deposit
where it lies. vessel: glue placed but never bonded; for k_b = 2 a single ATTACH); (D3) the privileged artifact is
FUNCTIONAL under the D6-21 test below; (D4, round 2) the primary manifestation does not occur with agents that only
WAIT or sit by the matter (section 8.5).

**Functional verification (`gen/disc/functional.py`, reusing `artifacts.probe.run_branches` unchanged).** At the
checkpoint right after construction, the world is forked: a factual branch and counterfactual branches run the same
open-loop actions (the plan's remaining actions, then WAIT) for 48 ticks on `ref`, with the exact invariants checked
every tick in every branch. Test removal: `placed` (hearth) or `unbond` (vessel). Placebos: K = 8 removals of the
same number of loose-matter cells nearest to the artifact (whole-cell excise, so each perturbs at least as much matter
and conductance as the test). FUNCTIONAL iff |delta of the target reaction's firings| exceeds the largest placebo
delta + 2, with a clean null removal and exact invariants; `unavailable` (never a pass) with fewer than 8 placebos. A
negative control (the same test on loose matter that is not the artifact) is tested to come out not functional.

**Observation-only reference protocols** (`controllers.ObsExperimenter`, v5 fields only; type-informed, never told
species or thresholds):
* `bed`: a fuel test (two carried units released into an empty cell and heated until the cell changes; the heat at
  which it changed is remembered), then for each fuel candidate one bed: carry 12 fuel units and two units of every
  other species seen, release them into an empty cell colder than half the observed ignition heat (fuel last), heat
  until it lights, watch 24 ticks; a DECREASE of any non-fuel species is the claim.
* `bond`: for each candidate glue k: carry 6 units of k and two of every other species, put 3 k into a cold empty
  cell f with everything else and 3 k into an empty neighbour g, stand where g is left / ahead / right of f, ATTACH up
  to 3 times (an ATTACH that never succeeds marks k as not gluing), watch f; a DECREASE of a non-glue species is the
  claim.
A claim counts only if the evaluator saw a law of the world manifest in that experiment's window (multi-law worlds:
any law's cell firing); others are false positives.

**Identifiability.** The protocol's learner-visible stream in the true world against alternative-hypothesis worlds:
hearth: another present species as B or as X; T_X + {-32, -16, -8, 8, 16, 32}; T_B +- {4, 8}. vessel: another
species as X; k_b' in {1, 2, 3}; the glue's drawn affinity moved to another species.

**Random discoverability** (null references; batched jaxb; one transition = one alive agent acting one tick): per
world-episode first occurrence of stage events (hearth: bed fuel carried, a cell holding both B and X, the bed lit in
such a cell; vessel: glue carried, any bond, X in a bonded cell, X in a cell with bond degree >= k_b) and of the
primary manifestation (law 1 / law 0 fires), from state0 (OBSERVED rates). Separately, conditional rates from the
privileged plan's staged states (kit carried, artifact built, bed lit) multiplied into an OPTIMISTIC chained estimate
(the staged states carry the privileged agent's position, energy and time). The two are never mixed; the best
estimate uses the observed rate whenever events occurred.

**Results** (run `calib-def/DEF-r2` at d550df7c7; compact records `results/D-*.json`).

| type | worlds | possible | reachable | control clean | no-artifact controls clean | functional (D6-21) | test delta median / max placebo | observable (obs-only, relaxed) | in one life | false pos. | roles identified | all alternatives distinguished | threshold shift not distinguished | privileged build-and-use: median actions [range] / energy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D-hearth | 32 | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 | 5.0 / 0 | 22/32 | 1/32 | 0/32 | 22/22 | 3/22 | [0, 8, 16, 32] | 44.0 [28, 62] / 144.0 |
| D-vessel | 32 | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 | 5.5 / 0 | 32/32 | 21/32 | 0/32 | 8/32 | 8/32 | [0] | 25.0 [16, 47] / 66.5 |

| type | policy | world-episodes | stage events (q per world-episode) | processed: q [95% CI] (OBSERVED) | transitions to first (observed) | chained q (OPTIMISTIC staged) | P(N=1e5) | P(N=1e6) | P(N=1e7) |
|---|---|---|---|---|---|---|---|---|---|
| D-hearth | uniform | 75795 | bed_built 2.0e-04 [1.1e-04, 3.3e-04], bed_lit 4.0e-05 [8.2e-06, 1.2e-04] | 2.6e-05 [3.2e-06, 9.5e-05] | 1.0e+07 | 1.1e-04 | 9.8e-03 | 0.09 | 0.63 |
| D-hearth | random_survival | 72279 | bed_built 1.9e-04 [1.1e-04, 3.2e-04], bed_lit 9.7e-05 [3.9e-05, 2.0e-04] | 6.9e-05 [2.2e-05, 1.6e-04] | 4.0e+06 | 1.4e-04 | 0.02 | 0.22 | 0.92 |
| D-vessel | uniform | 38329 | bond_any 0.06 [0.06, 0.06], x_bonded 0.03 [0.03, 0.03], x_bonded_kb 0.02 [0.02, 0.02] | 0.02 [0.02, 0.02] | 1.2e+04 | 8.9e-04 | 1.00 | 1.00 | 1.00 |
| D-vessel | random_survival | 35835 | bond_any 0.05 [0.05, 0.05], x_bonded 0.02 [0.02, 0.02], x_bonded_kb 0.02 [0.02, 0.02] | 0.02 [0.02, 0.02] | 1.4e+04 | 6.7e-04 | 1.00 | 1.00 | 1.00 |

**Reading (development data).**
* The world supports both functional artifacts in every admitted world: 64 / 64 privileged artifacts pass the
  D6-21 test (no placebo changed the target reaction at all: max placebo delta 0; test deltas 4-8 firings of the
  target over 48 ticks), with clean null removals and exact invariants in every branch. Every construction control
  and every no-artifact control stayed silent. These are FEASIBILITY REFERENCES (privileged controller).
* D-hearth is a HARD world: from state0 a uniform-random agent pair processes X about once per 3.8e4 world-episodes
  (2 events, about 1e7 transitions to the first event), random_survival about once per 1.4e4 (5 events, 4e6); the
  optimistic staged chain gives 1.1-1.4e-4 per world-episode, 2-4 x the observed rate, as expected of an upper
  estimate. Random agents do build co-located beds (2e-4 per world-episode) and occasionally light them. The
  observation-only reference finds the function in 22 / 32 worlds with relaxed resources but in only 1 / 32 in one
  life (300 energy): the fuel tests and a 12-unit bed are energetically expensive for an agent that does not know
  which species burn.
* D-vessel is an EASY construction world: random play processes X in about 2% of world-episodes (1.2-1.4e4
  transitions to the first event), because bonds form wherever two adjacent cells hold enough bondable matter and
  random ATTACHes (3 of 36 action ids) facing an X deposit next to other matter often succeed without carrying
  glue. The observation-only reference finds the function in 32 / 32 worlds (21 / 32 in one life).
* Identifiability is coarse with these one-cell kit protocols: the hearth's roles are always separated (22 / 22)
  but its process threshold is not (a lit bed overshoots T_X by up to 32); the vessel's roles are separated in only
  8 / 32 worlds (the kit puts every species into the bonded cell, so another species as X or as glue often gives the
  same stream), while its bond-degree requirement k_b is always separated.
* **Round 2 (lead ruling (d)): why, and an improvement.** By kind of alternative (round 1): X as another species 64 / 64
  distinguished, k_b 64 / 64, glue as another species only 24 / 64. The kit puts two units of every species into the
  bonded cell, so swapping the glue's drawn affinity with another species leaves that cell's summed affinity, and
  hence every ATTACH outcome, unchanged whenever both species are in it (sat(m) = min(m, 3) is the same for both).
  Adding glue tests after the construction experiment (two neighbouring cells holding only k, ATTACHed at one and then
  three units per cell) separates the glue alternatives in 44 / 64 and identifies all roles in 15 / 32 worlds
  (`results/D-vessel_identifiability_v2.json`). The remaining 20 swaps are between species with the same bonding class
  at one and at three units (both bond alone, or neither does): no ATTACH experiment at these loads distinguishes them.
  They are identifiable only through the exact affinity values, which need loads below one unit per cell (impossible)
  or mixed-species cells.
* The two types bracket the difficulty range: D-vessel is reachable by undirected play within about 1e4
  transitions, D-hearth needs about 1e7 (uniform) and is the type where directed construction matters.


### 8.2 Family E: compositional mechanisms

| composite | law 0 (component 1) | law 1 (component 2) | composite outcome |
|---|---|---|---|
| E-catmix | catalysis X -> I (+...) with catalyst C | mixing I + Y -> P | P made from X (law 1 fires on law 0's product) |
| E-heatmix | thermal X -> I (+...) at T in [16, 40] | mixing I + Y -> P | as above |
| E-ignheat | ignition: bed fuel B burns (the D-hearth bed) | thermal X -> P at T_X above plain heating | X processed in a lit fuel bed (the D-hearth world) |

The intermediate I is held by no deposit and made by no other law; chains come from an exhaustive enumeration over the
seed's candidates (`chains.enumerate_chains`).

**Matched variant worlds.** `E-<type>/<variant>` uses the base family's seeds and the same seed walk, and a seed is
admitted only when the composite and every variant admit, so the variants of one requested seed have the same species,
compositions, terrain, agents and deposits (tested):

| variant | laws | what it is for |
|---|---|---|
| composite | both | the composite capability |
| c1 | law 0 alone | component 1, discoverable alone (= the ablation without law 1) |
| c2 | law 1 alone, made discoverable alone | component 2: chains get deposits of I; ignheat gets law 1's threshold lowered into [16, 40] (the same reaction, reachable by plain heating) |
| a1 | law 1 alone, nothing added | ablation: the composite outcome is impossible (the composite plan never manifests: checked) |
| a2 | law 0 alone | ablation without law 1 (identical world to c1; named for completeness) |

Neither component world provides the combined solution: c1 has no law 1; c2 has no law 0, so there is no route from X.

**Transfer protocol (for WS-EXP; not run here).** Learners pre-trained on c1 and c2 pools (train split) against
learners from scratch, at matched transitions, then evaluated on composite pools of held-out seeds (val / test-same);
the gain is the reduction in transitions to the composite outcome; a1 / a2 pools confirm that the composite outcome
depends on each law. The observation-only reference gives a feasibility-level analogue: the same experimenter,
type-blind (every protocol) against component-informed (told only the components' protocol kinds, the prior-knowledge
analogue), on the composite worlds.

**Results** (run `calib-def/DEF-r3` at c4e12d4c6; `results/E-*.json`; variant rates are per world-episode in each variant's own pool; in a variant world its single law is `law0`).

| composite | worlds | possible | reachable | control / step-skip controls clean | c1 reachable / observable | c2 reachable / observable | a1 closed | composite observable: type-blind / component-informed | obs-only ticks to the composite (median): type-blind / informed | false pos. |
|---|---|---|---|---|---|---|---|---|---|---|
| E-catmix | 24 | 24/24 | 24/24 | 24/24 / 24/24 | 24/24 / 23/24 | 24/24 / 24/24 | 24/24 | 19/24 / 23/24 | 261.0 / 113.0 | 0/24 |
| E-heatmix | 24 | 24/24 | 24/24 | 24/24 / 24/24 | 24/24 / 24/24 | 24/24 / 24/24 | 24/24 | 24/24 / 24/24 | 175.0 / 91.0 | 0/24 |
| E-ignheat | 24 | 24/24 | 24/24 | 24/24 / 24/24 | 24/24 / 24/24 | 24/24 / 24/24 | 24/24 | 10/24 / 13/24 | 390.5 / 228.0 | 0/24 |

| composite | policy | composite pool: law 0 / law 1 (= the composite outcome) | c1 pool: law 0 | c2 pool: its law (= composite law 1) | a1 pool: its law | composite: chained q (OPTIMISTIC) | composite: transitions to first (best estimate, source) |
|---|---|---|---|---|---|---|---|
| E-catmix | uniform | 3.0e-03 [2.2e-03, 4.0e-03] / 1.9e-04 [4.0e-05, 5.6e-04] | 2.6e-03 [1.9e-03, 3.6e-03] | 4.5e-04 [1.8e-04, 9.3e-04] | 0 (<2.4e-04) | 1.1e-03 | 1.4e+06 (observed) |
| E-catmix | random_survival | 5.1e-03 [4.0e-03, 6.3e-03] / 0 (<2.4e-04) | 4.7e-03 [3.7e-03, 5.9e-03] | 5.2e-04 [2.3e-04, 1.0e-03] | 0 (<2.4e-04) | 1.9e-03 | 1.5e+05 (chained) |
| E-heatmix | uniform | 0.15 [0.14, 0.15] / 4.1e-03 [3.2e-03, 5.3e-03] | 0.13 [0.12, 0.13] | 1.1e-03 [6.8e-04, 1.8e-03] | 0 (<2.3e-04) | 0.05 | 6.4e+04 (observed) |
| E-heatmix | random_survival | 0.16 [0.15, 0.16] / 6.2e-03 [5.0e-03, 7.6e-03] | 0.13 [0.13, 0.14] | 1.8e-03 [1.2e-03, 2.6e-03] | 0 (<2.4e-04) | 0.06 | 4.4e+04 (observed) |
| E-ignheat | uniform | 0.13 [0.13, 0.14] / 0 (<2.4e-04) | 0.12 [0.11, 0.12] | 0.32 [0.31, 0.32] | 0 (<2.4e-04) | 1.2e-04 | 2.3e+06 (chained) |
| E-ignheat | random_survival | 0.14 [0.13, 0.14] / 0 (<2.5e-04) | 0.12 [0.11, 0.12] | 0.32 [0.31, 0.33] | 0 (<2.5e-04) | 5.9e-05 | 4.7e+06 (chained) |

**Reading (development data).**
* Every composite and every variant admitted as designed (24 / 24 per type): the composite is reachable from state0
  by the privileged plan, every step-skipping control is silent, each component is reachable alone in its own
  matched world (c1, c2) and observable there by the observation-only reference (23-24 / 24), and the ablation a1
  never manifests (24 / 24). These are FEASIBILITY REFERENCES.
* Prior knowledge of the components shortens the reference's discovery of the composite: the component-informed
  experimenter (told only the component protocol kinds) reaches the composite outcome in a median of 113 / 91 / 228
  ticks against 261 / 175 / 390 type-blind (catmix / heatmix / ignheat), and finds it in more worlds. This is a
  feasibility-level analogue of transfer by a scripted reference, NOT a learner result; the learner transfer
  experiment is the protocol above.
* Random null rates of the composite outcome per world-episode (OBSERVED, from state0): catmix about 2e-4 (uniform;
  0 events in random_survival, chained upper estimate 1.9e-3), heatmix 4-6e-3, ignheat 0 in about 1.5e4
  world-episodes per policy (chained upper estimate 0.6-1.2e-4, i.e. a few million transitions). The component rates
  in their own matched worlds: catmix c1 3-5e-3 / c2 5e-4; heatmix c1 0.13 (its thermal law is partly passive,
  section 8.5) / c2 1-2e-3; ignheat c1 0.12 (bed fuel ignites, partly passively) / c2 0.32 (the low-threshold
  thermal component: largely passive).
* The composites are therefore graded: heatmix is about as hard as its rarer component (the thermal intermediate
  appears almost for free, so the composite rate is set by bringing Y); catmix needs two rare co-locations in order
  (composite about 0.1 x its first component); ignheat needs a constructed hearth and is the hard end.
* Interpreting a learner's composite discovery needs these matched nulls: a composite outcome in heatmix is not, by
  itself, evidence that the thermal component was learned (it occurs passively).


### 8.3 Family F: endogenous discovery opportunities

| type | profile | opportunity graph (evaluator-side) | what opens what |
|---|---|---|---|
| F-chain3 | v1r3 (v1 layout, up to 3 laws) | law0 -> law1 -> law2 | three Family A laws (step types drawn per world from thermal / catalysis / mixing); law k needs law k-1's product, which no deposit holds: only DISCOVERIES OF HIDDEN LAWS open opportunities |
| F-hearth | v1k10r4 (K = 10, up to 4 laws; round 2) | law0 (bed fuel) -> hearth (INVENTION) -> law2 (process) -> law3 (I + Y -> P2 on law 2's product); law1 pre-empts law 2 for agent REACT (8.3.1) | an invention opens a law whose product opens a further law |
| F-vessel | v2k10r3 (K = 10, up to 3 laws; round 2) | vessel (INVENTION) -> law1 (construction-gated) -> law2 (I + Y -> P2); law0 pre-empts law 1 for agent REACT | as above, with a bonded structure |

The record's `opportunity_graph` distinguishes `law` nodes (existing hidden laws: discovering one is finding when it
manifests) from `invention` nodes (functional arrangements that exist only after construction; their function is
verified by the D6-21 test). Each node carries `accessible_at_start` and the physical preconditions under which it
becomes accessible (species present; for inventions, the co-location / bond predicate). `chains.trace_opportunities`
reads any trajectory and reports, per node, when it first became accessible and first manifested / was created, the
number of nodes accessible at the start and ever ("opened" = the expansion of the accessible set by the agent's own
changes), and whether manifestations respect the graph's edges. Admission: closed without agents; the privileged chain
reaches the deepest law from state0; its control and every step-skipping control (one earlier law's intervention, or
the invention, withheld) never reach it; inventions pass D6-21; D4 (8.5); and for the invention types, REACT on
carried X never applies the opened law (8.3.1).

**Results** (F-chain3: run `calib-def/DEF-r3` at c4e12d4c6; F-hearth and F-vessel: run `calib-def/DEF-r4` at d3a45fdf7, the round-2 worlds of 8.3.1, F-hearth's staged chain recomputed from its stored summaries with the corrected factor; `results/F-*.json`).

| type | worlds | possible | reachable | control / step-skip controls clean | invention functional (D6-21) | opportunity graph (privileged run): accessible at start / ever / opened (median) | edges respected | observable: type-blind / informed | in one life (informed) | false pos. |
|---|---|---|---|---|---|---|---|---|---|---|
| F-chain3 | 24 | 24/24 | 24/24 | 24/24 / 24/24 | n/a | 1.0 / 2.5 / 1.5 | 24/24 | 17/24 / 24/24 | 19/24 | 0/24 |
| F-hearth | 24 | 24/24 | 24/24 | 24/24 / 24/24 | 24/24 | 3.0 / 5.0 / 2.0 | 24/24 | 0/24 / 18/24 | 0/24 | 0/24 |
| F-vessel | 24 | 24/24 | 24/24 | 24/24 / 24/24 | 24/24 | 3.0 / 4.0 / 1.0 | 24/24 | 7/24 / 24/24 | 16/24 | 0/24 |

| type | policy | world-episodes | per node: q per world-episode (OBSERVED, from state0; lawN = cell firing or agent REACT, lawN_cell = cell firing only) | deepest law (primary) | chained q (OPTIMISTIC staged) | transitions to first (best estimate, source) |
|---|---|---|---|---|---|---|
| F-chain3 | uniform | 15425 | law0 0.04 [0.03, 0.04], law0_cell 0.03 [0.03, 0.04], law1 5.1e-03 [4.1e-03, 6.4e-03], law1_cell 4.5e-03 [3.5e-03, 5.7e-03], law2 2.9e-03 [2.1e-03, 3.8e-03], law2_cell 2.7e-03 [1.9e-03, 3.6e-03] | 2.7e-03 [1.9e-03, 3.6e-03] | 3.4e-03 | 1.0e+05 (observed) |
| F-chain3 | random_survival | 15300 | law0 0.04 [0.04, 0.04], law0_cell 0.03 [0.03, 0.04], law1 7.0e-03 [5.7e-03, 8.4e-03], law1_cell 6.5e-03 [5.3e-03, 7.9e-03], law2 4.4e-03 [3.5e-03, 5.6e-03], law2_cell 4.3e-03 [3.3e-03, 5.5e-03] | 4.3e-03 [3.3e-03, 5.5e-03] | 4.3e-03 | 6.4e+04 (observed) |
| F-hearth | uniform | 15110 | bed_built 1.3e-03 [7.6e-04, 2.0e-03], bed_lit 2.0e-04 [4.1e-05, 5.8e-04], law0 0.16 [0.16, 0.17], law0_cell 0.15 [0.14, 0.15], law1 0.09 [0.09, 0.10], law1_cell 0 (<2.4e-04), law2 1.3e-04 [1.6e-05, 4.8e-04], law2_cell 1.3e-04 [1.6e-05, 4.8e-04], law3 0 (<2.4e-04), law3_cell 0 (<2.4e-04) | 0 (<2.4e-04) | 2.2e-04 | 1.3e+06 (chained) |
| F-hearth | random_survival | 14489 | bed_built 1.3e-03 [7.9e-04, 2.0e-03], bed_lit 1.4e-04 [1.7e-05, 5.0e-04], law0 0.17 [0.16, 0.17], law0_cell 0.15 [0.14, 0.16], law1 0.11 [0.11, 0.12], law1_cell 0 (<2.5e-04), law2 0 (<2.5e-04), law2_cell 0 (<2.5e-04), law3 0 (<2.5e-04), law3_cell 0 (<2.5e-04) | 0 (<2.5e-04) | 2.6e-04 | 1.1e+06 (chained) |
| F-vessel | uniform | 15350 | x_bonded_kb 0.02 [0.02, 0.02], law0 0.04 [0.04, 0.04], law0_cell 0 (<2.4e-04), law1 0.02 [0.02, 0.02], law1_cell 0.02 [0.02, 0.02], law2 0 (<2.4e-04), law2_cell 0 (<2.4e-04) | 0 (<2.4e-04) | 7.2e-03 | 3.8e+04 (chained) |
| F-vessel | random_survival | 14864 | x_bonded_kb 0.02 [0.01, 0.02], law0 0.06 [0.05, 0.06], law0_cell 0 (<2.5e-04), law1 0.02 [0.01, 0.02], law1_cell 0.02 [0.01, 0.02], law2 0 (<2.5e-04), law2_cell 0 (<2.5e-04) | 0 (<2.5e-04) | 6.1e-03 | 4.6e+04 (chained) |

**Reading (development data).**
* All F worlds admitted as designed: the privileged chain reaches the deepest law from state0 (24 / 24 per type),
  every step-skipping control is silent (24 / 24), and the inventions pass the D6-21 test (24 / 24). The privileged
  runs respect the opportunity graph's edges in every world (after the fix below).
* **Defect found by the opportunity trace and fixed (F-hearth).** In the first F-hearth run (DEF-r3, superseded
  record kept outside the repository) the edges were respected in only 10 / 24 worlds: in 14 the intermediate I that
  the deepest law needs was also a PRODUCT OF THE BED FUEL, so lighting fuel anywhere opened the deepest law and the
  process never had to fire. The generator now takes I only from the process's own products (not the bed's); F-hearth
  was regenerated and recalibrated (rows above). This is the kind of error the evaluator-side trace exists to catch.
* **Round 1 open issue, fixed in round 2 (8.3.1).** In the round-1 invention worlds (K = 6) agent REACT made the
  opened law's product without the invention (process-law firings by REACT in 14-18% of F-hearth world-episodes).
  The round-2 worlds close that route; the rows above are the round-2 (DEF-r4) worlds.
* F-chain3's deepest law manifests under random play in 2.7e-3 (uniform) and 4.3e-3 (random_survival) of
  world-episodes (6-10e4 transitions to the first); the optimistic staged chain agrees (3.4-4.3e-3). The round-1
  F-vessel numbers (deepest law 4.5e-4 / 9.3e-4, mostly through REACT) are superseded by 8.3.1.
* The opportunity graph and ``trace_opportunities`` work as evaluator-side instruments: they report, per node, the
  first tick its preconditions were present and the first tick it manifested, and the expansion of the accessible
  set (median 1.5 nodes opened in chain3, 2 in hearth, by the privileged runs).


#### 8.3.1 Round 2: the embodied route closed (lead ruling (c))

Round 1 found that F-hearth's and F-vessel's opened law was reachable without the invention, because agent REACT
ignores activation and L15 conditions: random agents carried X, REACTed, and so made the product I with no hearth or
vessel (process-law firings by REACT in 14-18% of world-episodes; by the hearth route 1-2 events in about 1.5e4).

**Fix.** A second law of X, `X (c_X units) -> Z`, is listed BEFORE the opened law, as family C lists its fuel reaction
first (`family_d.preempting_law`). REACT chooses among applicable laws by the lowest index in v1 worlds, and by the
largest reactant total with ties broken by the lowest index in v2 worlds (L14). With the same reactant units and a
lower index, an agent's REACT on carried X therefore always applies this pre-empting law. Its delta_e is at least
min(delta_e of the opened law, 0), so it is applicable whenever the opened law would be. It is inert in cells, and its
products avoid I, Y and P2. The opened law's product therefore exists only where the invention runs that law in a
cell. Admission adds `family_d.embodied_closed`: an agent carrying c_X .. 2 c_X + 1 units of X and the carry cap, alone or
with one unit of every other species, at energy 1, its initial energy and the cap, never applies the opened law by
REACT (30 cases per world, all closed in every admitted world; tested).

**Profile.** With K = 6 species no seed offers a second decomposition of X together with the other roles (0 of 600
seeds measured; only 39 of 600 seeds have any species with two decompositions). The fixed types therefore use K = 10
(the chemistry budget of evalx's ood_chem worlds): `v1k10r4` for F-hearth (30 action ids, observation grid 21
channels) and `v2k10r3` for F-vessel (44 action ids, grid 29 channels); about 30% of seeds then offer the roles.
Learners trained on the K = 6 layout cannot run these worlds unchanged.

**Other D-F types (declared, not changed).** The same embodied route exists, by design, wherever a law can also be
REACTed:
* D-hearth, D-vessel and E-ignheat: X's product is obtainable by REACT. The artifact's function is the autonomous
  CELL conversion, and the outcome counts only cell firings.
* E-catmix and E-heatmix: an agent can make I by REACT, which is a manifestation of law 0, the component. The
  composite outcome counts only law 1's cell firing.
* F-chain3: every law may manifest by cell or by REACT. Each law's reactant still exists only after the previous law
  manifested, which is the intended endogenous opening.
Only F-hearth and F-vessel claim that the invention is NECESSARY for a law, so only they needed the fix.

**Before / after (random play, OBSERVED, per world-episode; development data).** In the "after" rows the opened law is
law 2 in F-hearth and law 1 in F-vessel. The pre-empting law takes index 1 in F-hearth and index 0 in F-vessel, so the
rows' law indices shift by one.

| type | version (run) | policy | world-episodes | opened law: episodes with any firing (q) | of which cell firings (the invention's route) | deepest law (primary): episodes (q) | invention built (bed co-located / X bonded to degree k_b) |
|---|---|---|---|---|---|---|---|
| F-hearth | before (DEF-r3, K = 6, no pre-emption) | uniform | 15306 | 2154 (0.14) | 2 (1.3e-04) | 57 (3.7e-03) | 4 (2.6e-04) |
| F-hearth | before (DEF-r3, K = 6, no pre-emption) | random_survival | 14667 | 2679 (0.18) | 1 (6.8e-05) | 93 (6.3e-03) | 5 (3.4e-04) |
| F-hearth | after (DEF-r4, K = 10, pre-empted) | uniform | 15110 | 2 (1.3e-04) | 2 (1.3e-04) | 0 (0) | 19 (1.3e-03) |
| F-hearth | after (DEF-r4, K = 10, pre-empted) | random_survival | 14489 | 0 (0) | 0 (0) | 0 (0) | 19 (1.3e-03) |
| F-vessel | before (DEF-r3, K = 6, no pre-emption) | uniform | 15446 | 1120 (0.07) | 227 (0.01) | 7 (4.5e-04) | 226 (0.01) |
| F-vessel | before (DEF-r3, K = 6, no pre-emption) | random_survival | 15009 | 1729 (0.12) | 175 (0.01) | 14 (9.3e-04) | 173 (0.01) |
| F-vessel | after (DEF-r4, K = 10, pre-empted) | uniform | 15350 | 315 (0.02) | 315 (0.02) | 0 (0) | 307 (0.02) |
| F-vessel | after (DEF-r4, K = 10, pre-empted) | random_survival | 14864 | 233 (0.02) | 233 (0.02) | 0 (0) | 233 (0.02) |

* The embodied route is closed. Before the fix, random play fired F-hearth's opened law in 14-18% of world-episodes,
  almost all by REACT (the hearth route: 1-2 episodes). After it, every firing of the opened law is a cell firing:
  2 episodes in about 1.5e4 (uniform), 0 (random_survival), and all of them through a lit bed. F-vessel: before,
  7-12% of episodes fired the vessel law, of which only 1-1.5% in a bonded cell; after, 1.6-2.1%, every one of them
  inside a bonded structure.
* The deepest law is now much harder to reach by chance. Before, 0.4-0.6% (F-hearth) and 0.05-0.09% (F-vessel) of
  world-episodes reached it, almost always through REACT. After, 0 in about 1.5e4 world-episodes per policy for both
  types (95% upper bound 2.5e-4). The optimistic staged chains are 2.2-2.6e-4 (F-hearth) and 6-7e-3 (F-vessel). For
  F-vessel the chain is far above the observed bound, because its last staged state has the privileged agent holding
  Y next to the working vessel. The best estimate of transitions to the first success comes from the chain (an upper
  estimate of the rate): about 1e6 for F-hearth and 4e4 for F-vessel. The observed 95% bound says random play needs more
  than about 1e6 transitions in both types.
* All admission and calibration checks pass for 24 / 24 worlds of each type: reachability, step-skipping controls,
  invention functional (D6-21), opportunity-graph edges respected, D4, and the REACT pre-emption check. The
  observation-only reference finds the deepest law in 18 / 24 (F-hearth) and 24 / 24 (F-vessel) worlds when told the
  component types, but in 0 / 24 and 7 / 24 type-blind (K = 10 gives the blind experimenter many more species to
  try). False positives: 0.

### 8.4 Implemented, feasible by reference, discovered by learners (RECOVERY_DIRECTIVE 10)

| affordance | implemented in the physics | feasible by a scripted reference (privileged / observation-only) | discovered by a learning agent |
|---|---|---|---|
| controlled heat (fuel bed, high-temperature processing) | yes | yes / yes (D-hearth, E-ignheat, F-hearth) | not measured (no learner run on D-F yet) |
| construction-gated reactions (bonded vessel) | yes (v2) | yes / yes (D-vessel, F-vessel) | not measured |
| composition of independently learnable mechanisms | yes | yes / yes (E) | not measured |
| endogenous opportunity chains (law and invention) | yes | yes / yes (F) | not measured |
| insulation | no | - | - |
| containment, storage, transport, signal conduction | partly (v2, at scales or conditions these families do not use) | not built here | - |

### 8.5 Passive chance pathways with agents present (lead request after WS-DX, c6/dx-2 4807578cc)

Every action cost and the basal upkeep are released as heat in the agent's OWN cell, so an agent that merely stands
on or next to a deposit heats it. D1 ("closed without agents") removes the agents and cannot see this.
`gen/disc/idle.py` measures it with the agents present, on the first 16 development worlds of each family / type
(`experiments/discovery/families/idle_def.py`, `results/idle_paths.json`, at 747ae5385): WAIT-only = every agent
WAITs from state0 for the horizon; sitter = one agent walks to a cell holding a reactant or catalyst of a hidden law
(up to 6 cells, nearest first) and WAITs ON it (when passable) or facing it from a neighbour until the horizon, the
other WAITs; every (slot, cell, mode) is tried and a law counts if it fired in any of them. Families A-C are measured
for the record only: their generators and pools are unchanged (Phase 2 runs on them).

| family / type | laws (first world) | WAIT-only: primary / per law | sitter on or next to the law's matter: primary / per law | sitter: median of the highest heat reached |
|---|---|---|---|---|
| A-ignition | ignition | 3/16 / [3/16] | 15/16 / [15/16] | 122.0 |
| A-thermal | thermal | 2/16 / [2/16] | 15/16 / [15/16] | 41.5 |
| B-mixheat | mixheat | 0/16 / [0/16] | 0/16 / [0/16] | 48.5 |
| C-heat | fuel_reaction, gated_cell_reaction | 0/16 / [0/16, 0/16] | 0/16 / [0/16, 15/16] | 40.0 |
| D-hearth | bed_fuel, high_temperature_process | 0/16 / [0/16, 0/16] | 0/16 / [15/16, 0/16] | 159.5 |
| D-vessel | construction_gated | 0/16 / [0/16] | 0/16 / [0/16] | 50.5 |
| E-catmix | catalysis, mixing | 0/16 / [0/16, 0/16] | 0/16 / [0/16, 0/16] | 50.0 |
| E-heatmix | thermal, mixing | 0/16 / [3/16, 0/16] | 0/16 / [16/16, 0/16] | 47.5 |
| E-ignheat | bed_fuel, high_temperature_process | 0/16 / [1/16, 0/16] | 0/16 / [14/16, 0/16] | 160.0 |
| F-chain3 | mixing, mixing, mixing | 0/16 / [1/16, 0/16, 0/16] | 0/16 / [4/16, 0/16, 0/16] | 49.5 |
| F-hearth | bed_fuel, embodied_preemption, high_temperature_process, law_on_the_process_product | 0/16 / [1/16, 0/16, 0/16, 0/16] | 0/16 / [14/16, 0/16, 0/16, 0/16] | 153.5 |
| F-vessel | embodied_preemption, construction_gated, law_on_the_vessel_product | 0/16 / [0/16, 0/16, 0/16] | 0/16 / [0/16, 0/16, 0/16] | 48.5 |

**Reading.**
* A sitter's own cell (and so the deposit it stands on) settles at about 40-50 heat units; thermal and ignition
  laws with thresholds below that manifest without any deliberate heating. In Families A this happens in 15 / 16
  A-thermal and 15 / 16 A-ignition worlds with a sitter, and in 2 / 16 and 3 / 16 with WAIT-only (WS-DX measured
  1 / 16 and 2 / 16; same mechanism). C-heat's gated fuel-making reaction fires under a sitter in 15 / 16 worlds,
  but its useful effect (credited intake) needs REACT and never occurs passively.
* In families D-F the PRIMARY manifestation (the artifact's function, the composite outcome, the deepest law) never
  occurred passively: 0 / 16 for every type, WAIT-only and sitter. Their COMPONENT heat laws do (bed fuel ignites
  under a sitter in 14-15 / 16 hearth worlds; E-heatmix's thermal component 16 / 16; F-chain3's first law 4 / 16),
  exactly as in Family A. The hearth's process threshold lies above what two agents ACTIVELY heating reach, and a
  sitter on a burning bed-fuel deposit never brings X there (bed fuel and X deposits are >= 3 cells apart).
* Consequence for verification: a learner's "discovery" of a heat-triggered component law must be compared with this
  passive null (an agent that only stands still), not only with random play. Admission of D-F worlds is unchanged;
  a predicate "the primary manifestation does not occur under WAIT-only or any sitter" would currently reject no
  measured world (adopted as D4 in round 2, below).

**Round 2: admission predicate D4 adopted (lead ruling (a)).** Every D-F generator now admits a world only if its
PRIMARY manifestation (the artifact's function, the composite outcome, the deepest law) does not occur under WAIT-only
or under any sitter (`idle.passive_check`, the same episodes as the table above, up to 6 target cells). The result is
recorded per world (`record["passive_check"]`). Regenerating every calibrated pool with D4 enabled reproduced every
world exactly (seed used, params and state0 hashes): D-hearth 32 / 32; D-vessel 32 / 32; E-catmix 24 / 24; E-heatmix 24 / 24; E-ignheat 24 / 24; F-chain3 24 / 24 (`results/d4_verification.json`). D4 rejected
none of them, so the calibrated D, E and F-chain3 pools remain valid as calibrated. F-hearth and F-vessel were
regenerated in round 2 for the embodied-route fix, with D4 enabled; their idle-path rates are in the table above.

**Round 2: Family A threshold window (lead ruling (b); measurement only, no generator or pool change).** Per
development world, with every law made inert, three heights are compared on the law's deposit cells:
* `sitter`: the highest heat a sitter reaches (every slot, deposit cell, and both modes, on the cell and next to it);
* `active_one`: the highest heat one agent reaches by facing a deposit and applying heat every tick until its
  initial energy runs out;
* `active_two`: the same with both agents.
A threshold window [sitter + 4, active - 4] would make the law unreachable passively but reachable by deliberate
heating (`round2_checks.py --window`, `results/A_threshold_window.json`).

| type | worlds | sitter peak: median [range] | one agent, active: median [range] | two agents, active: median | window [sitter + 4, one agent - 4] non-empty | its width: median (min) | current T above the sitter peak |
|---|---|---|---|---|---|---|---|
| A-thermal | 32 | 45 [36, 63] | 67.5 [51, 124] | 115.5 | 32 / 32 | 15.5 (3) | 1 / 32 |
| A-ignition | 32 | 48 [38, 63] | 66 [52, 123] | 117 | 32 / 32 | 13.5 (3) | 2 / 32 |

**Reading.** A non-empty window exists in every measured world, but it is narrow: a median width of 13-16 heat units,
3 at the narrowest. It also moves the threshold well above the current [16, 40]: a per-world draw would start at about
40-67. Today the threshold lies above the sitter peak in only 1 / 32 and 2 / 32 worlds; in all the others a
sitter that idles on the deposit for the episode triggers the law. The windows come from one-life probes (initial energy
300, horizon 256, one agent heating one deposit cell). A learner that eats fuel first, or uses two agents, reaches far
higher (the two-agent median is about 116), so "A v2" thresholds drawn in the window would be reachable by deliberate
heating and not by sitting, within one life. This is a measurement for the lead's decision; no generator or pool was
changed.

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

**Verified for families D-F (R1, `c6/fam-2`, development data):**
* Every admitted D-F world satisfies its admission predicates (tested on development worlds of every type): closed
  without agents; the privileged build-and-use plan succeeds from state0; the construction control and every
  no-artifact / step-skipping control never manifest; E ablation a1 never manifests; the D (and F invention)
  artifact is functional under the D6-21 test, recomputed identically from the record.
* The D6-21 machinery: the null removal never diverges; every branch keeps the energy and atom invariants exactly;
  the `placed` removal books the removed atoms and chemical energy exactly (tested); a non-artifact footprint is not
  functional (tested negative control).
* E variants are matched (same seed walk; identical species, terrain, agents; c1 and the composite give identical
  observations until law 1 manifests: tested).
* F opportunity traces of the privileged runs respect the graph's edges and open at least one node (tested).
* ref == jaxb bit for bit on D-hearth, D-vessel (v2: bonds, L15 condition), F-chain3 (3 laws), F-vessel and
  E-catmix trajectories; the jax detector equals the reference detector there, including cells where two laws fire
  in the same tick (the fired-cell rule now sums co-firing reactions; families A-C unchanged: their tests pass).
* Hidden parameters (T_X, k_b) do not reach observations before their consequence (tested).
* D-hearth calibration reproduced exactly across two runs at different commits (20167be6f, d550df7c7): checks,
  direct rates and staged rates.

**Verified in R1 round 2 (development data):**
* F-hearth / F-vessel: an agent's REACT on carried X never applies the opened law. This was checked at admission in
  every world (30 carry / energy cases) and tested directly. Under random play every firing of the opened law was a
  cell firing (8.3.1).
* D4: regenerating the calibrated D, E and F-chain3 pools with D4 enabled reproduced every world exactly
  (`results/d4_verification.json`); all round-2 F worlds were admitted with D4.
* Family A threshold window: measured on 32 + 32 development worlds (8.5); no generator or pool changed.
* D-vessel identifiability: glue tests separate 44 / 64 glue alternatives (24 / 64 before); the remaining swaps are
  between species of the same bonding class (8.1).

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

* (D-F) D-hearth's threshold window is relative to plain heating of the X deposits by both agents with their
  initial energy. Necessity under relaxed energy is NOT claimed: heat-retaining corner / rock-pocket cells reach
  about 190-240 with two agents at 1000 energy each (probe on five development worlds), so an agent that eats bed
  fuel and heats X carried into a pocket could convert X without a bed. The random-play detector counts every
  firing of the process law, whatever the route.
* (D-F) The functional verdict is computed for the privileged controller's artifact at its post-construction
  checkpoint. Random-play events (a few bed or vessel events per 1e5 world-episodes) were NOT individually verified
  by the removal test; the stage events (fuel and X co-located, bed lit; X in a bonded cell) are structural
  predicates, not functional verdicts.
* (D-F) Matched placebos are loose-matter cells nearest to the artifact (whole-cell excise); multi-cell placebo
  groups may share cells. No bonded placebo structures exist in these worlds (the generator never places
  structures), so the D-vessel unbond test is matched in cell count, not in bond strength.
* (D-F) The chained random estimates multiply conditional rates from the privileged plan's staged states: an UPPER
  estimate of the random success rate (the observed direct rate is always reported beside it).
* (D-F) The observation-only references are type-informed (they know which kind of experiment to run, never the
  species or thresholds); their misses are search failures of these controllers (most one-life misses are
  energetic).
* **Known chance pathway in families A-C (recorded, not patched; WS-DX finding, c6/dx-2 4807578cc).** Action costs
  and basal upkeep heat the agent's own cell, so a thermal or ignition law whose threshold lies below about 40-50
  manifests when an agent merely stands on or next to its deposit: with a sitter in 15 / 16 A-thermal and 15 / 16
  A-ignition worlds, with WAIT-only in 2 / 16 and 3 / 16 (section 8.5; C-heat's fuel-making reaction 15 / 16 under a
  sitter, its intake never). D1 cannot see it (it removes the agents). The A-thermal / A-ignition random rates of
  section 6.1 include this path, and the "observable" results of the heat protocol are not evidence that heating was
  necessary. The Family A generators and pools are NOT changed (Phase 2 runs on them); a generator change for future
  pools was proposed; the lead ruled (R1 round 2) to keep Family A unchanged while Phase 2 runs and to measure the
  threshold window first (section 8.5: a window exists in 32 / 32 worlds of each type, median width 13-16).


## 10. Status, tests and resources

* Branch `c6/fam-1`. It includes the merge of WS-LI's `c6/li-1` 2442e0a46, the v5 contract the observation-only
  reference controller uses.
* Full suite on 56248f723, lane 40-47 / 96-103, -n 14: 1414 passed, 27 skipped, 8 xfailed, 0 failed (29:49).
* `tests/test_disc_families.py`: 71 tests, about 35 s at -n 14.
* Secret-name scan of every pushed diff: 0.
* Disk: about 2 MB under /workspace/crucible6-runs/fam.

**R1 (families D-F, branch `c6/fam-2`, lane 38-39 / 94-95).**
* Runs: `calib-def/D-r1` (D-hearth, 20167be6f), `calib-def/DEF-r2` (D-hearth, D-vessel; d550df7c7), `calib-def/DEF-r3`
  (E-catmix, E-heatmix, E-ignheat, F-chain3, F-vessel at c4e12d4c6; F-hearth regenerated and recalibrated at
  970e5ea59), idle pathways at 747ae5385 (F-hearth re-measured at 970e5ea59). The provenance of the D-vessel record
  says tree_dirty = True: the only modified tracked file at its start was the run's own `results/D-hearth.json`.
* Tests run on this branch: `tests/test_disc_families_def.py` (18), `tests/test_disc_families_def_ef.py` (14),
  `tests/test_disc_families_def_idle.py` (2), `tests/test_disc_families.py` (71), `tests/test_discovery_disc.py`
  (16, after merging the lead's test-fake fix). The full suite is the lead's.
* No new primitive; `ref`, `jaxb`, `gen/*.py` unchanged (generator_source_hash unchanged).
* Disk: under 10 MB in /workspace/crucible6-runs/fam.

**R1 round 2 (lead rulings (a)-(d)).**
* Runs:
  * `calib-def/DEF-r4`: F-hearth and F-vessel with the pre-emption and D4, at d3a45fdf7. F-hearth's staged chain
    was recomputed from its stored summaries with `recompute_chain.py`.
  * `calib-def/idle_r2_F.json`: the F-hearth and F-vessel idle paths.
  * `round2_checks.py --window --ident --d4`: the Family A window, D-vessel identifiability and D4 verification.
* Tests: `tests/test_disc_families_def.py` (18), `tests/test_disc_families_def_ef.py` (17),
  `tests/test_disc_families_def_idle.py` (2), `tests/test_disc_families.py` (71), `tests/test_discovery_disc.py` (16).
* Still no new primitive and no change to `ref`, `jaxb` or `gen/*.py`. The new profiles `v1k10r4` and `v2k10r3` are
  generator knobs (K = 10, up to 4 / 3 reactions).

**R1 round 3 (family A v2).** Run `calib-a2/r1` (all five A v2 types, 32 worlds each, 2e7 transitions per policy,
started at the clean commit 3ff96148d; a first run with the A v1 heat budget of 12 was superseded and is kept outside
the repository as `calib-a2/r0-superseded`). Tests: `tests/test_disc_families_a2.py` (17, including A v1
byte-unchanged against the original base 4ae05cd9c for every type and both regions).
