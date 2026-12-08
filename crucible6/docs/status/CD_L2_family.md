# L2 family variant M4-thermal-L2 and shuffled-mechanism support (workstream CD, 2026-12-08; branch c6/l2-cd)

**Status: BUILT AND DEVELOPMENT-MEASURED.**
* Code: `crucible6.gen.l2` (family, admission, shuffled-mechanism candidates and pool, development pool builder);
  independent checker `scripts/l2_cd_check.py`; bit-identity hashes `scripts/l2_cd_bitident.py`; tests
  `tests/test_gen_l2.py`.
* Development pools only (64 training + 16 validation worlds). Nothing is registered. No learner was run.
* Follows D6-72 (build split) and contract v4 4.3, 7.1 and 7.2. `M4-regulatory-L2` is NOT built (section 9).

## 1. The finding that shapes the design: the gate can bind intake only through matter

* Agent REACT runs a reaction on the agent's CARRIED matter and **ignores conditions and activation** (amendment
  v2.1 1.3, ruling L15; `ref.conditions`). A hidden condition program gates only the spontaneous CELL reactions of
  step 5.4.
* Agents are credited chemical energy only by REACT (`env.signals.intake_energy`). DETACH refunds what ATTACH paid
  and TRANSFER_E is zero-sum.
* So "heating the reactant cell into the condition's range before REACT" (EL design note, section 1) cannot gate a
  REACT directly. A condition program can gate intake only through **which matter exists**.
* **Design.** In an L2 world, the fuel of every exothermic agent reaction is a species that only the target's CELL
  reaction makes. That cell reaction fires only in a cell whose state meets the target mechanism, which in practice
  means a loaded cell that an agent has heated.
* **The intake chain is:**
  1. gather the target's reactants;
  2. RELEASE them into a cell;
  3. APPLY_HEAT until the hidden mechanism lets the target fire (the cell now holds fuel);
  4. GRASP the fuel;
  5. REACT a gated reaction.
* **How this answers the lead's note (WS-N's finding that agent REACT ignores conditions).** It is the lead's
  preferred option (1): a generator-level design, no simulator change, agent credit stays with the agent's own REACT.
  * The target is reachable ungated by agent REACT on carried reactants. In L2 worlds that route makes fuel at an
    energy loss: S1 proves that no combination of ungated processes has positive total credit.
  * `tests/test_gen_l2.py::test_intake_needs_the_gate` (3 admitted worlds):
    * an agent that heats the loaded lab cell gets positive credit from a gated reaction;
    * the same script with WAIT makes no fuel and gets no credit;
    * agent REACT of the target on carried matter, then REACT of the gated reaction, produces the fuel ungated and
      nets <= 0;
    * two kit-carrying agents playing random non-heating actions for a whole episode (2 seeds) get no positive total
      credit.
  * **On all 80 development worlds** (`scripts/l2_cd_check.py --no-gate-play`, 2 episodes per world, 512 ticks, no
    APPLY_HEAT):
    * no episode had positive total net credit (max 0, min -484);
    * the ungated route was tried in 156 of 160 episodes;
    * in 42 episodes the target nevertheless fired in some cell: reactants dropped where or when the ambient
      state met the mechanism (D1b), or cells warmed by the agents' own action costs. Even then no episode had
      positive total credit.
    * "Never acts on the gate" is therefore shown as "never applies heat gets no positive net intake", not "the
      target never fires".
* **Thermodynamics.** Under S1 (section 2), the credited energy per target firing is at most |delta_e(target)|. The target is endothermic, and its energy comes from cell heat: sunlight plus the agent's own
  APPLY_HEAT. I (credited chemistry) therefore does not net out the heating, which EL's note reports separately.
* **Consequence for the I metric (WS-N).** The REACT events that carry I are those of the gated set G (section 2,
  S2), not of the target reaction itself. Agents can REACT the target ungated on carried matter; under S1 that is
  never profitable.
  * Recommended I: an agent-episode's net credited chemistry over REACT events of G ∪ {target}. This nets out an
    ungated agent-REACT of the target.
  * Alternative: total net intake. By S1, summed over a world's agents it cannot be positive without target cell
    firings. Per agent it can be, if another agent paid for the fuel.
  * `gen.l2.gated_reactions(cfg, params, state0)` returns G on the evaluator side.
  * **Sign warning for WS-N's evaluator (c6/l2-n).** As described to CD, it counts the target's REACTs toward I and
    the target's exact reverse REACTs against I. In 75 of the 80 development worlds the gated reaction IS the
    target's exact reverse: the endothermic target turns precursor into fuel, and the exothermic reverse burns it.
    Counting the reverse against I would invert I in this family.
  * For M4-thermal-L2, use the simulator's signed credit summed over REACT events of G ∪ {target}, with no sign
    flips:
    * a cell-made fuel burnt by the agent is credited +delta_e of the gated reaction;
    * agent REACT of the target is credited its negative delta_e;
    * a target-then-reverse cycle by agent REACT is credited 0 in total and costs the agent 2 react_cost.

## 2. The L2 property (family-level design)

Target r* = `identify.targets(cfg, params)[0]`, the N13 gate's target. Every check is evaluator-side: it reads
params.

| | what | how enforced (selection code) |
|---|---|---|
| near | the non-ROCK cells 4-connected through non-ROCK cells to an agent's start cell (in the 64 training worlds: all 127 non-ROCK cells in 38, at least 96% of them in the rest) | `family.near_cells` |
| free | species in any deposit (state0) or emitted by a non-ROCK source; "near-free": deposits or sources in the near region | `family.free_species` |
| **S1 no ungated opportunity** | With the target's CELL reaction removed, no finite combination of agent REACTs of any reaction (each credited delta_e, the unit of `signals.intake_energy` and of I; conditions, activation, catalysts and energy limits ignored) and cell firings of the other reactions (credit 0), fed by unlimited free species (whole world), has positive total credited chemistry. | Exact: an extreme-ray check of the cone {z >= 0 : net production of every non-free species >= 0} with exact integer minors (`family.positive_ray`). A positive linear objective on a pointed cone is positive on an extreme ray. |
| **S2 gated opportunity** | The target's reactants and catalyst are near-free, and G is non-empty. G = reactions q != r* with delta_e - react_cost > 0, reactants and catalyst near-free or products of r*, needing at least one non-free species (the fuel). | `family.chemistry` |
| **D1 closed without acting** | In the no-agent world from state0, ticks 0..horizon (512): (a) the target never fires, so no fuel appears without an agent; (b) one reactant set (+ catalyst) loaded into a cell would fire the target at no more than OPEN_FRAC_MAX = 10% of the (non-ROCK cell, tick) pairs. "Fire" means the whole 5.4 test: activation, heat + delta_e >= 0 and the condition. | `family.ambient` (`fires_if_loaded`: own-cell fields with the kit, neighbour sums without it) |
| **D2 openable with learner affordances** | A scripted experimenter succeeds at a lab site in the near region and its no-heat control fails there. The experimenter has one body with the agent's initial energy (300), only its own MEASURE readings and carry, and a kit (2 reactant sets of r*, its catalyst, the free co-reactants of one q in G). It RELEASEs the kit into the lab cell, then does 3 APPLY_HEAT per MEASURE(fuel) until its reading shows fuel, GRASPs the fuel, REACTs, and is credited positive energy by q (`signals.intake_energy`). The control is the same script with WAIT for APPLY_HEAT: it must make no fuel and get no credit. | `family.witness`. Sites: the N13 lab sites, then the 4 hottest near empty cells. In exploration, continuous heating by a fresh agent raised a lab cell by about 20-60 heat units before diffusion, radiation and its energy stopped it, so the hottest cells are tried. |

**S1 was tightened after the development build.**
* The build (commit 2e0545777) counted each agent REACT as delta_e - react_cost. That form allows ungated
  combinations with a small positive credited sum (up to react_cost per REACT).
* The final code counts credited delta_e, the unit of I.
* All 80 admitted development worlds satisfy the tightened S1 (checked). The tightening only adds rejections, so
  every requested seed's walk admits the same world: the development pools are the pools the final code builds.
* The rejection counts by first reason (section 5) were taken under the earlier S1.

**Why D1 is a bound and not "closed everywhere".**
* The strict version (closed at every non-ROCK cell, every tick, with a ±8 heat margin) passed 6 of 62 static
  survivors in exploration (1,500 seeds of this configuration). Of those, 5 could not be opened by the first
  witness version (N13 lab sites only, one APPLY_HEAT per MEASURE). In the worlds inspected, the gate needed more
  heat than continuous heating reached.
* With the 10% bound, the rare open (cell, tick) pairs are where and when the ambient state already meets the
  hidden mechanism. A policy that loads cells without heating finds fuel only there.
* The open fraction is recorded per world: development mean and maximum in section 5.

**"Only".**
* S1 holds for the whole world (stronger than "near").
* D1(a) excludes spontaneous fuel.
* By S1, no ungated process, including agent REACT of the target itself, can supply fuel profitably.

## 3. Admission of an L2 world (`gen.l2.admit_l2`, seed walk `generate_admitted_l2`)

Checks run in cost order on each walked seed (`gen.seed_walk`, as `gen.generate_admitted`, up to 8,192 tries):
1. S1, S2 (static; about 0.02 s with generation);
2. D1, then D2;
3. shuffle readiness (section 4);
4. the base family admission, `gen.admit`, unchanged. It covers well-formed, stable, nondegenerate, opportunity,
   observable, and the N13 identifiability gate (k = 4, T_id 192, E_id 1,200) on the same target.

**One reading of check (c), flagged for a lead ruling (`NONDEGENERATE_L2_READING`).**
* An L2 world is quiet without agents by design: D1 says the target never fires, and its fuel reaction cannot fire
  without fuel.
* So (c)'s "some reaction fires spontaneously" fails in most L2 worlds.
* The reading lets the target, shown live by D2 (it fires in a loaded, heated cell), satisfy that clause, as CD's
  existing (c) reading counts structure-gated live reactions. Heat must still vary in space and time.
* When the reading is what admits a world, the N13 gate (which `gen.admit` skips after a failed check) is run
  unchanged.
* Each world records `nondegenerate_l2_reading` and `gen_admit_reasons`. Development counts are in section 5.

**Family configuration** (`family_config_l2("M4-thermal-L2")`):
* `family_config("M4-thermal", deposit_fraction=0.05, chemistry=ChemistryBudget(n_reactions=3))`.
* These are generator knobs only. The observation and action interface equals M4-thermal's (tested). A learner
  moves between the two without adapters, which allows a within-M4 curriculum arm (D6-72 point 4).
* Static S1∧S2 rates on 600 seeds from exploration, for (deposit fraction, n_reactions):

  | deposit fraction, n_reactions | S1∧S2 rate |
  |---|---|
  | base (0.10, 4) | 4/600 |
  | (0.05, 4) | 12/600 |
  | (0.05, 3) | 23/600 |
  | (0.03, 3) | 30/600 |

  The choice (0.05, 3) keeps half the base deposits.

**What the selection does to the world distribution (stated, not hidden).**
* L2 worlds have fewer free species (4 or 5 of 6 in 75 of 80 development worlds), a non-free fuel, an endothermic
  target, and a target gate that a fresh agent's heating opens.
* Without agents they are chemically quiet.
* Intake needs the five-step chain of section 1. The witness needed 3-24 APPLY_HEAT actions after loading (median
  9; section 5), on top of gathering and carrying.
* This is a longer chain than L1 intake (find, grasp, react). Whether a learner can acquire it from scratch is
  untested. The curriculum arm D6-72 allows may matter (open risk 6 in EL's note).

## 4. Shuffled-mechanism support (contract 7.1)

**Mechanism (no simulator or environment change).**
* The split rule depends on the design (D6-78, section 7b). On design `novel-param`, candidates are rejected only
  if they lie in the held-out NOVEL-PARAM test region. Otherwise they must meet the configuration's split, as below.
* `shuffle_candidates` draws up to 24 skeleton-matched alternatives of the target with
  `identify.alternatives(cfg, params, r*, 24)`.
  * Alternatives swap operators within their arity class and redraw leaves.
  * Each is non-degenerate, distinct at the `exact` level, and pairwise different (and different from the truth) on
    the v2.1 probe bank.
  * The first four are the N13 gate's alternatives.
* In draw order, it keeps those that:
  * meet the configuration's mechanism split (`mechsplit.violations`; the control never trains on a held-out
    part);
  * keep D1 and D2 with that program. S1 and S2 do not depend on the program.
* The first SHUFFLE_K = 4 kept are the world's candidates. L2 admission requires 4. The candidates are computed at
  admission and stored with the pool (`pools.save`: npz, evaluator-side).
* `shuffled_pool(pool, targets, programs)`:
  * every base world appears exactly once with each of its M = 5 programs (its own and 4 candidates);
  * entries of a base world share state0 bit for bit and differ only in `params["rx_cond"][r*]`, which is withheld
    from learners (`HIDDEN_PARAMS` / `env.public.WITHHELD`).
* Served with `VecEnv(cfg, ..., pool=shuffled_pool, order="shuffle")`: a slot resets to the next entry of a
  permutation drawn from the reset key. In an episode of base world w, the program is one of w's 5, each with
  frequency 1/5. Nothing the learner observes at the episode's start distinguishes them: the first observation is
  identical (tested).
* **Same budget, same worlds.** The control trains on the training pool's own base worlds (same layouts,
  chemistry, opportunities and L2 property), for the same number of environment steps. No extra generation is
  needed: the pool has 5x the base pool's entries, each a copy of the base world's params (one condition row
  replaced) and state0.

**Development shuffled pool** (`scripts/l2_cd_shuffled_dev.py`, from the 64-world development training pool):
* 320 entries.
* In all 64 base worlds: the 5 entries share state0 and every param but the target's condition row, the 5 programs
  are skeleton-matched and pairwise different.
* Served by the reference VecEnv (4 slots, horizon 1, 640 steps = 2,560 episodes): every base world was served 40
  times; each of its 5 programs occurred; each variant index occurred 512 times; consecutive episodes of the same
  base world always had different programs.
* **Caveat for WS-EL.** VecEnv cycles ONE key-drawn permutation. Per base world, the 5 programs therefore recur in
  a fixed order of period 5. A learner that resets its memory every episode cannot use this. A learner that kept
  memory across episodes and recognised the world could predict the next program. For such learners, redraw the
  permutation every cycle (an env change, not made here).

**Why a learner cannot recover a stable mechanism from it.**
* For each world, the gate program varies across episodes among 5 pairwise-different functions. Every one is
  closed without acting and openable by heating.
* The programs appear equally often, in an order the learner cannot observe.
* Before the gate is probed, the world's observations carry no information about which program is active.
* So any mapping from what the learner has seen of w to "what opens the gate in w" is right for at most 1 program
  in 5. On the training pool, w has one program every time.

**What remains learnable in the control:**
* generic competence (gather, load, heat, harvest, react);
* the family-level prior over gate programs (the mixture of truths and their alternatives, all filtered by the L2
  property);
* identification within an episode.

A trained-minus-control difference therefore measures what a stable mechanism adds. It does not remove regularities
shared by all candidates. For example, "heat a hot loaded cell" works under every candidate by construction (D2).
WS-N and WS-EL should read the control in that light.

## 5. Development measurements (M4-thermal-L2; seeds `dev_seeds_l2("M4-thermal-L2", 80, "l2-dev/v1")`)

Built with `python -m crucible6.gen.l2.pools --family M4-thermal-L2 --n-train 64 --n-val 16 --workers 16`.
* Generation code: commit 2e0545777. The manifests' `l2_source_hash` is 63baacb4…, the package at 5a7c2e79a,
  which only adds two summary keys. The validation manifests carry those keys; the training ones do not.
* The final package (S1 tightened, section 2) hashes to 0871200c…. Its admitted set on these seeds is the same
  (section 2).
* `generator_source_hash` 5833fbb4… equals origin/feat's.
* Lanes 48-55 and 96-103. Raw outputs: `/workspace/crucible6-runs/l2-cd-dev/20261208T000428Z-2e0545777/`.
  Copies of the manifests and summaries: `evidence/raw/L2-CD-dev-20261208/`.

| split | worlds | seeds walked | admission rate | CPU s per admitted world (mean) | wall (16 workers) |
|---|---|---|---|---|---|
| training | 64 | 76,494 | 0.084% | 133 | 859 s |
| validation | 16 | 20,229 | 0.079% | 153 | 299 s |
| **all** | **80** | **96,723** | **0.083% (1 in 1,209)** | **137** (median 118, p90 273, max 474) | |

**Seeds rejected, by first failed check (out of 96,643):**

| reason | seeds |
|---|---|
| ungated opportunity (S1) | 79,084 |
| no gated opportunity (S2) | 10,658 |
| no conditioned reaction | 2,664 |
| gate open without acting (D1b) | 2,054 |
| spontaneous fuel (D1a) | 775 |
| gate not openable (D2) | 703 |
| shuffle unready | 438 |
| control succeeds (D2) | 191 |
| N13 gate failed | 69 |
| m1_bondable | 6 |
| observable_consequence | 1 |

* S1 and S2 cost about 0.02 s per seed. Most CPU goes to the dynamic checks, shuffle readiness and the N13 gate on
  the about 4,200 static survivors.
* The N13 gate passed in 80 of the 149 L2 worlds that reached it (54%; base M4-thermal 28/48).
* Shuffle readiness, by the number of candidates kept among the 438 unready worlds:

  | candidates kept | worlds |
  |---|---|
  | 0 | 111 |
  | 1 | 141 |
  | 2 | 119 |
  | 3 | 67 |

  SHUFFLE_K = 2 would have let the 186 worlds with 2 or 3 candidates go on to the base admission and N13 gate.
  That is not measured further.

**What the admitted worlds look like (80 worlds):**
* Free species: 4 of 6 in 40 worlds, 5 in 35, 3 in 5.
* Gated reactions: 1 in 74 worlds, 2 in 6.
* D1 open fraction: mean 2.5%, median 0.8%, max 9.9%.
* N13 trials used: 1-4 (mean 1.8).
* Shuffle alternatives examined to keep 4: mean 10.7 (4-21).
* Witness:
  * APPLY_HEAT actions: mean 9.6, median 9, p90 18, range 3-24;
  * ticks from the first lab action (preheat and RELEASEs included) to the credited REACT: mean 20.7 (11-42);
  * credited energy of that REACT: mean 50, median 42, range 3-150.
* Base admission check (c): 77 of 80 fail it as `gen.admit` reads it. That is their only failed base check. They
  are admitted by the L2 reading (section 3). Three pass every base check unread. **Without the reading, L2 worlds
  would be roughly 25 times rarer (3 of 80 kept).**

**Sizing the full pools at the measured mean (137 CPU s per admitted world, one core):**

| pool | worlds | CPU-h |
|---|---|---|
| training | 1,024 | about 39 |
| sealed SAME | 128 | about 4.9 |
| sealed NOVEL-PARAM | 128 | about 4.9 (rates on split configurations not measured) |
| shuffled-mechanism | | no generation: built in seconds from the training pool's stored candidates |
| **total** | | **about 49** (EL's estimate was about 25) |

* About 3 h wall on 16 lanes.
* The 90th percentile per world is 2x the mean, so plan on the total, not on per-world times.


## 6. Independent check (every admitted development world)

`PYTHONPATH=src python scripts/l2_cd_check.py --run-dir <run> --workers 16` checks all 80 admitted development
worlds. It does not call the selection predicates. Output: `M4-thermal-L2-independent-check.json`.

| check | method | result |
|---|---|---|
| target | equals the N13 target | 80/80 |
| S1 | bounded integer enumeration (counts 0..3) of agent REACTs and non-target cell firings, non-free balance from a recomputed free set: no positive combination | 80/80 |
| gated chain | the same enumeration with the target's cell firing allowed: a positive combination exists; target reactants near-free; G non-empty | 80/80 |
| D1 | no-agent world on `ref.step`, the simulator's own `ref.conditions.snapshot` plus the 5.4 activation and heat tests every tick: the target never fires; open fraction <= 10% | 80/80 |
| no-gate play | 2 kit-carrying agents, random actions without APPLY_HEAT, 512 ticks, 2 seeds (`--no-gate-play`): total net credit <= 0 | 160/160 episodes |
| D2 | test-own policy (APPLY_HEAT every tick, privileged peeks at the lab cell, credit from `agent_last_denergy + basal + react_cost`) at the recorded site: credited > 0 by a reaction of G; the WAIT control never shows fuel at the lab cell | 80/80 |

* The open fraction from the simulator's snapshot equals the selection code's (`fires_if_loaded`) in 80/80 worlds.
* N13 identifiability: `ok` in all 80 admission reports. `tests/test_gen_l2.py` re-runs `identify.identifiable`
  on 3 worlds.


## 7. Existing families are bit-identical

* **No existing code changed.** The branch adds only `gen/l2/` (a subpackage), three scripts, one test file with its
  golden data, and this note. No file in config.py, schema.py, rng.py, gen/*.py, ref/, jaxb/ or env/ changed.
  `env.pool.generator_source_hash` is 5833fbb4… on origin/feat c2b458610 and on the branch.
* **Hashes.** `scripts/l2_cd_bitident.py --admitted` was run on a pristine `git archive` export of origin/feat
  c2b458610 and on the branch. Both outputs are equal in full:
  * for 14 configurations x 3 seeds: the spec hash, the params hash, the state0 hash, and a 48-tick reference
    trajectory hash (random actions and utterances; every state field and event every tick);
  * for `gen.generate_admitted` of M4-thermal, M4-regulatory and M4-mixed from seed 4242: seed used, params, state0
    and the full admission report, including the N13 gate.
* **Configurations covered:** v1 default and 12x12, v2, v3 parallel, v3 emit on a v1 base, the four M3 families, M3
  levels L1i and L1i-r, and the three M4 families.
* **Test.** `tests/test_gen_l2.py::test_existing_families_are_bit_identical_to_origin_feat` recomputes the world
  hashes and the generator source hash against `tests/data/l2_cd_bitident_golden.json`, which holds the origin/feat
  values.
* **ref == jaxb** is unchanged code on both sides. On the variant, `test_ref_equals_jaxb_on_l2_worlds_and_shuffled_variants`
  compares every state field and event, every tick, on 2 admitted worlds. The runs include each world and two
  shuffled variants replaying the heated witness (target cell firings, GRASP, gated REACT) and its control, plus
  150 ticks of random play.


## 7a. After D6-76: guard, split configurations, registration-time builder

**(a) Unvalidated families refuse to build.**
* `M4-regulatory-L2`, and any configuration whose conditions read more than heat, raises `UnvalidatedFamily`
  unless `development=True` is passed (section 9).
* The test is `test_unvalidated_l2_families_refuse_without_the_development_flag`.

**(b) Split configurations (development data only; public salt ids `public:l2:s1`, `public:l2:s2`; design
`novel-param`).**
* Raw outputs: `/workspace/crucible6-runs/l2-cd-dev/20261208T012831Z-split-5aa999257/`. Copy:
  `evidence/raw/L2-CD-split-dev-20261208/`.
* Both runs ended early. Each hit one seed walk that exhausted the family default of 8,192 tries, which then aborted
  the run (fixed since: see (c)). The other walks in progress were lost. Development compute was then at the
  3 CPU-h budget, so nothing was re-run and the `same` design was not measured.

| configuration | completed walks | tries in them | CPU s | exhausted walks |
|---|---|---|---|---|
| NOVEL-PARAM train (shape A s1, exact A s2) = sealed SAME under this design | 3 worlds | 10,161 | 897 (299 per world) | 1 of 8,192 tries |
| NOVEL-PARAM test (shape A s1, exact B s2) | 0 | | | 1 of 8,192 tries |

* **Rough rates.**
  * NOVEL-PARAM train: 3 admitted in 18,353 tries counted, about 1 in 6,000. A 3-event estimate is very uncertain
    (roughly 1 in 2,000 to 1 in 30,000). The unsplit rate is 1 in 1,209.
  * NOVEL-PARAM test: no world in 8,192 tries, so below about 1 in 2,700 (95% bound).
  * At the measured 0.088 CPU s per try: about 540 CPU s per admitted world on the training/SAME configuration,
    against 137 unsplit. That is **about 150 CPU-h for 1,024 training worlds and about 19 for 128 SAME**.
    NOVEL-PARAM is at least as expensive per world; no estimate is better than that.
* **Why: shuffle readiness collapses under the split.**
  * Of the worlds that passed the L2 property and reached the shuffle check:

    | | passed shuffle readiness |
    |---|---|
    | unsplit | 149 of 587 (25%) |
    | NOVEL-PARAM train | 4 of 82 (5%) |
    | NOVEL-PARAM test | 1 of 16 |

  * Candidates must meet the configuration's split (section 4) at both the shape and the exact level. Alternatives
    redraw constants and swap operators, so each lands in the required parts only about a quarter of the time.
  * The L2 property itself also passed somewhat less often on split configurations: 16-29 per 8,192 seeds, against
    about 50 unsplit.
* **Options for the lead.** None is implemented; current behaviour is as ruled.
  1. Check shuffle candidates only against the held-out constraint: for NOVEL-PARAM, exact part A under s2. Shape
     part B is held out from both arms, so a control training on it sees no test material. This roughly doubles
     the candidates that pass.
  2. Require shuffle readiness only of the training pool. Sealed pools are never served shuffled. Sealed SAME would
     then differ from training by that selection.
  3. SHUFFLE_K = 2 on split designs.
  4. The `same` design (skeleton part A under s1, no NOVEL-PARAM set). Alternatives are skeleton-matched, so they
     always meet a skeleton split: shuffle readiness should be unaffected. This is reasoning, not measured.

**(c) Registration-time builder `scripts/l2_pools.py`** (not run at full size). It covers the TRAINING and
SHUFFLED pools only (D6-79).
* **One sealing authority.** Sealed SAME and NOVEL-PARAM sets are minted only by WS-N's `crucible6.evalx.l2.sealed`.
  The builder's former `salts` and `seal` subcommands were removed.
* **Order of operations:**
  1. `sealed.init_splits(experiment)` mints the split salts, before any training pool.
  2. `l2_pools.py train --experiment EXP` builds the training pool under `sealed.split_configs(...)["train"]` (shape
     A + exact A). The salts are taken from the sealing authority (`sealed.register_splits`; workers load its
     `split_salts.json`). Seeds are public, with the top bit clear. The shuffled pool is built from the stored
     candidates.
  3. After training, `sealed.mint` mints SAME (= the training configuration) and NOVEL-PARAM (shape A + exact B)
     with generator `"crucible6.gen.l2:generate_admitted_l2"`. It passes `split="SAME"` or `split="NOVEL-PARAM"`
     (`gen.l2.shuffle_rule`, the D6-78 rule: readiness required for SAME, not for NOVEL-PARAM). WS-N is making
     mint resumable and is passing `split`.
  * `sealed.generator_hash` of that generator equals `gen.l2.l2_source_hash()` (tested).
* `dev` runs a development measurement under public salt ids with the same layout.
* **Resumable.**
  * Each world is written as soon as it is admitted, atomically, with its npz hash.
  * A rerun skips complete worlds and refuses a changed configuration, seed list, shuffle rule or gen/l2 source.
  * A walk exhausting `--max-tries` (default 65,536) is recorded as `worlds/<i>.failed.json` and the build goes
    on. The pool is not assembled until every world exists.
* Manifests record `l2_source_hash`, `generator_source_hash`, the design, the experiment, the code commit, the
  shuffle rule, and every world's summary (walk rejection counts, `gen_admit_reasons`, `nondegenerate_l2_reading`,
  N13 report, L2 and shuffle reports with the parts of each candidate). SHA256SUMS is written last.
* Tests (seeds overridden so each world is admitted at the first try; about 1 min):
  * `test_registration_pool_builder_end_to_end_and_resumable`: training and shuffled pools, a resumed build, a
    refused changed request, SHA256SUMS checked;
  * `test_registration_split_configurations_and_salts`: the sealing authority's layout and salts, no salt minted by
    the builder, the generator hook and its hash;
  * `test_registration_builder_records_exhausted_walks`.

## 7b. D6-78: shuffle candidates on the novel-param design; re-measured sizing

**Implemented** (`gen.l2.shuffle.shuffle_candidates(..., held_out=...)`; `admit_l2` / `generate_admitted_l2(...,
held_out, require_shuffle, split)`; `gen.l2.shuffle_rule(cfg, split)` and `gen.l2.held_out_region(cfg)`, which
derive the rule from the configuration, so `sealed.mint` only passes `split`).

1. **Candidate rule on design `novel-param`.** A shuffle candidate is rejected only if it LIES IN the held-out
   NOVEL-PARAM test region (shape part A under s1 and exact part B under s2), so the shuffled arm never trains on a
   held-out mechanism. Candidates outside the training parts but not held out are allowed.
   * Each world's summary records, per kept candidate, its part under every training and held-out constraint
     (`shuffle.candidates[].parts`) and whether it lies in the training parts.
   * It also records the count of held-out rejections.
2. **Where readiness is required.**
   * Required for the training pool and the sealed SAME set, which therefore have the same selection.
   * NOT required for the sealed NOVEL-PARAM set, which is never served shuffled; its summaries record
     `shuffle: {"required": false}`.
   * For the scope note: NOVEL-PARAM's selection differs from SAME's in the parameter region and in the readiness
     filter.
3. **Unchanged.** SHUFFLE_K = 4 on every design. Unsplit configurations keep the D6-72 rule (candidates meet the
   configuration's split); the code path is unchanged when `held_out` is None. (The builder's `same` design was
   removed with D6-79: the sealing authority's layout is the NOVEL-PARAM one.)
   * **Regression check.** Every one of the 80 admitted development worlds, re-admitted with the current code
     (`scripts/l2_cd_check.py --recheck-admission`), gives the identical world, target, shuffle programs and N13
     report (80/80).
   * The check ran twice: after the D6-78 change, and after the D6-79 refactor at 803b0a738.
     The copy is in `evidence/raw/L2-CD-recheck-20261208/`.
4. **Tests:**
   * `test_shuffle_rule_per_split`;
   * `test_novel_param_training_world_candidates_avoid_only_the_held_out_region`: recorded parts equal a
     recomputation from the split definition; no kept candidate is held out;
   * `test_novel_param_test_world_needs_no_shuffle_readiness`.

**Re-measured** (development data only; public salts; the fixed walk-exhaustion handling; 16 workers).
* Raw outputs: `/workspace/crucible6-runs/l2-cd-dev/20261208T022927Z-split2-7065be243/`. Copy:
  `evidence/raw/L2-CD-split-dev2-20261208/`.

| configuration | readiness | admitted | tries | rate | CPU s per admitted world |
|---|---|---|---|---|---|
| NOVEL-PARAM train (= training and sealed SAME) | required (held-out rule) | 15 of 16 requested | 40,626 in completed walks | 1 in 2,708 (completed walks); about 1 in 3,350 with the stopped walk | 428 (completed walks); **529 with the stopped walk** |
| NOVEL-PARAM test (sealed NOVEL-PARAM) | not required | 16 of 16 | 7,634 | 1 in 477 | **50** (median 35, max 169) |

* **The stopped walk.** CD stopped the 16th training walk after about 1,516 CPU s, to stay in the 4 CPU-h budget.
  Its tries are estimated from its CPU time at the measured 0.158 CPU s per try (about 9,600).
* **Training/SAME is still expensive.** Of the worlds that reached shuffle readiness, 29 of 225 (13%) passed. That
  is against 25% unsplit and about 5% under the previous rule.
* A try also costs more: 0.158 CPU s, against 0.113 unsplit.
* Kept candidates that lie in the training parts: 0-4 per world (mean about 1.6 of 4). Held-out rejections: 0-15
  per world.

**Sizing** (one core per world; planning figure 529 CPU s per training/SAME world, 428 in brackets):

| pool | CPU-h |
|---|---|
| training, 256 worlds | about 38 (30) |
| training, 1,024 worlds | about 150 (122) |
| sealed SAME, 128 | about 19 (15) |
| sealed NOVEL-PARAM, 128 | about 1.8 |
| shuffled | 0 (from the stored candidates) |
| **total with 256 training** | **about 58 (47)**, about 3.6 h wall on 16 lanes |
| **total with 1,024 training** | **about 171 (139)**, about 11 h wall on 16 lanes |

* Walk lengths are roughly geometric: the longest completed training walk took 1,229 CPU s, and the stopped one
  exceeded 1,516. Plan on totals, not on per-world times.
* The `same` design was not measured: by ruling 4 that is for the lead to decide on these numbers. It is no longer
  a builder design (D6-79).
* The measurement ran on commit 7065be243's builder, which had its own split ids (`public:l2:s1`, `public:l2:s2`)
  in the same layout. The D6-79 refactor changes where sealed salts come from, not the rule or the layout. The
  re-run of a measured world under `split="train"` in the tests admits it with the same rule.

## 8. Interfaces for WS-N (evaluator) and WS-EL (training runner)

* **Worlds:**
  * `gen.l2.family_config_l2("M4-thermal-L2")`;
  * `generate_admitted_l2(cfg, seed)`;
  * `pools.build_pool(cfg, seeds, workers)` returns (WorldPool, records with targets, shuffle programs and
    summaries);
  * `pools.save` / `pools.load`.
* **Splits.** The sealed SAME / NOVEL-PARAM configurations and pools belong to `evalx.l2.sealed`
  (`split_configs`, `mint` with generator `"crucible6.gen.l2:generate_admitted_l2"` and `split=` per split; D6-79).
  Split constraints are honoured by the condition generator. Shuffle candidates follow `gen.l2.shuffle_rule`
  (D6-78). Admission rates on the split configurations are in section 7b.
* **Evaluator-side helpers:**
  * `gated_reactions` (the I metric's events, section 1);
  * `family.witness_sites` (hot lab cells near the gate, for "forks near the gate");
  * `family.fires_if_loaded` (where and when a loaded cell would fire).
* **Provenance.** `gen/l2/` is a subpackage, so `env.pool.generator_source_hash` (gen/*.py, ref/*.py), which sealed
  L1 / L4 pools verify against, is unchanged by this work. L2 manifests record `l2_source_hash()` next to it, as
  M3 sealed sets record their ladder source hash.

## 9. Not done / open

* **M4-regulatory-L2: not built.**
  * The witness only heats. A regulatory gate reads a regulator species, so the witness would need regulator
    loading (own cell and neighbour), and the independent checker would need it too.
  * Given the thermal rates (section 5) and the regulatory N13 rate (22/48 vs 28/48), it is not cheap.
  * Since D6-76 it **refuses to build**. `family_config_l2("M4-regulatory-L2")` raises `UnvalidatedFamily`, and
    so do `admit_l2`, `generate_admitted_l2` and `build_pool` for any configuration whose conditions read more than
    heat (law family weights other than (w, 0, 0, 0)). The exception is an explicit `development=True`
    (`--development` on the CLI). Tested.
* **Lead rulings needed:**
  * the (c) reading (section 3);
  * the I event set (section 1);
  * OPEN_FRAC_MAX = 10% and SHUFFLE_K = 4 (section 5 shows what they cost).
* **Full pools are not built.** Sizing is in section 5.
* **CPU used by this work** (lanes 48-55 and 96-103):
  * development build: 3.05 CPU-h (10,985 CPU s of workers);
  * exploration before it (configuration grid, D1 diagnostics, witness variants; scratch scripts, not committed):
    about 1 CPU-h;
  * independent check, no-gate play, shuffled pool, bit-identity runs and the L2 tests: about 0.4 CPU-h;
  * the required full test suite: run in full twice, 7 workers each, about 2-3 CPU-h each:
    * at d7e1d6c5b: 1,218 passed, 27 skipped, 8 xfailed in 17 min;
    * on the final code: 1,221 passed, 27 skipped, 8 xfailed in 25 min.
    A start in between was stopped after about a minute when S1 was tightened.
  * D6-76 follow-up (budget 3 CPU-h):
    * split-configuration development runs: about 2.9 CPU-h (NOVEL-PARAM train, 12 workers for 11 min; NOVEL-PARAM
      test, 4 workers for 10 min);
    * builder smoke and tests: under 0.1 CPU-h;
    * the full suite on the merged tree comes on top.
  * D6-78 (budget 4 CPU-h):
    * NOVEL-PARAM train re-measurement: about 2.2 CPU-h, including the stopped walk;
    * NOVEL-PARAM test: about 0.2 CPU-h;
    * the 80-world admission recheck, run twice (after D6-78 and after D6-79): about 0.6 CPU-h;
    * tests: about 0.1 CPU-h;
    * total about 3.1 CPU-h. The full suite comes on top. A suite started before D6-79 was stopped by PID after a
      few minutes.
