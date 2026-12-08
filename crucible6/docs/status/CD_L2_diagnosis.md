# L2 development-gate failure: world or learner? (workstream CD, 2026-12-08; branch c6/l2-diag)

**Status: DIAGNOSIS.**
* Development data only. No gate, generator, learner or evaluator code was changed.
* One diagnostic script: `scripts/l2_diag.py`.
* Worlds:
  * the 16 development validation worlds EL scored;
  * the first 16 worlds of EL's training pool.
  * Both from WS-CD's development pools (`/workspace/crucible6-runs/l2-cd-dev/20261208T000428Z-2e0545777`).
* CPUs 40-43.
* Raw outputs: `/workspace/crucible6-runs/l2-diag/20261208T073311Z-6712cdcaa/` (SHA256SUMS written last). Copies are
  in `evidence/raw/L2-CD-diag-20261208/`.

**Answer.**
* The gate failure is **insufficient learner capability**. The chain is reachable from the real episode start in 31
  of 32 worlds within the starting 300 energy.
* An untrained learner dies after about 80 ticks because of its utterance heads, not because of the environment.
* There is a minor ENVIRONMENT defect: 1 of 32 worlds cannot supply enough matter for the chain. Admission check S2
  tests species presence, not quantities, and the D2 witness is handed its kit.

## Q1. Is the gated chain reachable from the real start?

**Scripted agent** (privileged feasibility witness; `l2_diag.py q1`):
* The world and agent start exactly as state0: the agent's own position, empty carry, 300 energy. The learner's
  action ids and costs are used. The agent emits no utterances. The other agent WAITs.
* It knows the map, the species and the hidden program, and plans on (cell, heading) with the real MOVE / TURN costs.
* It gathers, by GRASP from deposits (or by waiting at a source):
  * the target's reactants, as many sets as the gated reaction's fuel needs;
  * the target's catalyst;
  * the gated reaction's other reactants and catalyst.
* It walks to a lab cell and RELEASEs the kit.
* It optionally WAITs until a given tick, then does APPLY_HEAT every tick until the target's CELL reaction has put
  fuel in the lab cell (privileged peek). It GRASPs the fuel and REACTs.
* Credit is `evalx.l2.intake.tick_credit` "counted": the signed credit over G and the target, I's definition.
* Variants per world (60):
  * both agent slots;
  * 6 lab cells: the D2 witness cell, then the 5 hottest near empty cells;
  * wait-until tick in {0, 96, 160, 224, 288}.
* The same plans re-run with 2,000 starting energy (the cap) measure what the chain needs.

**Result: 31 of 32 worlds succeed with the real 300 energy.**

Per world, for the earliest successful variant (all 32 in `q1_table.json`):

| | median | range |
|---|---|---|
| tick of the first positive credit | 37 | 20-116 |
| energy just before that REACT | 144 | 0-225 |
| credit of that REACT | 30 | 3-128 |
| energy left after it | 190 | 23-276 |
| APPLY_HEAT actions | 7 | |
| gathering done at tick | 16 | 1-33 |
| at the lab at tick | 26 | |

* 3 worlds need the ambient warm-up first: they succeed only after a wait to tick 96.
* **Minimum energy the chain needs** (2,000-energy runs, energy spent up to the first credit): median 123,
  quartiles 90 / 123 / 176, range 70-300. That is against the 300 an agent starts with.
* 1 world needs exactly 300 (train 15): one variant in 60 succeeds, with 2 energy left before the REACT.
* **The failing world is val 6**, at stage "gathering: species unavailable" in all 60 variants.
  * The target consumes 2 units of species 4, and the gated reaction needs 1 more.
  * The world holds 1 unit of species 4, in a single deposit, and no source of it.
  * This is an environment defect. S2 checks that the species are free near the agents, not that there is enough of
    them. D2 supplies a kit, so it never tests gathering.
* Across all 1,920 real-energy variants, 570 succeed. Most failures are "heating short / death": a long wait for the
  warm-up costs basal energy, and some lab cells never open.
* **With the untrained learner's speech cost added** (1.573 energy per tick, Q2), the cheapest plan fits within 300
  in 27 of 32 worlds (median 205).

## Q2. Why does the untrained learner die after about 80 ticks when random lasts 143?

`l2_diag.py q2` ran one 512-tick episode per world (64 agent-episodes per actor) on the reference backend for three
actors:
* the untrained learner: `A1/init.msgpack` = `l2_train` predictive seed 0 = the evaluator's `frozen_s0`, via
  `evalx.l2.rollout.LearnerActor`;
* `evalx.l2`'s `RandomActor`;
* the untrained learner with its utterances replaced by silence.

Energy spent per agent-tick, by category; the residual against the actual energy change is -0.003 to -0.009, so the
accounting is exact:

| actor | ticks alive per agent-episode | basal | action costs | heat moved | utterances | total |
|---|---|---|---|---|---|---|
| random (evalx.l2) | **144.7** | 1.00 | 0.98 | 0.09 | **0.00** | 2.07 |
| untrained learner | **80.4** | 1.00 | 0.95 | 0.20 | **1.57** | 3.72 |
| untrained learner, utterances silenced | **139.0** | 1.00 | 0.97 | 0.18 | 0.00 | 2.16 |

* **The gap is the utterance heads.**
  * The learner speaks: two symbol heads (bandwidth 2, 5 values each, 0 = silence) are near-uniform at
    initialisation (`head_gain` 0.01, `sym_silence_bias` 0). Each tick about 2 x 0.8 symbols are non-silent, at
    `utter_cost` 1 each, which is 1.57 per tick.
  * `RandomActor` always utters silence.
  * Silencing the same learner's utterances restores 139 ticks, against random's 145. The remaining difference is
    about 0.1 more heat moved per tick.
* **Action types are near-uniform for both actors** (56 ids). MEASURE, MARK, GRASP and RELEASE lead; REACT is about
  2% and APPLY_HEAT about 3%.
* So the gap comes from how the policy's outputs are parameterised, not from an environment or accounting defect.

## Q3. Classification: insufficient learner capability (with a minor environment defect in about 3% of worlds)

**Evidence that the chain is reachable:**
* In 31 of 32 worlds a scripted agent starting exactly as a learner agent does obtains positive credit from a gated
  reaction. It needs a median of 37 ticks and 123 energy, and has 190 left.
* Even with the untrained learner's speech cost, 27 of 32 worlds fit within 300 energy.

**Evidence that it was not discovered:**
* EL's pilots never produced a positive intake event in 1,220 updates.
* The chain is a specific sequence of about 37 actions:
  * gathering at specific cells (a median of 16 ticks);
  * travel;
  * RELEASE of the right species;
  * about 7 APPLY_HEATs on the loaded cell;
  * GRASP of the product;
  * REACT.
* The only reward is at its end.
* Under a near-uniform 56-way policy, and with every partial attempt that REACTs (an ungated target REACT) credited
  negatively, the sequence is not found by exploration.
* The 80-tick lifetime caused by the speech cost halves the time available. A learner at initialisation spends 42%
  of its energy on speech.

**Environment side (not the cause of the gate failure, but real):**
* 1 of 32 development worlds (val 6) lacks the matter for even one chain.
* 1 world (train 15) is feasible only with exactly the starting energy.
* L2 admission should check quantities from the real start, not presence. A practical form: run this script's
  scripted gather-and-heat agent from state0 as the D2 witness. That is a generator change for a later decision; it
  is not made here.

**Implications** (for a new proposal; nothing decided here):
* A learner-side change is the direct lever. Options:
  * a declared silence bias for the symbol heads (`sym_silence_bias`, already a PopLearner option), or speech off;
  * an exploration bonus;
  * the curriculum world variant EL names (agents start with the kit and enough energy).
* Raising the energy alone does not supply discovery.

## CPU

* Q1: 1,100 CPU s (4 workers, 300 s wall).
* Q2: about 260 CPU s.
* Smoke runs: about 0.02 CPU-h.
* The tests the script touches: `test_gen_l2`, `test_evalx_l2` and `test_l2_learner`, 49 passed. 350 s on 4
  workers, about 0.4 CPU-h.
* **Total about 0.8 CPU-h** (cap 4, stop at 3.5).

## C6-GEN-1 filter run (v2-feasibility/1; EL_L2v2_proposal.md section 2)

* **What ran.** The same Q1 witness (`scripts/l2_diag.py`; only world-range options `--val` / `--train` added) on
  training worlds 16-63, which were not yet covered.
  * Raw: `/workspace/crucible6-runs/l2-diag/20261208T075916Z-filter-f6ef6608c/` (SHA256SUMS last).
  * Val and training 0-15 come from the diagnosis run above.
* **Rule.** A world is kept iff (a) the witness obtains positive counted credit with 300 starting energy, and (b) its
  minimum energy needed (the 2,000-energy re-runs) is at most 250.
* **Record.** One entry per world for all 16 val and all 64 training worlds, in
  `evidence/raw/L2-CD-filter-20261208/filter_record.json`. Each entry gives split, index, world seed, kept,
  success, minimum energy, reason, best variant, earliest credit tick, stage counts and the source run.
* **Training 16-63:** 45 of 48 succeed with 300 energy, and all 48 succeed with 2,000.

**Kept: val 14 of 16, training 59 of 64.**

| world | reason |
|---|---|
| val 6 | no credit with 300 (gathering: species unavailable) and none with 2,000 |
| val 10 | needs 258 > 250 |
| train 15 | needs 300 |
| train 20 | needs 256 |
| train 36 | no credit with 300; needs 306 |
| train 37 | no credit with 300; needs 342 |
| train 46 | no credit with 300; needs 471 |

* The proposal expected only val 6 and train 15 to drop. Val 10 also fails (b) under the stated rule: its first
  credit needs a wait until tick 96.
* **CPU** (lanes 96-103): about 1.4 CPU-h at most, against a cap of 1.5.
  * Q1 on 48 worlds: 2,072 CPU s on 8 workers (279 s wall).
  * The touched tests (`test_gen_l2`, `test_evalx_l2`, `test_l2_learner`): 49 passed in 365 s on 8 workers, at most
    0.8 CPU-h.
