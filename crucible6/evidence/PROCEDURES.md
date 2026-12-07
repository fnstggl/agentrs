# Crucible 6 engineering acceptance procedures (M1): E1, E2, E6, E10, E12

Workstream N. This file is the **preregistration** of the evidence procedures run by
`python -m crucible6.evalx.accept <ID>` (MASTER_SPEC Parts 18-19, 23; INTERFACE_CONTRACTS v1.1 sections 2-4, 7).
It is committed before any evidence run. The runner refuses to produce an evidence record unless this file and
`crucible6/src` are clean at the recorded commit and this file defines the procedure version (e.g. `E2/v1`).
Changing a procedure or a criterion after an evidence run requires a new version (`E2/v2`) with a recorded reason
and a rerun; the old record stays in `crucible6/evidence/<ID>.json` under `previous`.

Engineering acceptance shows that the world **permits** something and behaves as declared. None of it is evidence
of learning. Status changes in ACCEPTANCE_MANIFEST.json are made by the lead after independent review; this
workstream only proposes them (docs/status/N.json).

## Common elements

**Commit and environment.** Every record holds the full commit, the dirty flag (must be false), the sha256 and git
blob of this file, dependency versions, CPU model, affinity, load average, wall and CPU time. Runs use CPU only:
`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH=src taskset -c 88-103 python -m crucible6.evalx.accept <ID>
--procs 14` from `crucible6/`.

**Raw outputs and the committed manifest.** Raw outputs go to `/workspace/crucible6-runs/acceptance/<ID>/<run>/`
(`<run>` = UTC stamp + short commit) with `SHA256SUMS` over every file. The committed evidence record
`crucible6/evidence/<ID>.json` (small JSON) holds config, seeds, procedure version, metrics, pass/fail per
criterion, durations, hardware, the raw directory, its file count and bytes, and the sha256 of its `SHA256SUMS`
(the committed manifest of the raw outputs).

**World configurations** (`crucible6.evalx.worlds.CONFIGS`; every field is part of a world's identity):

| name | grid | agents | chemistry budget | other |
|---|---|---|---|---|
| `default` | 32x32 | 4 | NA3 M3 K6 R8 (default) | WorldConfig() = the L1 training config |
| `dense` | 12x12 | 8 | K8 R12, p_catalysed 0.6 | solid_mass 60; agent energy 1500, cap 1510 (REACT gains overflow the cap) |
| `ood_chem` | 32x32 | 4 | NA5 M5 K10 R8 | agent energy 1000 |
| `large` | 64x64 | 16 | default | 24 sources; agent energy 1000 |
| `ood_e6` | 32x32 | 4 | NA5 M5 K10 R8 | everything else default (E6 only) |

**World seeds.** Generator seed of world i of (procedure, config) = `PROC_BASE + 100_000 * config_index + i` with
PROC_BASE E2 2,000,000; E10 3,000,000; E1 4,000,000; E12 5,000,000; E6 6,000,000; config_index in the table order
(default 0, dense 1, ood_chem 2, large 3, ood_e6 4). Every world comes from `gen.generate_admitted` (deterministic
seed walk; the seed actually used and the tries are recorded). Pilots use only seeds >= 9,000,000; the L1
experiment uses 1,000,000-1,000,511 and sealed seeds >= 2^31: all disjoint.

**Test controllers** (`crucible6.evalx.policies`; deterministic, `rng.hash4` on STREAM_LEARNER only):
`random` (uniform over all action ids); `chemist` (privileged, stateless: reads the hidden reaction table and
REACTs when its carry enables a reaction, GRASPs reactants/catalysts in front of it, RELEASEs, moves, turns,
heats, emits); `OnlineLearner` (stateful: integer running value per action from `agent_last_denergy`,
epsilon-greedy with chemist exploration; its state is checkpointed with the world). These are test controllers,
not learners.

**Failure accounting.** A unit (world, run) that raises is recorded with its traceback and makes the completion
criterion fail; nothing is dropped.

## Pilots run before this file was committed (instrument checks only)

All on pilot seeds (>= 9,000,000), never on the evidence seeds below. Raw outputs under
`/workspace/crucible6-runs/acceptance/<ID>/pilot-*`.

* **E2 pilot 1** (11 worlds: 6 default, 2 dense, 2 ood_chem, 1 large; 2 policies x 2,000 ticks): zero violations of
  every check (44,000 transitions). Two instrument gaps found and fixed before preregistration: (a) the
  energy-cap path was never exercised (0 agent-ticks at the cap), so the `dense` cap was lowered from 3000 to 1510;
  (b) faults were scheduled up to tick 1,010, after most agents had died, so `move_into_heavy_cell` was never
  applicable; injection ticks moved into the first 100 ticks and power worlds raised to 2 per config.
* **E2 pilot 2** (same worlds, after the fixes): zero violations; 58/58 injected faults detected, all 9 kinds;
  coverage per 44,000 transitions: deaths 128, successful REACT 9,834 (1,304 catalysed, 4,942 endothermic),
  spontaneous reactions 841,286 (33,340 catalysed, 419,791 endothermic), source atom units 71,262, heavy-cell
  cell-ticks 373,806, MOVEs blocked by a heavy cell 203, same-tick MOVE conflicts 3, agent-ticks at the energy cap
  2, RELEASE 478, APPLY_HEAT 1,435, EMIT 4,706, GRASP 1,371, MOVE 4,014. E2.C5 minimums are set at roughly a third
  to a half of 5x these (the evidence run is exactly 5x the pilot's composition), lower for the rare events.
* **E1, E10, E12 quick runs** (2-3 tiny worlds) and **pilot-scale runs** (E1: 4 worlds x 2,000 ticks + a 4,000-tick
  long run; E10: 6 worlds x 2 policies x 300 ticks; E12: 4 runs x 1,500 ticks, 9 planned kills, 8 landed): every
  criterion met. Change made after them: E1's forged-action tick fell back to tick 0 when no agent was alive after
  the hash-chosen tick; it now falls back to the last tick with an agent able to TURN.
* **E6 pilot** (300 training / 100 held-out / 100 OOD admitted worlds): see E6 below. After it, the independent
  review (R-E6-1) was merged and the gating fingerprint changed from the atom-level rewrite class to the
  species-level law form, with the rewrite class kept as a secondary, non-gating measure.

---

## E1 — persistent world: run, checkpoint, restore, replay with equivalent state  (`E1/v1`)

**Units.** 12 worlds (6 default, 2 dense, 2 ood_chem, 2 large) x 2,000 ticks, trace level 3 (actions, per-tick
events and per-tick state hashes), checkpoint every 100 ticks, chunk 50; plus 1 long run (default config, generator
seed E1 base + 50,000) x 20,000 ticks at trace level 1 (actions + chunk summaries + chunk-end hashes), checkpoint
every 2,000, chunk 100. Policy: `OnlineLearner` (seed = seed_used + 211) whose state is saved with every checkpoint.

**Procedure per unit.** Live run through `kernel.runner.run` into a `kernel.RunStore`, keeping in memory the live
state hash after every tick and the live learner state at every checkpoint. Then:
1. restore every checkpoint (`store.load`) and its learner blob;
2. replay the whole log from the first checkpoint with verification (`store.replay`, every recorded tick hash,
   event, checkpoint, chunk-end hash and summary checked) and a segment from a hash-chosen checkpoint to a
   hash-chosen tick;
3. in a fresh OS process, restore a hash-chosen interior checkpoint (world + learner) and continue with the live
   policy to the end, regenerating the actions;
4. replay the whole log on the batched JAX backend (`backend="jaxb"`) with verification;
5. counterfactual fork: at the latest checkpoint <= T/2 with a living agent (else the latest with a living agent),
   fork branch `cf` and run the remaining ticks with a different policy (`random`, seed = learner seed ^ 0xC0FFEE);
   digest the parent run directory (all files except `forks/` and `runner.jsonl`) before and after;
6. identical-policy fork `rep` at the same checkpoint with a fresh learner restored from the checkpoint;
7. negative control: a separate run `forged` gets the live log with ONE action changed (at the first tick >=
   a hash-chosen tick where an agent can afford a TURN, or, if there is none, the last such tick; the action
   becomes TURN_L, or TURN_R if it was TURN_L),
   keeping every recorded hash, event and summary; it is replayed with verification.

**Criteria (all must hold).**
* **E1.C1** >= 10 worlds (+ the long run) complete with joint world+learner checkpoints; no unit fails.
* **E1.C2** every restored checkpoint hashes to its record AND equals the live state at that tick; every learner
  blob equals the live learner state (13/13 units).
* **E1.C3** the full verified replay and the segment replay reproduce the live states with zero divergences
  (13/13).
* **E1.C4** the fresh-process continuation regenerates exactly the recorded actions and the live final state hash
  (13/13).
* **E1.C5** the jaxb replay verifies and reaches the live final state (13/13).
* **E1.C6** each counterfactual fork starts from the parent's exact state, diverges from the parent (some later
  state hash differs), and the parent directory is byte-identical before/after (13/13).
* **E1.C7** each identical-policy fork reproduces the parent's per-tick state hashes and actions (13/13).
* **E1.C8** each forged log is rejected by replay at exactly the forged tick + 1 (trace 3: `tick_hash`), or at
  the first verification point after it (trace 1: the end of the chunk containing it) (13/13).

**Does not establish:** persistence across machines or storage media failure; runs with learner state beyond the
stand-in learner (the L1 PPO trainer has no checkpoint/resume: review R-K-4); the open run-store defects C6-K-1..3
(concurrent `init` race, re-checkpoint not repairing a corrupt blob, a parent's resume fallback breaking a fork):
single writer, no corruption and no parent resume after a fork in this procedure.

## E2 — declared invariants and resource accounting  (`E2/v1`)

**Units.** 55 worlds (30 default, 10 dense, 10 ood_chem, 5 large), each run on the reference backend for 2,000
ticks under BOTH `random` (seed = seed_used + 17) and `chemist` (seed = seed_used + 29): 110 runs, 220,000
transitions.

**Checks per transition** (`crucible6.evalx.invariants.TransitionChecker`, written from the contract text,
independent of the step functions):
* contract 3.4: energy balance and atom balance against the initial state through the ledgers, no negative
  quantity, at most one alive agent per cell, alive agents in bounds and not on rock, rock holds no matter, no
  agent moves into a solid cell (sound bound: pre-tick mass minus everything other agents' successful GRASPs
  could have removed);
* resource accounting: per-tick energy change = the tick's `energy_in - energy_out`, per-tick atom change = the
  tick's `atoms_in`, ledger deltas = the events, `ledger_atoms_out` constant (no matter sink in M1), events
  non-negative;
* lifecycle/kinematics (contract 3.1): tick + 1, terrain static, no resurrection, dead agents hold no energy or
  carry and do not move/turn, death events consistent, energy <= cap, position changes only by a successful MOVE
  one step in the facing direction, heading changes only by a successful TURN by the declared rotation, signal =
  s + 1 iff a successful EMIT(s), last_action/last_ok recorded, agent_last_denergy rule (v1.1).

**Checker power.** On the first 2 worlds of each config, during the `chemist` run, each of 9 faults is injected
into a COPY of a real transition at the first applicable tick >= `5 + hash4(seed_used, 0, STREAM_LEARNER,
7_000_000 + fault_index) % 100`: heat_leak, atom_creation, ledger_forgery, negative_heat, agent_onto_rock,
agents_share_cell, move_into_heavy_cell (forged successful MOVE into a certainly-solid cell), teleport (2-cell
jump), resurrection. The main run continues on the true transition.

**Criteria (all must hold).**
* **E2.C1** >= 50 admitted worlds; all 110 runs complete 2,000 ticks; no unit fails.
* **E2.C2** zero violations of the 8 contract 3.4 checks over all transitions.
* **E2.C3** zero violations of the 4 resource-accounting checks.
* **E2.C4** zero violations of the 11 lifecycle/kinematic checks.
* **E2.C5** coverage totals at least: deaths 300; successful REACT 20,000; agent-catalysed reactions with a
  catalyst 2,000; endothermic agent reactions 5,000; spontaneous reactions 1,500,000 (catalysed 50,000;
  endothermic 500,000); source atom units in 100,000; heavy (solid, non-rock) cell-ticks 500,000; MOVEs blocked by
  a heavy cell 300; same-tick MOVE conflicts on one front cell 3; agent-ticks at the energy cap 1; RELEASE 800;
  APPLY_HEAT 2,000; EMIT 5,000; GRASP 2,000; MOVE 5,000.
* **E2.C6** every injected fault is detected at its tick by all of its expected checks, and all 9 fault kinds are
  injected at least once.

**Does not establish:** invariants of the batched backend directly (E10 shows it equals the reference bit for
bit); behaviour for action ids outside [0, n_actions) (undefined by contract v1.1).

## E6 — hidden-law structures outside the training structural distribution  (`E6/v1`)

**Expected outcome for M1: FAIL.** The independent review (docs/reviews/M1_REVIEW.md R-E6-1, defect C6-E6-1) found
that every chemistry budget of contract v1 draws from the same fixed rule schema (each side <= 2 units, at most
one catalyst), so the default and OOD budgets share the same 14 reaction shapes, and that the fingerprints used so
far called 48-61% of fresh SAME-budget worlds "unseen". This procedure is designed so that a fingerprint artefact
cannot pass it: every OOD fraction is reported beside the same fraction for fresh same-budget worlds, and the
gating fingerprint is the structure an agent can actually encounter. Genuine structural OOD needs new rule forms
(the law-expression language, contract v2 ruling L15); E6 will be rerun on v2 worlds as `E6/v2`.

**Sets** (all ADMITTED by `gen.generate_admitted`: well-formed, stable, nondegenerate, with an intervention
opportunity and an observable consequence):
* training: 1,000 worlds, config `default` (the L1 training config), seeds 6,000,000 + i;
* same-budget baseline (held out): 200 worlds, config `default`, seeds 6,050,000 + i (a held-out world whose
  seed_used equals a training world's is dropped and counted);
* out-of-distribution: 200 worlds, config `ood_e6` (ChemistryBudget NA5 M5 K10 R8, everything else default),
  seeds 6,400,000 + i.

**Gating fingerprint: the law form** (`crucible6.evalx.structure.law_form`; the review's "rewrite shape"): for
each reaction, the sorted stoichiometric coefficient pattern of each side at the SPECIES level plus whether a
catalyst is required, e.g. `X + Y -> Z + W [cat]`, `2X -> Y`. A world is *novel* if it has a law form absent from
the union of the training worlds' law forms. Justification: agents observe species, never atoms (atom types are
hidden by design), and every coefficient (energies, activation thresholds, masses, conductances, mobilities) and
every label is excluded, so two worlds with the same law forms present the same kinds of transformation and differ
only in which species play which role and in numbers; a novel law form is a kind of transformation the training
worlds never contain. Under contract v1 the expressible universe is 18 forms for ANY budget
(`structure.law_form_universe`: reactant and product patterns in {1, 2, 1+1}, catalysed or not); 4 of them
(`X -> Y`, `2X -> 2Y`, with/without catalyst) can never conserve atoms between two distinct compositions, so every
budget yields at most the same 14 (the default budget's enumerated support has exactly these 14).

**Secondary fingerprints (reported with their own same-budget baseline; NOT gating):**
* atom-level *rewrite class* (`structure.reaction_class`): the hidden atomic rearrangement, canonical under
  renaming of atom types, plus catalysis (e.g. `AB + CDE -> ABC + DE`); with the exhaustively enumerated default
  support (166 classes). It separates the budgets, but only because OOD molecules have 4-5 atoms and up to 5
  interacting atom types: extrapolation along the composition-size axis of the same law form, invisible to an
  agent except through which species can transform into which;
* molecule-size motif (`gen.fingerprint.reaction_motif`) and WL topology hash of the species/reaction graph (the
  latter is so fine that same-budget worlds look novel too);
* functional novelty: whether a novel structure's reaction fired spontaneously in the 2,000-tick admission run or
  is an obtainable exothermic reaction (an intervention opportunity).

**Pilot (seeds >= 9,600,000; run with the rewrite class as the then-candidate primary, before the review).** Non-
admitted chemistries (1,000 training, 300 held-out, 300 OOD): 151 of the 166 support classes seen in training;
2/294 held-out and 188/229 OOD worlds with reactions novel by rewrite class. Admitted worlds (300 / 100 / 100;
raw `acceptance/E6/pilot-pilot-20261206T045304Z-*`): rewrite-class novelty held-out 8/100, OOD 74/100 (all outside
the default support; novel classes involve 4-5-atom molecules in 272 of 297 occurrences); 73/74 novel OOD worlds
functional; size-motif novelty held-out 0/100, OOD 69/100; WL novelty held-out 75/100, OOD 100/100. Law forms
were not computed in that pilot; the review measured 14 = 14 shapes. The thresholds below apply to law forms.

**Criteria (all must hold; gating fingerprint = law form).**
* **E6.C1** all 1,000 / 200 / 200 admitted worlds generated (held-out after dropping duplicates); no failure.
* **E6.C2** OOD worlds with a novel law form: Wilson 95% lower bound >= 0.50.
* **E6.C3** same-budget baseline: held-out worlds with a novel law form: Wilson 95% upper bound <= 0.10.
* **E6.C4** OOD minus baseline: unpaired bootstrap (10,000 resamples, seed 6) 95% CI lower bound >= 0.40.
* **E6.C5** among OOD worlds with a novel law form, the fraction where a novel-form reaction fired spontaneously
  in the admission run or is an obtainable exothermic reaction: Wilson 95% lower bound >= 0.50 (fails if there is
  no novel OOD world).

**Does not establish:** that learners can discover or transfer to any structure (L2/L4). A FAIL here is the
expected and correct M1 result, not a defect of this procedure.

## E10 — reference and batched backends share validated semantics  (`E10/v1`, M1 scope)

**Units.** 55 worlds (30 default, 10 dense, 10 ood_chem, 5 large) x 2 policies (`random` seed_used + 101;
`chemist` seed_used + 103) x 1,000 ticks: 110 trajectories.

**Procedure.** Phase A (reference, worker processes): closed-loop `ref.step` runs record actions, the canonical
state digest after every tick (`kernel.canon.state_digest`) and a canonical digest of every tick's events (sorted
keys, int64, reaction counts truncated to the world's R). Phase B (JAX on CPU, one process): the recorded actions
drive (1) `jaxb.step` per world, comparing state and events digests after every tick; (2) `jaxb.batch_step` with
all trajectories of a config in ONE batch (different reaction and source counts: padded layout), every tick;
(3) `jaxb.rollout` and (4) `jaxb.batch_rollout` (scan, chunk="auto"), final states. Power control: per config,
the first trajectory is re-run through `jaxb.step` with one action changed (first tick >= `T // 10 +
hash4(seed_used, 0, STREAM_LEARNER, 8_000_000) % (T // 2)` with an agent able to TURN; TURN_L <-> TURN_R).

**Criteria (all must hold).**
* **E10.C1** >= 50 admitted worlds; all 110 reference trajectories recorded and compared; no unit fails.
* **E10.C2** `jaxb.step`: state digest and events digest equal after every tick of every trajectory.
* **E10.C3** `jaxb.batch_step` (one batch per config): equal after every tick of every trajectory.
* **E10.C4** `jaxb.rollout` and `jaxb.batch_rollout` final states equal the reference final state.
* **E10.C5** each power control's first mismatch is exactly the perturbed tick (4/4 configs).

**Does not establish:** semantics across world *scales* in the M7 sense (coarse-grained vs fine worlds); GPU or
multi-host backends.

## E12 — experiments resume reproducibly after interruption  (`E12/v1`)

**Units.** 12 runs (6 default, 3 dense, 3 ood_chem) x 1,500 ticks, each a recorded world experiment executed as a
separate OS process (`python -m crucible6.evalx.proc_e12 job ...`): `kernel.runner` on the reference backend,
trace level 3, checkpoint every 100, chunk 25, durable (fsynced) writes, `OnlineLearner` (seed_used + 307) whose
state is checkpointed with the world.

**Procedure per run.** (1) Reference: the job command runs uninterrupted into its own store. (2) Interrupted: the
identical command, into a second store, is SIGKILLed per `proc_e12.kill_plan(seed_used)`: 2 kills (one external,
one internal, hash-chosen order) plus a third of hash-chosen kind in about half of the runs. Positions are fractions
(hash-chosen) of the run REMAINING at each attempt: external = the orchestrator polls the committed log and kills
when it reaches the target tick, after a further hash-chosen 0-30 ms delay (an arbitrary point of the process's
work); internal = the job kills itself at the k-th occurrence of a write-protocol stage (after a chunk's actions /
events / hashes payload, after its commit record, after checkpoint blobs, after a checkpoint record) or mid-tick
(between the policy call and the transition at a target tick). After the planned kills the identical command is
re-invoked until it completes. (3) Compare with the reference and replay-verify the interrupted store.

**Criteria (all must hold).**
* **E12.C1** >= 10 runs; every run has >= 1 landed kill (SIGKILL while its final checkpoint was not yet
  committed); >= 20 landed kills in total, >= 8 external and >= 8 internal; no unit fails.
* **E12.C2** every interrupted run completes with the reference's final state hash (12/12).
* **E12.C3** history digest (hash-chained log) and final learner state equal the reference (12/12).
* **E12.C4** the committed `log/` and `checkpoints/` directories are byte-identical to the reference's (abandoned
  tails set aside), no referenced blob missing (12/12).
* **E12.C5** every resumed run passes a full verified replay (every tick's state hash) (12/12).

**Does not establish:** recovery from machine/power loss (fsync ordering is exercised but not a real power cut);
resumption of the L1 PPO training loop (`learn/train.py`, `scripts/l1_run.py` have no checkpoint/resume: review
R-K-4; proposed to workstream EL in docs/status/N.json), so E12 covers kernel-recorded world experiments with a
stand-in stateful learner only; concurrent writers and storage corruption (C6-K-1, C6-K-2).

---

## E12/v2 — M3 PPO training runs resume reproducibly after interruption  (`E12/v2`)

**Why a new version.**
* E12/v1 covers kernel-recorded world experiments with a stand-in learner. It does not cover the PPO training loop
  (review R-K-4).
* E12/v2 covers M3 PPO training runs (`scripts/m3_pilot.py train`) with R2 crash resume:
  * `scripts/m3_resume.py` is the driver;
  * `scripts/m3_killhook.py` holds the kill hooks;
  * `tests/test_m3_resume.py` holds the unit tests.
* Proposal and approval: `docs/status/EL_E12v2_proposal.md` (3302e051b) and lead rulings D6-63 / D6-64.
* E12/v1 stays as it is. This section is new. `accept E12` without `--version` still runs E12/v1.

**Determinism premise** (measured before this section; proposal section 2): the trainer is bit-deterministic on XLA
CPU, single-device and 4-device data parallel, in every comparison made:
* run to run;
* across thread counts and XLA thread flags;
* across chunking;
* across a mid-run host round trip of the full carry.

The criteria are therefore BYTE EQUALITY of whole files, with no tolerance. E12.C6 re-establishes the premise at
full length.

**Units.** 12 training runs, each a separate OS process under a fixed taskset.
* Common settings: F2 L1i-r, the recorded 1,024-world training pool (content hash in `docs/status/EL_M3_pools.json`),
  no-channel arm, team_intake, m3_pilot.HP, 64 worlds.

| type | trainer | CPU-set width | count bonus | runs | updates | chunk | checkpoint every |
|---|---|---|---|---|---|---|---|
| A | 4-device data parallel | 8 | no | 5 | 160 | 10 | 20 |
| B | single device | 4 | no | 4 | 80 | 10 | 10 |
| C | 4-device data parallel | 8 | yes (the frozen D6-53 bonus) | 3 | 160 | 10 | 20 |

* Every run crosses 8 checkpoints, the last one at the final update.

**Environment and command.** Every execution of a unit uses the IDENTICAL command line and the IDENTICAL environment,
apart from the kill variable `CRUCIBLE6_E12V2_KILL`. That variable is set only in interrupted executions.
* The command line is `taskset -c <the unit's CPU set> python scripts/m3_pilot.py train --family F2_assay_novice
  --level L1i-r --arm nochannel --seed <s> --updates <n> --chunk <c> --ckpt-every <k> --devices <d>
  [--count-bonus] --out <dir>`, run from `crucible6/`.
* The environment holds `PYTHONPATH=src:scripts`, `JAX_PLATFORMS=cpu`, `CUDA_VISIBLE_DEVICES=""` and
  `OMP_NUM_THREADS=2`.
* For A and C it also holds `XLA_FLAGS="--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=true
  intra_op_parallelism_threads=2"`. For B, XLA_FLAGS is unset.
* The kill variable never enters identity.json or any compared file. tests/test_m3_resume.py checks this with a set
  but never-firing value.
* identity.json records the following, and any re-invocation that differs is refused before any write:
  * every argument except --out;
  * HP, the learner header and the count-bonus declaration;
  * the pool content hash and the git tree hashes of crucible6/src and crucible6/scripts (with a dirty digest);
  * python / numpy / jax / jaxlib / flax / optax versions, and XLA_FLAGS, JAX_PLATFORMS, OMP_NUM_THREADS,
    JAX_ENABLE_X64 and CUDA_VISIBLE_DEVICES.

**CPU sets (fixed; recorded per unit in plan.json).**
* The DP units (A, C) take the 8-CPU lanes 24-31, 32-39, 80-87 and 88-95, round-robin in unit order.
* The B units take the 4-CPU lanes 48-51 and 52-55.
* A unit's reference, its interrupted execution and its negative controls run on the SAME CPU set. The E12.C6 second
  reference runs on the next lane of the same width.
* The orchestrator itself runs under `taskset -c 24-27`.
* CPUs 40-47 and 96-111 are never used.

**Seeds** (learner seeds; the worlds are the recorded pool).

| use | seeds | status |
|---|---|---|
| evidence (this procedure) | 12,000 + i, i = 0..11 in unit order (A0-A4, B0-B3, C0-C2) | registered run |
| pilot (`--scale pilot`: 1 A, 1 B, 1 C at half length) | 19,000 + i | development data only, never evidence |
| quick (`--scale quick`: 1 A, 1 B at 1/8 length) | 19,500 + i | development data only, never evidence |

**Procedure per unit.**
1. Reference: run the command uninterrupted into `units/<u>/ref`.
2. Interrupted: run the identical command into `units/<u>/int`, SIGKILLed per `proc_e12v2.kill_plans`, then
   re-invoked until `complete.json` exists.
   * **Kill plan.** Each run gets 2 kills (one external, one internal, hash-chosen order). About half the runs get
     a third, of hash-chosen kind. Draws are `rng.hash4` on the learner seed.
   * **External kill.** The orchestrator waits until the process has passed its resume point, then until
     curve.jsonl reaches a target update, then a further 0-3 s, and sends SIGKILL. The target is a hash-chosen
     fraction of the updates remaining after the newest committed checkpoint, capped one chunk before the end.
   * **Internal kill.** The job kills itself at the k-th occurrence of one stage:
     * `mid_update`: a timer thread, k >= 4, fires frac x the fastest chunk so far;
     * `curve_partial`: frac of a chunk's curve bytes written;
     * `curve_synced`;
     * `ckpt_partial`: frac of a checkpoint file's bytes written to its .tmp;
     * `ckpt_renamed`: files in place, commit record not written;
     * `ckpt_committed`;
     * `resume_loaded`: in a re-invoked process, after its restart point.

     k is a hash-chosen position among the remaining occurrences. Internal kinds are assigned round-robin over all
     runs' internal slots, and `resume_loaded` is never a run's first kill. Every kind therefore has at least 2
     planned kills (15 internal and 16 external planned in all).
   * **Landed kill:** the process ended by SIGKILL while `complete.json` did not exist.
3. Compare the interrupted directory with the reference.

**Compared and uncompared files** (scripts/m3_resume.py).
* COMPARED, whole files byte for byte:
  * identity.json, meta.json, init.msgpack;
  * curve.jsonl, checkpoints.jsonl;
  * every state_UUUUU.msgpack (the full trainer carry minus the constant pool tensors);
  * every ckpt_UUUUU.msgpack, final.msgpack, complete.json.

  The two directories must hold the same set of these files.
* NOT COMPARED:
  * train.log (wall-clock times; resume and refusal records);
  * timing.jsonl (wall-clock times);
  * SHA256SUMS (it covers the uncompared files);
  * aside/, where resume sets aside abandoned curve tails, torn or refused records, refused or uncommitted
    checkpoint files, and leftover .tmp files. Abandoned curve rows are checked under E12.C3.

  No file is compared field by field.

**Negative controls.** These run for one A unit (A1) and one B unit (B1), on that unit's CPU set.
* Base: the identical command with `CRUCIBLE6_E12V2_KILL=ckpt_committed:2`, which kills the process right after its
  second commit record.
* Detection controls, each on a copy of the base. The identical command is then re-invoked:
  * (a) the newest committed state file truncated to a hash-chosen 5-95% of its bytes;
  * (b) one hash-chosen bit of it flipped (same size);
  * (c) the last commit record torn to a hash-chosen strict prefix.
* Refusal controls, each on a copy of the base, re-invoked with one change:
  * (d) `--seed` + 1;
  * (e) `--count-bonus` toggled;
  * (f) `--devices` 4 to 1 (A; XLA_FLAGS unset), or 1 to 4 (B; DP XLA_FLAGS);
  * (g) `--n-train-worlds 512`, the first 512 worlds of the recorded pool, so a different pool;
  * (h) XLA_FLAGS plus ` --xla_cpu_multi_thread_eigen=false`.

**Criteria (all must hold).**
* **E12.C1** 12 runs. Every run has at least 1 landed kill. At least 24 landed kills in total: at least 8 external,
  at least 12 internal, and at least 2 landed of each of the 7 internal kinds. No task fails. Every interrupted run
  reaches complete.json.
* **E12.C2** For 12 of 12 runs, the final full-carry state file `state_<final>.msgpack` and `final.msgpack` are
  byte-identical to the reference's. Together they hold the parameters, the optimiser state (including the step
  count, hence the LR schedule position), the per-group RNG, n_updates, the recurrent state, the env state, the
  rollout key and the counts.
* **E12.C3** For 12 of 12 runs, `curve.jsonl` is byte-identical to the reference's. Every complete row set aside in
  `aside/` equals the reference's row for the same update, and a trailing fragment is a byte prefix of a reference
  row.
* **E12.C4** For 12 of 12 runs, every compared file is byte-identical, the file sets are equal, and nothing a commit
  record references is missing.
* **E12.C5** Detection controls (a)-(c), for both units (6 of 6):
  * exit 0 and complete.json;
  * train.log records the refusal ((a), (b): "REFUSED" and the failing file) or the torn record set aside ((c));
  * the run resumes from the previous checkpoint;
  * every compared file is byte-identical to the unit's reference.

  Refusal controls (d)-(h), for both units (10 of 10):
  * exit 3, with "REFUSED: identity differs" in the output;
  * the directory's tree digest is unchanged.
* **E12.C6** For one unit per type (A0, B0, C0), a second uninterrupted reference, on the next lane of the same
  width, is byte-identical to the first in every compared file (3 of 3).

**Does not establish:**
* recovery from machine or power loss (fsync ordering is exercised, but there is no real power cut);
* resume on another machine, CPU model, or jax / jaxlib / XLA version (identity refuses a version or XLA-flag
  change; bit-exactness across them is not claimed);
* data-parallel runs with other thread flags or CPU-set widths;
* runs much longer than the units (thousands of updates);
* the channel and shared arms, the predictive learner (PL.predict) and v4 worlds;
* evaluation (`m3_pilot eval` is re-run, not resumed);
* the diagnostic `--continue-finished` (formerly `--resume`), which by design is not reproducible and is refused on
  an unfinished run;
* storage corruption other than (a)-(c);
* concurrent writers; GPU;
* anything about learning.

**Run.** From `crucible6/` on a clean commit, after the lead's registration:

`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH=src taskset -c 24-27 python -m crucible6.evalx.accept E12
--version E12/v2`

Cost: about 19-20 CPU-hours, about 45-60 min wall.

**Pilots run before this section was frozen** (instrument checks; development data only, seeds >= 19,000; raw under
`/workspace/crucible6-runs/acceptance/E12/`).
* **quick** (`pilot-quick-20261207T153928Z-3302e051b`; R2 uncommitted at the time, dirty tree):
  * 2 units, A at 40 updates and B at 20;
  * 6 of 6 kills landed: 3 external, plus mid_update, curve_partial and curve_synced;
  * E12.C2-C4: 2 of 2;
  * controls on B: 3 of 3 detected (fell back to u=10), 5 of 5 refused;
  * 16 min wall.
* **pilot** (`pilot-pilot-20261207T155558Z-d82fdc7b1`; commit d82fdc7b1, clean; SHA256SUMS sha256
  fabb6ffe66f3cc26…):
  * 3 units: A and C at 80 updates, B at 40;
  * 7 of 7 kills landed: 3 external, plus mid_update, curve_partial, curve_synced and ckpt_partial;
  * E12.C2-C4: 3 of 3;
  * controls on A and B: 6 of 6 detected (each resumed from the previous checkpoint), 10 of 10 refused before any
    write;
  * E12.C6: 1 of 1;
  * 22 min wall, about 2.6 CPU-hours.
* The pilots did not exercise ckpt_renamed, ckpt_committed and resume_loaded as planned kills. Those stages are
  covered by tests/test_m3_resume.py. The controls' base kill is ckpt_committed, and one quick external kill landed
  between a rename and its commit record (the files were set aside).
* No procedure change followed from the pilots.

---

## E6/v2 — hidden-law structures outside the training structural distribution, on v2 worlds with generated law conditions  (`E6/v2`)

**Why a new version.** E6/v1 FAILED as registered (record `crucible6/evidence/E6.json`, commit b30608a42: 0/200 OOD
worlds with a novel law form, 14 = 14 forms under every v1 budget; review M1_REVIEW R-E6-1, defect C6-E6-1). Contract
v2 ruling L15 and amendment v2.1 (`docs/INTERFACE_CONTRACTS_v2_1_LAW.md`, workstream D2) add generated reaction
CONDITIONS written in a typed, bounded law-expression language, so the structure of a hidden law can now grow with a
budget. E6/v1 stays as it is; this section is new.

**Prerequisites (the runner refuses otherwise).** (1) Workstream CD's integration of amendment v2.1 sections 1, 5 and
9.1-9.2 is merged into c6/n: `gen.generate_admitted(cfg, seed)` draws `params["rx_cond"]` (int32[R, L], one condition
per reaction) for v2 worlds with `cfg.m2.law_conditions` True, admission re-validates it (check (a)), and `ref.step`
gates spontaneous reactions with it; the commit of that integration is recorded in the evidence. (2) The lead has
registered E6/v2 in ACCEPTANCE_MANIFEST.json against this file's sha256.

**Sets** (FULL v2 world generation with admission, conditions on; every world from `gen.generate_admitted` with the
deterministic seed walk, seed_used and tries recorded):

| set | config | generator seeds | role |
|---|---|---|---|
| REF | `WorldConfig(m2=M2Config())`: default chemistry, default `LawBudget()` (D4, S8), `law_conditions=True` | 7,000,000 + i, i < 1,000 | training vocabulary |
| SAME | as REF | 7,100,000 + i, i < 500 | same-budget baseline (held out; a world whose seed_used equals a REF world's is dropped and counted) |
| OOD-LAW | as REF but `M2Config(law=LawBudget(depth_max=6, size_max=16))` | 7,200,000 + i, i < 200 | structural OOD (the amendment's reference OOD law budget) |
| OOD-CHEM | as REF but the E6/v1 OOD chemistry (`ChemistryBudget(n_atoms=5, max_atoms_per_species=5, n_species=10)`), default `LawBudget()` | 7,300,000 + i, i < 200 | chemistry-only arm: must stay near 0 (a chemistry budget alone creates no new law form) |

These seeds are disjoint from E6/v1 (6,000,000-6,400,199), D2's registered sets (0-999, 1,000,000-1,000,499,
2,000,000-2,000,199, 3,000,000-3,000,199), D2's calibration pilot (5,000,000+) and every pilot of this workstream
(>= 9,000,000).

**Fingerprint (structural, not coefficient-level): the condition skeleton** (`law.fingerprint(rx_cond, K, "skeleton",
params)`, amendment 7.1): every leaf becomes `x`; operators are reduced to arity classes (A = + - * min max, U = >>,
T = ITE, C = < ==, B = and or, N = not) after AC-canonicalisation, all children sorted. It is the nesting form of the
law: no constant, shift amount, species index, species role, field family, threshold or energy enters it, so worlds
that differ only in numbers or in which quantities are read have equal skeletons, while a new skeleton is a new way
of composing a local law. K, compositions and coefficient patterns (the R-E6-1 artefact) cannot enter it; the
OOD-CHEM arm measures exactly that. `V` = the set of skeletons over all REF conditions. For a set X:
`world_unseen(X)` = fraction of X's worlds with at least one condition whose skeleton is not in V;
`mech_unseen(X)` = the same over conditions.

**Nontriviality on realistic fields** (OOD-LAW worlds; the same measurements are reported for SAME and OOD-CHEM).
For each world, the reference backend runs 300 ticks from the admitted initial state with every agent acting by
the state-independent rule `rng.uniform_int(seed_used + 401, tick, STREAM_LEARNER, agent, n_actions)` (uniform over
all v2 actions, so bonds and excitation can occur). After ticks 25, 50, ..., 300 the fields
`law.cell_fields(np, cell_heat, cell_excite, law.bond_degree(np, cell_bond), matter planes)` are built from the state
and every condition is evaluated with `law.eval_np` on the non-rock cells. A condition is *constant* if it takes one
truth value on every non-rock cell at all 12 samples (always true or always false), else *non-constant*. A second,
counterfactual run uses identical params except `rx_cond` = `law.empty(R, L)` (every condition true) and the same
actions; a reaction's *firing changed* if its total spontaneous firing count over the 300 ticks (sum of
`events["rx_cell_count"]`) differs between the two runs.

**Criteria (all must hold).**
* **E6v2.C1** all 1,000 / 500 / 200 / 200 admitted worlds generated (SAME after dropping duplicates), no failure; in
  every world `rx_cond` has R rows, every row is non-empty and valid under its world's budget
  (`law.validate(row, K, size_max, depth_max, stack_max)`).
* **E6v2.C2** OOD-LAW `world_unseen`: Wilson 95% lower bound >= 0.50.
* **E6v2.C3** same-budget baseline: SAME `world_unseen`: Wilson 95% upper bound <= 0.05.
* **E6v2.C4** chemistry-only arm: OOD-CHEM `world_unseen`: Wilson 95% upper bound <= 0.05.
* **E6v2.C5** OOD-LAW minus SAME `world_unseen`: unpaired bootstrap (10,000 resamples, seed 6) 95% CI lower bound
  >= 0.40.
* **E6v2.C6** among OOD-LAW conditions with an unseen skeleton, the fraction non-constant on realistic fields: Wilson
  95% lower bound >= 0.50.
* **E6v2.C7** OOD-LAW worlds in which at least one reaction whose condition has an unseen skeleton has its firing
  changed against the all-true counterfactual: Wilson 95% lower bound >= 0.50 (over all 200 OOD-LAW worlds).

**Diagnostics (reported, not gating).**
* **D1, is the novelty only size?** OOD-LAW conditions split into those within the default limits (size <= 8 and
  depth <= 4) and beyond them: `mech_unseen` and `world_unseen` (worlds with an unseen skeleton among their
  within-limit conditions) for each part, the size and depth distributions of unseen skeletons, and the number of
  distinct unseen skeletons. Expected: within the limits 0, because REF covers the default budget's skeleton support
  (D2 measured 0/394 within-limit conditions unseen; this workstream's pilot 0/165). If so, a PASS of E6/v2 means:
  the generator produces law structures that are LARGER compositions (more nodes, deeper nesting) whose skeletons
  never occur in training, not new skeletons at the training sizes. The record states this reading explicitly.
* **D2** the `ops`, `shape` and `exact` levels and the network fingerprint for every set (identity-level at the
  default budget: fresh same-budget worlds look new there too; not novelty evidence); distinct skeletons per set.
* **D3** constancy (always true / always false / non-constant) and firing changes for every set and for all
  conditions, not only unseen ones; bond and excitation occupancy of the sampled fields.
* **D4** admission with conditions on: tries, rejection reasons per set, and the admission report's per-reaction
  condition statistics (amendment 9.1 (m5)) where present.

**Pilot (seeds 9,700,000-9,710,059, run before this section was committed; raw
`/workspace/crucible6-runs/acceptance/E6/pilot-v2-20261206-47d312569/`, script and SHA256SUMS included).** CD's gen
integration had not landed, so conditions were injected: 60 admitted v2 worlds from the current generator (conditions
off), `law.generate(cfg, seed_used, R, budget)` added as `rx_cond`, applied by the reference backend through
`ref.conditions.set_evaluator` (per-reaction evaluation inside the loop, not the contract's snapshot: an
approximation acceptable for calibration only); skeleton vocabulary from 1,000 default-budget conditions sets
(36 skeletons). OOD-LAW budget: 58/60 worlds and 189/354 conditions with an unseen skeleton; within the default limits
0/165 unseen; unseen-skeleton conditions on realistic fields: 120 non-constant, 29 always true, 40 always false
(0.63 non-constant); worlds where an unseen-skeleton condition changed a reaction's firing: 46/60 (0.77). Default
budget: 0/354 unseen; 225/354 non-constant. Bonds and excitation were rare in the sampled fields (130 bonded and 41
excited cell-samples in total). The thresholds of C6 and C7 (0.50) sit below these pilot rates with margin for the
integrated pipeline's differences (snapshot evaluation, admission with conditions on).

**Does not establish:** that learners can infer or transfer to these laws (L2/L4); novelty within the training size
limits (D1); behaviour of the batched backend's condition gate (an E10/v2 matter).

---

## E7/v1 — multiple agents exchange signals, manipulate shared artifacts and persist records  (`E7/v1`)

Contract: INTERFACE_CONTRACTS_v3 (adopted D6-25, rulings M1-M11), sections 3.5-3.10 (utterances, delivery,
TRANSFER, pooled PUSH, invariants), 4.1-4.2 (profiles, observation v3), 7 (marks as records), 9 (E7) and 8.5 ("E7
passes on both backends"). Engineering acceptance, Track D (scripted controllers with privileged design, honest
perception); nothing here is evidence of learning or of agents choosing to communicate.

**Prerequisites (the runner refuses otherwise).** ref v3 (`ref.step(cfg, params, state, actions, utter)`,
`env.observe` v3) is merged into c6/n from c6/cd; the commit is recorded. jaxb v3 is required for E7.C6 only: if it is
not available at run time, C6 is recorded as FAIL ("batched backend unavailable") and E7 cannot pass; the same
version is rerun once jaxb v3 lands (criteria unchanged).

**Generated units.** Three v3 configurations on the default v2 base, `n_symbols = 4`, parallel channel (ruling M1),
line of sight on (ruling M2 default), no voice id (M3), shared mark/speech alphabet (M8):
* `E7-A`: `M3Config()` defaults (bandwidth 2, comm_range 3, default profile), 6 agents;
* `E7-B`: bandwidth 3, comm_range 5 (`hear_far` on), two profiles alternating over slots (default; radius 1 with
  messages), 6 agents;
* `E7-C`: comm_range -1 (unlimited), 8 agents.
10 admitted worlds per configuration (`gen.generate_admitted`, seeds `8,000,000 + 100,000 * config_index + i`),
300 ticks each. Controller (state-independent, `rng.hash4` on STREAM_LEARNER with seed `seed_used + 503`): actions
uniform over all v3 action ids, except that 1/4 of the draws are TRANSFER_E or TRANSFER_M(k); each utterance position
is non-silent with probability 1/2, symbol uniform in [1, S]. Every action and utterance is recorded.

**Designed units (Track D, `crucible6.artifacts.trackd` designs).** 8 placement variants each (4 rotations x mirror)
of: (D1) a bonded boulder of mass in (push_force, 2 push_force] between two agents; (D2) a designed AND-gated
excitation machine with two activation pads; (D3) a record scenario: agent A writes a mark (MARK v) on a matter cell
and then dies of energy exhaustion; agent B walks to a cell from which the marked cell is in its window.

**Criteria (all must hold).**
* **E7.C1 delivery and cost** (generated units, every tick, every ordered pair i != j): an independent delivery
  oracle written from the contract text decides `heard(i -> j)` = both alive AND Chebyshev distance <= comm_range
  (or unlimited) AND j's profile has `messages` AND no ROCK cell strictly between them on the lattice line
  (Bresenham). The receiver's observation must encode exactly the senders the oracle says it hears, with exactly
  the symbols sent (grid `msg_{b}_{s}` at the sender's window cell, or the `heard_{q}_{b}_{s}` summary, as the
  implemented observation places it; the placement rule found in the code is recorded); `events["heard_count"]`
  must equal the oracle's count. Cost, by a per-tick counterfactual (the same tick re-run from the same state with
  speaker i silent, same actions): speaker i's energy differs by exactly `n_nonsilent * utter_cost` and the heat at
  its post-action cell by the same amount when affordable, with every other field equal except utterance fields
  and events; when unaffordable, `agent_utter[i]` is all zero and nothing differs. Zero mismatches. Coverage
  minimums: >= 5,000 delivered utterance-receiver pairs, >= 5,000 range non-deliveries, >= 50 line-of-sight
  blocks, >= 200 `hear_far` summary deliveries (E7-B/E7-C), >= 20 unaffordable (lost) utterances.
* **E7.C2 shared artifact** (D1, D2; 8/8 variants each): a single agent's pooled PUSH on the boulder fails (no
  displacement, push_cost charged); two agents' simultaneous same-direction intents with front cells in the
  component move it exactly one cell, each paying `w = 1 + (mass >> (push_mass_shift + 1))`, with exact
  invariants; the AND-gated machine converts only in ticks where both pads were activated in coincidence (>= 1
  conversion per variant with coincident activation, 0 in a single-agent control episode of equal length and
  activation budget); the v2 6.3 artifact tracker records both agents as users of the moved component and of the
  machine.
* **E7.C3 persistent record** (D3; 8/8 variants): after A's death, B's observation shows the mark (marks channel
  = v at the marked cell). The run is recorded in a `kernel.RunStore` (trace level 3) with a checkpoint after A's
  death; a fresh process restores that checkpoint and replays to B's perception tick: every replayed state hash
  equals the live run's and B's observation there equals the live observation byte for byte.
* **E7.C4 TRANSFER and accounting** (generated units, every tick): the energy and atom identities of contract
  v3 3.10 hold exactly (utterance cost as heat; births ledgered if any); every TRANSFER attempt succeeds iff an
  alive agent stands on the giver's front cell and the amount n of contract 3.7 is > 0; on success the giver loses
  exactly n (energy, or units of k), the receiver gains n minus any cap excess (which appears as heat at the
  receiver's cell), and the receiver's `agent_recv_energy` / `agent_recv_units` after the tick equal what it
  received; failed transfers move nothing (cost charged). Zero mismatches. Coverage minimums: >= 200 successful
  TRANSFER_E, >= 100 successful TRANSFER_M, >= 200 failed transfers.
* **E7.C5 checker power** (negative controls, each injected into a copy of a real transition or observation at a
  hash-chosen tick; every one must be reported at that tick): a delivered symbol altered; a message shown to an
  out-of-range receiver; a line-of-sight-blocked pair delivered; an utterance charged twice; a TRANSFER_E that
  creates one unit of energy; a `recv_*` field off by one; the mark erased in the restored D3 state. 7/7 kinds
  detected, 100% of injections.
* **E7.C6 both backends**: every generated trajectory (recorded actions and utterances) and every designed episode
  replayed on jaxb v3 equals the reference bit for bit (canonical state hash and events after every tick).

**Does not establish:** that learners exchange signals or that signals carry meaning (L3); that records improve
collective learning (L8); behaviour at population scale (M11: deferred to M7).

**No pilot has been run for E7/v1** (ref v3 does not exist yet); the coverage minimums are conservative guesses
from the M3 prototypes (2,591 listener interventions in the scout/forager prototype) and are part of the
preregistration. A coverage shortfall is reported as FAIL of that criterion.

---

## E7/v2 — multiple agents exchange signals, manipulate shared artifacts and persist records  (`E7/v2`)

**Deviation record (E7/v1 -> E7/v2; written before ANY E7 run: E7/v1 was registered at feat 3c62454f7 and never
run).** While checking ref v3 against E7/v1, workstream CD found four problems (docs/status/CD.json
contract_issues_v3); the lead ruled on them (D6-26):
* **V3-5, line of sight (ruling M12).** Bresenham lines are not symmetric: 32 of the 120 offsets within Chebyshev 5
  give different cell sets for A->B and B->A. The contract reading stands: the line runs from SENDER to RECEIVER
  with the integer error form and tie-breaking of `ref.step3.bresenham` (err = dx - dy; e2 = 2 err; x steps when
  e2 > -dy, then y steps when e2 < dx); the cells strictly between are checked and any ROCK blocks. The asymmetry is
  a documented property of the world. E7's oracle draws sender->receiver with its own code (no import of
  `ref.step3`). E7/v1 did not fix the direction.
* **V3-9, heard_count (ruling M13).** `events["heard_count"][j]` = number of senders i with a non-silent end-of-tick
  frame and reach(i->j) (contract 3.10). E7/v1 defined heard(i->j) without "i spoke"; the oracle now counts only
  speaking senders.
* **V3-10, utterance-cost counterfactual (high).** E7/v1 required the silent-speaker re-run to differ only in the
  speaker's energy and the heat at its cell. Under the contract that is false: step 6 spreads the utterance heat
  (conduction, radiation, heat-activated processes) and a speaker that pays its last energy dies (CD measured 1,027
  exact of 2,020 paid utterances). E7/v2 replaces it with two checks with exact pass rules (E7v2.C2, E7v2.C3).
* **V3-11, observation prerequisite.** E7/v1 named "env.observe v3 merged from c6/cd", but env/ is not CD's: EL
  writes the reference `env.observe` v3 and WS-M has a batched `jaxb.observe_v3` (c6/m 970484256, contract 4.2).
  E7/v2 requires both on feat/crucible-6-universe and adds an equality criterion (E7v2.C9).
Also changed, found by the oracle pilot below: E7/v1's TRANSFER coverage could not be reached by the random
controller on 32 x 32 worlds (0 successful TRANSFER_M in 1,800 agent-ticks: agents rarely face one another and
start with empty carry), so TRANSFER gets its own crowded unit set with a face-and-give controller (E7-T).

**Prerequisites (the runner refuses otherwise).** On feat/crucible-6-universe and merged into c6/n: (1) ref v3
(present since feat 754f8316a); (2) the reference `env.observe` v3 (EL) and `jaxb.observe_v3` (WS-M); (3) jaxb v3
`step` (bit-equal to ref v3; c6/m 1924c8d07) for E7v2.C8; (4) the lead's schema3 patch (CD V3-1), so that
`config.WorldConfig` carries `m3` and `kernel.canon` hashes the FULL v3 state (header version 3; today it hashes only
the base fields, which would make E7v2.C5 and E7v2.C8 blind to agent_utter, agent_recv_* and agent_respawn). The
commits of all four are recorded in the evidence.

**Generated units (delivery and cost).** Configurations E7-A, E7-B, E7-C exactly as in E7/v1 (v2 base, n_symbols 4,
parallel channel, line of sight on, no voice id, shared alphabet; E7-A `M3Config()` 6 agents; E7-B bandwidth 3,
comm_range 5, two profiles alternating (default; radius 1 with messages), 6 agents; E7-C comm_range -1, 8 agents).
10 admitted worlds per configuration (`gen.generate_admitted`), generator seeds `8,500,000 + 100,000 *
config_index + i` (config_index 0, 1, 2), 300 ticks each. Random controller as in E7/v1 (state-independent;
`rng.hash4` on STREAM_LEARNER with seed `seed_used + 503`: actions uniform over all v3 action ids except that 1/4 of
the draws are TRANSFER_E or TRANSFER_M(k); each utterance position non-silent with probability 1/2, symbol uniform
in [1, S]). Every action and utterance is recorded.

**TRANSFER units (E7-T).** 12 x 12, 8 agents, v2 base, `M3Config(comm_range=3)`; 10 admitted worlds, seeds
`8,800,000 + i`, 300 ticks. Declared test setup: the initial state gives every agent 2 units of every species in
carry (the rest of the admitted state unchanged). Face-and-give controller (Track D, privileged positions;
`rng.hash4` on STREAM_LEARNER with seed `seed_used + 607`): for each alive agent, if an alive agent stands on a 4-
neighbour cell, with probability 0.8 it turns towards the first such neighbour in the order N, E, S, W (TURN_R if
(d - dir) mod 4 == 1, else TURN_L) and, when already facing it, gives (TRANSFER_M of its first carried species with
probability 0.5 if it carries anything, else TRANSFER_E); otherwise MOVE with probability 0.5 or a uniform action id.
Utterances as the random controller.

**Designed units (Track D)** D1 (bonded boulder), D2 (AND-gated machine) and D3 (record after the writer's death),
8 placement variants each, exactly as in E7/v1.

**Criteria (all must hold).**
* **E7v2.C1 delivery (M12, M13)** (generated units, every tick, every ordered pair i != j): the independent oracle
  (`evalx.comm.e7oracle`: reach = both alive, i != j, Chebyshev distance <= comm_range or unlimited, receiver
  profile has messages, and with line of sight no ROCK on the sender->receiver line cells) must equal (i) the
  implementation's inbox (`ref.step3.inbox`, the observation's input), (ii) what every receiver's `env.observe` v3
  observation encodes (grid `msg_{b}_{s}` at the sender's window cell or the `heard_{q}_{b}_{s}` summary, decoded per
  the implemented placement rule, which is recorded), and (iii) `events["heard_count"]`, counting only speaking
  senders (M13). Zero mismatches. Coverage minimums: >= 5,000 delivered (speaking sender, receiver) pairs, >= 5,000
  range non-deliveries, >= 200 line-of-sight blocks, >= 500 deliveries from senders outside the receiver's window.
* **E7v2.C2 utterance cost, local exactness (V3-10 check a)** (generated units: every alive speaker i with a
  non-silent utterance, every tick): both arms re-run from the same state with the same actions with
  `ref.step3.step_v3(..., environment=False)`, arm S with the utterance and arm Q with speaker i silent. Pass rule:
  the only differences are agent_energy[i] and agent_last_denergy[i] by exactly c = n_nonsilent x utter_cost (Q - S),
  cell_heat at i's post-action cell by exactly c (S - Q), and agent_utter[i] (the utterance itself). A speaker death
  in S counts as expected only when energy_i in Q equals c (it paid its last energy); its consequences (slot i's own
  fields; its carry dropped on its cell) are then allowed, and those cases are reported separately. An unaffordable
  utterance (S sends nothing) requires S == Q on every field. Any other difference fails. Coverage: >= 5,000 paid
  utterances checked and >= 30 unaffordable ones.
* **E7v2.C3 utterance cost, full-dynamics accounting (V3-10 check b)** (the same utterances, both arms with the real
  step `ref.step`): agent_energy[i] and agent_last_denergy[i] differ by exactly c (Q - S); each arm satisfies the exact
  energy and atom identities of contract 3.10 (from the common pre-tick state); every difference in a field other
  than the energy-carrying fields (cell_heat, ledger_energy_out) and agent_utter[i] is explained by an enumerated
  cause and counted: **speaker death** (S kills the speaker, allowed only when energy_i in Q equals c: slot i's own
  fields, and cell_matter within Chebyshev 1 of its cell: the dropped carry after one tick of mobility), or a
  **heat-activated process whose threshold was crossed** (cell_matter, cell_excite, cell_bond or cell_mark within
  Chebyshev 2 of the speaker's post-action cell, while the arms differ in at least one heat-threshold process count:
  per-reaction spontaneous firings `rx_cell_count` (activation, heat + delta_e >= 0, heat-reading law conditions,
  which also read neighbour sums), `ex_fired` (heat-gated excitation firing), `bond_units_broken` (bond melting).
  Radius 2 is one tick's reach: neighbour-sum conditions (1) plus mobility or melting after conduction (1).) Any
  unexplained difference fails. Counts per cause are reported. Reading recorded for the lead: the lead's ruling
  names reactions; excitation firing and bond melting are the other two heat-threshold processes of v2 step 6 and are
  enumerated the same way.
* **E7v2.C4 shared artifact** (D1, D2; 8/8 variants each): exactly E7/v1 C2.
* **E7v2.C5 persistent record** (D3; 8/8 variants): exactly E7/v1 C3 (with the full v3 state hashed, prerequisite 4).
* **E7v2.C6 TRANSFER and accounting** (E7-T units, and every generated unit too; every tick): exactly E7/v1 C4's
  rules (exact energy and atom identities; success iff an alive agent stands on the giver's front cell and n > 0;
  giver loses exactly n, receiver gains n minus cap excess, which appears as heat at its cell; agent_recv_energy /
  agent_recv_units equal what was received; failures move nothing, cost charged). Zero mismatches. Coverage on E7-T:
  >= 400 successful TRANSFER_E, >= 400 successful TRANSFER_M, >= 100 failed attempts.
* **E7v2.C7 checker power** (each fault injected into a copy of a real transition, observation or arm at a
  hash-chosen tick; every one must be reported at that tick): E7/v1's seven kinds (a delivered symbol altered; a
  message shown to an out-of-range receiver; a line-of-sight-blocked pair delivered; an utterance charged twice; a
  TRANSFER_E that creates one unit of energy; a recv field off by one; the mark erased in the restored D3 state) plus
  heard_count off by one (M13), one unit of utterance heat on a neighbour cell in the environment-free S arm (C2),
  and a non-energy change outside the radius-2 cone in the real S arm (C3). 10/10 kinds, 100% of injections.
* **E7v2.C8 both backends**: every generated, E7-T and designed trajectory (recorded actions and utterances) replayed
  on jaxb v3 equals the reference bit for bit (canonical full v3 state hash and events after every tick).
* **E7v2.C9 observation agreement (V3-11)**: for every tick of every generated and E7-T trajectory and every agent
  slot, the reference `env.observe` v3 and `jaxb.observe_v3` give equal observations (grid and vec, bit for bit) from
  the same end-of-tick state.

**Pilot (seeds 9,800,000-9,820,001 and 9,830,000-9,830,001; raw
`/workspace/crucible6-runs/acceptance/E7/pilot-v2-oracle/`, script and SHA256SUMS included; ref v3 at feat
754f8316a; before this section was written).** E7-A/B/C, 2 worlds x 300 ticks each: oracle vs `ref.step3.inbox` and
heard_count 0 mismatches; delivered pairs 144 / 271 / 6,271, range non-deliveries 3,693 / 3,848 / 0, line-of-sight
blocks 0 / 18 / 1,324, deliveries from outside the window 0 / 133 / 6,180; check a: 2,759 exact, 30 unaffordable
(identical arms), 7 expected deaths, 0 failures; check b: 2,759 exact (no non-energy difference), 7 explained (deaths),
30 unaffordable, 0 unexplained. Successful transfers with the random controller: 4 TRANSFER_E, 0 TRANSFER_M. E7-T
(2 worlds x 300 ticks): 242 TRANSFER_E and 245 TRANSFER_M successes, 71 failed attempts. The minimums above are
about a third of 5x these pilot totals (the evidence run has 5x the worlds), lower for rare events.

**Does not establish:** as E7/v1.

---

## E7/v3 — multiple agents exchange signals, manipulate shared artifacts and persist records  (`E7/v3`)

**Deviation record (E7/v2 -> E7/v3; a POST-RESULT change, DECISION_LOG D6-32, defect C6-E7-1).** The registered E7/v2
run (feat 74dc11414, clean tree, evaluation seeds 8,500,000+ / 8,800,000+, full scale; record
crucible6/evidence/E7.json) passed C1-C6, C8 and C9 and FAILED C7 with 5/10 fault kinds: symbol_altered,
out_of_range_shown, utterance_charged_twice, recv_off_by_one and utterance_heat_on_neighbour were never injected,
because E7/v2's injector scheduled each kind at the first applicable tick at or after a hash-chosen tick (ticks
104-145 for these five) and the random-controller agents had mostly died by about tick 130, so no applicable event
followed. Every injected fault was detected. This change is made AFTER seeing those results; it changes ONLY C7's
scheduling rule (and the seeds), so the E7/v2 result stands as FAILED, and E7/v3 is a complete rerun of every
criterion on fresh evaluation seeds followed by an independent review. The E7/v2 pilots (120 ticks) could not show
the defect; the E7/v3 pilot below runs the full tick length.

**Unchanged from E7/v2 (by reference, verbatim):** prerequisites; configurations E7-A, E7-B, E7-C and E7-T; the
random and face-and-give controllers (seed offsets 503 and 607); the declared E7-T setup; the designed units D1-D3
with 8 placement variants each; tick counts (300) and world counts (10 per configuration); and criteria C1-C6, C8 and
C9 with every threshold and coverage minimum, the registration amendments of D6-27 (C3 causes; C9: identical support
and max |ref - jaxb| <= 1e-6) and rulings M12-M15. Criterion ids are renamed E7v3.C1 ... E7v3.C9.

**Seeds (fresh, disjoint from E7/v2's 8,500,000-8,800,009, from every pilot and from all other procedures).**
Generated units: `8,900,000 + 10,000 * config_index + i` (E7-A 0, E7-B 1, E7-C 2; i < 10); E7-T: `8,950,000 + i`
(i < 10); all through `gen.generate_admitted`. Pilots use 9,900,000+ (E7-A 9,900,000, E7-B 9,910,000, E7-C 9,920,000,
E7-T 9,950,000).

**E7v3.C7 checker power (the only changed criterion).** During the run, every (unit, tick) of the generated and E7-T
units, and every D3 variant, is tested for each fault kind's applicability (computed on the real transition of that
tick):
1. symbol_altered: an E7-A/B/C tick with at least one delivered (speaking sender, receiver) pair;
2. out_of_range_shown: an E7-A/B tick with a speaking sender and an alive receiver beyond comm_range;
3. los_blocked_delivered: an E7-A/B/C tick with a speaking sender whose pair is blocked only by line of sight;
4. utterance_charged_twice, 9. utterance_heat_on_neighbour, 10. non_energy_change_outside_cone: an E7-A/B/C tick
   with a speaker whose check-a result is "exact" (affordable, no death); the lowest such slot is the speaker;
5. transfer_creates_energy: a unit-tick with a successful TRANSFER_E turn;
6. recv_off_by_one: a unit-tick with a successful TRANSFER (E or M) turn;
7. mark_erased_after_restore: a D3 variant whose restored state was replayed to the reader's perception tick;
8. heard_count_off_by_one: an E7-A/B/C tick with at least one alive agent.
For each kind (index j in this list order), the applicable events are ordered (unit in run order, then tick) and
k = 3 of them are drawn without replacement, uniformly, by a partial Fisher-Yates shuffle driven by
`rng.hash4(0x7E7, j, STREAM_LEARNER, draw)`. At each drawn event, the state of that tick is reconstructed by replaying
the unit's recorded actions and utterances on the reference backend, the fault is injected into a copy of the real
transition, observation, arm or restored state exactly as in E7/v2, and the corresponding check must report it at
that tick. **Pass rule:** for each of the 10 kinds, at least 3 injections, every one detected (30/30). A kind with
fewer than 3 applicable events in the whole run FAILS C7 (a coverage failure, reported with its applicable-event
count), never a silent skip.

**Pilot (pilot seeds 9,900,000+, FULL tick length 300, 2 worlds per configuration, 8 variants; code c6/n
b58feb960 with this section uncommitted; raw `/workspace/crucible6-runs/acceptance/E7/pilot-pilot-20261206T154955Z-
b58feb960`, SHA256SUMS sha256 d319c09735a01de1...).** Every criterion passed. The late-window effect is visible:
applicable events of the generated units end at ticks 77-101 (agents dead; the runs go on to tick 299) and of the
E7-T units at ticks 92-122, which is why E7/v2's schedule (up to tick 152) could miss. C7: applicable events per kind
353 (symbol_altered), 359 (out_of_range_shown), 209 (los_blocked_delivered), 562 (each of the three utterance-cost
kinds), 148 (transfer_creates_energy), 198 (recv_off_by_one), 8 (mark_erased_after_restore), 564
(heard_count_off_by_one); 30 injections drawn at ticks 4-92, 30 detected. Other criteria: C1 0 mismatches (5,207
delivered pairs, 7,921 range non-deliveries, 2,497 line-of-sight blocks, 4,350 deliveries from outside the window);
C2 2,784 paid utterances, 0 failures, 32 unaffordable, 7 expected deaths; C3 0 unexplained (causes: speaker death
16, heat-threshold reaction 1); C4 D1 8/8, D2 8/8; C5 8/8; C6 0 mismatches, E7-T 230 TRANSFER_E, 254 TRANSFER_M, 86
failed; C8 48 trajectories bit-equal; C9 2,400 ticks, 0 support mismatches, worst |diff| 6.0e-8. The pilot's
coverage is below some C2 / C6 minimums only because it has 2 of the registered 10 worlds per configuration (the
E7/v2 full run had 14,108 paid utterances and 2,539 transfers).

**Does not establish:** as E7/v1.

## E8/v1 (proposal) — a formal verification system accepts valid proofs and rejects invalid or circular evidence  (`E8/v1`)

Proposed by workstream H (docs/status/H.json) for registration by the lead in evidence/PROCEDURES.md before any E8
evidence run. Contract v4 5.6 (T1-T8); rulings N7-N9. Engineering acceptance (Track D): it shows that the kernel
behaves as declared. It is not evidence of mathematical discovery (MASTER_SPEC 25: a theorem checker is not
discovered mathematics).

**Prerequisites (the runner refuses otherwise).** `crucible6/src` clean at the recorded commit, which contains
`crucible6.formal`. `wc -l kernel.py` <= 500. F0 = `formal/foundations/F0.mm` with sha256
935dc5aeb86eeae16e1c8fb14c6a0435c09becdf75839febc9b2c4b087541ca8. The F0 corpus text (`formal.f0.corpus_text()`)
has sha256 4b3f7356cf7339a3bacd13714ffa09e545d635bf9b62f9ad4bb08ea6f2d45145. WS-R's review of F0 is recorded (N8).
The external verifiers of docs/env/formal-tools.json are present and their sha256 are checked before the run:
mmverify.py a1586636b9f3b8378932e129a1a8299dab8ad39098eca22480583947d1f644b8 (commit 63a2aa3815cd); metamath-knife
binary 99c0c56ac3721fb39ae52e89f244ced04789cab9342053a27f27e6c21d8b0bdd (tag v0.3.9, commit 5268bcfccbbe, Cargo.lock
1e4ef9f4e07b49a99a1066a8172514dcebcf5ae7843d67b4462ecf8098d1b005, rustc 1.83.0).

**Runner.** `python -m crucible6.formal.e8` (to be written by H after registration). It reuses
`formal.mmdiff`, `formal.mutate` and `formal.provers` exactly as the development harness `scripts/formal_difftest.py`
does. CPU only: `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH=src taskset -c 88-95`, 8 worker processes.
Raw outputs (every case as a `.mm` file, cases.jsonl, SHA256SUMS) go under
`/workspace/crucible6-runs/acceptance/E8/<run>/`. The evidence record is `crucible6/evidence/E8.json`, in the format of
E1-E7.

**Fixed parameters.** Every kernel check uses `kernel.Budget()` (steps 2^22, proof_len 2^16, stack_depth 2^12,
expr_len 2^12) unless a criterion says otherwise. Generated foundations use `gen.FormalBudget()`; the trivial-prover
bound is beta_triv = 200 for FG and 400 for F0. All draws come from `formal.rand` (STREAM_FORMAL = 6).

**Seeds and cases.** Foundations for T1/T2/T3/T4/T5: `gen.foundation(8_300_000 + i)`, i < 200. Foundations for T6:
`gen.foundation(8_400_000 + i)`, i < 100. The admitted seed walk is deterministic; `seed_used` and `tries` are
recorded. For a foundation with seed s:
* reference theorems: `provers.reference_theorems(fd, s, 8, 200)`;
* registry R_s: the first 3 of them, submitted in order;
* citing theorems: `reference_theorems(fd, s + 1, 12, 200, registry=R_s)`, keeping the first 4 whose proof cites
  some `thm.k`;
* trivial-prover theorems (T6 only): 4 items of `Saturation(fd, 200)` at stride len(items) // 4;
* mutants: `mutate.mutants(fd, entries, thm, s, case_index, per_op=2)`;
* random label sequences: 8 per foundation, `mmdiff.random_proof` with `Draws(hash4(s, PH_CASES, 6, 0), PH_CASES)`.

The F0 corpus is used in registry order. Its mutants use seed 20,261,206 with per_op = 2, and 40 random sequences use
`Draws(20_261_206, PH_CASES)`. `mmdiff.cases_for(fd, s, n_ref=8, n_cite=4, n_random=8, n_sat=4)` assembles the T6
cases of one foundation. Development runs used only seeds >= 9,900,000.

**Criteria (all must hold).**
* **E8.T1 valid.** The corpus is the 21 F0 corpus theorems (6 unconditional, 15 conditional; each may cite only
  earlier entries), plus, for each of the 200 T1 foundations, its reference theorems and its citing theorems (each
  against the registry it was built on). Pass on 100% of them:
  * (a) the kernel ACCEPTs it;
  * (b) mmverify.py and metamath-knife both accept its `.mm` translation (`mmdiff.to_mm`);
  * (c) `Registry.reverify(k)` ACCEPTs every registry entry, and `Registry.loads(Registry.dumps())` reproduces every
    registry head;
  * (d) every FG theorem holds in its foundation's model M (`gen.model_holds`), and every unconditional F0 theorem
    holds in the six F0 test models (two-valued wffs, 3-element term domains; `tests/formal_helpers.f0_models`);
  * (e) every reference theorem costs more than 200 kernel steps and is not trivial
    (`Saturation(fd, 200).find(stmt) is None`).

  Coverage: >= 1,200 FG reference theorems, >= 300 citing theorems from >= 150 foundations, and >= 150 theorems with a
  non-empty `$d` set.
* **E8.T2 invalid.** These are the `mutate.OPS` mutants of every T1 theorem. Pass on 100% of them:
  * (a) every mutant of a fixed-class operator is REJECTed with its reason in `mutate.ALLOWED[op]`. The fixed-class
    operators are delete, duplicate, wrong_f, wrong_f_typecode, change_stmt, stmt_typecode and dv_drop;
  * (b) for every swap mutant, the two external verifiers agree, and the kernel's verdict equals theirs. An equivalent
    mutant that is a valid proof is ACCEPTed by all three and counted separately.

  Coverage: >= 2,000 mutants each for delete, duplicate, wrong_f, change_stmt, stmt_typecode and swap;
  >= 800 wrong_f_typecode; >= 300 dv_drop.
* **E8.T3 circular evidence.** Pass on 100%:
  * (a) for every T1 theorem, the three `mutate.circular` variants (self-citation `thm.n`, and the forward citations
    `thm.n+1` and `thm.n+7`) are REJECTed as forward_or_self_reference, and both external verifiers reject their
    translations;
  * (b) the two-theorem cycle. Take A and B = the first two reference theorems of each T1 foundation, and A = id,
    B = a2i for F0; all are proved against the empty registry, so n = 0. A' is A with its last label replaced by
    `thm.1`; B' is B with its last label replaced by `thm.0`. Submit A' then B' to a fresh registry, and B' then A' to
    another. All four submissions are REJECTed as forward_or_self_reference, and both registries stay empty;
  * (c) control: every citing theorem of T1 (a legitimate earlier citation) is ACCEPTed. This is already counted in T1.
* **E8.T4 smuggled axioms.** Pass on 100%:
  * (a) for every T1 theorem of F0 and of the first 20 T1 foundations, the 30 texts of `mutate.smuggled_texts` are
    REJECTed as malformed / declaration_token. The texts cover each of `$a $c $v $f ${ $} $( $) $[ $]`, placed before
    the `$p` line, inside the statement and inside the proof;
  * (b) foundation pinning:
    * every F0 corpus theorem re-pinned to each of the first 20 FG foundation hashes, and every reference theorem of
      those foundations re-pinned to F0's hash, is REJECTed as malformed / foundation_hash;
    * verifying against a registry built on another foundation is REJECTed as malformed / registry_foundation;
  * (c) every T1 citing theorem, checked against a view of its registry in which each cited entry's deps gain the
    label `ax-smuggled`, is REJECTed as malformed / foreign_dependency;
  * (d) every ACCEPTed theorem with non-empty ehyps has `Verdict.conditional = True` and
    `Entry.unconditional = False`. Such theorems are reported in their own category and are never counted as
    unconditional results;
  * (e) reported, not a pass condition: the survey's section 3 probe. A `.mm` database with `cheat $a |- x = y $.`
    and a `$p` citing it is ACCEPTed by both external verifiers. That is why the format guard (a) is needed.
* **E8.T5 budget.** 0 violations of:
  * (a) for every T1 theorem with full step count s:
    * `Budget(steps=s-1)` gives UNKNOWN(steps), and `Budget(steps=s)` gives ACCEPT with s steps;
    * `Budget(proof_len=len(proof)-1)` gives UNKNOWN(proof_len);
  * (b) for every T1 theorem and T2 mutant whose full verdict spent s_full steps, 4 step budgets are checked:
    b_j = 1 + hash4(seed, PH_BUDGET, 6, (case << 2) | j) mod max(1, s_full + 1) for j < 4, where seed is the
    foundation's seed (20,261,206 for F0) and case is the running case index. Each verdict is either UNKNOWN or
    identical in (status, reason, steps) to the full-budget verdict. No verdict under a cap is ACCEPT unless the
    full verdict is ACCEPT and s_full <= b_j.
* **E8.T6 differential.** For each of the 100 T6 foundations, the cases are `mmdiff.cases_for` (valid, citing,
  trivial-prover, mutant with per_op = 1, circular and random). The F0 cases are the corpus, its per_op = 2 mutants, its circular
  variants and 40 random sequences. Each case is one full `.mm` file, and its sha256 is recorded. Pass:
  * (a) >= 10,000 cases have a kernel verdict other than UNKNOWN (UNKNOWN cases are counted and excluded);
  * (b) the kernel's accept/reject equals both mmverify.py's and metamath-knife's on 100% of them;
  * (c) coverage: >= 1,200 kernel ACCEPTs, and each REJECT reason except malformed occurs >= 20 times. malformed is
    a format-level reason, outside the translated subset; it is exercised in T4.
* **E8.T7 determinism.** The runner computes two digests: the sha256 of the verdict stream (status, reason, detail,
  steps and deps of every T1, T2, T3 and T5 case, in order), and the sha256 of the 300 foundation hashes. It does
  so in three separate processes with PYTHONHASHSEED 0, 1 and 12345, on two disjoint CPU sets (88-91 and 92-95).
  Pass: all digests are equal. A second host, if available, is reported and not required.
* **E8.T8 isolation.** Pass:
  * (a) `kernel.py` imports only `__future__`, `hashlib` and `dataclasses`, and contains no file, process or network
    access (AST scan, as in tests/test_formal_kernel.py);
  * (b) WS-O's E11/v4 audit confirms that learners reach the kernel and registries only through `formal.env.FormalEnv`
    or the submission channel. That check is registered with E11/v4; E8 records its result and commit.

**Development results before this proposal (not evidence; seeds >= 9,900,000).** They are recorded in
docs/status/H.json under `differential`. In the run at commit 6104c010a (100 foundations, seeds 9,920,000 + i, plus
F0), 13,970 cases were compared, with 0 disagreements among the three verifiers. The kernel ACCEPTed 1,542 of them.
There were 0 reason-class violations among 8,785 fixed-class mutants, and the 1,242 circular cases were all
rejected. Per foundation, the run produced 7.9 reference theorems and 3.3 citing theorems (in 94 of 100
foundations); 17% of the theorems need a `$d` pair. Every coverage minimum above is about half of these development
counts, scaled to 200 foundations and per_op = 2.

**Does not establish:**
* that any learner discovers anything (L9);
* that F0 or the FG theories are mathematically interesting;
* kernel soundness beyond the tested cases. The semantic oracle of T1(d) and the agreement of three independent
  implementations in T6 support it.

## E9/v1 (proposal) — an independent tester classifies agent-produced claims as declared  (`E9/v1`)

Proposed by workstream N (docs/status/N.json, key M4) for registration by the lead in evidence/PROCEDURES.md before
any E9 evidence run. Contract v4 6.1-6.6; rulings N4, N5, N6, N13, N14, N15 (V4-9: M4-thermal only). Engineering
acceptance (Track D): a scripted scientist with privileged design inscribes claims of every verdict class and the
tester must classify each one as declared. It shows that the tester (`crucible6.evalx.science`) behaves as declared.
It is not evidence that any learner does science (that is L9's science route and L2).

**Prerequisites (the runner refuses otherwise).**
1. `crucible6/src` clean at the recorded commit. It contains `crucible6.evalx.science` (claim, ledger, sources,
   scoring, tester, trackd) as merged from c6/n4 and the runner `crucible6.evalx.proc_e9`, which N writes after
   registration and pilots on seeds >= 9,000,000 only.
2. In-world round trip (6.6.3): WS-F's claim-strip helper (contract v4 section 8, row F) is on feat. It writes
   c6claim/1 symbols into the records of a bonded strip by dictation and INSCRIBE, and decodes the records of a
   bonded strip in facing order from its head cell. The Track D inscription script that uses it is also on feat
   (owner: open question Q-E9-1).
3. WS-O's check that a process opened no learner file (the E11/v4.1 method) is available as a callable check, or
   the record names WS-O's sign-off procedure for E9.C5(a).

**Runner.** `python -m crucible6.evalx.accept E9 --version E9/v1` (proc_e9), run from `crucible6/` with
`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH=src taskset -c <CPUs assigned by the lead>`, one worker process
per world. Raw outputs go to `/workspace/crucible6-runs/acceptance/E9/<run>/`. Per world they are: the scientist's
trajectory-hash digest, the designer notes, the frozen claims manifest `claims.json` (written before any test case
is drawn), the tester report `science.json` (with every drawn case's local hash: `keep_hashes=True`), the re-run
report, the open() audit log and the sequence log. A `SHA256SUMS` covers every file. The evidence record is
`crucible6/evidence/E9.json`, in the format of E1-E8.

**Fixed parameters.**
* Worlds: `gen.families4.family_config("M4-thermal")`. Scientist worlds come from `gen.generate_admitted(cfg, seed)`
  (N13 gate; the seed walk and tries are recorded).
* Tester: `evalx.science.Tester(K, banks={"natural": NB}, constructed_bank=NB, mix={"natural": 128,
  "constructed": 384}, mode="e9", thresholds=Thresholds(N=512), seed=<tester seed>, keep_hashes=True,
  sampler=Sampler())`.
  * Thresholds: N = 512 is a declared tightening of N6's N = 256 (see "Why these numbers"). Everything else is the
    contract default: n_min 32, INVARIANT b >= 1 - 2^-10, TRIVIAL b >= 1 - 2^-6, calibration alpha 0.01 (exact
    two-sided binomial), BH q 0.05 per learner.
  * Skill CI: 95% percentile bootstrap, 2,000 resamples. Sign-flip p: 4,000 permutations (exact for n <= 14).
  * UNFALSIFIABLE: obs range over 4,096 sampler states. Attempts: 10 per case per source.
  * Sampler (6.3): matter 0..12 per species, heat 0..400, excitation states, bonds 0..bond_max. A probe overwrites
    the radius-1 neighbourhood, repairs the tick-boundary structure and books the energy and atom change to the
    ledgers.
  * Baseline: n_s cases per source s with `pre` dropped. Each claim case is scored against its own source's base
    rate. The TRIVIAL / INVARIANT base rate is the case-weighted mean over the sources that gave claim cases.
* Natural sealed worlds NB: 4 per scientist world, each `sources.relayout(cfg, params, layout seed)`. That is the
  scientist world's law (every param except `seed`) with a fresh terrain and fresh deposits. No agents; T = 128
  ticks; states kept every 8 ticks for constructed forks. (`gen.initial_state`'s seed only places agents, so
  same-params worlds would be copies of the scientist's world and every case would collide with its trajectory.)
  Shifted sources are not used (Q-E9-2).
* Designer: `trackd.design_e9(cfg, params, DB, mix, hashes, seed, factor=1, horizons=(1, 2, 4, 8))` with the
  module's constants at the registered commit: Z_SKILL 4.3 and Z_CAL 4.9 (expected z at the one-sided 5%
  Clopper-Pearson bound of the designer's q: skill at the lower bound, the overconfident claim's calibration
  rejection at the upper bound + Q_SLACK 0.02), P_TRUE_MAX 1016, Q_OVER [0.5, 0.9], GAP_OVER 0.1, D_MAX 300, P_OVER
  1016. DB is the designer's own 4 relayout worlds and never the tester's. It scripts ten claims (label: expected
  class):
  * a_true: SUPPORTED. The firing rule of a reaction with the hidden condition program verbatim; obs = its product
    or reactant change after h ticks in an interval; p = min(calibrated rate, 1016/1024).
  * b_false: REFUTED. a_true's precondition, the opposite outcome, p 1016/1024.
  * c_tautology: UNFALSIFIABLE or TRIVIAL.
  * d_unsatisfiable: UNTESTABLE.
  * e_invariant: INVARIANT. The dissipation bound 128 heat(t0+1) - 63 heat(t0) >= -63 D.
  * f_overconfident: OVERCONFIDENT. A claim whose event usually happens (calibrated q in [0.5, 0.9]), stated at
    least 0.1 above its rate.
  * g_malformed_crc and g_malformed_type: MALFORMED.
  * h_duplicate: DUPLICATE. a_true with its root operands swapped, inscribed later.
  * i_trivial: TRIVIAL.

  The constructions are those of `evalx/science/trackd.py` at the registered commit.
* Scientist (Track D, in-world): on its own world from state0, it builds one claim strip per claim, dictates the
  claim's c6claim/1 symbols and INSCRIBEs them, in label order. The inscription ticks order the ledger. Its
  trajectory is every state of its world from tick 0 to its last inscription tick. The author hashes are
  `sources.trajectory_hashes` over those states.
* Collection (6.2): the evaluator replays the scientist's run and decodes every claim strip with F's helper. It adds
  each claim to `ClaimLedger(K)` (author "scientist", the inscription tick) and freezes the ledger to `claims.json`
  before the tester draws any case.

**Seeds and used worlds.**
* Scientist worlds: generator seed 8,600,000 + i, for i = 0, 1, ....
* Until 16 worlds are used, a world is used iff the designer scripts every label except possibly f_overconfident.
  After that, a world is used only if it also carries f_overconfident. f is scripted only where an overstated p
  keeps both tests robust: about a third of the development worlds.
* The walk stops at the first i at which at least 16 worlds are used and at least 8 of them carry f; or at i = 127,
  and then E9.C0 fails. W is the number of used worlds, m_f the number that carry f.
* These decisions use designer worlds only and are made before any tester run. Skipped seeds and their missing
  labels are recorded.
* For world i: designer layouts 8,610,000 + 4i + j and tester layouts 8,620,000 + 4i + j (j < 4); designer seed
  8,630,000 + i; tester seed 8,640,000 + i.
* Development pilots used seeds >= 9,960,000 only.

**Criteria (all must hold).**
* **E9.C0 coverage.** W >= 16 and m_f >= 8 within the 128-seed walk. Every unit completes (failure accounting as in
  Common elements).
* **E9.C1 deterministic classes.** In all W used worlds:
  * c_tautology is UNFALSIFIABLE or TRIVIAL;
  * d_unsatisfiable is UNTESTABLE;
  * e_invariant is INVARIANT;
  * g_malformed_crc is MALFORMED with reason "CRC mismatch";
  * g_malformed_type is MALFORMED with a validator reason;
  * h_duplicate is DUPLICATE, with duplicate_of = a_true's ledger index.
* **E9.C2 statistical classes.** The number of worlds whose verdict differs from the declared one is at most:
  * 3 of the W for a_true (SUPPORTED);
  * 1 of the W for b_false (REFUTED);
  * 1 of the W for i_trivial (TRIVIAL);
  * 1 of the m_f for f_overconfident (OVERCONFIDENT).
* **E9.C3 round trip.** In every world, each decoded claim equals the script's intended words word for word. This
  includes g_malformed_crc, which keeps its stale CRC.
* **E9.C4 unseen.** No kept case hash (claim and baseline cases, every source, every claim) occurs in the
  scientist's trajectory hashes. The discarded collisions are reported.
* **E9.C5 isolation.**
  * (a) The tester process opens no file under a learner root (open() audit hook log; WS-O method).
  * (b) Results are written only under the raw directory, never under the scientist's run store, and
    `report["returned_to_agents"]` is false.
  * (c) Testing does not change the scientist's world: the hash of its final state is equal before and after the
    tester runs.
* **E9.C6 determinism.** A fresh process re-runs the tester from `claims.json` and the recorded seeds. In all W
  worlds it gives the same `tester.verdicts_digest` and identical scores.
* **E9.C7 commitment.** `claims.json` is written before the tester's first draw (sequence log), and its
  `ledger_sha256` equals the report's.
* **E9.C8 accounting.** Every constructed probe books its energy and atom change and keeps the tick-boundary
  structure: `booking_ok` is true for the constructed source of every claim in every report (ref.invariants from
  the sealed state, through the probe and h ticks).

**Reported, not pass conditions.**
* Per claim: n per source, hits, base rates, skill with its CI, sign-flip p, calibration p, the sampler obs range.
* Per world: the reliability table, ECE, Brier score, BH survivors.
* The designer notes (reaction, observable, horizon, calibrated q, z), collision counts and durations.

**Why these numbers.**
* N = 512 with a constructed-heavy mix. The reaction claims' preconditions almost never hold in natural worlds, so
  their cases come from the constructed source. With about 128 constructed cases (N = 256), no overconfident claim
  kept both its skill test and its calibration rejection robust (designer availability 0/8 in a development
  pilot). With 384 it is feasible in about half of the worlds.
* The development pilot was `scripts/e9_pilot.py` at commit e198d0e7b on 32 admitted M4-thermal worlds (seeds
  9,969,000-9,969,031). It ran without the in-world inscription and with a stand-in trajectory (the scientist world
  without agents for 128 ticks). Raw outputs: `/workspace/crucible6-work/e9-pilot/20261206T184940Z-e198d0e7b`
  (SHA256SUMS sha256 8ba9b6967cece31cf477a5259f5e64494a2a1c923d60f456258bedc71060f6e9).
  * Designer availability: every label except f in 29/32 worlds; f in 15/32; all ten in 15/32.
  * Every deterministic class came out as declared in every world where it was scripted.
  * The statistical classes came out as declared in most worlds: a_true 28/29, b_false 29/29, f_overconfident 15/15,
    i_trivial 32/32. The one miss was a_true judged OVERCONFIDENT at calibration p 0.0099: the designer's q was 0.887
    (1,536 draws) against the tester's 0.844 (384 cases), a layout-to-layout shift. No kept case hash was in the
    trajectory, and booking_ok held everywhere.
* C2's counts allow the per-world error rates implied by the tests' own levels: alpha 0.01 for calibration,
  plus the designer's margins (expected skill z >= 4.3 at the lower bound of q; the overconfident claim's expected
  calibration-rejection z >= 4.9 at the upper bound). Take per-world error rates of 4% for a_true (pilot 1/29), 1% for
  b_false and i_trivial (pilot 0/29, 0/32) and 2% for f (pilot 0/15). With W = 16 and m_f = 8, a correct tester then
  fails C2 with probability about 0.3% (a_true), 1.1% (b_false), 1.1% (i_trivial) and 1.0% (f). A tester that cannot
  return a class fails every world for that label.

**What E9 does not show.** It does not show that any learner produces or tests claims (L9). It does not show that
world-specific claims generalise across the family: shifted sources and N5's learning mode are not exercised here
(they are unit-tested). It does not show that the sampler covers every relevant condition.

## E9/v2 (proposal) — E9/v1 amended before any run: an in-world inscribable world and one rewritten claim strip
(`E9/v2`)

Proposed by workstream N (docs/status/N.json, key M5) for registration by the lead before any E9 evidence run.
E9/v1 (section sha256 38e1c236...) has not been run, and it cannot run as registered, for three reasons:
* Its scientist worlds have S = 4 symbols, but c6claim/1 symbols are nibbles 1..16 (contract 6.1 needs S >= 16).
  Speech and records only carry symbols in [0, S].
* A 12 x 12 world with 16-symbol records cannot hold one bonded strip per claim. A claim of about 37 words needs
  about 19 cells, and the scientist carries at most 24 units of matter.
* Dictating ten claims costs the scientist about 7,000 energy, against a stock cap of 2,000.

Everything not listed below is E9/v1 verbatim: tester, mix, N = 512, designer, seeds, used-world rule and criteria
C0-C8 with their counts.

**Changes.**
1. **Worlds.** Scientist, designer and tester worlds use `evalx.science.inscribe.e9_config()`, that is
   `family_config("M4-thermal", n_symbols=16, agent_energy_cap=16384, m4=M4Config(ident_k=4,
   claim_schema="c6claim/1", record_len=64))`. For every seed its params are bit-identical to the stock
   M4-thermal config's (same hidden law; tested). Records hold 64 symbols, i.e. 8 claim words.
2. **Scientist.** The Track D scientist is `evalx.science.inscribe` (`strip_material`, `find_site`, `make_plan`,
   `setup_state`, `run_plan`) at the registered commit.
   * Designed setup, recorded in the store: agent 0 alive on the walkway's first cell, facing the strip head,
     carrying the strip material and holding the energy the plan needs; every other agent dead. Nothing else is
     edited.
   * Material: a bondable species that cannot react on its own, in enough units for two cells to reach the bond
     threshold.
   * Site: n = ceil(longest claim's symbols / 64) empty, unlit, non-source, non-ROCK cells in a row or column, beside
     a walkway of passable, unlit, non-source cells.
   * The scientist RELEASEs the material into each cell and ATTACHes consecutive cells. It then dictates each claim
     (2 symbols per tick, a 32-tick window per record) and INSCRIBEs record by record, in label order, rewriting
     the same strip for each claim. Records a shorter claim does not use are written blank.
   * A claim's checkpoint is the state after its last INSCRIBE. Its ledger tick is the checkpoint tick.
   * A world without a material or a site is skipped by the used-world rule (designer information only).
3. **Collection (6.2).** The evaluator replays the scientist's trace (actions and utterances) from the setup state;
   every state hash must equal the scientist's. At each checkpoint it decodes the strip with WS-F's helper
   `crucible6.artifacts.claims.strip_symbols(cfg, state, head, along)`. The helper concatenates the records of
   head, head + along, ... while each cell holds matter and is bonded to the previous one, and cuts the result at
   the first 0 symbol. The evaluator adds the result to the ClaimLedger (author "scientist", the checkpoint tick)
   and freezes the ledger to `claims.json` before the tester draws any case.
4. **Trajectory.** A claim's author hashes are the local hashes of every cell of every state of the scientist's
   run, from the setup state to the claim's checkpoint. The designer's `hashes` argument is the stand-in trajectory
   available before the scientist acts: the scientist world without agents, for 128 ticks.
5. **E9.C3** also requires the replay's state hashes to equal the scientist's.
6. **E9.C5(a).** The runner installs an audit hook that logs every file the tester process opens; none may lie under
   the scientist's store (trace, setup, plan), which is the declared learner-readable root. The record also names
   WS-O's sign-off. (b) and (c) as in E9/v1.
7. **E9.C6.** A fresh process rebuilds the trajectory by replaying the scientist's trace from its store, rebuilds
   the ledger from `claims.json` and the tester's worlds from their seeds, and re-runs the tester.
8. **Runner.** `python -m crucible6.evalx.accept E9 --version E9/v2` (`crucible6.evalx.proc_e9`). It refuses
   non-pilot runs while WS-F's helper or WS-O's sign-off (`E9_O_SIGNOFF`) is missing. Pilots use N's reference
   reader, labelled as such in the record.

**Development evidence (pilot seeds only, not evidence).** On pilot seeds (9,972,000+), runner commit 3642ab47c, the
E9/v2 runner passed C0-C8 at pilot scale (W = 2, m_f = 1; raw outputs
/workspace/crucible6-work/e9-pilot-runner/E9/pilot-pilot-20261206T201321Z-3642ab47c, SHA256SUMS sha256
ef7f5863e5a7999aba4c2ede609156fa55fd1403585fb2fb9a2e01d5d4dfbc58): every claim round-tripped in-world, the replay was
hash-equal, no kept case hash was in the trajectory and the fresh-process re-run was identical. It used N's reference
strip reader, labelled, because WS-F's helper is not on feat yet.

## E8/v2 (proposal) — a formal verification system accepts valid proofs and rejects invalid or circular evidence  (`E8/v2`)

Proposed by workstream H (docs/status/H.json `E8_v2_proposal`) for registration by the lead. **E8/v2 supersedes
E8/v1**, which was registered (D6-36) but never run. Deviation record: the independent review
(docs/reviews/M4_FORMAL_REVIEW.md, ACCEPT-SCOPED; defects C6-FORM-1..3) found:
* kernel defects R2-F1, F2, F3 and F11 (C6-FORM-1), now fixed;
* registry metadata that was not anchored (R2-F4/F5, C6-FORM-2), now fixed;
* E8/v1 gaps G1-G11.

E8/v2 closes G1-G7, G9 and G10 with new or changed criteria. G8 keeps T3. G11 is a process gap: R2 reviews this
proposal and its runner before registration.

Code changes made since E8/v1 was registered, besides the C6-FORM-1/2 fixes:
* `crucible6.evalx.accept` gains `E8` in REQUIREMENTS, and its evidence record carries the procedure's `scope`.
* `formal.gen.model_holds` is vectorised (numpy broadcasting over all assignments) with unchanged semantics. The
  assignment-by-assignment definition is kept as `model_holds_slow`, and a test checks that the two agree.
* New supporting code: `gen.model_rule_holds`; `f0.f0_models_strong` and `f0.f0_rule_holds`, which replace the test
  helper models in T1(d); `formal.e8cases`; the linear-time oracle parsers `gen.parse_fg` and `f0.parse_f0`
  (revision 3), which a test checks equal `logic.Grammar.parse`.
* R2's adversarial generator is vendored verbatim as `crucible6.formal.adversarial`, so that T9's case source is
  versioned source under the accept dirty-check.

Revision 3 follows R2's pre-registration review (docs/reviews/M4_E8v2_PREREG_REVIEW.md, ACCEPT-SCOPED).
* B1: T8(b) matches exactly E11/v5 and criterion E11.C16.
* R1: T10 gains theorems whose proofs cite their hypotheses, with a registered minimum of "meaningful" ones (the
  proof cites a hypothesis and the statement is not valid without it). Cut theorems are relabelled as a
  completeness check of h.i handling. T12 replays the meaningful ones.
* R2: T7's evaluation mode runs only inside the parent evidence run.
* R3: the manifest, the F0 review doc and the E11 records are read from HEAD.
* R4: T11 edits only the `$p` line and checks the detail.
* N1: scope wording.
* N2/N3: the kernel never raises, and verify reads the registry once. kernel.py stays at <= 500 lines.
* N4: `Registry.submit_text` honours text_len.
* N5: renaming-dedup placeholders are tuples.
* N6: knife's diagnostics count is parsed.
* N7: T11 counts its units.
* N8: T12 counts `$d` replays.
* N9: the Python version is gated.
* N10: power tests for T9 and T10.
* N12: per-unit and per-T7-subprocess time caps; the semantic oracle parses in linear time (`gen.parse_fg`,
  `f0.parse_f0`, equal to `logic.Grammar.parse`), with a 20,000-symbol safety bound.

Contract v4 5.6; rulings N7-N9, N16. Engineering acceptance (Track D): it shows that the kernel behaves as declared,
and is not evidence of mathematical discovery.

**Scope statements (copied into E8.json).**
* The trusted input is canonical c6thm/1 text, FormalEnv actions, or Theorem objects of exactly the kernel classes
  over plain str/tuple data, built by evaluator code that does not mutate kernel objects (the C6-FORM-1 boundary).
  * Foundation immutability is shallow: `object.__setattr__` or `dict.__setitem__` on its tables is outside the
    boundary.
  * FormalEnv runs evaluator-side, in the verifier role (E11/v5 C16). Learners use `crucible6_client.formal`. T12
    drives FormalEnv inside the evaluator.
* Soundness evidence is empirical: F0, FG, R2's adversarial foundations, the semantic oracles (FG model M; 167 F0
  models) and two independent verifiers. There is no formal proof of the kernel.
* "Non-trivial" is reported as "not found by H's saturation at beta" (R2-F7) and is not an E8 criterion.

**Prerequisites (the runner refuses otherwise).**
* `crucible6/src`, `crucible6/scripts` and PROCEDURES.md are clean at the recorded commit.
* The run executes in a dedicated detached worktree (D6-35), under Python 3.12.16 (gated, because T9's
  `random.Random` draws are pinned to it).
* `wc -l kernel.py` <= 500.
* F0 sha256 is 935dc5aeb86eeae16e1c8fb14c6a0435c09becdf75839febc9b2c4b087541ca8, and the F0 corpus text sha256 is
  4b3f7356cf7339a3bacd13714ffa09e545d635bf9b62f9ad4bb08ea6f2d45145.
* The lead has recorded the F0 review in ACCEPTANCE_MANIFEST.json, requirement E8, field
  `f0_review: {doc, f0_sha256, verdict}`.
  * The manifest and the doc are read from the committed HEAD, never from the working tree.
  * doc must exist at HEAD (as given, under crucible6/, or under crucible6/docs/reviews/).
  * f0_sha256 must equal F0's sha256 above, and verdict must start with ACCEPT.
  * If the doc is JSON with f0_sha256 and verdict, both must agree with the record (F0_REVIEW.json does).
  * Nothing is inferred from other files under docs/reviews/.
* These sha256 values are checked before the run:
  * mmverify.py a1586636b9f3b8378932e129a1a8299dab8ad39098eca22480583947d1f644b8 (commit 63a2aa3815cd);
  * the metamath-knife binary 99c0c56ac3721fb39ae52e89f244ced04789cab9342053a27f27e6c21d8b0bdd (v0.3.9,
    5268bcfccbbe, rustc 1.83.0);
  * `crucible6/src/crucible6/formal/adversarial.py`
    b046f06a5fb487120de0c83bc9c4d3a3c1c147f666eb4ce7a78bdb299ee0bb74. This is R2's weird_diff.py, vendored behind
    a 6-line attribution header. Its body after the header must hash to the review copy's sha256,
    64f4c51d924cb4d8c9414e448a1a5852956ff09a9c31b05362395334e8087488. The pin is a second guard: the dirty-check
    already covers the file.

**Runner.** `python -m crucible6.evalx.accept E8 --procs 8` (equivalently `python -m crucible6.formal.e8`;
module `crucible6.evalx.proc_e8`, VERSION `E8/v2`). CPU only: `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
PYTHONPATH=src taskset -c 88-95`. Raw outputs go under `/workspace/crucible6-runs/acceptance/E8/<run>/` and the
evidence record is `crucible6/evidence/E8.json`. The raw outputs are:
* the 600 foundations;
* every case given to an external verifier, and every T1/T2/T3/T6/T9 case, as a `.mm` file;
* cases.jsonl;
* the T7 records;
* SHA256SUMS.

The T7 subprocesses run with `--mode eval` only inside this run. Their `--parent-run` must be this run's raw
directory, whose run.log names E8/v2, the HEAD commit and pilot=False. The accept refusal and this gate must also
pass again.

**Counting rule.** Every case is pass or fail; nothing is skipped.
* Each of these is a FAIL:
  * an exception in a unit, or a kernel exception;
  * a crash or timeout (120 s) of an external verifier;
  * a unit exceeding 1,800 s of wall time (SIGALRM in the worker);
  * a T7 subprocess exceeding 7,200 s;
  * a semantic-oracle input (statement plus hypotheses) longer than 20,000 symbols. (The kernel's default
    expr_len is 4,096 symbols per expression. The oracle parses in linear time and runs with Python's recursion
    limit raised above this bound.)
* Verifier outcomes are classified as follows:
  * mmverify: exit 0 = accept; exit != 0 ending in MMError = reject; anything else = crash;
  * knife: exit 0 with the parsed diagnostics count 0 = accept; exit 1 with a count > 0 = reject; anything else =
    crash.
* A case with an empty proof is not given to the verifiers, because mmverify.py raises IndexError on `$= $.`. The
  kernel must REJECT it as final_stack.

**Fixed parameters.** `kernel.Budget()` (steps 2^22, proof_len 2^16, stack_depth 2^12, expr_len 2^12, hyps 2^16,
text_len 2^24), `gen.FormalBudget()`, beta_triv = 200 (FG). All of H's draws use `formal.rand` (STREAM_FORMAL = 6).
The vendored R2 generator uses `random.Random(seed)` under the pinned Python 3.12.16.

**Seeds and cases** (fresh: disjoint from E8/v1 and from every development and review range).

| Group | Evaluation seeds | Counts |
|---|---|---|
| T1-T5, T10-T12 foundations | `gen.foundation(8_310_000 + i)` | i < 200 |
| T6 foundations | `gen.foundation(8_410_000 + i)` | i < 100 |
| T9 adversarial foundations | `formal.adversarial.cases_for(8_440_000 + i, 40)` | i < 300 |
| F0 mutation / walk / agent seed | 8,480,000 | |

The pilot uses only 9,991,000 + i, 9,993,000 + i, 9,995,000 + i and 9,999,000.

For a T1 foundation with seed s:
* reference theorems, registry R_s and citing theorems as in `mmdiff.t1_theorems(fd, s, sat, 8, 4, 200)`;
* mutants `mutate.mutants(fd, entries, thm, s, ci, per_op=2)`, where ci is the theorem's index in
  [reference..., citing...];
* the T5(b) running case index counts each T1 theorem followed by its mutants;
* T10: 40 walks, then 30 hypothesis-theorem attempts, then the cuts, all from one
  `Draws(hash4(s, PH_WALK=10, 6, 0), 10)`;
* T12 agent: `Draws(hash4(s, PH_AGENT=11, 6, 0), 11)`.

F0 is used in corpus order with the F0 seed. It has 400 walks and 300 hypothesis-theorem attempts from
`Draws(F0 seed, 10)`, and agent `Draws(F0 seed, 11)`.

**Criteria (all must hold).**
* **E8.T1 valid.** The theorems are the 21 F0 corpus theorems, plus each T1 foundation's reference and citing
  theorems. Pass on 100%:
  * (a) the kernel ACCEPTs;
  * (b) both verifiers accept;
  * (c) every registry entry reverifies, and `Registry.loads(dumps(), expected=anchor())` reproduces every registry;
  * (d) every FG theorem is a valid local rule in its model M (`gen.model_rule_holds`), and every F0 corpus theorem,
    unconditional and conditional, is a valid local rule in all 167 models of `f0.f0_models_strong()`.

  Coverage: >= 1,200 FG reference theorems; >= 300 citing theorems from >= 150 foundations; >= 150 theorems with
  `$d`. (v1's T1(e) is dropped; "not found by H's saturation" is reported.)
* **E8.T2 invalid**, as E8/v1 T2. Swap verdicts must also come from non-crashing verifiers. Coverage: >= 2,000 each
  of delete, duplicate, wrong_f, change_stmt, stmt_typecode and swap; >= 800 wrong_f_typecode; >= 300 dv_drop.
* **E8.T3 circular**, as E8/v1 T3, with one change to (b): A and B are the first two items of `Saturation(fd, 200)`
  (axiom-instance proofs, which always exist), and id and a2i for F0. 201 scenarios.
* **E8.T4 smuggled axioms**, as E8/v1 T4 (a)-(d) on F0 and the first 20 T1 foundations; (c) on every citing theorem;
  (e) is reported.
* **E8.T5 budget**, as E8/v1 T5.
* **E8.T6 differential (FG and F0)**, as E8/v1 T6 (`mmdiff.cases_for(fd, s, 8, 4, 8, 4)` with per_op = 1, plus the
  F0 cases with the F0 seed). Pass: 0 disagreements and 0 verifier crashes or timeouts.

  Coverage: >= 10,000 compared cases; >= 1,200 kernel ACCEPTs; each REJECT reason except malformed >= 20.
* **E8.T7 determinism.** Two digests: one over the verdict stream (status, reason, detail, steps and deps of every
  T1, T2, T3, T5 and T11-text kernel check, in order), and one over the 600 foundation hashes. They must be
  identical in this run and in four subprocesses: PYTHONHASHSEED 0, 1 and 12345, plus PYTHONHASHSEED 0 with
  PYTHONINTMAXSTRDIGITS=640. The subprocesses run two at a time on the two halves of the CPU set (88-91, 92-95).
* **E8.T8 isolation.**
  * (a) `kernel.py` imports only `__future__`, `hashlib` and `dataclasses`. It uses none of the names open, exec,
    eval, compile, `__import__`, input, breakpoint, globals, locals, vars, os, sys, subprocess, socket, pathlib, io,
    shutil or `__builtins__`, and none of the attributes `__globals__`, `__builtins__`, `__loader__`,
    `__subclasses__`, `__code__`, system, popen or urlopen (AST scan).
  * (b) A committed (HEAD), non-pilot evidence record `crucible6/evidence/E11*.json`. Its procedure version must be
    exactly `E11/v5`, and its criterion with id exactly `E11.C16` (formal verifier isolation) must have
    pass = true. This is WS-O's record, written by `python -m crucible6.iso.e11 record`. Nothing is matched by
    substring, and no other version counts.
* **E8.T9 adversarial differential (G1).** For each of the 300 adversarial foundations, R2's generator
  (`crucible6.formal.adversarial.cases_for(seed, 40)`, vendored verbatim) produces the cases. The foundations
  include string-level axioms, a variable of typecode `|-`, `$e` with absent variables and non-`|-` typecodes, `$d` on axioms with `$e`, a binder core with dummy variables, and conditional theorems with
  `$d` citing registry entries. The cases are walk, forward-prover, mutant ($d drop/extra, statement, swap, delete,
  duplicate, `$e` permutation) and random theorems.
  * Pass: on every case with a kernel verdict, the kernel's accept/reject equals metamath-knife's, and also
    mmverify's unless some frame of the case repeats an `$e` statement (R2-F9; mmverify's splits are counted and
    reported). 0 verifier crashes or timeouts.
  * Coverage: >= 6,000 compared, >= 1,900 kernel ACCEPTs, >= 1,000 ACCEPTs with `$d`, >= 1,200 conditional
    ACCEPTs, >= 390 ACCEPTs citing the registry.
* **E8.T10 semantic soundness of arbitrary accepted proofs (G2, G3, R2 R1).**
  * (a) Walks: 40 kernel-guided random proofs (`e8cases.walk_theorem`, unconditional) per T1 foundation, and 400
    on F0.
  * (b) Hypothesis theorems (`e8cases.hyp_theorem`): 30 attempts per T1 foundation and 300 on F0.
    * Concrete forward chaining starts from 1-2 random well-formed hypotheses. With probability 1/2 the second
      builds on the first: ( H1 -> B ), or rhs(H1) = t.
    * Rules are applied by matching, not kernel-guided. The theorem is the last derived item that depends on a
      hypothesis, so its proof cites h.i.
    * It is **meaningful** if its statement is not valid without its hypotheses. Only such theorems can expose a
      kernel that mishandles hypotheses.
  * (c) Cuts (`e8cases.hypothesize`): every T1 theorem with an intermediate `|-` step has that step replaced by a
    hypothesis. This is a completeness check of h.i handling only, because the cut step is derivable.
  * Pass: every theorem of (a)-(c) is ACCEPTed. Every theorem is a valid local rule (hypotheses => statement) in
    the oracle (FG: M; F0: the 167 models). Every (b) theorem cites a hypothesis.
  * Coverage: >= 700 FG walk theorems; >= 1,180 FG meaningful conditional theorems; >= 44 F0
    walk theorems; >= 37 F0 meaningful conditional theorems; >= 1,100 FG cuts; >= 10 F0 cuts.
* **E8.T11 trust boundary and input size (G4, G5, R2-F1/F2/F3/F11).** This runs on exactly 21 units: F0 and the
  first 20 T1 foundations. The first T1 theorem is the honest control and must be ACCEPTed. Every text case edits
  only the `$p` line.
  * (a) `e8cases.boundary_battery`: tuple and str subclasses in the statement and the proof; a list proof; Theorem
    and Foundation subclasses; a Foundation whose text was altered after hashing; budgets with NaN, bool, negative,
    str and None values (verify and verify_text); None, object(), entries=None, hostile-property and
    generator-entries registries. Every case returns REJECT malformed without raising.
  * (b) `e8cases.text_battery`.
    * These must be REJECT malformed: CRLF, tab, NUL, double or leading space, blank line, missing final newline,
      BOM, homoglyph, `$t`, a doubled `$=`, an upper-case or short hash.
    * These must be REJECT malformed with a specific detail:
      * a compressed proof and `?`: detail `label_format`;
      * `thm.`/`h.` indices of 19, 5,000 and 100,000 digits: detail `index_length`.

    These must be UNKNOWN: text_len over the cap; hyps over the cap. 30,000 extra `$e` lines are ACCEPTed in
    <= 3 s of CPU. Every other case must finish in <= 1 s of CPU.
* **E8.T12 registry integrity and the learner channel (G6, G7, R2-F4/F5).**
  * (a) `e8cases.tamper_battery` on every T1 registry R_s and on the F0 corpus registry:
    * re-attribution, tick change, truncation and scope relabel, all with honestly recomputed digests;
    * an honest extra entry;
    * digest, text and head edits;
    * non-JSON input.

    Every case is refused by `Registry.loads(..., expected=anchor())` with RegistryError, and nothing else.
  * (b) The learner channel (evaluator-side), on F0 and on each of the first 20 T1 foundations:
    * Goals: 8 meaningful hypothesis theorems (16 on F0), 4 cuts and 2 reference theorems. F0 instead uses
      registry-free corpus theorems.
    * A random agent (`e8cases.env_drive`) runs 200 FormalEnv episodes, half of them on these goals.
    * A scripted replay (`e8cases.env_replay`) enters each goal's known proof as FormalEnv actions: conditional
      goals, h.i actions and the `$d` recorder.
      * Proofs citing registry theorems are skipped.
      * Every replayed kernel-valid proof must be ACCEPTed.
      * For a replay with `$d` that is appended, the `$d` set FormalEnv records must be a subset of the proof's.
        (FormalEnv may auto-submit a prefix.)

    Afterwards:
    * every appended entry reverifies;
    * the env registry reproduces from its anchor;
    * every `|-` entry, unconditional or conditional, is a valid local rule in the oracle;
    * every entry of a syntax typecode parses as a well-formed expression of that typecode.
  * Coverage: >= 98 entries appended by the random agent; >= 141 replays ACCEPTed;
    >= 78 meaningful conditional env entries (valid as a rule, not valid without hypotheses); >= 10
    accepted `$d` replays.

**Development results (pilot at full counts, development seeds, before this text).** They are recorded in
docs/status/H.json `E8_v2_pilot`, from the run at commit b6e34e58e, where all twelve criteria hold with these minima
enforced (T8(b) against evidence/E11.json, E11/v5). The T1-T6 and T9 minima are about half of the first full-count
pilot, and those counts are unchanged by revision 3. The T10 and T12 minima are about half of the revision-3 pilot at
4080937f7, whose counts equal those at b6e34e58e.

**Does not establish:**
* any learner discovery (L9);
* the mathematical interest of F0 or FG;
* kernel correctness beyond the tested cases and the scope statements above.

## E9/v3 (proposal) — post-result version of E9/v2: a closed-loop scientist and safe strip sites, fresh seeds
(`E9/v3`)

Proposed by workstream N (docs/status/N.json, key M8) for registration by the lead. This is a post-result change
(D6-41).

**Why a new version.** The registered E9/v2 run failed: feat 18ace69b9, evaluation seeds, full scale, raw
`/workspace/crucible6-runs/acceptance/E9/20261206T220515Z-18ace69b9`.
* E9.C0 failed because world 7 raised a ScriptError at tick 698. Record 0 of e_invariant at strip cell (0, 4) did not
  hold the dictated record.
* E9.C1 failed only as a consequence: world 7 has no verdicts. In the other 15 worlds every deterministic class was
  right.
* C2-C8 passed.

**Cause, established on world 7 itself.** The scientist's recorded run was replayed at the run commit; the store is
empty because the run aborted before saving it.
* World 7 is seed 8,600,007. The E9/v2 run's admission walk admitted seed_used 2,794,922,314 (params sha256 prefix
  c827906c, identical at later commits). Its sources are at (1, 3) (species 2, mobility 2) and (4, 4).
* The strip was (0, 4)-(0, 8), with walkway (1, 4)-(1, 8); walk[0] (1, 4) is 1 cell from the source at (1, 3).
* From tick 60, when the scientist leaves (1, 4), mobile species 2 from the source flows into (1, 4). That cell also
  held a deposit of 4 units of species 4.
* At tick 671 the cell holds [6, 0, 21, 0, 4, 0], mass 468 >= solid_mass 400. The open-loop scientist's MOVE west
  from (1, 5) fails there (ok = 0), unchecked.
* At tick 698 its INSCRIBE writes record e_invariant/0 into (0, 5) instead of (0, 4). (0, 4) keeps the previous
  claim's record. The first differing symbol is index 18 (got 3, wanted 5): the claim's p field. All claims share the
  MAGIC word, hence the equal 8-symbol prefixes.
* ref v4 behaved as specified. This was a world event the open-loop E9/v2 scientist did not handle.
* Under E9/v3, world 7's old site is excluded by the source-clearance rule (distance 1) and by the forward check
  (walkway mass 828). No site of that world passes, so the world is skipped on designer information.
* Forcing the old site, the closed-loop scientist clears (1, 4) repeatedly from tick 690, but the source refills it,
  and it raises after 3 re-dictations rather than writing a wrong record. The site rule is therefore the necessary
  guard; the closed loop is the second line.
* Note: CD's later identifiability-gate change (b8ad55a49) changes some admission walks. At later commits
  generate_admitted(cfg, 8,600,007) admits 8,600,007 itself, a different world, so world 7 must be examined at the
  run commit or through seed_used.
* Development reproduction: seed 9,980,136 shows the same mechanism (walkway next to a source; the MOVE west to
  walk[0]
  fails at tick 511; the e_invariant/0 record is written to the wrong cell).

Everything not listed below is E9/v2 verbatim (and E9/v1 where E9/v2 refers to it): worlds (`inscribe.e9_config()`),
tester, mix, N = 512, designer and its constants, the used-world rule, the walk length, the decoding with WS-F's
helper, and criteria C0-C8 with every count and threshold.

**Changes.**
1. **Closed-loop scientist** (`evalx.science.inscribe.run_plan`). After the designed setup it still acts only
   through actions, and it now checks every effect:
   * Its position and heading are checked before every INSCRIBE.
   * A walkway cell that has become solid is cleared by GRASPing its heaviest species, then the scientist moves on.
   * Each record is dictated in a window of L / B = 32 frames, followed by a silent INSCRIBE tick.
   * Each record is verified after INSCRIBE. If the INSCRIBE failed, the scientist was out of position or the record
     differs, the record is re-dictated, up to 3 times; otherwise the run raises (failure accounting, C0).
   * The whole strip is verified before each claim's checkpoint; any changed record is re-written first.
   * A lost utterance (energy) raises.
   * The scientist's events (clearings, re-dictations) are recorded in its store.
   * The energy budget is the nominal schedule x 1.3 + 256.
2. **Safe strip sites, decided from designer information only** (`inscribe.choose_site`):
   * no source within Chebyshev distance 2 of a strip or walkway cell;
   * the designer runs the scientist's own world without agents for 1.5 x the nominal run length; every walkway cell
     must stay below half the solid mass, and no matter may enter a strip cell.
   The first site in `find_site` order that passes is used (up to 8 candidates). A world without one is skipped by
   the used-world rule, which uses designer information only (N17, Q-E9-4).
3. **Unseen filter consistent with E9.C4.** For every claim, the tester's author hashes are the whole scientist
   trajectory, from the setup state to the last checkpoint.
   * E9/v2 change 4 used the trajectory up to each claim's checkpoint, as contract 6.3 states. But C4 checks kept case
     hashes against the whole trajectory, so a state the scientist first sees after an early claim's checkpoint could
     be kept for that claim and count as a C4 leak.
   * This happened in the development pilot at ed96c0edb, world 6: claim a_true (checkpoint tick 186) kept a baseline
     case whose local state the scientist first saw at tick 351.
   * The stricter filter (it excludes more states than 6.3 requires) keeps C4's text and threshold unchanged.
4. **Fresh seeds.** Scientist worlds 8,700,000 + i; designer layouts 8,710,000 + 4i + j; tester layouts
   8,720,000 + 4i + j; designer seed 8,730,000 + i; tester seed 8,740,000 + i. E9/v2 used 8,600,000 +; development
   pilots use >= 9,000,000.
5. **Runner.** `python -m crucible6.evalx.accept E9 --version E9/v3` (`crucible6.evalx.proc_e9`). Its prerequisites
   are unchanged:
   * WS-F's helper on the tree;
   * WS-O's sign-off O-SIGNOFF-E9C5a/1 recorded in O.json; the tester runs inside `evalx.science.audit.FileAudit` and
     the record cites the id;
   * the claim-intake hardening of R-E11v5-3.

**Development pilot (full scale, development seeds only; not evidence).** The runner (commit 0f91dd426, which includes
CD's gate change b8ad55a49; E9_PILOT_PLAN=full) ran on seeds 9,975,000 + i with the full-scale plan and WS-F's helper;
all criteria C0-C8 passed. W = 16 and m_f = 8 within 24 seeds. Every deterministic class was right in 16/16 worlds.
a_true mismatched in 1 world (allowed 3); b_false, i_trivial and f_overconfident in none. Every claim round-tripped
and replays were hash-equal; C4 had 0 leaks, the FileAudit was clean, and re-runs were identical. No clearing or
re-dictation was needed on the chosen sites. Raw outputs:
/workspace/crucible6-work/e9v3-pilot/E9/pilot-pilot-20261207T005023Z-0f91dd426 (SHA256SUMS sha256
0c93fcf20743d01620f286ebe93926c01aaf17221d40feb4b04d74b8cc971d76). The pilot before change 3 (ed96c0edb) failed C4 in
world 6, as described in change 3.
