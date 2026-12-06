# M2 design draft: construction, artifacts and grounded computation

Status: lead draft (2026-12-06), to be finalised into INTERFACE_CONTRACTS v2 after M1 is merged and verified.
Principle (MASTER_SPEC Parts 5, 8, 9): an artifact is an *arrangement of matter that the ordinary rules act on*.
No artifact type, recipe or invention is named in code; the simulator never learns that a "machine" exists.

## 1. New state (schema v2, all integer)

| Field | Shape | Meaning |
|---|---|---|
| `cell_bond` | [H, W, 2] | bond strength to the east and south neighbour (0 = none, 1..B). Bonds join matter into rigid structures |
| `cell_excite` | [H, W] | excitation state of a cell: 0 rest, e > 0 excited (counts down), < 0 refractory |
| `cell_mark` | [H, W] | an inscription value (0..M-1) written by agents: persistent symbols in the world (records, M3) |
| `art_id` | [H, W] | evaluator-side identity of the structure a cell belongs to (assigned by the kernel, never observed by learners; used for lineage/attribution only) |
| species properties (params) | [K] each | `excitable` (threshold), `inhibitor` weight, `conductor` (excitation conductance), `bond_affinity` |

## 2. New local rules (no named components)

1. **Bonding.** ATTACH(rel) bonds the front cell to its neighbour in the relative direction rel (left/right/ahead),
   if both cells hold matter whose `bond_affinity` sum exceeds a generated threshold. Bond energy is drawn from the
   agent (a bond stores potential energy; DETACH releases it as heat) so conservation still holds exactly.
2. **Rigid motion.** PUSH (apply force) moves the bonded component containing the front cell by one cell if its
   total mass <= the agent's force budget and the destination cells are free; the component is found by bounded
   label propagation (max component size per config; larger structures do not move — documented). Collision of
   moving structures with agents/solids fails the push. This gives levers, gates, doors, conveyors as arrangements.
3. **Excitation (grounded signalling).** A cell is excitable if its matter's excitable-species content exceeds the
   species threshold. An excited cell excites each bonded or conductive neighbour next tick when the neighbour is
   at rest and the summed input (excitatory minus inhibitor-weighted input) reaches its threshold; then it becomes
   refractory for a generated period. ACTIVATE excites the front cell (costs energy). With bonds as wiring and
   inhibitor species as negative inputs, agents can build wires, threshold gates, oscillators and latches. Whether
   they discover them is a learning question; no gate is supplied (strict grounded mode).
4. **Excitation couples to chemistry.** An excited cell lowers the activation threshold of reactions in it by a
   generated amount (an electrically driven reaction) and/or doubles reaction attempts. So a structure of wires
   plus a reaction chamber is a machine that transforms input matter when triggered — the machine's behaviour
   arises from its arrangement and the matter in it.
5. **Inscriptions.** MARK(v) writes a symbol into the front cell's `cell_mark`; READ is perception (marks are in
   the observation window). Marks persist, cost energy, and erode only if the cell's matter is removed. They carry
   no meaning (communication and records, M3).

## 3. Artifacts as first-class objects (evaluator and kernel side)

* The kernel tracks connected bonded components across ticks. A component that first forms gets a new persistent
  id; merges keep the older id and record the absorbed ids; splits keep the id on the larger part. Lineage records:
  constructing agent(s), tick, parent ids, composition, size, bonds.
* **Effect tracking** (MASTER_SPEC 8: "track whether new artifacts actually affect future world transitions"):
  a counterfactual probe forks the world, removes the artifact (returns its matter as loose matter at the same
  cells, unbonded), runs both branches for N ticks with the same actions/policies, and measures divergence in
  defined observables (agent energy, reaction counts, matter flows). An artifact counts as *functional* only if its
  removal changes outcomes beyond the noise of same-seed reruns (which is zero: the world is deterministic, so any
  divergence is causal). This is acceptance E5 and the base of L5/L7 invention metrics.
* **Dependency depth**: an artifact incorporated into a larger component (a merge) whose removal from the composite
  changes the composite's function is a dependency; depth = longest chain. Reuse = an artifact activated by agents
  other than its builder, or incorporated by them.

## 4. Abstract computation (separate, configurable mode)

A program artifact: an inscribed strip of cells whose marks encode instructions for a small deterministic VM
(stack machine, ~16 opcodes: push/pop/arith/compare/branch/read-mark/write-mark/sense-matter/excite/halt) that runs
when the strip's head cell is ACTIVATEd. Every instruction costs a fixed amount of the activating agent's energy
(deterministic metering); memory is the strip's own marks plus a bounded stack; capabilities: the program can only
sense and act on cells within its strip's neighbourhood. Available from genesis or only after a bootstrap condition
(experiment config). Discovering algorithms inside this VM is reported as Track B (engineered tool), never as
discovering computation itself.

## 5. M2 acceptance plan
* E3: a test controller (Track D) builds a bonded structure from loose matter using only elementary actions; the
  kernel assigns it an id and lineage.
* E4: a second controller incorporates that structure into a larger one (wire + chamber) with no simulator change.
* E5: the counterfactual removal probe shows the composite changes downstream behaviour (e.g. converts matter when
  activated); removal of a non-functional pile shows no divergence.
* L5 (learning): register an experiment where Track A learners can obtain a benefit only through a construction
  (e.g. a source of energy reachable only with a stored-heat structure or an excitation-driven reaction chamber);
  measure functional artifacts created by learners vs random/frozen controls with the removal probe. Expect this to
  be hard; report failures honestly.
