# Crucible 6.0 interface contracts v4 (ADOPTED with rulings N1-N14) (milestone M4: scientific and mathematical discovery)

Status: **ADOPTED by the technical lead 2026-12-06 (D6-31) with rulings N1-N14 below**; the architect's draft text
follows unchanged except where a ruling overrides it. It extends v1.1, v2 (L1-L15), v2.1 (laws), v3 (M1-M15) and
decisions D6-1..D6-30. Everything not restated here is unchanged. The formal-systems survey behind section 5 is
docs/research/M4_FORMAL_SYSTEMS.md.

**Lead rulings (override the draft where they differ):**
* **N1** MEASURE keeps mass (weighing is a legitimate experiment; information bought by experiment is the point).
  Measurement noise is an [OPT] declared config, off by default (deterministic).
* **N2** Records are written by dictation from the agent's own speech (no new output channel; one symbolic stream,
  consistent with M8 shared alphabet). Writing therefore costs speaking.
* **N3** Record storage int32 [H, W, 16] (all world fields stay int32/int64 for canonical serialization); revisit
  memory in M7.
* **N4** Claim language = the v2.1 law language plus READ0 (t0 readings) for M4. Richer observables only by a later
  versioned extension.
* **N5** Constructed test states count as unseen conditions for the E9 engineering test. For learning claims (L2/L9
  science route) a SUPPORTED verdict requires support on natural and shifted sources; constructed results are reported
  separately and never suffice alone.
* **N6** The draft thresholds are the contract defaults now (n_min 32, N 256, INVARIANT b >= 1 - 2^-10, TRIVIAL
  b >= 1 - 2^-6, calibration alpha 0.01, BH q 0.05). An experiment may only tighten them, declared at registration.
* **N7** Confirmed: in-house Metamath-subset kernel (<= 500 lines, new workstream H) with differential testing against
  mmverify.py and metamath-knife; Lean 4 only as an optional export / cross-check.
* **N8** F0 = implicational propositional calculus plus equality (about 40 labels), written by WS-H, hashed, reviewed
  by WS-R and differential-tested. A richer first-order core is a later enriched track.
* **N9** Generated equational/Horn foundations are accepted as the strict-track mathematics, with the explicit scope
  label "generated-theory mathematics" in every claim.
* **N10** The in-world VERIFY bridge is dropped from M4 acceptance: formal mathematics stays fully isolated in M4
  (FormalEnv). The bridge may be proposed later as [OPT] reference-only.
* **N11** L9 math route: the primary criterion is a sealed-target hit. Downstream reuse counts only when another
  learner reuses the result (or the same learner uses it to hit a sealed target); self-reuse alone does not.
* **N12** The L2 prediction probe (PL.predict) is acceptable as an evaluator-only probe that never feeds training
  (like policy_dist), declared in the registration; model-free learners get the trained linear probe of the draft.
* **N13** Identifiability admission (k = 4 alternatives) is adopted as a family gate.
* **N14** No claim verdicts are returned to agents in any M4 acceptance experiment. A Track B "peer review" signal
  experiment may be proposed later and is never evidence of independent discovery.
* **N15** (2026-12-06, D6-35; CD issues V4-1..V4-12, docs/status/CD.json): CD's readings are adopted, with these
  points. V4-1 the split, k, identification budgets and noise live in M4Config (in the schema4 patch). V4-2
  SensorProfile.instruments is omitted from JSON when True, so v3 world hashes do not change. V4-3 VERIFY is
  charged and fails (formal_bridge refused, N10); verify events are always present and zero. V4-8 the
  identifiability gate uses a designed lab kit (world after 256 no-agent ticks, trials as independent rebuilds):
  it certifies that a WORLD is identifiable with learner-available actions, while gathering the kit is a learner skill
  and is not part of the gate. V4-9 only M4-thermal (gate 6/8) may be used for L2/L4 pilots now; M4-regulatory
  (2/8) and M4-mixed (1/8) may not be registered for any learning test until the trial library gains ATTACH and
  neighbour-cell loading and their gate pass rates are re-measured. V4-11 the v4 observation names in schema are
  confirmed by EL when observe v4 is implemented. V4-12 proc_e7 keeps the 3-argument handler hook for v3; the
  4-argument form is used for v4.
* **N16** (2026-12-06, D6-36; WS-H open questions, docs/status/H.json): STREAM_FORMAL = 6 is reserved in rng.py.
  The 8 contract rejection reasons stay; foundation-hash mismatch, a registry from another foundation and a
  smuggled registry dependency are REJECT malformed with detail codes. Trivial-prover limits default to
  beta_triv = 200 (generated foundations) and 400 (F0); WS-N may calibrate them for L9 at registration. "Trivial"
  is defined operationally by H's lifted saturation search (exhaustive proof search is infeasible). L9 math hit: the
  learner's theorem equals the sealed target up to variable renaming, or is strictly more general (the target is a
  kernel-checked instance of it); weaker specialisations of the target do not count. Target selection belongs to
  WS-N with WS-H. The kernel's extra strictness over Metamath (listed in H.json) is accepted. F0 at 32 labels is
  accepted ("about 40" was an estimate) and is reviewed by an independent reviewer before E8 evidence counts.
* **N17** (2026-12-06, D6-38; WS-N open questions, docs/status/N.json M4): **claim scope** - a claim declares its scope.
  A *world-law* claim is tested on unseen conditions of the SAME hidden law (relayouts with new terrain/deposits,
  shifted environmental distributions, constructed states); a *family* claim is tested on other worlds of the family
  (different hidden parameters) and belongs to L4/L9 generalisation. E9 uses world-law scope (Q-E9-2). For learning
  claims (N5) the shifted source is a relayout with a declared environmental-distribution shift of the same law.
  Per-source base rates are adopted (stricter than one pooled rate; Q-T1). Exactly nine verdict classes stay;
  under-confident claims are REFUTED with detail UNDERCONFIDENT, multiplicity failures REFUTED with detail
  REFUTED-BY-MULTIPLICITY (Q-T2, Q-T3). Near-unsatisfiable preconditions are UNTESTABLE (Q-T4). Exact 3x3 hashing
  stays; discard rates are reported (Q-T5). A law-derived dissipation bound is an acceptable INVARIANT for E9 (Q-E9-3).
  Skipping worlds where the designer cannot script every claim is acceptable because the decision uses designer
  information only, never tester outcomes (Q-E9-4). E9's N = 512 is a declared tightening (N6). The E9 claim-strip
  helper is WS-F's; the Track D inscription script is WS-N's (Q-E9-1). L2's design condition must be verified on
  M4-thermal before L2 registration (Q-L-1).
* **N18** (2026-12-06, D6-42): the N15 restriction is lifted. With the extended identifiability trial library (CD, gate
  rates on 48 fresh development seeds: thermal 28/48, regulatory 22/48, mixed 24/48, intervals overlapping), all three
  M4 families may be used for L2/L4 VALIDATION pilots, subject to D6-40 (no v4 world is served to learners before
  E11/v6's v4 leak audit) and to their full-admission rates (thermal 16/48, regulatory 7/48, mixed 11/48). WS-F's record
  readings F4-1..F4-6 are adopted; in particular MEASURE on an artifact cell is not "use" of a record (section 3.8 names
  INSCRIBE and READ only), and registrations using records declare open- vs closed-loop record tests (F4-5).
* **N19** (2026-12-07, D6-47; C6-SCI-2, M4_E9_REVIEW): the science tester reports a verdict per source; for learner
  science (L2, L9 science route) the headline verdict is the NATURAL source's, with n_min_natural = 64 natural cases per
  claim (registrations may only tighten; fewer -> UNTESTABLE, detail UNTESTABLE-NATURAL), and learning claims also need
  n_min_natural shifted cases (N5). Constructed cases come from declared regimes and are reported per regime; any
  disagreement between testable sources is a reported finding, never averaged. **Amends section 6.3 for learner
  experiments:** claims are tested on sealed natural layouts minted after the ledger is frozen, which the author never
  visited (unseen="layout"); the trajectory-hash filter is kept as an audit (filter-sensitivity reported). A natural
  TRIVIAL verdict carries detail COND-REFUTED when the claim fails under its own condition. *Amended by N19.6:* the
  natural source is a sample of the declared natural regime W, and its headline is DESCRIPTIVE until a validated
  natural test exists (D6-62).
* **N19.6** (2026-12-07, D6-62; C6-SCI-3, D6-55, D6-61): **the natural estimand (definition).** A claim's natural p is
  q_W(c) = E_L[K_L] / E_L[N_L]: the probability that a case drawn uniformly from all valid (layout, cell, t0) cases of
  the natural regime W hits. Here L is a layout drawn from the law's layout distribution (relayout with a fresh layout
  seed, gen.initial_state, the declared background policy; default no agents), N_L counts the valid cases of L (pre
  holds at t0, t0 in [B, T - h], no agent within rho during (t0, t0 + h]) and K_L those that hit. Every valid case
  counts once, at every t0, including t0 = 0 and onset ticks; there are no episodes. **W = (T, B) is declared** per
  experiment; the default is B = 0 and T = the learner's own episode horizon. A stationary claim declares a burn-in
  B, applied to all claims alike. A bank whose W differs from the claim's W estimates a different quantity.
  **Status (D6-62):** no natural test is validated (the pooled case-level test is invalid under clustering and
  persistence, C6-SCI-3; T5c was rejected, D6-61). Until the first registered learner experiment that produces
  natural claims, natural and shifted sources in modes natural and learning (and e9 mixes without a constructed
  source) emit DESCRIPTIVE (C6-SCI-3) in place of a verdict class: the case-level rate q over every valid case of
  the bank, N, G_eff = N^2 / sum N_L^2, the per-layout N_L and K_L, and the bank's W. They never count as SUPPORTED,
  REFUTED or calibrated, never enter BH, verdict counts or source-disagreement findings, and per-learner
  reliability, ECE and Brier wherever natural sources are involved are descriptive (decisive claims only, scope
  stated). Mode learning yields no verdicts until the trigger: its headline is always DESCRIPTIVE, and its
  constructed sources are only scored and reported (constructed_report, no verdict; constructed cases never suffice
  alone, N5). Registered e9 mixes with a constructed
  source (E9/v1-v3) keep their pooled headline and per-source verdicts, labelled with the C6-SCI-3 caveat and
  ``headline_test``. N17 and 6.5 are not amended (no new verdict class). The plan for the trigger (a layout-unit
  CR test with a floor, abstention rules and a jackknife skill test, validated by empirical size on real banks) is
  pre-agreed in D6-62.

Tags: **[CORE]** is required for M4 acceptance (E8, E9 and the L2/L4/L9 procedures). **[OPT]** is an optional,
declared configuration. **[OPEN]** is a question for the lead (section 10). Every rule ends with a *Rationale*
tied to MASTER_SPEC (MS) parts.

**What v4 adds.**
1. **In-world experimental means.** The `MEASURE` instrument reads exact local quantities. Records are written by
   dictation (`INSCRIBE`) and read back (`READ`). Every experiment step costs time, energy and matter. There is no
   new "experiment" primitive and no access to snapshots, forks or the evaluator.
2. **Mechanism families with registered structural splits.** They are built on the v2.1 law language and support
   E6, E9 and L4.
3. **A claim format and an evaluator-side tester for agent-produced science (E9).** The claim format is a declared
   tool (Track B). The tester checks claims under unseen conditions, with calibrated scoring and explicit rejection
   classes.
4. **An isolated formal system (E8, L9):** a Metamath-subset kernel with integer budgets, generated foundations,
   an append-only theorem registry, adversarial acceptance tests, a learner environment, and an optional in-world
   bridge.
5. **Preregistrable procedures for L2, L9 and L4.**

**What v4 does not add.** No out-of-world oracle (agents never query the evaluator or hidden params). No grading
of claims or proofs visible to agents unless an experiment declares it as a signal. No theorem library in the strict
track. No template list of hypotheses. No named phenomena.

## 0. Compatibility and versioning

* `WorldConfig` gets `m4: M4Config | None = None`. With `m4 = None` a world is exactly its v1/v2/v3 world.
* A v4 world requires `m2` (records live on matter and follow the v2 integrity and PUSH rules) and `m3` (dictation
  uses the v3 speech stream). The D6-30 "v2-off base" is allowed if `marks = True`. `SCHEMA_VERSION_V4 = 4` is
  used in the spec hash and serialisation.
* State, params, actions, events, observation channels and vec fields are **appended** after the v3 ones, so every
  earlier id and position is unchanged.
* **Reduction property [CORE]:** a v4 world with `instruments = records = formal_bridge = False` reproduces its v3
  world bit for bit on every v3 state field when given only v3 action ids. The v4 actions are then charged and fail
  (L12), and the v4 fields stay constant.
* The formal system (section 5) is a separate package (`crucible6.formal`) with its own `FormalConfig`. It is not
  part of `WorldConfig` unless `formal_bridge` is on.
*Rationale: MS 4 (versioned schemas); MS 22 (every milestone integrated and runnable).*

## 1. Principles

1. **Science is something agents do with ordinary physics.** Setting conditions means RELEASE, APPLY_HEAT,
   ACTIVATE, ATTACH (sealing), PUSH and waiting. Measuring means MEASURE. Recording means INSCRIBE. Publishing
   means leaving records where others READ them. Replication means rebuilding a setup elsewhere. Nothing resets,
   forks or reveals the world to an agent (MS 12: "without automatically granting agents unrestricted access to
   world snapshots or counterfactual truth").
2. **Evidence is evaluator-side and independent.** Claims and proofs are artifacts. They are judged by code that
   reads only the artifacts and sealed test material, never the learner's state or its own reports (MS 12, MS 18).
3. **Laws stay hidden; consequences are measurable.** Every v2.1 law program, species property and threshold stays
   in `HIDDEN_PARAMS`. MEASURE reads physical state, never params.
4. **Formal mathematics is isolated, declared and resource-bounded.** Discovery inside a supplied logic is never
   labelled as discovery of the logic (MS 11). Verification can return UNKNOWN.
5. **Track separation.** The claim schema, the formal environment's goal interface and any review feedback are
   declared tools (Track B). Strict Track A experiments use only observations, the instrument and free-form
   records. Their science is measured behaviourally (L2/L4) and through prediction probes (7.2).

## 2. Configuration (`config.M4Config`, frozen; part of world identity)

| Field | Default | Meaning |
|---|---|---|
| `instruments` | True | MEASURE(q) available (bodies also need the profile flag `instruments`, default True) |
| `records` | True | INSCRIBE / READ and record storage |
| `record_len` | 16 | L_rec: symbols per record cell |
| `measure_cost`, `inscribe_cost`, `read_cost` | 1, 1, 1 | action costs. INSCRIBE additionally pays `inscribe_cost` per non-blank symbol written |
| `formal_bridge` | False | [OPT] VERIFY action and the in-world theorem registry (5.8); reference backend only |
| `verify_step_cost`, `verify_budget`, `thm_max` | 1, 4096, 256 | [OPT] energy per kernel step, step cap per VERIFY, registry capacity |
| `claim_schema` | `"none"` | `"none"` (strict Track A) or `"c6claim/1"` (Track B: section 6.1 decoding is declared to the experiment) |

`SensorProfile` (v3 4.1) gains `instruments: bool = True`. Reading records needs `marks = True` (records are
inscriptions).

## 3. The universal experiment interface (in-world) [CORE]

### 3.1 State fields (appended)
| Field | dtype | Shape | Meaning |
|---|---|---|---|
| `agent_reading` | int32 | [A, 2] | last MEASURE: (q + 1, value), or (0, 0) if none succeeded last tick |
| `agent_speech` | int32 | [A, L_rec] | the agent's own last `L_rec // B_s` speech frames, oldest first (B_s = v3 bandwidth; emit mode: 1 symbol per frame), silence = 0 |
| `agent_read` | int32 | [A, L_rec] | record read by READ last tick (0 otherwise) |
| `cell_record` | int32 | [H, W, L_rec] | record symbols 0..S (0 blank); non-blank only on cells holding matter |

### 3.2 Actions (appended after the v3 ids)
With `d` = the v3 `n_actions` and `Q = K + 4`: `MEASURE(q) = d + q` for q < Q, `INSCRIBE = d + Q`,
`READ = d + Q + 1`, `VERIFY = d + Q + 2` (charged and fails unless `formal_bridge`). `n_actions = d + Q + 3`.
`schema.action_factors` gains ("MEASURE", q), ("INSCRIBE", 0), ("READ", 0), ("VERIFY", 0).

### 3.3 Order of operations (v3 3.4, v4 steps in bold)
1. Basal.
2. Agent actions, **including MEASURE, INSCRIBE, READ, VERIFY (3.4, 3.5, 5.8)**; utterances (v3 3.5).
3. 2b. Pooled PUSH (v3 3.8), **moving `cell_record` with matter**.
4. Signals (v3), **then the speech FIFO update (3.5)**.
5. Deaths / respawn (v3).
6. Environment (v2 5.1-5.8), **with 5.7 integrity also clearing `cell_record` on emptied cells**.
7. Bookkeeping.

### 3.4 MEASURE(q): the instrument
The target is the front cell f (in bounds; ROCK allowed for heat). Quantities:

| q | Value |
|---|---|
| 0 | heat |
| 1..K | `matter[f, q-1]` (exact units) |
| K+1 | `cell_excite` |
| K+2 | `deg` (bond strength sum) |
| K+3 | mass `matter[f] . species_mass` (weighing) |

It succeeds iff f is in bounds and the agent's profile has `instruments`. Then `agent_reading[i] = (q + 1,
value)`. The action costs `measure_cost` and takes the agent's action slot (one tick).
*Amended by D6-70 (C6-ISO-15):* with the [OPT] `measure_noise = n > 0` (N1), the reading is `value + u - n`,
`u = rng.uniform_int(noise_key, tick, STREAM_ENV, 2^30 + slot, 2n + 1)`. `noise_key` is a uint32 run key derived by
the orchestrator from a sealed run secret (`ref.step4.derive_noise_key(secret, label)`, label run-local and public,
never the world seed) and supplied to the simulator only: `ref.step(..., noise_key=k)`, the jaxb params-layout entry
`m4spec.NOISE_KEY`, `kernel.store.resolve_step(backend, noise_key=k)`. It is not in cfg, params, state, events,
observations or the run store, and `env.public.WITHHELD` withholds it (`RUN_SECRETS`). A noisy MEASURE without a key
is an error on both backends (no fallback to the seed); with `measure_noise = 0` any key is ignored. The evaluator-side
identifiability gate (4.3) uses the fixed key `gen.identify.GATE_NOISE_KEY = 0` (its comparisons are common-mode).
Residuals: C6-ISO-16 (32-bit, non-cryptographic key), C6-ISO-17 (plumbing).
*Rationale: MS 7 "observe or measure", MS 12 "measurement through accessible sensors and instruments". The coarse
observation (log-compressed matter and heat) suffices for control but not for quantitative science. Exact local
reads of physical state reveal no params, only consequences (weighing pure samples measures species mass, which is
science).*

### 3.5 Records: dictation, inscription, reading
* **Speech FIFO (step 4).** Every alive agent appends its frame of this tick (B_s symbols, silence included) to
  `agent_speech`, dropping the oldest frame. Dead agents' buffers are zeroed.
* **INSCRIBE.** f is in bounds, non-ROCK, and holds matter. `cell_record[f] = agent_speech[i]` (the whole buffer
  overwrites the record). Cost: `inscribe_cost` + `inscribe_cost` x (number of non-blank symbols). If the agent
  cannot afford the per-symbol part, the action fails and only the base cost is kept.
* **READ.** f is in bounds and the profile has `marks`. `agent_read[i] = cell_record[f]`. It succeeds iff the
  record is non-blank. Cost `read_cost`. Reading takes the action slot.
* **Physics of records.** As marks: records move with their matter under PUSH (v2 3.5.3 / v3 3.8). They are
  cleared when the cell's matter is gone (5.7). They carry no energy and have no physical effect.
*Rationale: MS 10/12 "persistent inscriptions, shared records, publication or communication of findings, data
recording". Dictation reuses the agent's speech (v3), so writing needs no new message input, and any agent's code
can be written down, read and copied (cultural transmission). A record's meaning is never supplied in Track A.
Writing costs energy per symbol and needs a material substrate (MS 13: storage constraints).*

### 3.6 Observation (appended to v3 4.2)
* Vec fields: `reading_q_{0..Q+1}` (one-hot of the stored q + 1; 0 = none; Q + 1 = a VERIFY verdict); `reading_neg`; `reading_bit_{0..23}` (binary of
  min(|value|, 2^24 - 1)); `read_{l}_{s}` for l < L_rec, s < S (one-hot of the record read last tick).
* Grid channel: `record` (1 where `cell_record` is non-blank, inside the sensed window, if the profile has `marks`).
* Nothing else: no record author, no claim validity, no evaluator output.

### 3.7 What an experiment is, and what it costs
An experiment is a sequence of ordinary actions. For example: build a sealed chamber (ATTACH: energy +
bond_energy per unit), load reactants (GRASP/RELEASE), set heat (APPLY_HEAT: energy), stimulate (ACTIVATE: spark),
wait (basal cost per tick), measure (MEASURE: 1 per reading), record (INSCRIBE: per symbol). Controls are made the
same way: a second chamber without the stimulus, built at full cost. Agents have no reset, fork, rewind, snapshot
or parameter read. Replication is rebuilding. Repeated measurement is repeated action. The world is deterministic,
so an identical setup gives identical results. Whether agents notice this is part of what they can discover.

### 3.8 Records as artifacts
The v2 6.1 artifact support becomes `deg > 0 or cell_mark > 0 or cell_record non-blank`. The tracker
(`crucible6.artifacts`, D6-17) attributes INSCRIBE to `build` and READ to `use` (v2 6.3 step 6), so authorship,
readership, copying (equal `shape_hash` including records) and the influence of records are measurable. A record's
effect is tested with the D6-21 placebo-distribution removal test.

### 3.9 Invariants and events
The energy identity is unchanged (all costs become heat). Atoms are unchanged. `cell_record` is non-blank only on
non-ROCK cells holding matter at tick boundaries, and symbols are in [0, S]. Events appended: `measure_q[A]`
(-1 none), `inscribed[A]` (symbols written), `read_ok[A]`, `verify_status[A]` / `verify_steps[A]` (bridge).

### 3.10 Batched-backend implications (WS-M)
* MEASURE is one gather per agent. The FIFO is a roll of [A, L_rec]. INSCRIBE/READ are one scatter/gather of
  L_rec words per agent.
* Integrity clearing is elementwise over [H, W, L_rec].
* PUSH translation moves L_rec more planes. PUSH is already the dominant v2 cost (D6-20), so measure before
  claiming throughput.
* Memory is 64 KiB per 32x32 world at L_rec = 16 (int32). **[OPEN Q3]**: int8 storage.
* VERIFY and the formal system are reference-only (as the VM, L11). jaxb rejects `formal_bridge = True`.

## 4. Discoverable mechanism compositions [CORE]

### 4.1 What a mechanism is
A **mechanism** is a hidden structure that decides when matter transforms: a reaction (stoichiometry, energy,
activation, catalyst) together with its v2.1 condition program (what local quantities gate it, including neighbour
sums and regulatory species it does not consume), its excitation coupling (`rx_ex_drop`), and its place in the
reaction network. The evaluator keeps a **mechanism record** per world: per reaction, the canonical forms of v2.1
7.1 (exact, shape, ops, skeleton) and the network fingerprint. It is stored with sealed material and never
learner-readable.

### 4.2 Families and registered structural splits
A family is a generator configuration (chemistry budget, LawBudget, M2/M3 toggles, layout knobs) with an optional
**mechanism split** `MechSplit(salt_id, part, level)`. A condition is in part `A` or `B` according to
`sha256(salt || canonical_form_level(condition))[0] & 1`. The generator keeps or redraws conditions accordingly
(rejection sampling within `max_tries`, recorded like the v2.1 degeneracy reasons). Salts for sealed splits are held
by the evaluator (D6-13). Registered split types (each experiment picks a subset before running):

| Split | Train | Test | Probes |
|---|---|---|---|
| SAME | family F, part A | new seeds, same F and part | in-distribution |
| NOVEL-PARAM | F, part A | same skeletons, constants and thresholds redrawn (`exact` new, `shape` seen) | parametric generalisation |
| NOVEL-COMBO | F, part A | seen `shape` forms wired into new networks (regulator roles and reaction pairs unseen; network fingerprint new) | compositional recombination |
| NOVEL-SKELETON | F, part A at level `skeleton` | part B | structurally unseen mechanisms (E6 sense) |
| OOD-SIZE | default LawBudget | `LawBudget(depth_max=6, size_max=16)` (the E6/v2 OOD-LAW budget) | larger compositions |

E6/v2's fingerprint code (`law.network_fingerprint`, canonical forms) is reused unchanged. The split assignment is
evaluator-side.
*Rationale: MS 6 ("structurally novel mechanisms, not merely new coefficients"), MS 14, MS 18 (transfer to
structurally unfamiliar mechanisms). Hash partitions make held-out structure exact, reproducible and invisible to
learners.*

### 4.3 Identifiability admission (per M4 family)
A world is admitted to a mechanism-learning family only if a Track D experimenter, using **only learner
affordances** (elementary actions, MEASURE and its own observations; no params), can distinguish the target
mechanism from k = 4 skeleton-matched alternative programs drawn by the evaluator. "Distinguish" means: the
designed experiment's MEASURE outcomes differ for the true program and every alternative, within a budget of
`T_id` ticks and `E_id` energy, computed by simulation of each alternative on the same world. This is the E5g
lesson (D6-24): a family must be measured to afford what it claims to afford. Not identifiable means rejected,
with the reason recorded.

### 4.4 How hidden things stay hidden
* Params: `rx_cond`, all v2/v3 law params and the evaluator's mechanism records are in `schema.HIDDEN_PARAMS` /
  `env.public.WITHHELD` (unchanged rule: observe never receives them).
* Sensing routes are exhaustive and physical: observation (coarse), MEASURE (exact, local, state only), assay (v3
  M5; declared, off in strict A), and consequences over time.
* **Leak audit [CORE, WS-O]:** E11/v4 adds a byte scan. No learner-reachable stream (observations, records,
  learner files, process memory snapshots of the learner jail) may contain any `rx_cond` row, any mechanism
  canonical string, or any sealed claim or theorem digest (section 7). Pattern hashes are supplied by the evaluator.

## 5. The formal reasoning system (E8, L9) [CORE]

### 5.1 Kernel choice
An in-house **Metamath-subset kernel** (`crucible6.formal.kernel`, new workstream H), differential-tested against
mmverify.py and metamath-knife. Lean 4 is an optional export target for enriched tracks only. The survey and the
measured probe are in docs/research/M4_FORMAL_SYSTEMS.md. The deciding facts:
* Metamath's logic is pure data, so foundations can be generated.
* Checking is substitution plus a stack machine, and integer budgets fit naturally.
* At least 12 independent verifiers exist for differential testing.
* HOL Light's small kernel runs as a tactic-language toplevel, and Lean and Coq/Rocq have large trusted bases
  with no exact step budgets.

### 5.2 Foundations (databases)
A foundation is a frozen, canonical Metamath-subset database. It contains constants, variables, typecodes,
floating hypotheses (`$f`), axioms (`$a`, which may carry essential hypotheses `$e` inside `${ $}` blocks) and
disjoint-variable conditions (`$d`). There are no `$p` statements and no comments. Its identity is
`sha256(canonical bytes)`. Kinds:
* **F0 (declared minimal logic):** the implicational propositional calculus plus equality, a fixed database
  written by WS-H and reviewed; size target of about 40 labels.
* **FG (generated foundations):** `formal.gen.foundation(seed, FormalBudget)` draws a signature (sorts, operators
  with arities) and an axiom set (equations and conditional rules over that signature) from counter-based RNG
  streams. Each is checked for well-formedness and for **non-triviality**: the bounded "trivial prover" of 5.7
  cannot derive `x = y` for distinct variables. Consistency is not decidable in general; generated systems are
  kept equational or Horn-like so that a term model exists by construction. These are new mathematical universes
  with no human library.
* **FZ (bridge, [OPT]):** saturating int32 arithmetic axioms matching the v2.1 law semantics. With it, agents can
  state and prove properties of **their own** law-language models (e.g. "this condition program is false whenever
  heat < 10"). It never contains a world's hidden programs.
* **FE (enriched, [OPT], labelled):** `set.mm` subsets or exported libraries. These are never used in the strict
  from-scratch track.
*Rationale: MS 11 ("exclude existing theorem libraries ... expose only the declared initial formal rules";
"compositional theories"; "never label discovery within a supplied logic as discovery of that logic").*

### 5.3 Submissions and the kernel
A submission is `Theorem(stmt, ehyps, dv, proof)`:
* `stmt`: a typecode followed by a symbol string.
* `ehyps`: its own essential hypotheses. A conditional theorem; empty for unconditional claims.
* `dv`: disjoint-variable pairs it requires.
* `proof`: an uncompressed sequence of label references, each an index into (foundation labels) ∪ (the submission's
  own `ehyps` and floating hypotheses) ∪ (registry theorems with index < the current registry length).
There are no declarations of any kind: a submission cannot introduce a constant, variable, `$f` or `$a`.
`kernel.verify(foundation, registry, submission, budget) -> Verdict` executes Metamath's RPN semantics:
push hypotheses; for an assertion, unify its mandatory hypotheses against the stack, substitute, check `$d`, push
the result; at the end, exactly one stack entry equal to `stmt`. Verdicts:
* `ACCEPT(steps, deps)`, where `deps` is the transitive set of foundation axioms used, computed from the registry
  closure;
* `REJECT(reason)`, with reason in {malformed, unknown_label, forward_or_self_reference, stack_underflow,
  unification, dv_violation, final_stack, typecode};
* `UNKNOWN(budget)`.
Budget accounting is exact integers: each label costs `1 + (total symbols of the substituted expressions it
pushes)`. Further caps: proof length, stack depth, expression length. When any cap is exceeded the verdict is
UNKNOWN, never ACCEPT. The kernel is pure Python, has no I/O, and is deterministic. The same inputs give the same
verdict and step count.

### 5.4 Registry and proofs as artifacts
A **registry** is append-only and content-addressed. Each entry holds (index, statement, ehyps, dv, proof hash,
deps, submitter tag, tick or step). Index order makes the citation graph a DAG by construction: circular or
mutually recursive evidence cannot exist. A theorem cites earlier entries by index. There is one registry per
formal world (5.7) or per v4 world (bridge, 5.8). Proof bytes are stored as content-addressed blobs in the run store
(kernel B). An entry can be re-verified from scratch with `kernel.reverify(foundation, registry_prefix, entry)`
by any party.

### 5.5 Relation to world laws
* Formal mathematics never reads or writes world state. World physics never consults proofs.
* The connection is that agents' **models** can be formal objects. A c6claim/1 claim (6.1) uses the v2.1 language,
  and under FZ its programs can be stated and proved about. A proof establishes a property of the *model*. Whether
  the model matches the world is an empirical question for the E9 tester.
* Grounded mathematics (counting, conservation, symmetry, optimisation) is met in the world itself and evaluated
  through E9 invariant claims (6.5) and behaviour, not through the kernel.
*Rationale: MS 11 (grounded and formal routes), MS 12 (models tested against the world).*

### 5.6 E8 acceptance tests (registered before any run; both run on the kernel and differentially)
* **T1 valid:** every proof in the reference corpus is ACCEPTED. The corpus contains F0 theorems written by WS-H,
  plus proofs found by the evaluator's reference prover on 200 generated foundations.
* **T2 invalid:** every mutation of T1 proofs is REJECTED with the expected reason class. Mutations: delete, swap
  or duplicate a label; substitute a wrong `$f`; change the statement; violate a `$d`; wrong typecode.
* **T3 circular:** self-citation, forward citation, and a pair of theorems citing each other (submitted in either
  order) are REJECTED (forward_or_self_reference). The probe in the survey §3 shows mmverify behaving the same way.
* **T4 smuggled axioms:** submissions containing any declaration token are REJECTED as malformed. A foundation-hash
  mismatch is REJECTED. A proof citing a registry entry whose `deps` include an axiom outside the experiment's
  declared foundation is REJECTED. Conditional theorems (non-empty `ehyps`) are ACCEPTED only as conditional and
  are never counted as unconditional discoveries. (The survey §3 probe shows an unmodified verifier ACCEPTS a
  smuggled `$a` when the submitter controls the database: this test is the format guard.)
* **T5 budget:** proofs over budget are UNKNOWN, never ACCEPT. Raising the budget turns them into ACCEPT or REJECT,
  consistent with T1/T2.
* **T6 differential:** on at least 10,000 generated (foundation, submission) cases outside the budget limits, the
  verdicts agree with mmverify.py and metamath-knife (accept vs reject). Each translated case is a full `.mm` file.
* **T7 determinism:** identical verdict, reason and step count across repeated runs, processes and hosts.
* **T8 isolation:** the kernel and registries run only in simulator or evaluator processes. A learner can reach
  them only through the submission channel. Checked by WS-O.

### 5.7 The formal environment (L9-math; separate from the physical world)
`FormalEnv(foundation, registry, budget)` is an episodic environment with the same functional API style as VecEnv.
* **Observation:** the current proof stack (bounded, symbols as ids, no names), the goal statement if the episode
  has one, and the registry's statements. Strict track: no human symbol names.
* **Actions:** push label j (foundation labels, the goal's hypotheses, registry entries), or propose a statement:
  build `stmt` symbol by symbol with an END token (self-generated conjectures).
* **Termination:** the stack top equals the goal (or the proposed statement) and the kernel verdict is ACCEPT, so
  the theorem is appended to the registry; or the step budget is exhausted.
* **Signals:** declared per experiment, for example 1 on ACCEPT of a non-trivial new theorem. Hidden target lists
  are never signals.
* **The trivial prover** (evaluator-side, also the matched-compute baseline): breadth-first enumeration of proofs
  up to `β_triv` kernel steps. A theorem it finds within `β_triv` is **trivial**.

### 5.8 [OPT] In-world bridge: VERIFY
VERIFY reads a submission encoded (c6proof/1, nibble code over symbols 1..16; needs S >= 16) in the records of a
bonded strip starting at the front cell, read in the facing direction as the VM strip (v2 7). It runs the kernel
with budget `min(verify_budget, energy // verify_step_cost)` steps, charging `verify_step_cost` per step as heat at
the strip head. On ACCEPT the theorem is appended to the world registry state (`thm_count` int32 [], `thm_digest`
int32 [thm_max, 8], `thm_tick` int32 [thm_max]). The verdict is visible through `last_ok` and `agent_reading`
(q = Q: value = registry index or −reason code). Reference backend only.
*Rationale: proofs then cost real energy, are public in-world artifacts, and can be cited by other agents
(MS 8 "programs, symbolic records"; MS 13 "knowledge sharing").*

## 6. Agent-produced science: claims and the independent tester (E9) [CORE]

### 6.1 The claim format c6claim/1 (Track B declared tool; the same structure is used by Track D tests)
A claim is a **conditional prediction about local dynamics**, written in the v2.1 law language. That is the same
language as the hidden laws, so agents' theories and the world's mechanisms are comparable in structure:

```
Claim = (pre: B-program, obs: I-program, lo: int32, hi: int32, h: horizon ticks in [1, 64],
         p: claimed probability in 1/1024 units, rho: agent-exclusion radius in [0, 8])
"For a cell c at time t0 where pre(c) holds on the fields at t0, and no alive agent is within Chebyshev rho of c
 during (t0, t0 + h], obs(c) evaluated at t0 + h lies in [lo, hi] with probability p."
```

* *Amended by N19.6 (D6-62):* on natural conditions p is the case-level rate q_W over a declared natural regime
  W = (T, B): every valid (layout, cell, t0) case of W counts once, t0 = 0 and onset ticks included; by default
  B = 0 and T is the learner's own episode horizon.

* `obs` may read the fields at t0 + h (`READ j`) and at t0 (`READ0 j` = word op 2 with `arg = F + j`), so changes
  (Δheat, matter produced) are expressible. `pre` reads t0 fields.
* An intervention is expressed as a precondition on the state it creates. For example, "1 X, 1 Y, heat in
  [40, 60], excited" is what an agent produces by RELEASE, APPLY_HEAT and ACTIVATE.
* Encoding (S >= 16): symbols 1..16 are nibbles 0..15. Each field is length-prefixed and stored as 32-bit words,
  8 nibbles little-endian. The order is `MAGIC 0xC6C1A101`, h, p, rho, lo, hi, `n_pre`, pre words, `n_obs`, obs
  words, `CRC32` of the preceding words. The words are read from the records of a bonded strip, in facing order,
  from its head cell.
* Programs must pass the v2.1 validator (types, size <= 32, depth <= 8). They need not pass the generator's
  degeneracy screen: agents may claim anything, and the tester classifies it.
*Rationale: MS 12 ("hypothesis representation", "prediction under novel conditions"; "do not limit hypotheses to
nine predefined templates"). One typed, compositional, bounded language covers every local regularity the
generator can produce and more. Writing a claim costs real in-world resources.*

### 6.2 Collection and commitment
At registered checkpoints the evaluator replays the run (or reads the trace) and decodes every claim strip present.
It records `sha256(claim words)`, the author (the artifact tracker's INSCRIBE attribution) and the tick. A claim
equal (canonical form, v2.1 7.1 `exact` of both programs plus the numbers) to an earlier claim is a DUPLICATE, and
credit goes to the earliest. Claims are frozen (the hashes are written to the run store) **before** any test runs.
Results are never returned to agents unless the experiment declares a review signal (Track B).

### 6.3 Test-case generation under unseen conditions
For each claim, the tester draws N test cases (registered, default 256) from up to three sources. The mix is
registered per experiment.
1. **Natural:** sealed worlds of the claim's family run under a registered background policy (default: no agents).
   Pick (cell, t0) where `pre` holds and no agent is within rho during the horizon.
2. **Constructed:** sealed worlds. At t0 the tester overwrites one cell neighbourhood (radius 1) with values
   proposed by a bounded sampler (matter 0..12 per species, heat 0..400, excitation states, bonds 0..bond_max).
   It accepts the proposal if `pre` holds and energy is booked to the probe sink/source, as v2 6.4. Then it runs
   h ticks. This tests conditions that may never occur naturally (extrapolation).
3. **Shifted:** NOVEL-PARAM or NOVEL-COMBO worlds of the same family (generality).

Every test state must be unseen. Its local state hash (the 3x3 fields at t0) must not occur in the authoring
agent's trajectory up to the claim tick. Collisions are discarded and counted. If fewer than `n_min = 32` valid
cases are found within `10 N` attempts, the claim is **UNTESTABLE**.

### 6.4 Scoring and calibration
* Outcome per case: `hit = lo <= obs <= hi`.
* With `p_c = clip(p / 1024, 1/1024, 1023/1024)`, the claim's log score is `S = mean(log2 p_c if hit else
  log2(1 − p_c))`.
* **Baseline:** `b` = the hit frequency of the same event `[lo, hi]` on **unconditioned** cells, i.e. the same
  worlds and t0 distribution with `pre` dropped (estimated on N separate cases), clipped the same way.
* **Skill** = `S − S_b`, where `S_b` is the log score of predicting b on the claim's own test cases. Skill > 0
  means the claim's condition carries information about the outcome beyond its base rate.
* **Uncertainty:** a bootstrap CI over cases. Two-sided binomial test of the hit count against `p_c` (calibration).
* **Per learner:** a reliability table (claims binned by p in eighths: mean p vs hit rate), expected calibration
  error, and Brier score.

### 6.5 Verdict classes (exactly one per claim)
| Class | Condition |
|---|---|
| MALFORMED | decode, CRC or validator failure |
| DUPLICATE | 6.2 |
| UNTESTABLE | fewer than n_min valid unseen cases (unsatisfiable or near-unsatisfiable preconditions) |
| UNFALSIFIABLE | [lo, hi] covers the whole range of `obs` over the tester's sampler domain (checked by evaluating obs on 4,096 sampler states) |
| INVARIANT | b ≥ 1 − 2^-10 and zero misses in all cases, including constructed ones: a universal regularity (e.g. conservation, bounds). Credited in its own category, not as predictive skill |
| TRIVIAL | b ≥ 1 − 2^-6 otherwise (almost always true without the condition) |
| SUPPORTED | skill CI lower bound > 0, and the calibration test does not reject at α = 0.01 |
| OVERCONFIDENT | skill CI lower bound > 0, but hits significantly below p (informative, miscalibrated) |
| REFUTED | otherwise |

**Multiplicity:** a learner's SUPPORTED claims are re-tested with Benjamini-Hochberg (q = 0.05) over the
sign-flip p-values of their skill. Claims that do not survive become REFUTED-BY-MULTIPLICITY. Claim spam is
further limited by its in-world cost.
*Rationale: MS 11/12 ("prevent trivial theorem enumeration from dominating discovery metrics", "competing
explanations, statistical testing"). A proper scoring rule against the condition-free base rate removes
tautologies, and invariants are kept as their own legitimate class.*

### 6.6 E9 engineering acceptance (Track D; registered before any run)
1. A scripted scientist builds a setup, measures and inscribes six claims in c6claim/1 in a designed v2 world:
   (a) a true non-trivial claim derived from the hidden law; (b) a false claim; (c) a tautology; (d) an
   unsatisfiable precondition; (e) a conservation invariant; (f) a true claim with an overconfident p.
2. The tester returns SUPPORTED, REFUTED, UNFALSIFIABLE or TRIVIAL, UNTESTABLE, INVARIANT and OVERCONFIDENT
   respectively, on sealed worlds it generated itself.
3. Every decoded claim equals the script's intended claim word for word (in-world round trip).
4. No test state's hash occurs in the scientist's trajectory.
5. The tester's process never opens learner files (WS-O audit).
6. Re-running the tester from the run store gives identical verdicts (determinism).

## 7. Learning tests: preregistrable procedures (L2, L9, L4) [CORE; no runs specified here]

### 7.1 Common elements
* **Tracks:** Track A primary. Claim-schema or formal-goal interfaces mean Track B, and are labelled.
* **Seeds:** at least 5 learner seeds. Sealed evaluation worlds are minted after training and held by the
  evaluator (L1-C pattern, D6-29). Splits come from 4.2, with salts sealed.
* **Statistics:** hierarchical bootstrap over seeds x worlds, Holm across controls, preregistered minimum effects,
  and a per-seed sign criterion (≥ 4 of 5 seeds positive), as L1-C.
* **Controls**, defined once:
  * random: uniform valid actions.
  * frozen: initial weights, never updated.
  * model-free: the same architecture without a predictive head, same compute.
  * shuffled-mechanism: trained on worlds whose target condition programs are redrawn per episode among
    skeleton-matched alternatives, so no stable mechanism exists to learn; same budget. It separates mechanism
    knowledge from generic competence.
  * oracle-free: the primary arms never receive assay, params, demonstrations or claim feedback. Oracle-assisted
    arms are reported separately.
  * matched compute: equal environment steps and equal learner FLOP class.
  * Track D ceiling: a privileged experimenter, reported for scale, never a pass condition.

### 7.2 L2: prediction and intervention on hidden mechanisms
* **Worlds:** an M4 mechanism family whose admitted worlds pass 4.3 identifiability, and where the only
  exothermic opportunity near the agents is gated by a target mechanism (family-level design, recorded). Test on
  SAME and NOVEL-PARAM sealed worlds.
* **Intervention metric I (co-primary, all learners):** agent-credited net chemical energy from mechanism-gated
  reactions per agent-episode (`env.signals.intake_energy`, restricted by events to the target reactions).
* **Prediction metric P (co-primary for learners that declare a prediction head; reported n/a otherwise).** The
  evaluator issues prediction queries through `PL.predict(ls_snapshot, obs_history, rec_state, actions_plan, h)`.
  It returns a distribution over the learner's own coarse observation bins for registered window cells after h
  ticks of a planned action sequence. Query states are forks of sealed worlds, set up so that the target
  mechanism is near its gate (within ±25% of the condition's critical value, computed evaluator-side). P is the
  mean log-likelihood of the realised bins. Queries reveal nothing hidden: inputs and outputs are in the learner's
  observation space.
* **Secondary for model-free learners:** a linear probe from frozen representations to the gated outcome, against
  the same probe on frozen (initial) features.
* **Pass:** I(trained) exceeds random, frozen and shuffled-mechanism by δ_I. If P is declared, P(trained) exceeds
  frozen, model-free (probe) and shuffled-mechanism by δ_P. Both are tested on sealed worlds, with I(trained)
  > I(init) on the learning curve.

### 7.3 L9: a verified discovery without receiving the answer
"Without receiving the corresponding answer" means all of the following, and each is verified:
* (i) the statement or claim and any proof or derivation never entered the learner's inputs (observations,
  signals, records it read, files). The E11/v4 byte scan uses sealed digests (4.4).
* (ii) no Track D or human demonstration, curriculum item or reward was keyed to that statement.
* (iii) the hidden mechanism (science route) was never in a learner-reachable path.
* (iv) the discovery is not trivial (5.7, 6.5).

**Math route (FormalEnv, strict F0 or FG foundations).**
* The evaluator mints sealed **target sets** per foundation: statements proved by its reference prover at depth
  greater than β_triv, never shown.
* The learner explores with self-generated conjectures only (no goal interface, or a declared goal sampler that
  excludes sealed targets).
* **Discovery** = an ACCEPTED unconditional theorem that equals a sealed target (canonical statement), or a
  non-trivial theorem cited by at least m later ACCEPTED theorems in a downstream task (reuse).
* **Controls:**
  * matched-compute trivial and random provers (same kernel steps);
  * frozen learner;
  * foundation-shuffled control: the same learner trained on a different generated foundation, tested on this
    one. It separates learned theory-specific skill from generic search.
* **Pass:** the trained learner's sealed-target discoveries exceed every control's (Holm, δ), on foundations
  generated after training.

**Science route (worlds, Track B claim schema, or Track A with prediction probes).**
* **Discovery** = a SUPPORTED claim (6.5, after BH) whose `pre`/`obs` programs relate the quantities that the true
  hidden condition reads. This is checked evaluator-side by the regulatory-read overlap of 4.1. The claim must be
  made in NOVEL-SKELETON or NOVEL-COMBO worlds the learner explored, about mechanisms whose skeleton never appeared
  in training.
* **Controls:** a claim-generator baseline (random valid claims with matched count and in-world cost; BH must leave
  it fewer SUPPORTED), shuffled-mechanism training, and the frozen learner.
* **Pass:** more SUPPORTED structurally-aligned claims than every control (Holm, δ). Calibration (ECE) is reported.

### 7.4 L4: transfer to novel configurations
* **Train** on family F, part A (SAME). **Test** on the registered subset of NOVEL-PARAM, NOVEL-COMBO,
  NOVEL-SKELETON and OOD-SIZE, plus non-mechanism shifts declared per experiment: new species count K', new layouts,
  new partners (v3 cross-play).
* **Metrics:**
  * zero-shot outcome Y on each test split;
  * few-shot sample efficiency (environment steps until Y reaches a registered threshold);
  * transfer ratio `(Y_transfer − Y_fresh) / (Y_target-trained − Y_fresh)` at matched steps.
* **Controls:** fresh learner; frozen; learner trained on shuffled-mechanism worlds (generic-skill control); learner
  trained on the test distribution with the same budget (upper reference, not a pass condition).
* **Pass (per split, reported separately):** zero-shot or few-shot gain over fresh and over shuffled-mechanism by
  δ with Holm. NOVEL-SKELETON is the strongest claim. Forgetting of the training split is reported (L6 later).

## 8. Workstream mapping
| WS | v4 work |
|---|---|
| CD | gen: M4 families, MechSplit rejection sampling, identifiability admission (4.3); ref v4 actions (3.4-3.5), integrity and PUSH record movement |
| M | jaxb v4 (3.10); bit-equality on every v4 field; formal bridge rejected |
| EL | observe v4 (3.6); `PL.predict` interface; FormalEnv wrapper for learners; Track labels |
| N | `evalx.science` (6.2-6.5 tester, scoring, classes), E9 procedure, L2/L4/L9 registrations, sealed target minting with WS-H |
| H (new) | `crucible6.formal`: kernel, F0, FG generator, registry, trivial and reference provers, differential harness (mmverify.py, metamath-knife), E8 procedure |
| F | artifacts: record support and attribution (3.8), claim-strip decoding helper |
| O | E11/v4 leak audit (4.4), kernel isolation (5.6 T8), tester isolation (6.6) |

## 9. Equivalence and acceptance obligations (summary)
* Reduction (section 0): the v3 suite plus v4-off worlds.
* ref == jaxb on every v4 field over 20 v4 worlds x 300 ticks of random actions, including MEASURE, INSCRIBE, READ
  and records moved by PUSH.
* E8 (5.6) and E9 (6.6) are Track D engineering tests, registered before their first run.
* L2/L4/L9 (7) are registered with numbers (δ, N, splits, budgets) before any training.

## 10. Open questions for the lead
1. **MEASURE scope.** Exact local reads of heat, matter, excitation, degree and mass (q < K + 4). Should mass stay
   measurable (it reveals `species_mass` by weighing), and should there be a measurement-noise option?
2. **Dictation.** Records are written from the agent's own speech FIFO (no new input channel). Alternatively,
   INSCRIBE could take a payload from a separate learner output. Dictation keeps one channel but couples writing
   to speaking costs.
3. **Record storage dtype and size:** int32 [H, W, 16] (64 KiB per 32x32 world) vs int8.
4. **Claim language = v2.1 law language** (with READ0 for t0 fields): accept, or allow richer observables
   (multi-cell, time series)?
5. **Claim tester sources:** natural, constructed and shifted, mixed per experiment. Should constructed states
   (which overwrite cells and book energy to the probe sink) count as "unseen conditions" for E9, or only natural
   and shifted ones?
6. **Verdict thresholds:** n_min = 32, N = 256, INVARIANT at b ≥ 1 − 2^-10, TRIVIAL at b ≥ 1 − 2^-6, calibration
   α = 0.01, BH q = 0.05. Fix these now or per experiment?
7. **Formal kernel:** confirm the in-house Metamath-subset kernel (≤ 500 lines, workstream H) with differential
   testing, and Lean 4 only as an optional export.
8. **F0 content:** implicational propositional calculus plus equality (about 40 labels) vs a richer first-order
   core. Who writes and reviews it?
9. **Generated foundations** restricted to equational/Horn systems (term models exist, so they are consistent by
   construction): acceptable as the strict-track "new mathematics"?
10. **In-world VERIFY bridge:** keep optional and reference-only, or drop it from M4 and keep formal maths fully
    isolated?
11. **L9 math discovery definition:** a sealed-target hit or downstream reuse. Is reuse by the same learner
    enough, or must another learner reuse it?
12. **L2 prediction probe (`PL.predict`):** is querying a learner's own observation-space predictions acceptable
    for Track A? (It reveals nothing hidden, but asks the learner for an output it may not have been trained to
    give.)
13. **Identifiability admission** (4.3, k = 4 alternatives) as a family gate: adopt, given E5g's experience?
14. **Review feedback:** should any experiment return claim verdicts to agents (a declared Track B "peer review"
    signal), or never in M4?
