# Crucible 6.0 action spaces: current (by configuration) and planned (by milestone)

Directive Part II ("Report the exact current and planned action spaces by milestone, including which capabilities
are finite, parameterized, compositional or dynamically created"). WS-LI, branch c6/li-1, base 8004e13fb.

Source of truth: `crucible6.schema` (action ids, `decode_action`, `action_cost_table`, `utter_bandwidth`) and the
world configurations in the repository. Every table below was produced by `crucible6.env.capabilities`
(`action_space`, `capability_table`, `symbol_bandwidth`) from those configurations; `tests/test_v5_actions.py`
checks the id formulas and counts. Nothing here is a design proposal unless it is in section 4 and marked PLANNED.

## 1. How an action is formed (contract v5 section 3)

```
Action(physical_action_id, communication_symbols)
physical_action_id     one id in 0 .. schema.n_actions(cfg) - 1 per agent per tick
communication_symbols  Bw = schema.utter_bandwidth(cfg) positions over 0 .. n_symbols (0 = silent); v3 parallel
                       worlds only; ABSENT elsewhere (the channel is then the EMIT(s) physical action)
```

Ids are appended by schema version, so every earlier id keeps its meaning (contracts v2 0, v3 0, v4 0). With
K = n_species, S = n_symbols, M = m2.n_marks, Q = K + 4:

| block | ids | count |
|---|---|---|
| v1 | WAIT 0, MOVE 1, TURN_L 2, TURN_R 3, GRASP(k) 4+k, RELEASE(k) 4+K+k, REACT 4+2K, APPLY_HEAT 5+2K, EMIT(s) 6+2K+s | b = 6 + 2K + S |
| v2 (cfg.m2) | ATTACH(rel) b+rel, DETACH(rel) b+3+rel, PUSH b+6, ACTIVATE b+7, MARK(v) b+8+v (v = 0..M, 0 erases), EXEC b+9+M | c = b + 10 + M |
| v3 (cfg.m3) | TRANSFER_M(k) c+k, TRANSFER_E c+K | d = c + K + 1 |
| v4 (cfg.m4) | MEASURE(q) d+q, INSCRIBE d+Q, READ d+Q+1, VERIFY d+Q+2 | d + Q + 3 |

Disabled layers keep their ids (ruling L12): the action is charged and fails. In particular EXEC fails unless
`m2.vm` (False in every configuration listed below), VERIFY is charged and fails (ruling N10: the formal bridge is
dropped from M4), and in v3 parallel mode the EMIT(s) ids remain but are charged and fail.

## 2. Current action spaces by configuration

| key | configuration (where used) | schema | K | S | physical ids | channel | Bw | symbol choices per tick | obs grid, vec |
|---|---|---|---|---|---|---|---|---|---|
| v1-default | `WorldConfig()`: L1-A / A2 / B, ladder levels 1-3, L4-T target, evalx default / dense / large | v1 | 6 | 4 | 22 | emit | 0 | one EMIT(s) id | [7, 7, 17], [33] |
| v1-ladder-L0 | `ladder.level_cfg(0)`: L4-T source, WS-LI throughput | v1 | 6 | 4 | 22 | emit | 0 | one EMIT(s) id | [7, 7, 17], [33] |
| v1-ood-chem | `evalx.worlds` ood_chem / ood_e6 (K = 10) | v1 | 10 | 4 | 30 | emit | 0 | one EMIT(s) id | [7, 7, 21], [45] |
| v2-default | `WorldConfig(m2=M2Config())`: M2 / E5 / E6v2 worlds | v2 | 6 | 4 | 36 | emit | 0 | one EMIT(s) id | [7, 7, 25], [47] |
| v3-emit-v1base | `WorldConfig(m3=M3Config.emit_control())` (v3 section 0 reduction) | v3 | 6 | 4 | 29 | emit | 0 | one EMIT(s) id | [7, 7, 19], [51] |
| v3-E7 | `evalx.proc_e7` worlds (6 agents, v2 base) | v3 | 6 | 4 | 43 | parallel | 2 | 25 | [7, 7, 35], [69] |
| v3-F1 | `gen.families` F1_scout_forager (v1 base) | v3 | 6 | 4 | 29 | parallel | 2 | 25 | [15, 15, 27], [88] |
| v3-F2 | `gen.families` F2_assay_novice (v1 base) | v3 | 8 | 8 | 39 | parallel | 1 | 9 | [11, 11, 33], [100] |
| v3-F3 | `gen.families` F3_joint_production (v2 base) | v3 | 6 | 4 | 43 | parallel | 2 | 25 | [7, 7, 35], [101] |
| v3-F4 | `gen.families` F4_complementary (v1 base) | v3 | 6 | 4 | 29 | parallel | 2 | 25 | [7, 7, 27], [88] |
| v3-L1i | `gen.m3levels.l1i_cfg` / `l1ir_cfg` (F2 on the v2-off base) | v3 | 8 | 8 | 53 | parallel | 1 | 9 | [11, 11, 41], [114] |
| v4-thermal | `gen.families4` M4-thermal (also the base of the L2 worlds, `gen.l2`) | v4 | 6 | 4 | 56 | parallel | 2 | 25 | [7, 7, 36], [183] |
| v4-regulatory | `gen.families4` M4-regulatory | v4 | 6 | 4 | 56 | parallel | 2 | 25 | [7, 7, 36], [183] |
| v4-mixed | `gen.families4` M4-mixed | v4 | 6 | 4 | 56 | parallel | 2 | 25 | [7, 7, 36], [183] |

"Symbol choices per tick" = (S + 1)^Bw for the parallel channel (silence included). Symbol bandwidth sensed: v1, v2
and emit mode, one symbol per sending agent per tick (`signal_s` grid channels); v3 parallel, Bw positions per sender
(`msg_b_s` grid channels and, with `hear_far`, `heard_q_b_s` quadrant counts).

### 2.1 v1-default (22 ids; the M1 elementary interface named in Part II)

| type | ids | parameter (range) | energy cost | class |
|---|---|---|---|---|
| WAIT | 0 | | 0 | finite |
| MOVE | 1 | | 2 | finite |
| TURN_L | 2 | | 1 | finite |
| TURN_R | 3 | | 1 | finite |
| GRASP | 4-9 | species k (0..5) | 1 | parameterized |
| RELEASE | 10-15 | species k (0..5) | 1 | parameterized |
| REACT | 16 | | 1 | finite |
| APPLY_HEAT | 17 | | 1 | finite |
| EMIT | 18-21 | symbol s (0..3) | 1 | parameterized |

### 2.2 v2-default (36 ids) adds

| type | ids | parameter (range) | energy cost | class |
|---|---|---|---|---|
| ATTACH | 22-24 | rel: 0 left, 1 ahead, 2 right of the front cell | 1 (attach_cost) | parameterized |
| DETACH | 25-27 | rel (0..2) | 1 | parameterized |
| PUSH | 28 | | 1 | finite |
| ACTIVATE | 29 | | 1 | finite |
| MARK | 30-34 | mark v (0..4; 0 erases) | 1 | parameterized |
| EXEC | 35 | | 1 (+ metered instructions) | compositional (fails: vm off) |

### 2.3 v3 (E7, F3: 43 ids) adds; v1-based families (F1, F4: 29 ids) add the same block after id 21

| type | ids (v2 base) | parameter (range) | energy cost | class |
|---|---|---|---|---|
| TRANSFER_M | 36-41 | species k (0..5) | 1 (transfer_cost) | parameterized |
| TRANSFER_E | 42 | | 1 | finite |
| communication_symbols | (not an id) | Bw positions x symbol 0..S | utter_cost per non-silent symbol | parameterized |

F2 / L1i (K = 8, S = 8): GRASP 4-11, RELEASE 12-19, REACT 20, APPLY_HEAT 21, EMIT 22-29, then TRANSFER_M 30-37,
TRANSFER_E 38 (F2, v1 base) or the v2 block 30-43 and TRANSFER_M 44-51, TRANSFER_E 52 (L1i).

### 2.4 v4 (M4 families and L2: 56 ids) adds

| type | ids | parameter (range) | energy cost | class |
|---|---|---|---|---|
| MEASURE | 43-52 | quantity q (0..9: heat, matter_k, excite, deg, mass) | 1 (measure_cost) | parameterized |
| INSCRIBE | 53 | (writes the speaker's speech FIFO: L_rec symbols) | 1 + 1 per non-blank symbol | compositional |
| READ | 54 | | 1 | finite |
| VERIFY | 55 | | verify_step_cost (charged, fails: N10) | finite (inert) |

### 2.5 The formal environment (L9-math; separate from the physical world, contract v4 5.7)

`crucible6.formal.env.FormalEnv` has its own fixed-count action space, `n_actions = n_found + max_hyps + thm_max +
n_symbols + 2`: push foundation label j, push goal hypothesis i, push registry theorem k (`thm.k`, k <
len(registry)), append symbol s to the conjecture buffer, END (the buffer becomes the target), SUBMIT. Its size
depends on the foundation (labels and symbols) and FormalEnvConfig (max_hyps = 8, thm_max = 256 by default). It is
not behind the v5 world interface (no grid observation); a v5 adapter for it is not part of this deliverable.

## 3. Capability classes (current)

| class | what it means here | members now |
|---|---|---|
| finite | one fixed id, no argument | WAIT, MOVE, TURN_L, TURN_R, REACT, APPLY_HEAT, PUSH, ACTIVATE, TRANSFER_E, READ, VERIFY (inert); formal: END, SUBMIT |
| parameterized | a fixed family of ids over a bounded argument read from the configuration | GRASP(k), RELEASE(k), EMIT(s), ATTACH(rel), DETACH(rel), MARK(v), TRANSFER_M(k), MEASURE(q); `communication_symbols` ((S+1)^Bw per tick); formal: push label / hypothesis, append symbol |
| compositional | one id whose effect is defined by a structure the agents composed | EXEC (runs the program written as marks on a bonded strip; CALL composes strips by juxtaposition; v2 7; **disabled in every current configuration**, vm = False, reference backend only); INSCRIBE (writes the agent's own recent utterances, a composed string, as a persistent record); sequences of utterances (protocols are not supplied, v3 8) |
| dynamically created | an affordance that exists only because something was made during the run, without a new hard-coded id | (a) agent-built artifacts change what fixed ids do: ACTIVATE on agent-built excitable structures, PUSH on bonded groups, READ of records others inscribed (v2 6, v4 3.8); the id set is fixed, the effective affordance is created; (b) formal environment: every theorem the learner proves is appended to the registry and becomes a new pushable id `thm.k` (up to thm_max); (c) EXEC programs (when vm is enabled) are new procedures invoked through one id |

Strictly, no current configuration creates new action ids at run time in the physical world: the physical id count is
fixed by the configuration. Dynamically created affordances exist only as (a) and (c) above, and as new ids only in
the formal environment (b).

## 4. Planned action spaces by milestone (PLANNED: governing text, not implemented)

| milestone | governing text | action-space change | status at 8004e13fb |
|---|---|---|---|
| M1 | MASTER_SPEC 22, contract v1.1 | the 22-id elementary interface (v1) | implemented |
| M2 | contract v2 (L1-L16) | +ATTACH, DETACH, PUSH, ACTIVATE, MARK, EXEC; artifacts; metered VM [OPT] | implemented; VM reference-only and off in all configs |
| M3 | contract v3 (M1-M15) | +TRANSFER_M/E; parallel utterance channel (communication_symbols) | implemented (jax backend needs a v2 base) |
| M4 | contract v4 (N1-N14) | +MEASURE(q), INSCRIBE, READ; VERIFY dropped (inert) | implemented |
| M5 | MASTER_SPEC 8 ("an invention should be able to expand the set of effective actions available to agents through a generic interaction or invocation interface ... without registering a new globally hard-coded action"), 13; Part II | a generic invoke / interact interface over artifacts (compositional, dynamically created effective actions); exchange and persistent social arrangements | PLANNED; no contract or code (reserved workstream WS-AFF, WORKSTREAMS_D 1) |
| Part II computational universe | Part II "Parallel universe configurations" 2; MASTER_SPEC 9 | the same substrate with bounded general-purpose computation available from the start (EXEC with the VM on; programs as persistent artifacts), records, formal reasoning | PARTIAL: VM (reference backend), records (v4) and FormalEnv exist; no configuration enables them together; jaxb VM support absent |
| Part II seeded civilization | Part II 3 | pre-existing technological, social, economic and digital infrastructure agents can extend | PLANNED; no design |
| M6 | MASTER_SPEC 22 | none required (continual learning over the existing spaces); self-generated goals are a learner capability (v5 `propose_goal`), not an action | n/a |
| M7 | MASTER_SPEC 22 | scale existing mechanisms; extend only with a research hypothesis | PLANNED |

Requirements any planned extension must keep (contract v5 0): new ids are appended (existing ids never change
meaning); `schema.decode_action` names every id; observation channels added with them get a v5 field rule; learners
resolve the space from the configuration (`env.capabilities.action_space`), never from a constant.
