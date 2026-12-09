# Learned skills: definition, verification instrument and hierarchical comparison learner (WS-SK)

Status: DESIGN, R1 (Gate 6 groundwork), branch `c6/sk-1`. Committed before any instrument or learner code. Governing
text: RECOVERY_DIRECTIVE sections 11 (learned skill discovery: no hardcoded repertoire), 12 (CAM's own higher-level
action space), 14 (accounting), 18 (G10, G11); DISCOVERY_DIRECTIVE Part I 8, Part III 15, G10/G11. Everything this
workstream produces in R1 is DEVELOPMENT data. Scripted controllers are feasibility references and calibration
cases only, never evidence that any learner acquired anything.

## 1. Vocabulary

* **Primitive action**: one physical action id of the configuration (`env.capabilities.action_space`). Every
  primitive action an agent takes is one agent-environment transition (section 7).
* **Segment**: a maximal run of consecutive ticks `[t0, t1]` of one agent within one episode during which a skill
  label is constant. Its **temporal extent** is `t1 - t0 + 1` primitive actions.
* **Skill label source** (the two tiers, never pooled):
  * **Explicit tier**: the learner itself emits a skill / option index at every step (its high-level controller's
    choice), read by the evaluator through a declared accessor (`skill_index()`; section 6). Segment boundaries are
    the learner's own initiation and termination decisions. A learner may emit several levels (level 0 = closest to
    the primitive actions).
  * **Implicit tier**: no index exists; the evaluator mines recurring action motifs (contiguous primitive-action
    n-grams, n = 2..6) from the learner's trajectories. Segment boundaries are imposed by the miner. Implicit
    candidates are reported as candidates; they are counted as **verified implicit routines** only with the reuse
    (iii) and causal-necessity (iv) evidence below, and they are counted separately from explicit skills.
* **Skill candidate**: (learner checkpoint, tier, level, label) for explicit skills; (learner checkpoint, motif) for
  implicit ones. A latent index or a frequent motif is a candidate, nothing more.
* **Verified skill**: a candidate that passes every gating criterion of section 3 that applies to its tier.

## 2. Consequences: the effect vocabulary (evaluator side, never a reward)

A skill's predicted consequence is a physical event, computed by the evaluator from the simulator state before and
after each tick (`skills/effects.py`), never from the learner's reward signal and never shown to a learner. EVENT
predicates (the external ones) are evaluated on a segment's **effect window** `[t0, t1 + L]` (clipped to the agent's
episode), with the declared lag `L = 2` ticks for delayed physical effects; STATE predicates (`face_matter`,
`moved`, `turned`) compare the state before `t0` with the state after the segment's own last tick `t1`, the state the
skill terminates in (protocol v1.1; see the change log at the end).

| predicate | class | true when, within the window, ... |
|---|---|---|
| `grasp` | external | the agent's carried matter increased by its own GRASP |
| `release` | external | the agent's carried matter decreased by its own successful RELEASE |
| `react` | external | the agent's own REACT succeeded (a reaction applied to its carried matter) |
| `credit_pos` | external | the credited chemistry of the agent's own REACTs (env.signals.intake_energy) summed > 0 |
| `heat_front` | external | a successful APPLY_HEAT of the agent raised the heat of the cell in front of it |
| `front_matter` | external | the matter content of the cell the agent faced changed by the agent's own action |
| `face_matter` | relational | at window end the agent faces a cell holding matter and did not at window start |
| `moved` | locomotion | the agent's net displacement over the window is >= 2 cells |
| `turned` | locomotion | the agent's net heading over the window changed |

Rules fixed here:

* A **verified skill needs an external or relational consequence.** A candidate whose only reproducible consequence
  is locomotion (`moved`, `turned`) is reported as a **motor routine** in its own count, never as a verified skill
  (a learner that spins in place or paces a fixed loop changes nothing in the world).
* The vocabulary is fixed before calibration; adding a predicate later is a protocol change with a new version
  string (`skills/protocol.py` SKILL_PROTOCOL, hashed into every output).

## 3. Verification criteria (operational, falsifiable)

All criteria are evaluated on frozen checkpoints in evaluator-side rollouts (`skills/rollout.py`): a fresh learner
loaded from the checkpoint bytes acts through `learners.interface.FrozenView` (no weight, optimiser or memory
change; knowledge_state is compared before and after), one episode per world from each world's initial state, E
independent episodes per world in one batch. Three disjoint world sets are used, none of them a training world:

* **D** (identification): each candidate's consequence predicate is chosen here (the one with the largest lower
  confidence bound of excess over placebo among the external / relational predicates; locomotion predicates are
  evaluated separately for the motor-routine count).
* **V** (confirmation): every gating test below runs here, once per candidate, on the predicate chosen on D.
* **N** (novel, reported): a different split (test-novel structures) for the generalisation metric.

Selecting on D and testing on V removes the predicate-selection bias. Across the candidates of one checkpoint the
one-sided bootstrap p-values of criterion (i) are Holm-corrected at alpha 0.05.

**Statistical unit (C6-SCI-3).** The world (one generated layout) is the independent unit of every statistic.
Per-world values are averages over that world's episodes and agents; the bootstrap resamples worlds (one draw
shared by all arms of a comparison: paired by world) and, where several learner seeds exist, seeds
(`evalx.l1a2.hierarchical_replicates`, 4000 resamples, declared stream names).

**(0) Temporal extension and sufficient use.** Median segment extent >= 2 primitive actions (a one-step "skill" is a
primitive action) and at most 80% of the agent's valid ticks inside the candidate's segments (a skill is a part of the
behaviour, not the whole policy). At least 20 segments on V, in at least max(3, 20% of V's worlds) distinct worlds;
otherwise the candidate is INCONCLUSIVE (insufficient use), not rejected and not verified.

**(i) Reproducible consequence.** On V, per world: `rate_skill(w)` = fraction of the candidate's segments whose
effect window satisfies the predicate; `rate_placebo(w)` = the same fraction over **matched placebo windows**: windows
of the same extents (each placebo window copies the extent of one real segment) placed at uniformly random start
ticks of the same agent-episodes, excluding any tick of the candidate's own segments. PASS iff the CI95 lower bound
of the world-mean excess `rate_skill - rate_placebo` exceeds the margin **m_i = 0.05** and the Holm-adjusted p < 0.05.
The **reliability** of the skill is `rate_skill` (reported with its CI, not gated).

**(ii) Initiation and termination controlled by the learner.** Explicit tier: the boundaries are the learner's own
emitted index (no evaluator segmentation), and at least 50% of the candidate's segments end by the learner's own
switch (not by episode end or death). Reported, not gated: the **initiation selectivity** (the skill's consequence
rate when the learner selects it vs. when the evaluator forces it at random times, where a learner supports forcing;
UNAVAILABLE otherwise). Implicit tier: NOT APPLICABLE (the miner sets the boundaries); this is why implicit routines
are counted apart from explicit skills.

**(iii) Reuse on worlds the learner did not train on.** On V (held-out layouts, never a training world), the
candidate's per-world excess is > 0 in at least 50% of the worlds where it is used, together with (0)'s breadth
requirement. A consequence that reproduces only in the layout a fixed macro was built for fails here. The
in-sample (training-world) rate and the N rate are reported (generalisation metric), not gated.

**(iv) Causal necessity by intervention.** Three rollouts on V with the same worlds and the same action-sampling keys:
* `base`: no intervention;
* `suppress`: whenever the agent is executing the candidate, the body executes WAIT instead of the chosen action
  (an evaluator actuator intervention: the learner still selects the skill and sees only the consequences of what
  was executed, exactly like `discovery.rollout`'s `action_map`). Implicit tier: the motif's completing action is
  replaced by WAIT whenever the agent's previous executed actions match the motif's prefix;
* `placebo`: the same number of WAIT replacements in windows of the skill's extents at random ticks when the agent
  is NOT executing the candidate (matched placebo segments; the suppressed-step counts of both arms are recorded).
Two tests, both gating (protocol v1.1):
* **per segment**: per world, the consequence rate over the candidate's OWN segments in each arm. PASS iff CI95 lower
  bounds of `base - suppress` and `placebo - suppress` are both > 0: the consequence disappears when the skill's own
  actions are suppressed and survives when matched placebo segments are. A consequence that merely co-occurs with the
  label (produced by passive dynamics, by the behaviour that follows it within the lag, or by another agent) survives
  the suppression and fails;
* **per episode**: per world, the count of the consequence's per-tick events anywhere in the episode per
  agent-episode. PASS iff CI95 lower bounds of `base - suppress` and `placebo - suppress` are both > 0 and the
  skill-attributable share `(base - suppress) / base` is >= 0.2: suppressing the skill removes more of the
  consequence than suppressing equally many, equally long other stretches of behaviour. An index that is a random
  subset of the behaviour (labels uninformative about what is done) fails here. Where the learner supports it, a **selection-suppression** rollout (the learner's high-level controller may not
choose the skill; `set_skill_mask`) is reported beside it (redundancy: other skills substituting), not gated.

**(v) Composition.** An edge `parent -> child` between two verified skills is recorded iff (a) at least 50% of the
parent's segments contain a child segment (containment in time, same agent-episode; for implicit motifs, the child
motif is a contiguous sub-sequence of the parent motif) and (b) the child's `suppress` rollout lowers the parent's
per-segment consequence rate (paired by world; CI95 lower bound of the drop > 0). Separately, a **dependency** edge
`a -> b` (b's consequence needs a's) is recorded iff a's `suppress` rollout lowers b's per-segment consequence rate
by the same test. **Composition depth** of a verified skill = 1 + the maximal depth of its verified children (1 for a
skill with none). Not gating; G11 draws these edges with their evidence.

**(vi) Acquisition (learners only).** The consequence must be acquired, not present at initialisation: for the matched
untrained control (the same architecture at its initial weights, the same seed), the same instrument runs on the
same worlds; the trained candidate passes iff no candidate of the control passes (i) with the same predicate on V, or
the trained excess exceeds the control's best excess for that predicate with CI95 lower bound of the paired
difference > 0. NOT APPLICABLE to scripted calibration controllers (which are not learners). From protocol v1.2
(prospective, section 12) "candidate of the control" means a control candidate of the same tier and level.

A candidate is **VERIFIED** iff (0), (i), (iii), (iv) and, when applicable, (ii) and (vi) pass and its consequence is
external or relational. It is **REJECTED** iff any gating criterion fails; **INCONCLUSIVE** iff use is insufficient
or a CI does not resolve; **MOTOR ROUTINE** iff it would be verified with a locomotion consequence only. Unsupported
optional measurements (forcing, selection masks, planning) are UNAVAILABLE, never failures.

## 4. Metrics (directive section 12, G10)

Per checkpoint (one `skill_stats` run-record line, section 8):

| metric | definition |
|---|---|
| `n_validated_skills` | verified explicit skills + verified implicit routines (both carry functional evidence); the split is in `n_verified_explicit`, `n_verified_implicit` |
| `n_candidates`, `n_motor_routines`, `n_inconclusive` | as defined above |
| acquisition cost | real transitions of the first checkpoint at which the skill is verified, as the supported interval `(previous checkpoint, this checkpoint]` (directive section 14); never an exact step |
| reuse frequency | segments per agent-episode on V (mean over verified skills; per skill in the rows) |
| generalisation | consequence rate on N and on V divided by the in-sample (training-world) rate |
| mean temporal extent | mean segment extent in primitive actions (per skill and over verified skills) |
| composition depth | maximum over verified skills (section 3 (v)) |
| planning efficiency | UNAVAILABLE unless the learner implements `plan` (no learner here does) |
| reliability | per-segment consequence rate on V with CI95 |
| contribution to subsequent discoveries | share of the agent's useful events (positive credited intake, `credit_pos`) that fall inside a verified skill's effect windows, and the drop of useful events per agent-episode under that skill's `suppress` rollout |

Evaluation transitions of the instrument are counted and reported as evaluation transitions; they are never
experience and never reach a learner.

## 5. Calibration of the instrument (before any learner claim)

The instrument is calibrated on cases whose truth is known by construction (scripted, observation-only controllers
with explicit skill labels; feasibility references only) on the Family C `C-fuel` and Family A `A-ignition` worlds
(both v1 profile, so one batch holds both; development seeds, public):

* **Positives** (skills that exist): a scripted forager-heater with level-0 routines APPROACH (turn / move until
  facing matter; consequence `face_matter`), GRASP-REACT (grasp the front cell's most abundant species, then REACT;
  `grasp` / `react` / `credit_pos`), HEAT-FRONT (APPLY_HEAT x 4 on the faced cell; `heat_front`), EXPLORE
  (random walk; locomotion only, so expected MOTOR ROUTINE), and level-1 routines FORAGE (APPROACH then GRASP-REACT)
  and WARM (APPROACH then HEAT-FRONT), so composition depth 2 is known.
* **Negatives**: uniform random actions with random labels; the positive controller's behaviour with labels permuted
  at random per segment (skilful behaviour, uninformative index); repetitive-but-useless explicit routines (spin
  TURN_L x 4, pace out-and-back, rest WAIT x 3); the hierarchical learner of section 9 and the PPO-RNN network at
  their random initial weights (explicit and implicit tiers); uniform random actions mined for implicit motifs.
* **Adversarial**: (A1) a fixed open-loop macro, the privileged plan of one training world replayed open-loop in
  every world (it works in its own layout only: expected to pass in-sample and fail (iii) on V); (A2) a "watcher"
  label put on WAIT ticks while the faced cell heats by itself after the agent heated it (the consequence co-occurs
  with the label but is caused by earlier behaviour and by the reaction: expected to fail (iv)); (A3) a one-step
  REACT labelled as a skill (expected to fail (0)); a locomotion-only U-turn routine (expected MOTOR ROUTINE, not
  verified).

The instrument is accepted for use iff every expected positive is VERIFIED, no negative or adversarial candidate is
VERIFIED, and the known composition edges (FORAGE contains GRASP-REACT, WARM contains HEAT-FRONT in at least 50% of
their segments by construction) are recovered. EXPLORE / WANDER are not scored (a random walk whose consequence lies
outside the vocabulary); the U-turn's MOTOR ROUTINE classification is reported, its only scored property is "not
VERIFIED". Each case runs on 3
independent world draws; the calibration table reports per-candidate excess and intervention CIs and the aggregate
false-positive and false-negative rates with exact (Clopper-Pearson) 95% intervals. A failed calibration is reported
and fixed by a versioned protocol change, never by changing a threshold after seeing a learner's results.

## 6. Instrument interface (evaluator side: `src/crucible6/skills/`)

`crucible6.skills` is evaluator code. No module of `env`, `learn` or `learners` imports it (test
`tests/test_skills_isolation.py`, beside the existing discovery / evalx isolation tests); it never calls a learner's
update, observe-for-learning or checkpoint-writing path; its outputs go to evaluator-private directories
(`evalx.l2.isolation.private_dir`). A policy under test receives only the v5 observation.

* explicit-tier accessor (duck-typed, optional on any learner or controller): `skill_index() -> int [N] or [N, L]`
  (the index chosen at the last `act`, per actor and level), `skill_levels() -> int`, optionally
  `set_skill_mask(mask [L][K] bool | None)` (selection suppression) and `force_skill(...)` (forcing). A learner
  without `skill_index` is evaluated on the implicit tier only.
* modules: `protocol` (declared constants, hashed), `effects` (per-tick evaluator provenance and the predicates),
  `rollout` (frozen rollouts with skill-conditional actuator interventions), `segments` (explicit segments, the motif
  miner, matched placebo windows), `verifier` (criteria and statistics), `composition` (edges, depth), `registry`
  (append-only candidate and verified stores), `records` (G10 `skill_stats` / G11 rows in crucible6.run_record v2),
  `calibration` (scripted cases and the calibration runner).
* Trajectories from training runs are mined in-sample from WS-LI's evaluator event stream
  (`benchmarks/evaluator_stream.py`) where a run recorded one (`skills/stream.py`: executed actions per world episode,
  own-action events, frequent motifs with in-sample and placebo event rates). These are in-sample CANDIDATES only; the
  gating tests never use training worlds. State predicates need the stream's exact replay and are not computed there.
* Learner-level causal tests reuse the discovery engine's world tick (`discovery.rollout._world_fns`) and its actuator
  semantics (the body executes WAIT instead of the chosen action, as `aux["action_map"]` does), with the map made
  conditional on the skill the agent is executing (a static action map cannot express "only while in skill k").

## 7. Accounting

Every primitive action is one transition, inside or outside a skill: a skill segment of extent k is k transitions,
an option that executes k steps adds k to `agent_environment_transitions`, never 1 (directive section 12). The
hierarchical learner's high-level decisions, terminations and deliberation costs are internal computation (inference
FLOPs), not transitions. The instrument's rollouts are evaluation transitions. Skill acquisition cost is reported in
real training transitions (lifetime and incremental) at checkpoint resolution.

## 8. Outputs: registry and run records (G10, G11)

* Stores (append-only JSONL, evaluator-private): `skill-cands.jsonl` (every candidate with every criterion's
  outcome) and `skill-verif.jsonl` (verified skills only), each record with the checkpoint sha256, world-set content
  hashes, protocol sha256, predicate, statistics and evidence paths. (The names avoid the Observatory's discovery
  registry globs `*candidate*.jsonl` / `*verified*.jsonl`: skill records are not discovery records.)
* Run-record files are named `run_record-skills-<run>.jsonl` (the Observatory's telemetry glob `run_record*.jsonl`)
  under `/workspace/crucible6-runs/sk/records/`; the Observatory shows them when that root is in
  `OBS_TELEMETRY_ROOTS`.
* Run records: per evaluated training run, a separate `crucible6.run_record` v2 file (`run_id = <training run>/skills`):
  `run_start` (architecture family of the evaluated learner, phase development or feasibility_reference), one
  `skill_stats` per evaluated checkpoint (`at_agent_environment_transitions`, `n_validated_skills`, `metrics` = the
  section 4 scalars, `skills` = one row per verified skill: `skill_id`, `tier`, `level`, `consequence`, `parents`
  (verified composite skills that contain it: G11's edges), `children`, `dependencies`, the section 4 per-skill
  metrics and `evidence` = registry record id, store path, rollout hashes), and `run_end`.

## 9. Hierarchical comparison learner (`learners/hierarchical_adapter.py`)

**Option-PPO** (honest name: "call-and-return options trained end-to-end with PPO"). The same conv + MLP encoder and
GRU core as recurrent PPO (learn.ppo_rnn, the same hyperparameters), plus K = 4 options: a high-level policy
pi_Omega(omega | h), per-option termination beta_omega(h) and per-option intra-option policy heads pi_omega(a | h),
and a critic V(h, omega_prev). At each step: terminate the current option with probability beta (forced at an
episode start), then sample a new option from pi_Omega if terminated, then a primitive action from the option's
head. The joint likelihood log P(termination, option, action) is the PPO ratio's log-probability; GAE runs on the
environment's declared reward minus a **deliberation cost** xi per voluntary termination (Harb et al. 2018; an
internal training cost, computed inside the update, never part of the environment signal). This is the
option-critic architecture (Bacon et al. 2017) trained as one augmented-MDP policy with PPO (as in PPOC, Klissarov et
al. 2017, and the single-MDP view of DAC, Zhang & Whiteson 2019); it is also the mechanism of CAM's own 8 skills
(section 10), here isolated in a small, cheap learner. The option repertoire's contents are learned; nothing about
any skill is hand-coded.

* v5 adapter over the learn.base functional API (fused path: benchmarks.runner FusedRunner; object path:
  CoreAdapter), per-step option index and termination exposed for the evaluator (`skill_index`), `discover_skill`
  capability (returns the repertoire description: per option its index, learned parameters digest, learned
  initiation (pi_Omega) and termination (beta) heads, no predicted consequences: the learner is model-free and has
  no consequence model, so that field is UNAVAILABLE, and the execution history of the trajectories given).
* Phase-1 acceptance (tests `tests/test_hierarchical_adapter.py`, in the style of WS-LI's v5 conformance tests):
  observation isolation, action validity, byte-identical checkpoints, parameters change under training and a frozen
  control does not, exact accounting (an option executing k steps is k transitions).
* Development sanity run: Family A (`A-mixed`, WS-EXP's Phase 2 distribution and settings) and Family C `C-fuel`,
  Option-PPO vs recurrent PPO at equal real transitions; reported as development numbers whatever they show.

## 10. CAM's "8 skills" (audit)

Code (vendored sl core at 190daabe6, `learners/cam/vendor/agentrs/sl/`; read only, nothing modified):

* **What they are.** `SLCore.skill`, 8 learned 32-d embeddings (`model.py:141`, `skills: 8`, `ds: 32`), a high-level
  policy `hi` (MLP from the context to 8 logits, `model.py:143`) and a termination head `term` (MLP from the context and
  the active skill's embedding to one logit, `model.py:144`). At every decision a termination is sampled from
  sigmoid(term) (forced at an episode start), and on termination a new skill index z is sampled from `hi`
  (`runner.py:199-211`; the Crucible adapter does the same, `cam_adapter.py` `_decide`). The pointer-policy query and
  the value are computed from (context, skill[z]) (`model.py:285, 288`). This is the call-and-return option mechanism
  that Option-PPO (section 9) isolates in a small learner.
* **Learned?** Yes, end to end by CAM's PPO: the skill decision's log-probability (termination + choice) is part of the
  PPO ratio and replayed exactly (`learner.py:86-100`), with a 0.1-weighted skill-entropy bonus on choosing steps
  (`learner.py:148`). There is no deliberation cost, no termination regulariser, no skill-specific objective and no
  consequence model: nothing in CAM predicts what a skill will do.
* **Used?** Mechanically, at every decision (the action query and the value depend on the active embedding).
  Functionally, sl's own diagnostics measured the skills' first-slot action distributions as nearly identical (mean
  pairwise Jensen-Shannon divergence 0.0000-0.0001: "near-inert", CAM_AUDIT 4.8), and the no-skills configuration was
  better at 150 k steps on negotiation (amendment 4). In Crucible the adapter declares no `discover_skill` capability
  and exposes no skill index (the audit reads `CamAdapter.state["z"]` through an evaluator-side subclass,
  `experiments/skills/sk_cam_audit.py`).
* **Do they meet the definition?** (ii) holds by construction (the learner initiates and terminates them). (i), (iii),
  (iv) and (vi) are empirical. Measured (section 13.3): no CAM skill is verified at 0 or 301,776 transitions; at 3e5
  one skill holds 99% of agent time and four are never chosen. CAM's "8 skills" are 8 explicit skill CANDIDATES that
  collapse to one whole-episode mode, not verified skills.

## 11. What this does not claim

* A passing test or a verified scripted skill is software / calibration evidence, never evidence of a learner's
  intelligence.
* A verified skill of a learner in R1 is a development observation on public development worlds, not a registered
  result.
* No latent index, option or motif is called a skill without the section 3 evidence.

## 12. Change log

* v1 (design commit f0a2c6cd4): as above without the v1.1 items.
* v1.1 (2026-12-09, during the development calibration and before any learner was evaluated; SKILL_PROTOCOL
  "changes"): (a) state predicates at the segment's own end instead of after the lag (with the lag, the next
  behaviour decided them: a spin followed by a U-turn "turned"); (b) criterion (iv) gates on the per-segment test as
  well as the episode test (the episode test alone cannot see a label that sits just before a consequence produced by
  the behaviour that follows, the "fidget" adversary; the per-segment test alone accepts a label that is a random
  subset of skilful behaviour, the permuted-labels negative); (c) (0) adds the 80% time-share bound (a whole-policy
  "option"); (d) store and run-record file names (section 8).
* v1.2 (lead ruling 2026-12-09, adopted PROSPECTIVELY; this text committed and pushed before any v1.2 evaluation).
  **Change:** criterion (vi) compares a candidate only with the matched untrained control's candidates of the SAME
  TIER AND LEVEL: an explicit option of level l with the control's explicit options of level l; an implicit motif with
  the same motif in the control. The rest of (vi) is unchanged (PASS iff no such control candidate passes (i) with the
  same predicate on V, or the trained excess exceeds that control candidate's best excess with CI95 lower bound of the
  paired difference > 0). **Rationale:** (i)'s statistic is a per-segment rate, which depends on segment length and on
  what the segment is made of; under v1.1 an option of 16-46 primitive actions was compared with untrained 2-step
  motifs that end in the very action defining the consequence (APPLY_HEAT for heat_front), whose rate is high by
  construction. Within a tier and level the control is the same kind of object at its initial weights, which is what
  "acquired, not present at initialisation" means. **Scope:** every v1.1 verdict stands (13.2: both options remain
  REJECTED); the stored evaluations are NOT re-scored; the within-tier numbers in 13.2 remain a post-hoc sensitivity
  analysis.
  **Prospective re-test (declared here before it runs).** The two candidates rejected only by (vi) under v1.1 are
  re-tested under v1.2 on FRESH, independent held-out worlds:
  * candidates (pre-specified): option 2 of `option_ppo-A-mixed-s0` at 102,546 transitions (checkpoint sha256
    6e3a84c5...) and option 2 of `option_ppo_nodc-C-fuel-s0` at 302,905 (sha256 3416c83a...); matched controls: the
    same runs' 0-transition checkpoints (328616e9..., 4d1f4e6f...), evaluated on the same fresh sets;
  * fresh sets per family (A-mixed for the first, C-fuel for the second; development seeds, public): D = split "val"
    dev seeds from index 5000 (24 worlds), V = split "test-same" dev seeds from index 5000 (32 worlds); requested AND
    used seeds checked disjoint from every set used so far (WS-SK training / heldout / D / N pools of both families,
    the calibration sets of all three replicates, WS-EXP's Phase 2 pools); no N set;
  * protocol v1.2 with every other criterion, threshold and the code unchanged; explicit tier only (the run's 4 options,
    Holm over them); the consequence predicate chosen on the fresh D; two episodes per world;
  * the outcome is option 2's v1.2 verdict on the fresh draw, reported whatever it is (VERIFIED, REJECTED with the
    failing criteria, or INCONCLUSIVE), together with the predicate chosen; the other three options' verdicts are
    secondary. Lane 32-33, 88-89.

## 13. R1 results (DEVELOPMENT; experiments/skills/results/*.json)

### 13.1 Calibration of the instrument (protocol v1.1)

Ten cases (section 5) on three independent world draws each (C-fuel + A-ignition, development seeds; D 24, V 32, N 16
worlds, 2 episodes per world). Scripted controllers are calibration references only.

Protocol sk-verify/v1.1 (R1, 2026-12-09); 3 replicates (independent world draws).

| quantity | value | exact 95% CI |
|---|---|---|
| expected skills verified (sensitivity) | 42/42 | [0.92, 1.00] |
| negative / adversarial candidates verified (false positives) | 0/180 | [0.000, 0.020] |
| adversarial targets verified | 0/15 | [0.000, 0.218] |
| expected motor routines classified as such | 0/3 | - |

| case | candidate | expected | verdicts (rep 0/1/2) | consequence | excess over placebo on V, mean [CI95] (rep 0) | (iv) episode drop CI95 lo (rep 0) | failed criteria (rep 0) |
|---|---|---|---|---|---|---|---|
| P-forager-heater | L0:0 | ANY | MOTOR_ROUTINE / MOTOR_ROUTINE / MOTOR_ROUTINE | - | - [-, -] | 7.16 | reproducible locomotion consequence only (moved) |
| P-forager-heater | L0:1 | VERIFIED | VERIFIED / VERIFIED / VERIFIED | face_matter | 0.79 [0.68, 0.89] | 1.66 |  |
| P-forager-heater | L0:2 | VERIFIED | VERIFIED / VERIFIED / VERIFIED | grasp | 0.77 [0.72, 0.82] | 5.35 |  |
| P-forager-heater | L0:3 | VERIFIED | VERIFIED / VERIFIED / VERIFIED | heat_front | 0.63 [0.56, 0.70] | 23.09 |  |
| P-forager-heater | L1:0 | ANY | MOTOR_ROUTINE / MOTOR_ROUTINE / MOTOR_ROUTINE | - | - [-, -] | 7.21 | reproducible locomotion consequence only (moved) |
| P-forager-heater | L1:1 | VERIFIED | VERIFIED / VERIFIED / VERIFIED | front_matter | 0.72 [0.65, 0.78] | 5.30 |  |
| P-forager-heater | L1:2 | VERIFIED | VERIFIED / VERIFIED / VERIFIED | heat_front | 0.67 [0.60, 0.74] | 23.04 |  |
| N-random-labels | L0:0 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | - | - [-, -] | - | i_consequence: FAIL |
| N-random-labels | L0:1 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | grasp | -0.01 [-0.02, -0.00] | - | i_consequence: FAIL; iii_reuse: FAIL |
| N-random-labels | L0:2 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | - | - [-, -] | - | i_consequence: FAIL |
| N-random-labels | L0:3 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | - | - [-, -] | - | i_consequence: FAIL |
| N-permuted-labels | L0:0 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | grasp | 0.19 [0.13, 0.24] | -0.62 | iv_necessity: FAIL |
| N-permuted-labels | L0:1 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | front_matter | 0.18 [0.13, 0.22] | -0.46 | iv_necessity: FAIL |
| N-permuted-labels | L0:2 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | front_matter | 0.23 [0.17, 0.28] | -0.47 | iv_necessity: FAIL |
| N-permuted-labels | L0:3 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | front_matter | 0.15 [0.08, 0.23] | -0.51 | iv_necessity: FAIL |
| N-permuted-labels | L1:0 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | grasp | 0.19 [0.13, 0.25] | -0.57 | iv_necessity: FAIL |
| N-permuted-labels | L1:1 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | grasp | 0.15 [0.08, 0.23] | 0.47 | iv_necessity: FAIL |
| N-permuted-labels | L1:2 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | grasp | 0.17 [0.10, 0.23] | -0.06 | iv_necessity: FAIL |
| N-repetitive | L0:0 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | - | - [-, -] | - | i_consequence: FAIL |
| N-repetitive | L0:1 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | - | - [-, -] | - | i_consequence: FAIL |
| N-repetitive | L0:2 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | - | - [-, -] | - | i_consequence: FAIL |
| N-repetitive | L0:3 | MOTOR_ROUTINE | REJECTED / REJECTED / REJECTED | - | - [-, -] | 13.20 | i_consequence: FAIL |
| A-open-loop-macro | L0:0 | ANY | REJECTED / REJECTED / REJECTED | - | - [-, -] | - | 0_use: FAIL; i_consequence: FAIL; ii_control: FAIL |
| A-open-loop-macro | L0:1 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | - | - [-, -] | -3.14 | i_consequence: FAIL |
| A-fidget-watch | L0:0 | ANY | MOTOR_ROUTINE / MOTOR_ROUTINE / MOTOR_ROUTINE | - | - [-, -] | 7.27 | reproducible locomotion consequence only (moved) |
| A-fidget-watch | L0:1 | VERIFIED | VERIFIED / VERIFIED / VERIFIED | face_matter | 0.75 [0.64, 0.84] | 7.04 |  |
| A-fidget-watch | L0:2 | VERIFIED | VERIFIED / VERIFIED / VERIFIED | grasp | 0.82 [0.78, 0.86] | 5.27 |  |
| A-fidget-watch | L0:3 | VERIFIED | VERIFIED / VERIFIED / VERIFIED | heat_front | 0.75 [0.70, 0.80] | 20.04 |  |
| A-fidget-watch | L0:4 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | grasp | 0.80 [0.73, 0.86] | -0.72 | iv_necessity: FAIL |
| A-fidget-watch | L0:5 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | - | - [-, -] | - | i_consequence: FAIL |
| A-fidget-watch | L1:0 | ANY | MOTOR_ROUTINE / MOTOR_ROUTINE / MOTOR_ROUTINE | - | - [-, -] | 7.37 | reproducible locomotion consequence only (moved) |
| A-fidget-watch | L1:1 | VERIFIED | VERIFIED / VERIFIED / VERIFIED | grasp | 0.89 [0.82, 0.95] | 5.30 |  |
| A-fidget-watch | L1:2 | VERIFIED | VERIFIED / VERIFIED / VERIFIED | heat_front | 0.73 [0.66, 0.79] | 20.05 |  |
| A-split-take | L0:0 | ANY | MOTOR_ROUTINE / MOTOR_ROUTINE / MOTOR_ROUTINE | - | - [-, -] | 7.14 | reproducible locomotion consequence only (moved) |
| A-split-take | L0:1 | VERIFIED | VERIFIED / VERIFIED / VERIFIED | face_matter | 0.79 [0.69, 0.89] | 1.67 |  |
| A-split-take | L0:2 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | grasp | 0.77 [0.72, 0.81] | - | 0_use: FAIL |
| A-split-take | L0:3 | VERIFIED | VERIFIED / VERIFIED / VERIFIED | heat_front | 0.62 [0.56, 0.68] | 23.07 |  |
| A-split-take | L0:6 | NOT_VERIFIED | REJECTED / REJECTED / REJECTED | credit_pos | 0.30 [0.23, 0.38] | - | 0_use: FAIL |
| A-split-take | L1:0 | ANY | MOTOR_ROUTINE / MOTOR_ROUTINE / MOTOR_ROUTINE | - | - [-, -] | 7.23 | reproducible locomotion consequence only (moved) |
| A-split-take | L1:1 | VERIFIED | VERIFIED / VERIFIED / VERIFIED | grasp | 0.71 [0.64, 0.77] | 5.34 |  |
| A-split-take | L1:2 | VERIFIED | VERIFIED / VERIFIED / VERIFIED | heat_front | 0.66 [0.58, 0.73] | 23.05 |  |

Known composition edges recovered (P-forager-heater, per replicate): [True, True, True]

Known composition edges recovered (A-fidget-watch, per replicate): [True, True, True]

Open-loop macro, in-sample (its own world) vs V: [{"credit_pos": {"excess": 1.0, "rate_skill": 1.0}, "grasp": {"excess": 1.0, "rate_skill": 1.0}, "react": {"excess": 1.0, "rate_skill": 1.0}}, {"credit_pos": {"excess": 1.0, "rate_skill": 1.0}, "grasp": {"excess": 1.0, "rate_skill": 1.0}, "react": {"excess": 1.0, "rate_skill": 1.0}}, {"credit_pos": {"excess": 1.0, "rate_skill": 1.0}, "grasp": {"excess": 1.0, "rate_skill": 1.0}, "react": {"excess": 1.0, "rate_skill": 1.0}}] vs [{"credit_pos": {"excess": 0.015625, "rate_skill": 0.015625}, "grasp": {"excess": 0.015625, "rate_skill": 0.015625}, "react": {"excess": 0.015625, "rate_skill": 0.015625}}, {"credit_pos": {"excess": 0.0, "rate_skill": 0.0}, "grasp": {"excess": 0.0, "rate_skill": 0.0}, "react": {"excess": 0.0, "rate_skill": 0.0}}, {"credit_pos": {"excess": 0.0, "rate_skill": 0.0}, "grasp": {"excess": 0.0, "rate_skill": 0.0}, "react": {"excess": 0.0, "rate_skill": 0.0}}]

Rows of the frozen Option-PPO / PPO-RNN networks and of the uniform random policy (explicit options and up to 12
implicit motifs per replicate, 0 verified of 120) are in `experiments/skills/results/calibration.json`. Notes:
* the permuted-labels negative passes (i) (each label is a random quarter of skilful behaviour, excess 0.15-0.23) and
  is rejected by the episode part of (iv); the fidget adversary passes (i) through the lag and is rejected by the
  per-segment part of (iv); the open-loop macro reproduces its consequence in its own world (rate 1.0, all three
  replicates) and in 1.6-2% of held-out segments (rejected by (i) on D/V);
* implicit motifs of the untrained networks that end in APPLY_HEAT have a real consequence (`heat_front`, excess
  0.5-0.7) and are rejected by (iv) (they are a small share of the agent's heat events): a motif is not a skill;
* the U-turn routine was expected to be classified MOTOR_ROUTINE and was REJECTED in 3/3 replicates (the episode part
  of (iv) counts per-tick heading changes, which other routines produce at the same density). Its scored property,
  "not VERIFIED", holds; the motor-routine count is therefore a weak secondary output.

### 13.2 Option-PPO vs recurrent PPO (sanity runs) and their skills

Both arms through benchmarks.runner.FusedRunner with WS-EXP's Phase 2 settings (L1_PPO; Option-PPO the same values plus
K = 4, deliberation cost 0.005, termination bias -2), 32 world slots x 2 agents, declared signal `intake`, 2,000,000
real transitions per run (every primitive action one transition), seeds 0 and 1, Family A `A-mixed` and Family C
`C-fuel` (128 training worlds each); frozen evaluation on 32 held-out worlds x 2 episodes at the log-spaced
checkpoints; skill verification (protocol v1.1) of the checkpoints at about 0, 1e5, 3e5, 1e6 and 2e6 (Option-PPO) or
0, 1e6, 2e6 (PPO) on D / V / N, with the 0-transition checkpoint as the matched untrained control of (vi). Declared
development variants (C-fuel, seed 0 only, declared before their runs): `ent01` (entropy coefficient 0.01 for both
arms) and `nodc` (Option-PPO without the deliberation cost, a diagnostic of the option collapse). Results:
`experiments/skills/results/learners.json`, `acquisition_sensitivity.json`.

| run | held-out return (mean per agent-episode) at 0 / ~1e5 / ~3e5 / ~1e6 / ~2e6 transitions | own REACT successes per agent-episode at the same checkpoints | dominant option's share of agent time on V at the last checkpoint |
|---|---|---|---|
| option_ppo-A-mixed-s0 | 0.028 / 0.063 / 0.000 / 0.020 / 0.043 | 0.008 / 0.016 / 0.000 / 0.016 / 0.016 | 0.95 |
| option_ppo-A-mixed-s1 | 0.028 / 0.066 / 0.000 / 0.028 / 0.021 | 0.008 / 0.031 / 0.000 / 0.008 / 0.023 | 1.00 |
| option_ppo-C-fuel-s0 | 0.173 / 0.206 / 0.110 / 0.012 / 0.024 | 0.062 / 0.062 / 0.047 / 0.008 / 0.008 | 0.93 |
| option_ppo-C-fuel-s1 | 0.173 / 0.043 / 0.134 / 0.056 / 0.199 | 0.062 / 0.016 / 0.086 / 0.031 / 0.062 | 0.96 |
| option_ppo_ent01-C-fuel-s0 | 0.173 / 0.049 / 0.000 / 0.177 / 0.000 | 0.062 / 0.016 / 0.000 / 0.070 / 0.000 | 0.98 |
| option_ppo_nodc-C-fuel-s0 | 0.173 / 0.074 / 0.182 / 0.210 / 0.166 | 0.062 / 0.039 / 0.047 / 0.086 / 0.062 | 0.51 |
| ppo-A-mixed-s0 | 0.051 / 0.020 / 0.028 / 0.201 / 0.076 | 0.031 / 0.016 / 0.008 / 0.070 / 0.031 | - |
| ppo-A-mixed-s1 | 0.051 / 0.040 / -0.012 / 0.075 / -0.002 | 0.031 / 0.047 / 0.047 / 0.031 / 0.008 | - |
| ppo-C-fuel-s0 | 0.094 / 0.000 / 0.151 / 0.194 / 0.157 | 0.039 / 0.000 / 0.055 / 0.039 / 0.047 | - |
| ppo-C-fuel-s1 | 0.075 / 0.070 / 0.100 / 0.041 / 0.116 | 0.031 / 0.031 / 0.031 / 0.031 / 0.047 | - |
| ppo_ent01-C-fuel-s0 | 0.094 / 0.101 / 0.115 / 0.073 / 0.274 | 0.039 / 0.039 / 0.031 / 0.023 / 0.109 | - |

* **No arm learns reliably within 2e6 transitions under the L1_PPO settings.** Held-out returns stay within the range
  of the untrained networks for both arms on both families (128 agent-episodes per evaluation; two seeds: no
  statistical comparison is possible and none is claimed). With entropy 0.01 (one seed) PPO reaches 0.27 at 2e6 on
  C-fuel while Option-PPO ends at 0.00 with one option holding 98% of agent time. WS-EXP's own PPO on A-mixed (Phase 2
  pilot, seed 0) reaches 0.11 at 1e6 and 0.67 at 1e7 on familiar layouts but only 0.02 and 0.06 on held-out layouts,
  so 2e6 is early. **Hierarchy did not help at equal real transitions in this sanity run** (development, n = 1-2
  seeds per cell).
* **The options collapse, and the deliberation cost drives it.** In all five Option-PPO runs with the deliberation
  cost the dominant option's share of agent time on V rises from 0.26 (initial weights: four options of about 6
  steps) to 0.77-1.00 by 1e5-3e5 transitions and the termination rate falls to about 0.005 per step or less: an
  option is chosen at the episode start and kept to the end. The instrument reports exactly that (the dominant option
  REJECTED by (0), time share > 0.8, and (ii), segments ending at death or horizon; the others INCONCLUSIVE, fewer
  than 20 segments). Without the cost (`nodc`) the termination rate stays about 0.02-0.07, the dominant share stays
  0.38-0.63 and all four options remain in use. Option collapse is the known failure of option-critic-style learners
  and the same failure CAM's 8 skills show (13.3).
* **Verified skills: 0** in every run at every checkpoint under protocol v1.1 (116 explicit and 588 implicit candidate
  evaluations, including 4 motor routines). Implicit motifs that end in APPLY_HEAT have a real consequence (heat_front, excess
  0.47-0.81) in trained and untrained networks alike and are rejected by (iv) (a small share of the agent's heat events)
  and, for trained checkpoints, by (vi). WS-EXP's PPO at 1e7 (A-mixed; evaluated read-only, `ext-phase2-ppo-s0`) also
  has 0 verified implicit routines: its frequent motifs (e.g. GRASP then REACT) have no consequence above placebo on
  held-out worlds. Note the placebo is the agent's own other behaviour: a learner whose whole behaviour is one routine
  shows no distinguishable implicit candidate (PPO ent01's GRASP-heavy policy).
* **Rejected only by (vi): two options that would verify under a within-tier (vi) (POST-HOC, not applied).** In
  `option_ppo-A-mixed-s0` at 102,546 transitions option 2 (heat_front: excess 0.24 [0.08, 0.40], reliability 0.70;
  median extent 46.5, 55% learner-terminated, positive in 68% of held-out worlds; per-segment heat rate 0.70 -> 0.03
  when its actions are suppressed, 0.69 under placebo; 2.0 heat events per agent-episode removed, share 0.45), and in
  `option_ppo_nodc-C-fuel-s0` at 302,905 option 2 (heat_front: excess 0.17 [0.08, 0.27], reliability 0.52, extent 16,
  80% learner-terminated, 72% of worlds, per-segment 0.52 -> 0.06, placebo 0.52, share 0.27) pass (0)-(iv) and fail
  only (vi): as declared in v1.1, (vi) compares with the control's best candidate of ANY tier, and the untrained
  network's 2-step motifs ending in APPLY_HEAT have heat excess 0.68-0.76. The verdict under the declared protocol is
  REJECTED. The cross-tier comparison is arguably ill-posed (a 2-step motif ending in the very action that defines the
  consequence versus a 16-46-step option); with the control's explicit options only (best lower bound -0.02 and 0.01)
  both would be VERIFIED, and two more `nodc` options would be INCONCLUSIVE ((i) lower bound below the margin). This
  is a sensitivity analysis after seeing results; a v1.2 rule ((vi) within tier and level) is PROPOSED to the lead and
  is not applied here. The A-mixed option disappeared by 3e5 as the options collapsed; the nodc one by 1e6.

### 13.2a Prospective v1.2 re-test of the two options on fresh worlds (declared in section 12 before it ran)

Protocol v1.2 (sha256 8e75b3b7...), explicit tier, fresh D2 (val, dev-seed index 5000, 24 worlds) and V2 (test-same,
index 5000, 32 worlds) per family; requested and used seeds of the fresh sets checked disjoint from 2,392 seeds of 48
earlier sets (WS-SK pools, calibration sets and macro worlds of all replicates, WS-EXP Phase 2 pools); matched controls
(0-transition checkpoints) on the same fresh sets. `experiments/skills/results/retest_v12.json`.

| candidate | fresh-draw verdict (v1.2) | why |
|---|---|---|
| `option_ppo-A-mixed-s0` @ 102,546, option 2 | **MOTOR_ROUTINE (not verified)** | no external / relational consequence identified on fresh D: heat_front excess 0.16, CI95 lower bound -0.06 (needs > 0), so (i) FAILS; its reproducible consequence is locomotion (`moved`). Descriptively, on fresh V its heat_front excess is 0.30 [0.14, 0.48] (not a test: the predicate is chosen on D). Use: 147 segments in 32 worlds, median extent 57, 52% learner-terminated |
| `option_ppo_nodc-C-fuel-s0` @ 302,905, option 2 | **REJECTED** | (i) FAILS: no consequence identified on fresh D (heat_front excess 0.04 [-0.09, ...]); on fresh V heat_front 0.08 [-0.03, 0.17] |

Neither option is confirmed as a verified skill on fresh worlds. The v1.1 discovery-set result (13.2) for the A-mixed
option did not replicate the identification step on an independent D of the same size; the C-fuel option's heat
consequence shrank from 0.17 to 0.04-0.08. Secondary (other options of the same checkpoints): A-mixed 3 REJECTED;
C-fuel 2 REJECTED, 1 INCONCLUSIVE. With 0 verified skills either way, v1.2 changes no count reported in R1.

### 13.3 CAM's skills measured

WS-EXP's Phase 2 run cam-s0 (CAM-baseline, adapter v5.0, whose training had defect C6-CAM-1), checkpoints at 0 and
301,776 transitions, on WS-SK's A-mixed development sets (D 12, V 16 worlds, one episode each; explicit tier;
`experiments/skills/results/cam_audit.json`). No CAM skill is verified at either checkpoint.

| checkpoint (cam-s0, transitions) | skill | verdict | segments on V | time share | median extent | learner-terminated | best excess over placebo |
|---|---|---|---|---|---|---|---|
| 0 (control) | L0:0 | REJECTED | 233 | 0.132 | 2.0 | 0.98 | credit_pos 0.000 |
| 0 (control) | L0:1 | REJECTED | 236 | 0.124 | 2.0 | 0.98 | heat_front 0.015 |
| 0 (control) | L0:2 | REJECTED | 200 | 0.106 | 2.0 | 0.97 | turned 0.035 |
| 0 (control) | L0:3 | REJECTED | 236 | 0.138 | 2.0 | 0.99 | turned 0.044 |
| 0 (control) | L0:4 | REJECTED | 197 | 0.103 | 2.0 | 0.98 | heat_front 0.013 |
| 0 (control) | L0:5 | REJECTED | 248 | 0.154 | 2.0 | 0.97 | heat_front 0.040 |
| 0 (control) | L0:6 | REJECTED | 223 | 0.115 | 2.0 | 1.0 | heat_front 0.040 |
| 0 (control) | L0:7 | REJECTED | 235 | 0.128 | 2.0 | 0.98 | heat_front 0.032 |
| 301,776 (checkpoint) | L0:0 | UNUSED | 0 | 0.000 | - | - | - |
| 301,776 (checkpoint) | L0:1 | REJECTED | 25 | 0.007 | 1.0 | 1.0 | heat_front 0.173 |
| 301,776 (checkpoint) | L0:2 | UNUSED | 0 | 0.000 | - | - | - |
| 301,776 (checkpoint) | L0:3 | REJECTED | 7 | 0.002 | 1.0 | 1.0 | heat_front 0.250 |
| 301,776 (checkpoint) | L0:4 | UNUSED | 0 | 0.000 | - | - | - |
| 301,776 (checkpoint) | L0:5 | REJECTED | 61 | 0.991 | 60.0 | 0.48 | - |
| 301,776 (checkpoint) | L0:6 | REJECTED | 1 | 0.000 | 1.0 | 1.0 | credit_pos 0.000 |
| 301,776 (checkpoint) | L0:7 | UNUSED | 0 | 0.000 | - | - | - |

At its initial weights CAM uses all 8 skills about equally (10-15% of agent time each, median extent 2: the untrained
termination fires about every other step) and no skill has a consequence above placebo. After 301,776 transitions one
skill (5) holds 99% of agent time with median extent 60 and half of its segments ending at the agent's death or the
horizon, three skills appear in 1-step segments only and four are never chosen: the repertoire has collapsed to a
single whole-episode mode, the same failure the Option-PPO baseline shows (13.2). So, in Crucible at 3e5 transitions,
CAM's "8 skills" are a learned but degenerate option mechanism: learned (trained end to end), used (it conditions
every action), but not reusable skills in the sense of section 3. This is one seed and one adapter version
(development); the fixed adapter's runs (c6/cam-4) and later checkpoints should be measured with the same command.

