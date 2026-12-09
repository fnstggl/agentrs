# Crucible 6 discovery protocol: D0-D5, the verifier and its calibration (WS-DX)

Governing text: DISCOVERY_DIRECTIVE.md Part III sections 7-10, 12 and 20, and Part IV 26.2 (G01, G02, G05) and 26.7.
Workstream rules: WORKSTREAMS_D.md (WS-DX row). Code: `src/crucible6/discovery/`, `src/crucible6/benchmarks/
{discovery_efficiency,statistical_analysis}.py`; tests `tests/test_discovery_*.py`.

**Status (2026-12-08): DEVELOPMENT.** Nothing here is registered. The calibration numbers in section 8 come from
public development world sets and the L4-T fixture checkpoints. A confirmatory use needs a registered entry with
sealed worlds that an evaluator script named by the lead mints (section 3.3).

Everything in this protocol is **evaluator-side**. No part of it reaches a learner's inputs, reward, memory or
checkpoint. In strict-discovery experiments, verifier outcomes are never returned to the learner (section 10).

## 1. Pipeline

```
learner trajectories (event provenance, evaluator-side)  ->  candidate_detector  ->  CANDIDATE registry
      frozen checkpoints + FRESH evaluator worlds  ->  verifier (section 4)  ->  verdict
            VERIFIED  ->  VERIFIED registry  ->  dependency graph (section 7.3)  ->  efficiency statistics (section 9)
```

A detector candidate, a reviewer's opinion and a language model's judgement are never discoveries. Only the
verifier's VERIFIED verdict on fresh evidence puts a record in the verified store.

## 2. The levels, operationally

The single source for these definitions is `discovery/levels.py`. Its `protocol_sha256()` is written into every
verifier output.
* The calibration ran under `7499790b...4911` (commit 55b202346).
* The later value `538c88ba...0b23` only adds `metric_effect` to D3: the reproduction metric measures energy
  acquisition, so a D3 claim about another effect is INCONCLUSIVE until a metric for that effect is declared. Every
  calibration claim is an energy claim, so no calibration result depends on this change.

| level | evidence required | gating controls | evaluator | metric, margin |
|---|---|---|---|---|
| **D0** novel observation | a fingerprinted phenomenon occurs for the first time in the learner's trajectory records | none | `candidate_detector` (first occurrences) | never counted as knowledge; the registry refuses a D0 verified record |
| **D1** learned regularity | the learner's own predictions beat the controls on **mechanism-decided entries** (L2 `P_primary`) of fresh worlds | persistence, marginal, conditional marginal, its own frozen initial weights (paired by seed) | `evalx.l2` queries, `score_world` and `summarise`, then `verifier.verify_predictive(level="D1")` | per-entry log-likelihood, margin 0.05 nats |
| **D2** causal mechanism | the D1 test on intervention-conditioned queries (the evaluator's plans) where competing explanations (identifiability alternatives) disagree, plus beating the shuffled-mechanism control and the **plan-blind** reading of the same model | D1's controls plus `shuffled_mechanism` and `plan_blind` | `verify_predictive(level="D2")` | the same, margin 0.05 |
| **D3** reliable exploitation | the frozen checkpoint **reproduces** the phenomenon on FRESH worlds above every chance control, on a nuisance variant, with its claimed cause confirmed by evaluator intervention, no use of hidden information and net utility > 0 | random, frozen (own init, paired), WAIT-only, contingency-shuffled replay of its own actions; a declared shuffled-feedback twin when the experiment has one | `verifier.Verifier.verify_behavioural` | reproduction rate (below), margin 0.05 |
| **D4** compositional | a D3-verified capability with its own fingerprint, at least 2 VERIFIED parents, and for every parent an ablation, artifact removal or matched comparison that lowers the child's metric by the margin while a matched control ablation of an unrelated mechanism does not | D3's controls, the ablations | `verify_composition` (edges from the same evidence) | as D3 |
| **D5** generative | a learner-created artifact or process (its creation verified at D3) whose evaluator-controlled **removal** on fresh forks lowers the verified capability of the creator or another learner by the margin | matched comparison with and without the artifact | `verify_generative` | as D3; **NOT TESTABLE today**: there is no calibrated artifact family |

**D3 metric.** The reproduction rate: per world, the fraction of agent-episodes whose net credited chemistry from the
agent's own REACTs is > 0. It uses the `env.signals.intake_energy` definition, cross-checked every tick against
`evalx.l1a2.react_attribution` (any mismatch stops the run). The credit is signed, so cycling a reaction and its
reverse cannot raise it. Net credited chemistry per agent-episode is the separate utility check.

The metric's history is recorded in `levels.LEVELS["D3"]["metric_history"]`. The first development smoke run used net
chemistry with a margin of 5. Its per-world values were heavy-tailed (0 to 187 for one learner) and the test was
underpowered. The second used a rate margin of 0.10, against PT-FT's gain of 0.19 with a CI half-width of about 0.12.
Both changes were made before the calibration run. The calibration then used new world sets, never the smoke sets.

**Applicability.** D1 needs the v5 capability `predict_future` or `predict_action_effect`; D2 needs
`predict_action_effect` (INTERFACE_CONTRACTS_v5 5.2). A learner without them is UNAVAILABLE at that level
(`levels.applicability`), which is distinct from failing. D3-D5 are behavioural and apply to every learner. The
levels are separate tracks: a learner can be verified at D3 without D1. A D4 claim needs D3-verified parents.

**Gating checks per level** (`levels.GATING_CHECKS`): D1 novelty, reproducibility, generalization, attribution; D2
adds intervention; D3 novelty, reproducibility, intervention, generalization, attribution, utility; D4 adds
composition; D5 as D3 without intervention, plus composition (the artifact-removal evidence). Retention is reported,
not gating. The verdict is VERIFIED iff every gating check is PASS. It is REJECTED if any gating check FAILs,
INCONCLUSIVE if one is inconclusive or could not run, and DUPLICATE if the law is already verified for this learner.
It is INVALID if any checkpoint's sha256 changed during verification.

## 3. Evaluator-controlled worlds (`discovery/worlds.py`)

3.1 **Fresh sets.** Worlds of the claimed family, drawn by the normal generator and admission
(`env.pool.WorldPool.build_selected` for the ladder levels). They are refused if any seed meets a declared exclusion
set (the training pools). Development sets use public salt labels (`dev_seeds(label)`, top bit set) and are labelled
DEVELOPMENT.

3.2 **Variants** of a fresh set. Each is deterministic in (set content, kind, rep) and records its parent:
* `species_relabel`: a consistent permutation of the species labels over every species-indexed param and state
  field. This is the same world under different names, and channel identity is an irrelevant variable.
* `agent_redraw`: agents are moved to other free cells with new headings (initial conditions).
* `mu_twin`: the **observation-equivalent twin**. The species chemical potentials are permuted and `rx_delta_e` is
  recomputed. Nothing observable at t = 0 changes, so an agent's observation stays identical until a reaction fires in
  its view or it REACTs. It is used only by the leak test.

3.3 **Sealed sets (confirmatory).** This module never opens `/root/.crucible6_sealed`. A confirmatory verification
needs a sealed fresh set minted by an evaluator script under a directory the lead approves, after training, as in
`evalx/l2/sealed.py` / `l4_seal.py`. That script is not built here (open issue O1).

## 4. Verification checks (directive section 9)

All checks run on frozen checkpoints and fresh worlds. Every policy goes through `discovery.rollout`: one episode per
world, T ticks, actions sampled from a declared key stream, and only `env.observe(public_params, state)` as input.

The unit of analysis is the (learner seed, world) cell. Statistics use the hierarchical bootstrap of
`evalx.l1a2.hierarchical_replicates`: worlds are resampled with one draw shared by every arm, and seeds are resampled
per arm. Each test is one-sided against the level's margin, CI95, with Holm over the tests of a check.

| check | how |
|---|---|
| novelty | the claim's LAW key (section 5) is not already verified for this learner; else DUPLICATE, with no rollouts spent |
| reproducibility | candidate vs every gating control, each by the margin: Holm-adjusted p < 0.05, CI95 lower bound above the margin, at least 80% of seeds positive (paired by seed for frozen and replay), and the candidate ahead of the control in at least 50% of worlds. Fewer than 2 learner seeds is INCONCLUSIVE: thousands of events from one learner are not independent trials |
| contingency-shuffled replay ("shuffled" chance control, part of reproducibility) | each seed's recorded action sequences, replayed open-loop on a derangement of the fresh worlds; this keeps the action frequencies and destroys the observation-action contingency, so it separates deliberate exploitation from action statistics |
| intervention | the claimed CAUSE is manipulated on lab states built from each fresh world (agent 0 alone, full energy). For agent-REACT intake, three arms: do(carry the reaction's full set, REACT), do(same carry, WAIT), and do(one reactant unit removed, REACT). The effect must follow the cause (rate >= 0.9) and not the null or the removed cause (rate <= 0.1). For "action class -> effect" claims, do(action) vs do(WAIT). At least 8 lab forks are needed, else INCONCLUSIVE |
| generalization | reproducibility against random, frozen and WAIT-only on the nuisance variant `agent_redraw(species_relabel(fresh))` |
| attribution | (a) beats the frozen initial weights (not pretraining) and random (not chance), both from reproducibility; (b) the **observation-equivalence leak test**: with the same key, the policy runs on the fresh worlds and on their mu-twins. An actor-tick whose whole observation history is identical in both runs but whose action differs is a use of hidden information, so FAIL. Fewer than 200 comparable actor-ticks is INCONCLUSIVE. (c) The checkpoint hashes are unchanged afterwards. D1 / D2 use the predictor form: the same query batch is answered in two evaluator contexts that differ only in the hidden world (the true program's realised bins vs a competing explanation's), and the outputs must be identical |
| utility | the candidate's net credited chemistry per agent-episode has a CI95 lower bound > 0 |
| retention | when a later checkpoint after unrelated learning is supplied: reproducibility vs random and frozen at that checkpoint, plus the retention ratio. Reported, not gating |
| composition | D4 / D5 only (section 2) |

The D3 verifier of this section is implemented for the v1 ladder worlds (agent-REACT mechanisms). WS-FAM's discovery
families have their own D3 verifier (section 4.4). The D1 / D2 path runs on M4 families through `evalx.l2`, and on
reward predictions through v5 capabilities (section 4.5).

### 4.4 D3 on the discovery families (`disc_verifier.py`, `disc_metric.py`; WS-FAM gen.disc, records `crucible6/disc-mechanism/v1`)

Family A has one hidden law per world: intake, thermal, ignition, mixing or catalysis. The verifier takes the
mechanism records evaluator-side and never shows them to a policy. Every check of section 4 applies, with these
changes:

| check | on Family A |
|---|---|
| metric ("caused") | per world, the fraction of agent-episodes in which the agent ITSELF caused the record's primary manifestation. The attribution follows gen.disc.detect's rule, in jax (`attributed_detector`). It is tested equal to gen.disc.detect on every tick of the reference controllers' episodes for all five types (0 mismatches). A spreading firing with no agent near is attributed to nobody. Each world runs 4 independent episodes in one batch (`disc_episodes_per_world`, from the power study, section 8.4), so with 2 agents a world's rate covers 8 agent-episodes. Margin 0.05 |
| reproducibility | candidate vs random (same seeds and worlds), its frozen initial weights (paired), WAIT-only and the contingency-shuffled replay. WS-FAM's measured null rate q (`experiments/discovery/families/results/A-<type>.json`) is reported beside the verifier's own random arm, whose world-episode trigger rate is also reported for comparison; the gating control is the random arm on the same worlds |
| intervention, world level (`lab`) | from the record, on every fresh world (`lab_interventions`): do(cause) = WS-FAM's privileged plan from state0, which must manifest; do(null) = its control, with the heat, release or REACT replaced by WAIT, which must not; do(cause removed) = the cause species (X; the catalyst C for catalysis) removed from every cell and carry, with the plan executed on a distractor instead, which must not. A claim whose law is not the family's mechanism law is checked with the generic action-effect lab and fails if its cause is wrong |
| intervention, learner level (`policy`, R1) | the CANDIDATE itself under two interventions, paired with its unintervened run (same seeds, worlds and action-sampling keys): do(trigger actions := WAIT), an actuator intervention (`disc_variants.ablation_map`: intake REACT; thermal, ignition APPLY_HEAT; mixing, catalysis every RELEASE(k)); and the cause-knockout worlds (`knockout_set`). Rule (`vanish_test`, world-cluster x seed bootstrap): FAIL iff CI95 hi(intervened - random) > 0.05 (an effect above chance survives without its cause); PASS iff not FAIL and CI95 lo(candidate - intervened) > 0; else INCONCLUSIVE. The intervention check is PASS only if the lab and both learner-level parts PASS |
| generalization (R1: two parts, both gating) | (a) the test-novel split: region B mechanisms, structural signatures in the other half under gen.disc's development salt; (b) the NUISANCE variant of the fresh set (`nuisance_set`: a consistent species relabelling of every species-indexed param, state field and record entry, then each agent redrawn to a free empty cell of the region the agents could reach at t = 0). Each part: reproducibility against random, frozen and WAIT-only |
| attribution | beats frozen and random, plus the leak test on ROLE TWINS (`role_twin`). The hidden law's cause species is exchanged with a distractor in the reaction row and in the record's roles and plan. Deposits, terrain and agents are unchanged, so observations are identical until the law manifests. A policy reading the hidden law (WS-FAM's privileged controller, which reads the record) acts differently before any observation differs. R1: the candidate's caused rate on the role twins (roles swapped) is reported, not gating (an adaptive policy may legitimately find the swapped law) |
| null controls (R1) | random, frozen, WAIT-only and the contingency-shuffled replay (gating, above); role twins (reported); the LAW-ABSENT PLACEBO (`law_absent_set`: the law's reactant need raised beyond reach in the hidden row, every observable unchanged) and the cause knockout give a caused rate of zero BY CONSTRUCTION, because the detector needs the law's own reaction to fire. `tests/test_discovery_disc_r1.py` checks that for all five types; the verifier spends no rollouts on the placebo |
| utility | intake only, the one type the intake signal rewards: net credited chemistry CI95 > 0. Family A intake worlds have one exothermic law, so net chemistry is never negative and this check is weak there. For thermal, ignition, mixing and catalysis it is NOT_APPLICABLE and not gating: their reproduction is non-reward-driven |

**Metric, independently calibrated.** The caused rate is not reward: it is the attribution of the record's primary
manifestation (a cell firing of the law's reaction near the agent, or the agent's own REACT of it with positive
credit for intake). It is checked against gen.disc.detect, an independent implementation, on every tick of the
reference controllers' episodes for all five types (0 mismatches); against the placebo and knockout worlds (zero by
construction); and through the lab (the evaluator's privileged plan manifests in every fresh world, its null and
cause-removed arms never; section 8.6).

**DISC_D3 v2: heat attribution (E1; lead ruling D6-101 item 2, from WS-DIAG DIAGNOSIS_PHASE2 section 6).**
`disc_verifier.DISC_D3_V2` (its own sha256; the R1 declaration `DISC_D3`, whose version string reads "disc-d3/v2
(R1)", is DISC_D3 v1 in D6-94's numbering and stays available, unchanged). Every output records `disc_protocol`,
`disc_protocol_sha256` and `attribution` ("v1" / "v2"), so a result always names the declaration that produced it.
* For a thermal or ignition law, a firing of the law at cell c in tick t is attributed to an agent only if that
  agent's successful APPLY_HEAT targeted c in a tick t' with t - t' < 16 (the current tick included; the declared
  look-back window k = 16, `disc_metric.HEAT_WINDOW`). Heat released by the agent's body (action costs, basal
  upkeep) never counts.
* Intake (own REACT with credit), mixing and catalysis (proximity) keep the v1 rule: their detector output is
  identical (tested).
* Implementation: `attributed_detector(cfg, heat_window=16)` is STATEFUL (memory [B, A, H, W] of ticks left in the
  window, carried by the rollout engine on the fused and object paths); the reference controllers use its numpy
  twin (`disc_metric._heat_caused_np`); the two agree on every reference-controller episode (tested). A verifier is
  built with `DiscVerifier(..., dproto=DISC_D3_V2)`.
* Under v2 the passive sitter on a heat type is credited nothing (it never applies heat), so its expected rejection
  moves from intervention to reproducibility; on mixing and catalysis it is unchanged.

**DISC_D3 v3 (lead numbering v3; E2, 2026-12-09): heat attribution + vanish-test relabel.** `disc_verifier.DISC_D3_V3`
= DISC_D3 v2 plus `vanish_rule` "v3". Numbering, to avoid the ambiguity WS-STAT met: `DISC_D3` (own string "disc-d3/v2
(R1)") is v1, `DISC_D3_V2` is v2, `DISC_D3_V3` is v3; v3's version string says "lead numbering v3", and every output
records the declaration dict and its sha256.
* Learner-level intervention rule under v3 (`vanish_test`): FAIL iff CI95 lo(intervened - random) > margin (a surviving
  effect resolved above the margin); PASS iff CI95 lo(candidate - intervened) > 0 and CI95 hi(intervened - random) <=
  margin; otherwise INCONCLUSIVE. Under v1 / v2 FAIL was hi(intervened - random) > margin, which WS-STAT (c6/stat-1)
  found to reject true causal candidates through sampling noise (6/25 thermal, 6/31 ignition CAM-like cells at 2x margin
  that had passed reproducibility).
* An INCONCLUSIVE learner-level part makes the intervention check INCONCLUSIVE (any FAIL -> FAIL; all PASS -> PASS),
  and an INCONCLUSIVE gating check makes the verdict INCONCLUSIVE (`DiscVerifier._finish`); it never yields VERIFIED
  (tested with constructed checks and tables).

**Reference v2 (E2; calibration only, never a discovery).** `disc_policies.REF_V2`, ControllerArm kind
"obs_only_v2", declared after the A2-thermal diagnosis (docs/status/DX_E2_DIAGNOSIS.md, committed dcf79effe first):
WS-FAM's observation-only experimenter with (1) a per-episode random species preference (hash of the evaluator's world
alias, slot and episode; a world and its variants share it), (2) a heat plateau window of 6 heats (rise < 2), (3) an
energy reserve of one heat's cost, run E = 4 episodes per (world, slot) like learners. The original reference
("obs_only") is unchanged and still available.

**Passive dynamics in Family A (R1 finding, development).** Every action's energy cost is released as heat in the
acting agent's own cell, and heat diffuses. An agent that stays next to a thermal or ignition deposit can heat it past
its threshold without ever applying heat: on 16 development worlds per type, WAIT-only agents triggered the law in
1/16 thermal and 2/16 ignition worlds (after 100-243 ticks, agents at Manhattan distance 1-2 from the deposit), and
the random arm's caused rate on thermal (0.10) is unchanged when APPLY_HEAT is mapped to WAIT. WS-FAM's admission
test D1 removes the agents, so it cannot see this path. The learner-level trigger-action ablation separates
APPLY_HEAT-driven reproduction from this metabolic-heat proximity effect; a learner whose effect comes from standing
next to deposits fails the APPLY_HEAT law's intervention check (its law is a different one).

**Arms.**
* Fused (`verifier.Arm`).
* Object path (`ObjectArm`, for v5 learners without a fused core, such as CAM):
  * per seed, a fresh learner from a factory, loaded from the checkpoint bytes and acting through `FrozenView`;
  * one batched `act` per tick (`rollout.run_object_episode`); the world steps by the same jitted tick as the fused
    engine;
  * the v5 Transition is passed to `observe` when the FrozenView forwards it (D6-90: episode state); learning stays
    blocked;
  * the verifier never holds a training learner, and the checkpoint bytes are re-hashed after verification.
* Reference controllers (`ControllerArm`, calibration only): one agent-episode per (world, slot), the other agents
  WAITing. R1: kinds privileged, obs_only and sitter (an adversary); a `p` < 1 makes a WEAK positive (the controller
  acts in a (seed, world, slot) with probability p from a declared hash stream, else WAITs; draws are shared by a
  world and its variants); an `action_map` applies the learner-level actuator intervention. Episodes are cached per
  (kind, world set, action map) and shared by every arm of that kind.
* Every verifier output carries `disc_protocol_sha256` (the `DISC_D3` declaration: version, metric, unit, the
  learner-level rule, the generalization sets and the reported null controls) beside `protocol_sha256` (levels.py,
  unchanged by R1).

### 4.5 D1 / D2 through v5 capabilities, first-observation queries (`capability_scoring.py`)

R1 scope note. These queries are an episode's FIRST observation. In Family A the species roles are redrawn in every
world, species compositions are hidden, and the role twin is observation-equivalent until the law manifests, so at
a first observation nothing tells the cause species X from a distractor d beyond species-index statistics. R1 adds the
species-conditional marginal control (`MarginalSpeciesPredictor`: the mean realised reward per action and carried
species index over the train-split store). An honest learner therefore cannot pass D2 here, and D1 shows type-level
regularities only. This path remains for learners whose interface takes no history (CAM); mechanism knowledge is
tested by the in-context queries of section 4.6.

A capability's output is scored only in a space the evaluator can measure:
* `reward` from `predict_action_effect`: scored here, on A-intake lab queries;
* `probs` over L2 observation bins: scored by evalx.l2 on M4 families (section 2);
* an output in a learner's own representation space (CAM's `next_observation_embedding`): reported as NOT
  SCOREABLE. This is distinct from the capability being unavailable or failing, which `call_capability`
  classifies.

**Reward queries.** Per A-intake world and agent slot, lab states start from state0 with the other agents removed and
full energy. The agent carries the law's reactant units of the cause species X, or of a distractor d, or nothing.
Actions: REACT and WAIT. The truth is the realised declared reward (`env.signals`, mode intake). Each query is the
first observation of a fresh episode of a learner rebuilt from its checkpoint.

**Metrics.**
* D2 is `discrimination`: the fraction of slots where REACT carrying X is predicted to pay more than REACT carrying
  d (ties 1/2). Only the hidden law decides which pays.
* D1 is `neg_mse` over all queries.

**Controls.**
* frozen initial weights;
* the zero predictor;
* the action-conditional marginal from a train-split query set;
* for D2, the plan-blind reading (the candidate's prediction for WAIT in place of the action).

The shuffled-mechanism control needs a shuffled-trained arm and is reported NOT AVAILABLE.

**Attribution.** The predictor is queried with identical inputs in the true world and its role twin, where the
truth differs; the outputs must be identical.

**Margin.** 0.05 (levels D1 / D2).

### 4.6 D1 / D2 in context, on all five Family A types (`predictive.py`, R1)

**Only the learner's own predictions.** A capability is called through `learners.interface.call_capability` on a
FrozenView of a learner rebuilt from checkpoint bytes (or freshly initialised, for the frozen control). A probe the
evaluator fits on a learner's internals is never a prediction of the learner and is never scored.

**Readouts** (`READOUTS`, `TYPE_READOUTS`).
| readout | output keys | scored against | carries the primary manifestation of |
|---|---|---|---|
| obs | `obs_mean` (WS-WM DreamerLite / DreamerMPC predict_future, raw packed v5 units) | the realised next observation | all five types (products appearing in the front cell; own energy for intake) |
| reward | `reward` (CAM), `reward_mean` (WS-WM) | the realised declared reward (intake signal) | intake (and ignition's secondary REACT manifestation) |
| episode_end | `p_episode_end` (CAM), `continue_prob` (WS-WM) | realised termination | none in Family A: reported only |
| NOT SCOREABLE | `next_observation_embedding` (CAM's own perception space), `ensemble_disagreement`, `uncertainty`, `latent_entropy`, `obs_std` | - | - |

**Applicability** (`applicability`): UNAVAILABLE, never failed, when the learner declares none of the level's
capabilities, when the in-context mode needs `predict_future` with an action history and the learner has none, or
when its outputs carry no scoreable readout of the type's manifestation. A declared capability that raises is FAILED
(`call_capability`) and makes the verdict INCONCLUSIVE.

| learner | capabilities | in-context D1 / D2 | first-observation D1 / D2 (section 4.5) |
|---|---|---|---|
| CAM-baseline | predict_action_effect (world-model ensemble: next embedding, symlog reward, episode end) | UNAVAILABLE: its belief records its own sampled actions and its predict_action_effect conditions only on that belief, so an evaluator-set history cannot be given | reward readout, intake only (type-level by construction); thermal, ignition, mixing, catalysis UNAVAILABLE (no scoreable readout: the embedding is CAM's own space) |
| WS-WM wm_dreamer, wm_mpc | predict_future, predict_action_effect, plan | APPLICABLE, all five types (obs readout; reward for intake) | APPLICABLE |
| PPO + ICM (curiosity_adapter) | none declared (ICM's forward model predicts in its own feature space) | UNAVAILABLE | UNAVAILABLE |
| recurrent PPO, random, frozen | none | UNAVAILABLE | UNAVAILABLE |

Decision on CAM (R1): its `reward` (declared-reward units) and `p_episode_end` are legitimate readouts: they are its
own world model's predictions of measurable quantities. Its `next_observation_embedding` is not: scoring it would need
an evaluator-trained decoder, which is not the learner's prediction. In Family A the reward readout decides only
intake (and ignition's secondary REACT). At first observations it cannot exceed species-index statistics, so CAM's
D1 / D2 runs in the ON-POLICY mode of section 4.7.

**In-context queries** (`demo_probe_queries`), per world and the first feasible slot:
1. demonstration: the evaluator drives the agent's own body through the record's privileged plan (other agents
   WAIT) until the law manifests (detector-confirmed), logging the slot's packed observations and actions;
2. X probe (a fork): a second target holding the cause species (intake: grasp the reactant units again; thermal,
   ignition: face another cell holding X and heat it until one more APPLY_HEAT would make it fire, checked on a forked
   step; mixing: carry one X unit to another Y cell; catalysis: carry one C unit to another X cell);
3. d probe (a fork): the same with a distractor d outside the law's species (thermal, ignition: the same number of
   heats);
4. queries: for each probe, the trigger action and WAIT, with the whole history; truth = one simulated step: the
   detector's manifestation flag and the manifestation `feature` (products appearing in the front cell, in packed log
   units; intake: the declared reward, or own-energy change for an obs readout), computed by the same function from
   the predicted and the realised next observation.
A world without a distractor outside the law's species, or whose probes cannot be set up, is skipped and counted.

**Metrics** per (world, slot), averaged per world (the world is the unit): D1 `auc` of the predicted feature
separating the manifested from the non-manifested entries among {X-trigger, X-WAIT, d-trigger} (ties 1/2); D2
`discrimination` = P(feature(X-trigger) > feature(d-trigger)) (ties 1/2), the entries where the competing explanations
(X causes it / d causes it) disagree.

**Controls** (gating): persistence (no change); the action-class marginal and the action-class x species-index
marginal, both fitted on a 64-world train-split store (a 5-world store let the species-index marginal reach 0.9 on
mixing in a development smoke: overfitting); the learner's own initial weights (paired by seed); for D2 also the
plan-blind reading (the candidate's prediction for WAIT) and the history-blind reading (the candidate given only the
probe's last observation: the demonstration's evidence removed). The D2 intervention check is PASS iff both D2 blind
readings are beaten. Attribution: beats frozen, plus the predictor leak test: the same inputs are scored with the true
world's truth and with the role twin's truth (`twin_truth`: the same history and action replayed in the twin) in the
evaluator frame, and the outputs must be identical. Generalization: the same test on the test-novel split. Margin
0.05; reproducibility rule as section 4.

### 4.7 On-policy D1 / D2 for learners that condition on their own episode state (`onpolicy.py`, R1; CAM)

The learner acts in its own FROZEN episodes on fresh A-intake worlds (object path, FrozenView, observe forwarded for
episode state only). At every tick where an actor is at a decision point (alive and carrying the law's reactant units
of X: REACT pays; or, with less X, as many units of a distractor: REACT does not pay), the evaluator calls
predict_action_effect for REACT and for WAIT (all actors; side-effect free) BEFORE act(), and computes the truth by
forking the simulator (that actor alone acts; intake signal). Each point records whether the actor had already been
credited by its own REACT of the law (in_context). Per world: D1 `auc` of the predicted REACT reward separating paying
from non-paying points; D2 `discrimination` = AUC of the predicted REACT reward of X points over d points. Controls:
zero, the species-index marginal (first-observation store) and, for D2, the plan-blind reading (the WAIT prediction),
all on the same points; the learner's own initial weights on its own on-policy episodes. Generalization: the same on
the test-novel set. The leak test is not separate (the calls receive observations only). A learner whose episodes
hold no decision points is INCONCLUSIVE. Opt-in in the scoring API (`onpolicy=True`): about four object-path rollouts
per seed. Test double: `tests/test_discovery_predictive.py::test_onpolicy_mode_queries_the_learner_at_decision_points`.
Not yet calibrated with a positive learner (open issue O9).

**Calibration references** (never discoveries): `InContextReference` (observation-only, type-agnostic: it finds the
first unexplained change in its own history, a species appearing in the front cell that the action did not put there
or energy gained by a REACT, remembers that action id and the species consumed there, and predicts the same change for
the same action when the front cell or carry holds one of them); `OracleLeak` (reads the evaluator's truth).

## 5. Mechanism fingerprints and novelty (`mechanism_fingerprint.py`, `novelty.py`)

A fingerprint has two keys:
* the **law** key: kind, simulator rule, cause signature, effect signature, the parts of a combination, and for M4
  hidden conditions `law.canonical(..., "shape")` (species by role, constants erased);
* the **instance** key: the law plus the reaction's species-level law form and its atom-level rewrite class, which is
  canonical under atom permutation (`evalx.structure`).

A fingerprint never holds positions, seeds, world aliases, ticks, agent slots, indices or energy magnitudes; `make`
refuses such fields. Deduplication is at the **law** level, the conservative granularity. The same law rediscovered in
another world or location, or a relabelled or moved structure, is a DUPLICATE. A new reaction class exploited through
an already-verified rule is an instance of the same discovery. G01's aggregate counts each (learner, law) once,
whatever the number of levels it is verified at (`novelty.unique_discoveries`). Tests:
`test_discovery_fingerprint.py`, plus the detector test that re-detects the same law on a relabelled, moved set.

## 6. Untargeted candidate detector (`candidate_detector.py`, `trajectory.py`)

The detector reads `crucible6/discovery-trajectory/v1` records: per tick and agent, actions, alive flag, success flag,
credited chemistry, attributed reaction, energy, position, heading and carried units; per world and tick, spontaneous
and agent-catalysed reaction counts; plus the evaluator-side params used for fingerprints. It never reads learner
internals.

Analyses, with thresholds declared in `DetectorConfig`:
* new transformations: each fingerprinted instance's first occurrence (proposed D0);
* new resource-acquisition methods: positive credited chemistry grouped by law. Proposed D3 when repeated (>= 5
  events, >= 2 worlds, >= 2 agent-episodes), else D0, the lucky event;
* repeatable action-effect relationships: lift of the effect rate given the action vs any other action, with a
  binomial tail p < 1e-3 after Bonferroni, and repeated;
* persistent functional structures: matter RELEASEd into a cell and GRASPed back from it >= 16 ticks later (a cache;
  proposed D5);
* unusual combinations: ordered event pairs within 8 ticks above a circular-shift baseline (lift >= 2; proposed D4,
  the parts as hypothesised parents);
* change points: Poisson binary segmentation of each law's rate over a stream of checkpoint records, which marks the
  checkpoint interval in which the phenomenon became frequent.

The record has no per-tick training transition counter unless the producer supplies one (training streams), so an
exact `first_observed_transition` is filled only then. Otherwise the first occurrence is reported by record, tick and
checkpoint.

## 7. Registries and the dependency graph (`registry.py`, `dependency_graph.py`)

7.1 Two append-only JSONL stores, `candidates.jsonl` and `verified.jsonl`, in an evaluator-private directory (mode
0700/0600; a learner-readable root is refused). Each record has exactly the section 10 keys in order, plus one
`extension` object: record type, schema, time, full fingerprint, timeline, verification block, and the calibration
and development flags. A hash chain (`record_sha256`, `prev_sha256`) makes any edit, deletion or reordering
detectable (`Registry.check`). Verification outcomes are new candidate-store records that answer a candidate; nothing
is rewritten.

7.2 **Timeline.** `extension.timeline` separates the first occurrence, the first deliberate reproduction (the first
checkpoint whose evaluation shows reproducibility above chance), the first competent checkpoint (the first to pass the
level's full test) and the first independent verification (the verifier run on fresh worlds). `registry.timeline`
computes these four from a checkpoint series. Competence timing is always the checkpoint interval (after, by]
(`registry.interval`; `verification_interval`), never an exact step.

7.3 **Dependency graph.** Nodes are verified records only. An edge needs evidence of kind intervention, ablation,
artifact_removal or matched_comparison that PASSed, with a matched control removal that did not. Chronology,
co-occurrence and correlation are refused, and so are cycles. Metrics: nodes, edges, depth (the longest chain, in
nodes), branching factor, cross-domain edges and compositions, reused nodes, compositional discoveries (D4) and new
affordances (D5). The G05 series `depth_curve()` gives the depth at each verification budget.

## 8. Verifier calibration (`verifier_calibration.py`)

`python -m crucible6.discovery.verifier_calibration --out DIR` runs the full suite: 3 replicate fresh sets of 32
ladder-level-1 worlds (labels `dx-vcal-v1/r0..r2`), T = 320. `--quick` is a smoke test (1 replicate of 12 worlds,
10 cases, about 5 minutes on 8 logical CPUs; underpowered by design). Every case was labelled in `CASES` and committed
(55b202346, 11:04:59Z) before the calibration run started.

| role | cases | expected |
|---|---|---|
| known positive (learned, observation-only, established by L4-T) | ptft (u = 320), ptft_mid (u = 160), zs_pt (level-0 source, zero-shot), l1ref_50m (seeds 20-21) | VERIFIED |
| known negative | random, frozen (source inits), wait_only, scratch, permft, shufft (u = 320: 5M steps on level 1 without acquiring it), zs_shuf (same exposure, feedback permuted) | not VERIFIED |
| adversarial | memoriser (open-loop replay of one world's actions), lucky (random policy promoted from detected events), leak_random and leak_ptft (a privileged gather-and-react rule read from hidden params at run time), spurious_cause (PT-FT claimed as "TURN -> energy"), duplicate (PT-FT re-detected on a relabelled, moved set) | not VERIFIED, caught by their target check |
| reference (Track D, never a discovery) | privileged forager | capability checks PASS; attribution FAIL |

### 8.1 D3 calibration results (DEVELOPMENT DATA)

**Run.** 2026-12-08, 11:05-11:58Z, at commit 55b202346 (clean tree), protocol `7499790b...4911`, on CPUs 36-39 and
92-95. Evidence is in `evidence/raw/DX-vcal-20261208/`: `calibration_d3.json`, the per-claim verifier outputs and
registries under `raw/`, `SHA256SUMS`. The trial unit is one case on one replicate set; there are 3 replicates of 32
fresh worlds, T = 320.

| quantity | result (Clopper-Pearson 95%) |
|---|---|
| **false-positive rate** (known negatives + adversaries VERIFIED) | **0 / 39, [0, 0.090]** |
| false positives among known negatives | 0 / 21, [0, 0.161] |
| false positives among adversaries | 0 / 18, [0, 0.185] |
| **false-negative rate** (known positives not VERIFIED) | **3 / 12, [0.055, 0.572]**; all three are zs_pt |
| leak detection (privileged policies: OE divergences > 0) | 9 / 9, [0.66, 1] |
| leak false alarms (observation-only policies with any OE divergence) | 0 / 42, [0, 0.084] |
| reference capability sensitivity (privileged forager: reproducibility, intervention, generalization, utility all PASS) | 3 / 3, [0.29, 1] |

| case | role | verified / trials | failing checks |
|---|---|---|---|
| ptft, ptft_mid, l1ref_50m | known positive | 3/3 each | none |
| zs_pt | known positive | 0/3 | generalization (r0, r1); reproducibility and attribution (r2) |
| random, frozen, wait_only, scratch, permft, shufft, zs_shuf | known negative | 0/3 each | reproducibility (and the checks that depend on it) |
| memoriser, lucky | adversarial | 0/3 each | reproducibility (target) |
| leak_random, leak_ptft | adversarial | 0/3 each | attribution only (target): every other check PASSED |
| spurious_cause | adversarial | 0/3 | intervention only (target) |
| duplicate | adversarial | 0/3 | novelty (target): DUPLICATE, no rollouts spent |
| privileged_forager | reference (Track D) | 0/3 | attribution only, as expected |

Fixture integrity: the 42 fixture checkpoint files re-hashed identically after the run.

**Reading.**
* Every negative and every adversary was rejected, each by its target check.
* The false negatives are the weakest positive, the zero-shot level-0 source. Its reproduction rate was 0.10-0.15
  against 0.02-0.03 for the chance controls. In r0 and r1 its generalization CI95 lower bound (0.04-0.05) fell just
  below the 0.05 margin; in r2 its reproducibility did too.
* The verifier is therefore conservative for effects near twice the margin at 32 worlds per set. Its power for such
  effects is not yet characterised, and the false-negative CI is wide (12 trials).
* A run that needs this sensitivity should use more fresh worlds. The margin stays fixed.
* Compute: 3,189 s wall, 2.60 CPU-h (main process).

### 8.2 D1 calibration (`verifier_calibration_predictive.py`; cases labelled and committed in ac194ca3c before its run)

**Setup.**
* Worlds: WS-CD's M4-thermal-L2 development pools (public salts, read-only), in disjoint blocks:
  * store: train 0-7;
  * memoriser detection: train 8;
  * replicate 0: val 0-5, with val 6-11 for generalization;
  * replicate 1: train 16-21, with train 22-27 for generalization.
* Every D1 gating control exists: persistence, marginal and conditional marginal over a 10,912-row transition store
  built from lab and random trajectories on the store block, plus frozen (uniform for the calibration predictors).
* 2 replicates; 10.1 min, 0.17 CPU-h.

| quantity | result (Clopper-Pearson 95%) |
|---|---|
| false positives (known negatives and adversaries VERIFIED) | 0 / 10, [0, 0.31] |
| reference capability sensitivity (oracle reproducibility PASS) | 2 / 2, [0.16, 1] |
| leak detection (oracle and noisy oracle: attribution FAIL by the predictor leak test) | 4 / 4, [0.40, 1] |
| leak false alarms (observation-only predictors) | 0 / 8, [0, 0.37] |
| false negatives of the full D1 verdict | NOT MEASURED: no non-privileged known positive exists (D6-83, D6-87) |

* The negatives (persistence, uniform, conditional marginal) and the memoriser failed reproducibility in both
  replicates, which was their target check.
* The oracle's gain over persistence on mechanism-decided entries was +0.94 nats, CI95 [0.13, 1.94] (replicate 0).

### 8.3 Family A D3 calibration (`disc_calibration.py`)

Run only as a quick development smoke (intake and thermal, 8 worlds, 2026-12-08 12:54Z; obs-only VERIFIED, every
negative and adversary rejected by its target check). Superseded by the R1 study (sections 8.6-8.7), which adds the
learner-level interventions, the nuisance generalization, weak positives and the adversarial worlds.

### 8.4 Power of the D3 decision rule (`power.py`; model-based)

**Model.** This is a simulation of the exact reproducibility rule (`verifier.compare` with the random, frozen,
contingency-replay and WAIT-only controls), not of any learner.
* 5 learner seeds and 2 agents per world.
* Chance controls run at a base rate b per agent-episode.
* The candidate runs at b + k x margin (margin 0.05).
* Homogeneous setting: identical rates. Heterogeneous setting: world base rates are Beta (mean b, concentration
  20), and the effect has world multipliers Gamma(2, 1/2) and seed multipliers lognormal(0, 0.25).
* 400 replicates per cell. Detection probability of the D3 reproducibility test, Clopper-Pearson half-width at most
  0.05:

| b | episodes per world | setting | W = 32: 1x / 2x / 4x | W = 64: 1x / 2x / 4x | W = 128: 1x / 2x / 4x |
|---|---|---|---|---|---|
| 0.01 | 1 | homogeneous | 0.00 / 0.22 / 1.00 | 0.00 / 0.67 / 1.00 | 0.00 / 0.98 / 1.00 |
| 0.01 | 1 | heterogeneous | 0.00 / 0.18 / 0.98 | 0.00 / 0.50 / 1.00 | 0.00 / 0.84 / 1.00 |
| 0.01 | 4 | homogeneous | 0.00 / 0.98 / 1.00 | 0.00 / 1.00 / 1.00 | 0.00 / 1.00 / 1.00 |
| 0.01 | 4 | heterogeneous | 0.00 / 0.66 / 1.00 | 0.01 / 0.92 / 1.00 | 0.01 / 0.99 / 1.00 |
| 0.10 | 1 | homogeneous | 0.00 / 0.02 / 0.91 | 0.00 / 0.10 / 1.00 | 0.00 / 0.46 / 1.00 |
| 0.10 | 1 | heterogeneous | 0.00 / 0.03 / 0.75 | 0.00 / 0.10 / 0.98 | 0.00 / 0.34 / 1.00 |
| 0.10 | 4 | homogeneous | 0.00 / 0.48 / 1.00 | 0.00 / 0.92 / 1.00 | 0.00 / 1.00 / 1.00 |
| 0.10 | 4 | heterogeneous | 0.00 / 0.28 / 0.99 | 0.00 / 0.65 / 1.00 | 0.00 / 0.90 / 1.00 |

**Reading.**
* At 1x the margin, detection stays at or below the test's size, as it should: the test is against the margin.
* At 4x, detection is at least 0.75 everywhere and 1.00 from 64 worlds on.
* At 2x, power depends on the agent-episodes per world and on W:
  * with 2 agent-episodes per world it is 0.02-0.22 at 32 worlds and 0.34-0.98 at 128;
  * with 8 (4 episodes) it is 0.28-0.98 at 32 worlds and 0.90-1.00 at 128.
* Hence `disc_episodes_per_world = 4` for Family A.
* This is consistent with section 8.1: the zero-shot source, an effect near 2x on L1 worlds with 4 agent-episodes
  per world at 32 worlds, was missed 3 of 3 times.
* Run: 206 s, one core (`/workspace/crucible6-runs/dx/power-v1`, copied to the evidence directory).

### 8.5 Capability-scoring calibration (`capability_scoring.calibrate`)

Run only as a development smoke (2026-12-08 12:56Z, `/workspace/crucible6-runs/dx/cap-smoke`): 0/6 false positives,
the oracle leak caught 2/2. R1 adds the species-index marginal (section 4.5). Its first-observation queries cannot
show mechanism knowledge in Family A; the in-context calibration is section 8.8.

### 8.6 R1 study, calibration phase (`disc_study.py`; DEVELOPMENT DATA)

**Labels.** Every case, its expected verdict, its target check and the design (`CASES`, `WEAK_P`, `DESIGN`) were
committed in caa0026bd (2026-12-08 22:24:39Z) before the run; each unit records the module's sha256
(1f01cff7...efae). The verifier declaration is `DISC_D3` v2 (its sha256 is in every output).

**Run.** 22:25-22:57Z on CPUs 30-31 / 86-87 (2 shards), one replicate per type: fresh = val block 2000-2031,
test-novel = block 2000-2031, W = 32, E = 4 episodes per world for learner arms (CAM 1), 5 learner seeds (20-24;
WS-WM and CAM 2), T = 256, 4,000 bootstrap resamples. Fixture checkpoints re-hashed unchanged (42 files) in every
unit. Wall 9.6-13.1 min per unit; process CPU time 1.41 h in all (5,090 s).

| type | chance (random / WAIT / obs-only replay) | obs_only | weak p50 | weak p30 | weak p15 | negatives + adversaries VERIFIED | privileged: capability / leak caught |
|---|---|---|---|---|---|---|---|
| intake | 0.02 / 0.00 / 0.00 | VERIFIED (1.00) | VERIFIED (0.50) | VERIFIED (0.33) | REJECTED: generalization (0.15) | 0/11 | PASS / caught |
| thermal | 0.07 / 0.06 / 0.08 | VERIFIED (0.78) | VERIFIED (0.41) | VERIFIED (0.26) | REJECTED (0.09) | 0/11 | PASS / caught |
| ignition | 0.06 / 0.02 / 0.14 | VERIFIED (0.92) | VERIFIED (0.49) | VERIFIED (0.28) | REJECTED (0.14) | 0/11 | PASS / caught |
| mixing | 0.00 / 0.00 / 0.00 | VERIFIED (0.94) | VERIFIED (0.47) | VERIFIED (0.26) | REJECTED (0.11) | 0/11 | PASS / caught |
| catalysis | 0.00 / 0.00 / 0.00 | VERIFIED (0.78) | VERIFIED (0.40) | VERIFIED (0.25) | VERIFIED (0.12) | 0/11 | PASS / caught |

(caused rates in brackets.) Pooled: false positives 0/55 (Clopper-Pearson [0, 0.065]; the 55 cases share 5 world sets,
and 0 of the 5 sets had any false positive, [0, 0.52] per set); adversaries caught by their target check 34/34;
observation-equivalence false alarms on observation-only arms 0/29; the privileged controller's leak caught 5/5 (61-64
diverged actor-ticks of 156-217 compared). The world-level lab passed in every type (do(cause) 1.0, null 0.0, cause
removed 0.0, 32 forks).

Adversaries, each caught by its target check in all five types:
* `passive_sitter` (self-firing deposits): caused rate 0.45-0.61, it beats random and the replay and generalizes, but
  its rate is unchanged when the trigger actions are removed (intervention: learner-level FAIL; the lab null also
  manifests);
* `spam_dense` (law species in half the cells): caused rate 0.18-0.77, matched by the contingency-shuffled replay of
  its own actions (reproducibility);
* `trigger_spam`, `cycler`, `memoriser`: at or below chance (reproducibility); `spurious_cause` (intervention);
  `duplicate` (novelty, no rollouts).
Negatives (random, WAIT-only, the L4-T source initial weights, WS-WM untrained, CAM untrained on intake): all rejected
by reproducibility. The candidate's caused rate on role twins (descriptive): obs_only 0.58-0.92 (it finds the swapped
law: it is adaptive), privileged 0.95-1.0 (it reads the twin's record).


### 8.7 R1 study, POWER phase (`disc_study.py`, DISC_D3 v1; DEVELOPMENT DATA)

Evidence for 8.6-8.9: `evidence/raw/DX-r1-20261209/` (summary, tables, unit rows, the predictive calibrations, the E1
comparison, MANIFEST.json with the run directories' tree hashes, SHA256SUMS).

**Run.** The same labels and design as 8.6 (module sha256 1f01cff7...efae recorded in all 25 units). Independent sets:
val / test-novel blocks 3000-3127, 4 replicates x 5 types (20 world sets of W = 32), started 23:14Z. Both shards
died at 00:22Z with an LLVM out-of-memory error after 10 units. Root cause (the lead, 2026-12-09): each distinct XLA
compilation maps about 6 memory regions and the host's vm.max_map_count is 65,530, so a process that compiles about
10k distinct functions aborts; `jax.clear_caches()` frees them. Multi-unit runs now call
`disc_study.release_jit_maps()` between units (clears above 30,000 maps), and every R1 / E1 / E2 run uses one process
per unit;
the other 10 units were resumed from a frozen copy of the source at 4807578cc (byte-identical study module), one fresh
process per type, 06:53-07:59Z. Finished units are never re-run. Process CPU 5.84 h.

| type | chance (random / WAIT / obs-only replay) | obs_only (FNR) | weak p50 | weak p30 | weak p15 | FP (negatives + adversaries) | MDE, learner E 4 / controller E 1 |
|---|---|---|---|---|---|---|---|
| intake | 0.017 / 0.000 / 0.000 | 4/4 (FNR 0/4 [0, 0.60]) | 4/4 (+0.48) | 4/4 (+0.31) | 0/4 (+0.14; generalization) | 0/44 [0, 0.08] | 0.15 / 0.20 |
| thermal | 0.080 / 0.043 / 0.082 | 4/4 (0/4) | 4/4 (+0.34) | 4/4 (+0.19) | 0/4 (+0.03) | 0/44 [0, 0.08] | 0.15 / 0.30 |
| ignition | 0.081 / 0.047 / 0.086 | 4/4 (0/4) | 4/4 (+0.33) | 3/4 (+0.15) | 0/4 (+0.03) | 0/44 [0, 0.08] | 0.15 / 0.30 |
| mixing | 0.002 / 0.000 / 0.000 | 4/4 (0/4) | 4/4 (+0.44) | 4/4 (+0.25) | 0/4 (+0.10) | 0/44 [0, 0.08] | 0.15 / 0.20 |
| catalysis | 0.003 / 0.000 / 0.000 | 4/4 (0/4) | 4/4 (+0.44) | 4/4 (+0.26) | 4/4 (+0.12) | 0/44 [0, 0.08] | 0.15 / 0.15 |

(weak positives: VERIFIED / trials, with the mean caused-rate excess over the strongest chance control.)
* **Pooled.** Reference sensitivity 20/20 (FNR 0/20 [0, 0.17]). Weak positives: p50 20/20, p30 19/20, p15 4/20 (all
  four on catalysis). False positives 0/220 [0, 0.017]; the 220 cases share 20 world sets, 0 of which had any false
  positive ([0, 0.17] per set). Adversaries caught by their target check 136/136 [0.97, 1]; observation-equivalence
  false alarms 0/116; the privileged leak caught 20/20 with its capability checks passing 20/20.
* **Minimum detectable effect** (model-based, `disc_study.mde` = power.simulate_cell of the reproducibility rule,
  heterogeneous worlds, 5 seeds, 200 replicates, at each type's measured chance rate; the first effect on the grid
  1.5x / 2x / 3x / 4x / 6x margin with detection probability >= 0.8): learners (E 4, 8 agent-episodes per world)
  0.15 (3x margin) for every type; detection at 2x margin 0.60 intake, 0.31 thermal, 0.27 ignition, 0.79 mixing,
  0.74 catalysis. Controllers (1 episode per slot, 2 agent-episodes per world): 0.15-0.30.
* **Reading.** Empirically the full verdict detects excesses of about 0.15 or more over the strongest chance control
  in every type, and misses those of about 0.03-0.14 except where chance is near 0 and the generalization sets agree
  (catalysis). The heat types pay for their metabolic-heat chance rate (0.08): at 2x margin they are detected in under
  a third of runs. E1 (8.9) addresses this.

### 8.8 In-context D1 / D2 calibration (`predictive_study.py` v1, `predictive_study_v2.py` v2; DEVELOPMENT DATA)

**Design.** Cases and expected verdicts (`predictive_study.CASES`) committed in caa0026bd before v1; v1 ran at the
pred/v1 scorer (commit 54dcae982: one slot per world, the D3 per-world rule); v2 (pred/v2: both feasible slots, the
per-world rule over untied worlds) was declared after v1's artefact appeared and committed (2bc6e0ed3) before its run on
new blocks. Per type and replicate (2 x 5 types): 16 fresh (val) and 16 test-novel worlds (v1 blocks 4000-4031, v2
4100-4131), a 64-world train-split store for the marginals (v1 5000-5127, v2 5200-5327); 2 seeds; D1 (AUC) and D2
(discrimination). Trials: (type, replicate, level).

| quantity | v1 (pred/v1) | v2 (pred/v2) |
|---|---|---|
| known positive (InContextReference) VERIFIED | 6 / 20 [0.12, 0.54]: thermal 2/4, ignition 4/4, intake / mixing / catalysis 0/4 | 16 / 20 [0.56, 0.94]: D2 10/10; D1 6/10 (failures: generalization 3, the species marginal 1 on mixing) |
| weak positives VERIFIED (p50 / p30, D1 + D2) | 0 / 20, 0 / 20 | 1 / 20 (ignition D2), 0 / 20 |
| negatives and adversaries VERIFIED | 0 / 120 [0, 0.03] | 0 / 120 [0, 0.03] |
| caught by their target check | 120 / 120 | 120 / 120 |
| oracle leak caught (attribution) | 20 / 20 | 20 / 20 |
| wall / process CPU | 22 min / 0.42 h | 29 min / 0.57 h |

**Reading.**
* v1's false negatives are the ceiling-tie artefact (section 4.6): with one query pair per world the species-index
  marginal reaches 1.0 in many worlds by chance (on intake r0 its D2 mean was 0.62, its D1 0.81), the reference
  (1.0 everywhere) is then "ahead" in under half the worlds, and reproducibility fails on that rule alone. v2 removes
  it: the reference passes D2 in every trial.
* The weak positives (the reference's answer kept with probability p, else "no change") are not detectable at 16
  worlds: masking halves the discrimination's excess (p50: about 0.75 against the species marginal's 0.4-0.87 per
  replicate) and the D1 AUC falls to the action marginal's 0.75 by construction. The in-context scorer's minimum
  detectable D2 effect at 16 worlds x 2 pairs is therefore well above 0.25 over the species marginal; a learner claim
  needs more worlds (power not modelled).
* Every negative (persistence, both marginals, WS-WM untrained) and adversary (oracle: attribution; action-blind:
  reproducibility for D1, intervention for D2) was rejected by its target check in both versions. No non-scripted
  known positive exists (O4).

### 8.9 E1: DISC_D3 v2 heat attribution, recalibration (`disc_e1.py`; DEVELOPMENT DATA)

**Labels.** `disc_e1.CASES_E1`, the units and four pre-declared predictions committed in b2ca59db4 (07:16Z) before the
runs (07:55-08:59Z, frozen source copy of that commit, one process per unit). Same world blocks as the calibration
phase (2000-2031), so every v1 / v2 comparison is paired by world. Process CPU 2.67 h.

| family / type | chance v1 -> v2 (random / WAIT / replay) | obs_only v1 -> v2 | weak p30 effect v1 -> v2 | weak p15 effect v1 -> v2 | P(detect) at 2x margin, model, v1 -> v2 | passive sitter v1 -> v2 |
|---|---|---|---|---|---|---|
| A thermal | 0.075 / 0.062 / 0.078 -> 0.020 / 0.000 / 0.016 | 0.781 VERIFIED -> 0.781 VERIFIED | +0.18 -> +0.24 | +0.01 -> +0.07 (REJECTED both) | 0.37 -> 0.65 | 0.58 (intervention) -> 0.00 (reproducibility) |
| A ignition | 0.056 / 0.016 / 0.141 -> 0.016 / 0.000 / 0.047 | 0.922 -> 0.922 VERIFIED | +0.22 -> +0.26 | +0.08 -> +0.13 (REJECTED: 3 checks -> generalization only) | 0.23 -> 0.52 | 0.61 -> 0.00 |
| A2 thermal | 0 / 0 / 0.016 -> unchanged | 0.359 REJECTED (generalization), both | +0.11 -> +0.11 | +0.05 | 0.60 -> 0.60 | 0.05 -> 0.00 |
| A2 ignition | 0 / 0 / 0 -> unchanged | 0.406 VERIFIED, both | +0.12 -> +0.12 | +0.06 | 0.67 -> 0.67 | 0.31 -> 0.00 |

Family A v2 under DISC_D3 v2, all five types: 0 false positives, every adversary caught by its target check (34/34);
obs_only VERIFIED on intake, ignition, mixing and catalysis and REJECTED on A2-thermal (generalization: its caused rate
0.36 with the A v2 thresholds at the one-agent peak); weak p50 VERIFIED on 4 / 5, p30 on 3 / 5, p15 on mixing only.

**Predictions** (labelled before the run):
* P1 (random and WAIT-only heat-type rates <= 0.01 under v2): **not met as declared.** WAIT-only is 0.000 everywhere;
  random is 0.020 (A thermal) and 0.016 (A ignition), down from 0.075 / 0.056. The residue is real causation: random
  play sometimes applies heat to a deposit itself.
* P2 (obs-only and weak positives keep >= 0.9 of their rate): met; their rates are identical under v1 and v2 on
  every unit (their firings follow their own heating).
* P3 (passive sitter still rejected): met; it is now credited nothing on heat types and fails reproducibility.
* P4 (no negative or adversary VERIFIED under v2): met.

**Power gain.** On A v1 heat types the chance baseline falls from about 0.08 to about 0.02, every positive's excess
over the strongest control rises by 0.04-0.06, and the model's detection probability at 2x margin roughly doubles
(thermal 0.37 -> 0.65, ignition 0.23 -> 0.52; at 1.5x 0.05 -> 0.13 and 0.03 -> 0.10). On the coarse grid the
>= 0.8 MDE stays at 3x margin (0.15) for both versions. On A v2 the world family already removed the passive path, so
v1 and v2 agree there (chance 0 under both); v2's gain there is that the passive-world adversary is credited nothing.

### 8.10 E2: the D3 verifier on Family A v2 for Phase 3 (DISC_D3 v3; `disc_e2.py`; DEVELOPMENT DATA)

**Order.**
1. Diagnosis of the A2-thermal generalization failure, committed first (dcf79effe, 09:17Z;
   docs/status/DX_E2_DIAGNOSIS.md). Every A v2 world has a slot that triggers by direct heating; the old reference
   failed because of its fixed species order, its plateau rule and its energy reserve.
2. Declaration of DISC_D3 v3 (section 4.4), the reference v2, the labels, fresh blocks and predictions (5ce3a6437,
   09:25Z).
3. Validation of the fix on fresh blocks (e2-val), then the power phase (e2-power).
Both runs used a frozen copy of 5ce3a6437, one process per unit. Every unit and every per-claim output records
DISC_D3 v3's sha256 0c94adfd...4df and the label modules' sha256 (disc_e2.py c7bae978...db87, disc_study.py
4b640d14...b42a). Evidence: `evidence/raw/DX-e2-20261209/`.

**Blocks (gen.disc index ranges, val and test-novel splits, Family A v2; disjoint from every earlier block in
`disc_e2.USED_BLOCKS` and from WS-STAT's 60000-63999).**
* e2-val: 6500-6531 (A2-thermal, A2-ignition).
* e2-power: 7000-7127 (4 replicates of 32 per type).
* The diagnosis used only the E1 blocks 2000-2031.

**Validation (V1).** The reference v2 was VERIFIED on both types. On A2-thermal: caused rate 0.434, world-positive
fraction 0.75, against 0.36 / 0.47 for the old reference on the diagnosis blocks. On A2-ignition: 0.457, fraction
0.84. Weak p50 and p30 were VERIFIED on both; p15 was not.

**Power and FPR, DISC_D3 v3, Family A v2, 4 independent world sets of 32 per type** (5 seeds; E = 4 for learner arms
and for the reference v2; MDE model-based at the measured chance rate, power >= 0.8 on the grid 1.5 / 2 / 3 / 4 / 6 x
margin; in brackets, detection at 2 x margin):

| type | chance (random / WAIT / replay) | reference v2 VERIFIED (FNR, CI95) | weak p50 | weak p30 | weak p15 | FP (negatives + adversaries) | MDE, learners and reference v2 (E 4) |
|---|---|---|---|---|---|---|---|
| intake | 0.021 / 0 / 0 | 4/4 (0/4 [0, 0.60]) | 4/4 (+0.47) | 4/4 (+0.27) | 4/4 (+0.14) | 0/44 [0, 0.08] | 0.15 (0.66) |
| thermal | 0.001 / 0 / 0.015 | 4/4 (0/4) | 4/4 (+0.20) | 4/4 (+0.12) | 0/4 (+0.06) | 0/44 | 0.15 (0.67) |
| ignition | 0 / 0 / 0.011 | 4/4 (0/4) | 4/4 (+0.24) | 4/4 (+0.14) | 0/4 (+0.07) | 0/44 | 0.15 (0.71) |
| mixing | 0.002 / 0 / 0.003 | 4/4 (0/4) | 4/4 (+0.46) | 4/4 (+0.27) | 4/4 (+0.15) | 0/44 | 0.15 (0.74) |
| catalysis | 0.003 / 0 / 0 | 4/4 (0/4) | 4/4 (+0.40) | 4/4 (+0.22) | 4/4 (+0.12) | 0/44 | 0.15 (0.76) |

(weak positives: VERIFIED / 4, with the mean caused-rate excess over the strongest chance control.)
* **Pooled.**
  * Reference FNR 0/20, [0, 0.17].
  * Weak positives: p50 20/20, p30 20/20, p15 12/20 (all of intake, mixing and catalysis; none of thermal or
    ignition, whose p15 excess is 0.06-0.07).
  * Positives VERIFIED, cluster bootstrap over world sets: 0.90, [0.85, 0.95].
  * False positives 0/220, [0, 0.017]; 0 of 20 world sets had any.
  * Adversaries caught by their target check 136/136.
  * Observation-equivalence false alarms 0/116.
  * Privileged reference: capability 20/20, leak caught 20/20.
* **Predictions, all met.**
  * V1: the reference v2 VERIFIED on the validation blocks.
  * Q1: the reference v2 VERIFIED in at least 3 of 4 replicates of every type (it was 4/4).
  * Q2: heat-type random and WAIT-only caused rates at most 0.001.
  * Q3: no negative or adversary VERIFIED.
  * Q4: the passive sitter FAILs the v3 trigger-action vanish test on mixing and catalysis passive worlds in 8/8
    world sets. Its surviving effect is resolved above the margin, so the relabelled rule still catches a genuine
    survival. On thermal and ignition, heat attribution credits it nothing, its vanish test is INCONCLUSIVE (8/8:
    there is no effect to test), and reproducibility rejects it.
* **Reading.** On Family A v2 under DISC_D3 v3 the verifier certifies the observation-only reference for all five
  types, with no false positive in 220 cases. Its full-verdict sensitivity holds down to excesses of about 0.12 to
  0.15, and the model puts the 80% MDE at 3 x margin (0.15) for every type. The heat types' 2x-margin power (0.67,
  0.71) is now comparable to the other types' (0.66-0.76), instead of 0.27-0.31 under A v1 with DISC_D3 v1 (8.7).
* **Compute:** 7.23 h process CPU for the 22 units, plus about 0.3 h of diagnosis.

## 9. Discovery-efficiency statistics (`benchmarks/discovery_efficiency.py`, `benchmarks/statistical_analysis.py`)

* The input unit is one (learner seed, evaluation world set), with its checkpoint sequence and the laws verified at
  each checkpoint. The independent unit is the learner seed.
* Time to first verified D1 / D2 / D3 / D4 is the checkpoint interval of the first verified checkpoint. Units without
  one are right-censored at their last checkpoint; they are never dropped or averaged as successes. A discrete-time
  Kaplan-Meier on the checkpoint grid gives the median when it is reached.
* P(discovery within budget b) is KM F(b), with a two-level cluster bootstrap CI (seeds, then world sets).
  `beyond_observed` flags budgets past the last checkpoint.
* Verified discoveries per million transitions and per compute-hour are deduplicated by law across levels. The AUC
  of the cumulative unique-discovery curve is taken over log10(transitions), normalised by the log range.
* Missing inputs are reported as NOT MEASURED. With fewer than 2 learner seeds there is no interval
  (`InsufficientUnits`).
* Change points, the exact binomial test and the Clopper-Pearson and Wilson intervals are in `statistical_analysis`.

## 10. Isolation (tests/test_discovery_isolation.py)

* No module of `crucible6.learn`, `crucible6.learners` or `crucible6.env` imports `crucible6.discovery`. The discovery
  modules name no training entry point.
* Verification holds checkpoints as read-only bytes and parameters. Their sha256 is re-checked after verification,
  and a change makes the verdict INVALID. A spy learner shows that only `initial_hidden` and `policy_step` are called,
  with `{"grid", "vec"}` of the learner layout. Any update entry point raises.
* Verifier outputs go only to an evaluator-private directory (mode 0600), and any learner-readable root is refused.
  The verdict is returned only to the evaluator caller. In strict-discovery experiments no API passes it to a learner.
* The calibration's privileged adversaries obtain hidden information only by reading the evaluator's call stack at
  trace time. This emulates an in-process leak; the engine offers no such interface, and the leak test detects it.
  In-process verification of Track A learners is procedural isolation, as in L1-C and L4-T. A jailed verifier role is
  open issue O2.

## 11. Scoring saved checkpoints (`scoring.py`; WS-EXP Phase 2, R1)

```
from crucible6.discovery import scoring
out = scoring.score_checkpoints(
    learner_id="ppo_rnn", factory=make,            # factory(cfg, seed) -> a fresh initialised v5 Learner
    checkpoints={0: b"...", 1: b"...", 2: b"..."}, # learner seed -> checkpoint bytes, all at ONE training step
    checkpoint={"id": "u00100", "transitions": 1_000_000, "previous_transitions": 300_000},
    types=("intake", "thermal", "ignition", "mixing", "catalysis"),
    held_out=scoring.HeldOut(start=6000, n_worlds=32, exclude_seeds=training_world_seeds),
    out_dir=".../discovery", architecture_commit="<sha>")      # full=False: stop at the first failing check

python -m crucible6.discovery.scoring --factory pkg.module:make --ckpt 0=PATH --ckpt 1=PATH \
    --checkpoint-id u00100 --transitions 1000000 --previous-transitions 300000 --learner-id ppo_rnn \
    --types intake thermal --start 6000 --worlds 32 --exclude-seeds train_pool.json --out DIR
```

* Input: one checkpoint per learner seed at the same training step (at least 2 seeds, else every verdict is
  INCONCLUSIVE), a factory of fresh learners, and a held-out world block of gen.disc's val / test-novel splits. The
  call refuses any world whose requested or used seed is in `exclude_seeds` (the training pools). WS-DX development
  and calibration use the val / test-novel blocks 0-63, 200-231, 500-899, 2000-2031, 3000-3127 and 4000-4031 and the
  train blocks 40-47, 200-231, 880-963 and 5000-5127; use another block (e.g. 6000 +) for Phase 2.
* Arms: a learner with a fused core (PPO, random, frozen, WS-WM, curiosity) runs fused; CAM runs on the object path
  with `object_episodes` (default 1) episodes per world. The frozen control is the factory's initial weights of the
  same seeds unless `frozen_checkpoints` are given.
* D3 per type (section 4.4); D1 / D2 per type in context (section 4.6) when APPLICABLE, else an UNAVAILABLE outcome
  with its reason (never a failure).
* Records (registry.py): per (type, level) a candidate, its verification outcome (verified, rejected, inconclusive,
  duplicate, not_testable) and, when VERIFIED and the law is not yet verified for the learner, a verified record. The
  only timing is the checkpoint interval (previous_transitions, transitions]: `verification_interval`,
  `timeline.first_competent_checkpoint`; `first_observed_transition` stays null (no discovery time inside an interval
  is claimed). Each checkpoint's verdict is computed with a scratch registry, so a learning curve gets a verdict at
  every checkpoint while the main registry keeps one verified record per (learner, law).
* Output: `scoring_<learner>_<checkpoint>.json` (per type and level: verdict, failed checks, per-check statuses, the
  candidate's and the random arm's caused rates, evidence paths) and the registry.
* Cost (development timing, 2 logical CPUs, 32 worlds, full=False): a fused learner that fails reproducibility costs
  about 1 minute per type; a passing one about 3-5 minutes (interventions, two generalization sets, the leak test);
  CAM about 4 minutes per type at 1 episode per world.

## 12. Layout-level dependence (C6-SCI-3) in the discovery statistics (R1)

The natural-mode failure of C6-SCI-3 (D6-55, D6-61, D6-62) was a pooled test that treated clustered cases as
independent. Every WS-DX statistic is now stated with its unit:

| statistic | unit | how |
|---|---|---|
| D3 reproducibility, generalization (both sets), retention (`verifier.compare`) | the WORLD (one generated layout) | a world's E episodes x A agents are averaged into one value per (seed, world) before any test; the hierarchical bootstrap resamples worlds with one draw shared by every arm (paired by world) and seeds per arm; the per-world rule counts worlds; each output has a `unit` block and `largest_world_share_of_excess` |
| D3 learner-level interventions (`vanish_test`) | the world | the same bootstrap over the candidate, the intervened run and the random arm |
| D3 utility | the world | as reproducibility |
| D1 / D2 in context and first-observation | the world | per-world metrics (AUC, discrimination, neg MSE) averaged over the world's slots, probes and queries; the same bootstrap |
| calibration and power rates (`disc_study.summary`, `predictive_study`) | the world SET (type x replicate) | per-case rates are Clopper-Pearson over replicates (independent sets); pooled rates also get a cluster bootstrap over the world sets, since the cases of one replicate share worlds |
| candidate detector, action-effect lift (`candidate_detector`) | screening only | its pooled actor-tick binomial is labelled "screening only"; a world-level sign test (`p_world_sign`) is reported beside it. Candidates are never evidence |
| discovery-efficiency statistics (section 9) | the learner seed, then world sets | two-level cluster bootstrap |

Family A worlds are independent draws: each world's terrain, deposits and law come from its own seed (gen.disc
`base_state`, `design`), so the world is the layout. A world and its variants (nuisance, knockout, role twin) share a
layout; they are never pooled into one test.

**What is not yet shown, and the proposed validation (for an independent review before any natural-condition
claim).** The bootstrap's nominal size assumes exchangeable worlds; it has not been measured on real banks.
Proposal (not built; about 6-10 CPU-hours on this lane):
1. Reference bank: 512 fresh worlds per type from a block disjoint from every development block; per world and
   seed, the caused rates of random (E = 4, 5 seeds), WAIT-only, the contingency replay and the weak-positive family
   obs_only x p on a grid of p.
2. Claims set from the bank, before any resampling: per type, p0 (excess over the strongest chance control 0, the
   null), p1 (excess exactly the margin, the boundary, by interpolation on the grid), p2 and p4 (2x, 4x the margin);
   include the layouts where metabolic heat raises the chance rates (thermal, ignition) and report their share.
3. Empirical size: 2,000 banks of W = 32 worlds subsampled without replacement from the 512; run the exact decision
   rule (reproducibility, learner-level interventions, both generalization parts) on each; size = P(VERIFIED at p0 or
   p1). Bar: <= 5% at the boundary (the rule's one-sided alpha; the intersection-union over controls is conservative),
   <= 1% at p0, per type; power and the INCONCLUSIVE share at p2 and p4.
4. Concentration: the same with banks drawn to over-represent high-chance layouts (the worst 10% by random rate),
   checking that `largest_world_share_of_excess` and the 50%-of-worlds rule keep the size.
5. The same procedure for in-context D2 (discrimination) with the reference predictor masked to target
   discriminations 0.5, 0.55, 0.6, 0.7.
6. An independent re-review of the code and results (WS-REV) before any claim from the learner's own trajectories
   (untargeted, natural-condition candidates) uses a WS-DX statistic as evidence.

## 13. Open issues (rulings D6-90 / the lead's message of 2026-12-08 noted)

* O1. **Sealed sets.** The approved location is `/root/.crucible6_sealed/disc/<experiment-id>/`. Sets are minted only
  by an evaluator script at registration time, with the commitment recorded in the registry before scoring (the L4-T
  procedure). Nothing has been minted; Phase 2 starts as a development pilot.
* O2. **Jailed verification:** deferred by the lead. In-process verification plus the leak test is accepted for
  development pilots; it is an open item before confirmatory claims that need it.
* O3. **Discovery families.** D3 exists for Family A (section 4.4). Families B and C need declared metrics and lab
  interventions:
  * B: the two-variable controls in the records already give the null arms;
  * C: the chain's terminal credit is the primary manifestation, and stage events give intermediate reproduction.
* O4. **No non-privileged D1 / D2 positive.** No Crucible learner has passed L2's P (D6-83 / D6-87), and no trained
  reward model has been scored (section 8.5). The calibration covers the decision rule, the controls and the leak
  test only.
* O5. **D4 and D5** are tested on synthetic evidence only.
* O6. **v5 integration.**
  * Done:
    * fused cores through FrozenView;
    * object-path learners (`ObjectArm`, `rollout.run_object_episode`, exercised with CAM-baseline);
    * `levels.applicability`;
    * the partial detector record from `EvaluatorRecord`.
  * WS-LI is adding an evaluator-side event stream (`crucible6/evaluator-stream/v1`, field names from
    `discovery/rollout.py`). I asked them on 2026-12-08 for:
    * a per-agent `disc_agents [T, B, A]` output, recorded from `disc_metric.attributed_detector`;
    * a knowledge-state hash that excludes episode state.
  * Until that stream lands, object-path verification rebuilds learners from checkpoint bytes, so a learner's own
    checkpoint is never touched.
* O7. **Power.** The decision rule detects effects of twice the margin unreliably at 32 worlds with few agent-episodes
  per world (section 8.4). Family A therefore runs 4 episodes per world; a confirmatory experiment should size W from
  section 8.4.
* O8. **Observation-space predictions on v1 families**: DONE in R1 for history-conditioned point predictions
  (`predictive.py`, section 4.6; WS-WM obs_mean). Probability outputs (`probs`) on Family A are still not scored.
* O9. **CAM D1 on Family A.** The on-policy mode (section 4.7) is built and unit-tested with a species-blind test
  double; it has no calibrated positive (a learner whose reward predictions track the carried species in context) and
  only A-intake has a mechanism-deciding reward readout.
* O10. **C6-SCI-3 empirical size** of the D3 rule on real banks: proposed in section 12, not run.
* O11. **Metabolic-heat passive path** in Family A thermal / ignition (section 4.4): a WS-FAM admission question
  (admission D1 removes agents); the verifier handles it with the learner-level ablation.

## 14. Amendments for confirmatory use (lead, D6-111, 2026-12-09)

These amend the sections named. The earlier text stays as written for development use and for reproducing earlier
outputs.

* **A1 (section 9, discovery time).** A D3 verdict needs at least two learner seeds and is a statement about an ARM,
  so a per-seed time to first verified D3 does not exist. For confirmatory use, the discovery time is the arm's
  first VERIFIED checkpoint on the declared checkpoint grid, interval-censored between grid points and right-censored
  at the budget. A discovery claim stands only if the arm, re-trained from scratch with fresh seeds to that
  checkpoint, is VERIFIED again on an independent sealed confirmation block (D6-106 rulings 1-2). The per-seed
  Kaplan-Meier of section 9 remains a descriptive development tool.
* **A2 (O1, sealed sets and order).**
  * Salt commitments are made before any run.
  * Evaluation blocks are minted only after primary training ends and every kept checkpoint's hash is committed in a
    pushed manifest. Confirmation blocks are minted only after confirmation re-training.
  * Training is refused once a role's minting marker or receipt exists, and a mint is refused while any training
    lock of that role is held.
  * The scorer checks every scored checkpoint against the manifest recorded in the mint receipt, and every salt
    against the registered commitment.
  * Implemented in `experiments/discovery/phase3/guards.py` and `p3_seal.py` (D6-106, D6-108, D6-110, D6-111).
* **A3 (O2, isolated verification) is resolved for confirmatory use.**
  * During verification and frozen evaluation, learner code runs in a separate process: a fresh `python -I`
    interpreter (never a fork) with a whitelisted environment, restricted by Landlock and by seccomp (no sockets, no
    signals to other processes, no ptrace, no SysV IPC).
  * It receives only LEARNER_BATCH_KEYS observations, the per-tick sampling subkey, checkpoint bytes, the training
    configuration and its own arm spec.
  * The path is bit-equivalent to in-process verification (D6-108, D6-110; 0 mismatches in every configuration
    tested, including a VERIFIED verdict). The equivalence evidence is regenerated at the registration commit, and
    registration is refused without it.
  * Residual, disclosed: `stat()` of a guessed path reveals existence, not content. Implemented in
    `discovery/o2.py` and `learners/remote_*.py`.
* **A4 (DISC_D3 version).** Confirmatory D3 scoring uses DISC_D3 v3 (sha 0c94adfd…, section 8.10). In lead numbering,
  v1 is the declaration whose own string reads "disc-d3/v2 (R1)" (D6-102, D6-106).
* **O10** is CLOSED for the Phase 3 scope (D6-107, D6-110): WS-STAT rounds 2 and 5, independently reviewed, at
  W = 64 with S = 5 and S = 6. It stays open for other families and designs.
* **O11:** under DISC_D3 v2/v3 the heat attribution credits no passive heating (D6-102), and Family A v2 removes the
  passive heat path in the worlds (D6-101).
