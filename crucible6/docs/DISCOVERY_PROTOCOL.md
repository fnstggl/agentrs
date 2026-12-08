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
| intervention | from the record, on every fresh world (`lab_interventions`): do(cause) = WS-FAM's privileged plan from state0, which must manifest; do(null) = its control, with the heat, release or REACT replaced by WAIT, which must not; do(cause removed) = the cause species (X; the catalyst C for catalysis) removed from every cell and carry, with the plan executed on a distractor instead, which must not. A claim whose law is not the family's mechanism law is checked with the generic action-effect lab and fails if its cause is wrong |
| generalization | the test-novel split: region B mechanisms, structural signatures in the other half under gen.disc's development salt |
| attribution | beats frozen and random, plus the leak test on ROLE TWINS (`role_twin`). The hidden law's cause species is exchanged with a distractor in the reaction row and in the record's roles and plan. Deposits, terrain and agents are unchanged, so observations are identical until the law manifests. A policy reading the hidden law (WS-FAM's privileged controller, which reads the record) acts differently before any observation differs |
| utility | intake only, the one type the intake signal rewards: net credited chemistry CI95 > 0. Family A intake worlds have one exothermic law, so net chemistry is never negative and this check is weak there. For thermal, ignition, mixing and catalysis it is NOT_APPLICABLE and not gating: their reproduction is non-reward-driven |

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
  WAITing.

### 4.5 D1 / D2 through v5 capabilities (`capability_scoring.py`)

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

Results are filled in from `disc_calibration.json` after the run (section 8.6).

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

Results are filled in from `capability_calibration.json` after the run (section 8.6).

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

## 11. Open issues (rulings D6-90 / the lead's message of 2026-12-08 noted)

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
* O8. **Observation-space predictions on v1 families** (a Family A query set for `probs` outputs, e.g. WS-WM's
  `predict_future`): not built. M4 families use evalx.l2.
