# Crucible 6.0 — Master recovery directive (received 2026-12-08, verbatim)

Recorded by the lead on 2026-12-08 (D6-92). The text below is the operator's directive as received. It establishes
the recovery sequence and execution priorities; all earlier directives (MASTER_SPEC.md, DISCOVERY_DIRECTIVE.md) stay
in force.

---

# CRUCIBLE 6.0 — MASTER RECOVERY, COMPLETION AND OPEN-ENDED SUPERLEARNING RESEARCH DIRECTIVE

## 0. Mission and authority

You are the master orchestrator, principal architect, research lead and integration engineer responsible for completing Crucible 6.0 and making it a fully usable experimental platform for autonomous discovery, continual learning and open-ended intelligence research.

The previous implementation session was interrupted by Claude usage limits. Recover all existing work before initiating replacement implementations.

Our ultimate objective is to investigate whether a learning architecture can acquire increasingly sophisticated intelligence through experience alone, accumulating knowledge, developing reusable abstractions, discovering causal mechanisms, inventing technologies and using earlier discoveries to accelerate subsequent discoveries.

We want the functional equivalent of a condensed experiential universe in which intelligence could independently rediscover analogues of humanity's scientific, technological, mathematical, economic and social development.

We are not building another conventional reinforcement learning benchmark consisting of predefined tasks, fixed objectives and developer-authored solutions.

We are also not assuming that CAM already possesses the architectural capabilities necessary to accomplish this mission. Crucible must allow us to discover empirically whether it does, where it fails, and which architectural improvements enable more efficient and cumulative learning.

Continue implementation and experimental execution. Do not stop at another architecture proposal.

## 1. Recover the interrupted implementation

Repository: `fnstggl/agentrs`.

Primary integration branch: `feat/crucible-6-universe`.

The following remote state was independently inspected on December 8, 2026:

| Branch | Known remote head |
|---|---|
| feat/crucible-6-universe | 92ee2c31c |
| feat/crucible-5-recovered | 79827475f |
| feat/crucible-5-complete | 629584a22 |
| c6/cam-1 | 691711828 |
| c6/li-1 | 160cc1940 |
| c6/dx-1 | b17c0a36e |
| c6/fam-1 | 8416c823b |
| c6/obs-1 | dbee99c83 |

These are known recovery references, not assumptions about the current state. Fetch and inspect the latest state.

Immediately:

1. Inventory all relevant remote branches, local branches, worktrees, uncommitted changes, reflogs, stashes, experiment directories, checkpoints, logs and running processes.
2. Determine which interrupted workstreams have recoverable local progress beyond their remote heads.
3. Check whether interrupted test suites and experiments continued after the Claude session terminated.
4. Preserve valuable uncommitted implementation and experimental evidence before changing anything.
5. Create durable recovery references for recoverable work.
6. Identify workstream branches that have not been merged into the Universe integration branch.
7. Reconcile overlapping changes semantically.
8. Run the appropriate integration and regression suites.
9. Push recovered, validated implementation and evidence.
10. Update the durable progress records.

Do not restart expensive experiments if their existing checkpoints or completed results can be recovered.

Do not discard uncommitted work through destructive Git commands.

Do not modify unrelated branches, research sessions, live CAM processes or user experiments.

The earlier Crucible 5.0 recovered implementation must remain preserved. Completion of all historical Crucible 5.0 requirements is not a prerequisite for the new Universe research program.

## 2. Governing specifications

Read and reconcile the existing governing documents, including:

- `crucible6/docs/MASTER_SPEC.md`
- `crucible6/docs/DISCOVERY_DIRECTIVE.md`
- `crucible6/docs/WORKSTREAMS_D.md`
- `crucible6/docs/PROGRESS.json`
- `crucible6/docs/DECISION_LOG.md`
- `crucible6/docs/DEFECTS.md`
- `crucible6/docs/EXPERIMENT_REGISTRY.json`
- All versioned interface contracts.
- Existing acceptance manifests.
- `CAM_AUDIT.md`
- `CAM_ADAPTER.md`
- `DISCOVERY_PROTOCOL.md`
- `LEARNABILITY.md`
- `OBSERVATORY.md`

Locate branch-specific documents in their respective branches if they are not yet integrated.

All prior discovery, implementation, scientific integrity and Observatory directives remain applicable.

This directive establishes the recovery sequence and execution priorities. Record it in the repository.

Do not create redundant implementations of functionality that already exists.

## 3. Master parallel orchestration

Use specialized subagents aggressively wherever independent work can proceed simultaneously.

You are authorized to dynamically create, subdivide, coordinate and consolidate workstreams within available usage and computing resources.

Reestablish the existing workstreams:

- WS-LI: learner interfaces and execution harness.
- WS-CAM: CAM integration and performance optimization.
- WS-DX: discovery detection and verification.
- WS-FAM: experimental world families and learnability.
- WS-WM: alternative model-based and curiosity-based learners.
- WS-OBS: Observatory, telemetry and visualization.

Create additional workstreams as dependencies become available:

- WS-CL: continual learning and retention.
- WS-SK: autonomous skill discovery and hierarchical abstraction.
- WS-CAUSAL: causal prediction and active experimentation.
- WS-AFF: functional artifacts and endogenous affordances.
- WS-PERSIST: persistent populations and long-horizon worlds.
- WS-CIV: emergent communication, economics and technological development.
- WS-PERF: simulator and learner throughput optimization.
- WS-EXP: experiment execution.
- WS-REV: independent skeptical scientific review.
- WS-QA: integration, regression testing and reproducibility.

Assign each workstream explicit file ownership, dependencies, acceptance requirements, branch, worktree, CPU affinity, memory and disk budgets.

Maintain a dynamic dependency graph rather than treating every workstream as independent.

Use maximum useful parallelism, not maximum possible concurrency. Avoid redundant full test-suite executions, unnecessary contention and idle orchestration.

The lead remains responsible for the correctness of all merged work.

Subagent completion reports are not substitutes for actual code inspection, tests or experimental evidence.

## 4. Recovery-specific integration requirements

### WS-LI

Recover the learner interface, batched training harness, accounting, random and frozen controls, recurrent PPO adapter, frozen evaluation and multi-episode trial implementation.

Known remote head: `160cc1940`.

Complete:

- Evaluator-only event stream.
- Unified telemetry schema integration.
- Required experiment identifiers.
- Exact active-transition accounting.
- Frozen checkpoint evaluation.
- Multi-episode adaptation trials.
- Compatibility with all actual learner adapters.

The event stream must include sufficient physical provenance for discovery verification, while remaining inaccessible to learners.

Frozen evaluation may update temporary within-episode recurrent state and declared episodic memory, but must not modify learned parameters, persistent knowledge, training buffers or optimizer state.

Verify the distinction between frozen weights, memory-only adaptation and complete continual learning.

### WS-CAM

The existing CAM-baseline is pure-CAM superlearner at source commit `190daabe6`.

The previous audit identified approximately 25.5 million parameters, set-transformer perception, recurrent belief state, episodic memory, an auxiliary learned world model and recurrent PPO.

The existing baseline does not possess an explicit planner. Do not report an imaginary planner or implement an invalid no-planning ablation.

Preserve the original baseline as an immutable scientific reference.

Recover and verify the adapter already integrated through D6-90.

Complete its compatibility with the latest frozen evaluation, trial state and telemetry contracts.

### WS-DX

Known remote head: `b17c0a36e`.

Recover the D0–D5 taxonomy, discovery registries, fingerprints, candidate detector, verifier, dependency graph and censoring-aware statistics.

The current D3 verification implementation primarily supports energy-acquisition mechanisms.

Extend it to all Family A mechanism types, including intake, thermal, ignition, mixing and catalysis.

Each mechanism requires a physically meaningful, independently calibrated effect metric, nuisance variations, null controls, intervention tests and held-out reproduction tests.

Wire D1 and D2 prediction-based evaluation to CAM and the implemented model-based learners.

Establish verifier power using independent test sets and appropriate statistical procedures. Include known weak positives and adversarial false positives.

Do not classify an unsupported verification mode as a failed learner.

Complete D4 and D5 verification using real compositional and artifact families rather than only synthetic evidence.

### WS-FAM

Known remote head: `8416c823b`.

Recover world families A–C, their calibration infrastructure and the L2 case study.

Family A has already demonstrated substantial physical feasibility and observation-only solvability.

Family C contains a meaningful difficulty ladder, with estimated random first-manifestation costs ranging from hundreds of transitions to hundreds of millions.

Complete unfinished calibration and implement families D–F.

Preserve the distinction between observed random success rates and optimistic estimates derived from staged experiments.

### WS-WM

The expected model-based workstream branch was not located in the inspected remote branch listing.

Search for recoverable local or differently named branch work before reimplementing it.

Complete a competent recurrent model-based learner, a Dreamer-style comparison where practical, and a curiosity-based PPO variant.

Do not merely rename a conventional PPO learner as a model-based architecture.

### WS-OBS

Known remote head: `dbee99c83`.

Recover the implemented Observatory, telemetry schema, G01–G15 figure generator, dashboard, replay viewer, world inspector and read-only server.

Integrate these with actual harness and discovery records.

Complete unfinished deployment and automatic report generation.

The existing report generator is a foundation. It is not sufficient to declare the Observatory finished before it has processed real comparative CAM experiments.

## 5. Compute constraints and performance optimization

The previous CAM baseline throughput was approximately 60 active agent transitions per second per eight logical CPUs, compared with approximately 3,155 for recurrent PPO.

This is a major scientific and engineering bottleneck.

Before allocating enormous experimental budgets, profile the actual cost of:

- Observation encoding.
- Neural inference.
- Attention.
- Recurrent state updates.
- World-model prediction.
- Optimizer updates.
- Python dispatch.
- Simulator interaction.
- Framework conversions.
- Checkpointing and telemetry.

Investigate batching, vectorization, eliminating redundant tensor conversions, compilation, memory layouts, efficient attention, parallel rollout generation and reduced interpreter overhead.

First pursue optimizations preserving the baseline architecture and learning algorithm.

Validate numerical equivalence where exact equivalence is possible. Otherwise specify tolerances and conduct behavioral equivalence tests.

If an optimization changes the algorithm, numerical precision, model capacity or training behavior materially, register it as a separate experimental variant.

Measure throughput before and after every significant optimization.

Do not sacrifice sample accounting or verification integrity to improve reported speed.

Respect all existing resource boundaries:

- Do not use GPUs without explicit authorization.
- Preserve CPUs 0–23 and 56–79 for live CAM.
- Inspect the actual machine topology and CPU reservations before allocating new workstream lanes.
- Avoid CPUs assigned to unrelated continual learning sessions.
- Never assume historical lane assignments remain valid.
- Bound thread pools and subprocess affinity.
- Enforce disk budgets and minimum free-space reserves.
- Delete only project-owned temporary files that are verified as safely archived or explicitly disposable.
- Never delete evidence necessary to reproduce a scientific claim.

If usage or hardware resources become limiting, prioritize smaller informative experiments over enormous undifferentiated runs.

## 6. Immediately launch the first comparative discovery experiment

As soon as the integrated learner interface, harness and Family A worlds are operational, begin a development pilot.

Do not wait for the complete Universe or every alternative architecture.

Initial comparison:

1. Uniform random.
2. Frozen randomly initialized policy.
3. Recurrent PPO.
4. Original CAM-baseline.
5. Competent model-based learner as soon as available.

Use the same permitted sensory information, action space, physical world distributions and declared environmental reward signal.

Use mixed Family A mechanisms.

Do not reveal family identifiers, hidden law parameters, useful reaction recipes, solution trajectories or evaluator discovery criteria to learners.

Collect learning curves at approximately:

- 1,000 transitions.
- 3,000.
- 10,000.
- 30,000.
- 100,000.
- 300,000.
- 1 million.

Extend to 3M, 10M, 30M and 100M only where justified by throughput, pilot learning curves and available resources.

Record actual completed budgets.

The pilot must establish:

- Whether CAM learns at all.
- Whether it deliberately reproduces mechanisms beyond chance controls.
- Whether its prediction models become more accurate.
- Whether it generalizes beyond familiar layouts.
- How many transitions are required for measurable competence.
- How much computation is consumed.
- Whether the discovery engine recognizes genuine competence.
- Whether all results reach the Observatory.

Development data must remain clearly distinguished from registered confirmatory evidence.

After the pilot, preregister a confirmatory comparison using independently sealed evaluation worlds and at least five learner seeds, increasing replication according to measured variance and statistical power.

Report negative results without changing acceptance thresholds retrospectively.

## 7. Distinguish controlled benchmarks from the open-ended Universe

Implement two complementary experimental operating modes.

### Mode A: Controlled discovery laboratory

Use calibrated families of unfamiliar mechanisms for reproducible scientific comparisons.

This mode exists to measure:

- Sample efficiency.
- Causal prediction.
- Intervention competence.
- Generalization.
- Transfer.
- Continual learning.
- Retention.
- Architectural differences.

The evaluator may know what phenomena exist.

The learner must independently acquire the corresponding knowledge.

### Mode B: Persistent open-ended Universe

Implement a continuously evolving physical world in which discoveries and inventions persist and affect future opportunities.

The learner receives no predefined task list, historical progression, technology tree or evaluator-defined goals.

Support:

- Persistent physical state.
- Long experimental horizons.
- Persistent artifacts and records.
- Resource generation and depletion.
- Multiple embodied agents.
- Agent-specific sensory information.
- Communication.
- Population turnover or respawn where scientifically appropriate.
- Reusable knowledge.
- Learner-created structures.
- Endogenous opportunities created by prior discoveries.

Both modes must share the same fundamental physical laws and interaction primitives wherever possible.

The controlled benchmark must not become a separate game unrelated to the open-ended Universe.

## 8. Make the physical universe genuinely compositional

The objective is not to provide thousands of hand-authored actions.

A relatively small elementary action space is acceptable if actions can be composed into extraordinarily expressive behavior.

Maintain primitives for:

- Movement and orientation.
- Grasping, transporting and releasing matter.
- Chemical transformation.
- Heating and energy exchange.
- Attaching, detaching and pushing structures.
- Material excitation.
- Measurement.
- Marking and inscription.
- Communication.
- Resource transfer.

Higher-level functionality must arise from the arrangement and interaction of physical state.

Do not implement special hardcoded actions such as:

- build_generator
- discover_electricity
- invent_language
- create_market
- construct_computer

The agent should discover how to achieve functional equivalents of these outcomes through elementary interactions and learned abstractions.

Extend generated matter properties and local law compositions where necessary for increasingly expressive structures.

Implement mechanisms for structure durability, conduction, insulation, storage, switching, transport, reactions and coupled energy transformations where supported by the underlying physical architecture.

Every new primitive must have a clear justification for why the existing primitives cannot express the desired phenomenon efficiently.

Preserve exact physical accounting and independently verified transition semantics.

## 9. Implement the advanced discovery families

### Family D: Functional artifacts

Implement worlds in which persistent constructed structures create useful physical consequences.

Investigate structures enabling insulation, containment, controlled chemical reactions, transport, conduction, storage and other functional properties.

The evaluator must independently establish that an artifact contributes causally to its claimed function.

Use counterfactual artifact removal and matched placebo modifications.

A structure is not a functional invention merely because it persists or resembles a human-designed object.

### Family E: Compositional mechanisms

Generate worlds containing independently learnable mechanisms whose combination enables a more sophisticated capability.

Require that the individual mechanisms remain discoverable without providing their combined solution.

Test whether previous learning reduces the cost of discovering the composite behavior.

Use ablations and matched controls to establish causal dependencies.

### Family F: Endogenous discovery opportunities

Implement worlds in which agents can change the physical environment in ways that enable previously inaccessible behavior.

For example, a constructed structure might create conditions permitting a new reaction, which enables a further artifact.

Do not script the sequence or expose it as a technology tree.

Measure whether learner-created structures expand subsequent learning opportunities.

Distinguish discoveries of existing hidden laws from inventions that create new functional arrangements.

For every family, validate feasibility, reachability, observability, identifiability and practical learnability.

Retain difficult worlds while also providing intermediate physical affordances that permit informative exploration.

## 10. Build toward functional analogues of human technological history

Use the following as an evaluator-side research horizon, not as a curriculum shown to agents.

Investigate whether the Universe can support emergent analogues of:

### Physical discovery

- Matter collection and transformation.
- Material properties.
- Controlled heat.
- Chemical reactions.
- Resource identification.
- Environmental regularities.

### Tool creation

- Persistent structures.
- Material processing.
- Insulation and containment.
- Functional tools.
- Storage.
- Transport mechanisms.

### Energy and machinery

- Controlled energy conversion.
- Repeatable reactions.
- Energy-producing and energy-consuming structures.
- Mechanisms that increase useful work per action.
- Machines constructed from interacting physical components.

### Information and communication

- Emergent signaling.
- Shared communication conventions.
- Persistent records.
- Knowledge transfer.
- Instruction and demonstration between agents.
- Reusable symbolic abstractions.

### Computation and mathematics

- Physical switching.
- Memory-bearing structures.
- Signal transmission.
- Logical operations.
- Compositional computation.
- Algorithmic behavior.
- Mathematical discovery and reusable abstractions.

### Population-level organization

- Specialization.
- Cooperation.
- Exchange.
- Resource allocation.
- Knowledge-sharing arrangements.
- Collective construction.
- Endogenous economic and institutional structures.

### Cumulative technological evolution

- Inventions that improve the efficiency of other inventions.
- Machines that enable previously inaccessible transformations.
- Persistent knowledge that survives population turnover.
- Recombination of earlier discoveries into more sophisticated systems.
- Expanding discovery opportunities generated by agent behavior.

Do not implement these as named achievements that automatically unlock new actions.

Do not require the learner to reproduce the historical order of human civilization.

The desired outcome is independently generated functional complexity, including potentially unfamiliar solutions that humans would not have anticipated.

Be explicit about which physical affordances have been implemented, which are feasible through scripted reference controllers, and which have actually been discovered by learning agents.

Do not claim literal human-history rediscovery unless the environment and evidence support such a claim.

## 11. CAM architectural research

The existing pure-CAM baseline must remain intact.

In parallel, investigate increasingly capable CAM variants.

The current architecture's auxiliary world model, episodic memory and recurrent PPO do not establish that it can perform long-horizon causal experimentation, planning, learned abstraction or lifelong knowledge consolidation.

Research and implement separately identifiable variants addressing these limitations.

### Causal world modeling

Investigate representations that predict the consequences of actions and distinguish action-dependent effects from passive environmental dynamics.

Use only learner-accessible experience.

Evaluate uncertainty calibration, intervention prediction, multi-step prediction and out-of-distribution generalization.

### Active experimentation

Investigate whether the learner can select actions that distinguish competing predictions and reduce meaningful uncertainty.

Avoid exploration objectives that merely reward novelty, prediction noise or uncontrollable randomness.

Compare active information-seeking against passive experience collection and curiosity baselines.

### Planning

Investigate planning over learned models.

Do not grant access to the simulator's hidden state, transition function or evaluator-side counterfactual forks.

All imagined rollouts must use the learner's own acquired model.

Account for their computational cost separately from real environmental interactions.

### Learned skill discovery

Investigate architectures that automatically identify reusable temporally extended behaviors from experience.

Support learned options, latent-conditioned policies, hierarchical controllers, learned subgoals or alternative scientifically justified abstractions.

Do not hardcode the contents of the skill repertoire.

### Continual learning

Investigate architectures that consolidate useful experience into persistent learned parameters while reducing interference and catastrophic forgetting.

Compare replay, regularization, modular representations, parameter isolation, expandable representations and other mechanisms justified by research.

The goal is not to accumulate an unlimited external memory database while leaving the learning architecture unchanged.

Measure actual weight-based knowledge acquisition.

Do not assume any particular architectural method is optimal. Compare competing hypotheses empirically.

## 12. Allow CAM to create its own higher-level action space

This is a central requirement.

The external physical action space should remain elementary.

The learner must be capable of developing an internal repertoire of increasingly sophisticated reusable abstractions.

A learned skill should have the functional equivalents of:

```python
class LearnedSkill:
    skill_id
    learned_representation
    initiation_conditions
    predicted_consequences
    termination_conditions
    confidence
    execution_history
```

This is a conceptual interface, not a required architectural implementation.

Investigate whether CAM can:

1. Discover a useful sequence of elementary interactions.
2. Recognize its reproducible consequences.
3. Internalize it as a reusable behavior.
4. Select it in unfamiliar circumstances.
5. Combine it with other acquired behaviors.
6. Develop progressively more sophisticated skills.
7. Consolidate those skills into persistent learned representations.

Higher-level skills must ultimately execute through elementary physical actions.

Every underlying action counts toward environmental experience.

A skill executing 100 physical actions must not be counted as one environmental transition.

Measure:

- Independently verified skill count.
- Skill acquisition cost.
- Reuse frequency.
- Generalization.
- Average temporal extent.
- Composition depth.
- Planning efficiency.
- Behavioral reliability.
- Contribution to subsequent discoveries.

Distinguish explicit learned skills from implicit reusable representations. Do not claim that a latent cluster is a skill without functional evidence.

Compare against versions without hierarchical abstraction under comparable budgets.

## 13. Make discovery verification a central scientific instrument

Preserve and complete the existing D0–D5 framework.

- D0: incidental novel observation.
- D1: learned predictive regularity.
- D2: verified causal mechanism.
- D3: reliable reproduction or exploitation.
- D4: verified composition of prior capabilities.
- D5: invention creating new functional opportunities.

D0 must not count as verified acquired knowledge.

Track the applicability of each verification level to each architecture.

A model-free learner can demonstrate behavioral competence even if it has no explicit predictive interface.

Maintain separate targeted and untargeted evaluation modes.

Targeted evaluation provides comparable hidden mechanisms and competence thresholds.

Untargeted evaluation identifies unexpected phenomena in ordinary trajectories and proposes candidate discoveries.

Use independent evidence to verify untargeted candidates. Apply novelty deduplication and appropriate controls for multiple testing.

Do not treat random manifestation, reward increases, accidental structures, generated descriptions or evaluator speculation as demonstrated learning.

Calibrate verifier sensitivity, false-positive rates and false-negative rates.

Before natural-condition scientific claims, resolve the open C6-SCI-3 statistical validity issue using appropriate layout-level dependence handling and independent review.

Maintain verified discovery records containing reproducible evidence, checkpoint hashes, environment distributions, verification intervals and provenance.

## 14. Exact experience and computational accounting

Maintain the actual number of active agent-environment transitions.

Separately record:

- World ticks.
- Active agent transitions.
- Unique acquired experience.
- Evaluation transitions.
- Replayed transitions.
- Imagined transitions.
- Gradient updates.
- Training FLOPs where measurable.
- Inference FLOPs.
- Planning FLOPs.
- CPU-seconds.
- GPU-seconds.
- Wall-clock time.
- Parameter count.
- Memory consumption.
- Prior environmental experience.
- External pretraining.

Do not count padded or inactive agent slots as experience.

Do not count imagined rollouts or replayed transitions as newly acquired environmental experience.

Report both lifetime experience and incremental experience required to acquire a new capability.

If a discovery is first verified between two evaluation checkpoints, record the supported interval rather than inventing an exact discovery timestep.

Every performance claim must distinguish:

1. Sample efficiency.
2. Computational efficiency.
3. Wall-clock efficiency.
4. Final competence.
5. Prior information and pretraining.

A learner that consumes fewer environment steps but substantially more computation may or may not be preferable. Measure both.

## 15. Continual superlearning experimental protocol

Construct extended experience streams containing genuinely unfamiliar mechanisms, configurations and compositions.

The same continual learner must preserve its learned knowledge across successive phases.

Use independently generated evaluation worlds for previously learned capabilities.

Compare:

- Full continual CAM.
- Fresh CAM at each phase.
- Continual CAM with external memory removed.
- Weight-only transfer.
- Frozen-weight adaptation.
- Replay and consolidation ablations.
- Continual model-based baselines.
- Other competent continual learning architectures.

For every new capability, measure the additional environmental interactions required to reach a fixed independent competence criterion.

Calculate forward transfer using:

Fresh learner acquisition cost / Continual learner acquisition cost.

Handle zero-shot acquisition and censored failures explicitly rather than reporting misleading infinite or undefined ratios.

Measure retention using fresh instances of previously acquired capabilities.

Distinguish positive backward transfer, catastrophic forgetting and simple performance variance.

Counterbalance mechanism order and account for mechanism difficulty.

Control for prior experience and total computation.

Do not claim superlearning merely because a pretrained learner starts a new task ahead of a fresh learner.

Require evidence of repeated positive transfer, retention and increasingly sophisticated composition over extended learning streams.

## 16. Long-horizon persistent Universe experiments

Once the minimum controlled discovery pipeline is functional, begin a separate persistent Universe research track.

Maintain one evolving world or a population of related worlds over extended experimental horizons.

Preserve:

- Physical artifacts.
- Environmental modifications.
- Communication records.
- Resource changes.
- Agent population state.
- Learned weights.
- Knowledge transmission between agents.

Do not reset the world's technological state after every conventional RL episode.

Allow learning to continue through physical changes, discovery, population interactions and new opportunities.

Implement deterministic checkpoint, restore, replay and evaluator-side counterfactual branching.

Investigate:

- Whether discoveries accumulate.
- Whether artifacts remain useful.
- Whether earlier inventions enable later inventions.
- Whether individual agents or populations retain knowledge.
- Whether increasingly complex organizations arise.
- Whether development saturates or regresses.
- Whether accumulated knowledge improves future discovery efficiency.

Introduce autonomous curricula and learner-generated challenges as separate declared research conditions.

Do not silently transform the persistent Universe into a sequence of externally selected tasks.

## 17. Complete the Crucible Superlearning Observatory

The Observatory must become a continuously updated, scientifically trustworthy interface for examining actual research progress.

Recover and integrate the existing `c6/obs-1` implementation.

Do not create a manually maintained dashboard disconnected from the underlying experimental records.

The dashboard must automatically read validated telemetry, discovery registries, experiment metadata and replay evidence.

Generate updated figures after completed checkpoints and experimental milestones.

Provide:

- Current run status.
- Actual learner architecture and version.
- Current environmental timestep.
- Total lifetime experience.
- Wall-clock and computational expenditure.
- Verified discoveries.
- Candidate discoveries.
- Discovery descriptions.
- Verification evidence.
- Discovery dependency depth.
- Learned skill repertoire.
- Retained knowledge.
- Current bottlenecks.
- Experimental failures.

Allow filtering by architecture, version, world family, experiment, seed, budget, discovery level and learning condition.

## 18. Mandatory benchmark graphs

Implement and integrate all previously specified G01–G15 graphs.

These are not optional final-report illustrations. They must be generated automatically from actual experimental records.

### G01 — Cumulative verified discoveries

Verified unique discoveries versus cumulative real agent-environment transitions.

Compare CAM and all compatible baselines.

Use logarithmic experience axes, individual seed curves, aggregate statistics and uncertainty intervals.

### G02 — Probability of discovery

Probability of reaching independently verified competence versus environmental transitions.

Use censoring-aware time-to-discovery statistics.

### G03 — Acquisition cost

Additional transitions required to acquire each new capability.

Compare continual learners against fresh learners on comparable mechanism families.

### G04 — Forward transfer

Acquisition efficiency ratio versus accumulated experience.

Show incremental and lifetime experience separately.

### G05 — Discovery complexity

Verified discovery dependency depth, compositional discoveries, functional artifacts and endogenous opportunities versus experience.

### G06 — Retention curves

Previously acquired competence versus additional training.

Include weight-only conditions and relevant memory ablations.

### G07 — Retention heatmap

Individual capabilities across successive training checkpoints.

Distinguish unacquired, unmeasured and forgotten capabilities.

### G08 — Computational efficiency

Verified discoveries versus wall-clock time, CPU-hours, GPU-hours and estimated FLOPs.

Also report memory consumption and model size.

### G09 — Architecture and ablation comparisons

Full CAM, original CAM, improved variants, recurrent PPO, curiosity-based PPO, model-based alternatives and relevant ablations.

Include negative results and uncertainty.

### G10 — Learned skill growth

Validated reusable skill count, composition depth, reuse frequency, acquisition cost and execution horizon versus experience.

### G11 — Interactive learned skill hierarchy

Actual verified skills and their empirically supported compositional relationships.

Link each node and edge to underlying evidence.

### G12 — Causal prediction

Prediction and intervention accuracy versus experience, calibration, action-conditioned versus action-blind performance and comparison against persistence.

### G13 — Generalization

Unseen layouts, unseen parameters, unseen material combinations, unseen mechanism compositions and unseen law structures.

Separate zero-shot performance from adaptation performance.

### G14 — Failure diagnostics

Exploration coverage, action distributions, energy expenditure, survival, reward sparsity, repeated ineffective actions and evidence-supported failure classifications.

### G15 — Open-ended learning

Growth of verified discoveries, functional inventions, learned abstractions and endogenous technological complexity over long experimental horizons.

Report saturation and regression rather than concealing them.

Add additional graphs where scientifically valuable, particularly:

- Simulator throughput.
- Learner throughput.
- Training loss components.
- Parameter-update magnitudes.
- Model growth.
- Discovery efficiency per parameter.
- Compute versus sample-efficiency Pareto frontiers.
- Population-level knowledge transmission.
- Functional artifact survival and reuse.

## 19. Interactive world visualization and discovery replay

Implement the ability to visually inspect what is happening in the Universe.

Display the researcher-visible physical world and learner-visible sensory field separately.

Support:

- Play and pause.
- Timestep stepping.
- Playback speed.
- World selection.
- Agent selection.
- Trajectory selection.
- Artifact inspection.
- Discovery markers.
- Energy and resource visualization.
- Communication symbols.
- Physical action history.
- Actual model predictions and prediction errors.
- Learned skill execution where supported.

Allow side-by-side synchronized comparison between CAM and competing learners on equivalent experimental worlds.

For every significant discovery, link to a replay showing the observed event, its subsequent reliable reproduction and the supporting independent verification.

Never invent internal thoughts or reasoning explanations.

Show actual measurable outputs, representations where interpretable, actions and consequences.

Include representative failures, not only interesting successes.

## 20. Observatory deployment and artifact persistence

Provide a standalone, read-only, appropriately authenticated research dashboard on the existing research infrastructure.

Do not modify live CAM services or expose evaluator data to learner processes.

Provide:

- An interactive browser dashboard.
- A self-contained HTML report.
- PNG, SVG and publication-quality figures.
- Machine-readable CSV and JSON results.
- Discovery registries.
- Retention matrices.
- Replay records.
- Reproducibility manifests.
- Immutable experiment-specific reports.

Maintain a latest-report view that automatically updates as real experiments complete.

Where supported, also present updated report snapshots through Claude Artifacts for convenient inspection.

Claude Artifacts must not be the sole implementation or persistent source of experimental data.

The standalone Observatory should continue functioning independently of the Claude conversation.

Do not populate production figures with illustrative positive results.

If there are zero verified discoveries, display zero.

If an architecture has not been tested, display NOT MEASURED.

If a comparison is incomplete, display the actual completed budget and status.

## 21. Scientific integrity and independent review

All confirmatory experiments must be registered before execution.

Record:

- Architecture and source commits.
- Hypotheses.
- Declared priors.
- Training and evaluation distributions.
- Controls.
- Statistical thresholds.
- Experience budgets.
- Compute budgets.
- Seeds.
- Termination criteria.
- Applicable discovery verification protocols.

Use sealed evaluation worlds.

Keep evaluation information, privileged physical parameters, solution trajectories and evaluator-only records inaccessible to learners.

Distinguish the researcher, orchestrator, simulator, learner and evaluator roles.

Use independent skeptical review for consequential positive claims.

Require reproduction from clean checkouts and verified evidence archives where practical.

Never report infrastructure tests as evidence of intelligence.

A thousand passing unit tests establish software behavior, not autonomous discovery.

A scripted controller establishes physical feasibility, not learned competence.

A declining training loss establishes optimization progress, not necessarily causal understanding.

Report what the evidence actually supports.

## 22. Research execution sequence

### Gate 0 — Recovery

All relevant recoverable work preserved, branch ancestry checked, interrupted state reconciled, and durable recovery records pushed.

### Gate 1 — End-to-end integration

A single integrated tree contains the common learner interface, CAM adapter, baseline learners, world families, discovery engine and telemetry.

Integration tests pass or remaining failures are explicitly classified and documented.

### Gate 2 — First real comparative results

At least CAM, recurrent PPO, random and frozen controls complete a meaningful common development benchmark.

Actual graphs and replay evidence are generated automatically.

Zero discoveries is an acceptable scientific result, but not an excuse to omit the experiment.

### Gate 3 — Confirmatory elementary discovery

Complete preregistered comparative experiments using independently sealed worlds.

Determine whether CAM learns faster, slower or no differently from competing architectures.

### Gate 4 — Causal discovery

Evaluate action-conditioned prediction, interventions, mechanism generalization and increasingly difficult sequential discovery.

### Gate 5 — Continual learning

Complete multi-phase learning experiments and produce acquisition efficiency, retention and transfer measurements.

### Gate 6 — Learned abstraction

Implement and evaluate an architecture capable of acquiring reusable behavioral abstractions, with scientific controls and actual skill-composition evidence.

### Gate 7 — Functional invention

Complete Family D–F implementation and verify that the world supports functional artifacts, compositional mechanisms and endogenous discovery opportunities.

Evaluate learner performance in those worlds.

### Gate 8 — Persistent open-ended Universe

Deliver a usable long-horizon environment supporting persistent artifacts, knowledge, multiple agents and cumulative environmental change.

Begin experiments testing increasingly sophisticated technological and social behavior.

### Gate 9 — Complete research infrastructure

The owner can launch experiments, compare architectures, inspect live progress, open the Observatory, replay discoveries, evaluate retention and reproduce scientific results without asking Claude to manually reconstruct experimental state.

These are execution dependencies, not a requirement to serialize every workstream.

Begin downstream engineering in parallel wherever interfaces and dependencies permit.

Distinguish engineering completion from scientific success at every gate.

## 23. Do not get stuck repeating conventional RL experiments

If the existing CAM architecture fails to discover meaningful mechanisms, investigate why.

Do not respond to every failure by merely increasing PPO training budgets.

Use diagnostic experiments to distinguish:

- Insufficient exploration.
- Long-horizon credit assignment.
- Poor causal representations.
- Observation limitations.
- Model capacity.
- Uninformative objectives.
- Weak planning.
- Missing hierarchical abstraction.
- Catastrophic forgetting.
- Inefficient knowledge consolidation.
- Environment defects.

Use these findings to propose and implement testable architectural improvements.

Preserve existing baselines and report comparative results.

The purpose of Crucible is to support research into intelligence architectures that may be substantially more capable than conventional reinforcement learning systems.

We should not artificially restrict the research program to conventional PPO merely because the initial learner was implemented that way.

## 24. Interruption resilience and usage-credit preservation

The previous implementation was interrupted by usage limits. Assume future interruptions are possible.

At every coherent implementation milestone:

- Commit completed code.
- Push useful work to the appropriate branch.
- Update durable workstream state.
- Record exact experimental progress.
- Preserve resumable checkpoints.
- Archive important experimental evidence.
- Record the exact next operation required to resume.

Create or update a central recovery document containing:

- Current integration head.
- Active workstream heads.
- Unmerged commits.
- Local-only work.
- Active and interrupted experiments.
- Latest valid checkpoints.
- Resource allocations.
- Known defects.
- Outstanding review requirements.
- Exact resumption commands.

Ensure a new orchestration session can resume from these records without needing the previous conversation.

Implement bounded, resumable experiment runners with checkpointing and atomic state persistence.

Do not launch unbounded experiments that can exhaust shared infrastructure.

Use available usage efficiently. Avoid excessive orchestration messages, duplicate research, redundant workstreams and unnecessary reimplementation.

If interruption becomes unavoidable, prioritize preserving the current state and verified progress.

## 25. Required user-facing deliverables

Ultimately deliver:

1. A fully integrated Crucible 6.0 research repository.
2. A working, reproducible CAM-baseline adapter.
3. Scientifically identifiable improved CAM architectures.
4. Strong comparative learner implementations.
5. A functional discovery verification engine.
6. Calibrated world families A–F.
7. A persistent open-ended Universe.
8. Autonomous skill discovery research infrastructure.
9. Continual learning and weight-retention evaluation.
10. Functional artifact and invention evaluation.
11. Automated experience and computational accounting.
12. The deployed Crucible Superlearning Observatory.
13. Automatically generated G01–G15 benchmark figures.
14. Interactive physical-world and discovery replays.
15. Reproducible experiment launch and resume commands.
16. Archived checkpoints, raw evidence and manifests.
17. Independent scientific reviews.
18. A transparent record of what remains unsuccessful or unverified.

The completed system must be usable as an actual research instrument, not merely an extensive codebase with theoretical capabilities.

## 26. Final operating instruction

Begin by recovering and integrating the existing work.

Immediately resume the first scientifically valid CAM-versus-baseline comparative discovery experiments.

In parallel, complete the Observatory, strengthen the discovery verification pipeline, optimize CAM's execution, implement the advanced world families and develop the architecture research tracks necessary for causal reasoning, learned abstraction and continual knowledge accumulation.

Do not prematurely declare that CAM can achieve superlearning.

Do not prematurely declare that it cannot.

Build the experimental infrastructure and acquire the empirical evidence necessary to distinguish these possibilities.

The ultimate question is whether intelligence can progressively acquire more intelligence through its own experience.

We want to measure how quickly it learns, what it learns, what it retains, how it generalizes, whether prior discoveries accelerate future discoveries, and whether increasingly sophisticated behavior emerges without developers continually prescribing the next step.

Continue until the research platform is genuinely usable and the required experimental comparisons have been executed, subject to actual authorized compute and usage resources.

If a scientific hypothesis fails, report it, diagnose it and preserve the evidence.

Use your available agents, engineering judgment and research capabilities to accomplish this mission.

Begin execution now.
