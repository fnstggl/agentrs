# Crucible 6.0 — Discovery directives (received 2026-12-08, verbatim)

Three operator directives, recorded verbatim. They supplement docs/MASTER_SPEC.md and take priority over further
expansion of the universe. Part I is the research initiative; Part II is its addendum; Part III is the binding
implementation and experimental execution directive. The lead's plan and rulings are in DECISION_LOG.md D6-88 onward.

---

## Part I — CRUCIBLE 6.0 — Autonomous Discovery and Superlearning Research Initiative

1. Revised research priority
Continue developing Crucible 6.0, but immediately prioritize demonstrating autonomous discovery and cumulative learning over expanding the complexity of the environment.
The ultimate objective is not to build an impressive artificial universe. It is to determine whether a learning architecture can independently acquire, retain, generalize and compound knowledge through its own experience within that universe.
We want to investigate whether CAM can develop genuinely new knowledge and capabilities without being explicitly taught the corresponding solutions.
Integrate CAM into the existing Crucible 6.0 universe now rather than waiting until milestone M6.
Preserve the architecture-independent nature of Crucible so that CAM can be compared scientifically against other learning architectures.

2. Master orchestration
Act as the principal research lead and master orchestrator.
Spawn as many parallel research, implementation, experimentation, verification and skeptical-review agents as necessary within available resource limits.
Parallelize:

* CAM architecture inspection and integration.
* Alternative learner implementations.
* Autonomous discovery evaluation.
* Environment learnability and expressiveness audits.
* Sample-efficiency benchmarking.
* Continual learning and retention evaluation.
* Experiment execution and analysis.
* Independent scientific verification.

Do not stop after developing a proposal. Implement, execute, evaluate, diagnose, iterate and continuously push verified progress to GitHub.
Preserve existing CAM Live processes, branches, checkpoints and resource allocations. Use isolated experimental branches and worktrees.

3. Preserve the open-ended nature of the universe
Do not turn Crucible into another collection of predefined tasks, scripted quests or developer-authored solutions.
The learner should receive elementary sensory observations and have access to elementary actions.
It should not receive:

* Lists of useful discoveries.
* Explicit descriptions of hidden physical laws.
* Instructions explaining how to build machines.
* Predefined high-level skills.
* Recipes for useful chemical reactions.
* Ground-truth causal relationships.
* Evaluator-defined discovery targets.
* Privileged world-state information.

The evaluator may know what phenomena are possible. The learner must discover them independently.
Maintain a finite set of compositional physical primitives capable of generating a much larger space of behaviors, artifacts, experiments and discoveries.
Distinguish the expressive capacity of the universe from the capabilities actually discovered by learners.

4. Integrate and audit CAM
Inspect the existing CAM architecture, training implementations, causal models, memory systems, planning mechanisms and continual learning mechanisms.
Build a clean Crucible learner adapter that allows CAM to:

* Receive ordinary sensory observations.
* Select physical actions and communication symbols.
* Observe the consequences of its actions.
* Store and learn from experience.
* Update its internal predictive and causal models.
* Update its neural network weights.
* Plan future actions.
* Develop reusable behavioral abstractions.

Do not assume that CAM's existing mechanisms work merely because they exist in the codebase.
First establish the performance of an identifiable, unmodified CAM baseline. Then separately investigate architectural improvements.
Clearly distinguish original CAM results from results produced by subsequently modified architectures.

5. Autonomous causal discovery
Investigate whether learners independently acquire an understanding of unfamiliar mechanisms.
For example, an agent may encounter an unknown material whose behavior depends on temperature, composition, neighboring substances or electrical excitation.
The agent should be capable of learning through experience:

* Which variables influence the material.
* Which actions change those variables.
* Which effects are causal rather than merely correlated.
* Under what conditions the mechanism operates.
* How to reproduce the mechanism.
* How to exploit the mechanism for a useful purpose.
* Whether the knowledge generalizes to unfamiliar circumstances.

Do not require the agent to express its discoveries in human language.
Knowledge may be represented in neural weights, internal latent representations, predictive models, learned policies or independently developed symbolic structures.
However, every claimed discovery must be independently verifiable through behavioral tests, predictive accuracy, interventions or reproducible functional consequences.
Distinguish between memorizing an observed relationship and discovering a mechanism that generalizes.

6. Measure discovery efficiency in environmental timesteps
Make sample efficiency a primary research objective.
For every learner, record:

* Environment ticks.
* Total individual agent-environment transitions.
* Total actions executed.
* Unique observations and transitions.
* Gradient updates.
* Training FLOPs where measurable.
* CPU and GPU consumption.
* Wall-clock training time.
* Model parameter count.
* Memory and storage consumption.

Account for all interactions across parallel worlds and agents. Do not report parallel environment ticks as though they represent the total experience consumed.
Measure the number of interactions required to reach independently verified discoveries.
Use logarithmically spaced evaluation checkpoints, initially including approximately:
10,000; 100,000; 1 million; 10 million; and 100 million agent-environment transitions, where computationally appropriate.
Adjust these budgets through documented pilot experiments before confirmatory evaluation.
Report complete learning curves, rather than only final performance.
Measure:

* Time to first verified discovery.
* Time to successive verified discoveries.
* Discoveries per million interactions.
* Time to reliable exploitation of a discovered mechanism.
* Time to discover a composite mechanism.
* Improvement in discovery efficiency following prior learning.
* Generalization efficiency in unfamiliar worlds.

Include unsuccessful and incomplete runs. Do not calculate average discovery times only from successful learners.

7. Comparative learner benchmarking
Benchmark CAM against strong alternative learning architectures under comparable observation, action, experience and compute budgets.
Include, where practical:

* Uniform random exploration.
* Frozen randomly initialized neural networks.
* Recurrent PPO.
* PPO with intrinsic curiosity.
* Recurrent model-based learning.
* Dreamer-style world-model learning.
* Hierarchical reinforcement learning.
* Active exploration or information-gain-based learning.
* CAM with its complete architecture.
* CAM with individual architectural mechanisms removed.

Use scripted and privileged controllers only as feasibility diagnostics or upper-reference controls, never as evidence of autonomous discovery.
Conduct both matched-experience and matched-compute comparisons.
Determine whether CAM's architecture provides measurable advantages beyond greater computational expenditure, additional information or increased parameter count.

8. Endogenous skill acquisition
Investigate whether learners can independently develop reusable skills from elementary actions.
A learner should not have to rediscover a useful sequence of elementary actions every time it encounters a familiar problem.
Investigate architectures capable of discovering and learning:

* Temporally extended actions.
* Hierarchical policies.
* Reusable behavioral primitives.
* Latent subgoals.
* Causal abstractions.
* Predictive representations.
* Compositional skills.

Do not manually program the actual skills that the learner is supposed to discover.
The learning architecture may provide mechanisms for skill formation, but the contents of those skills must arise from experience.
Measure whether previously discovered skills reduce the interaction cost of discovering subsequent, more complicated capabilities.

9. Cumulative discovery and compounding intelligence
Construct experiments in which earlier discoveries naturally enable later discoveries.
For example, an agent might independently discover how to acquire energy, manipulate matter, control a reaction, construct a useful structure, and subsequently exploit that structure to perform more sophisticated experiments.
These are illustrative possibilities, not prescribed tasks or solutions to expose to the learner.
Evaluate whether the learner:

* Retains earlier discoveries.
* Reuses previously acquired knowledge.
* Combines independently learned mechanisms.
* Develops increasingly sophisticated capabilities.
* Requires progressively less experience to acquire related knowledge.
* Creates artifacts that expand its future discovery opportunities.

Develop evaluator-side discovery dependency graphs that identify when later capabilities causally depend on earlier discoveries.
Compare a continually learning agent against agents initialized from scratch at successive stages.
The objective is to determine whether intelligence compounds rather than merely whether individual tasks can be learned.

10. Continual learning and catastrophic forgetting
Maintain experiments in which the same learner undergoes extended sequences of unfamiliar experiences without resetting its learned weights between phases.
Periodically evaluate retention of previously acquired capabilities using sealed evaluation worlds.
Measure:

* Knowledge acquisition.
* Long-term retention.
* Forward transfer.
* Backward transfer.
* Interference between discoveries.
* Relearning efficiency.
* Generalization.
* Model growth.
* Computational cost of knowledge consolidation.

Separate capabilities stored in model weights from capabilities dependent on recurrent state, external memory, retrieval, persistent artifacts or supplied context.
Use appropriate ablations to establish what the learner has actually internalized.
Do not claim continual learning merely because an agent accumulates external records.

11. Reward design and self-directed exploration
Investigate multiple motivational regimes:

* Survival and resource acquisition.
* Predictive learning.
* Intrinsic curiosity.
* Information gain.
* Learning progress.
* Self-generated goals.
* Combinations of these mechanisms.

Where feasible, test learners operating without task-specific extrinsic rewards.
Do not provide rewards explicitly identifying evaluator-defined discoveries in experiments claiming independent discovery.
Investigate whether learners can autonomously identify informative experiments, select useful objectives and redirect their exploration when learning stagnates.
Prevent reward hacking and meaningless novelty from being mistaken for scientific progress.

12. Diagnose learning failures rather than merely scaling training
Investigate why existing learners have struggled to discover relatively elementary mechanisms.
In particular, examine:

* Sparse rewards.
* Long-horizon credit assignment.
* Inefficient random exploration.
* Limited recurrent memory.
* Poor causal representations.
* Unnecessary energy expenditure.
* Lack of hierarchical planning.
* Inadequate observability.
* Insufficient environmental affordances.

Use the existing L2 failure as an initial case study.
Determine why a feasible chemical process requiring approximately 37 elementary actions was never discovered by the baseline learner.
Investigate whether CAM or alternative learning architectures can discover that mechanism more efficiently without being given its solution.
Distinguish environment defects, information-theoretic impossibility, insufficient exploration and insufficient learner capability.

13. Scientific integrity
Register confirmatory experiments before execution.
Use:

* Multiple independent learner seeds.
* Unseen evaluation worlds.
* Hidden physical mechanisms.
* Shuffled-feedback controls.
* Frozen-weight controls.
* Architectural ablations.
* Independent evaluation.
* Uncertainty estimates.
* Reproducible checkpoints and raw evidence.

Never change acceptance criteria retrospectively to manufacture positive results.
Record negative results with the same rigor as positive results.
Require evidence that discoveries generalize beyond the particular trajectory or world in which they were originally acquired.

14. Research dashboard
Create a continuously updated research dashboard showing:

* Learner architecture.
* Current training timestep.
* Number of verified discoveries.
* Discovery descriptions.
* Supporting experimental evidence.
* Discovery dependency graphs.
* Sample-efficiency comparisons.
* Generalization curves.
* Retention curves.
* Computational costs.
* Failed experiments.
* Current research bottlenecks.

Where possible, provide visual replays of the exact interactions through which agents first discovered useful mechanisms.
Allow us to inspect what the learner perceived, what actions it took, what consequences occurred and how its subsequent behavior changed.
Do not fabricate explanations of internal reasoning. Distinguish observable evidence from interpretations of the learner's internal representations.

15. Ultimate research question
The primary research question is:
Can a learning architecture begin with elementary capabilities, independently discover useful knowledge through interaction, retain that knowledge in its learned representations, and exploit it to accelerate increasingly sophisticated future discoveries?
We are not merely attempting to maximize reward in a fixed environment.
We are investigating the emergence of cumulative intelligence.
Prioritize rigorous empirical answers to this question over further expansion of the universe.
Begin implementation and experimental execution immediately.

---

## Part II — ADDENDUM — GENERAL EXPRESSIVITY AND EARLY CAM INTEGRATION

The physical and chemical substrate is a foundation for the general superlearning environment, not the final objective.
Do not allow Crucible 6.0 to become primarily an artificial chemistry simulator, survival game or fixed-action spatial benchmark.
The ultimate environment must support increasingly sophisticated physical, computational, mathematical, scientific, social and economic interactions.

Open-ended action expressivity
The current 22-action M1 interface is acceptable as an elementary motor interface, but it must not remain the sole effective action interface of the universe.
Implement compositional, parameterized and dynamically extensible affordances.
Agents must eventually be able to:

* Construct arbitrarily complex structures within configurable resource bounds.
* Create and compose reusable tools.
* Invent and invoke new procedures.
* Write, execute and modify sandboxed programs.
* Create persistent symbolic representations.
* Develop their own communication protocols.
* Construct mathematical expressions, conjectures and proofs.
* Design experiments.
* Build machines that extend their effective capabilities.
* Cooperate, exchange resources and establish persistent social arrangements.

New artifacts and programs should expose new effective affordances without requiring environment developers to add a corresponding hard-coded action.
Distinguish the finite elementary instruction set from the potentially enormous space of meaningful compositional behaviors.

Parallel universe configurations
Develop three compatible experimental configurations:

1. Primitive universe: elementary physics, local perception, matter, energy and grounded construction.
2. Computational universe: the same substrate with initial access to bounded general-purpose computation, persistent symbolic records, formal reasoning and compositional tools.
3. Seeded civilization: an advanced persistent environment containing existing technological, social, economic and digital infrastructure that agents can extend and transform.

These configurations must share compatible world-state, artifact, interaction and learner interfaces wherever practical.
Do not make rediscovery of low-level physical computation a prerequisite for every mathematical, scientific or continual-learning experiment.
Preserve the strict from-scratch track while also enabling ambitious experiments involving more advanced initial affordances.

Early CAM integration
Do not postpone all CAM integration until milestone M6.
Implement an initial versioned CAM adapter as soon as the stable elementary interface is available.
In parallel, develop the computational and compositional interaction interface needed for more advanced CAM experiments.
Maintain strict learner/evaluator separation and document all supplied priors.

Environment visualization and interface audit
Implement a human-facing interactive world inspector that renders actual simulator state, supports selecting individual agents, and displays:

* The complete world.
* The selected agent's actual observation window.
* Raw observations and tensor shapes.
* Available action IDs and parameter ranges.
* Agent-created artifacts and their dependencies.
* Energy and material flows.
* Communication events.
* Persistent discoveries.
* The distinction between privileged evaluator information and information actually available to the learner.

Report the exact current and planned action spaces by milestone, including which capabilities are finite, parameterized, compositional or dynamically created.
The environment must become an extensible universe for general experiential intelligence, not merely a larger grid containing more chemical reactions.
Continue using parallel workstreams to develop these capabilities without compromising integration, scientific validity, isolation or simulation throughput.

---

## Part III — CRUCIBLE 6.0 — Binding Implementation and Experimental Execution Directive

This directive supplements the existing Autonomous Discovery and Superlearning Research Initiative. It specifies the engineering implementation and experimental protocols necessary to answer its scientific questions.

1. Immediate implementation priorities
Do not prioritize further expansion of the universe before establishing a functional autonomous discovery research pipeline.
Use the existing Crucible 6.0 physical substrate, chemistry, construction primitives, procedural generation, sensory interfaces and experimental mechanisms.
Immediately implement the following dependency chain:

1. Architecture-independent learner interface.
2. Working CAM integration.
3. Unified training harness.
4. Autonomous discovery detection.
5. Independent discovery verification.
6. Sample-efficiency benchmarking.
7. Continual learning experiments.
8. Architecture improvements and ablations.
9. Increasingly complex discovery environments.

Parallelize independent workstreams aggressively. Begin running experiments as soon as the minimum required infrastructure is operational.
Do not wait for the complete universe to be implemented.

2. Repository organization
Inspect the existing repository before creating new infrastructure. Reuse existing implementations wherever appropriate.
Organize new functionality approximately as follows:

```
crucible6/
  src/crucible6/
    env/
      observation.py
      experience.py
      capabilities.py

    learners/
      interface.py
      cam_adapter.py
      ppo_adapter.py
      world_model_adapter.py
      hierarchical_adapter.py

    discovery/
      candidate_detector.py
      mechanism_fingerprint.py
      verifier.py
      novelty.py
      dependency_graph.py
      registry.py

    continual/
      experience_stream.py
      consolidation.py
      retention.py
      transfer.py

    benchmarks/
      runner.py
      step_accounting.py
      discovery_efficiency.py
      compute_accounting.py
      statistical_analysis.py

    research/
      exploration.py
      learned_skills.py
      goal_generation.py
      causal_abstraction.py

    visualization/
      trajectory_replay.py
      discovery_dashboard.py

  experiments/
    discovery/
    continual/
    ablations/

  tests/
  docs/
```

This is a proposed responsibility structure, not a requirement to duplicate existing modules. Maintain compatibility with the current `learn`, `evalx`, `env`, `kernel` and other established packages.
Use isolated branches and worktrees. Preserve the existing CAM implementation, CAM Live experiments and all committed experimental evidence.

3. Exact learner-environment interaction interface
All learners must interact with Crucible through a common versioned interface.
The learner receives:

```
Observation:
    sensory_grid
    internal_state
    previous_action
    previous_action_success
    received_symbols
    instrument_readings
    visible_artifact_state
```

Each observation field must be derived exclusively from information available to the embodied agent.
The learner outputs:

```
Action:
    physical_action_id
    communication_symbols
```

Resolve available action IDs from the actual environment configuration. Do not assume a fixed action count across universe versions.
The environment returns:

```
Transition:
    observation_t
    action_t
    observation_t_plus_1
    declared_reward
    terminated
    truncated
```

Hidden physical parameters, global state, evaluator labels, world seeds, solution trajectories and privileged diagnostic information must never enter the learner's training inputs.
Maintain separate evaluator-side records containing ground truth.
The learner must be able to interact continuously without receiving human-written task descriptions.
Do not provide a list of discoveries to pursue.

4. Standardized learner interface
Implement an architecture-independent protocol supporting the following operations or their equivalent:

```
class Learner:
    def initialize(self, config, seed):
        ...

    def act(self, observation):
        ...

    def observe(self, transition):
        ...

    def update(self, budget):
        ...

    def save_checkpoint(self):
        ...

    def load_checkpoint(self, checkpoint):
        ...

    def reset_episode_state(self):
        ...

    def describe_architecture(self):
        ...
```

Add optional capability interfaces for:

```
predict_future(...)
predict_action_effect(...)
plan(...)
propose_goal(...)
discover_skill(...)
consolidate(...)
```

Do not require conventional model-free learners to implement capabilities they do not possess.
The benchmark must distinguish an unavailable capability from a failed implementation.
All adapters must expose their declared priors, parameter counts, external memory usage, training mechanisms and computational expenditure.

5. CAM integration
Inspect the actual existing CAM implementations and identify the most scientifically defensible version to use as the initial baseline.
Document:

* Exact source commit.
* Neural architecture.
* Parameter count.
* Causal prediction mechanisms.
* World-model implementation.
* Planning algorithm.
* Memory mechanisms.
* Training objectives.
* Weight-update mechanisms.
* Previously verified results and known failures.

Implement an adapter connecting the real CAM architecture to Crucible observations and actions.
If modifications are necessary to accommodate the new sensory and action spaces, disclose them explicitly.
Do not silently replace CAM with an unrelated learner and continue calling it CAM.
Maintain separately identifiable experimental variants:

```
CAM-baseline
CAM-no-world-model
CAM-no-causal-prediction
CAM-no-planning
CAM-no-continual-memory
CAM-improved-v1
CAM-improved-v2
...
```

Only implement ablations for mechanisms that actually exist.
Every architectural modification must correspond to a testable research hypothesis.

6. The autonomous learning loop
Implement a general experimental loop resembling:

```
while experience_budget_remaining():

    observation = environment.observe()

    action = learner.act(observation)

    transition = environment.step(action)

    learner.observe(transition)

    learner.update(allocated_compute_budget)

    accounting.record(transition)

    discovery_detector.observe(transition)

    if evaluation_checkpoint_reached():
        checkpoint = learner.save_checkpoint()
        evaluator.evaluate(checkpoint)
```

This is a conceptual interface. Implement efficient batched execution rather than requiring sequential Python execution for every agent action.
Where supported by the architecture, allow the learner to internally perform:

1. Predict future consequences.
2. Identify uncertainty.
3. Select an informative intervention.
4. Execute actions.
5. Compare predictions against observations.
6. Update predictive and causal representations.
7. Extract reusable skills.
8. Consolidate useful knowledge.
9. Select subsequent exploration goals.

These mechanisms must arise from the learning architecture, not from a developer-authored sequence of discoveries.
Do not require every learner to follow this particular internal architecture.

7. Implement an autonomous discovery engine
A discovery must not be defined merely as receiving a reward, encountering an unusual state or executing a previously unseen action.
Implement multiple levels of discovery.
D0: Novel observation
The learner encounters a previously unseen phenomenon.
This alone does not establish learning.
D1: Learned regularity
The learner demonstrates improved prediction of an unfamiliar phenomenon relative to appropriate controls.
D2: Causal mechanism
The learner demonstrates an ability to predict the consequences of interventions and distinguish competing causal explanations.
D3: Reliable exploitation
The learner deliberately reproduces a useful phenomenon on unfamiliar layouts or initial conditions.
D4: Compositional discovery
The learner combines previously acquired mechanisms to produce a new, independently verified capability.
D5: Generative discovery
The learner creates an artifact or process that expands the set of useful behaviors or discoveries available to itself or other learners.
Do not count D0 events as verified knowledge acquisition.
Maintain separate cumulative statistics for each discovery level.

8. Open-ended discovery detection
Implement both targeted and untargeted evaluator-side discovery mechanisms.
Targeted evaluation
Generate hidden mechanism families and sealed evaluation probes before confirmatory experiments.
Use these to measure well-defined causal understanding and sample efficiency.
These targets must never be exposed to the learner or included in its rewards.
Untargeted evaluation
Monitor ordinary learner trajectories for potentially novel phenomena, including:

* Previously unseen physical transformations.
* Persistent functional structures.
* Repeatable action-effect relationships.
* New methods of resource acquisition.
* Unusual combinations of known mechanisms.
* New communication conventions.
* New computational structures.
* Functional reuse of existing artifacts.
* Novel mechanisms created by combinations of earlier discoveries.

Use trajectory analysis, event provenance, structural fingerprints, change-point detection and counterfactual analysis where appropriate.
An evaluator should be able to identify useful behavior that was not anticipated by the original environment developers.
Any evaluator-generated candidate must subsequently pass independent verification using fresh evidence.
Deduplicate discoveries by underlying mechanism and function, not superficial appearance.
Rearranging an existing structure or rediscovering the same law in another location must not automatically count as a distinct discovery.

9. Discovery verification protocol
For every proposed discovery, test the following where applicable:
Novelty: Is the phenomenon distinct from previously registered discoveries?
Reproducibility: Can the learner reproduce it across independent trials?
Intervention: Does manipulating the proposed causal variable alter the predicted outcome?
Generalization: Does the capability survive changes in layout, irrelevant variables and initial conditions?
Attribution: Is the capability attributable to the learner's acquired knowledge rather than chance, privileged information or pretraining?
Utility: Does the discovery enable a measurable function or capability?
Retention: Does the capability remain available after subsequent unrelated learning?
Composition: Does the discovery enable additional capabilities that would otherwise be unavailable?
Use independent evaluator-controlled worlds and checkpoints.
Maintain a candidate registry separate from the verified discovery registry.
Do not count a candidate as a discovery merely because an automated detector or reviewing language model judges it interesting.
Calibrate the discovery verifier against known-positive, known-negative and adversarial examples.
Do not return verifier outcomes to the learner in strict autonomous-discovery experiments.

10. Discovery registry
Store each discovery as a structured, machine-readable record.

```
{
  "discovery_id": "...",
  "learner_id": "...",
  "architecture_commit": "...",
  "discovery_level": "D2",
  "mechanism_fingerprint": "...",
  "first_observed_transition": null,
  "first_verified_checkpoint": null,
  "verification_interval": null,
  "total_training_transitions": null,
  "wall_clock_seconds": null,
  "compute_cost": null,
  "prediction_accuracy": null,
  "intervention_score": null,
  "generalization_score": null,
  "functional_utility": null,
  "retention_score": null,
  "parent_discovery_ids": [],
  "evidence_paths": [],
  "checkpoint_hash": "...",
  "evaluation_seed_commitment": "...",
  "verification_status": "pending"
}
```

Distinguish:

* The first time a phenomenon occurred.
* The first time the learner deliberately reproduced it.
* The first checkpoint demonstrating learned competence.
* The first time independent verification confirmed the discovery.

An incidental successful action is not evidence that the learner understands its consequences.
If discovery is only measured at discrete checkpoints, report the interval in which competence emerged rather than fabricating an exact learning timestep.

11. Exact timestep and experience accounting
Define one real agent-environment transition as one embodied agent taking an action and receiving its resulting observation.
If 64 environments each contain four active agents and advance 1,000 ticks, the maximum real experience consumed is:

```
64 × 4 × 1,000 = 256,000 agent transitions
```

Track actual active transitions rather than counting dead agents or padding.
Separately measure:

```
environment_ticks
agent_environment_transitions
evaluation_transitions
imagined_model_transitions
replayed_transitions
gradient_updates
training_flops
planning_flops
inference_flops
cpu_seconds
gpu_seconds
wall_clock_seconds
```

Do not count internally imagined world-model rollouts as real environmental experience.
Do not treat experience replay as newly acquired experience.
Include replay, imagination and planning in compute accounting.
Account for all pretraining and prior environmental experience separately.
Report both lifetime experience and experience consumed since entering the current world.

12. Primary sample-efficiency benchmarks
Produce learning curves at approximately:

```
1,000
3,000
10,000
30,000
100,000
300,000
1,000,000
3,000,000
10,000,000
30,000,000
100,000,000
```

Use additional checkpoints around important learning transitions where appropriate.
Adjust the maximum budget based on measured simulation throughput and available resources.
For each learner, measure:

* Transitions to first verified D1 discovery.
* Transitions to first verified D2 discovery.
* Transitions to first verified D3 discovery.
* Transitions to first verified compositional discovery.
* Verified discoveries per million transitions.
* Verified discoveries per compute-hour.
* Area under the cumulative discovery curve.
* Generalization as a function of experience.
* Probability of successful discovery within a given budget.

Report right-censored runs when a learner fails to discover a mechanism before exhausting its budget.
Compare discovery probabilities and time-to-discovery distributions, rather than reporting only successful runs.
Use independent held-out evaluation at frozen checkpoints. Evaluation must not update the learner's weights or feed additional training data into its memory.

13. Initial experimental world families
Build the initial discovery suite using existing physical primitives.
Organize experimental opportunities by complexity and learnability.
Family A: Elementary causality
Discoverable mechanisms with short causal horizons and readily observable consequences.
Examples include local matter manipulation, temperature effects and elementary resource transformations.
Family B: Multivariable mechanisms
Phenomena depending on combinations of temperature, composition, position, excitation or temporal history.
Family C: Sequential mechanisms
Useful effects requiring increasingly long sequences of coordinated actions.
Include the existing L2 chemical process as a reference challenge.
Family D: Functional artifacts
Mechanisms that become accessible by constructing persistent structures.
Family E: Compositional mechanisms
Phenomena requiring the combination of multiple independently learnable capabilities.
Family F: Endogenous opportunities
New discovery opportunities created by the learner's own modifications to the universe.
These are experimental families, not task instructions.
The learner must not receive the family name, mechanism description, solution or evaluator-defined success criterion.
World generation must produce variations beyond the particular examples above.

14. Environment learnability calibration
For every experimental family, establish whether its phenomena are:

* Physically possible.
* Reachable from ordinary initial conditions.
* Observable through available sensors.
* Identifiable through feasible interventions.
* Discoverable within the proposed experience budget.

Use privileged controllers to establish physical feasibility.
Use observation-only reference controllers to assess whether the relevant information is available without privileged state.
Do not confuse physical reachability with practical discoverability.
In particular, a valid 37-action solution does not imply that a randomly exploring learner has a reasonable probability of discovering it.
Design environments that provide progressively richer intermediate physical consequences without explicitly revealing the final solution.
Preserve difficult environments, but ensure the research program includes sufficiently learnable environments for distinguishing learner architectures.

15. Learned skill discovery
Implement a research track in which the learner can develop an internal, expandable repertoire of reusable skills.
A skill may be represented as:

* A latent-conditioned policy.
* A temporally extended action.
* A learned option.
* A predictive causal abstraction.
* A hierarchical policy component.

A skill should expose the functional equivalents of:

```
Skill:
    initiation_conditions
    policy_representation
    predicted_outcomes
    termination_conditions
    confidence
```

Do not hardcode the actual skills.
The contents of the repertoire must arise from experienced trajectories, predictive learning, exploration or other declared learning mechanisms.
The learner should be able to choose among its own discovered abstractions while still ultimately executing elementary environment actions.
Measure the efficiency advantage of learned abstractions relative to elementary-action-only planning.
Investigate whether skills themselves can be composed into progressively higher-level skills.

16. Causal prediction and active experimentation
For CAM and appropriate model-based alternatives, investigate predictive interfaces equivalent to:

```
predict(
    observation_history,
    candidate_action_sequence
)
```

The model should estimate future observations, effects and uncertainty.
Investigate whether the learner can choose interventions that distinguish competing predictions.
An experimental exploration objective could combine:

```
Expected information gain
Expected learning progress
Expected functional utility
Action and computational cost
```

Treat this as an architectural research hypothesis, not a prescribed optimal reward function.
No hidden simulator parameters may be supplied to these objectives.
Compare active experimentation against passive experience accumulation and random exploration.
Determine whether CAM discovers mechanisms faster because it selects more informative interactions.

17. Persistent continual learning stream
Implement a long-running experience stream in which learners encounter successive unfamiliar physical mechanisms and environments.
The default continual learner should preserve its learned weights between environments.
Reset episode-specific recurrent state where required without resetting accumulated knowledge.
Maintain separate records for:

* Neural parameters.
* Optimizer state.
* Recurrent state.
* Replay buffers.
* External memory.
* Learned skills.
* Persistent environmental artifacts.

Run the following experimental conditions:

1. Full continual learner.
2. Fresh learner at each new phase.
3. Previously trained learner with frozen weights.
4. Continual learner without external memory.
5. Continual learner without replay, where applicable.
6. Weight-only transfer with fresh optimizer and recurrent state.
7. Joint-training reference, where practical.

Determine what capabilities are retained in neural parameters rather than merely stored externally.
Use matched-information and matched-compute controls.

18. Measure compounding learning efficiency
For each new mechanism family, measure how much experience the continual learner requires to achieve a fixed, independently verified competence threshold.
Define a forward-transfer ratio:

```
Fresh learner transitions to threshold
--------------------------------------
Continual learner transitions to threshold
```

Interpret ratios above one as positive sample-efficiency transfer, subject to uncertainty and appropriate controls.
Report censored cases separately when either learner fails to reach the threshold.
Measure total lifetime experience in addition to incremental acquisition cost.
Determine whether the advantage grows, remains constant or disappears as additional knowledge accumulates.
Distinguish genuine compounding learning from:

* Easier later environments.
* Memorization.
* Increased model size.
* Increased compute.
* Privileged curriculum information.
* Repeated exposure to substantially identical mechanisms.

Randomize and counterbalance environment order where appropriate.

19. Retention and catastrophic forgetting
After every substantial learning phase, evaluate previous capabilities on fresh instances of their original mechanism families.
Maintain a retention matrix:

```
Rows: learned capabilities
Columns: successive training checkpoints
Values: independently verified competence
```

Measure immediate and delayed forgetting.
Evaluate after multiple intervening learning phases and substantial additional interaction budgets.
Track absolute performance and relative retention.
Investigate which CAM mechanisms prevent interference and which contribute to forgetting.
Do not claim perfect retention from a finite number of successful tests.
Report confidence intervals, measured failure rates and the limits imposed by evaluation sample size.

20. Discovery dependency graph
Maintain a dynamic directed graph representing relationships between verified discoveries.
Example:

```
Matter manipulation
    ↓
Controlled reaction
    ↓
Reliable energy acquisition
    ↓
Energy-producing artifact
    ↓
Sustained experimental activity
    ↓
New material transformation
```

This graph is illustrative. Do not supply these dependencies to the learner.
Verify proposed dependencies through interventions, artifact removal, skill ablations or matched comparisons.
Do not infer causal dependencies merely because discoveries occurred in chronological order.
Measure:

* Number of verified nodes.
* Dependency depth.
* Branching factor.
* Cross-domain composition.
* Functional reuse.
* New affordances created by previous discoveries.

Use dependency depth as one measure of cumulative capability, not as the sole definition of intelligence.

21. Baseline selection and architectural comparison
Immediately establish an executable benchmark with:

* Random exploration.
* Frozen neural policy.
* Recurrent PPO.
* Existing CAM.
* A competent model-based alternative.

Add stronger baselines as research progresses.
Do not delay the initial experiment while implementing every proposed architecture.
Match learners on environmental information and interaction budgets.
Perform separate matched-compute comparisons.
Use development seeds for hyperparameter selection and independent sealed seeds for confirmatory results.
Use at least five independent learner seeds for initial confirmatory experiments where resources permit, increasing the number according to statistical power and observed variance.
Perform architectural ablations to identify which mechanisms contribute to discovery efficiency.
If CAM is inferior to simpler baselines, report that result clearly and investigate why.

22. Experimental execution sequence
Phase 1: Integration
Implement and test the CAM adapter and unified harness.
Verify observation isolation, action validity, checkpoint restoration and actual parameter updates.
Phase 2: Elementary discovery
Compare CAM, PPO and random controls in learnable elementary worlds.
Establish baseline discovery-efficiency curves.
Phase 3: Causal discovery
Test prediction, intervention and controlled mechanism reproduction.
Investigate the existing L2 failure.
Phase 4: Transfer
Test whether acquired representations accelerate discovery of unfamiliar related mechanisms.
Phase 5: Continual learning
Train the same learner across successive mechanism families and measure retention and acquisition efficiency.
Phase 6: Composition
Evaluate whether previously acquired knowledge enables increasingly complex discoveries.
Phase 7: Open-ended evolution
Allow learners to modify persistent worlds, create artifacts and generate new discovery opportunities.
Investigate whether complexity emerges endogenously rather than through continuous developer intervention.
Do not declare a phase successful based solely on completion of infrastructure.
Require actual experimental evidence.

23. Research dashboard and replay system
Implement a dashboard connected to real experimental records.
For every active or completed learner display:

```
Architecture
Training status
Total agent transitions
Current environment family
Verified discoveries
Unverified candidates
Discovery rate
Compute consumption
Retained capabilities
Current predictive accuracy
Forward-transfer measurements
Recent failures
```

Support replay of individual discovery trajectories.
Allow the researcher to inspect:

* The learner's actual sensory inputs.
* The actions selected.
* The resulting physical changes.
* Predictions made before actions, when available.
* Prediction errors.
* Changes in subsequent behavior.
* Independent verification results.

Do not invent internal thoughts or chain-of-thought explanations.
Display the learner's actual outputs, measurements and observable behavioral evidence.

24. Master research orchestration
Parallelize specialized workstreams for:

* CAM integration.
* Baseline learners.
* Discovery detection.
* Scientific verification.
* Sample-efficiency measurement.
* World-model research.
* Learned skill discovery.
* Continual learning.
* Simulator optimization.
* Experimental execution.
* Independent skeptical review.

Assign each workstream explicit file ownership, interface contracts, resource budgets and acceptance requirements.
Maintain a durable experiment registry, decision log, defect register and progress state.
Continuously push coherent implementation and evidence to GitHub.
Do not modify protected CAM Live processes or consume reserved GPU resources without authorization.
Do not claim experimental success based on unverified subagent reports.

25. Required final scientific deliverables
The research program must ultimately produce:

1. Executable CAM integration.
2. Reproducible baseline comparisons.
3. Independently verified discovery registry.
4. Discovery-versus-timestep learning curves.
5. Matched-compute comparisons.
6. Causal prediction and intervention benchmarks.
7. Skill-composition measurements.
8. Continual learning retention matrices.
9. Forward-transfer curves.
10. Discovery dependency graphs.
11. Raw experimental evidence and reproducible checkpoints.
12. A rigorous account of failures and unresolved bottlenecks.

The central question is not whether we can build an environment that theoretically permits sophisticated intelligence.
It is whether CAM, or an alternative learning architecture, can actually acquire increasingly sophisticated intelligence through its own experience, and how efficiently it can do so.
Begin with the smallest scientifically valid implementation capable of answering that question. Expand only as the experimental evidence warrants.

---

## Part IV — 26. Mandatory Automated Benchmarking and Superlearning Observatory

In addition to the previous implementation requirements, build a persistent, automatically updated research visualization system called the Crucible Superlearning Observatory.
The objective is to allow the project owner to directly inspect how intelligence is being acquired, how efficiently it is being acquired, what knowledge is being retained, and how CAM compares against alternative learning architectures.
Do not make visualization dependent on manually interpreting logs or repeatedly asking an LLM to generate reports.

26.1 Automated research data pipeline
Implement a standardized experimental telemetry and analysis pipeline.
Every training run must emit structured, machine-readable experimental records containing:

* Run ID and architecture.
* Exact source commit and configuration.
* Learner seed and experimental world distribution.
* Cumulative real agent-environment transitions.
* Environment ticks.
* Evaluation transitions.
* Imagined and replayed transitions.
* Wall-clock time.
* CPU and GPU consumption.
* Estimated computational expenditure where measurable.
* Gradient updates.
* Parameter count.
* Memory consumption.
* Training and evaluation metrics.
* Verified and unverified discoveries.
* Learned skill statistics.
* Causal prediction and intervention scores.
* Generalization and retention measurements.
* Checkpoint hashes.
* Evidence paths.
* Experimental failures and termination reasons.

Use versioned schemas and append-only experimental records.
The visualization system must consume these records directly rather than manually maintained summary numbers.
Reuse existing Crucible experimental infrastructure where possible.

26.2 Mandatory automatically generated graphs
Generate the following plots for every applicable experiment.

G01 — Cumulative verified discoveries
X-axis: cumulative real agent-environment transitions, logarithmic scale.
Y-axis: cumulative unique independently verified discoveries.
Separate curves for CAM, recurrent PPO, random exploration, frozen policies, model-based learners, Dreamer-style architectures and other implemented baselines.
Include individual seeds, aggregate curves and uncertainty intervals.
Report D1–D5 discoveries separately and as deduplicated aggregate counts. Do not count the same mechanism multiple times merely because it progresses through discovery levels.

G02 — Discovery probability versus experience
X-axis: cumulative real agent-environment transitions.
Y-axis: probability of achieving a specified independently verified discovery criterion.
Plot time-to-discovery distributions across independent learner seeds.
Handle unsuccessful runs as right-censored observations.

G03 — Discovery acquisition cost
X-axis: successive unfamiliar mechanism families or learning phases.
Y-axis: additional environmental transitions required to acquire the new capability.
Compare continually learning CAM against fresh learners and alternative continual learning architectures.
Control for mechanism difficulty, prior exposure, compute and evaluation criteria.
Determine whether accumulated experience reduces the cost of acquiring comparable new knowledge.

G04 — Forward-transfer efficiency
X-axis: cumulative prior experience or number of previously learned mechanism families.
Y-axis: ratio of fresh learner acquisition cost to continual learner acquisition cost.
Include a reference line at 1×.
Report both incremental acquisition efficiency and total lifetime experience expenditure.

G05 — Discovery complexity
X-axis: cumulative environmental transitions.
Y-axis: independently verified discovery dependency depth.
Additionally report the number of compositional discoveries, functional artifacts, cross-domain combinations and newly created affordances.
Do not infer dependency relationships solely from chronological ordering.

G06 — Retention and catastrophic forgetting
X-axis: subsequent training phases or additional environmental transitions.
Y-axis: performance on previously acquired capabilities.
Plot absolute competence, relative retention, worst-case capability degradation and backward transfer.
Include full continual learners, weight-only conditions, frozen-weight controls and applicable memory ablations.

G07 — Capability retention heatmap
Rows: individual independently verified capabilities.
Columns: subsequent learning checkpoints.
Values: independently evaluated competence.
Clearly distinguish unavailable measurements, capabilities not yet acquired and actual forgetting.

G08 — Computational efficiency
Generate separate plots of verified discoveries versus:

* Wall-clock training time.
* CPU-hours and GPU-hours.
* Estimated FLOPs.
* Peak memory usage.

Do not treat CPU-hours and GPU-hours as directly interchangeable measures of computational expenditure.
Conduct matched-experience and matched-compute comparisons.

G09 — Architecture and ablation comparisons
Compare the complete CAM implementation against alternative architectures and meaningful CAM component ablations.
Show discovery counts, causal understanding, forward transfer, retention, computational expenditure and final competence.
Report uncertainty and independent learner seed counts.
Do not silently omit negative architectural results.

G10 — Learned skill repertoire
X-axis: cumulative environmental transitions.
Y-axis: number of independently validated reusable skills.
Additionally plot:

* Skill reuse frequency.
* Skill composition depth.
* Average skill execution horizon.
* Skill generalization.
* Skill acquisition cost.
* Fraction of useful behavior attributable to reusable skills.
* Planning efficiency with and without learned skills.

Do not count arbitrary latent clusters or duplicated action sequences as validated skills.

G11 — Learned skill hierarchy
Generate an interactive directed graph of learned abstractions.
Each node must correspond to an actual learned skill, policy, mechanism or verified capability.
Edges must represent empirically supported reuse, composition or dependency relationships.
Allow inspection of the supporting trajectories, relevant model outputs and ablation evidence.

G12 — Causal prediction and active experimentation
Plot:

* Predictive accuracy versus experience.
* Intervention prediction accuracy versus experience.
* Performance relative to persistence and action-blind baselines.
* Prediction calibration.
* Information gained through active versus passive exploration, where measurable.

Distinguish learning generic environmental dynamics from understanding the specific mechanisms under investigation.

G13 — Generalization
Compare performance across:

* Unseen layouts.
* Unseen parameter values.
* Unseen material combinations.
* Unseen mechanism compositions.
* Unseen physical law structures.

Report zero-shot performance separately from performance after controlled adaptation budgets.

G14 — Exploration and failure diagnostics
Visualize:

* Spatial exploration coverage.
* Action frequencies.
* Energy expenditure.
* Survival duration.
* Reward sparsity.
* Frequency of successful interventions.
* Repeated ineffective behaviors.
* Diagnostic classifications of unsuccessful discovery attempts.

Failure classifications must be supported by evidence. Include an unknown category rather than inventing causal explanations.

G15 — Open-ended learning progress
Plot the growth of verified discoveries, functional artifacts, reusable capabilities and endogenous discovery opportunities over extended experimental horizons.
Determine whether learning continues, saturates, regresses or accelerates.
Do not equate arbitrary novelty with useful open-ended learning.

26.3 Primary benchmark dashboard
Build a dashboard with the following primary research views.

Overview
Display the currently selected learner architecture, source commit, training status, elapsed runtime, cumulative environmental transitions, verified discoveries, deepest verified discovery dependency chain, retained capabilities and computational expenditure.

Architecture comparison
Display all comparable learner architectures simultaneously.
Allow switching the horizontal axis between environmental experience, wall-clock time and computational expenditure.
Allow filtering by experiment, world family, learner seed, architecture version and discovery level.
Do not combine scientifically incompatible experiments into a single comparison without clearly identifying the differences.

Discovery timeline
Maintain a chronological timeline of actual independently verified discoveries.
Each entry must display:

* Discovery description.
* Discovery level.
* First observed transition.
* First verified competence checkpoint.
* Verification interval.
* Supporting prediction and intervention results.
* Generalization results.
* Required prior capabilities.
* Supporting evidence and replay links.

Distinguish candidate discoveries from confirmed discoveries.

Continual learning
Display retention matrices, forward-transfer curves, backward transfer, forgetting rates and acquisition cost across successive learning phases.
Allow inspection of individual capabilities rather than only aggregate scores.

Architecture introspection
Display actual measured outputs from the learner where available, including:

* Predictive model outputs.
* Prediction errors.
* Proposed actions and goals.
* Learned skills.
* Skill selection and reuse.
* Planning horizon.
* Memory utilization.
* Parameter-update statistics.

Do not fabricate internal reasoning or natural-language descriptions of thoughts.

26.4 Interactive discovery replay
Implement replay visualization for significant discoveries and representative failures.
Provide synchronized displays of:

1. The actual physical world state, visible only to the researcher.
2. The learner's actual restricted sensory observations.
3. The learner's selected elementary actions.
4. Communication symbols.
5. Energy and resource changes.
6. Predicted consequences, when available.
7. Actual consequences.
8. Prediction errors.
9. Subsequent changes in behavior.
10. Independent discovery verification results.

Include play, pause, timestep stepping, playback speed and trajectory selection.
Where learned high-level skills exist, visualize both the selected skill and the elementary actions through which it is executed.
Provide side-by-side comparisons between CAM and baseline learners interacting with equivalent worlds.

26.5 Implementation and persistence
Build the visualization system as a standalone research tool, independent of any particular LLM conversation.
Use an appropriate lightweight interactive visualization framework, such as Plotly with a generated HTML dashboard, or an equivalent existing project framework.
The dashboard must be accessible through the research server using an appropriately isolated, authenticated interface.
Support exporting a self-contained HTML report that can be opened independently.
Where supported, present updated reports as Claude Artifacts for convenient inspection, but do not rely on Claude Artifacts as the sole data store or visualization implementation.
Automatically regenerate the dashboard after completed evaluation checkpoints and experiment milestones.
Use a read-only telemetry pipeline so visualization does not interfere with training, alter experimental outcomes or expose evaluator-side information to learners.
Maintain separate public-to-researcher and learner-visible data paths.

26.6 Required artifact outputs
For every significant experiment, generate and preserve:

```
reports/
  latest/
    index.html
    summary.md
    metrics.json
    benchmark_curves.csv
    discovery_registry.jsonl
    retention_matrix.csv
    architecture_comparison.csv

    figures/
      discovery_vs_steps.png
      discovery_probability.png
      acquisition_cost.png
      forward_transfer.png
      discovery_complexity.png
      retention_curves.png
      retention_heatmap.png
      discovery_vs_compute.png
      architecture_ablations.png
      learned_skills.png
      skill_hierarchy.svg
      causal_prediction.png
      generalization.png
      failure_diagnostics.png

    replays/
    MANIFEST.sha256
```

Maintain immutable experiment-specific versions in addition to the latest dashboard.
Export publication-quality SVG or PDF versions of significant figures.
Push summary reports, graphs, manifests and appropriate evidence to GitHub.
Store large checkpoints and trajectory archives using the existing durable artifact infrastructure rather than bloating the source repository.

26.7 Statistical and reporting standards
Every comparative figure must identify:

* Experimental conditions.
* Learner architectures.
* Number of independent seeds.
* Experience and compute budgets.
* Evaluation distributions.
* Relevant confidence intervals.
* Missing, censored or incomplete observations.
* Whether the experiment is developmental or confirmatory.

Use appropriate hierarchical statistical procedures accounting for learner seeds and world-level dependence.
Do not treat thousands of observations from the same trained learner as thousands of independent learner trials.
Do not smooth away failures, conceal regressions or fabricate intermediate data.
Only report discovery timing at the temporal resolution supported by the actual checkpoints.
If a metric has not been measured, display NOT MEASURED.
If an experiment is running, display IN PROGRESS.
If no discovery has been verified, display zero verified discoveries.
Do not populate production dashboards with hypothetical positive results or placeholder measurements.

26.8 Execution requirement
Assign a dedicated visualization and research telemetry workstream immediately.
Build the minimum viable dashboard alongside the CAM integration and initial baseline experiments.
Populate it with the existing experimental evidence where compatible, clearly labeling historical and current results.
Do not delay learning experiments for dashboard development.
Every completed experiment must automatically produce its applicable benchmark figures and machine-readable results.
Include the dashboard location, latest experiment IDs, source commits and evidence links in the project's durable progress records.
The research program should reach a state where the project owner can independently inspect the empirical evidence for or against CAM's superlearning hypothesis at any point during development.
The visualization system is not a marketing dashboard. It is a scientific instrument for understanding how intelligence is acquired.

Operator note with this part (2026-12-08): free disk space if it becomes a bottleneck, clearing only what is backed up or no longer needed.
