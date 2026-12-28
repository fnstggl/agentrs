# Research directive: learning competence and scientific failure diagnosis

**Status: in force.** Given by the project owner on 2026-12-25 with the instruction: "THIS IS EXTREMELY IMPORTANT TO REMEMBER AND ADD IN THE .MD FILES OF THE REPO".
It supplements `RESEARCH_BRIEF.md` and overrides its execution priorities wherever they conflict. Copied word for word; do not edit, shorten or paraphrase.
Read this file first after every context reset, then `RESEARCH_STATE.md`.

---

## Part 1. The directive

IMPORTANT RESEARCH DIRECTIVE — LEARNING COMPETENCE AND
SCIENTIFIC FAILURE DIAGNOSIS

This supplements the previous research specification and overrides
its execution priorities wherever they conflict.

Preserve the ultimate objectives, environments, meta-learning,
recursive self-improvement, simulation-to-real transfer, rigorous
evaluation and existing spending restrictions.

I am concerned that the previous specification could lead you
to build an enormous amount of infrastructure while substantially
underdeveloping the actual learning algorithm.

The central research contribution must be the learning algorithm.

The physics engines, experiment infrastructure, evaluation
frameworks and recursive improvement machinery exist to support
the discovery of that algorithm.

Do not optimize for completing a checklist of architectural
components.

Do not optimize for the number of experiments conducted.

Do not optimize for producing positive results.

Optimize for developing the strongest learning mechanisms you
can and establishing precisely what they can and cannot learn.

A scientifically informative negative result is valuable.

A negative result from an inadequately trained, insufficiently
expressive or poorly implemented learner is inconclusive about
the broader research hypothesis.

============================================================
1. REQUIRE ACTUAL LEARNING COMPETENCE
============================================================

Before expanding the research infrastructure substantially,
implement a small end-to-end version of the learning system
and establish its actual learning capabilities.

Maintain the complete integrated design, including both physics
engines, live neural network experiments, meta-learning and the
recursive improvement interface.

Initially concentrate implementation and experimentation effort
on the learning machinery itself.

Build an automatically evaluated competence ladder.

Level 0
Fit a small, consistent collection of training episodes.

Level 1
Infer previously unknown continuous parameters from observations.

Level 2
Distinguish different mathematical mechanisms that produce
similar initial observations.

Level 3
Infer hidden state, delayed effects, hysteresis, changing
relationships and partially observed dynamics.

Level 4
Choose informative experiments independently, including
experiments whose value is only apparent after subsequent actions.

Level 5
Construct a representation, computational feature, latent
variable or executable abstraction that was absent from the
initial hypothesis collection.

Level 6
Acquire unfamiliar mechanisms more efficiently after experience
on other environments.

Level 7
Transfer that learning advantage across structurally different
environments and independently implemented simulators.

Level 8
Transfer useful learning procedures from simulated physics to
actual neural network training experiments.

Level 9
Autonomously improve the underlying learning algorithm.

Level 10
Autonomously improve the procedure responsible for generating
future learning algorithm improvements.

For every level implement:

- A clearly defined behavioral test.
- A known achievable positive control.
- An appropriate negative control.
- A strong fixed baseline.
- A measurement of learning from experience.
- An adversarial generalization test.
- Explicit failure diagnostics.

These levels are diagnostic milestones.

They should guide the allocation of research effort without
permanently preventing exploration of other levels.

Do not claim a level is achieved merely because its corresponding
software component exists.

============================================================
2. BUILD THE LEARNER BEFORE EXPANDING THE UNIVERSE
============================================================

Avoid spending most of the project constructing increasingly
elaborate simulated environments.

Begin with a sufficiently expressive environment that contains
genuinely difficult learning problems.

Once that exists, prioritize improving the learner until you
understand its limitations.

For the first substantial learning investigation, aim to allocate
approximately:

60-70% of research effort to learning architectures, objectives,
training, optimization and failure diagnosis.

15-20% to environment development.

The remainder to evaluation, transfer and recursive improvement.

These are initial allocation guidelines, not fixed requirements.

Increase environment complexity as the learner becomes competent
or when existing environments are demonstrably inadequate for
testing a hypothesis.

Do not make the learner artificially successful by restricting
the environment to its existing hypothesis language.

============================================================
3. PREVENT THE COLD-START LEARNING PROBLEM
============================================================

The components of this system depend on each other.

A weak world model cannot identify useful experiments.

A weak experiment policy cannot collect useful evidence.

A weak belief updater cannot extract structure from that evidence.

A weak abstraction mechanism cannot create transferable knowledge.

A weak self-improver cannot reliably distinguish promising
architectural changes from noise.

Training all these components simultaneously from random
initialization may produce a system that learns almost nothing.

Explicitly investigate staged training and bootstrapping.

Initially train the belief updater and world model using
informative intervention sequences generated independently of
the learner.

Use several sources of training experience:

- Random interventions.
- Diverse and space-filling interventions.
- Fixed scientifically motivated intervention sequences.
- Expensive branching searches on training environments.
- Privileged training-only intervention planners.
- Successful and unsuccessful learner-generated trajectories.

Keep privileged supervision entirely separate from the final
evaluation and account for its cost.

Determine whether the learner can extract knowledge when
excellent evidence is available.

Then train experiment selection against a competent updater.

Then progressively replace assisted trajectories with the
learner's own trajectories.

Then jointly optimize the components.

Compare this training procedure against end-to-end training
from scratch.

Quantify how much assistance is necessary and whether the
learner remains competent after assistance is removed.

============================================================
4. DEVELOP SUBSTANTIAL LEARNING ARCHITECTURES
============================================================

Do not satisfy the primary learning objective solely through:

- Linear regression over engineered features.
- A weighted combination of existing solvers.
- Learning one scalar forgetting coefficient.
- Hyperparameter tuning.
- Hand-coded Bayesian updates.
- Retrieval of previous solutions.
- Selection among a small fixed list of hypotheses.

These are valuable baselines and components.

At least two primary candidate architectures must be capable
of learning substantially different internal computations
for processing new evidence.

Begin with the following concrete candidates.

ARCHITECTURE A — RECURRENT META-LEARNED WORLD MODEL

Implement a neural model containing:

An observation and action encoder.

An evolving latent representation of the current world.

A recurrent evidence updater.

A predictive decoder.

An uncertainty estimation mechanism.

A trainable experiment policy.

A possible implementation is:

e_t = Encoder(observation_t, action_t)

prediction_t = Decoder(h_t, action_t)

error_t = observation_t - prediction_t

h_next = RecurrentUpdate(
    h_t,
    e_t,
    error_t,
    uncertainty_t
)

future_prediction = Decoder(
    h_next,
    proposed_action
)

The implementation must respect temporal ordering.

Each observation is predicted before the corresponding
observation is incorporated.

Train the recurrent updater through sequences of observations.

The training objective should measure predictive accuracy
on disjoint future interventions after each amount of evidence.

The model must receive credit for creating an internal state
that makes future learning and prediction effective.

ARCHITECTURE B — LEARNED FAST-WEIGHT ADAPTATION

Maintain slow parameters shared across environments and
temporary fast parameters specific to the current environment.

Initialize temporary parameters at the beginning of each world.

A possible implementation is:

prediction = WorldModel(
    observation,
    action,
    slow_weights,
    fast_weights
)

error = actual_outcome - prediction

delta_weights = LearnedUpdater(
    activations,
    error,
    previous_updates,
    uncertainty,
    internal_state
)

fast_weights = fast_weights + delta_weights

Train LearnedUpdater according to downstream performance
after multiple such updates.

Start with computationally efficient low-rank updates:

delta_W = A @ B.T

where A and B are produced by the learned update mechanism.

Compare against ordinary gradient descent, recursive least
squares, fixed plasticity rules and learned scalar learning rates.

Investigate whether the learned updater discovers qualitatively
different ways to respond to different kinds of evidence.

ARCHITECTURE C — RELATIONAL AND STRUCTURAL LEARNING

Represent entities and interaction relationships using a
variable-size graph.

Learn representations for individual entities, interactions,
latent properties and temporally persistent state.

Permit the creation and revision of candidate relationships.

Investigate whether the learner can discover:

- Previously unobserved interactions.
- Hidden causal variables.
- Delayed dependencies.
- Conditional relationships.
- Reusable computational operations.
- Useful decompositions into subproblems.
- Relationships involving more than two objects.
- Alternative coordinate systems or internal representations.

Evaluate on changes in object count, topology, physical scale
and mathematical law.

Avoid encoding the correct underlying relationships directly
into the input representation.

Additional architectures should explore symbolic induction,
program synthesis, learned plasticity, predictive coding,
hierarchical inference, dynamic representation growth,
evolutionary algorithm discovery and other substantially
different approaches.

These are starting points.

You are encouraged to identify and develop better ideas.

Do not implement every candidate superficially.

Develop promising candidates deeply enough that their actual
capabilities and limitations become measurable.

============================================================
5. REQUIRE TRAINING ADEQUACY BEFORE INTERPRETING FAILURE
============================================================

For every substantial candidate learner, investigate whether
the training procedure is actually capable of teaching it.

Verify numerical gradients where applicable.

Check that parameters receive meaningful learning signals.

Measure parameter changes, update magnitudes, activation
statistics, prediction errors and training stability.

Check that the model can intentionally overfit a tiny,
consistent collection of training episodes.

Check that it can learn a known identifiable synthetic
relationship on fresh episodes.

Run learning curves at multiple training budgets.

Use approximately logarithmically spaced checkpoints.

For example:

16 worlds
64 worlds
256 worlds
1,024 worlds
4,096 worlds
16,384 worlds

Extend or reduce this schedule according to measured CPU
throughput and convergence.

These numbers are starting points, not evidence that a
particular amount of training is sufficient.

Investigate at least several model capacities and learning
rates for serious candidate architectures.

For example, begin with recurrent hidden sizes of:

16
64
128

Where feasible, investigate substantially larger models
before deciding that a representation lacks capacity.

If training performance remains poor, investigate:

- Incorrect implementation.
- Incorrect gradients.
- Vanishing or exploding gradients.
- Insufficient model capacity.
- Poor conditioning.
- Inappropriate learning rates.
- Inadequate training duration.
- Incorrect objective.
- Sparse or misleading training signals.
- Excessively difficult initial curriculum.
- Insufficient observability.

If training succeeds but validation fails, investigate
generalization independently.

If all tested budgets are still producing substantial
improvement, classify the experiment as training-limited.

Do not describe an unconverged, underpowered experiment as
evidence against an entire architectural family.

Do not equate low training error with general intelligence.

============================================================
6. BUILD DIAGNOSTICS THAT CATCH FAKE LEARNING
============================================================

Implement adversarial controls before trusting the main
research results.

DIAGNOSTIC A — EVIDENCE DEPENDENCE

Compare the trained learner under:

Correct observations.

Scrambled observation outcomes.

Observations from unrelated worlds.

Reversed or contradictory evidence.

No observation history.

Reset temporary state.

Reset learned parameters.

Determine how much performance depends on the correct
relationship between interventions and outcomes.

DIAGNOSTIC B — SPURIOUS CORRELATION

Construct a synthetic dynamical system such as:

v_next = d * v + s * u + noise

where d is unknown damping and s is a hidden sign.

During training introduce an irrelevant observable that
correlates with s.

During evaluation independently randomize and reverse
that correlation.

Verify that an apparently excellent ordinary validation
score can coexist with failure under this intervention.

Train a second model with the correlation removed.

Use this diagnostic to check whether the research
infrastructure can detect shortcut learning.

DIAGNOSTIC C — DELAYED EXPERIMENT VALUE

Create a four-channel environment.

One uniformly random channel contains a uniformly random
hidden binary answer.

The learner has two experiments.

SCAN reveals which channel contains the answer but does
not reveal the answer.

READ(i) reveals the answer if i is the correct channel
and returns zero otherwise.

The agent then predicts the hidden answer.

The best fixed two-experiment sequence achieves 75%.

The optimal adaptive strategy achieves 100%.

A single READ achieves 62.5%.

A single SCAN achieves 50%.

An experiment selector trained exclusively for immediate
predictive improvement will undervalue SCAN.

Use this to verify multistep credit assignment.

Then construct substantially harder continuous and physical
versions where the experiment sequence must be discovered.

Vary action ordering and the relationship between observations
and future actions.

Passing the simple diagnostic demonstrates functional
competence only.

DIAGNOSTIC D — STRUCTURAL NOVELTY

Train on one collection of mathematical mechanisms.

Test separately on:

New parameters.

New combinations of known mechanisms.

Previously unseen mechanisms.

Different causal graph structures.

Different numbers of entities.

Different observation mappings.

Different physical simulation implementations.

Previously unseen domains.

Do not collapse these into a single generalization score.

DIAGNOSTIC E — CONTRADICTORY WORLD HISTORY

Create matched worlds where the same current observation
and prediction error demand different updates because of
different preceding histories.

For example, a sudden acceleration might represent:

A temporary sensor error.

A persistent change in a force.

A newly activated interaction.

A delayed consequence of an earlier intervention.

The learner must infer which explanation is appropriate
from the preceding evidence.

Evaluate whether it learns different update behaviors
instead of merely increasing or decreasing a global
learning rate.

DIAGNOSTIC F — REPRESENTATION INSUFFICIENCY

Construct environments whose true mechanisms cannot be
represented by the initial explicit hypothesis collection.

Allow the learner to modify its internal representations.

Measure whether any new representation improves genuinely
unseen intervention predictions.

Remove the new representation and repeat the evaluation.

Distinguish representation discovery from simply searching
a larger manually specified library.

============================================================
7. DEVELOP A LEARNING CURRICULUM
============================================================

Do not immediately expose an untrained learner to millions
of maximally complicated unrelated universes.

Investigate a progression of environments that establishes
increasingly powerful learning capabilities.

Begin with:

Continuous parameter inference.

Simple causal structure discovery.

Nonlinear interactions.

Multiple interacting objects.

Hidden state.

Delayed effects.

Partial observability.

Competing explanations.

Changing regimes.

Hierarchical physical mechanisms.

Previously unseen mathematical structures.

Cross-engine and cross-domain transfer.

Retain earlier environments throughout training.

Measure catastrophic forgetting.

Compare:

Random environment sampling.

A fixed progressive curriculum.

A curriculum selected according to measured learning progress.

Adversarially generated failure cases.

Self-generated environments.

Reward curriculum selection according to improvement on a
separate independent future training distribution.

Prevent the learner from choosing only easy environments.

Keep external evaluation distributions independent of the
curriculum.

Investigate whether curriculum structure itself is a
major source of learning efficiency.

============================================================
8. MEASURE WHETHER THE LEARNER IS ACTUALLY BECOMING
BETTER AT LEARNING
============================================================

For each checkpoint, evaluate on the same independent
collection of unfamiliar development worlds.

Record performance after:

0 observations
1 observation
2 observations
4 observations
8 observations
16 observations
32 observations

Adapt these budgets when interventions have unequal costs.

Measure separately:

Starting knowledge.

Improvement per observation.

Improvement per unit of computation.

Experiment selection quality.

Ability to exploit identical observations.

Asymptotic attainable performance.

Retention of previously learned capabilities.

For a lower-is-better error measure E, calculate:

adaptation_gain(k, b) = E(k, 0) - E(k, b)

where k is previous experience and b is the amount of
new evidence.

Compare the entire adaptation curve across checkpoints.

Control for different initial prediction quality and
different available headroom.

Use common predictors and matched starting states wherever
possible.

Do not infer faster learning from a better initial
prediction alone.

Do not infer faster learning from an artificially worse
initial prediction that creates more room to improve.

Perform component swaps among:

Early experiment selector and early updater.

Late experiment selector and early updater.

Early experiment selector and late updater.

Late experiment selector and late updater.

Also replay identical intervention histories through
all compatible update mechanisms.

Identify where improvements actually originate.

============================================================
9. REQUIRE CAUSAL FAILURE DIAGNOSIS
============================================================

Whenever an important candidate architecture fails,
do not immediately move to another arbitrary architecture.

First identify the binding limitation.

Run controlled interventions.

Replace the experiment selector with an excellent training-only
planner.

Replace the representation with a privileged representation.

Provide additional evidence.

Increase training duration.

Increase model capacity.

Provide a more informative objective.

Remove irrelevant inputs.

Simplify individual sources of difficulty.

Replace learned components individually with known competent
reference implementations.

Measure which intervention restores performance.

Use these interventions to determine where the system fails.

Maintain a failure ledger containing:

Observed failure.

Competing explanations.

Experiment capable of distinguishing those explanations.

Measured result.

Most likely cause.

Remaining uncertainty.

Architectural modification motivated by the result.

Outcome of that modification.

Each major negative result should produce a more informed
research hypothesis.

Before abandoning a promising architecture, investigate at
least two materially different explanations for its failure
when computationally feasible.

Do not manufacture additional experiments when the evidence
already identifies a decisive limitation.

============================================================
10. PRESERVE RADICAL ARCHITECTURAL EXPLORATION
============================================================

Do not become committed to the initial implementation.

Investigate whether conventional neural network assumptions
are themselves limiting learning efficiency.

Potential research directions include:

Networks that construct new computational modules.

Neural systems that invent their own update equations.

Learned structural credit assignment.

Persistent executable mathematical abstractions.

Neural systems that modify representations in response to
unexplained prediction errors.

Hierarchical program discovery.

Systems with separate mechanisms for immediate learning,
consolidation and abstraction.

Generative internal simulations used to train new skills.

Learned criteria for identifying useful experiments.

Systems that generate their own training objectives.

Learning mechanisms that operate locally without requiring
global gradient updates for every new observation.

Systems that dynamically allocate computation according to
uncertainty and expected information value.

Active causal discovery combined with representation learning.

Learned algorithms that determine when to distrust previous
knowledge.

Reserve research effort for hypotheses outside this list.

For each substantially different idea, explain what existing
limitation it is intended to overcome.

Do not count a new learning rate, alternative initialization
or slightly different scoring function as a fundamentally
new learning architecture.

Simple algorithms are allowed to win.

Architectural sophistication is not itself evidence of
intelligence.

============================================================
11. PREVENT FAKE RECURSIVE SELF-IMPROVEMENT
============================================================

The self-improvement mechanism must be capable of modifying
the learning process itself.

Permit bounded changes to:

Representations.

Internal computational connectivity.

Evidence update mechanisms.

Temporary and persistent state.

Memory creation and consolidation.

Learning objectives.

Training curricula.

Experimental design.

Structural hypothesis generation.

Credit assignment.

Candidate evaluation strategies within the fixed trusted
evaluation boundary.

Proposal generation.

The procedure used to improve these mechanisms.

Maintain three separate demonstrated capabilities.

A system that becomes better at solving environments.

A system that becomes better at learning environments.

A system that becomes better at producing improved learners.

These must have independent evaluations.

For the third capability, compare early and late improvers
on identical fresh starting learners with identical
information and research budgets.

Require an actual machine-generated modification that
changes the behavior of a subsequent improvement cycle.

Count every attempted modification, rejected candidate,
training run and nested evaluation.

Claude-authored algorithm improvements belong in a separately
labeled engineering lineage.

Never attribute Claude's own reasoning to the autonomous
learner.

Preserve the previous specification's trusted evaluator,
sandbox boundaries, holdouts and cost controls.

============================================================
12. MAKE THESE REQUIREMENTS EXECUTABLE
============================================================

Implement a research verification command.

For example:

python -m discovery.audit

It should independently reconstruct the research status
from saved checkpoints, raw measurements, experiment
manifests and evaluation outputs.

It should report:

Implementation completeness.

Training adequacy.

Learning competence by level.

Generalization by novelty type.

Sensitivity to actual evidence.

Shortcut-learning diagnostics.

Meta-learning evidence.

Recursive-improvement evidence.

Compute accounting.

Unresolved failure explanations.

Outstanding experiments.

For each scientific claim return one of:

SUPPORTED
UNSUPPORTED
INCONCLUSIVE
NOT TESTED

For research execution separately report whether the required
experiments were completed correctly.

A scientifically negative experiment can pass the execution
audit.

A missing experiment cannot.

Create deliberate broken implementations to verify that the
audit catches:

A learner ignoring observations.

A learner exploiting an environment identifier.

An updater that never changes state.

A policy that only values immediate rewards.

A learner that retrieves memorized answers.

A self-improver that merely copies its parent.

An apparent improvement caused by increased compute.

Maintain a persistent RESEARCH_STATE.md that records the
current strongest learner, outstanding bottleneck, most
important next experiment and exact resume commands.

Update it after every substantial research iteration.

Preserve the research requirements across context resets.

Do not silently weaken acceptance tests to make an
architecture pass.

Any result-informed test change must be recorded and use
fresh confirmation data.

============================================================
13. EXECUTION PRIORITIES
============================================================

Your immediate objective is to establish a genuinely
functional learning and meta-learning system.

Start by auditing the existing code.

Identify what can be reused.

Build the smallest meaningful integrated environment.

Build the learning competence tests.

Develop and train the first substantial candidate learner.

Diagnose its failures in depth.

Develop a materially different competing learner.

Compare them under matched conditions.

Improve the strongest candidates.

Expand the environment difficulty and diversity.

Establish clean cross-domain transfer experiments.

Develop and evaluate autonomous recursive improvement.

Maintain integration with actual neural network experiments
throughout.

Do not stop after implementing the benchmark.

Do not stop after implementing the first learner.

Do not stop after the first set of negative results.

Continue through substantive evidence-driven research
iterations within the available resources.

Local CPU only.

Zero additional spending.

No GPU rentals or paid APIs without separate authorization.

If resource limitations prevent a meaningful experiment,
record exactly what remains unresolved, the estimated
resources required and a deterministic resume command.

Do not compensate for inadequate resources by silently
lowering the scientific standard.

The primary question throughout this research is:

WHAT IS PREVENTING THIS SYSTEM FROM BECOMING A
SUBSTANTIALLY BETTER LEARNER, AND WHAT NEW LEARNING
MECHANISM COULD REMOVE THAT LIMITATION?

Keep returning to that question.

Begin implementation and experimentation now.

---

## Part 2. The owner's recommendation and reasoning (same message)

---

My actual recommendation
I would make one fundamental change to how you've been approaching this project.

Previously, we've been asking:
Can we build an architecture that demonstrates compounding intelligence?

I would spend the next substantial research effort asking:
Can we build a learner that discovers fundamentally unfamiliar mechanisms, identify exactly what limits its ability to learn, and systematically remove those limitations?

If the learner struggles with hidden state, spend an entire research cycle developing better latent representations.

If it struggles with long-term experiment selection, spend an entire research cycle developing better credit assignment.

If it struggles with transfer, investigate what representations and learning procedures are genuinely shared across domains.

If it struggles with modifying itself, investigate the search space and the quality of the improvement signal.

That's how I would operate this as a serious AI research laboratory.

There is no prompt that guarantees Claude will discover a revolutionary learning algorithm. But we can make it substantially harder for Claude to conduct an inadequate experiment and mistake that for evidence that the underlying idea doesn't work.

7. How I would enforce this beyond prompting
There is one other important thing I would do.
Have Claude build an executable research supervisor.
Claude Code supports Stop hooks that can run verification commands when Claude attempts to finish a task and return it to work if the checks fail. Its own documentation recommends executable verification for requirements that need reliable enforcement. [Claude Code Docs](https://code.claude.com/docs/en/best-practices?utm_source=chatgpt.com)
I would eventually connect that to the research audit described above.
The supervisor should prevent Claude from declaring completion when:

* Required learning experiments haven't been conducted.
* Training adequacy hasn't been investigated.
* Negative controls haven't been run.
* The strongest baseline hasn't been evaluated.
* A major failure hasn't been investigated.
* Reported measurements cannot be reproduced from saved results.

It should never require a positive scientific result before allowing Claude to finish. That would create an incentive to keep modifying the experiment until something appears successful.
For stronger enforcement, the final evaluation and verification code should ultimately be maintained separately from the code Claude is optimizing.


(IM RUNNING THIS TO AVOID THIS:


I think there's a fairly serious problem with the previous prompt, despite how detailed it is. It gives Claude an enormous amount of engineering work to complete, and relatively little incentive to spend disproportionate effort figuring out why the underlying intelligence isn't emerging.

I could easily see Claude building two impressive physics engines, implementing 16 different learning mechanisms, running thousands of experiments, producing a beautiful research report, and concluding that none of the approaches meaningfully generalize.

And we would have learned very little about whether a fundamentally better learning algorithm is possible.

I would change the research scaffolding substantially.

1. How I think Claude will fail
I went back through your actual [agentrs research branch](https://github.com/fnstggl/agentrs/pull/3). Several of these failure modes have already happened.

Failure mode	What Claude might do	Guardrail
Underpowered learner	Build a small regression model with a few learned coefficients and call it meta-learning.	Require learning mechanisms capable of changing representations, internal state and evidence processing.
Checklist optimization	Implement 16 mediocre mechanisms instead of developing two excellent ones.	Require demonstrated learning competence before expanding architectural breadth.
Insufficient training	Train for a small number of episodes, observe poor results and abandon the architecture.	Require training curves, capacity sweeps, optimization diagnostics and evidence of convergence.
Artificial generalization	Generate millions of worlds that are variations of the same underlying equation.	Hold out mathematical mechanisms, causal structures and independently implemented simulators.
Fake meta-learning	Learn a good initial prediction without learning how to acquire new information.	Measure the improvement produced by identical new evidence across checkpoints.
Hand-engineered intelligence	Encode the correct scientific reasoning into features, candidate hypotheses and decision rules.	Test how much intelligence remains when learned components are reset.
Fake recursive improvement	Perform automated hyperparameter search and describe it as RSI.	Require the improved system to become measurably better at producing subsequent improvements.
Premature abandonment	Run three unsuccessful architectures and conclude the broader hypothesis is unsupported.	Require causal failure diagnosis and targeted architectural redesign before drawing conclusions.
Your previous experiments demonstrate why this matters.

Phase 7: The benefit of practice survived scrambling the correct answers. The learner benefited from seeing inputs without necessarily learning from its mistakes.
Phase 8: Four attempts at learning update rules failed to beat the strongest fixed rule.
OpenWorld: A trained neural learner beat a scripted baseline by 0.184 on familiar families, yet performed 0.065 worse than its own untrained architecture on unfamiliar families.
Current efficiency experiment: The learned circuit experiment selector uses ridge regression over engineered features with a one-step horizon. The learned update rule combines five existing inference algorithms.
Those are legitimate experiments. They are substantially narrower than the learning algorithm you're trying to discover.

2. I ran a small experiment to demonstrate the problem
I built a miniature recurrent neural learner locally and trained it to discover how unfamiliar dynamical systems respond to interventions.

Each world followed a simple hidden law.

v
t
+
1
=
d
v
t
+
s
u
t
+
ϵ
t
v 
t+1

 =dv 
t

 +su 
t

 +ϵ 
t

 
Where:

d
d is an unknown damping coefficient.
s
s determines whether an applied force produces a positive or negative response.
u
t
u 
t

  is the intervention.
ϵ
t
ϵ 
t

  is measurement noise.
The learner received four observations and had to predict the direction of the response to a new intervention.

I deliberately introduced an irrelevant environmental feature that happened to correlate with the underlying law during training.

I trained five independent models per condition, each on 16,384 generated episodes, and evaluated them on 4,096 fresh worlds.

Evaluation	Trained with shortcut	Trained with shortcut randomized
Familiar distribution	100%	100%
Irrelevant feature randomized	70.9%	100%
Irrelevant correlation reversed	40.7%	100%
Actual evidence scrambled, feature randomized	50.8%	50.5%
Three of the five shortcut-trained models fell below 4% accuracy when I reversed the correlation.

All five had previously achieved 100% validation accuracy.

This is a deliberately simple diagnostic. A hand-written estimator also solved it perfectly, so it establishes nothing about frontier-level learning. It demonstrates how easily a seemingly successful meta-learning experiment can conceal a fundamentally wrong strategy.

This is also a recognized problem in the meta-learning literature. Models can learn to solve training tasks while ignoring the evidence they're supposed to learn from. 

I would require Claude to build these kinds of adversarial tests into the infrastructure from day one.

3. The deepest problem is that the learning components depend on each other
This is probably the most important technical issue.

Imagine we successfully implement everything in the previous prompt.

A world model.
An experiment-selection policy.
A learned belief updater.
An abstraction mechanism.
A memory system.
A recursive improvement mechanism.
We initialize them and begin training.

Here's what could happen.

Weak world model
Cannot recognize usefulexperiments
Collects uninformativeevidence
Updater receives little usefultraining signal
Poor abstractions andmemory
Self-improver sees noisyresults
Cannot distinguish goodarchitectural changes
The system can get stuck because each component needs another component to already be competent before it can learn effectively.

Even a theoretically excellent architecture could fail under these conditions.

A concrete example
I constructed and exhaustively evaluated another small environment.

There are four channels. One contains a hidden answer, either positive or negative.

The agent has two experiments available before it must predict the answer.

Scan: Reveals which channel contains the answer, but reveals nothing about the answer itself.
Read: Reads one channel. An incorrect channel returns zero.
Here are the exact achievable accuracies.

First experiment	Immediate accuracy	With random second experiment	With optimal second experiment
Scan	50%	60%	100%
Read	62.5%	70%	75%
A learner trained to maximize immediate information about the answer learns to read.

A learner trained on the outcome of two experiments with an initially random continuation policy also prefers reading.

Yet scanning first is the optimal strategy.

The learner has to understand how to exploit the information from scanning before it can recognize the value of scanning.

This is exactly the kind of problem I expect in your simulated physics environments, except vastly more complicated.

It also suggests how we should train the system.

4. How I would actually scaffold the intelligence
I would develop the learning system through progressively harder competencies, while keeping the integrated architecture operational.

Stage A. Teach it to extract knowledge from excellent evidence
Initially, remove experiment selection as a bottleneck.

Give the learner extremely informative sequences of interventions in training worlds. Use expensive branching, privileged training-only experiment planners and diverse randomized interventions to generate those sequences.

Train it to infer the underlying dynamics from that evidence.

For example:

A stationary object accelerates after another object approaches.
Removing that object causes acceleration to decay gradually.
Reintroducing it produces a different response.
The learner must infer that some unobserved state persists between interactions.
The critical question is whether it can discover that hidden state through its own learned representations.

If it cannot learn from excellent evidence, spending more time improving its experiment-selection policy is unlikely to help.

Stage B. Teach it how to investigate
Once the learner can use informative evidence, train it to obtain that evidence itself.

Fork thousands of training-world states.

From each state, execute alternative sequences of interventions and measure how much the resulting knowledge improves future predictions and decisions.

Train the experiment policy on those outcomes.

Gradually remove the privileged training assistance and measure how much competence survives.

Stage C. Teach it how to change its own beliefs
This is where I would concentrate a substantial portion of the original research.

I want several genuinely different approaches to learning how to update internal knowledge.

Architecture	What it learns
Recurrent neural world model	How to encode a history of observations into an evolving internal representation.
Learned fast weights	How new observations should directly change temporary neural parameters.
Learned local plasticity	How individual connections should update based on experience and prediction errors.
Neural program induction	How to construct executable explanations from observations.
Object-centric causal model	How to discover entities, relationships and causal mechanisms.
Learned optimization	How to modify the underlying process through which models acquire knowledge.
Dynamic architecture growth	When existing representations are insufficient and new computational structures are needed.
I would start by seriously developing the first two or three, while maintaining the others as competing research directions.

A crucial distinction is whether the learner can invent a new representation when its existing representation cannot explain the evidence.

That deserves its own research objective.

Stage D. Teach it how to improve its learning procedure
Only once we have an informative learning signal can we reliably reward the system for improving its learning algorithm.

Otherwise, the self-improver is effectively searching through noise.

I would allow three distinct levels of modification.

Level	Editable components
Learning	Representations, memory, update equations, experiment selection and neural connectivity.
Meta-learning	Objectives, credit assignment, learning rules, training distributions and optimization procedures.
Recursive improvement	How the system identifies weaknesses, generates improvements, designs tests and selects successors.
All three should exist in the initial implementation. Their training and evaluation should be staged according to their dependencies.

5. The most important guardrail is a competence ladder
I would make Claude maintain an automatically evaluated table like this throughout the project.

Level	Required demonstration
0	Can the learner fit a small, consistent training dataset?
1	Can it infer an unknown parameter from new observations?
2	Can it distinguish competing mathematical laws?
3	Can it discover hidden state and delayed causal effects?
4	Can it independently choose informative experiments?
5	Can it invent representations for previously unrepresentable mechanisms?
6	Does previous experience make unfamiliar mechanisms cheaper to learn?
7	Does that improvement transfer to independently constructed environments?
8	Does physics experience improve actual neural network research?
9	Can the system autonomously improve its own learning algorithm?
10	Can it improve its ability to produce subsequent improvements?
Every level should have positive controls, negative controls, adversarial tests and independent evaluation.

If Claude fails level 3, I want it investigating why it cannot discover hidden state, instead of spending the next eight hours building the remaining seven levels and eventually telling us nothing worked.
