# PROJECT: DISCOVERING A FUNDAMENTALLY MORE EFFICIENT LEARNING ALGORITHM

# Research directive — next major research cycle

Work in the repository:

fnstggl/agentrs

The previous research branch is:

claude/focused-pasteur-drc2o3

The specific previous research snapshot is:

671fcd70c429c9aa1f39817f7d784d05df7e3437

Read this entire instruction before making implementation decisions.

This is the new primary research assignment for the next research
cycle. It supplements and updates the previous research directive
and research brief.

Preserve all previous implementations, experiments, findings,
negative results, research history and experimental records.

Where this instruction changes the priorities or scientific
acceptance criteria of the previous assignment, use this instruction
for the new research.

Do not silently rewrite historical results.

============================================================
PART I. THE ACTUAL RESEARCH OBJECTIVE
============================================================

## 1. Ultimate objective

Our ultimate objective is to discover a fundamentally more
efficient paradigm for developing intelligence.

We are investigating whether it is possible to develop systems
capable of acquiring unfamiliar knowledge, discovering mechanisms,
conducting scientific research and improving their own learning
procedures with orders of magnitude less experience and computation
than conventional large-scale neural network training.

Our ambitions include:

- Human-level or better learning efficiency on unfamiliar tasks.
- Substantially reduced dependence on large-scale pretraining.
- Autonomous acquisition of new capabilities.
- Continual learning without catastrophic forgetting.
- Autonomous scientific investigation.
- Discovery of new learning algorithms.
- Recursive improvement of the learning process itself.
- Eventually, frontier-level intelligence with dramatically
  reduced total training cost.

These are research ambitions.

They are not established consequences of the current approach.

10x, 100x and 1,000x efficiency improvements are hypotheses
requiring increasingly strong independent experimental evidence.

The current project must establish the underlying capabilities
that could plausibly produce those improvements.

Do not claim that small simulation experiments demonstrate
frontier intelligence.

Do not extrapolate a small experimental improvement into
unsupported orders-of-magnitude projections.

Our immediate research question is:

Can a learning system acquire the process of discovering unfamiliar
mechanisms, become progressively more efficient at that process
through experience, transfer that acquisition ability across
fundamentally different environments, and subsequently improve
the procedures through which it learns?

Everything constructed in this research program must ultimately
serve that question.


## 2. What constitutes actual progress

There are six distinct capabilities we need to investigate.

CAPABILITY A — Learning a world

The learner observes a previously unknown environment and acquires
an accurate predictive and causal understanding of it.

CAPABILITY B — Learning how to investigate

The learner independently determines which experiments to conduct,
including experiments whose value is only apparent after subsequent
interventions.

CAPABILITY C — Learning how to learn

Experience in previous environments changes the learner's ability
to extract useful knowledge from new observations.

CAPABILITY D — Inventing representations

The learner recognizes when its existing representation cannot
adequately explain something and constructs a useful new abstraction,
computational structure or hypothesis.

CAPABILITY E — Improving the learner

The system autonomously proposes and validates modifications to
its underlying learning algorithm.

CAPABILITY F — Improving the improver

The system autonomously modifies the procedure through which it
produces improved learning algorithms, resulting in a measurably
better ability to produce subsequent improvements.

Measure these capabilities independently.

A system can possess A without B.

A system can possess A and B without C.

A system can possess C without D.

A system can possess E without F.

Do not conflate these.

The strongest version of our research thesis requires all six.


## 3. Research philosophy

Think from first principles.

You are allowed and encouraged to challenge every architectural
assumption inherited from the repository.

You are also encouraged to challenge the technical proposals
in this prompt when you have a scientifically defensible reason.

The architectures proposed below are concrete starting hypotheses.

They are not a declaration that we have already discovered the
correct approach.

Your job is to develop the strongest learning mechanisms you can
and experimentally determine what prevents them from becoming
substantially better.

Avoid optimizing for:

- Number of implemented components.
- Number of experiments.
- Number of passing unit tests.
- Number of architectures with different names.
- A superficially impressive benchmark score.
- Convenient positive conclusions.
- Making the final report sound successful.
- Demonstrating that code paths technically execute.

Optimize for:

- Genuine acquisition of unfamiliar capabilities.
- Generalization to structurally unfamiliar systems.
- Information obtained per experiment.
- Useful knowledge acquired per unit of computation.
- Increasing learning efficiency with previous experience.
- Independent improvement of the learning process.
- Precise scientific understanding of remaining limitations.

A disappointing but valid result is valuable.

A poorly designed negative experiment is inconclusive.

A component that exists in the code but has no demonstrated
causal effect on behavior has not established a capability.


============================================================
PART II. REVIEW THE EXISTING RESEARCH
============================================================

## 4. Inspect the repository before implementing anything

Inspect the current branch, commit history, local modifications,
available artifacts, available CPU and memory resources, running
processes and applicable repository instructions.

Read the relevant repository instructions and research documents.

At minimum:

AGENTS.md
CLAUDE.md

swm/results/swm3/discovery/RESEARCH_DIRECTIVE.md
swm/results/swm3/discovery/RESEARCH_STATE.md
swm/results/swm3/discovery/RESEARCH_BRIEF.md
swm/results/swm3/discovery/REPORT.md
swm/results/swm3/discovery/CONFIRMED.md
swm/results/swm3/discovery/PROTOCOL.md
swm/results/swm3/discovery/FAILURE_LEDGER.md
swm/results/swm3/discovery/HYPOTHESES.md
swm/results/swm3/discovery/NEGATIVE_RESULTS.md
swm/results/swm3/discovery/IMPLEMENTATION.md
swm/results/swm3/discovery/COSTS.md
swm/results/swm3/discovery/DISCOVERY_TRACES.md
swm/results/swm3/discovery/IMPROVEMENT_TRACES.md
swm/results/swm3/discovery/FREEZE.json
swm/results/swm3/discovery/FREEZE2.json

Inspect the committed results tables and actual lineage records.

Review relevant earlier research from:

- SWM.
- CAM.
- Crucible.
- OpenWorld.
- GML.
- Phase 8.
- Previous efficiency experiments.
- Earlier causal discovery and compounding experiments.

Read the actual source code rather than relying on the reports.

In particular inspect:

swm/src/swm2/discovery/neural.py
swm/src/swm2/discovery/neural_agent.py
swm/src/swm2/discovery/neural_jobs.py
swm/src/swm2/discovery/neural_eval.py
swm/src/swm2/discovery/worlds.py
swm/src/swm2/discovery/episodes.py
swm/src/swm2/discovery/engine_bodies.py
swm/src/swm2/discovery/engine_fields.py
swm/src/swm2/discovery/engine_coupled.py
swm/src/swm2/discovery/engine_train.py
swm/src/swm2/discovery/chooser.py
swm/src/swm2/discovery/planner.py
swm/src/swm2/discovery/grow.py
swm/src/swm2/discovery/library.py
swm/src/swm2/discovery/mllab.py
swm/src/swm2/discovery/rsi.py
swm/src/swm2/discovery/final.py
swm/src/swm2/discovery/confirm.py
swm/src/swm2/discovery/compare.py
swm/src/swm2/discovery/records.py
swm/src/swm2/discovery/audit.py
swm/src/swm2/discovery/ladder_high.py

swm/experiments/swm3/discovery/run.py

Inspect relevant tests.

Determine exactly what the existing system learned, what was
engineered, what was measured, and what remains untested.

Do not spend the entire session reviewing.

Proceed directly to implementation and experimentation once the
relevant mechanisms are understood.


## 5. Preserve the existing experiment

Create a new research area, preferably:

swm/src/swm2/discovery2/
swm/experiments/swm3/discovery2/
swm/results/swm3/discovery2/
swm/tests/swm2/discovery2/

Adjust names to existing repository conventions if necessary.

Reuse trusted existing functionality where appropriate.

Keep the original frozen experiment reproducible.

Do not overwrite original curves, results, checkpoints,
registrations or negative findings.

Record the source commit and exact imported module versions.

The previous raw records may exist in:

discovery_records.tar.xz

Inventory available records immediately.

If the archive is absent, state that precisely.

Do not invent missing results.

Reconstruct what can be reconstructed from committed tables.

Run independent regression tests and train fresh small development
replicas where necessary.

An unavailable historical checkpoint must not prevent independent
new experimentation.


## 6. Resource constraints

Use local CPU only.

Zero additional spending.

No rented GPUs.
No paid APIs.
No remote compute.
No pretrained language model inside the learner or improver.
No external publication.
No pushing commits or opening pull requests.
No destructive modification of unrelated work.

Inspect the actual environment.

Use PyTorch, NumPy, SciPy, JAX or existing suitable dependencies
where available.

Do not assume unavailable dependencies.

Use vectorized simulation, batched computation, shared immutable
datasets, efficient linear algebra and resumable checkpoints.

Profile CPU throughput before selecting the final experiment scale.

The previous experiment used approximately 76 CPU hours.
That is historical information, not a new required budget.

Avoid oversubscribing CPU or exhausting memory.

Set thread counts deliberately.

Account for memory held by paused processes.

Limit concurrent jobs according to measured peak memory.

Every significant experiment must be resumable.

Use priority queues so inexpensive decisive comparisons are
completed before expensive speculative runs.

Keep large generated artifacts and checkpoints outside git.

Maintain an artifact manifest with file hashes, sizes and
reproduction instructions.

Preserve all existing isolation and sandbox protections.


============================================================
PART III. CORRECT THE PREVIOUS EXPERIMENTAL FAILURES
============================================================

## 7. Independently verify these findings

The following observations came from an independent review of
commit 671fcd70c429c9aa1f39817f7d784d05df7e3437.

Treat them as specific issues to verify against the code.

Do not assume this review is correct without inspecting it.

Create:

PREVIOUS_EXPERIMENT_AUDIT.md

For each issue record:

- Relevant source locations.
- Actual computational behavior.
- Whether the issue is confirmed.
- Which previous conclusions it affects.
- A regression test.
- Proposed correction.
- Result after correction where feasible.

Complete this in parallel with implementing the new learner.


## 8. Separate different kinds of generalization

The previous reported +0.59 unfamiliar-law advantage combined:

- Four new combinations of familiar laws.
- Ten genuinely held-out mathematical families.

The independently reconstructed advantages were approximately:

Familiar laws                +1.044
New combinations             +0.908
Held-out laws                +0.463
Other simulators             +0.309
Crucible                     -0.558

Never collapse these categories into one generalization score.

Reproduce the table from the committed CSVs.

Report every individual mathematical family.

Report per-training-seed variability.

Record both aggregate and worst-family results.


## 9. Investigate why the advantage disappears

The previous held-out-law advantage followed approximately:

Experiments       Neural advantage

0                 +0.331
1                 +0.636
2                 +0.485
3                 +0.477
6                 +0.435
8                 +0.414
10                +0.346

The important observation is that the neural advantage after ten
experiments is approximately its advantage before any experiment.

Do not interpret this as proving that the learner does not learn.

Investigate the actual causes.

Separate four independent quantities:

W = number of previous worlds experienced.
F = number of structurally distinct previous mathematical families.
K = experiments available inside the present world.
U = optimization updates and total training computation.

Measure performance as a function of each.

Distinguish:

- Better zero-shot prediction.
- Better extraction from the first observation.
- Better extraction from subsequent observations.
- Better active experimentation.
- Better representation discovery.
- Better long-horizon prediction.
- Better knowledge retention.

Determine why the first experiment appears disproportionately
valuable.

Possible causes include:

- Learning an informative prior.
- Identifying a familiar family from a diagnostic observation.
- Exhausting the expressive capacity of a fixed representation.
- Poor numerical inference.
- Incorrect evidence weighting.
- Undertraining at larger evidence budgets.
- Insufficient diversity of training mechanisms.
- Incorrect training objectives.
- Poorly chosen subsequent experiments.
- Evidence redundancy.
- Unidentifiable mechanisms.
- Excessive regularization.
- Accumulated systematic prediction bias.
- Evaluation distribution mismatch.

Test these explanations through controlled replacements.

Do not settle on a single convenient explanation.


## 10. Repair the training horizon and evidence sampling

Inspect neural.py around the training loop at lines 1387–1431
and neural_jobs.py.

The previous main training configuration samples histories of
approximately four to eight runs.

For the law and whole learners the credited prefixes are selected
from a random prefix between two and K and the final prefix.

This excludes direct training credit at one, nine and ten for
the ordinary training configuration, despite evaluating at those
budgets.

The solve and law learners also use different prefix supervision
schedules.

Ensure the comparison between architectures uses identical
precomputed training histories, credited prefixes and query
selection whenever possible.

Implement a common prefix sampler.

For example:

K values:

1, 2, 3, 4, 6, 8, 10, 12, 16, 24, 32

For a training episode, sample a mixture of:

- Zero observations.
- Exactly one observation.
- An early prefix.
- A middle prefix.
- A late prefix.
- The complete history.

Use stratification and explicit weighting.

Log the actual distribution of credited prefixes.

Do not overweight duplicated prefixes.

Include held-out lengths beyond the training horizon.

Evaluate whether a learner trained on histories up to 16 can
continue improving at 24, 32 or 64.

Separate extrapolation beyond training from ordinary performance.

Also inspect episodes.py.

The previous stored future queries are truncated to the
observation trajectory length, approximately 24 physical steps,
while full investigations evaluate approximately 36 steps.

Preserve independent lengths for:

- Observation trajectories.
- Training prediction targets.
- Evaluation prediction targets.

Run matched-horizon comparisons before claiming that an
architecture cannot perform long-term prediction.

Compare the original sampling scheme against the corrected scheme
with otherwise identical training.


## 11. Investigate the evidence-revision failure

An independent decomposition of the committed tables found that
the final learned revision mechanism approximately:

- Helps regime by +1.524 at ten runs.
- Helps cut by +0.347.
- Hurts the other nine familiar families.
- Hurts all ten genuinely held-out families at ten runs.
- Hurts held-out families by approximately 0.092 on average
  at ten runs.
- Hurts the four held-out combinations by approximately 0.150.
- Hurts the other simulators by approximately 0.174.

Verify these calculations.

Inspect the revised and unrevised checkpoints and their exact
training histories.

Pay attention to neural.py around Revise and Whole.

The current implementation produces weights using a cumulative
softmax over possible change points.

This creates a monotonic recency preference shared broadly across
the world.

It may be inappropriate for:

- A single corrupted observation.
- An isolated temporary disturbance.
- A change affecting only one entity.
- A change affecting one interaction.
- A mechanism that disappears and later returns.
- Multiple simultaneously active regimes.
- A temporary measurement failure.

Implement controlled contrasts:

A. Retain every observation.
B. Existing revision.
C. Oracle change points, diagnostic only.
D. Learned per-observation reliability.
E. Learned per-entity or per-mechanism reliability.
F. Multiple persistent regime hypotheses with retrieval.
G. Robust evidence likelihoods, including heavy-tailed residuals.

Construct worlds with:

- Stable laws and occasional noise.
- Persistent global changes.
- Persistent local changes.
- Temporary apparent changes.
- A to B to A recurrence.
- Changes in observation quality without physical law changes.

Measure:

- False forgetting.
- Detection delay.
- Retained useful evidence.
- Recovery after recurrence.
- Prediction and decision performance at every prefix.

A change detector is valuable only if its overall benefits justify
the damage from incorrect revisions.


## 12. Repair the representation-growth experiment

Inspect:

grow.py around sprout(), rejoin(), grow2() and one_world2().

The previous growth implementation appears to replace the
original learned Law inference mechanism with a plain Solve
mechanism whenever new features are adopted.

The rejoin path restores some updater types but apparently does
not restore Law and Whole.

The previous growth implementation also requires at least four
runs before attempting growth.

The growth objective appears to use a different evidence
integration resolution in some paths.

Consequently, the previous negative result does not isolate
representation growth.

Implement function-preserving representation expansion.

Before training an added feature or module, require:

- Original predictions reproduced.
- Original belief update reproduced.
- Original long rollouts reproduced.
- Original evidence weights reproduced.
- Original memory and latent state preserved.
- Original inference mechanism preserved.

Use a residual expansion initialized to contribute zero or an
exact equivalent tensor expansion.

Add tests across every evidence prefix.

Check all updater kinds explicitly.

Run a factorial experiment:

                         Fixed representation    Growing representation

Original Solve           A                       B
Learned Law              C                       D
Law with revision        E                       F

Include growth on:

- Correct evidence.
- A separate unrelated world's evidence.
- Shuffled outcomes.
- Synthetic noise.

Use identical adoption rules and validation budgets for the
appropriate comparisons.

Permit candidate abstraction creation after one experiment.

Do not require the learner to permanently adopt an unverified
hypothesis after one observation.

The correct behavior may be to retain a provisional hypothesis
and immediately design a discriminating experiment.


## 13. Repair the experiment planner

Inspect planner.py.

The previous planner declares support for depth but the choice
implementation appears to ignore self.depth entirely.

It evaluates immediate gain.

Its simulated measurement path also appears to differ from
Lab.run in its handling of instrument precision and elapsed cost.

Implement one canonical trusted transition function used by both:

- Real laboratory execution.
- Training-only counterfactual branching.

A branch must clone the full relevant state:

- Physical state.
- Hidden environmental state.
- Current accumulated experimental cost.
- Current regime clock.
- Sensor settings.
- Learner beliefs.
- Temporary memory.
- Model parameters when adaptation is part of the branch.
- Optimizer state when applicable.
- Random state and exogenous disturbance streams.

Implement a parity test.

The same action and same random tape must produce identical
observable results through the real and branched execution paths.

Preserve the correct distinction between the regime during an
action and the regime after the elapsed action cost.

Record per-action measurement noise, price, cumulative expenditure
and all legally observable information.

The previous episode array representation drops some information
returned by Lab.run.

Repair this without exposing privileged state.

Create a controlled environment where a depth-one planner chooses
the wrong first experiment and a depth-three planner can identify
the correct first experiment.

Require that changing the depth parameter changes:

- The actual number of simulated transitions.
- The relevant future decisions.
- The estimated experiment ranking.
- Behavior on the controlled delayed-value task.

A configuration field existing in a class is not sufficient proof
that the corresponding algorithm is implemented.


## 14. Repair general evaluation integrity

Inspect compare.py, final.py, confirm.py and audit.py.

Verify the following issues:

- replay=True must actually replay the intended history.
- Final comparisons must preserve cost measurements.
- Paired records must match immutable world and query identities,
  not merely lists of family names.
- The strongest baseline must be selected on development data
  before opening confirmation measurements.
- Frozen code mismatches must cause a verification failure.
- A failed job cannot count as completed because its output
  filename exists.
- Changing a checkpoint must invalidate dependent measurements.
- Old development records cannot satisfy fresh confirmation jobs.
- A modified audit cannot silently reinterpret old evidence.
- The fast audit must handle skipped reproduction explicitly.
- The Stop-hook mode must be tested for both successful and
  unsuccessful completion.

Compare episodes.episode eligibility with worlds.check_world.

An independent regeneration found six of 550 matched physics
worlds passing the episode-construction filter while failing the
registered full eligibility checks.

Use the required eligibility criteria consistently.

Record every rejected world and reason.

Do not remove additional difficult worlds after seeing results.

Where possible, separately reproduce the old estimate and the
estimate using the proper eligibility filter.

For the ML laboratory:

Fit standardizers on inner training data only.

Split text by independent documents or disjoint contiguous regions
before window generation.

Audit exact example overlap and related overlapping contexts.

The previous text experiment had approximately 9% exact
context-and-answer overlap between inner training and validation
examples on an independent reconstruction.

Keep exploration metrics, model selection metrics and final
evaluation metrics separate.


============================================================
PART IV. DESIGN A SUBSTANTIALLY STRONGER LEARNER
============================================================

## 15. Central architectural hypothesis

The architecture I want investigated is a learning system that
maintains an evolving internal distribution over explanations of
the environment and can change both the contents and the structure
of those explanations.

It should be able to:

1. Encode a history of observations and interventions.
2. Maintain multiple competing explanations.
3. Infer which hidden variables explain several observations.
4. Predict the consequences of proposed interventions.
5. Select experiments.
6. Update its internal understanding.
7. Detect systematic unexplained evidence.
8. Construct new computational representations.
9. Test and retain useful discoveries.
10. Transfer the resulting knowledge and investigative procedures
    to later environments.
11. Improve the procedures accomplishing these operations.

The existing learned Law mechanism is a valuable starting point.

Its ability to infer relationships between effects from limited
evidence is one of the strongest findings in the previous project.

Lean heavily into this principle.

The important question is whether we can learn increasingly
powerful abstractions that allow a small number of observations
to explain many different phenomena.

Do not discard compact inference merely because it appears simple.

Determine experimentally where compact inference becomes a
binding limitation.


## 16. Build a common learner interface

Use explicit separation between persistent knowledge, temporary
world-specific beliefs and editable learning procedures.

A possible implementation is:

class Learner:

    initialize(public_spec, persistent_state)

    encode_observation(observation, action, cost)

    predict(belief, proposed_action, horizon)

    predict_distribution(belief, proposed_action, horizon)

    update(belief, action, observation)

    propose_experiments(belief, remaining_budget)

    evaluate_experiments(belief, candidates)

    propose_explanation(belief, residual_history)

    expand_representation(belief, proposal)

    validate_abstraction(abstraction, evidence)

    consolidate(experience)

    export_learned_state()

    clone()

Separate persistent components such as:

- Representation parameters.
- Shared world-model parameters.
- Inference parameters.
- Active experimentation policy.
- Memory-writing mechanism.
- Abstraction library.
- Learning procedure.
- Improvement procedure.

Separate temporary components such as:

- Hypothesis weights.
- Inferred physical constants.
- Latent object properties.
- Temporary neural weights.
- Experimental history.
- Uncertainty estimates.
- Unverified new abstractions.

Provide component-swap and component-reset functions.

Every claim of learned behavior should be testable by selectively
resetting the component responsible for it.


## 17. Replace excessive dependence on engineered physical features

The current architecture assumes much of the organization of
the environment.

Examples include:

- Objects already separated into entities.
- Pairwise interactions.
- Relative positions and velocities.
- Manually constructed geometric quantities.
- Particular latent variable locations.
- Manually constructed experiment-ranking summaries.

Keep these available as useful strong priors and baselines.

Build a competing architecture that learns from substantially
less processed observations.

Define a generic experimental observation representation.

For example:

values:          [batch, time, channel]
observed_mask:   [batch, time, channel]
action_values:   [batch, time, control]
action_mask:     [batch, time, control]
time_intervals:  [batch, time]
measurement_std: [batch, time, channel]
costs:           [batch, time]
context:         permitted public metadata

Create tokens for measurements, interventions and experimental
boundaries.

A token could contain:

- Observed numerical value.
- Local time.
- Measurement uncertainty.
- Whether the measurement is missing.
- A learned sensor embedding.
- A learned actuator embedding.
- A local identity binding.
- Whether the value was intervened on.

Allow the network to learn interactions among channels.

Randomize channel presentation order where appropriate.

When possible, use permutation-equivariant computation.

Do not permanently bind scientific meaning to arbitrary channel
indices.

Test performance under:

- Channel permutations.
- Different units.
- Different sampling rates.
- Missing sensors.
- Additional sensors.
- Previously unseen actuator counts.
- Unknown coordinate systems.
- Changes in graph structure.
- Previously unseen combinations of measurements.

Give the structured and generic architectures equivalent legal
information wherever possible.

Quantify the contribution of every supplied representation.


## 18. Develop multiple serious architectural families

Do not implement twenty superficially different networks.

Develop at least two substantially different primary mechanisms
for processing evidence.

Keep the existing Law learner as a strong baseline.

The following are starting architectural directions.

Implement serious versions of the first two and investigate the
others according to measured bottlenecks.


ARCHITECTURE A — Adaptive hierarchical latent world model

Build on the existing learned Law mechanism.

Represent shared properties at multiple interacting scales:

- Global environment.
- Latent mechanisms.
- Objects or inferred components.
- Relationships.
- Higher-order interactions.
- Hidden temporal state.
- Measurement process.
- Intervention effects.

Instead of treating four global, four entity and two relationship
variables as a permanently sufficient structure, investigate
adaptive representations.

Compare latent capacities such as:

Global dimensions: 4, 16, 64
Entity dimensions: 4, 16, 32
Relationship dimensions: 2, 8, 16
Mechanism slots: 2, 4, 8, 16

These are starting experimental settings.

Do not run the complete Cartesian product.

Use controlled scaling studies to locate capacity limitations.

Represent the world using a collection of latent mechanisms:

M = {m_1, ..., m_J}

Each mechanism may contain:

- A learned representation.
- A relevance or routing function.
- A predictive function.
- An uncertainty estimate.
- Temporary world-specific state.
- A persistent transferable component.

One possible decomposition is:

prediction =
    shared_prediction
    + sum_j routing_j(state, action) *
            mechanism_j(state, action, latent_j)

Allow mechanisms to explain overlapping groups of observations.

Investigate:

- Sparse routing.
- Learned mechanism binding.
- Adding new mechanism slots.
- Deactivating unused slots.
- Splitting a mechanism that explains incompatible evidence.
- Merging mechanisms with equivalent predictive behavior.
- Reusing mechanisms across worlds.

Use regularization or description-length costs to discourage
unnecessary structure.

A newly added mechanism should justify its existence by improving
held-out prediction, intervention selection or downstream learning.

Maintain uncertainty over the number and relevance of mechanisms.

Preserve a version with the original fixed compact representation.


ARCHITECTURE B — Recurrent learned inference with predictive
representations

Construct an architecture whose evidence processing is itself
learned through experience.

For example:

z_t = Encoder(observation_t, action_t, context_t)

prediction_t = Predictor(belief_t, action_t)

residual_t = z_t - prediction_t

belief_{t+1} =
    UpdateNetwork(
        belief_t,
        z_t,
        residual_t,
        action_t,
        uncertainty_t,
        temporary_memory_t
    )

Possible implementations include:

- Recurrent neural networks.
- A small attention-based sequence model.
- A latent-slot model.
- A recurrent relational network.
- A state-space model.
- Learned iterative inference.

Use a serious recurrent state.

Begin with dimensions such as 64 or 128 when affordable.

Profile larger versions around 256 or 512 if the smaller versions
remain capacity-limited.

The updater must be capable of learning operations such as:

- Accumulating compatible evidence.
- Rejecting anomalous measurements.
- Remembering an important observation indefinitely.
- Revising an explanation when evidence contradicts it.
- Separating multiple simultaneously active causes.
- Tracking hidden states.
- Recognizing the recurrence of an earlier mechanism.

Train it through future utility across multiple interventions.

Require evidence that it develops state-dependent update behavior.

Demonstrate this with paired histories that have identical most
recent observations but require different subsequent predictions.


ARCHITECTURE C — Learned fast weights and local plasticity

Investigate whether the learner can modify a subset of its own
temporary neural computation directly from evidence.

For example:

W_fast_{t+1} =
    retain_t * W_fast_t
    + write_t * outer(key_t, value_t)
    + correction_t

Allow keys, values, retention, correction and addressing to depend
on learned representations of prediction errors and current
beliefs.

Investigate low-rank updates, learned preconditioning,
associative memory and recurrent local update rules.

Compare against:

- Standard SGD.
- AdamW.
- Recursive least squares.
- Bayesian regression on learned features.
- Existing fast-weight learner.
- Equivalent recurrent-state capacity.

Track the number of temporary writable values.

Match memory and compute where appropriate.


ARCHITECTURE D — Neural and executable hybrid

Investigate whether the learner can construct compact executable
predictive relationships.

A neural mechanism may propose a candidate computation.

A symbolic or numerical mechanism may fit continuous parameters.

The learner then tests the candidate against independently
observed outcomes.

Permit compositions of generic operations into hypotheses that
were not individually provided by Claude.

Evaluate whether reusable executable relationships permit
extrapolation beyond the range of an ordinary neural predictor.

Compare against a parameter-matched neural residual model.

Keep the computational language independent of the simulator's
underlying implementation.


## 19. Investigate JEPA-inspired learning

Study the relevant principles and implementation of:

https://github.com/facebookresearch/jepa

Also examine action-conditioned predictive representation learning
and relevant work on latent dynamics and planning.

Use the principles that are relevant to experimental learning.

Do not import image-specific assumptions without justification.

The proposed adaptation is:

Learn representations of experimental outcomes that preserve
information necessary to understand, predict and control the
underlying system.

Implement a context encoder:

c = E_theta(observed_history)

Implement a target encoder:

z_target = stop_gradient(E_target(hidden_outcome))

Implement an action-conditioned predictor:

z_predicted = P_phi(c, intervention, horizon)

Use a slowly updated target encoder:

target_parameters =
    momentum * target_parameters
    + (1 - momentum) * online_parameters

Investigate momentum values and schedules on development data.

Construct masked prediction problems involving:

- Future trajectories.
- Missing observation channels.
- Unobserved subsets of an experiment.
- Entire interventions.
- Consequences of interventions from different initial states.
- Delayed effects.
- Alternative experiments branching from the same history.

The learner must predict outcomes conditioned on the actual
intervention that would produce them.

Compare:

A. Direct supervised observation prediction.
B. Latent predictive training.
C. Combined latent and direct prediction.
D. Predictive representations trained on intervention pairs.
E. Otherwise identical architecture without the predictive
   representation objective.

A possible objective is:

L =
    lambda_latent * L_latent
    + lambda_observation * L_observation
    + lambda_rollout * L_rollout
    + lambda_uncertainty * L_uncertainty
    + lambda_decision * L_decision

Initially use comparable normalized scales.

Measure gradient norms and gradient conflicts across objectives.

Do not allow a single numerically large objective to dominate
training accidentally.

Check for representation collapse using:

- Feature variance.
- Covariance spectrum.
- Effective dimensionality.
- Sensitivity to actual outcomes.
- Intervention discrimination.
- Frozen representation probes.
- Predictive accuracy on new interventions.
- Decision performance.

The target encoder cannot receive hidden simulator parameters or
evaluation-only information unavailable under the declared
training protocol.

Record whether supervision comes from a normal observation,
a privileged training-only simulator branch or generated targets.

JEPA is a candidate representation-learning mechanism.

It does not independently establish causal understanding,
experiment selection or meta-learning.


## 20. Maintain multiple competing explanations

The learner should be capable of maintaining several plausible
explanations when observations are ambiguous.

A single deterministic prediction can hide important uncertainty.

Investigate an approximate belief representation:

q(hypothesis, latent_state, parameters | history)

Possible implementations include:

- Ensembles with independent initialization and training subsets.
- Latent hypothesis particles.
- Mixture models.
- Variational inference.
- Learned posterior approximations.
- Neural proposal networks combined with numerical refinement.

Begin with approximately four to eight hypotheses when affordable.

Each hypothesis must be capable of making genuinely different
predictions.

Do not obtain artificial diversity solely through arbitrary noise.

For each candidate experiment compute the distribution of
predicted outcomes.

Distinguish:

- Epistemic uncertainty about the mechanism.
- Irreducible process stochasticity.
- Sensor noise.
- Approximation error.
- Distribution shift.

Use repeated experiments and controlled noise interventions.

Measure interval coverage, calibration, likelihood and
discrimination among explanations.

Construct observation-equivalent environments where certainty
is impossible under available interventions.

Require the learner to remain appropriately uncertain.

Accurate uncertainty is a scientific capability.


============================================================
PART V. TRAIN THE PROCESS OF SCIENTIFIC INVESTIGATION
============================================================

## 21. This is a primary research objective

The existing experiment primarily trained the ability to interpret
evidence generated through a fixed random/designed mixture.

We now need to train the acquisition process itself.

The experimental selector must co-evolve with the representation,
belief updater and world model.

Do not train a selector once using an obsolete learner and reuse
it indefinitely after the learner changes.

Do not make a small network over twenty manually engineered
features the main experimental selection architecture.

Retain that implementation as a baseline.

The new selector must have access to learned representations of:

- Experimental history.
- Competing hypotheses.
- Current uncertainty.
- Past prediction failures.
- Candidate actions.
- Predicted outcomes conditional on those actions.
- Remaining resources.
- Temporary and persistent memory.

Design a learned experiment policy:

pi_theta(action | history, belief, budget)

And a learned value estimator:

Q_theta(history, action, remaining_budget)

Train both on the actual future consequences of experimentation.


## 22. Train experimental value through counterfactual branching

This is a central implementation requirement.

In training environments only, capture a state of the learner and
its laboratory.

Sample multiple candidate first experiments.

For each candidate, fork the state and execute the experiment.

Allow the learner to observe its outcome and adapt.

Then allow it to select subsequent experiments adaptively.

Measure the resulting predictive and decision-making capability
on independent training-only queries.

A first implementation could use:

6 to 12 candidate first experiments.
2 to 4 matched stochastic continuations.
Planning depths of 1, 3 and 5.
A fixed total experimental budget.

Use smaller values for smoke tests.

For example:

for history in collected_histories:

    snapshot = clone_research_state(history)

    actions = candidate_actions(snapshot)

    for action in actions:

        returns = []

        for random_tape in matched_random_tapes:

            branch = clone(snapshot)

            observation = branch.lab.execute(
                action,
                random_tape
            )

            branch.learner.update(action, observation)

            while branch.can_continue():

                next_action = branch.policy.choose(
                    branch.learner.belief,
                    branch.remaining_budget
                )

                next_observation = branch.lab.execute(
                    next_action,
                    random_tape
                )

                branch.learner.update(
                    next_action,
                    next_observation
                )

            returns.append(
                independent_training_utility(branch)
            )

        record_training_target(
            history,
            action,
            mean(returns)
        )

Use matched exogenous random streams where appropriate.

Ensure every continuation chooses subsequent actions based on
its own observations.

Do not accidentally replay the same subsequent action sequence
irrespective of the first action's outcome.

Use equal remaining budgets.

Where horizons end early, give branches identical continuation
rules or evaluate the explicitly defined finite-horizon objective.

Do not reward a policy merely for performing an inexpensive
uninformative experiment.

Use fixed-budget future utility as the primary objective.

Compare gain per cost as a secondary objective.

Possible utility components include:

- Reduction in predictive error on unseen interventions.
- Reduction in long-horizon rollout error.
- Ability to identify hidden mechanism changes.
- Improvement in performance under a surprise objective.
- Reduction in future experiments required.
- Reduction in overall compute to reach a quality threshold.

Keep the components separately measurable.

Do not allow arbitrary objective weighting to manufacture success.


## 23. Train the policy using the resulting data

Implement a practical combination of:

- Regression to observed future returns.
- Pairwise ranking of experimental alternatives.
- Listwise ranking.
- Distillation from a stronger training-only planner.
- Policy optimization using measured future utility.
- Value-function learning.
- Exploration bonuses where justified.

For example:

L_value =
    Huber(Q_predicted, Q_observed)

L_rank =
    KL(
        softmax(Q_observed / temperature),
        softmax(Q_predicted / temperature)
    )

L_policy =
    negative expected future utility

Where useful, predict uncertainty in experiment value.

Measure:

- Correlation between predicted and realized experiment value.
- Top-choice regret.
- Best experiment identification rate.
- Calibration.
- Fraction of available planner advantage captured.
- Downstream quality after complete investigations.

Create training-only data from:

- Random histories.
- Previously engineered policies.
- Privileged training planners.
- The learner's own current policy.
- Previous policy checkpoints.
- Failed investigations.

Refresh counterfactual targets as the learner improves.

Record the predictor version that generated each label.

Test the effect of stale planner targets.


## 24. Bootstrap the coupled learning problem

The learner, world model and selector depend on one another.

An incompetent predictor cannot properly recognize informative
experiments.

A poor selector can produce useless evidence.

An ineffective updater can prevent a good experiment from receiving
credit.

Address this with staged training.

STAGE A

Train the learner to interpret excellent diagnostic evidence.

Use diverse random evidence and strong privileged training
sequences.

STAGE B

Freeze a competent predictor temporarily.

Train a learned experiment policy using counterfactual future
utility.

STAGE C

Use the learned policy to collect new trajectories.

Improve the learner on its own successes and failures.

STAGE D

Alternate training of:

- Predictor.
- Inference mechanism.
- Experimental policy.
- Experiment value estimator.

Recompute a portion of the branch targets every round.

STAGE E

Train jointly where feasible.

Compare against:

- End-to-end from scratch.
- Staged training.
- Frozen selector.
- Frozen updater.
- Random evidence.
- A permanently privileged training curriculum.

Remove privileged assistance completely from deployed evaluation.

Measure how much competence survives.


## 25. Require delayed-information reasoning

Create tasks where the most immediately beneficial experiment is
different from the most useful first experiment over several steps.

Examples:

- A calibration experiment revealing which sensor should be trusted.
- A preparatory intervention revealing which later experiment
  distinguishes two mechanisms.
- A diagnostic action revealing a hidden regime.
- A temporary disturbance revealing a persistent latent state.
- A neural training experiment revealing whether failure is caused
  by poor conditioning, representation capacity or optimization.
- An action that initially worsens immediate prediction but makes
  a later distinction possible.

Include the existing SCAN/READ and harder delayed-value diagnostics.

Create continuous physical environments with the same underlying
experimental challenge.

Do not restrict the delayed-information demonstration to a
discrete hand-built puzzle.

Include tasks requiring three or more decisions.

A one-step selector must demonstrably fail on positive controls
designed to require multistep information.

Measure whether a learned policy discovers the instrumental
experiment without receiving the correct experiment identity.

Require behavioral evidence that its subsequent action depends on
the outcome of the preceding experiment.


## 26. Allow the learner to generate experiments

Choosing the best action from a provided menu is only one part
of scientific experimentation.

Implement a second track where the learner proposes the
experiments themselves.

For physical worlds this can involve generating:

- Initial conditions.
- Intervention magnitudes.
- Timing profiles.
- Sensor placement.
- Sequences of forces.
- Graph interventions.
- Measurement locations.
- Combinations of legal controls.

For ML worlds this can involve:

- Learning-rate schedules.
- Batch-size schedules.
- Controlled diagnostic training runs.
- Measurement strategies.
- Bounded candidate update functions.
- Training-data interventions.
- Experiment duration and resource allocation.

Use a learned proposal distribution or optimization over
differentiable action parameters.

Compare:

- Identical candidate banks with different selectors.
- Different proposal mechanisms with a common selector.
- Full systems that both propose and rank experiments.

Charge for proposal generation and evaluation.

Validate all generated actions through the trusted environment.

The learner must not access hidden simulator implementation details.


============================================================
PART VI. DIVERSIFY THE ACTUAL MATHEMATICAL WORLDS
============================================================

## 27. Expand structural diversity substantially

The previous research trained primarily on eleven mathematical
families and 2,200 parameterized worlds.

This is a useful initial environment.

It is substantially insufficient to demonstrate general scientific
learning.

The previous variety study compared up to sixteen related law
families at limited optimization budgets.

That does not establish that substantially broader mathematical
diversity is unimportant.

Make mathematical diversity a primary experimental variable.

Keep separate counts for:

- Mathematical mechanism families.
- Simulator implementations.
- Parameterizations.
- Compositions.
- Nuisance transformations.
- Observation models.
- Intervention spaces.
- Total trajectories.

Do not count changes in coefficients, object labels, noise levels,
initial conditions or units as new mathematical families.

Do not count a simple combination of two existing mechanisms as
an entirely independent mathematical family.

Track provenance and dependence between families.


## 28. Build a registry of structurally different mechanisms

Develop a registry with explicit mathematical definitions,
independent tests and observable consequences.

As a proposed development target, build toward at least 32 distinct
training mechanism families across multiple mathematical classes.

Reserve additional development and confirmation families.

Aim for 8 or more development families and 12 or more genuinely
unseen confirmation families, with multiple independent engines.

These are proposed scale targets, not certification of sufficient
diversity.

Implement a small representative subset first.

Expand after the integrated learner works.

Investigate categories including:

A. Continuous deterministic dynamics

- Nonlinear oscillators.
- Damped and driven oscillations.
- Coupled pendulum-like systems.
- Nonlinear restoring forces.
- Velocity-dependent dynamics.

B. Spatial interactions

- Distance-dependent forces.
- Directional forces.
- Genuine three-body interactions.
- Nonlocal interactions.
- Field-mediated interactions.
- Interactions depending on local density.

C. Hidden temporal state

- Delayed differential equations.
- Hysteresis.
- Internal energy accumulation.
- Decaying memory fields.
- Threshold-triggered state transitions.
- State-dependent delays.

D. Transport and conservation

- Diffusion.
- Advection.
- Coupled transport.
- Nonlinear permeability.
- Finite-capacity storage.
- Global conservation constraints.

E. Hybrid and event-driven systems

- Impacts.
- Discrete transitions within continuous dynamics.
- Latching behavior.
- Conditional connectivity.
- Switching differential equations.
- Piecewise dynamics.

F. Stochastic processes

- State-dependent noise.
- Latent switching stochastic processes.
- Correlated disturbances.
- Hidden common causes.
- Processes with partially predictable uncertainty.

G. Distributed and network systems

- Synchronization.
- Feedback delays.
- Dynamic graph connectivity.
- Congestion and routing.
- Queueing systems.
- Local rules producing global behavior.

H. Other computational systems

- Numerical solvers.
- Iterative optimization.
- Learning dynamics.
- Resource allocation.
- Program execution and algorithmic behavior.
- Bounded discrete computational systems.

Use independent numerical formulations wherever possible.

Do not simply create dozens of wrappers around the same
pairwise-additive differential equation.


## 29. Explicit structural holdouts

Create multiple levels of novelty.

Level A

New initial conditions and parameters of familiar equations.

Level B

New object counts, graph structures and observation conditions.

Level C

Unseen compositions of known mechanisms.

Level D

Unseen mathematical operators or causal structures inside a
familiar simulator.

Level E

Entire mechanism classes absent from training.

Level F

Independent simulator implementations.

Level G

Real computational environments with different semantics and
intervention spaces.

Report performance separately.

Prevent train-test leakage through:

- Family names.
- Seed structure.
- Observation ordering.
- Channel counts.
- Intervention metadata.
- Numerical integration artifacts.
- Different default parameter ranges.
- Different time resolutions.
- Dataset identifiers.

Do not hide legitimate physically observable differences.

Test whether irrelevant metadata alone predicts the family.

Where it does, counterbalance that metadata or report the
remaining shortcut explicitly.


## 30. Test diversity versus quantity correctly

Separate the following experiments:

Study 1:

Fixed total worlds and total training updates.
Increase the number of mathematical families.

Study 2:

Fixed mathematical families and training updates.
Increase parameterizations per family.

Study 3:

Fixed family count and worlds.
Increase training updates.

Study 4:

Fixed total compute.
Allocate the compute differently among world diversity,
additional training and active experimentation.

Study 5:

Scale family diversity and optimization budget together.

Study 6:

Train sequentially on unfamiliar mechanisms and measure whether
later acquisitions become cheaper.

Use identical batch sizes or explicitly compensate for the
previous min(batch_size, available_worlds) behavior.

Report unique data, repeated exposures and computation separately.

Determine whether diversity helps only initial prediction or
also changes the value of subsequent evidence.


============================================================
PART VII. AUTONOMOUS REPRESENTATION DISCOVERY
============================================================

## 31. Detect representation insufficiency

This is one of the highest-priority research objectives.

The learner must distinguish:

A. It needs additional observations.

B. It has the wrong numerical constants.

C. It has accumulated incorrect beliefs.

D. The observation is noisy.

E. A hidden state exists.

F. A new entity or relationship exists.

G. Its current representation cannot express the underlying law.

H. Its update procedure is incapable of extracting available
   evidence.

I. Its experiment selection is inadequate.

These explanations have different appropriate responses.

Train a mechanism that predicts which computational intervention
is worth attempting.

Use counterfactual comparisons on training environments.

Measure the future utility of:

- Obtaining additional evidence.
- Refining latent parameters.
- Revising evidence.
- Splitting hypotheses.
- Adding temporary memory.
- Adding a computational feature.
- Changing connectivity.
- Introducing another entity.
- Replacing the updater.

Do not simply provide the correct diagnosis as an input.


## 32. Concrete representation failure — gate3

Use the existing gate3 failure as a primary development diagnostic.

The present system is heavily structured around additive
relationships of the form:

F_i = sum_j f_theta(x_i, x_j)

The unfamiliar mechanism requires an interaction between i and j
to depend on another object k.

Investigate more expressive relationships such as:

F_i =
    sum_j f_theta(
        x_i,
        x_j,
        sum_k g_phi(x_i, x_j, x_k)
    )

Implement a controlled engineered version of this capability.

For example use a permutation-invariant learned summary of the
remaining entities.

Compare against:

- Original pairwise model.
- Wider pairwise model with matched parameters.
- More training of the pairwise model.
- Generic multiround message passing.
- A learned higher-order interaction model.
- A machine-generated representation expansion.

Create an explicit interaction diagnostic.

Holding the receiver and all other relevant state fixed, vary two
potential influencing entities independently.

Measure the mixed finite difference:

D =
    f(x_j1, x_k1)
    - f(x_j1, x_k0)
    - f(x_j0, x_k1)
    + f(x_j0, x_k0)

A purely additive instantaneous representation has zero mixed
difference under the appropriate fixed-state conditions.

Test whether the learned representation can recover nonzero
interaction effects.

Distinguish instantaneous interaction from indirect effects
accumulating during a finite rollout.

Use the known mechanism only as a diagnostic and positive control.

Do not present a Claude-written three-body module as an
autonomously invented abstraction.


## 33. Actual invention of computational structures

Implement a bounded, typed computational graph representation.

The learner must be able to construct hypotheses out of generic
computational primitives.

Possible primitive categories:

- Arithmetic.
- Comparisons.
- Bounded nonlinear transformations.
- Reductions.
- Aggregation over sets.
- Conditional routing.
- Delayed signals.
- Temporal integration.
- Learned projections.
- Local memory reads and writes.
- Differentiable numerical operations.
- Residual connections.
- Typed subgraph composition.
- Bounded iteration.

The language should support:

- Variable graph topology.
- Adding computational nodes.
- Removing computational nodes.
- Changing dependencies.
- Introducing intermediate variables.
- Constructing reusable subroutines.
- Modifying existing feature computations.
- Constructing new evidence-update computations.

Use a type system with explicit shapes and units where appropriate.

Validate every candidate before execution.

Reject nonfinite outputs, illegal shapes and excessive resource
use.

Execute through a trusted restricted interpreter.

Do not give generated programs unrestricted filesystem,
network, subprocess, shell or evaluation access.

Keep the editable computational representation independent of
the trusted simulator and evaluator.

Do not prepackage complete successful mechanisms as primitive
operations and then claim their selection was invention.

A predefined computational vocabulary is necessary.

A predefined menu of finished research answers is unacceptable
as the primary discovery mechanism.


## 34. Learn to propose new structures

Develop a proposal mechanism conditioned on actual evidence.

Possible input information:

- Prediction residuals.
- Where and when the model fails.
- Which interventions generate unexplained behavior.
- Estimated uncertainty.
- Current computational graph.
- Previous unsuccessful modifications.
- Evidence of interactions missing from the current model.
- Computational cost of existing hypotheses.

Possible proposal mechanisms:

- A recurrent graph-editing policy.
- An autoregressive typed graph generator.
- Continuous structural gates followed by discrete consolidation.
- A neural proposal model combined with program search.
- Distributional search over computational graphs.
- A learned mutation policy conditioned on previous outcomes.

The proposal mechanism must improve through experience on
previous successful and unsuccessful proposals.

Compare against:

- Uniform random valid graph modifications.
- Size-matched random expansions.
- Generic evolutionary search.
- Existing fixed representation.
- Ordinary gradient training with equal compute.
- More capacity allocated before training.

For each proposed structure record:

- Before and after computational graphs.
- Why the measured proposal policy assigned it high probability.
- Actual new dependency introduced.
- Predictions before modification.
- Predictions after modification.
- Cost of creation and testing.
- Evidence of generalization.
- Results after removing the new structure.
- Whether it is equivalent to an existing structure.

Use graph canonicalization and numerical behavior tests to
remove trivial duplicates.

Do not claim mathematical novelty merely because a program has
a new syntax.


## 35. Single-surprise abstraction discovery

I specifically want to investigate whether the learner can form
a reusable abstraction from a single surprising experiment.

Create a new benchmark with independent source and target worlds.

SOURCE WORLD A

The learner encounters an observation that its existing model
predicts poorly.

It must use this observation to:

- Generate competing explanations.
- Propose a provisional representation.
- Predict an intervention that distinguishes the alternatives.
- Conduct any additional experiments within the declared budget.
- Decide whether and how to retain the discovery.

TARGET WORLD B

A separate world contains the same underlying mechanism in a
different setting.

Change irrelevant parameters, geometry, presentation, noise,
object count and other appropriate factors.

Do not reveal the shared mechanism identity.

Measure whether the provisional or validated abstraction helps
the learner understand B more efficiently.

Evaluate at target evidence budgets:

0, 1, 2, 4, 8 and 16 experiments.

Run separate source budgets:

- One scalar observation where identifiable.
- One complete experiment.
- Two experiments.
- Four experiments.
- Eight experiments.
- Multiple related worlds.

Report the actual number of observed values, actions, time steps
and hypotheses tested.

Do not describe a 24-step trajectory containing thousands of
measurements as a single scalar observation.

Compare:

A. No transfer.
B. Raw trajectory memory.
C. Nearest-neighbor retrieval.
D. Ordinary gradient fine-tuning.
E. Compressed latent memory.
F. The newly invented abstraction.
G. An unrelated abstraction of comparable size.
H. The correct abstraction with its computational effect disabled.

Include targets where the abstraction is inappropriate.

Measure negative transfer and whether the learner recognizes
the limits of its own discovery.

A successful abstraction must improve performance on B without
receiving answers from B in advance.


## 36. Train abstraction creation through future utility

The learner must receive training credit for constructing something
that helps later learning.

An example training episode:

1. Sample a source world A.
2. Sample a related target B and unrelated target C.
3. Let the learner investigate A.
4. Let it generate a candidate abstraction M.
5. Freeze or isolate all other persistent changes.
6. Evaluate B with and without M.
7. Evaluate C with and without M.
8. Charge for M's construction, storage and execution.
9. Train the proposal and retention mechanisms on future utility.

Define an example utility:

U(M) =
    improvement_on_B
    - lambda_1 * harm_on_C
    - lambda_2 * creation_compute
    - lambda_3 * storage_cost
    - lambda_4 * execution_cost

Keep raw utility components separately available.

Use appropriate scaling and predeclare the primary comparison.

The learner should eventually decide whether a discovery is:

- Temporary.
- Useful only inside one world.
- Useful for a family.
- Broadly reusable.
- In need of further verification.
- Incorrect and worth deleting.

Investigate whether learned abstractions become increasingly
composable.

Test tasks requiring multiple previously learned abstractions.

Use independent evaluation domains to avoid manufacturing
compounding through hand-designed compositional structure.


============================================================
PART VIII. DEVELOP GENUINE META-LEARNING
============================================================

## 37. Measure acquisition efficiency directly

The central research metric is the amount of experience and
computation necessary to acquire an unfamiliar capability.

Define:

E(W, F, K, C)

Where:

W = previous experience
F = previous structural diversity
K = current experiments
C = total computation

For each learner checkpoint measure:

E(0) — performance before new observations.

E(1) — performance after one observation or experiment.

E(k) — performance after k experiments.

Compute:

AcquisitionGain(k) = E(0) - E(k)

when E is an error measure.

Also measure:

- Absolute final performance.
- Time to a fixed performance threshold.
- Experiments to a fixed performance threshold.
- Area under the error-versus-cost curve.
- Error reduction from experiments 1–4.
- Error reduction from experiments 4–16.
- Long-horizon predictive performance.
- Intervention decision quality.

Do not infer better learning from a larger apparent improvement
caused by a deliberately worse starting point.

Run an equal-start intervention.

Possible implementation:

Use an identical frozen starting predictor for all methods and
permit each learned updater to model residual corrections.

Initialize the residual contribution identically to zero.

Then measure improvement on identical evidence.

Also evaluate the full methods in their natural configurations.

This separates prior knowledge from learning ability.


## 38. Train the update mechanism directly

Investigate explicit meta-training over sequences of unfamiliar
environments.

For differentiable updates:

h_{t+1} =
    U_theta(h_t, a_t, observation_t)

Optimize theta against future predictive and decision losses.

For temporary parameter adaptation:

phi_{t+1} =
    phi_t + Delta_theta(
        phi_t,
        gradient_t,
        residual_t,
        context_t
    )

Compare multiple update rules:

- Ordinary backpropagation.
- Learned residual update networks.
- Learned fast weights.
- Learned preconditioners.
- Differentiable numerical inference.
- Recurrent Bayesian-style update approximations.
- Hybrid exact and learned inference.

Where feasible, differentiate through multiple adaptation steps.

Compare:

- Exact short unrolls.
- Truncated unrolls.
- First-order approximations.
- Implicit differentiation where appropriate.

The previous quick-adaptation training moved a starting point
toward copies trained on small groups of worlds.

It performed worse than ordinary training at that budget.

That is a useful negative result about that particular method.

Investigate training the update operation and future information
use directly, rather than assuming all meta-learning reduces to
learning a better initialization.


## 39. Preserve and update beliefs efficiently

Inspect Law.forward and Whole.finish.

The previous latent optimization initializes its temporary
latent vector to zero and performs several solves when processing
a new evidence prefix.

The agent also reconstructs beliefs repeatedly from stored runs.

Investigate:

- Warm-starting posterior inference.
- Incremental sufficient statistics.
- Cached factorizations.
- Low-rank posterior updates.
- Adaptive iteration counts.
- Adaptive computational depth.
- Persistent multimodal hypotheses.
- Learned initialization from the previous posterior.
- Learned stopping rules.

Verify agreement with a full recomputation reference.

Measure both inference accuracy and computational cost.

An efficient learning system should not repeatedly recompute
everything it has already established.

Test whether incremental inference improves the cost of long
experimental histories.


## 40. Test sustained compounding

This is one of the most important experiments.

We need to determine whether each new acquisition becomes cheaper
because of earlier acquisitions.

Train sequentially on streams of environments.

Save checkpoints at increasing previous-world counts.

For example:

0
16
64
256
1,024
4,096
16,384

Use feasible checkpoints determined by measured throughput.

Also organize checkpoints by the number of distinct acquired
mechanisms.

At every checkpoint evaluate the same hidden distribution of
unfamiliar tasks using independent frozen evaluation procedure.

Do not train on those evaluation tasks.

Use multiple independent world orders.

Compare:

A. Ordinary training on the same data.
B. A learner with persistent episodic memory.
C. A learner with learned compressed memory.
D. A learner with executable abstractions.
E. A learner with learned investigation.
F. The combined system.

Test whether time or experiments to reach a fixed quality decline
as previous experience accumulates.

Compare candidate scaling descriptions such as:

Saturating:

C(W) = C_floor + a * exp(-b * W)

Power law:

C(W) = C_floor + a * W^(-alpha)

Other justified models.

Fit only where enough independent observations exist.

Compare out-of-sample predictions of these descriptions.

Do not confuse a one-time improvement with sustained compounding.

Distinguish:

- Initial improvement.
- Continued improvement.
- Diminishing returns.
- Acceleration.
- Saturation.
- Negative transfer.

The practical question is whether cumulative cost savings remain
positive after the cost of obtaining previous experience.

Measure forgetting and backward transfer.

Compare against isolated learners trained separately for each
new task.

Evaluate transfer to independently constructed tasks whose
structure was not explicitly designed to reward the learner's
abstraction library.


============================================================
PART IX. BUILD A REAL AI RESEARCH LABORATORY
============================================================

## 41. This must become a central research environment

The previous implementation established that small real neural
network training runs can be executed locally.

Retain that capability.

Substantially expand what the learner is asked to accomplish.

The decisive task is:

Given a previously unfamiliar neural network training problem and
a finite experimentation budget, discover how to train that model
to a specified performance target using less total computation.

Predicting training diagnostics is an intermediate measurement.

Actual improvement in model training is the downstream objective.


## 42. Build diverse actual training environments

Include several distinct categories.

Examples:

- Linear and nonlinear regression.
- Binary and multiclass classification.
- Small multilayer networks.
- Residual networks.
- Convolutional networks where data and resources permit.
- Small attention-based sequence models.
- Recurrent models.
- Small algorithmic sequence-learning tasks.
- Generalization under distribution shifts.
- Sparse or delayed feedback learning.
- Badly conditioned optimization problems.
- Different noise and regularization regimes.

Use independent datasets where available.

Keep synthetic numerical tasks identifiable as synthetic.

Use real execution and actual gradient updates.

Hold out entire model architectures, dataset sources and
task categories.

Do not make the final test entirely a larger version of the
development task.


## 43. Expose useful measurements

Allow the learner to observe legitimate scientific measurements.

Examples:

- Training loss.
- Inner validation loss.
- Layer-specific gradient norms.
- Update-to-weight ratios.
- Activation statistics.
- Activation saturation.
- Gradient variance.
- Gradient alignment between batches.
- Approximate conditioning measurements.
- Learning progress over time.
- Distribution of parameter magnitudes.
- Training instability.
- Generalization gap.
- Computation and memory expenditure.

Charge for expensive measurements.

Do not expose the final test set or hidden evaluation metric.

Investigate learned compression of raw training signals.

Avoid manually turning each possible research diagnosis into a
fixed classifier input.

Allow the learner to discover which measurements are useful.


## 44. Implement actual research experiments

The learner should be able to:

1. Inspect the starting training behavior.
2. Construct hypotheses explaining inefficient training.
3. Design diagnostic forks.
4. Execute those forks.
5. Update its understanding.
6. Propose training changes.
7. Test candidate mechanisms.
8. Select a training method.
9. Train from a fresh independent initialization.
10. Measure the outcome.
11. Retain useful discoveries.
12. Apply them to a different architecture or dataset.

Start with schedule selection.

Then investigate discovery of bounded update equations.

For example, a candidate update computation may receive:

- Gradient.
- Current parameter values.
- Running statistics.
- Prior updates.
- Layer information.
- Time.
- Error signals.
- Available temporary state.

It may construct a new update rule from generic mathematical
operations.

Do not supply finished algorithms as the primary discovery
search space.

Existing SGD, momentum and AdamW are strong baselines.

Separate:

- Choosing known optimizer settings.
- Constructing a previously unspecified schedule.
- Constructing a new computational update rule.
- Discovering a rule that transfers.
- Discovering a rule that improves the research learner itself.

Check candidate update equations for numerical stability.

Require independently randomized training and validation runs.

A method optimized on one initialization must generalize to fresh
initializations.

Inspect engine_train.py.

The original implementation evaluates the padded maximum batch
size of 96 even when the selected batch size is smaller.

Account for actual computation separately from the number of
examples contributing to the gradient.

Where possible, implement real batch-size-dependent execution.

Verify that custom update callbacks and ordinary optimizers obey
the same intended contracts for clipping, normalization,
momentum, scheduling and other operations.

Implement numerical equivalence tests against reference optimizers.


## 45. Strong ML baselines

At minimum compare against:

- Well-tuned SGD.
- Momentum.
- AdamW.
- Random hyperparameter search.
- Successive halving.
- A learned nonadaptive training policy.
- A standard neural prediction model trained on the same evidence.
- A learner trained directly on ML environments from scratch.
- An ordinary learner given the same additional optimization compute.

Provide fair tuning opportunities.

Include both:

- Equal experimentation budgets.
- Equal total computation budgets.

Record the full cost of tuning the baselines as well.

The learner wins only when it reaches the same independently
verified quality at lower cost or achieves superior quality at
the same cost.


============================================================
PART X. SIMULATION-TO-REAL COMPUTATIONAL TRANSFER
============================================================

## 46. Transfer the investigation process

The previous ML transfer experiment mostly transferred the
physical predictor's weights.

The experimental policy was not the primary transferred object.

This is insufficient to answer our central transfer question.

We want to know whether learning how to investigate physics helps
a system investigate real neural network training.

Separate:

- Physical knowledge.
- Generic inference mechanisms.
- Experimental design strategies.
- Memory-writing strategies.
- Representation invention strategies.
- Hypothesis evaluation strategies.

Do not assume that physically specific features should transfer
to optimization dynamics.

Build learned interfaces between domain-specific observations
and a shared investigation process.

For example:

Physical observations -> Physical adapter
ML observations       -> ML adapter

Both map into:

- A learned experimental-history representation.
- A learned uncertainty representation.
- A distribution of possible consequences.
- A representation of experimental cost.
- A representation of available interventions.
- A transferable evidence-update mechanism.
- A transferable experiment policy.

Test generic raw measurement tokens as an alternative.

Record exactly what information the adapters supply and what
was learned.

Verify whether a control channel actually receives training
gradients.

The existing physical architecture uses one control channel,
while the ML learner uses five.

The existing positional control embedding can therefore leave
several ML control embeddings without prior training.

Investigate:

- Learned actuator bindings.
- Shared control encoders.
- Permutation-equivariant actuator representations.
- Different numbers of physical control channels.
- Resetting domain-specific control embeddings.
- Transfer with the physical encoder removed.

Do not confuse a failed arbitrary embedding alignment with
failure of general investigative reasoning.


## 47. Mandatory transfer experiments

Maintain separate lineages.

LINEAGE A

Physics-only training and selection.

Freeze before observing ML transfer results.

LINEAGE B

ML-only training.

LINEAGE C

Mixed physics and ML training.

LINEAGE D

Continual cross-domain learning with persistent memory.

LINEAGE E

Recursive research improvements produced inside the ML laboratory.

Implement component-transfer studies.

At minimum:

1. Fully fresh learner.
2. Physics predictor only.
3. Physics evidence updater only.
4. Physics experiment policy only.
5. Physics memory mechanism only.
6. Shared representation only.
7. Full physics transfer.
8. Shuffled pretrained parameters.
9. ML-only learner at matched total compute.
10. Combined system.

Where full factorial testing is expensive, prioritize the 2x2
comparison:

                       Fresh predictor       Physics predictor

Fresh policy           A                     B
Physics policy         C                     D

Use legitimate shared interfaces.

Evaluate:

- Zero ML-specific training feedback.
- Limited ML adaptation.
- Increasing ML experience.
- Transfer to unseen architectures and datasets.
- Actual training quality.
- Actual training cost.

Use a common predictor when isolating the experiment policy.

Use a common selector when isolating the updater.

Use actual learned policies in the ML investigations.

Do not evaluate all neural arms with a fixed probing rule.

The key result is whether simulated experience produces a
measurable improvement in the acquisition of real ML knowledge
after counting the cost of that simulated experience.


============================================================
PART XI. REBUILD RECURSIVE SELF-IMPROVEMENT
============================================================

## 48. The previous RSI experiment is inadequate

This is a primary research requirement.

The previous system contained a table of 24 predefined
modifications.

Examples included:

- More memory.
- More features.
- Wider model.
- Learned form.
- Revised evidence.
- Different learning rates.

The successful apprentice discovered that enabling a Claude-written
learned-law mechanism improved the learner.

Its self-editing option was disabled.

Both successful lineages retained the same modification in the
first generation.

Neither retained another improvement.

Retain this system as a historical fixed-menu search baseline.

Do not treat selecting a complete known algorithm from such a
menu as autonomous algorithm invention.

Do not use it as the primary RSI architecture.


## 49. Define genuine recursive improvement operationally

Represent the complete system at generation g as:

S_g = (L_g, I_g, M_g)

Where:

L_g = the learner and its learning procedures.

I_g = the improver responsible for proposing, testing and
      selecting future modifications.

M_g = retained knowledge, abstractions and research experience.

A generation may produce:

S_{g+1} = I_g(S_g, experimental_history, budget)

The trusted evaluator independently determines whether the
resulting system improves.

There are several increasingly strong claims:

Level R0

Ordinary training improves the model.

Level R1

An automated system selects a useful known modification.

Level R2

A system constructs a useful new learning computation.

Level R3

A system changes the procedure through which it generates
future improvements.

Level R4

The changed procedure produces measurably better improvements
on matched fresh targets.

Level R5

That ability improves across successive generations and
independent lineages.

Keep these levels distinct.

Our primary RSI research goal is R4 and ultimately R5.


## 50. Create an open, bounded modification space

Extend the typed computational graph machinery to represent
learning algorithms and research procedures.

Editable components should include, where scientifically useful:

- Feature computations.
- Representation topology.
- Internal connectivity.
- Temporary state.
- Evidence-update computations.
- Credit assignment.
- Persistent memory operations.
- Loss components.
- Training curricula.
- Experiment proposal.
- Experiment ranking.
- Hypothesis creation.
- Candidate modification proposal.
- Trial allocation.
- Internal evidence aggregation.
- Reuse of previous research experience.

The editable system must be able to construct combinations
and computational dependencies that Claude did not individually
specify.

Use typed numerical primitives, subgraphs, learned components
and bounded iterative operations.

Maintain an immutable, trusted outer layer for:

- Actual scientific evaluation.
- Resource limits.
- Data access.
- Held-out distributions.
- Numerical safety checks.
- Artifact accounting.
- Execution isolation.
- Acceptance evidence.

The learner may improve how it internally estimates an
experiment's value.

It cannot alter the external criteria by which its claimed
performance is verified.

Do not grant the editable system unrestricted access to repository
code or arbitrary operating-system operations.


## 51. Develop an improver that actually learns to conduct research

Implement an improver with an explicit research history.

For each previous candidate record:

- Starting learner characteristics.
- Starting computational graph.
- Training traces.
- Failure signatures.
- Proposed modification.
- Actual computational difference.
- Short-training result.
- Extended-training result.
- Transfer result.
- Compute spent.
- Whether the modification was retained.
- Whether it continued helping later.

Train the improver to predict:

- Which structural modifications are promising.
- Which failures are caused by limited optimization.
- Which failures are caused by missing computation.
- Which observations would resolve uncertainty.
- Which candidates should receive additional resources.
- Which apparent improvements are likely to disappear.
- Which past discoveries transfer to the current problem.

Use a learned representation of candidate graphs and research
histories.

A possible implementation:

graph_embedding = GraphEncoder(current_learner)

history_embedding = ResearchEncoder(previous_trials)

failure_embedding = TraceEncoder(training_diagnostics)

proposal_distribution =
    ProposalNetwork(
        graph_embedding,
        history_embedding,
        failure_embedding,
        remaining_budget
    )

candidate_value =
    ValueNetwork(
        graph_embedding,
        candidate_graph,
        history_embedding
    )

The improvement policy should receive credit for whether its
proposed changes actually improve independently evaluated
successors.

Investigate general algorithm search approaches such as
AutoML-Zero and learned program synthesis for inspiration.

Compare against strong generic program-search methods.

Do not reward a proposal for looking sophisticated.

Reward validated improvements in subsequent learning.


## 52. The improver must be capable of changing itself

Maintain versions:

I0
I1
I2
I3

Implement an editable component of the improvement procedure.

Examples of what can change include:

- How candidate graphs are constructed.
- Which information is attended to.
- How prior failures influence future proposals.
- How short-run performance predicts final performance.
- How alternatives are combined.
- Which experiments are performed before accepting a change.
- How research budgets are allocated.
- How the improver learns from rejected modifications.

A higher-level change must affect an actual downstream research
decision.

For example, a new trial-allocation computation must influence
which candidate receives more training.

A new credit-assignment computation must influence a later
proposal.

An altered internal acceptance policy must be tested through
actual acceptance and subsequent investigations.

Merely changing an inactive flag cannot count.

Merely increasing a generation counter cannot count.

Ordinary parameter training of a fixed improver should be
reported separately from structural improvement of that improver.


## 53. Delete the confounds identified in the previous RSI run

The following are mandatory corrections.

A. No-op edits

Canonicalize programs.

Reject syntactically unchanged programs.

Reject edits to parameters already set to the proposed value.

Detect common algebraic equivalences where feasible.

Use behavioral equivalence probes.

No-op proposals must never count as successful changes.

B. Paired randomization

Do not derive experimental training seeds from:

- Global call counters.
- Worker order.
- Candidate ordering.
- Process scheduling.
- Completion time.

Use explicit derivation such as:

seed = stable_seed(
    target_id,
    generation,
    paired_trial,
    replicate,
    purpose
)

The corresponding comparison arms must receive matched
initializations, data orders, experimental randomness and
training stochasticity where appropriate.

Additional architectural parameters may require separate
initialization streams.

Record them.

C. Identity-edit test

Force the exact same program through both branches.

Require identical results within justified numerical tolerance.

Repeat with:

- Reversed execution order.
- Different worker counts.
- Different candidate enumeration order.
- Interrupted and resumed execution.

The previous instance in which an unchanged edit earned a
positive gain must become a failing regression test.

D. Causal path test

Every editable operation must have a test showing how it can
affect a subsequent measured decision.

If an edited computation only affects a second or third research
decision, evaluate it through that decision.

E. Deduplicate proposals

Do not repeatedly spend the candidate budget evaluating
identical structural modifications.

Replicated stochastic trials are permitted when explicitly
identified as replicates.

F. Optimizer continuity

Preserve optimizer state, learning-rate schedules, warmup
position, training-data position and memory when promoting
a candidate.

The previous implementation appears to reconstruct the optimizer
during candidate promotion while training the comparison
continuously.

Run uninterrupted versus segmented training equivalence tests.

Use identical segmentation in relevant controls.

G. Equal computation

Give every strategy one explicit total budget.

Charge for:

- Proposal generation.
- Failed modifications.
- Short trials.
- Extended trials.
- Evaluation used by the learner.
- Fallback training.
- Training of the improver.
- Nested improvement calls.
- Memory access.
- Verification required to make a decision.

Do not train an additional unchanged parent outside the search
budget and then permit the selected lineage to inherit it without
charging the work.

Reporting-only shadow controls may be executed separately if
they cannot influence selection or be inherited.

H. Proper statistical units

Multiple transformed views of one world are not independent
research targets.

Different predictions from one learner are not independent
improvers.

Several seeds of one target architecture do not establish
generalization across target architectures.

Maintain root identities through all transformations.


## 54. Learn from complete research outcomes

The previous improver appears to assign much of its credit using
very short candidate evaluations.

A slow-starting candidate may perform poorly in early training and
substantially outperform alternatives later.

Measure:

- Short-run versus extended-run rank correlation.
- Rank reversals.
- False rejection rate.
- Value of additional candidate evaluation.
- Whether the improver learns when more experimentation is useful.

Use a prespecified fraction of the research budget to extend
randomly selected early rejects.

Charge this compute.

Train the improver on independently evaluated retained descendants
and subsequent learning utility.

Do not optimize only short-term validation improvement.


## 55. Mandatory matched-target recursive improvement benchmark

For an unfamiliar target learner T define:

G(I,T,B) =
    J(successor produced by I using budget B)
    - J(matched ordinary continuation of T)

J must measure independently validated learning performance.

Give each version I0, I1, I2 and I3:

- An identical starting target.
- Identical available information.
- Identical modification language.
- Identical resource budget.
- Identical evaluation opportunities.
- Matched experimental randomness.
- Independent final evaluation.

Compare:

G(I1,T,B) - G(I0,T,B)
G(I2,T,B) - G(I1,T,B)
G(I3,T,B) - G(I2,T,B)

Evaluate on multiple target architectures.

Examples:

- Original relational learner.
- Learner already containing the known learned-law solution.
- Recurrent latent world model.
- Learned fast-weight learner.
- Generic sequence learner.
- Small ML training agent.

Include targets with different actual weaknesses.

Do not allow one universally beneficial prewritten switch to solve
the entire benchmark.

Compare:

- Frozen initial improver.
- Fixed best modification learned on development targets.
- Original 24-operation menu.
- Uniform graph search.
- Generic evolutionary graph search.
- Trained fixed-architecture improver.
- Structurally modified improver.
- Equivalent ordinary training.
- Improver with shuffled diagnostics.

Run conditions with:

- Empty archive.
- Identical shared archive.
- Each improver's native archive.

Swap a later improver into an earlier learner.

Replace a later learner's improver with its initial version.

Revert the proposed structural improvement while retaining
otherwise matched state.

Measure whether its advantage disappears.

A genuine recursive claim requires a machine-generated alteration
that causally improves subsequent improvement ability.

One successful learner modification is insufficient.

A single positive transition is insufficient for a sustained
recursive improvement claim.

For pilot studies use three successive generations.

For confirmation, add independent lineages, fresh target
architectures and longer sequences according to observed
variance and compute availability.

Do not demand literal monotonicity in every noisy individual
run.

Require replicated statistical evidence of improvement over
successive transitions.


============================================================
PART XII. CONTINUAL LEARNING, MEMORY AND SELF-PLAY
============================================================

## 56. Multiple memory timescales

Investigate:

- Immediate sensory state.
- Short-term experimental history.
- Temporary hypotheses.
- Persistent world knowledge.
- Reusable abstractions.
- Memory of successful scientific experiments.
- Memory of failed hypotheses.
- Memory of successful and unsuccessful algorithm changes.

Train memory-writing and retrieval decisions against future
learning utility.

Measure the value of remembering:

- Raw observations.
- Inferred parameters.
- Compressed relationships.
- Executable functions.
- Experimental strategies.
- Failure explanations.
- Conditional knowledge about where an abstraction applies.

A memory is useful when it improves a later investigation or
reduces its cost.

Compare memory at matched storage and retrieval budgets.

Measure storage growth, forgetting, interference and whether
consolidation can compress previous experience.


## 57. Adversarial curriculum and scientific self-play

Implement a bounded environment-generation or selection mechanism
that can identify weaknesses in the current learner.

Possible functional roles:

- Investigator.
- World generator.
- Counterexample finder.
- Competing theorist.
- Experimental planner.
- Critic of proposed explanations.

The generator should seek environments that are:

- Learnable in principle.
- Informative.
- Structurally diverse.
- Challenging to the current learner.
- Useful for improving performance elsewhere.

Do not reward the generator solely for maximizing learner error.

That can produce impossible, noisy or irrelevant tasks.

Reward it according to measured learning progress and downstream
transfer.

For example:

GeneratorUtility(world) =
    improvement_on_independent_future_tasks
    - cost
    - redundancy_penalty

Compare:

- Uniform coverage.
- Randomized difficulty.
- Error-based curriculum.
- Learning-progress curriculum.
- Transfer-based curriculum.
- Adversarial counterexample generation.

Keep final evaluation families completely outside the curriculum
feedback loop.

Measure whether self-generated experience produces more useful
learning per unit of compute than independently sampled
experience.


============================================================
PART XIII. SCIENTIFIC VERIFICATION AND ANTI-SHORTCUT RULES
============================================================

## 58. A separate trusted research verification system

Implement an independent verification command.

For example, from swm/:

PYTHONPATH=src python -m swm2.discovery2.audit

The precise command may follow repository conventions.

The verification system must reconstruct results from:

- Raw measurements.
- Serialized learner states.
- Trained checkpoints.
- Experimental manifests.
- Computational graphs.
- Action histories.
- Cost ledgers.
- Candidate modification records.
- Frozen evaluation specifications.

It must not rely on manually entered verdicts.

Create a machine-readable experiment contract before confirmation.

Every required experiment must have a unique identity.

For example:

experiment_id
scientific_claim_id
source_commit
code_hashes
data_manifest_hash
checkpoint_hash
split
world_ids
root_world_ids
family_ids
target_architecture_ids
lineage_ids
training_seeds
evaluation_seeds
required_arms
required_controls
required_metrics
required_replicates
resource_limits
completion_criteria

The audit must match exact identities.

A filename prefix is insufficient.

A development run cannot satisfy a confirmation requirement.

A diagnostic run cannot satisfy a full-system requirement.

A single completed lineage cannot satisfy a specified
multiple-lineage experiment.

A code path existing cannot satisfy a behavioral requirement.


## 59. Separate execution completion from scientific success

Every experiment has two independent statuses.

Execution status:

NOT STARTED
RUNNING
COMPLETE
INCOMPLETE
INVALID

Scientific status:

SUPPORTED
UNSUPPORTED
INCONCLUSIVE
NOT TESTED

A valid negative experiment can be COMPLETE and UNSUPPORTED.

A missing experiment is INCOMPLETE and NOT TESTED.

An undertrained experiment may be COMPLETE but INCONCLUSIVE.

A broken causal comparison is INVALID.

Do not require positive scientific findings to pass the
execution audit.

Do not allow invalid experiments to be interpreted as decisive
negative findings.


## 60. Mandatory deliberately broken implementations

Create a corruption and regression test suite.

The verification system must detect:

1. A learner ignoring observations.

2. A learner using hidden family identifiers.

3. A learner exploiting a spurious feature.

4. An updater whose internal state never changes.

5. An action policy whose decisions ignore experimental history.

6. A multistep planner whose depth does nothing.

7. A predictor reading future outcomes.

8. A representation learner with collapsed embeddings.

9. A memory that retrieves exact task identities.

10. A growth mechanism that silently replaces its updater.

11. A proposed new module with no computational effect.

12. An improver that simply copies its parent.

13. An improver accepting a no-op edit.

14. An improver evaluated before its modification can have any
    causal effect.

15. A candidate secretly receiving more training.

16. A fallback learner whose compute is uncharged.

17. A promotion that resets the optimizer incorrectly.

18. Paired comparisons with mismatched seeds.

19. Two same-family worlds exchanged in paired records.

20. A confirmation record renamed from a development record.

21. A changed checkpoint with an old measurement.

22. Missing or crashed required jobs.

23. A modified evaluator.

24. A stale experiment-selector checkpoint.

25. An apparent advantage caused solely by different starting
    predictions.

Measure false positives on healthy implementations.

Do not write a detector that passes simply because it recognizes
the synthetic broken implementation's class name.

Use behavioral or provenance-based detection.


## 61. Preserve independent evaluation

Before opening new confirmation results, freeze:

- Code version.
- Relevant dependencies.
- Evaluator.
- Checkpoints.
- Thresholds.
- Statistical methods.
- Experimental contrasts.
- Baselines.
- Training budgets.
- Task-generation definitions.
- Required controls.
- Intended claims.

Draw fresh evaluation seeds only after the freeze.

Where possible separate development and evaluation processes.

Use read-only evaluation artifacts and a dedicated verification
entry point.

Never expose confirmation outcomes to the editable learner.

Any modification informed by confirmation results requires a
fresh independent confirmation set.

Record post-freeze corrections with their precise effects.

Do not present internally generated holdouts as externally
independent validation.

Document any remaining independence limitations.

The old confirmation worlds have already been examined and
must be treated as development evidence for this new research.


## 62. Statistical evaluation

Use independent experimental units.

For physical testing:

- Cluster related worlds by mathematical family.
- Preserve world-level pairing.
- Account for multiple training seeds.

For ML:

- Cluster by dataset and architecture.
- Preserve independent initialization identities.

For RSI:

- Cluster by target architecture, root target and independently
  trained research lineage.

Use hierarchical bootstrap or other appropriate paired methods.

Report all individual groups when their number is small.

Do not produce artificially narrow confidence intervals by
treating correlated measurements as independent.

Report:

- Effect sizes.
- Intervals.
- Per-seed results.
- Per-family results.
- Replication counts.
- Failure rates.
- Worst-case regressions.
- Statistical uncertainty.

Use fresh replication or prespecified multiplicity controls for
claims selected from many hypotheses.

Set meaningful practical effect thresholds before confirmation.

Avoid treating lack of significance as proof of equivalence.

Estimate equivalence margins where appropriate.

Record one-sided or two-sided tests explicitly.


## 63. Human-level learning efficiency

The ultimate comparison with human learning must be operationalized
carefully.

Do not compare raw model observations against human experience
without accounting for human prior knowledge.

Develop a future evaluation protocol using:

- Identical observable information.
- Identical legal intervention opportunities.
- Comparable task instructions.
- Matched budgets of independent experiments.
- Unfamiliar mechanism families.
- Equivalent response requirements.
- Prediction and decision accuracy.

Where independent human benchmark data are available and legally
usable, compare against them.

If suitable data are unavailable, implement the evaluation
interface and report human comparison as untested.

Do not invent human reference performance.

Do not recruit participants or take external actions without
authorization.


============================================================
PART XIV. TOTAL TRAINING EFFICIENCY
============================================================

## 64. Count all computation

Our objective concerns total learning efficiency.

Record separately:

- Environment construction.
- Data collection.
- Generated trajectories.
- Training-only privileged branches.
- Meta-training.
- Base-model training.
- Inference.
- In-world adaptation.
- Experimental planning.
- Program generation.
- Candidate testing.
- Failed candidates.
- Memory access.
- Verification required for decisions.
- Recursive improvement.
- Research overhead.
- Final independent benchmarking.

Track:

- CPU seconds across all processes.
- Wall-clock seconds.
- Estimated mathematical operations where practical.
- Actual training examples processed.
- Actual batch computation.
- Peak memory.
- Persistent memory.
- Parameter count.
- Temporary state size.
- Number of simulator calls.
- Number of real gradient updates.
- Number of independent environmental interactions.

Use child-process measurements.

time.process_time() in a parent process alone is insufficient
for measuring multiprocessing computation.

Separate the cost of scientific evaluation infrastructure from
the cost the deployed learner would actually incur.

Do not omit evaluation work that influences learner decisions.


## 65. Compute efficiency curves

For each serious candidate, compare cost to independently
verified quality at multiple compute budgets.

Use approximately logarithmic spacing.

Where feasible span at least two orders of magnitude.

Measure:

C_standard(q)

C_proposed(q)

EfficiencyRatio(q) =
    C_standard(q) / C_proposed(q)

Only report ratios for comparable quality targets.

Report unsuccessful attempts to reach the target.

Use success-by-budget curves and censored time-to-quality
analysis where appropriate.

Do not silently exclude failed tasks.

Compute cold-start cost:

C_total(N) =
    C_initial_training
    + sum over N tasks of C_acquisition
    + C_continual_learning
    + C_improvement

Compute amortized cost per additional task.

Determine the break-even number of future tasks.

Where progress is only observed in interaction efficiency,
state that explicitly.

The previous fivefold reduction in experiments and roughly
fiftyfold increase in measured evaluation time demonstrate why
these quantities must be separated.

Standardize timing measurements so every compared method performs
equivalent work.


## 66. Bridge toward frontier-level training

Even a successful physical learning algorithm may fail to scale
to general intelligence.

Build an explicit research bridge.

Milestone 1

Learn unfamiliar small mechanisms with fewer experiments.

Milestone 2

Transfer the acquisition mechanism between substantially
different physical and computational domains.

Milestone 3

Discover learning procedures that reduce real neural network
training cost.

Milestone 4

Demonstrate that the same learning mechanisms help on increasing
model sizes and independently held-out task classes.

Milestone 5

Demonstrate cumulative improvement in acquiring new capabilities
without replaying the full history.

Milestone 6

Demonstrate improving research ability across successive
generations.

Milestone 7

Only after these findings justify it, investigate larger-scale
language, scientific reasoning, programming and multimodal
training.

Include small sequence-learning tasks using the same permitted
data for conventional and proposed learners.

Where resources permit, include a small conventional Transformer
baseline.

Separate:

- Memorization.
- Inference of hidden rules.
- Compositional generalization.
- Extrapolation to longer sequences.
- Learning an unfamiliar task from demonstrations.
- Learning through active interaction.

An improvement on miniature training jobs does not establish an
improvement in frontier-scale pretraining.

Determine which computational properties might prevent scaling.

Examples:

- Quadratic or cubic inference complexity.
- Large per-world numerical solves.
- Unbounded memory growth.
- Expensive branching.
- Long unrolled optimization.
- Poor parallelization.
- Dependence on privileged simulation.
- Insufficient representation capacity.

Estimate computational scaling from measured implementations.

Do not assume favorable scaling without evidence.


============================================================
PART XV. RESEARCH EXECUTION AND ITERATION
============================================================

## 67. Organize the research around decisive experiments

Do not implement everything described in this prompt before
executing a real experiment.

Begin with a small integrated system.

The first integrated pilot must include:

- Existing particle physics.
- Existing transport physics.
- Several structurally different mechanisms.
- Actual neural network training.
- A serious trainable world model.
- A learned evidence updater.
- A learned experiment selector.
- Genuine multistep experimental branching.
- A provisional representation expansion.
- Persistent state across worlds.
- A bounded graph modification mechanism.
- An editable improvement procedure.
- Three successive improvement attempts.
- Independent evaluation.
- Complete compute accounting.

A pilot can use relatively small parameters and budgets.

Suggested initial sizes:

32–128 training worlds.
4–8 mathematically distinct families.
4–8 entities.
16–36 time steps.
4–8 predictive hypotheses.
6–12 initial candidate experiments.
Planning depth 3.
64–128 hidden state dimensions.
4–8 candidate research modifications per round.
Three improvement rounds.

These values are proposed starting configurations.

Profile them.

Reduce pilot scale if necessary while preserving all critical
computational paths.

A smoke test verifies execution.

It does not establish a research conclusion.

After the integrated pilot, expand the strongest mechanisms and
the diversity of environments.


## 68. First decisive experiments

Prioritize these experiments.

E1 — Corrected existing learner

Reproduce the late-performance problem.

Repair prefix sampling, evidence revision, trajectory horizon
and representation-growth integrity.

Determine how much of the problem was implementation-related.

E2 — Genuine active investigation

Train the learned experiment selector with multistep future
utility using its current predictor.

Compare with strong fixed and information-based baselines.

E3 — Representation invention

Demonstrate whether a surprising observation can produce a
provisional abstraction that transfers to another world.

E4 — New evidence-processing architecture

Compare a serious recurrent predictive learner with the
corrected learned Law model.

Run matched-start and matched-evidence comparisons.

E5 — Structural diversity

Increase mathematical family diversity independently of data
volume and training steps.

E6 — Physics-to-ML investigation transfer

Transfer the experimental policy and evidence updater separately
from physical features.

E7 — Actual training efficiency

Require the learner to improve real neural network training to
a fixed quality target.

E8 — Autonomous structural improvement

Generate new computations through the bounded graph language.

Start from targets that already have the known learned-law
improvement.

E9 — Improvement of the improver

Test I0 through I3 on matched fresh targets.

E10 — Sustained acquisition efficiency

Evaluate how the cost of learning genuinely unfamiliar
mechanisms changes with increasing previous experience.

These experiments are the backbone of this research cycle.

Do not allow a minor improvement in one-step prediction to
displace E2 through E10.


## 69. Training adequacy

Before interpreting a negative architectural result:

1. Verify gradient correctness.
2. Verify the intended parameters receive updates.
3. Verify a tiny-data overfit test.
4. Verify recovery of a known learnable relationship.
5. Verify dependence on actual observations.
6. Verify training at several optimization budgets.
7. Test several capacities.
8. Test multiple reasonable learning rates.
9. Inspect numerical conditioning.
10. Inspect generalization gaps.
11. Compare against additional ordinary training.
12. Check optimizer and scheduler continuity.
13. Verify train and evaluation access symmetry.
14. Verify the actual computational path.

For serious competing learners, use at least:

- Three training budgets.
- Multiple dataset sizes.
- Three capacities.
- Two learning rates.
- Multiple independent training roots when feasible.

Use structured screening rather than exhaustive Cartesian products.

Maintain learning curves.

If the learner is still materially improving at the largest
budget, mark the experiment training-limited.

Do not reject an entire learning paradigm because one small
configuration failed.


## 70. Mandatory failure diagnosis

For every important failure record:

- What was expected.
- What happened.
- Effect size.
- Uncertainty.
- At least two plausible competing explanations.
- The observation that distinguishes them.
- The controlled test performed.
- Result of that test.
- Remaining uncertainty.
- The next implementation change motivated by that evidence.

Use controlled replacements.

Examples:

If the learner fails:

- Give it additional observations.
- Give it more informative observations.
- Temporarily supply a correct representation.
- Temporarily supply a correct belief updater.
- Replace the experiment selector with a privileged planner.
- Increase model capacity.
- Increase optimization budget.
- Supply noise-free observations.
- Remove irrelevant distribution shifts.

Use privileged access only in diagnostic arms.

If the output remains poor even with the correct representation,
investigate inference.

If inference succeeds with excellent observations but actual
performance is poor, investigate experimentation.

If the learner fits training perfectly but fails on independent
worlds, investigate representation and distribution generalization.

If a simple method beats the sophisticated one, determine why.

Do not dismiss simple methods.


## 71. Maintain a broad research hypothesis portfolio

Preserve the existing hypotheses H1 through H16.

Add the new hypotheses introduced by this assignment.

Maintain meaningful alternatives across:

- Predictive representation learning.
- Hierarchical latent inference.
- Multiple competing explanations.
- Learned fast weights.
- Recurrent belief updates.
- Local plasticity.
- Learned experimentation.
- Counterfactual planning.
- Representation invention.
- Executable abstraction learning.
- Persistent memory.
- Continual consolidation.
- Transfer-based curricula.
- Self-play.
- Structural program discovery.
- Learned scientific research policies.
- Improvement of improvement procedures.

Wave 1:

Establish implementation correctness, controls and a small
integrated experiment.

Wave 2:

Investigate why the strongest mechanisms succeed or fail.

Generate and implement at least two materially new hypotheses
motivated by observed failures.

Wave 3:

Test strengthened mechanisms at larger budgets, on more diverse
mathematical families and independent confirmation environments.

Reserve resources for unconventional approaches and slow-starting
mechanisms.

Do not consider slightly different activation functions, learning
rates or hidden dimensions to be separate fundamental research
directions.

An idea earns further investment through evidence and its ability
to address an important limitation.


## 72. Suggested allocation of research effort

Use approximately:

30% — World-model architecture, inference and representation
      invention.

25% — Active experimental design and learning the process of
      investigation.

20% — Real ML research and cross-domain transfer.

15% — Autonomous improvement and improvement of the improver.

10% — Environment diversity, experimental integrity and
      independent evaluation infrastructure.

These are initial effort priorities.

Reallocate when evidence identifies a binding limitation.

Integrate real ML experimentation into the architectural,
experimental-design and recursive-improvement work whenever
possible.

Do not spend the entire research budget engineering simulation
infrastructure.

Do not spend the entire research budget refining the existing
physical prediction network.


============================================================
PART XVI. PERSISTENT RESEARCH SCAFFOLDING
============================================================

## 73. Preserve the assignment across context resets

Write this entire assignment to a persistent research directive
inside the new experiment directory.

Create a concise always-loaded summary in the appropriate
repository instruction files while preserving existing
instructions.

The summary must include:

- Ultimate objective.
- Six distinct learning capabilities.
- Required integrated learning loops.
- Primary experiments E1 through E10.
- Known implementation failures.
- Prohibited shortcuts.
- Scientific verification rules.
- Resource constraints.
- Current research state.
- Exact resume location.

Create:

RESEARCH_DIRECTIVE.md
RESEARCH_STATE.md
EXPERIMENT_CONTRACT.json
HYPOTHESES.md
FAILURE_LEDGER.md
RESEARCH_LOG.md
PREVIOUS_EXPERIMENT_AUDIT.md
COMPUTE_LEDGER.jsonl

Maintain two separate hypothesis histories:

1. Ideas proposed by Claude as the human-directed research
   engineer.

2. Ideas generated autonomously by the trained research system.

Never attribute the first history to the second.

After every substantial iteration update RESEARCH_STATE.md with:

- Current strongest learner.
- Strongest remaining baseline.
- Most important demonstrated capability.
- Most important unresolved limitation.
- Current evidence about its cause.
- Most informative next experiment.
- Exact executable resume command.
- Running or incomplete jobs.
- Available checkpoint locations.
- Accumulated computational cost.

After every context reset read the current directive and research
state before proceeding.


## 74. Implement an executable completion supervisor

Provide commands equivalent to:

PYTHONPATH=src python -m swm2.discovery2.audit --fast

PYTHONPATH=src python -m swm2.discovery2.audit --full

PYTHONPATH=src python -m swm2.discovery2.audit --json

PYTHONPATH=src python -m swm2.discovery2.audit --hook

The fast audit verifies manifests, records and required
measurements.

The full audit independently reloads selected checkpoints,
recomputes measurements and reruns relevant causal checks.

The hook must distinguish:

- Scientifically valid negatives.
- Missing experiments.
- Broken experiments.
- Missing artifacts.
- Genuinely external resource limitations.

Test every exit path.

A fast audit may report that checkpoint reproduction was skipped.

It must not falsely report successful full reproduction.

The hook should only block routine completion for meaningful
outstanding implementation or experimental obligations.

Prevent infinite retry loops.

Do not change global Claude Code settings.

Keep any hook configuration local to the project and consistent
with applicable permissions.

Create adversarial tests that deliberately attempt to satisfy
the supervisor using:

- Renamed results.
- Empty placeholders.
- Old records.
- Duplicate measurements.
- Inactive implementations.
- Modified thresholds.
- Invalid checkpoint identities.
- Incorrect budgets.
- Missing independent targets.

The supervisor must detect these attempts.


## 75. Research decision rule

Before every substantial new implementation or experiment,
explicitly answer these internally and record a concise scientific
rationale:

1. Which limitation of the current learning algorithm am I
   attempting to remove?

2. What observation indicates this limitation exists?

3. What plausible alternative explanation could produce the
   same observation?

4. What specific change distinguishes these explanations?

5. What capability would improve if this hypothesis is correct?

6. How does this advance the eventual objective of radically
   more efficient general intelligence?

7. What would cause me to abandon this hypothesis?

Do not implement mechanisms solely because they are interesting.

Do not endlessly optimize a component whose improvement cannot
materially affect the central objective.

Be willing to abandon the current architecture when evidence
indicates a different direction is more promising.


============================================================
PART XVII. REQUIRED FINAL DELIVERABLES
============================================================

## 76. Deliver actual implementation and measured results

I expect:

1. A working integrated learning system.

2. Repaired experimental integrity.

3. Multiple serious trainable architectures.

4. Substantially expanded mathematical mechanism diversity.

5. A learned multistep experiment policy.

6. A trainable evidence-update mechanism.

7. An autonomous representation-construction mechanism.

8. A single-surprise abstraction-transfer experiment.

9. Persistent memory evaluated through later utility.

10. A functioning real neural network research environment.

11. Simulation-to-ML transfer matrices.

12. A bounded structural learning-algorithm search mechanism.

13. A genuinely editable improvement procedure.

14. A matched-target comparison across generations.

15. An independent verification system.

16. Deliberately broken control implementations.

17. Training adequacy curves.

18. Learning curves across current experimental budgets.

19. Learning curves across accumulated previous experience.

20. Learning curves across mathematical family diversity.

21. Learning curves across total computational expenditure.

22. Per-family generalization results.

23. Cold-start and amortized cost accounting.

24. Complete accepted and rejected modification histories.

25. A preserved record of negative results.

26. Reproducible commands.

27. An artifact archive and manifest containing the raw
    measurements and necessary trained checkpoints.

28. A clean-checkout reproduction test.

29. A precise distinction between autonomous discoveries and
    Claude-authored engineering.

30. A clear recommendation for the next decisive experiment.

Do not generate a report claiming these deliverables exist when
some are missing.

Show exactly which ones exist and which remain incomplete.


## 77. Required discovery traces

Provide readable traces of actual investigations.

Include successful and unsuccessful examples where available.

For an unfamiliar physical world show:

- Initial predictions.
- Competing explanations.
- Uncertainty.
- Candidate experiments.
- Predicted outcomes.
- Chosen experiment.
- Actual outcome.
- Belief revision.
- Representation change.
- Performance on an unseen intervention.
- Whether a discovery transferred to another world.

For an ML research task show:

- Initial training behavior.
- Recorded measurements.
- Hypotheses represented by the system.
- Experiments conducted.
- Proposed training modification.
- Actual mathematical computation.
- Cost of research.
- Outcome on fresh training seeds.
- Transfer to another architecture.

For recursive improvement show:

- Original learner.
- Original improver.
- Identified limitation.
- Proposed computational modification.
- Actual graph difference.
- Competing modifications.
- Reasons for selection according to recorded policy scores.
- Validation outcomes.
- Rejected candidates.
- Retained candidates.
- Subsequent changed research behavior.
- Measured benefit on fresh targets.
- Accounting of all consumed resources.

Use genuine logged measurements.

Do not invent explanations or retrospective narratives about
what the learner was thinking.


## 78. Required final scientific conclusions

Answer each independently.

1. Does the system learn genuinely unfamiliar laws?

2. Does it extract more useful knowledge from identical
   observations?

3. Does it independently choose more informative experiments?

4. Does it recognize experiments with delayed value?

5. Does it construct computational representations that were
   absent from its initial architecture?

6. Can a discovery from one experiment transfer to another world?

7. Does previous experience improve acquisition efficiency after
   controlling for prior knowledge?

8. Does that advantage persist as previous experience increases?

9. Does it generalize to structurally unfamiliar mathematical
   families?

10. Does it transfer between independent environments?

11. Does simulated learning improve real AI research?

12. Can the system discover a training algorithm that reduces
    actual neural training cost?

13. Can the system autonomously improve its own learner?

14. Can it autonomously improve its own improvement procedure?

15. Do gains continue across successive generations?

16. Does the system outperform conventional training after all
    computational costs are included?

17. What evidence supports or contradicts the possibility of
    eventual orders-of-magnitude efficiency gains?

18. What is currently the most important obstacle to developing
    a substantially more efficient general learning algorithm?

For every answer provide:

- Verdict.
- Best available measurement.
- Strongest alternative explanation.
- Important limitations.
- Next decisive experiment where unresolved.

============================================================
FINAL EXECUTION INSTRUCTION
============================================================

Begin now.

Do not stop after producing another research plan.

Do not stop after implementing the physics environments.

Do not stop after implementing one neural network.

Do not stop after achieving a favorable next-step prediction
score.

Do not stop after implementing an improvement procedure that
selects among predefined algorithms.

Do not stop after the first set of unsuccessful experiments.

Do not declare an autonomous discovery when Claude supplied the
actual solution.

Do not declare a recursive improvement because the modified
learner performs better.

Do not silently reduce the scientific standard because
computation is limited.

If resources are constrained, reduce pilot scale first.

Preserve the essential mechanisms and comparisons.

If a genuine resource or session boundary prevents completion,
save all available evidence, checkpoints, exact outstanding work
and deterministic resume commands.

Keep the corresponding research claims incomplete or
inconclusive.

Scientific success is never required.

Scientifically valid implementation, experimentation, failure
analysis and honest evidence accounting are required.

You have substantial freedom to pursue better architectures and
research strategies than the specific ones proposed here.

Use that freedom.

Challenge the research thesis.

Investigate radical alternatives.

Retain simple mechanisms when they genuinely outperform more
complex ones.

Keep returning to the fundamental question:

WHAT IS PREVENTING THIS SYSTEM FROM ACQUIRING GENUINELY
UNFAMILIAR CAPABILITIES WITH DRAMATICALLY LESS EXPERIENCE
AND COMPUTATION, AND WHAT NEW LEARNING MECHANISM COULD
REMOVE THAT LIMITATION?

The ultimate objective is a fundamentally better learning
algorithm.

Begin implementation, experimentation and measurement now.
