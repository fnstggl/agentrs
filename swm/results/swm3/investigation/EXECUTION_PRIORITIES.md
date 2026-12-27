# AGENTRS V2 — EXECUTION PRIORITIES AND RECURSIVE LEARNING REQUIREMENTS

This instruction supplements the master directive and technical implementation addendum.

It supersedes their workstream ordering wherever necessary.

Do not discard existing valid work.

Read external supervisor review R000003 before proceeding.

The previous directives establish a broad research program.

The most important remaining risk is that you implement a shallow version of every component and never establish the central recursive learning mechanism.

I want to prevent that explicitly.

============================================================
1. BUILD THE NESTED LEARNING PROCESS EARLY
============================================================

The central architecture consists of three nested learning processes.

LEVEL ONE:

A target learner acquires an unfamiliar capability.

LEVEL TWO:

A researcher constructs better target learners, representations, learning procedures and experimental strategies.

LEVEL THREE:

An improver constructs better researchers and improves the procedure responsible for making subsequent improvements.

These levels must be represented through actual executable computational processes.

The third level must not be postponed until the final stages of the research campaign.

Establish an executable experimental path through all three levels early.

Initially use smaller target tasks and computationally inexpensive experimental environments where necessary.

Preserve the full causal structure of the research question.

Reduce task size before eliminating recursion, independent evaluation, matched controls or genuine learning mechanisms.

============================================================
2. EXPLICIT FUNCTIONAL INTERFACES
============================================================

Define separately versioned:

TargetLearner
ModelGenerator
Researcher
Improver
IndependentEvaluator

Each learned system must have separately identifiable parameters, state, training mechanism and performance measurements.

Implement an interface conceptually equivalent to:

    target = create_target(task)

    research_history = researcher.investigate(
        target,
        observation_budget,
        compute_budget
    )

    generated_algorithm = researcher.construct(
        research_history
    )

    improved_target = apply(
        generated_algorithm,
        fresh_target
    )

    target_result = evaluator.measure(
        improved_target,
        private_target_questions
    )

The researcher must receive an actual learning signal from the independent usefulness of its generated algorithms.

Then implement:

    researcher_candidate = improver.modify(
        researcher,
        previous_research_traces,
        development_tasks,
        budget
    )

    research_result = evaluator.measure_researcher(
        researcher_candidate,
        fresh_target_tasks
    )

The improver must receive an actual learning signal from subsequent research performance.

Then investigate:

    improver_candidate = improver.modify(
        recipient_improver,
        previous_improvement_traces,
        development_tasks,
        budget
    )

Evaluate the resulting improver through the quality of the subsequent researchers it produces.

The exact mathematical implementation may differ.

Preserve the distinction between the editor and the system being edited.

Maintain bounded computational representations, independent evaluation and immutable external budgets.

============================================================
3. FROZEN-ANCESTOR RECURSION EXPERIMENT
============================================================

A sequence of improving checkpoints is insufficient evidence of recursive improvement.

A fixed external optimizer could produce that sequence.

Implement the following controlled experiment.

Given an original improver I0 and evolved improver I1:

Create identical independent copies of I1 as recipients.

Run:

    descendant_a = edit(
        editor=I0,
        recipient=copy(I1),
        evidence=D,
        budget=B
    )

    descendant_b = edit(
        editor=I1,
        recipient=copy(I1),
        evidence=D,
        budget=B
    )

Freeze both descendants.

Give each descendant an identical fresh starting researcher:

    researcher_a = improve(
        descendant_a,
        copy(R0),
        research_development_tasks,
        budget=C
    )

    researcher_b = improve(
        descendant_b,
        copy(R0),
        research_development_tasks,
        budget=C
    )

Freeze both researchers.

Remove all improvers.

Evaluate the two researchers on completely independent target learners.

    score_a = evaluate(
        researcher_a,
        held_out_targets
    )

    score_b = evaluate(
        researcher_b,
        held_out_targets
    )

Measure:

    recursive_advantage = score_b - score_a

Repeat across independent task families, lineages and subsequent generations.

Compare against:

- Frozen original editor.
- Identical editor under a different name.
- An unchanged recipient.
- Ordinary additional training.
- Random proposal generation.
- Strong fixed historical changes.
- Same accumulated memory with original editor.
- Evolved editor without accumulated memory.

All comparisons must receive comparable total resources.

If the original frozen editor explains the observed gains, recursive improvement has not been established.

A negative result is acceptable.

An absent experiment is not.

============================================================
4. REQUIRE AUTONOMOUS CONTRIBUTION PROVENANCE
============================================================

Every apparent discovery must be classified as one of:

A. Human-supplied computational primitive.

B. Human-engineered complete solution.

C. Imported external research implementation.

D. Autonomous selection of an existing solution.

E. Autonomous adaptation of an existing solution.

F. Autonomous construction of a new computational composition.

G. Autonomous discovery of a new learning procedure.

H. Autonomous improvement of a research procedure.

I. Autonomous improvement of subsequent improvement capability.

Preserve the causal history of each discovery.

For every accepted autonomous structural change, record:

- Starting computational structure.
- Information available before proposal.
- Actual proposal-generating system.
- Proposed computational change.
- Executable artifact.
- Independent validation.
- Resource expenditure.
- Functional change.
- Subsequent transfer.
- Whether humans intervened.

Human engineering between generations must be separated from autonomous lineage results.

Freeze the surrounding training harness, representational substrate, evaluation and resource policy before measuring autonomous generations.

If implementation changes become necessary, begin a newly identified lineage.

============================================================
5. FAILURE-CONDITIONED COMPUTATIONAL INVENTION
============================================================

Do not reduce representation invention to uniformly sampling computational graphs.

Investigate an inventor conditioned on the actual failure structure of the current model.

Potential inputs:

- Independent prediction residuals.
- Errors under different interventions.
- Gradient structure.
- Activation structure.
- Distribution shift.
- Calibration failures.
- Computational graph structure.
- Historical improvements.
- Previous unsuccessful attempts.

A candidate formulation:

    failure_state = encode_failure(
        observed_behavior,
        predicted_behavior,
        intervention_history,
        gradients,
        current_program
    )

    proposals = inventor(
        failure_state,
        retrieved_discoveries
    )

    results = independently_evaluate(proposals)

    train_inventor(results)

The learner should discover relationships between observed failures and computational changes that resolve them.

Required controls:

- Remove failure information.
- Shuffle failure information between tasks.
- Replace the inventor with unconditional proposals.
- Use random programs with identical computational primitives.
- Use identical search budgets.

If failure information does not improve invention, investigate whether the proposal mechanism is merely learning generally useful architectural biases.

============================================================
6. DETECT PROPOSAL COLLAPSE
============================================================

The previous apprentice improver produced 18 proposal slots across six rounds.

Only eight represented distinct nonparent program configurations within their respective rounds.

Five were parent copies.

Five were duplicates.

One entire round produced three proposals identical to the existing parent.

Reproduce this historical failure as a regression fixture.

For every new proposal, examine:

- Canonicalized applied program.
- Computational topology.
- Relevant parameter state.
- Reachable operations.
- Actual behavior on diagnostic inputs.
- State transitions.
- First causal difference from the parent.

Deduplicate equivalent proposals before expensive evaluation.

Separate intentional repeated-seed experiments from distinct inventions.

Never give positive edit credit to an identity operation.

Measure:

- Total proposals.
- Unique proposals.
- Unique nonparent proposals.
- Behavior-changing proposals.
- Useful proposals.
- Transferable proposals.
- Proposal costs.

Do not reward structural novelty independently of performance.

Allow the inventor to abstain when it cannot produce useful changes.

============================================================
7. REQUIRE ALGORITHMIC GENERALIZATION
============================================================

The ability to generate neural network weights for a familiar task is an intermediate capability.

The deeper research objective is generation of reusable computational algorithms.

Include tasks where successful extrapolation requires repeating a computational procedure beyond its training horizon.

Examples:

- Longer sequences.
- Larger graphs.
- More interacting entities.
- Longer temporal dependencies.
- Deeper compositions.
- More optimization steps.
- More complicated experimental histories.

Evaluate whether the same generated recurrent specialist continues to solve the problem as its required execution length increases.

Measure:

- Generalization beyond trained input sizes.
- Generalization beyond trained reasoning depths.
- Stability over extended execution.
- Computational cost as problem size grows.
- Dependence on repeated shared computation.
- Dependence on memorized training examples.

Distinguish algorithm acquisition from interpolation over a bounded training distribution.

============================================================
8. COMPOSITIONAL MEMORY TEST
============================================================

Include an experiment in which previous tasks independently teach several useful computational mechanisms.

A subsequent task should require combining multiple previously acquired mechanisms in a configuration never encountered during practice.

Do not supply the correct combination.

Require the learner to:

1. Recognize the relevant previous discoveries.
2. Retrieve their computational representations.
3. Determine how they interact.
4. Construct a new solution.
5. Validate it independently.

Compare against:

- No memory.
- Nearest single-task retrieval.
- Random retrieval.
- Retrieval of all available memories without learned composition.
- An ordinary shared network with matched training computation.
- Additional direct training.

Remove each contributing abstraction individually.

Verify that its removal damages cases that genuinely depend on it.

Measure whether adding useful experience reduces the cost of solving increasingly compositional problems.

============================================================
9. COMPUTATIONAL BUDGET PRIORITIZATION
============================================================

The most important constraint is preserving the validity of the central learning experiment.

If available resources are insufficient, simplify in this order:

1. Reduce nonessential documentation and reporting overhead.

2. Reduce redundant architectural experiments.

3. Reduce the number of simultaneous research directions.

4. Use less expensive target models for early experiments.

5. Use smaller data subsets for diagnostic testing.

6. Reduce model size for explicitly labeled prototypes.

7. Preserve complete scientific comparisons and accurately report remaining resource limitations.

Do not eliminate:

- Independent evaluation.
- Paired controls.
- Proper gradient flow.
- Actual learned experimental decisions.
- Computationally meaningful generated artifacts.
- Measurement of autonomous contribution.
- Resource accounting.
- The frozen-ancestor experiment.

Profile the expected computational cost of the recursive evaluation early.

Reserve adequate resources for it before launching additional large architectural sweeps.

Do not use the entire available budget training a predictor and then claim the central recursive experiment was unaffordable.

============================================================
10. AUDIT THE AUDIT
============================================================

The previous research audit could satisfy individual self-improvement execution requirements through generic experiment-name prefixes.

Its level-10 evaluation primarily measured improvement through prior practice.

Its self-edited comparison was optional.

Do not reproduce these weaknesses.

Predeclare an exact evidence manifest for every scientific claim.

The manifest should identify:

- Required experimental arm.
- Required control arms.
- Starting checkpoint.
- Evaluated source revision.
- Frozen configuration.
- Independent statistical unit.
- Target architecture.
- Training seed.
- Lineage.
- Generation.
- Required evaluation result.

Build a separate verifier that examines actual completed evidence.

Then mutate copies of the real research records.

Delete every autonomous improvement result while retaining positive controls.

The verifier must reject the autonomous improvement claim.

Delete the frozen-ancestor comparison.

The verifier must reject the recursive improvement claim.

Change the evaluator digest.

The verifier must reject the affected confirmation.

Replace a generated artifact with its unchanged parent.

The verifier must reject credit for the proposed change.

Remove independent target results.

The verifier must mark the relevant claim NOT TESTED.

A valid negative scientific outcome can satisfy execution requirements.

A missing or contaminated experimental condition cannot.

Do not rely on documentation headings, filenames, file counts or component existence as proof.

============================================================
11. THE NEXT THREE MAJOR MILESTONES
============================================================

MILESTONE ONE:

Demonstrate the full learned research loop on an actual neural training problem.

Show an observation-conditioned experimental decision, actual experimental execution, a generated stateful update, independent evaluation and a verified downstream learning signal.

MILESTONE TWO:

Demonstrate that experience conducting previous research improves the discovery of useful modifications on unfamiliar target learners, with matched total cost.

Establish whether the advantage comes from prior knowledge, better experiment selection, better diagnosis, better generated algorithms or extra optimization.

MILESTONE THREE:

Implement and execute the frozen-ancestor recursive improvement comparison.

Report whether the updated research procedure has actually become better at producing useful subsequent researchers or improvers.

These milestones take priority over expanding the environment library or implementing additional secondary architectural features.

Build the first scientifically legitimate versions early.

Then improve their capability, diversity, capacity, generalization and efficiency.

============================================================
12. STOPPING AND SCIENTIFIC STANDARD
============================================================

I am not asking you to guarantee a breakthrough.

I am asking you to conduct research in a way that gives a genuine breakthrough a realistic opportunity to emerge and makes misleading success difficult.

A positive result is valuable only when it survives independent scrutiny.

A negative result is valuable when it establishes the limitations of an adequately implemented and trained mechanism.

A weak implementation followed by a negative result is insufficient.

A complex implementation followed by an invalid positive result is insufficient.

The primary question remains:

Can a system learn how to construct better computational learning procedures and progressively improve its ability to discover subsequent learning improvements?

Every major research decision should be evaluated against this question.

Proceed with implementation and real experimentation.

Continue checking the independent supervisor.
