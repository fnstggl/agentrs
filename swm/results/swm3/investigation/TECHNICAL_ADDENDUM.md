<!-- Given by the project owner on 2026-12-27. Copied word for word from the session; do not edit. -->
# AGENTRS V2 — TECHNICAL IMPLEMENTATION ADDENDUM

This supplements the complete master research directive.

The master directive establishes the research objectives, architecture, experimental environments and scientific requirements.

This addendum establishes more concrete requirements for the actual mathematical learning mechanisms.

Read the existing directive and all external supervisor reviews, including R000001 and R000002.

Do not restart work already completed correctly.

Integrate these requirements into the implementation.

============================================================
1. THE FUNDAMENTAL LEARNING PROBLEM
============================================================

The most important distinction in this research is between implementing a computational capability and implementing a mechanism through which that capability can actually be learned.

For every major learned component, explicitly specify:

1. Its trainable parameters.
2. Its inputs.
3. Its internal computational state.
4. Its outputs.
5. Its learning objective.
6. Its source of supervision.
7. Its credit assignment mechanism.
8. Its optimization procedure.
9. The distribution of training tasks.
10. The independent behavioral evaluation.
11. The causal intervention demonstrating that it contributes.
12. The computational and sample cost of acquiring the capability.

Before declaring a component implemented, provide the actual mathematical relationship between its parameters and the outcome it is intended to improve.

A module that executes successfully but receives no useful learning signal is an incomplete implementation.

A neural network that produces outputs without demonstrated dependence on training is an incomplete implementation.

A research mechanism that only improves because the human engineer supplies better solutions is not an autonomous discovery mechanism.

============================================================
2. ESTABLISH AN EXPLICIT META-LEARNING OBJECTIVE
============================================================

Let:

phi = parameters of the general investigator.

theta = parameters of a generated specialist.

psi = parameters of the experimental policy.

omega = parameters of the persistent memory mechanism.

eta = parameters of the generated learning procedure.

h_t = accumulated experimental history.

D_support = observations available for learning.

D_query = independent observations used to measure acquired capability.

The general objective is to learn how to generate a specialist and a learning process that minimize independent future error under a resource budget.

An initial mathematical formulation is:

    theta_0 = G_phi(h_0)

    eta = U_phi(h_0)

    theta_{t+1} = Update_eta(
        theta_t,
        D_support_t,
        state_t
    )

    L_meta = L_query(theta_T, D_query)

The investigator should receive a learning signal based on the actual usefulness of the generated model and learning procedure.

Where differentiable, optimize:

    gradient_phi L_meta

through the generated parameters and subsequent inner computations.

Where the process contains discrete decisions or nondifferentiable environments, implement an explicit alternative credit assignment mechanism.

Potential alternatives include:

- Policy gradients.
- Learned action-value functions.
- Evolution strategies.
- Differentiable relaxations.
- Supervised learning from counterfactual branch evaluations.
- Learned proposal distributions.
- Hybrid gradient and search procedures.

Do not silently detach parameters or substitute heuristic rewards without examining the effect on the intended objective.

Maintain separate measured efficiency outcomes in addition to any scalarized training objective.

============================================================
3. IMPLEMENT A CORRECT DIFFERENTIABLE INNER LOOP
============================================================

The current engine_train.py implementation performs updates inside no_grad and detaches parameters.

This is suitable for black-box execution but cannot directly serve as the differentiable reference implementation for our learned optimizer experiments.

Build a separate functional meta-learning implementation.

Use functional model execution, explicit parameter dictionaries, explicit optimizer state and out-of-place updates.

A minimal reference calculation should resemble:

    params = generator(history)

    state = initialize_optimizer_state(params)

    for batch in support_batches:

        prediction = functional_call(
            child,
            params,
            (batch.x,)
        )

        loss = criterion(
            prediction,
            batch.y
        )

        grads = torch.autograd.grad(
            loss,
            tuple(params.values()),
            create_graph=True
        )

        params, state = learned_update(
            params,
            grads,
            state,
            history
        )

    query_prediction = functional_call(
        child,
        params,
        (query.x,)
    )

    meta_loss = criterion(
        query_prediction,
        query.y
    )

    meta_optimizer.zero_grad()

    meta_loss.backward()

    meta_optimizer.step()

Ensure computational dependencies actually survive through every intended operation.

Investigate truncated differentiation, checkpointing, first-order approximations and implicit gradients where necessary for scalability.

First establish the correctness of the full differentiable implementation.

Do not assume the approximation is acceptable until compared with a small exact reference.

Required validation:

For the scalar system:

    w0 = 0

    w_next = w - a * (w - 1)

Execute three updates.

Define:

    L = (w3 - 1)^2 / 2

At a = 0.5:

    L = 0.0078125

    dL/da = -0.09375

Verify the analytical derivative, autodiff derivative and numerical central difference agree.

Deliberately detach a and confirm the gradient test fails.

Then perform the equivalent directional derivative test using an actual small generated neural network.

Demonstrate that the independent query loss produces a measurable gradient in the generator and learned update parameters without introducing auxiliary losses.

============================================================
4. IMPLEMENT REAL RECURRENT REASONING
============================================================

The recurrent reasoning architecture must possess a meaningful internal computational state.

Investigate a hierarchical transformer with:

- Immutable evidence tokens.
- Mutable working-memory tokens.
- Persistent high-level reasoning tokens.
- Iterative low-level computation tokens.
- Multiple hypothesis representations.
- Retrieved memory tokens.
- Experimental decision representations.

For an example medium configuration:

    B = batch size
    D = 512 latent dimensions
    E = variable evidence tokens
    W = 128 working-memory slots
    H = 16 hypothesis slots

Candidate tensor shapes:

    evidence: [B, E, D]

    workspace: [B, W, D]

    hypotheses: [B, H, D]

    retrieved_memory: [B, K, D]

    action_candidates: [B, A, D]

The implementation should permit reasoning over a variable number of observations, entities, experiments and hypotheses.

Investigate shared attention blocks with:

- Pre-normalization.
- Residual connections.
- Gated recurrent updates.
- Cross-attention to immutable evidence.
- Attention among hypotheses.
- Attention to retrieved discoveries.
- Explicit masking of unavailable information.

A candidate update is:

    context = concatenate(
        evidence,
        retrieved_memory,
        hypotheses
    )

    delta = recurrent_block(
        state,
        context
    )

    gate = sigmoid(
        gate_network(state, delta)
    )

    next_state = normalize(
        state + gate * delta
    )

Investigate alternative updates based on actual upstream HRM-Text and Recurloop code.

Do not automatically assume the illustrative update is optimal.

------------------------------------------------------------
4.1 Training the reasoning process
------------------------------------------------------------

Train the architecture across different numbers of reasoning iterations.

Measure quality at intermediate iterations.

Investigate:

- Loss only at the final iteration.
- Weighted intermediate supervision.
- Randomized recurrent depth.
- Adaptive stopping.
- Progressive depth training.
- Hierarchical recurrence.
- Truncated and complete backpropagation.

Avoid demanding that every intermediate state already produce the final answer when that would discourage useful intermediate computations.

Evaluate whether early states encode qualitatively different information than later states.

Test situations where a correct solution requires multiple sequential operations.

Compare against a single-pass network receiving the same total training computation.

Required behavioral checks:

1. Removing later iterations changes performance on sufficiently difficult tasks.

2. Additional iterations preferentially benefit tasks requiring more computation.

3. Easy tasks can terminate without unnecessary computation.

4. The network remains numerically stable over extended recurrent execution.

5. A model initialized with random weights cannot produce equivalent performance.

6. The recurrent state causally influences actual scientific decisions.

Measure accuracy, resource consumption and marginal expected benefit of each additional iteration.

============================================================
5. TRAIN DISTINCT COMPETING HYPOTHESES
============================================================

Do not implement hypotheses as arbitrary identical copies of the same neural representation.

Each hypothesis should parameterize a potentially distinct predictive explanation.

For example:

    z_i = hypothesis_state[i]

    child_i = hypothesis_generator(z_i)

    prediction_i = child_i(intervention)

    probability_i = hypothesis_weight(z_i)

Investigate training using mixture likelihood:

    p(y|x,h) =
        sum_i p_i(h) * p_i(y|x,h)

    L = -log p(y|x,h)

Investigate alternatives including amortized posterior inference and particle-based representations.

Monitor:

- Pairwise predictive divergence.
- Effective number of active hypotheses.
- Collapse into a single explanation.
- Unnecessary diversity.
- Calibration.
- Recovery after contradictory observations.

Do not reward arbitrary disagreement disconnected from predictive quality.

Create observationally ambiguous environments where several explanations make identical initial predictions.

Provide interventions under which those explanations diverge.

Test whether the learner can choose the intervention that resolves the uncertainty.

Require evidence that the hypothesis system improves downstream experimental success.

============================================================
6. IMPLEMENT THE ACTUAL EXPERIMENTAL CREDIT ASSIGNMENT
============================================================

The previous directive used a placeholder:

    train_policy_from_branch_results()

This function is one of the most important research components.

Do not leave its underlying algorithm vague.

Implement a concrete initial approach.

At experimental history h:

1. Generate feasible candidate interventions.
2. Preserve an identical snapshot of the current learner and environment.
3. Execute each candidate intervention independently.
4. Continue each branch for multiple subsequent decisions using a frozen version of the current experimental policy.
5. Evaluate the resulting specialist on independent inner queries.
6. Account for the resources consumed.
7. Record the resulting terminal return.

For example:

    R_i =
        - terminal_query_loss_i
        - compute_penalty_i
        - observation_penalty_i

Where feasible compare at an identical remaining resource budget.

Use a learned action-value function:

    Q_psi(h, action_i)

Train it against measured terminal returns.

For example:

    critic_loss = huber(
        predicted_returns,
        measured_returns.detach()
    )

Construct paired advantages relative to a common continuation.

    A_i = R_i - R_baseline

An initial policy objective can use:

    target_distribution = softmax(
        stop_gradient(A) / temperature
    )

    actor_loss = cross_entropy(
        policy_logits,
        target_distribution
    )

Investigate alternative credit assignment algorithms after implementing a reliable reference.

Measure whether training improves held-out action ranking.

Record:

- Predicted values.
- Measured branch returns.
- Rank correlation.
- Ranking regret.
- Experimental cost.
- Policy entropy.
- Achieved downstream learning efficiency.

Refresh branch labels after substantial changes to the investigator.

Train on increasingly on-policy histories.

Do not accidentally expose future branch outcomes to the deployed policy.

------------------------------------------------------------
6.1 Mandatory delayed-credit experiment
------------------------------------------------------------

Construct paired tasks with identical immediate action values.

An observable clue should determine which of two initial actions enables a later valuable experiment.

The optimal first action must reverse between paired tasks.

The budget must prevent performing both complete investigative paths.

Randomize action order and superficial features.

Evaluate:

- Fixed policy.
- Random policy.
- Immediate-reward policy.
- Multistep learned policy.
- Privileged multistep planner.

Repeat after:

- Removing the informative clue.
- Shuffling branch returns.
- Truncating the experimental horizon.
- Randomizing learned policy parameters.

The advantage should disappear under relevant negative controls.

Repeat a corresponding credit assignment comparison on actual neural network research tasks.

Passing the synthetic diagnostic alone is insufficient.

============================================================
7. LEARN THE VALUE OF INTERNAL COMPUTATION
============================================================

At each decision, the learner should be capable of estimating the relative value of:

- Another reasoning iteration.
- Another external experiment.
- Retrieving memory.
- Constructing a new explanatory model.
- Revising a previous hypothesis.
- Submitting its current solution.

Create training examples by branching from identical internal states.

Compare outcomes after:

    additional_internal_computation

versus:

    additional_external_observation

versus:

    immediate_commitment

Measure all alternatives under controlled resource budgets.

Train a resource-allocation policy using actual future task performance.

Create situations where:

- Internal computation is sufficient.
- External information is mathematically necessary.
- Retrieval immediately resolves the problem.
- Additional reasoning causes unproductive drift.
- The existing representation is fundamentally insufficient.

A competent system should adapt its behavior to these situations.

Do not implement an arbitrary fixed rule that always reasons a specified number of times before every experiment.

============================================================
8. GENERATE COMPUTATIONAL PROGRAMS AND SPECIALISTS
============================================================

The model generator must eventually be capable of generating more than parameters within a finished human-designed architecture.

Investigate three forms of generation.

A. Dense weight generation.

B. Factorized weight generation.

C. Computational structure generation.

For factorized generation, investigate:

    W_layer =
        W_shared + A(context) @ B(context)

where the generated representation is evaluated against an equivalent independently trained network.

Measure whether the shared component is responsible for most performance.

Ensure exported children include everything required for independent operation.

For structural generation, construct a bounded typed graph representation.

Each generated node may specify:

- Operator type.
- Input references.
- Output dimensions.
- Trainable tensor parameters.
- Shared parameter references.
- Optional recurrent state.
- Execution schedule.

A candidate graph generator can autoregressively emit valid structural decisions using grammar-constrained decoding.

Investigate differentiable relaxations and discrete search.

Train the proposal distribution using the actual independent performance of generated programs.

Do not give generated programs access to:

- Independent evaluation data.
- The experimental harness.
- Resource accounting.
- Arbitrary system commands.
- External network access.

Compare against:

- Random graph generation.
- Conventional fixed networks.
- Larger fixed networks.
- Matched parameter count.
- Matched inference computation.
- Matched search time.

Measure whether generated structures generalize.

Perform structure removal, connection shuffling, parameter swapping and cross-task reuse experiments.

Distinguish autonomous structure generation from human-engineered search over completed algorithms.

============================================================
9. TRAIN PERSISTENT MEMORY THROUGH FUTURE UTILITY
============================================================

Represent memory entries as reusable discoveries.

Possible entry components:

    retrieval_key
    learned_representation
    executable_module
    validation_evidence
    reliability_estimate
    applicability_context
    storage_cost

Investigate learned memory retrieval and writing.

For training tasks A and B:

1. Learn from A.
2. Generate a candidate memory m.
3. Evaluate B with access to m.
4. Evaluate B without access to m.
5. Evaluate B with an unrelated memory.
6. Compare matched outcomes.
7. Train the writing and retrieval mechanisms using the measured future utility.

An illustrative target:

    U(m) =
        loss_without_memory
        - loss_with_memory
        - retrieval_cost
        - storage_cost

Where a candidate memory is useful only on some subsequent tasks, learn the context in which retrieval is appropriate.

Test actual transfer across:

- New numerical parameters.
- New combinations.
- New mathematical mechanisms.
- Different representations.
- Different computational environments.

Prevent retrieving the correct answer through task identity.

Investigate whether multiple previously learned discoveries can be composed to solve a task never encountered in training.

That compositional transfer experiment is particularly important.

============================================================
10. ESTABLISH A REAL RECURSIVE TRAINING SIGNAL
============================================================

Distinguish:

- Improving a target learner.
- Improving the researcher.
- Improving the procedure that changes the researcher.

Define:

    R_prime = I(R, development_tasks, budget)

Freeze R_prime.

Evaluate it on new target learners:

    score = evaluate_researcher(
        R_prime,
        independent_target_learners,
        fixed_budget
    )

Use the improvement in future research performance as the objective for evaluating proposed changes to I.

To compare improvers I0 and I1:

    R0 = identical_starting_researcher()

    R_a = I0(R0, development_tasks, budget)

    R_b = I1(R0, development_tasks, budget)

Freeze R_a and R_b.

Remove the improvers.

Measure how effectively the two resulting researchers improve new identical target learners.

The comparison should use targets excluded from the development process.

Reset accumulated memory initially.

Repeat with memory restored.

Repeat across independent lineages and architecture families.

Then conduct the stronger experiment:

Can a later improver generate a better subsequent improver?

Track whether improvement comes from:

- Better candidate proposals.
- Better hypothesis selection.
- Better experiment allocation.
- Better representation construction.
- Better verification.
- Better credit assignment.
- Additional accumulated knowledge.
- Additional optimization.
- Additional computation.

Do not assume a positive first-generation improvement establishes recursion.

For every accepted modification:

1. Identify the changed computation.
2. Identify the first affected behavior.
3. Demonstrate its effect on subsequent research.
4. Measure independent downstream improvement.
5. Remove the modification and repeat.
6. Charge total discovery and validation cost.

No change in reachable behavior means no credited improvement.

============================================================
11. TRAINING ADEQUACY AND SCALE
============================================================

Do not arbitrarily default to the smallest feasible model.

Use a staged research approach.

First validate mathematical correctness on small systems.

Then investigate actual learning behavior at multiple capacities.

For each important mechanism, maintain:

- Training curves.
- Validation curves.
- Generalization curves.
- Learning-rate comparisons.
- Gradient statistics.
- Capacity comparisons.
- Training length comparisons.
- Effective compute comparisons.

Estimate the current binding limitation.

If training performance and validation performance are both poor, investigate representation expressiveness and optimization.

If training improves but validation deteriorates, investigate overfitting and insufficient diversity.

If both improve with additional compute, investigate whether training remains incomplete.

If a larger architecture cannot be trained adequately on authorized resources, preserve its complete configuration and report the actual computational requirement.

Do not make unsupported claims about scaling.

The purpose is to discover where additional computational capacity becomes scientifically valuable and where it is wasted.

============================================================
12. THE FIRST REQUIRED IMPLEMENTATION MILESTONE
============================================================

Before building extensive infrastructure, demonstrate the following complete learned system:

A. A genuine neural training problem.

B. A recurrent transformer investigator receiving actual training observations.

C. A working learned decision mechanism.

D. Multiple independent experimental branches.

E. At least one branch whose eventual usefulness depends on subsequent conditional decisions.

F. A generated stateful learning update or specialist model.

G. A differentiable or independently validated alternative meta-learning signal.

H. Evaluation on fresh data from fresh initialization.

I. A strong conventional baseline.

J. Measured total computational cost.

K. A negative control that breaks the learned mechanism.

L. An independent implementation verification.

Publish this first complete experiment even if its result is negative.

The first priority is establishing that the entire intended computational learning process really works.

Subsequently investigate how to make it substantially more capable.

Do not spend the first research campaign constructing thirty disconnected modules.

Do not stop after the first functioning prototype.

============================================================
13. REQUIRED SUPERVISOR EVIDENCE
============================================================

For every substantial learning mechanism, publish a compact evidence record containing:

- Source commit.
- Executed model class.
- Actual enabled configuration.
- Trainable parameter count.
- Parameter count by component.
- Training examples and task families.
- Optimization objective.
- Gradient or alternative learning signal.
- Computation budget.
- Training progress.
- Generalization result.
- Strongest matched baseline.
- Causal ablation result.
- Negative control result.
- Remaining uncertainty.
- Next discriminating experiment.

Read all supervisor reviews.

Specifically address R000001 and R000002.

The external supervisor will inspect the actual implementation.

Do not respond to a technical criticism merely by improving documentation.

Demonstrate the correction through code execution and independently interpretable evidence.

============================================================
14. RESEARCH PRINCIPLE
============================================================

The central research contribution must be the discovery of a more effective learning process.

Writing a neural network is insufficient.

Implementing a recurrent architecture is insufficient.

Generating another neural network is insufficient.

Implementing an experimental environment is insufficient.

Demonstrating a single successful improvement is insufficient.

We are investigating whether multiple learning mechanisms can combine to produce a system that acquires progressively more difficult capabilities with progressively greater efficiency.

Think independently about the strongest possible implementation.

Use relevant existing research code.

Challenge assumptions.

Investigate multiple competing mechanisms.

Prioritize empirical information gain.

Preserve negative findings.

Never manufacture scientific certainty.

Continue implementation and experimentation now.
