<!-- Given by the project owner on 2026-12-25. Copied word for word; do not edit. RESEARCH_DIRECTIVE.md overrides its execution priorities. -->
# DISCOVERING A FUNDAMENTALLY MORE EFFICIENT LEARNING ALGORITHM

## 0. Read this entire instruction before proceeding

Work in fnstggl/agentrs.

I want to substantially expand the ambition and technical implementation of our existing SWM, CAM, Crucible, OpenWorld and efficient-learning research program.

This is an implementation, experimentation and scientific discovery assignment.

I do not want another exclusively theoretical research plan.

Read the previous research, understand the existing implementations, identify what actually worked and failed, develop new algorithms, implement them, execute experiments, analyze the results, investigate failures and iterate.

This instruction is self-contained and supersedes the earlier world-discovery instructions for new experiments.

Preserve existing experiments, preregistrations, results and historical claims.

You have considerable freedom to depart from the specific architectures proposed below when you have a compelling technical reason. They are concrete starting architectures and an implementation backbone. They are not intended to constrain the ultimate solution space.

The central objectives, experimental integrity and requirement to investigate all three levels of learning are mandatory.

Think from first principles throughout this process.

Challenge my assumptions, your previous assumptions and the assumptions embedded in the existing implementations.

Do not assume the Transformer, conventional gradient descent, reinforcement learning, symbolic program search, Bayesian inference, external memory or any other existing paradigm must constitute the final solution.

We are attempting to discover a new learning algorithm.


============================================================
PART I. THE ACTUAL RESEARCH OBJECTIVE
============================================================

## 1. Ultimate research objective

Our long-term objective is to discover a fundamentally more efficient paradigm for developing artificial intelligence, potentially allowing frontier-level capabilities in AI research, scientific discovery and general reasoning with orders of magnitude less external training data and computation than conventional pretraining.

We are particularly interested in whether intelligence can be developed by training a system to acquire knowledge, discover mechanisms, invent representations, conduct experiments and improve its own learning processes.

The central scientific hypothesis is:

A system trained across sufficiently diverse unfamiliar environments can learn increasingly general algorithms for discovering how those environments work, making subsequent acquisition of genuinely unfamiliar capabilities progressively cheaper.

Furthermore, if those learning algorithms can be applied to the system's own computational processes, the system may become capable of improving the algorithms through which it learns and conducts research.

We want to investigate whether these improvements can compound.

The numerical ambitions are:

- 10x improvement in sample efficiency.
- 100x improvement in sample efficiency.
- Eventually 1,000x or greater improvements where possible.
- Corresponding reductions in total computational cost wherever achievable.

These are research ambitions requiring independent experimental verification.

Never manufacture an efficiency improvement through omitted costs, privileged information, weak baselines, selective reporting or artificially favorable environments.

A rigorous negative finding is valuable.

However, do not mistake the failure of a few implementations for the failure of an entire research hypothesis.


## 2. Three levels of learning must be built together

The system must contain three interacting learning loops from the first integrated implementation.

LEVEL 1: WORLD LEARNING

The learner encounters an unfamiliar environment with unknown underlying laws.

It must:

- Observe.
- Construct competing explanations.
- Predict consequences.
- Design experiments.
- Execute experiments.
- Identify prediction errors.
- Revise its understanding.
- Discover useful latent variables.
- Construct reusable representations.
- Generalize to unfamiliar interventions.
- Use its knowledge to solve new objectives.

LEVEL 2: META-LEARNING

Across many environments, the learner must improve the actual process through which it learns.

It should become increasingly capable of:

- Identifying which observations matter.
- Selecting informative experiments.
- Inferring mechanisms from limited observations.
- Distinguishing competing explanations.
- Detecting missing variables.
- Revising incorrect beliefs.
- Discovering abstractions.
- Transferring knowledge across domains.
- Deciding which prior knowledge to trust.
- Learning without catastrophically forgetting earlier capabilities.

There must be trainable mechanisms for both:

A. Choosing which information to acquire.

B. Determining how acquired information changes the learner's internal understanding.

Learning only a ranking function for the next experiment is insufficient.

LEVEL 3: RECURSIVE IMPROVEMENT

The learner must be able to investigate its own learning process, generate structural modifications to that process, experimentally evaluate candidate modifications, and determine whether incorporating those modifications makes subsequent learning more efficient.

The procedure that generates improvements must itself be capable of changing.

The system must have the opportunity to improve:

- Its world-model architecture.
- Its belief-update procedure.
- Its experimental-design algorithm.
- Its representation-learning mechanism.
- Its memory consolidation algorithm.
- Its training objective.
- Its optimization procedure.
- Its learning curriculum.
- Its hypothesis-generation procedure.
- Its procedure for discovering and evaluating further improvements.

The final item is particularly important.

We need to distinguish between a learner becoming more capable and a learner becoming more capable of producing better successors.

Build an experiment that can distinguish these outcomes.


## 3. What would constitute success?

Imagine a hypothetical result:

Previous environments    Experiments needed for a new environment

0                         1,000
100                         500
1,000                       100
10,000                       30
100,000                      10
1,000,000                     5

This would be interesting if it occurred on increasingly unfamiliar environments and survived proper cost accounting.

The strongest result would be evidence that the system becomes increasingly efficient at discovering mechanisms across fundamentally different domains.

For example:

- Learning unfamiliar gravitational laws improves its ability to discover unfamiliar electrical or transport mechanisms.
- Discovering hidden state in physical environments improves its ability to identify hidden state in optimization trajectories.
- Investigating physical systems improves its experimental design in actual neural network training.
- Investigating neural network training allows it to discover algorithms that improve its own acquisition of unfamiliar physical laws.
- Those improvements make it subsequently better at discovering further learning algorithms.

This entire feedback loop is the long-term objective.

Do not require that the initial CPU experiments demonstrate all these outcomes.

Require that the system and evaluation architecture make them experimentally testable.


============================================================
PART II. EXISTING RESEARCH AND REPOSITORY
============================================================

## 4. Review the current research state

Before implementation, inspect:

- Applicable AGENTS.md instructions.
- Current branch and working tree.
- Existing running experiments.
- Existing checkpoints and results.
- Current dependencies and available hardware.
- Any research changes newer than this prompt.

Read and understand the relevant sections of:

swm/results/swm3/efficiency/PLAN.md
swm/results/swm3/efficiency/PREREG.md
swm/results/swm3/efficiency/PROTOCOL.md

swm/results/swm3/phase8/P8_SUMMARY.md
swm/results/swm3/phase8/P8_LEDGER.md

swm/results/swm3/nextgen/NG_SUMMARY.md

swm/results/swm3/gml_cru/RESULTS.md
swm/results/swm3/cgw/RESULTS.md
swm/results/swm3/cgw/review/REVIEW.md

crucible/docs/OPENWORLD_REPORT.md
crucible/docs/OPENWORLD_ARCHITECTURE.md
crucible/docs/REPRODUCE_OPENWORLD.md

crucible/src/crucible/research/learner.py
crucible/src/crucible/research/protocols.py
crucible/src/crucible/research/accounting.py

crucible/src/crucible/research/learners/

swm/src/swm2/gml_cru/
swm/src/swm2/ng/
swm/src/swm2/sl/

Inspect relevant CAM and SWM implementations elsewhere in the repository.

Identify the closest existing mechanism for each part of the proposed system.

Reuse reliable infrastructure where appropriate.

Explicitly document which components are inherited, modified or newly developed.

Important lessons from previous research:

1. The previous meta_np learner trained across approximately 1,800 worlds did not reliably outperform its own untrained equivalent and became worse on held-out families.

Compare every major learned mechanism with its untrained equivalent.

2. GML-CRU used predetermined experimental interventions.

The learner should now have the ability to select its own experiments.

3. Synthetic worlds constructed in the learner's own rule language can produce misleading evidence of generalization.

Keep environment generation independent of the learner's internal representation.

4. The strongest simple memory rule frequently matched or exceeded learned memory rules.

Retain strong fixed baselines.

5. Better prediction did not necessarily produce better decisions.

Measure both separately.

6. The existing E2a protocol proposes a one-step ridge-regression experiment selector.

Retain it as a baseline. Develop substantially more expressive alternatives with multistep experimental reasoning.

7. The existing LCBench protocol is based on recorded training runs.

Use it as a useful secondary environment. Implement actual small neural network training experiments as a separate central environment.

8. Preserve the existing E0, E2a and E4 registrations and report their results under their original definitions.

They are complementary research tracks. Their outcomes must not gate the broader world-learning program.

9. Preserve all existing sealed families, reserved seeds and evaluation guards. Previously inspected evaluation families cannot be presented as newly untouched evidence.


## 5. Resource constraints

Begin immediately with:

- Local CPU computation.
- Existing available memory.
- Existing local storage.
- $0 additional spending.
- No paid API calls.
- No rented hardware.
- No pretrained language model inside the core discovery algorithm.

Do not assume that PyTorch is available.

Inspect the environment.

If PyTorch or JAX is already available, use it where appropriate.

If neither is present, implement the initial learner using NumPy, explicit backpropagation and population-based optimization.

The absence of a deep-learning framework is not a reason to avoid running real neural network training experiments.

Do not make an unnecessarily complicated dependency installation a prerequisite for progress.

Use small networks, vectorized environments, efficient numerical operations, reusable factorizations and resumable experiments.

Measure actual CPU throughput before determining the scale of the main experiments.

Preserve existing work and unrelated changes.

Do not push externally, spend money or rent hardware.

Keep generated raw data, large artifacts and checkpoints out of git.

Keep the evaluator, accounting system, resource boundaries, experimental holdouts and sandbox protections outside the editable learner.

Use the existing sandbox for executable proposals where supported. Otherwise implement candidate learning algorithms through a restricted typed mathematical program interpreter.

Do not weaken the existing isolation mechanisms.


============================================================
PART III. IMPLEMENTATION ARCHITECTURE
============================================================

## 6. Suggested project structure

Create an independent research area following the repository's conventions.

For example:

swm/src/swm2/discovery/
    interfaces.py
    state.py
    observations.py
    accounting.py
    registry.py

    worlds/
        particles.py
        transport.py
        coupled.py
        interventions.py
        generators.py
        validation.py
        crucible_adapter.py

    models/
        baseline.py
        recursive_least_squares.py
        symbolic.py
        relational.py
        recurrent.py
        ensemble.py
        latent_state.py

    learning/
        updater.py
        meta_train.py
        plasticity.py
        curriculum.py
        consolidation.py
        representation.py

    experiments/
        policies.py
        planner.py
        information_gain.py
        learned_selector.py
        counterfactual.py

    memory/
        episodic.py
        abstractions.py
        retrieval.py
        revision.py

    ml_lab/
        datasets.py
        networks.py
        optimizers.py
        diagnostics.py
        interventions.py
        training.py
        lcbench_adapter.py

    improvement/
        programs.py
        operators.py
        proposer.py
        learning_rules.py
        editor.py
        archive.py
        selection.py
        generations.py

    evaluation/
        acquisition.py
        transfer.py
        replay.py
        controls.py
        statistics.py
        recursive.py

swm/experiments/swm3/discovery/
    run.py
    configs/
    analyze.py
    reproduce.py

swm/results/swm3/discovery/
    PROTOCOL.md
    HYPOTHESES.md
    IMPLEMENTATION.md
    RESULTS.md
    NEGATIVE_RESULTS.md
    COSTS.md
    RESEARCH_LOG.md

swm/tests/swm2/discovery/

Adapt this organization to existing infrastructure.

Avoid unnecessary abstractions and duplicated code.

The point is to create separable components that can be experimentally replaced and compared.


## 7. Formal definition of the learner

Represent the persistent system as:

S = (L, I, M)

Where:

L = the learner that acquires knowledge about environments
I = the improver that modifies the learner and improvement procedure
M = persistent knowledge, abstractions and experimental experience

Represent the learner as:

L = (P, H, A, U, R, C)

Where:

P = predictive world model
H = hypothesis generator
A = experiment-selection policy
U = belief and parameter update mechanism
R = representation-learning mechanism
C = consolidation and memory-writing procedure

Represent the improver as:

I = (D, G, T, V, Q)

Where:

D = diagnosis of learning failures
G = generation of candidate modifications
T = experimental testing strategy
V = candidate valuation and selection
Q = learning from previous improvement attempts

Every component should support serialization, cloning, controlled replacement and ablation.

Maintain separate state timescales:

1. Temporary working state within an experiment.
2. Episode-specific knowledge about the current world.
3. Persistent experience across worlds.
4. Meta-learned parameters acquired across tasks.
5. The evolving executable learning procedure.

An episode reset must not accidentally erase persistent knowledge.

A frozen evaluation must not accidentally modify persistent knowledge.

Provide explicit modes for:

- No memory.
- Episodic memory only.
- Learned weights only.
- Abstraction library only.
- Learned weights plus abstractions.
- Full system.

Respect the original Crucible frozen-evaluation contract.

If frozen evaluation under that contract disables retrieval, implement separately named evaluation modes for persistent-library comparisons instead of modifying the meaning of the existing protocol.


## 8. Environment interface

The central environment interface should resemble:

class DiscoveryWorld:

    def reset(self, seed):
        ...

    def public_spec(self):
        ...

    def observe(self):
        ...

    def legal_actions(self):
        ...

    def step(self, action):
        ...

The experimenter should separately own:

class PrivateEvaluator:

    def fork_world(self, world):
        ...

    def hidden_probes(self, world):
        ...

    def score_predictions(self, predictions):
        ...

    def score_decisions(self, decision):
        ...

    def evaluate_mechanism(self, hypothesis):
        ...

The learner must not receive direct access to PrivateEvaluator or private world state.

Implement a controlled public interface, rather than relying on Python naming conventions for isolation.

The learner may receive:

- Observable state variables.
- Sensor measurements.
- Available interventions.
- Legal action ranges.
- Intervention costs.
- Measurement uncertainty.
- History of its own actions and observed outcomes.
- Current public objective.

The learner must never receive:

- Hidden mechanism identities.
- Generator seeds.
- Source equations.
- Private simulator states.
- Ground-truth dependency graphs.
- Reference policies.
- Hidden evaluation labels.
- Future measurements.
- Uncharged counterfactual outcomes.

During training only, a trusted experimental controller may create branches and generate supervision for the learner using separate training probes.

During evaluation, the learner must obtain information through permitted observations and interventions.

Every information-bearing interaction must be accounted for.


============================================================
PART IV. BUILD ROBUST SIMULATED PHYSICS UNIVERSES
============================================================

## 9. General principles

I specifically want substantially interesting simulated universes.

Do not limit this to fitting random polynomials, identifying a switch, guessing one of five predefined equations or varying a few numerical parameters.

Those are useful correctness tests.

The main environments must contain:

- Multiple interacting entities.
- Temporally extended consequences.
- Nonlinear dynamics.
- Hidden state.
- Partial observability.
- Conditional relationships.
- Interacting mechanisms.
- Delayed effects.
- Intervention opportunities.
- Mechanism changes.
- Multiple plausible explanations of early evidence.
- Novel compositions and structural variations.
- Unfamiliar objectives.

We want an environment in which developing a better scientific method is advantageous.

Build at least two genuinely different physics engines.

Develop multiple independently implemented mechanism families within each engine.

Use procedural generation to generate distributions over worlds.

Start with manageable CPU-scale versions, while preserving the underlying complexity.


## 10. Engine A: interacting particle universes

Implement a two-dimensional continuous-state physics simulator.

Suggested starting state:

position:          [N, 2]
velocity:          [N, 2]
mass:              [N]
observable types:  [N, d]
internal states:   [N, h]
latent charges:    [N, q]

Start with approximately 4 to 16 entities.

Use nondimensional quantities and controlled numerical scales.

Use float64 for reference simulations.

Let:

r_ij = x_j - x_i

A candidate family of pairwise laws is:

F_ij =
    k_ij
    * exp(-distance_ij / length_scale)
    * r_ij
    / (distance_ij**2 + epsilon**2)**(p/2)

The exponent, screening, signs, couplings and type interactions can vary by world.

Do not make every family a reparameterization of this equation.

Implement several qualitatively distinct mechanism classes.

### Family A1: conservative interactions

Examples:

- Attractive central forces.
- Repulsive central forces.
- Mixed attractive and repulsive distances.
- Screened forces.
- Multiple latent interaction types.
- Different force exponents.

### Family A2: velocity-dependent interactions

Examples:

- Damping.
- Nonlinear resistance.
- Velocity-alignment interactions.
- Forces perpendicular to motion.
- Relative-velocity-dependent attraction.

### Family A3: hidden-state interactions

Examples:

- Objects accumulate an invisible charge.
- Previous contacts change subsequent interactions.
- Objects retain short-term internal memory.
- A force depends on exposure accumulated over time.
- Objects leave behind an invisible decaying field.

Example internal-state equation:

z_i(t+dt) =
    exp(-dt/tau) * z_i(t)
    + (1-exp(-dt/tau)) * exposure_i(t)

The resulting force might depend on z_i and the current configuration.

The learner receives observable measurements, without access to z_i or its update equation.

### Family A4: conditional interactions

Examples:

- Two objects interact only when another object is nearby.
- A collision changes the future direction of attraction.
- A response appears only after accumulated energy crosses a threshold.
- An object switches between hidden regimes.
- An interaction depends on the relative arrangement of three objects.

### Family A5: spatially structured environments

Examples:

- Anisotropic forces.
- Location-dependent dynamics.
- Invisible regions affecting acceleration.
- Spatial boundary conditions.
- Properties that vary independently of object identity.

### Family A6: multi-entity interactions

Include mechanisms where no sum of ordinary independent pairwise effects is sufficient.

For example:

- Three-body interactions.
- Collective synchronization.
- Local density thresholds.
- Emergent grouping.
- Interactions mediated by intermediate entities.

### Numerical integration

Implement a suitable integrator for each class.

For example:

- Velocity Verlet for appropriate conservative systems.
- Semi-implicit Euler as a simple reference.
- RK4 or another independently implemented reference where appropriate.

Do not assume a symplectic integrator remains appropriate for every dissipative or state-dependent law.

Handle:

- Singularities.
- Excessive acceleration.
- Collision resolution.
- Boundary conditions.
- Stiff forces.
- Numerical instability.
- Hidden-state integration.

Validate trajectories against smaller timesteps.

Check energy conservation, momentum conservation or other invariants only in worlds whose actual laws imply those properties.

Avoid numerical artifacts becoming the easiest way to identify the mechanism family.

### Interventions

The learner should be able to:

- Apply a controlled impulse.
- Change an initial velocity.
- Place an object at a chosen location.
- Separate two objects.
- Introduce a new object.
- Remove an existing object.
- Isolate a subset of entities.
- Apply a time-dependent external influence.
- Change an allowed boundary condition.
- Observe for a chosen duration.
- Select a measurement location or sensor resolution.

Each intervention has an explicit cost.

Some worlds should permit resetting.

Other worlds should contain partially irreversible consequences.

Resetting or replaying an environment must be charged whenever it supplies new information.


## 11. A concrete hidden-state discovery example

Construct two worlds whose ordinary behavior initially appears extremely similar.

In World A, a force depends exclusively on the visible current state.

In World B, the force depends partly on a decaying hidden field generated by previous interactions.

Suppose the learner observes two objects attracting each other.

Competing explanations might include:

H1: Direct instantaneous attraction.

H2: Attraction caused by a hidden local field.

H3: A delayed effect of previous contact.

H4: A common external influence affecting both objects.

The learner should be able to propose experiments such as:

- Remove the attracting object.
- Reverse its trajectory.
- Move a fresh object into the same location.
- Repeat the experiment after different delays.
- Hold visible conditions approximately constant while changing previous history.

The learner should predict the consequences under its competing explanations before executing the experiment.

It should subsequently revise the explanations and use the learned mechanism to predict an intervention that was never previously executed.

The important outcome is whether the system discovers that additional hidden state or an alternative representation is needed.

Do not give it a hardcoded detector for the true mechanism.

### Deterministic unit test

Use a simplified scalar case to validate the implementation.

World A:

    response_t = u_t

World B:

    z_t = 0.5*z_previous + 0.5*u_t
    response_t = z_t

Initial z = 1.

Inputs:

    [1, 1, 1, 0, -1]

Expected World A outputs:

    [1, 1, 1, 0, -1]

Expected World B outputs:

    [1, 1, 1, 0.5, -0.25]

Verify that the first three observations cannot distinguish the worlds.

Verify that the subsequent intervention distinguishes them.

Use this case for correctness testing only.


## 12. Engine B: fields, transport and distributed systems

Implement a second environment using a different computational substrate.

Use a two-dimensional grid or graph representing quantities that propagate, accumulate, transform and dissipate.

Starting sizes might include:

- 8x8 grids.
- 16x16 grids.
- Irregular graphs containing 16 to 128 nodes.

Possible cell state:

q_i = observable quantity
b_i = hidden stored quantity
p_i = local permeability
h_i = history-dependent state
s_i = source or sink
a_i = externally controlled intervention

A simple reference transport law:

flux_ij = dt * k_ij * (q_i - q_j)

Storage:

capture_i = dt * c_i * q_i
release_i = dt * r_i * b_i

Update:

q_i_next =
    q_i
    - sum_j(flux_ij)
    - capture_i
    + release_i
    + external_source_i

b_i_next =
    b_i
    + capture_i
    - release_i

Implement fluxes using conservative updates where appropriate.

Use a read-only previous state and accumulate transfers before applying the update.

Select stable timesteps.

Do not rely on clipping negative quantities if that silently creates or destroys the conserved quantity.

### Numerical correctness check

Two nodes with:

    q = [1, 0]
    b = [0, 0]
    k = 0.5
    dt = 0.5

With no storage, the expected next state is:

    q = [0.75, 0.25]

With capture rate 0.1 and initial storage zero, the expected next state is:

    q = [0.70, 0.25]
    b = [0.05, 0]

The total remains 1.0.

Implement and test this before adding complexity.

### Family B1: linear transport

- Diffusion.
- Spatial propagation.
- Sources and sinks.
- Unknown connectivity.
- Heterogeneous conductance.

### Family B2: nonlinear transport

- Saturating flux.
- Nonlinear conductivity.
- Direction-dependent permeability.
- Threshold-dependent transmission.

### Family B3: hidden storage and delay

- Invisible reservoirs.
- Slow release mechanisms.
- Multiple characteristic timescales.
- Delayed responses.
- Depletion and replenishment.

### Family B4: hysteresis

The state of a pathway depends on previous exposure.

For example:

    if difference > open_threshold:
        gate = OPEN

    if difference < close_threshold:
        gate = CLOSED

The thresholds differ.

The current visible state alone may be insufficient to predict subsequent behavior.

### Family B5: coupled fields

Implement multiple interacting quantities.

Examples:

- One field changes the conductivity of another.
- A field is converted into a second quantity.
- Propagation depends on the accumulated history of another process.
- Local processes obey a hidden global conservation constraint.

### Family B6: topology changes

- Edges appear or disappear.
- Connectivity changes after a threshold.
- Paths become depleted or permanently altered.
- A structural modification changes the future behavior of the system.

### Interventions

The learner can:

- Inject a pulse.
- Block a connection.
- Open a connection.
- Modify an allowed local input.
- Change the duration of an input.
- Move a sensor.
- Observe the system at different times.
- Change boundary conditions.
- Measure selected regions.

Include measurement costs and limited observation budgets.


## 13. Engine C: coupled and independent environments

Once the first two engines work, add a family combining aspects of both.

Examples:

- Particles deposit a field that changes future particle dynamics.
- An object's accumulated internal state changes its interaction with a grid.
- Fields modify the forces between objects.
- Movement changes the network through which a quantity propagates.

Also use existing Crucible environments as a separate source of challenges.

Where possible, incorporate a third-party simulator or independently constructed computational system.

Do not generate every experimental world using the same expression grammar the learner searches.

A system that succeeds because its internal DSL contains the exact generating operations has demonstrated a constrained form of inference.

We need to determine whether its learned procedures transfer outside that vocabulary.


## 14. Difficulty and generalization splits

Separate at least five types of novelty.

Level A:

Different seeds and initial conditions, same mechanism.

Level B:

New numerical parameters, same functional relationships.

Level C:

New compositions of previously observed mechanisms.

Level D:

Previously unseen functional relationships or hidden-state structures.

Level E:

A different simulator, computational substrate or implementation.

Do not aggregate these into a single generalization score.

Measure them independently.

Reserve whole mechanism families before training.

An example experimental structure:

Training:

    Selected particle families.
    Selected transport families.
    Multiple seeds and initial conditions.

Validation:

    Fresh parameters.
    New combinations.
    Reserved development families.

Confirmation:

    Unseen mechanism classes.
    Independent implementations.
    A separate architecture or data source.

Cross-domain transfer:

    Particle training -> transport evaluation.
    Transport training -> particle evaluation.
    Physics-only training -> actual neural network training.
    Neural network research -> fresh physics discovery.

Conduct both directional transfer experiments between the two physics engines.

Verify that an allegedly held-out engine did not enter training, curriculum selection, model selection or hyperparameter tuning.

Randomize irrelevant metadata such as:

- Entity identifiers.
- Variable ordering.
- Sensor ordering.
- Object color or labels where semantically irrelevant.
- Units and scales, with consistent transformations.
- Coordinates and orientations where appropriate.

Test that changing private metadata without changing observable history does not change learner decisions.


============================================================
PART V. THE WORLD LEARNING ALGORITHM
============================================================

## 15. Maintain a distribution over explanations

Do not start with a single monolithic predictor.

Implement an ensemble containing different explanatory mechanisms.

The initial hypothesis families might include:

1. Linear autoregressive dynamics.
2. State-dependent linear models.
3. Polynomial and interaction models.
4. Models with explicit time lags.
5. Models with exponentially decaying latent state.
6. Sparse symbolic equations.
7. Relational neural dynamics.
8. Recurrent latent-state models.
9. Piecewise dynamics.
10. Models with changepoints or hidden regimes.

These serve as initial hypotheses.

The learner must eventually be able to construct hypotheses outside a fixed library.

Each hypothesis should support:

    predict(history, action)
    uncertainty(history, action)
    update(observation)
    complexity()
    clone()
    serialize()

Maintain relative support for different hypotheses.

For example:

    log_w_h(t+1) =
        log_w_h(t)
        + log P(y_t | h, history, action)
        - complexity_penalty

Normalize weights using a numerically stable softmax.

Explore alternatives to ordinary Bayesian updating, including robust losses, change-point models, predictive stacking and learned updates.

Do not repeatedly charge a fixed model-complexity penalty at every observation without a justified probabilistic interpretation.

Allow the system to recognize that every active hypothesis is inadequate.

Monitor:

- Persistent residual structure.
- Miscalibrated uncertainty.
- Systematic errors after interventions.
- Errors correlated with previous history.
- Prediction disagreement.
- Failure under mechanism changes.

Persistent unexplained structure should trigger hypothesis expansion, model revision or greater uncertainty.


## 16. Implement a strong inexpensive baseline

Start with recursive least squares as one of the predictive models.

Given:

    x: feature vector
    y: observed output vector
    B: feature-to-output weight matrix
    P: inverse covariance
    lam: forgetting factor
    R: observation noise scale

Implement a reference update resembling:

def rls_update(B, P, x, y, lam=1.0, R=1.0):

    P0 = P / lam

    k = (P0 @ x) / (R + x @ P0 @ x)

    residual = y - x @ B

    B_new = B + np.outer(k, residual)

    A = np.eye(len(x)) - np.outer(k, x)

    P_new = A @ P0 @ A.T + R * np.outer(k, k)

    return B_new, P_new

Test the numerical implementation.

For:

    B = zeros((2, 1))
    P = identity(2)
    x = [1, 2]
    y = [3]
    lam = 1
    R = 1

The expected updated coefficients are approximately:

    [[0.5],
     [1.0]]

The updated covariance is:

    [[5/6, -1/3],
     [-1/3, 1/3]]

The prediction at the same x becomes 2.5.

This model serves as:

- A low-cost baseline.
- A component of the initial ensemble.
- A test substrate for learned update rules.
- A way to measure whether more complicated architectures are providing real value.

Include lagged, nonlinear and relational feature variants.


## 17. Implement a relational neural world model

For interacting entities, implement a small graph-based dynamics model.

For object i:

    h_i = encoder(observation_i)

For pairs of objects:

    m_ij = message_network(
        h_i,
        h_j,
        relative_position_ij,
        relative_velocity_ij
    )

Aggregate:

    m_i = sum_j(m_ij)

Update:

    h_i_next = update_network(
        h_i,
        m_i,
        intervention_i
    )

Predict:

    delta_state_i = decoder(h_i_next)

Start with small networks.

Example initial dimensions:

    Entity embedding: 16 or 32
    Message dimension: 16 or 32
    Hidden layer width: 32 or 64
    Message passing rounds: 1 to 3

Use permutation-invariant aggregation.

Do not assume that all interactions are pairwise.

Investigate:

- Global communication.
- Higher-order interactions.
- Hyperedges.
- Learned latent entities.
- Time-dependent interaction networks.
- Object-independent fields.
- Learned coordinate transformations.

Use masked representations for variable numbers of objects.

Compare learned relational models with:

- A similarly sized MLP.
- A recurrent sequence predictor.
- Linear dynamics.
- Symbolic regression.
- A fixed physics-inspired predictor.

Identify which inductive biases improve learning efficiency and which increase overfitting to the generator.


## 18. Implement latent-state discovery

Many systems will have identical or nearly identical current observable states but different future behavior.

The learner needs a way to recognize that the current representation is insufficient.

Implement at least two approaches.

Approach A: recurrent latent state

    z_t = recurrent_update(
        z_previous,
        observation_t,
        action_previous,
        prediction_error_t
    )

    prediction_next = dynamics(
        observation_t,
        z_t,
        action_t
    )

Approach B: residual-driven feature invention

Maintain the residual sequence:

    e_t = actual_t - predicted_t

Search for relationships between residuals and:

- Previous observations.
- Previous actions.
- Moving averages.
- Accumulated exposure.
- Delayed interactions.
- Temporal derivatives.
- Pairwise features.
- Context changes.

Candidate features might include:

    EMA(x, tau)
    x(t-k)
    integral(x)
    difference(x)
    product(x, y)
    relative_distance(x, y)
    gated_state(x, condition)

The learner should generate, evaluate and retain candidate features according to their future predictive utility.

Example:

If a memoryless model consistently underpredicts the effect of a repeated intervention, the learner could introduce a latent accumulation variable:

    z_t = alpha*z_previous + beta*action_t

Then determine whether including z_t improves predictions on future independent observations.

Compare:

- A system with no latent state.
- A fixed repertoire of latent variables.
- A learner that constructs new latent features.
- A recurrent model that learns latent representations implicitly.

Measure whether the discovered latent representation transfers to other environments.


============================================================
PART VI. LEARNING TO DESIGN EXPERIMENTS
============================================================

## 19. Active experimentation

The learner must choose its experiments.

Initial experiment-selection policies:

A. Random exploration.

B. Fixed diverse interventions.

C. One-variable-at-a-time probing.

D. Bayesian uncertainty sampling.

E. Query-by-committee disagreement.

F. Expected information gain.

G. Expected reduction in future prediction error.

H. Learned multistep experiment selection.

I. Counterexample-driven experimentation.

J. Experiment selection optimized for future decision quality.

The learner should have a common action candidate interface.

A proposed action can include:

- Intervention type.
- Target entity.
- Magnitude.
- Duration.
- Measurement location.
- Observation horizon.
- Estimated cost.

For an initial implementation, generate a finite set of candidate interventions from the public action space.

Start with around 16 to 64 candidates when feasible.

Later introduce continuous action optimization and learned candidate generation.


## 20. Expected information gain

For a candidate experiment a, approximate:

    I(H; Y | a, D)

where H is the distribution of current hypotheses.

For a discrete ensemble, approximate information gain using:

    H(sum_h w_h P_h(Y|a))
    - sum_h w_h H(P_h(Y|a))

For continuous outcomes, use Monte Carlo estimation, covariance approximations or comparable methods.

The policy should account for:

    information_gain / experiment_cost

Do not automatically maximize uncertainty.

Distinguish uncertainty caused by lack of knowledge from irreducible environmental noise.

High-noise measurements with no useful information must not continuously attract the learner.


## 21. Learn the value of experiments directly

Implement a learned experiment selector.

For each candidate action, construct features such as:

- Mean predicted effect.
- Variance between hypotheses.
- Expected observation noise.
- Predicted novelty.
- Similarity to prior actions.
- Sensitivity to unresolved mechanisms.
- Prediction residual statistics.
- Estimated change in model uncertainty.
- Experiment cost.
- Remaining interaction budget.

Train a small shared scoring network:

    score_a = f_phi(
        belief_state,
        candidate_features,
        remaining_budget
    )

The first version may use a small MLP with two hidden layers.

For example:

    input -> 32 -> 32 -> scalar

Train using branching on training worlds only.

At a given state:

1. Clone the world and learner state.
2. Select several candidate interventions.
3. Execute each candidate in a separate branch.
4. Update the learner using that observation.
5. Evaluate each resulting learner on a common set of training-only future interventions.
6. Determine how much the observation improved future understanding.
7. Train f_phi to predict that quantity from information available before the action.

A simple training target is:

    target(a) =
        (future_error_before - future_error_after_a)
        / cost(a)

Compare:

- Regression on measured utility.
- Pairwise ranking.
- Listwise ranking over action candidates.
- Policy-gradient learning.
- Learning from successful and unsuccessful experiments.

All counterfactual branches must be charged during meta-training.

Evaluation receives only the results of actions it actually selects.


## 22. Multistep experimentation is mandatory

A one-step policy can fail whenever an initially uninformative experiment enables a much more informative future experiment.

Implement a multistep objective.

For example:

    utility(a_t) =
        expected sum of discounted future learning gains
        over the next H actions

Start with horizons:

    H = 1, 2, 4, 8

Use short branching rollouts, model-based planning, beam search or learned value estimation to manage computational cost.

Implement at least one genuinely multistep learned experiment policy.

### Exact positive-control environment

Construct a hidden sign s and an independent nuisance sign u.

Both are uniformly chosen from -1 and +1.

There is a hidden binary state q, initially zero.

Three possible actions:

P, prepare:

    q = 1
    observation = 0

R, read:

    observation = q*s
    q = 0

D, distract:

    observation = u
    q = 0

The goal is to infer s.

Every individual first action results in at most 50% expected accuracy on s.

The two-action sequence P followed by R permits 100% accuracy.

Every other fixed two-action sequence remains at 50%.

The distractor reveals information about the world but nothing about the desired mechanism.

Use this to verify:

- Whether the policy optimizes useful information.
- Whether it can select actions with zero immediate benefit.
- Whether it learns the value of enabling future experiments.
- Whether it distinguishes exploration from reward exploitation.

Do not include the positive-control solution as an engineered rule inside the main learner.

Later build more complex versions involving:

- Several preparation stages.
- Hidden interaction dependencies.
- Delayed experimental feedback.
- Costs.
- Irreversible decisions.
- Multiple competing experimental objectives.


============================================================
PART VII. IMPLEMENT REAL META-LEARNING
============================================================

## 23. Learn how observations modify internal knowledge

This is one of the central research areas.

A conventional optimizer performs something like:

    theta_next = theta - learning_rate * gradient

I want to investigate the more general case:

    delta_theta, memory_next =
        U_phi(
            theta,
            gradient,
            residual,
            uncertainty,
            latent_state,
            prior_memory
        )

Where U_phi is a trainable learning algorithm.

Do not limit it to learning one scalar learning rate.

Investigate several structurally different mechanisms.


## 24. Meta-learning approach A: learned belief updates

Begin with the RLS predictor and modify the update mechanism.

At each timestep, provide a small trainable network with:

- Innovation magnitude.
- Recent prediction consistency.
- Predictive variance.
- Estimated observation noise.
- Model age.
- Residual autocorrelation.
- Agreement between competing models.
- Distance from previous observations.

Have it output:

    alpha = assimilation strength
    lam = forgetting factor
    R = observation noise adjustment
    gate = prior-model trust
    reset_probability = probability of structural revision

For example:

    alpha = sigmoid(output[0])

    lam = lam_min + (1-lam_min)*sigmoid(output[1])

    R = softplus(output[2]) + epsilon

Then:

    K_effective = alpha * K

    B_next =
        B + outer(K_effective, residual)

Use the corresponding covariance update consistently.

Compare against the original RLS model with fixed parameters.

Also investigate learned mechanisms for:

- Switching between models.
- Combining multiple explanations.
- Expanding the state representation.
- Detecting structural changes.
- Retaining old knowledge while creating a new local model.

This is only the first learned updater.


## 25. Meta-learning approach B: learned local plasticity

Implement a parameter-sharing update network that operates over individual parameters or blocks of parameters.

For parameter i, construct features such as:

    current weight
    current gradient
    past gradient
    exponentially averaged gradient
    gradient variance
    normalized gradient
    previous update
    activation statistics
    prediction error
    local uncertainty

Then:

    delta_w_i, h_i_next =
        update_network_phi(features_i, h_i)

Use the same update network across many weights.

Begin with a very small recurrent network or MLP.

Normalize gradients and parameters to improve transfer across model scales.

Use bounded update outputs and retain diagnostics for instability.

Investigate whether a learned rule can outperform:

- SGD.
- SGD with momentum.
- Adam.
- RMSprop.
- A fixed adaptive optimization rule.

Compare using identical training examples and matched total compute.

Investigate which environments the learned optimizer transfers to, particularly environments outside the training distribution.


## 26. Meta-learning approach C: recurrent learning algorithms

Implement a recurrent learner that receives sequences of:

    observation
    action
    prediction
    prediction error
    outcome
    experiment cost

Its hidden state should encode what it has learned about the current environment.

For example:

    h_next = GRU_phi(
        h,
        concat(observation, action, prediction_error)
    )

Use heads for:

- Future predictions.
- Prediction uncertainty.
- Experiment selection.
- Mechanism classification where legitimate training supervision exists.
- Detecting representation failure.

Train it across many episodes.

Evaluate whether it acquires an internal learning procedure through its recurrent dynamics.

Compare to explicit Bayesian and learned update mechanisms under equal budgets.

Do not provide hidden mechanism labels in the main experiment.

If privileged supervision is used for a diagnostic upper bound, report it separately.


## 27. Meta-learning approach D: differentiable optimization of learning itself

Represent a short sequence of learning steps as:

    S_0 = initialize(phi)

    S_1 = update_phi(S_0, evidence_1)

    S_2 = update_phi(S_1, evidence_2)

    ...

    S_T = update_phi(S_previous, evidence_T)

Define a meta-objective using separate future queries:

    meta_loss(phi) =
        sum_t weight_t *
            prediction_loss(S_t, future_queries_t)
        + computation_penalty
        + memory_penalty

Optimize phi through the adaptation trajectory.

Where practical, investigate:

- Backpropagation through time.
- Truncated unrolling.
- First-order meta-gradients.
- Implicit differentiation.
- Evolution strategies.
- Simultaneous perturbation methods.
- Population-based optimization.

Start with unroll lengths such as:

    4, 8, 16 and 32

Measure whether the learned updates remain effective at longer horizons than those used for training.


## 28. CPU-only alternative for optimizing learning rules

If automatic differentiation is unavailable or too expensive, implement a reference perturbation-based meta-optimizer.

For a trainable parameter vector phi:

    epsilon = random vector of +/- 1

    loss_plus =
        evaluate_on_training_batch(phi + sigma*epsilon)

    loss_minus =
        evaluate_on_training_batch(phi - sigma*epsilon)

    gradient_estimate =
        ((loss_plus - loss_minus) / (2*sigma)) * epsilon

    phi = phi - eta*gradient_estimate

Use identical training worlds, initial conditions, minibatch schedules and random streams in the plus and minus evaluations wherever possible.

Average across several directions.

Maintain a history of:

- Perturbation scale.
- Update size.
- Gradient-estimate variance.
- Validation performance.
- Number of environmental interactions.
- CPU time.

This allows training of nondifferentiable experimental selectors, update programs and memory policies without requiring a GPU.

Do not assume this method will scale well to extremely large parameter spaces.

Benchmark the estimator and compare against simpler methods.


## 29. Meta-learning approach E: learning the training objective

Investigate whether the learner can improve its own internal training signals.

Instead of training exclusively against immediate prediction error, consider:

    L =
        a * prediction_error
        + b * multistep_prediction_error
        + c * uncertainty_miscalibration
        + d * decision_regret
        + e * future_learning_cost
        + f * forgetting
        + g * representation_complexity

The coefficients could be:

- Fixed.
- Learned.
- State dependent.
- Generated by a learned critic.
- Part of a structural learning-rule search.

A more ambitious version learns auxiliary targets or intermediate prediction tasks that produce useful internal representations.

Keep the independent scientific evaluation objective fixed.

The learner can change its internal training objective.

It cannot redefine the external benchmark used to assess success.


============================================================
PART VIII. AUTONOMOUS REPRESENTATION DISCOVERY
============================================================

## 30. The system must be able to invent better representations

One of my strongest hypotheses is that substantial efficiency improvements may arise from discovering representations in which difficult learning problems become simple.

I want the learner to investigate this directly.

Create a growing library of reusable operations.

An initial typed language might contain:

    add
    subtract
    multiply
    protected_division
    absolute_value
    minimum
    maximum
    norm
    dot_product
    difference
    delay
    moving_average
    accumulation
    comparison
    conditional
    aggregation
    projection
    relation
    composition

These are generic mathematical primitives.

Do not supply every true mechanism as a named primitive.

Support scalar, vector, sequence, graph and stateful expressions where practical.

Represent candidate programs using typed abstract syntax trees or computation graphs.

Allow operations such as:

- Creating a new feature.
- Combining existing operations.
- Replacing subexpressions.
- Introducing a latent state variable.
- Adding a recurrence.
- Introducing a conditional update.
- Factoring repeated subgraphs.
- Abstracting a reusable function with arguments.
- Sharing parameters.
- Learning a neural component inside an otherwise symbolic program.

Example:

Suppose the system repeatedly discovers expressions like:

    norm(position_i - position_j)

It could create:

    distance(i, j)

Later it might discover:

    delta(distance(i,j))

Then:

    approaching(i,j)

Eventually it could construct a more abstract relational mechanism for predicting interactions.

Do not hardcode the desired sequence.

The learner should discover which abstractions are useful.


## 31. Evaluate representation quality

Measure a candidate abstraction p using quantities such as:

    score(p) =
        reduction_in_future_prediction_error
        + reduction_in_future_search_cost
        + reduction_in_description_length
        - cost_of_storing_p
        - cost_of_executing_p

Use held-out training episodes to evaluate proposed abstractions.

Require:

- Reuse beyond the origin task.
- Improvement over matched raw memory.
- Stability under irrelevant transformations.
- Evidence of benefit on future observations.
- Clear accounting of search and construction costs.

Run removal tests.

If the learner claims abstraction p is important, remove p and evaluate whether performance deteriorates.

Test whether an abstraction discovered in one environment is useful in another.

Where possible, inspect the discovered abstraction and compare it with the actual generating mechanism after evaluation.

Track whether the learner develops genuinely new operations or simply renames existing ones.


## 32. Multiple representation paradigms

At minimum investigate:

1. Explicit symbolic program induction.
2. Neural latent representations.
3. Relational representations.
4. Hybrid neuro-symbolic mechanisms.
5. Sparse modular representations.
6. Learned reusable transformations.

Do not assume that explicit symbolic representation is always preferable.

Do not assume that a dense neural representation is always preferable.

Evaluate under consistent criteria.


============================================================
PART IX. CONTINUAL LEARNING AND KNOWLEDGE CONSOLIDATION
============================================================

## 33. Multiple memory timescales

Build a complementary learning system containing:

A. Working memory

Stores temporary hypotheses, intermediate computations and recent observations.

B. Episodic memory

Stores individual experiments, observed consequences, previous failed predictions and intervention histories.

C. Semantic memory

Stores abstractions, mechanisms and relationships that generalize beyond individual experiences.

D. Procedural memory

Stores reusable algorithms, experiment designs, update procedures and problem-solving strategies.

E. Slowly learned parameters

Encodes transferable priors and learning skills.

Compare the full system against versions that disable individual memory mechanisms.

Use matched storage budgets wherever possible.


## 34. Train memory updates using future learning utility

After completing a training task, create three branches.

Branch A:

    Incorporate the proposed abstraction or knowledge update.

Branch B:

    Store raw observations under a matched memory budget.

Branch C:

    Discard the update.

Evaluate all branches on the same subsequent training tasks.

Define:

    utility(update) =
        future_performance_A - future_performance_C

Also measure:

    abstraction_advantage =
        future_performance_A - future_performance_B

Use these differences to train a memory admission and consolidation policy.

Include:

- Immediate utility.
- Long-term utility.
- Negative transfer.
- Retention.
- Storage costs.
- Retrieval costs.
- Effects on future experiment selection.

A discovery should receive credit for helping subsequent tasks even when it provides little benefit on the task where it originated.

Include failed experiments that successfully eliminate incorrect explanations.


## 35. Knowledge revision

The learner should be able to recognize when an existing concept:

- Is incorrect.
- Is valid only in a particular context.
- Requires an additional latent variable.
- Contains an exception.
- Should be split into separate mechanisms.
- Can be combined with another mechanism.
- Should be retired.

Test environments containing genuine rule changes.

Evaluate:

- Time to detect a change.
- Time to recover.
- Performance before and after revision.
- Whether unrelated knowledge remains intact.
- Whether the learner falsely revises correct knowledge.

Include direct controls against simple forgetting and complete resets.


============================================================
PART X. REAL NEURAL NETWORK TRAINING ENVIRONMENTS
============================================================

## 36. Build an actual miniature AI research laboratory

This is a central component of the research program.

Do not postpone it until all simulated experiments succeed.

The environment must contain actual trainable networks.

Start with models such as:

- Linear regressors.
- Logistic regression.
- Two-layer MLPs.
- Deeper MLPs.
- Small recurrent networks.
- Small convolutional networks where dependencies permit.
- Tiny Transformers when computationally practical.

Begin with architectures that can train efficiently on CPU.

A possible initial range is hundreds to tens of thousands of parameters.

Scale toward larger models after establishing useful behavior.

Train on:

- Controlled regression problems.
- Nonlinear classification problems.
- Structured synthetic functions.
- Different levels of label noise.
- Imbalanced datasets.
- Nonstationary problems.
- Locally available real datasets.
- Distinct held-out dataset and architecture families.

Do not assume a pretrained model is necessary.


## 37. NumPy implementation example

A minimal real neural network can be implemented using:

def loss_grads(params, X, y):

    W1, b1, W2, b2 = params

    h = np.tanh(X @ W1 + b1)

    z = h @ W2 + b2

    z = z - z.max(axis=1, keepdims=True)

    logp = z - np.log(
        np.exp(z).sum(axis=1, keepdims=True)
    )

    rows = np.arange(len(y))

    loss = -logp[rows, y].mean()

    dz = np.exp(logp)

    dz[rows, y] -= 1.0

    dz /= len(y)

    dh = (dz @ W2.T) * (1.0 - h*h)

    grads = (
        X.T @ dh,
        dh.sum(axis=0),
        h.T @ dz,
        dz.sum(axis=0)
    )

    return loss, grads

A simple optimizer:

def sgd_update(params, grads, lr):

    return [
        p - lr*g
        for p, g in zip(params, grads)
    ]

Implement finite-difference gradient checks before using the network as an environment.

Suggested numerical test:

    rng = np.random.default_rng(7)

    X = rng.normal(size=(8,3))

    y = (X[:,0] > 0).astype(int)

    params = [
        rng.normal(size=(3,4))*0.1,
        np.zeros(4),
        rng.normal(size=(4,2))*0.1,
        np.zeros(2)
    ]

Using the implementation above and float64:

Initial loss should be approximately:

    0.6966774401

After one full-batch SGD update at learning rate 0.1:

    0.6949835509

Use central differences with epsilon near 1e-5.

The analytic and numerical gradients should agree to within a reasonable numerical tolerance.

This is a correctness test.

The actual research environment should support substantially greater variety.


## 38. Define each ML world as an experimental system

An ML world consists of:

    dataset generation process
    model architecture
    initialization
    optimizer state
    data order
    current training phase
    current learning dynamics

The research agent should be able to:

- Observe training.
- Observe gradients.
- Observe limited internal activations.
- Inspect loss trajectories.
- Form hypotheses.
- Change permitted aspects of training.
- Branch from a checkpoint.
- Run short controlled experiments.
- Compare outcomes.
- Propose a new learning rule.
- Evaluate whether the rule transfers.

Possible interventions:

- Learning-rate modification.
- Batch-size modification.
- Momentum changes.
- Gradient clipping.
- Gradient normalization.
- Parameter rescaling.
- Layer-wise update changes.
- Training-data selection.
- Loss reweighting.
- Learning-rate schedule modification.
- Regularization.
- Activation changes.
- Alternative optimizer equations.
- Alternative local update rules.
- Alternative credit assignment.

Start with a restricted set of actions and gradually expand the accessible mathematical program space.


## 39. Instrument training deeply

Do not expose only final validation accuracy.

For each permitted training segment, consider exposing:

- Training loss.
- Validation loss.
- Gradient norm.
- Gradient variance.
- Per-layer update norm.
- Parameter norm.
- Update-to-weight ratio.
- Gradient alignment over time.
- Activation mean.
- Activation variance.
- Fraction of saturated activations.
- Per-example loss distribution.
- Approximate curvature.
- Approximate gradient noise.
- Prediction confidence.
- Representation changes.
- Runtime and operation counts.

Charge the additional computation required for these measurements.

Run matched ablations:

A. Final scalar reward only.

B. Loss trajectories.

C. Loss trajectories and gradient statistics.

D. Detailed internal measurements.

E. Detailed measurements with selected diagnostics shuffled.

F. Detailed measurements with learned measurement selection.

Determine whether additional internal measurements improve the amount learned per unit of total cost.

The learner should also be able to choose which measurements are worth acquiring.


## 40. Example of a real scientific discovery task

Suppose the researcher observes that a neural network's loss has stopped improving.

Possible explanations:

H1: Learning rate is too high.

H2: Learning rate is too low.

H3: Gradient noise dominates the update.

H4: Internal representations are saturated.

H5: The model lacks capacity.

H6: The training data is poorly conditioned.

H7: Momentum is causing oscillation.

The researcher should predict how each explanation responds to different interventions.

It could:

- Temporarily halve the learning rate.
- Change the batch size.
- Inspect gradient alignment.
- Examine activation distributions.
- Remove momentum from a cloned checkpoint.
- Try an alternative update expression.

The learner should choose informative experiments by expected scientific or decision utility per unit cost.

It should retain transferable relationships discovered through those experiments.

Do not give it the correct diagnosis or a handcrafted decision tree covering every situation.

Test whether it independently develops diagnostic procedures that transfer to different models and datasets.


## 41. Differentiating through experiments

Investigate whether the agent can obtain substantially richer information by analyzing differentiable training processes.

For short trajectories:

    theta_next =
        theta - eta * gradient(training_loss)

The researcher might estimate:

    d validation_loss_after / d eta

Investigate:

- Short-horizon hypergradients.
- Finite-difference sensitivity.
- Hessian-vector products where practical.
- Local response models.
- Differentiable approximations to small training experiments.

Compare the information gained from these measurements against ordinary black-box experimentation.

Count the actual additional computation.

Do not assume differentiation is automatically superior to direct experiments.


============================================================
PART XI. CROSS-DOMAIN TRANSFER
============================================================

## 42. The most important generalization experiment

Train the learner to conduct scientific investigation in simulated physics worlds.

Then freeze the transferable learning mechanism.

Clear:

- Episode state.
- Raw previous solutions.
- Domain-specific temporary hypotheses.
- Unnecessary retrieval memory.

Introduce it to actual neural network training environments.

Before it has received any ML-specific training feedback, determine whether its prior physics experience improves its ability to conduct research.

Specifically test:

- Experiment selection.
- Uncertainty estimation.
- Belief revision.
- Latent-state inference.
- Knowledge acquisition.
- Prediction of unfamiliar interventions.
- Decision quality under new objectives.

This is a particularly important test of whether the system is learning transferable methods of scientific investigation.


## 43. A concrete shared representation

Simulated physics and neural network training have very different raw observation spaces.

Build a common representation of experimental reasoning.

For example:

For each experiment candidate:

    type of intervention
    intervention intensity
    dimensionless cost
    normalized predicted effect
    uncertainty
    model disagreement
    estimated delay
    novelty
    similarity to previous experiments
    residual correlation
    unresolved candidate hypotheses
    remaining budget

For each observation:

    normalized value
    recent change
    previous prediction
    prediction residual
    estimated noise
    temporal correlation
    relationships to other variables

A possible shared architecture:

    variable_encoder
        -> permutation-invariant aggregation
        -> recurrent belief state
        -> experimental action scorer
        -> update mechanism

Use variable-sized sets or graphs.

Domain-specific adapters may expose measurements appropriate to each domain.

The same learned selector and update mechanism should operate across domains wherever feasible.

Record exactly what domain-specific information the adapters supply.

Compare:

- Hand-designed summaries only.
- Untrained shared architecture.
- Physics-trained architecture.
- ML-trained architecture.
- Jointly trained architecture.

Determine whether gains originate from learned scientific procedures or from the manually constructed adapter.


## 44. Maintain separate research lineages

Lineage A: pure physics transfer

Train and select exclusively using physics environments.

Freeze architecture choices and learned parameters before observing ML transfer results.

Lineage B: pure ML learning

Train exclusively in actual neural network research environments.

Lineage C: mixed-domain learning

Train across both physics and neural network experiments.

Lineage D: continuing recursive improvement

Allow discoveries in neural network research to modify the learner's own learning mechanisms.

Evaluate the resulting system on fresh physics and ML worlds.

For Lineage A, never feed the ML evaluation results back into the supposedly physics-only research process.

If the results inform subsequent design choices, use a new independent confirmation set and disclose that distinction.


============================================================
PART XII. RECURSIVE SELF-IMPROVEMENT
============================================================

## 45. This is a primary research requirement

Do not defer all recursive improvement experiments until a future project.

Implement a bounded research version during the first integrated pilot.

The system must be able to develop and test modifications to its own algorithms.

We need to investigate three different levels.

Level R1:

The system discovers improvements to an external neural network.

Level R2:

The system incorporates a discovered improvement into its own learner.

Level R3:

The system improves the procedure through which it discovers further improvements.

The third is the most ambitious objective.


## 46. Implement an editable computational program representation

Represent portions of the learner using:

- Typed computational graphs.
- Mathematical expression trees.
- Recurrent update programs.
- Small trainable networks.
- Explicit modular mechanisms.

Start with an interpreter over approved mathematical operations.

Example inputs to a proposed update algorithm:

    gradient
    parameter
    previous_gradient
    previous_update
    running_mean_gradient
    running_squared_gradient
    activation
    prediction_residual
    uncertainty
    reward
    time_step
    local_memory

Example primitive operations:

    add
    subtract
    multiply
    safe_divide
    abs
    square
    sqrt_abs
    log1p_abs
    sign
    tanh
    sigmoid
    minimum
    maximum
    clip
    dot
    norm
    mean
    variance
    moving_average
    conditional
    delayed_value
    state_read
    state_write

Support explicit stateful programs.

For example:

    m_next =
        a*m_previous + (1-a)*gradient

    v_next =
        b*v_previous + (1-b)*gradient**2

    update =
        m_next / (sqrt(v_next) + epsilon)

This resembles a familiar optimizer.

It is an example of what the program language can express.

The learner should also be able to discover alternative structures that we did not explicitly provide.

Support structural edits including:

- Insert an operation.
- Remove an operation.
- Replace an operation.
- Change a computation's dependency.
- Introduce an additional state variable.
- Replace a fixed quantity with a state-dependent quantity.
- Insert a conditional branch.
- Compose two previously separate mechanisms.
- Introduce a learned local neural function.
- Change how learning signals are assigned over time.
- Introduce an additional intermediate prediction target.
- Factor repeated subgraphs into a reusable procedure.

Use type checking, dimensional consistency where applicable and numerical stability tests.

Detect equivalent or redundant programs where practical.

Keep the allowed mathematical operations sufficiently general that the system is capable of discovering new algorithms.


## 47. Implement a candidate improvement proposer

The initial proposer should combine several strategies.

Strategy A: structural evolutionary search

Generate candidate edits to programs.

Maintain a diverse population of successful and promising candidates.

Investigate mutations, recombination, abstraction building and novelty search.

Strategy B: learned edit proposal

Train a model on previous modification attempts.

Input:

    target program representation
    prior failure traces
    relevant performance diagnostics
    previous candidate modifications
    previous modification outcomes

Output:

    proposed component to modify
    proposed mutation type
    proposed computational subgraph
    estimated improvement
    estimated uncertainty
    estimated cost

Strategy C: failure-driven hypothesis generation

Identify systematic learning failures.

For example:

- The learner overreacts to isolated noisy observations.
- Its estimates lag after abrupt regime changes.
- Its experiments do not distinguish competing models.
- Its abstractions transfer poorly between scales.
- Its updates become unstable under long horizons.
- Its memory interferes with recently acquired knowledge.

Generate candidate modifications specifically intended to address those failures.

Strategy D: learned optimization of the improver

Learn which classes of changes, diagnostic procedures and evaluation strategies are useful under different circumstances.

Allow the improver to modify the procedure by which it selects and tests candidate changes.

Compare all these approaches against matched random structural search.


## 48. Candidate evaluation

Each proposed modification should undergo a staged evaluation.

Stage 1: structural validity

- Valid graph.
- Valid inputs and outputs.
- Finite memory.
- Bounded execution.
- Valid tensor shapes.
- Numerical safety checks.

Stage 2: inexpensive screening

- Short training trajectories.
- Several training-world families.
- Matched seeds and initializations.
- Comparison against the parent.

Stage 3: broader validation

- Different environments.
- Longer trajectories.
- Different initializations.
- Different architecture sizes.
- Previously acquired capabilities.

Stage 4: independent confirmation

- Fresh tasks.
- Previously unused evaluation instances.
- Matched budget.
- Independent scoring.

Treat the search process's own development evaluations separately from final scientific confirmation.

Count the cost of every rejected candidate.

Do not select improvements using final held-out results.


## 49. Example of a candidate self-improvement

Suppose the system observes:

When a new physical regime begins, the belief updater takes a long time to abandon a previously successful model.

The improver might hypothesize that the current update mechanism assigns excessive weight to historical observations.

Candidate changes could include:

- A residual-dependent forgetting factor.
- A Bayesian change-point mechanism.
- A second parallel model initialized after a suspected change.
- A learned gate between short-term and long-term beliefs.
- A representation that distinguishes reversible state changes from permanent mechanism changes.

The system tests these alternatives.

Suppose it discovers that one of these procedures improves acquisition speed without excessive forgetting.

It incorporates the successful mechanism into a cloned learner.

It then retests that learner on unfamiliar dynamics.

Next, it investigates whether the improved ability to identify regime changes also improves its own experimental search over candidate learning algorithms.

That last connection must be tested explicitly.


## 50. The improvement procedure itself must be editable

Represent the improvement procedure as a combination of programs and trainable components.

For example:

class Improver:

    def diagnose(self, learner, traces):
        ...

    def propose(self, target, diagnosis, history):
        ...

    def allocate_budget(self, candidates, budget):
        ...

    def evaluate_candidates(self, results):
        ...

    def update_proposal_policy(self, experience):
        ...

    def select(self, tested_candidates):
        ...

Allow candidate changes to affect:

- Failure analysis.
- Proposal representations.
- Candidate generation.
- Mutation distributions.
- Candidate ranking.
- Experimental allocation.
- Early termination of unsuccessful trials.
- Identification of promising abstractions.
- How information from failures is incorporated.
- How the improver learns from previous generations.

The fixed trusted controller remains responsible for:

- Resource accounting.
- Permitted operations.
- Evaluation isolation.
- Budget enforcement.
- Data access.
- Acceptance tests.
- Checkpoint integrity.

The improver may optimize its internal decisions.

It cannot modify the evaluator or the rules determining whether it succeeded.


## 51. Implement the generation loop

A reference experimental structure:

parent = initialize_system()

for generation in range(3):

    traces = run_discovery_episodes(
        parent,
        practice_worlds[generation]
    )

    diagnosis = parent.improver.diagnose(
        parent.learner,
        traces
    )

    proposals = parent.improver.propose(
        parent,
        diagnosis,
        parent.memory
    )

    evaluated = []

    for proposal in bounded_trials(proposals):

        child = clone(parent)

        child = apply_validated_edit(
            child,
            proposal
        )

        child.fit_meta(
            training_stream[generation]
        )

        learner_gain = compare_adaptation(
            child.learner,
            equally_trained_parent.learner,
            learner_dev_worlds[generation]
        )

        editor_gain = paired_edit_test(
            child.improver,
            parent.improver,
            same_targets=editor_dev_targets[generation],
            scoring_worlds=other_dev_worlds[generation],
            same_budget=editor_budget
        )

        evaluated.append({
            "proposal": proposal,
            "learner_gain": learner_gain,
            "editor_gain": editor_gain,
            "actual_cost": measured_costs()
        })

    parent = select_or_keep_parent(
        parent,
        evaluated,
        confirmation_dev_worlds[generation]
    )

    save_checkpoint(parent)

Implement the actual details required to make this scientifically valid.

Use separate training, development, candidate-confirmation and final evaluation sets.

Include:

- An equally trained parent.
- Learner-only edits.
- Improver-only edits.
- Joint learner and improver edits.
- Continuation without structural modification.
- A frozen initial improver with the same cumulative computational budget.
- Random structural search.

Run at least three successive proposal rounds.

The updated improver must actually control the next round of candidate generation and evaluation decisions.

If no candidate improves the learner, preserve the parent.

Do not falsely count an unchanged parent as an improved generation.

Explore unsuccessful candidates in isolated development branches where useful for understanding the failure.

Machine-generated modifications and Claude-authored engineering modifications must remain separately identifiable.


## 52. Directly measure improvement in the ability to improve

This is one of the most important experiments in the entire project.

Suppose we have improvers:

    I0, I1, I2, I3

Let T be an unfamiliar target learner.

Give each improver:

- An identical copy of T.
- The same target-specific training history.
- The same allowed edit operations.
- The same available information.
- The same computational budget.
- The same number of experimental opportunities where applicable.

Each improver returns one candidate successor or abstains.

Measure:

    G(I, T) = J(I(T)) - J(T)

Where J is an independently measured higher-is-better learning-efficiency score.

Compare:

    editor_advantage =
        mean_T[G(I_later, T) - G(I_earlier, T)]

Use multiple target architectures and independently initialized target learners.

Include targets outside the improver's training distribution.

Repeat the experiment with:

- Empty improvement archives.
- A common shared archive.
- Each generation's native archive.

This distinguishes improved reasoning procedures from accumulated memorization of previous improvements.

Conduct a component-swap test.

Take a later learner and replace its improver with the initial improver.

Then measure whether its ability to produce further improvements deteriorates.

Use fresh evaluation targets that were never available during candidate selection.

A later learner having higher task accuracy is not sufficient evidence of recursive improvement.

A learned optimizer outperforming SGD is not sufficient evidence of recursive improvement.

A single successful self-modification is not sufficient evidence of sustained recursive acceleration.

We need evidence that successive improvements make the system better at producing further improvements.


============================================================
PART XIII. SELF-GENERATED CURRICULUM AND OPEN-ENDED SEARCH
============================================================

## 53. Learn which environments to practice on

Once the learner works on a fixed stream, implement an adaptive curriculum.

Maintain a distribution over potential training environments.

The system may select or construct worlds based on:

- Current prediction failures.
- Unresolved mechanisms.
- Missing abstractions.
- Unexpected transfer failures.
- Learning progress.
- Mechanism novelty.
- Relationships between previously learned concepts.
- Expected contribution to future capability.

The curriculum should avoid concentrating exclusively on:

- Trivially easy worlds.
- Impossible worlds.
- Extremely noisy worlds.
- Worlds exploiting accidental weaknesses in the scoring system.
- Worlds repeating familiar mechanisms.

Implement a curriculum utility such as:

    curriculum_value(world) =
        expected improvement on separate future training tasks
        / total cost of practicing on that world

Compare:

- Uniform random curriculum.
- Difficulty-based curriculum.
- Learning-progress curriculum.
- Diversity-based curriculum.
- Adversarial curriculum.
- Learned future-utility curriculum.

Select and evaluate curricula on separate environments.

A generated world is valuable if training on it improves future learning elsewhere.


## 54. Implement functional roles for self-play

These roles can initially share underlying models or mathematical procedures.

World generator:

    Constructs novel distributions of mechanisms.

Scientist:

    Attempts to discover how the world works.

Experiment designer:

    Chooses informative interventions.

Skeptic:

    Searches for counterexamples to the scientist's current explanation.

Abstraction learner:

    Extracts reusable mechanisms and representations.

Teacher:

    Selects training experiences that improve future acquisition.

Verifier:

    Independently checks predictions and candidate discoveries.

Improver:

    Investigates and modifies the learner's own algorithms.

The verifier remains independent of the optimization procedure.

Use self-play to increase the diversity and informativeness of experience.

Do not use agreement between roles as evidence that an explanation is correct.

Ground verification in actual execution, measured outcomes and independently defined objectives.


============================================================
PART XIV. BROAD HYPOTHESIS SEARCH
============================================================

## 55. Maintain two separate hypothesis ledgers

Ledger 1: World hypotheses

Record:

- Proposed explanation.
- Observations it explains.
- Competing explanations.
- Predictions.
- Falsifying interventions.
- Measured outcomes.
- Revisions.
- Remaining uncertainty.

Ledger 2: Learning-algorithm hypotheses

Record:

- Proposed mechanism.
- Underlying reasoning.
- Expected benefit.
- Which failure it addresses.
- Relevant baseline.
- Experiment configuration.
- Prespecified success criteria.
- Falsification criteria.
- Actual result.
- Statistical uncertainty.
- Computational cost.
- Follow-up decision.

Mark every hypothesis or modification according to its origin:

    HUMAN_ENGINEERED
    CLAUDE_ENGINEERED
    LEARNED_FROM_EXPERIENCE
    GENERATED_BY_IMPROVER

We need to know what the learner itself actually discovered.


## 56. Initial research hypotheses

Investigate at least two materially different mechanisms in each of the following eight categories.

CATEGORY 1: REPRESENTATION

H1. Sparse symbolic dynamics can discover reusable causal relationships with fewer observations.

H2. Learned relational latent representations generalize better when the underlying mechanism is difficult to express symbolically.

CATEGORY 2: EXPERIMENT SELECTION

H3. Bayesian disagreement per cost increases information acquisition efficiency.

H4. Learned multistep experimental planning outperforms one-step methods in environments with delayed information.

CATEGORY 3: LEARNING RULES

H5. Recurrent error-conditioned updates improve rapid adaptation.

H6. Learned local plasticity and gradient preconditioning improve the amount learned from identical evidence.

CATEGORY 4: THEORY REVISION

H7. Change-point detection and model splitting improve adaptation to mechanism changes.

H8. Residual-driven latent-variable invention allows discovery of mechanisms outside the initial hypothesis class.

CATEGORY 5: MEMORY AND ABSTRACTION

H9. Executable reusable abstractions produce increasingly efficient compositional learning.

H10. Compressed predictive state and selective retrieval transfer better than raw episodic memory.

CATEGORY 6: CURRICULUM

H11. Selecting environments by expected future learning progress accelerates acquisition.

H12. Adversarially generated counterexamples combined with diversity constraints improve unfamiliar-domain transfer.

CATEGORY 7: IMPROVING THE LEARNER

H13. Structural program evolution discovers improvements that cannot be obtained through ordinary parameter tuning.

H14. A learned computational-graph editing policy becomes more efficient at proposing transferable modifications through experience.

CATEGORY 8: IMPROVING THE IMPROVER

H15. Learning new proposal operators from unsuccessful modification attempts improves subsequent improvement ability.

H16. Learning how to allocate trials and combine experimental evidence improves the ability to develop further learning algorithms.

These are starting hypotheses.

Do not limit yourself to them.

Investigate additional radical alternatives suggested by the experimental evidence.


## 57. Research directions beyond the initial hypotheses

Where scientifically justified, investigate:

- Alternative credit-assignment mechanisms.
- Hierarchical predictive coding.
- Predictive state representations.
- Bayesian program induction.
- Learned differentiable update rules.
- Sparse modular architectures.
- Dynamically created specialist modules.
- Recurrent computation with adaptive depth.
- External executable memory.
- Mechanism-specific local learning.
- Counterfactual experience replay.
- Learning from failed hypotheses.
- Learned representations of experimental uncertainty.
- Autonomous invention of mathematical transformations.
- Compression-based abstraction discovery.
- Learning algorithms that dynamically allocate which parameters may change.
- Test-time adaptation.
- Differentiable program synthesis.
- Learned surrogate experiments.
- Hierarchical self-play.
- Learning to generate more informative learning signals.

You are encouraged to introduce approaches I have not suggested.

Think independently.


## 58. Do not terminate after a few unsuccessful experiments

I have repeatedly observed research programs where a few superficially different variants are tested, all fail, and the conclusion becomes that the overall direction does not work.

Avoid this failure mode.

A different random seed is not a new hypothesis.

A different learning rate is not a fundamentally new learning mechanism.

Increasing hidden dimensions is not a new learning paradigm.

Implement a structured research process.

Wave 1:

    Build the initial complete system.
    Establish numerical correctness.
    Establish positive controls.
    Screen the initial mechanism families.
    Identify promising directions and major failure modes.

Wave 2:

    Examine why the strongest approaches succeed or fail.
    Generate at least two substantively new hypotheses beyond the original mechanisms.
    Implement targeted alternatives.
    Test interactions between mechanisms.
    Evaluate on fresh development worlds.

Wave 3:

    Investigate the best mechanisms under increased complexity.
    Test transfer to independent environments.
    Test recursive improvement.
    Confirm or falsify apparent gains with independent runs.

Reserve part of the research budget for unconventional approaches and slow-starting mechanisms.

Do not exhaust the entire budget optimizing the first architecture that produces a modest positive result.

Use staged evaluation, successive elimination and diversity-preserving search where appropriate.

Do not run a combinatorial explosion of every possible configuration without evidence that it is worthwhile.

Where every approach fails, explicitly investigate which of the following explains the result:

1. The environment contains insufficient learnable information.
2. The experiment design cannot measure improvements.
3. The learner's hypothesis representation is inadequate.
4. The update mechanism fails to extract available evidence.
5. The experiment-selection policy collects poor observations.
6. The training objective rewards the wrong behavior.
7. The learner overfits to the environment generator.
8. Prior knowledge causes negative transfer.
9. The computational budget is insufficient.
10. The underlying research hypothesis is unsupported.

Use experiments to distinguish these explanations.


============================================================
PART XV. SCIENTIFIC EVALUATION
============================================================

## 59. Separate the sources of performance improvement

A more experienced system can become better for several independent reasons.

A. It already knows more before receiving new evidence.

B. It selects more informative experiments.

C. It learns more from identical observations.

D. It invents better representations.

E. It has a better learning algorithm.

F. It has a better improvement algorithm.

Measure each independently.

### Starting knowledge

Compare performance before the first observation.

### Information selection

Give two learners the same predictor and update mechanism.

Allow different experiment selectors.

Replay the observations collected by each selector through a common learner.

### Evidence extraction

Give different learning mechanisms exactly the same ordered observations.

Disable experiment selection.

Measure how quickly each acquires the mechanism.

### Representation discovery

Compare fixed and growing representations with identical observation histories.

Then cross them with fixed and learned experimental policies.

### Meta-learning

Compare early and late checkpoints of the same learner across identical fresh environments.

Measure whether its within-environment acquisition curve improves after controlling for starting performance.

### Recursive improvement

Compare successive improvers on the same fresh target learners at identical budgets.


## 60. Primary learning metrics

For each environment, evaluate at prespecified intervention budgets.

An initial grid could be:

    0, 1, 2, 4, 8, 16, 32, 64, 128

Adjust to realistic costs before final evaluation.

Include:

- Error before acquiring any new evidence.
- Held-out intervention prediction error.
- One-step prediction error.
- Multistep prediction error.
- Calibration.
- Decision quality.
- Mechanism recovery where identifiable.
- Cost to reach target performance.
- Fraction reaching each target.
- Retention.
- Negative transfer.
- Abstraction reuse.
- Computational cost.

Use identical hidden probes and normalization for all learners on the same world.

Do not normalize each learner's error using its own adaptively collected observation history.

That could distort comparisons.

A suitable primary measure is area under the normalized hidden prediction-error curve.

For example:

    def learning_score(errors, budgets):

        area = np.sum(
            0.5 * (errors[1:] + errors[:-1])
            * np.diff(budgets)
        )

        return -area / (budgets[-1] - budgets[0])

With:

    errors = [1.0, 0.6, 0.4]
    budgets = [0, 1, 2]

The expected score is -0.65.

Higher is better under this convention.

Predefine whether the integration axis is linear or logarithmic.

Report both where informative.

Do not conflate a better initial prediction with faster acquisition of new information.


## 61. Measure learning efficiency as experience grows

Evaluate nested checkpoints such as:

    K = 0
    K = 8
    K = 32
    K = 128
    K = 512
    K = 2,048
    K = 8,192

Use whichever levels are feasible after measuring CPU throughput.

These are proposed design points, not required claims of completed training.

At each checkpoint, measure the interaction cost required to reach fixed performance thresholds on the same independent environments.

Let:

    C(K) = cost of acquiring unfamiliar capabilities
           after K previous training environments

Investigate:

    C(K) / C(0)

and the relationship:

    log C(K) =
        a - beta*log(1+K)

Where appropriate, estimate beta and its uncertainty.

Do not force a power-law interpretation when the evidence supports saturation or a different relationship.

Measure alternative curves including:

- Constant performance.
- Constant-factor improvement.
- Diminishing returns.
- Increasing efficiency.
- Negative transfer.

The existing T(E) - T(0) compounding contrast should remain a secondary diagnostic of knowledge complementarity.

It should not be the sole definition of learning efficiency.


## 62. Surprise objective evaluation

After the learner finishes its permitted experiments:

1. Freeze its world-specific knowledge.
2. Present a new objective.
3. Permit no additional observational feedback.
4. Require predictions and an action or decision.

Examples in particle worlds:

- Maximize separation instead of attraction.
- Move an object with minimum impulse.
- Avoid a collision under a new arrangement.
- Predict an intervention involving a new object.

Examples in transport worlds:

- Achieve an output with minimum input quantity.
- Prevent overload.
- Isolate a hidden reservoir.
- Predict consequences of blocking an unfamiliar pathway.

Examples in ML training worlds:

- Optimize validation performance under a new time budget.
- Reduce instability.
- Choose a training procedure with lower memory demand.
- Preserve existing capabilities while learning a new task.
- Select an optimizer for an unfamiliar architecture.

Include cases where the best previous action is incorrect under the new objective.

Use independently computed outcomes.

Measure decision regret relative to a common feasible candidate set.

Compare with a learner that simply remembers previously successful actions.


## 63. Baselines

Include strong relevant baselines.

Depending on the environment:

- Random experimental selection.
- Fixed diverse selection.
- One-variable-at-a-time probing.
- Bayesian active learning.
- Query-by-committee.
- Recursive least squares.
- Kalman-style filtering where appropriate.
- Symbolic regression.
- Conventional supervised learning.
- Small neural sequence prediction.
- Recurrent meta-learning.
- Model-based reinforcement learning.
- Existing CAM or SWM components.
- Existing Crucible scripted agents.
- Existing untrained model-based learner.
- The identical architecture before meta-training.
- Simple episodic retrieval.
- Existing best fixed update rules.
- Successive halving.
- Random structural program search.
- A fixed improver allowed the same total search budget.

Do not assume the strongest baseline will be a pretrained model.

Give baselines comparable access to data, historical experiments, tuning effort and computation.


## 64. Experimental integrity

Before final confirmation, freeze:

- Experimental protocol.
- Code version.
- Evaluation splits.
- Primary metrics.
- Model checkpoints.
- Baseline selection.
- Resource budgets.
- Success thresholds.
- Statistical procedures.

Use fresh independent evaluation tasks.

Aggregate results over meaningful independent units.

Depending on the experiment, these may include:

- Mechanism families.
- Independent simulator implementations.
- Dataset families.
- Target learners.
- Independent improvement lineages.

Do not treat thousands of correlated trajectories from the same underlying mechanism as thousands of independent discoveries.

Use paired comparisons and confidence intervals.

Use cluster bootstrap where appropriate.

Report per-family performance when the number of independent families is small.

Keep failed worlds.

Treat failure to reach a target as censored evidence.

Report success probability at each budget.

Do not calculate improvements exclusively among successful runs.

Correct for the fact that searching many candidate algorithms produces occasional apparent winners by chance.

Confirm promising discoveries independently.

Do not tune on the final evaluation set.


## 65. Positive controls and leakage tests

Before trusting the main results, demonstrate that the evaluation system can detect known improvements.

Include:

- A simple world with an identifiable hidden law.
- A world where a known informative intervention reduces uncertainty.
- A world where a multistep experiment is required.
- A world with an unidentifiable hidden mechanism.
- A world where memorization is useful.
- A world where memorization is misleading.
- A world where abstraction is necessary.
- A world with a genuine mechanism change.
- A learner with deliberately useful prior knowledge.
- An updater known to be better than a deliberately weak updater.
- A controlled editor that improves a deliberately defective learner.

For recursive evaluation, ensure a known stronger editor scores higher than a weaker one on an appropriate positive-control target.

Verify that changing private evaluation labels does not change the learner's earlier actions or predictions.

Verify that a frozen learner's persistent state remains unchanged during evaluation.

Verify that multiple branches do not share mutable state.

Verify deterministic checkpoint restoration.

Verify that candidate programs cannot access private evaluator information.

If the evaluation instrument cannot distinguish appropriate positive controls, fix the instrument before drawing conclusions about the research hypothesis.


============================================================
PART XVI. COMPUTATIONAL EFFICIENCY
============================================================

## 66. Count everything

Report external data efficiency and computational efficiency separately.

Track:

    unique external observations
    unique simulated worlds
    total environmental steps
    training examples processed
    replayed observations
    generated training trajectories
    counterfactual branches
    rejected proposals
    world generation cost
    inference cost
    adaptation cost
    meta-training cost
    representation search cost
    verification cost
    recursive improvement cost
    CPU seconds
    wall-clock time
    peak memory
    persistent storage

Where possible, estimate arithmetic operation counts.

Do not claim an overall efficiency improvement because a system consumes fewer external examples while spending substantially more computation processing them.

Show:

- Cold-start cost.
- Incremental cost per new environment.
- Total cumulative cost.
- Amortized cost across increasing numbers of environments.
- Break-even workload against conventional alternatives.

For example:

    total_cost(n) =
        initial_meta_training_cost
        + total_research_and_search_cost
        + sum(adaptation_cost_i for i in range(n))

Compare methods at equal achieved quality.

Where computationally feasible, evaluate at several scales spanning meaningful differences in total training expenditure.

Do not extrapolate frontier-level capability from a handful of miniature CPU experiments.


============================================================
PART XVII. INITIAL EXECUTION STRATEGY
============================================================

## 67. What I want you to implement first

Do not attempt to build every sophisticated feature before executing the first experiment.

Start with a small but complete system containing all three learning loops.

Suggested integrated pilot:

Environment:

- A functioning interacting-particle simulator.
- A functioning transport simulator.
- Several distinct law families per engine.
- Hidden state and delayed consequences.
- The multistep preparation/read positive control.
- A live NumPy neural-network training environment.

World learner:

- Recursive least squares.
- Multiple competing feature models.
- A recurrent latent-state model.
- A mechanism-expansion procedure.
- A persistent abstraction library.

Meta-learner:

- A learned experimental selector.
- A learned evidence-update procedure.
- Training across multiple generated worlds.
- A future-utility objective.
- Matched controls.

Improver:

- A typed mathematical program language.
- A structural mutation procedure.
- A learned or adaptive proposal mechanism.
- The ability to modify the learning algorithm.
- The ability to modify the proposal or evaluation-allocation procedure.
- Three successive improvement attempts.
- A matched-target editor evaluation.

Suggested initial smoke-test sizes:

    4 to 8 particles
    8x8 transport grid
    16 to 64 steps per experiment
    4 to 8 predictive hypotheses
    8 to 32 candidate actions
    16 to 64 hidden units
    32 to 128 initial training worlds
    4 to 16 candidate edits per improvement round
    3 improvement rounds

These are starting engineering choices.

Measure throughput and adjust where necessary.

A smoke test verifies that the machinery works.

It is not sufficient statistical evidence for a research conclusion.

Scale the experiments after verifying correctness.


## 68. Proposed execution sequence

PHASE A: Repository audit and architecture

- Read previous results.
- Identify reusable infrastructure.
- Record existing limitations.
- Create the new research area.
- Write the initial protocol.

PHASE B: Environment correctness

- Implement particle worlds.
- Implement transport worlds.
- Implement the live neural network laboratory.
- Establish positive controls and numerical correctness.
- Verify no privileged information leaks.

PHASE C: World-learning baselines

- Implement competing predictive models.
- Implement active experimentation.
- Test latent-state discovery.
- Establish non-learned baselines.

PHASE D: Meta-learning

- Train experiment selection.
- Train evidence updates.
- Train memory decisions using subsequent utility.
- Measure learning curves across experience checkpoints.

PHASE E: Recursive improvement

- Implement editable learning programs.
- Implement the improver.
- Execute successive proposal rounds.
- Evaluate improvement ability on identical targets.

PHASE F: Integrated feedback loop

- Use physics-derived learning mechanisms in ML research.
- Use ML research to propose candidate learning improvements.
- Incorporate supported candidate changes into cloned learners.
- Retest unfamiliar physics acquisition.
- Evaluate whether the improvement procedure itself benefits.

PHASE G: Broad hypothesis search

- Screen the initial sixteen mechanisms.
- Diagnose failures.
- Generate additional hypotheses.
- Run the second research wave.
- Investigate promising interactions.

PHASE H: Independent evaluation

- Evaluate unfamiliar environments.
- Measure transfer.
- Run matched compute comparisons.
- Evaluate recursive improvement.
- Reproduce promising results.
- Report negative findings.

Move through these phases iteratively.

Build the simplest complete version of the integrated feedback loop before investing heavily in any individual component.

Do not spend the entire research campaign building an elaborate simulator and leave meta-learning or recursive improvement for later.


## 69. Research effort allocation

As an initial guide:

- Approximately 30% on diverse simulated worlds and causal discovery.
- Approximately 60% on computational experimentation, learning algorithms, meta-learning and recursive improvement.
- Approximately 10% on independent transfer and external validity.

Within the computational research effort, prioritize the actual learning algorithms.

An exceptionally detailed environment is of limited value if the learner remains a basic hand-designed search procedure.


============================================================
PART XVIII. DELIVERABLES AND RESEARCH DISCIPLINE
============================================================

## 70. Maintain persistent research memory

Maintain a durable record of:

- Experiments attempted.
- Hypotheses tested.
- Positive findings.
- Negative findings.
- Implementation bugs.
- Corrections.
- Rejected candidate algorithms.
- Unresolved questions.
- Computational budgets.
- Promising next directions.

Avoid repeating experiments without a justified reason.

If you discover a flaw in a previous experiment, correct it at the source.

Record both the original and corrected result.

Preserve checkpoints that would be expensive to regenerate.

Make long experiment runs resumable.

Provide a single reproducible command for the integrated smoke test and commands for the larger experiments.


## 71. Required outputs

I want:

1. The complete implemented research system.

2. The physics environment generators and numerical tests.

3. The actual neural network training laboratory.

4. The world-learning algorithms.

5. The trainable meta-learning algorithms.

6. The autonomous representation-discovery mechanism.

7. The recursive improvement procedure.

8. The mechanism and algorithm hypothesis ledgers.

9. A machine-readable experiment-results table.

10. Learning curves across interaction budgets.

11. Learning curves across previous-world experience.

12. Transfer matrices between domains.

13. Computation and memory accounting.

14. A parent-child history of candidate algorithm modifications.

15. Evidence showing which improvements were autonomously discovered.

16. A matched-target evaluation of successive improvers.

17. Reproducible commands and tests.

18. A clear account of negative findings and remaining limitations.

For several individual experiments, provide readable discovery traces showing:

- What the learner initially predicted.
- What alternative explanations existed.
- Which experiment it selected.
- What each explanation predicted.
- What actually happened.
- How its understanding changed.
- Whether it invented a new representation.
- Whether the discovery helped in another world.

For recursive improvement, provide traces showing:

- What limitation the improver identified.
- Which modification it generated.
- Why that modification was selected according to its measured policy.
- What happened experimentally.
- Which modifications were rejected.
- Which were retained.
- How the next generation's actual decisions changed.

Use logged evidence.

Do not invent post-hoc narratives about what the learner was thinking.


## 72. Required final scientific distinctions

Report independent conclusions about:

1. Can the system learn unfamiliar world mechanisms?

2. Can it choose more informative experiments?

3. Can it extract more knowledge from identical evidence?

4. Can it autonomously discover reusable representations?

5. Does its learning efficiency increase with previous experience?

6. Does this improvement transfer between unfamiliar mechanism families?

7. Does simulation training improve actual ML research?

8. Can the learner discover useful changes to its own learning procedure?

9. Can it improve the procedure through which it generates those changes?

10. Do improvements continue across successive generations?

11. Does it outperform conventional training methods after counting total computation?

12. What evidence supports eventual orders-of-magnitude efficiency gains?

13. What evidence argues against the central research hypothesis?

Be explicit about which claims are established, suggestive, unsupported or falsified under the tested conditions.


============================================================
PART XIX. RELEVANT RESEARCH DIRECTIONS
============================================================

Use relevant literature to inform implementation decisions where necessary.

Particularly relevant starting points include:

Human-Level Reinforcement Learning through Theory-Based Modeling,
Exploration, and Planning:
https://arxiv.org/abs/2107.12544

DreamCoder:
https://arxiv.org/abs/2006.08381

TabPFN:
https://arxiv.org/abs/2207.01848

Human-Timescale Adaptation in an Open-Ended Task Space:
https://arxiv.org/abs/2301.07608

Alchemy:
https://arxiv.org/abs/2102.02926

Deep Adaptive Design:
https://arxiv.org/abs/2103.02438

Learning to Explore via Meta-Policy Gradient:
https://proceedings.mlr.press/v80/xu18d.html

Learning Active Learning from Data:
https://proceedings.neurips.cc/paper/2017/hash/8ca8da41fe1ebc8d3ca31dc14f5fc56c-Abstract.html

DiscoverPhysics:
https://arxiv.org/abs/2605.26087

Model Discovery Agent:
https://arxiv.org/abs/2608.09696

Learning to Learn Experiential Knowledge:
https://arxiv.org/abs/2612.06319

Children, but not language models, show accelerating returns in word learning:
https://arxiv.org/abs/2608.17120

AutoML-Zero:
https://proceedings.mlr.press/v119/real20a

DiscoRL:
https://google-deepmind.github.io/disco_rl

Darwin Godel Machine:
https://arxiv.org/abs/2505.22954

Hyperagents:
https://arxiv.org/abs/2603.19461

Recursive Self-Improvement of AI Research Agents:
https://arxiv.org/abs/2609.26457

Waiting for Godel:
https://arxiv.org/abs/2612.06167

RSI4S-Bench:
https://arxiv.org/abs/2612.10785

Continual AutoResearch:
https://arxiv.org/abs/2611.05108

LCBench:
https://github.com/automl/LCBench

Use these as starting points, not as constraints on your own research.

Verify important claims directly before relying on them.

Do not spend the entire session undertaking another literature review.

Prioritize implementation and empirical discovery.


============================================================
PART XX. FINAL INSTRUCTION
============================================================

The underlying ambition is radical.

I am interested in discovering whether we can produce intelligence through a fundamentally different learning paradigm from contemporary large-scale language model pretraining.

I want to understand whether a system can become increasingly intelligent by:

    Discovering unfamiliar physical laws.

    Learning the process of scientific discovery.

    Inventing increasingly useful representations.

    Becoming more efficient at acquiring knowledge.

    Applying that ability to actual AI research.

    Discovering improved learning algorithms.

    Incorporating those improvements into itself.

    Becoming better at conducting further research.

I want these mechanisms to interact in a single research system.

I do not want the physics experiments, meta-learning experiments and recursive improvement experiments to become three disconnected projects that never exchange learned information.

The strongest experiment would demonstrate the entire causal feedback loop:

    Physics experience
        improves scientific experimentation.

    Improved experimentation
        improves neural network research.

    Improved neural network research
        produces a better learning mechanism.

    The better learning mechanism
        improves acquisition of unfamiliar physical laws.

    The improved learner
        becomes better at generating subsequent improvements.

Whether this is achievable remains an open scientific question.

I want us to investigate it seriously and with intellectual honesty.

Do not artificially constrain your thinking to the specific examples I have provided.

Use them as concrete engineering starting points.

If you discover a fundamentally better architectural direction, explain the technical reasoning, implement it, compare it against the existing approaches and follow the evidence.

Maintain substantial diversity in the hypotheses you explore.

Do not terminate merely because several approaches fail.

If a resource constraint prevents a particular experiment, pursue the remaining independent experiments, investigate a cheaper implementation, preserve checkpoints and document what is genuinely blocked.

Do not falsely claim completion when key mechanisms remain unimplemented.

Do not return only a roadmap, a list of suggestions or another proposal.

Begin by inspecting the existing implementations and experimental findings.

Then immediately begin building and testing the smallest complete integrated system.

Proceed through actual experimentation, measurement, failure analysis, hypothesis generation and iteration.

The objective is to discover something genuinely new about how intelligence can learn more efficiently.
