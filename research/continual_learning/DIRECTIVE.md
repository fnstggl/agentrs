# Operator directive (verbatim; Parts 1-6 received 2026-12-08, Part 7 received 2026-12-10)

## Part 1 — CAM Continual Learning Research Initiative: Toward Zero Catastrophic Forgetting

1. Primary research objective
Undertake an extensive, first-principles research and engineering initiative to fundamentally solve catastrophic forgetting and persistent plasticity in CAM (Causal Action Model).
The objective is to construct an architecture that can continuously acquire knowledge through experience, integrate that knowledge into its actual neural weights, preserve previously acquired capabilities, and progressively improve its ability to solve novel problems over an extremely long learning horizon.
We are not primarily trying to build a RAG system, an episodic database, an improved context window, or a conventional agent with a skill library.
These mechanisms may be useful components, but the central objective is genuine cumulative parametric learning.
Treat this as an open machine learning research problem, not a predetermined engineering implementation. Challenge every architectural assumption, including those in this prompt.
The highest-priority objectives are:

1. Eliminate catastrophic forgetting wherever mathematically possible.
2. Preserve the ability to learn indefinitely.
3. Enable positive forward and backward knowledge transfer.
4. Learn reusable causal mechanisms and representations from experience.
5. Minimize unnecessary parameter growth.
6. Ensure that learned knowledge survives complete process restarts.
7. Demonstrate learning through independently verifiable experiments.

We are willing to accept an expandable architecture if this is fundamentally necessary. Fixed parameter count is less important than cumulative intelligence, although parameter growth, active computation, persistent storage and training costs must all be measured.

2. Audit the existing CAM architecture
Before modifying CAM, inspect the existing agentrs repository, including CAM, Superlearner, Crucible, model-based baselines, training pipelines, memory implementations, model checkpoints, evaluation harnesses and previous experimental results.
Identify exactly:

* Which components currently have trainable weights.
* Which weights actually change in response to experience.
* Whether current learning is parametric, episodic, contextual or a combination.
* How gradients propagate through the model.
* How state representations, action representations, effect models, policies and value estimators interact.
* Whether representation drift invalidates previously acquired knowledge.
* Whether memory retrieval contributes measurable improvements beyond matched baselines.
* Whether current evaluators independently verify outcomes.
* Whether previous continual-learning experiments demonstrated retention on genuinely held-out tasks.
* Whether CAM loses plasticity over extended training.
* Whether existing experiments inadvertently provide privileged task information.

Do not assume existing documentation accurately describes executable behavior.
Inspect actual code, checkpoint contents, training logs and evaluator implementations.
Preserve all existing work. Conduct this initiative in a separate research branch and isolated experimental environment. Do not modify production or live-agent behavior.

3. Exhaustive literature investigation
Conduct a substantial literature review spanning classical connectionist networks, modern deep learning, reinforcement learning, biological learning theories, mathematical learning theory, language models, modular neural networks and test-time learning.
Use Google Scholar, Semantic Scholar, arXiv, OpenReview, PMLR, NeurIPS, ICML, ICLR, Nature, IEEE and ACM publications, as available.
Search backward through citations and forward through papers citing important work.
Read methods, proofs, limitations, appendices and experimental protocols rather than relying only on abstracts.
Prioritize papers investigating:

Foundational mechanisms
* McCloskey and Cohen, Catastrophic Interference in Connectionist Networks, 1989.
* French, Catastrophic Forgetting in Connectionist Networks.
* McClelland, McNaughton and O'Reilly, Complementary Learning Systems, 1995.
* Knoblauch et al., Optimal Continual Learning Has Perfect Memory and Is NP-hard, ICML 2020.
* Doan et al., A Theoretical Analysis of Catastrophic Forgetting through the NTK Overlap Matrix, 2021.
* Evron et al., How Catastrophic Can Catastrophic Forgetting Be in Linear Regression?, 2022.
* Order Parameters and Phase Transitions of Continual Learning in Deep Neural Networks, 2026.

Synaptic and functional preservation
* Elastic Weight Consolidation.
* Synaptic Intelligence.
* Memory Aware Synapses.
* Learning without Forgetting.
* Functional Regularisation for Continual Learning with Gaussian Processes.
* Functional Regularisation of the Memorable Past.
* Orthogonal Gradient Descent.
* Orthogonal Weight Modification.
* Gradient Projection Memory.
* O-LoRA.
* Gradient Episodic Memory and A-GEM.
* Continual Learning via Self-Probe Gradients.

Replay and consolidation
* Deep Generative Replay.
* Brain-Inspired Replay.
* CLEAR.
* Dark Experience Replay and DER++.
* Maximally Interfered Retrieval.
* GDumb.
* Meta-Experience Replay.
* Simple and Scalable Strategies to Continually Pre-train Large Language Models.
* Revisiting Replay and Gradient Alignment for Continual Pre-Training of Large Language Models.

Architectural isolation and expansion
* Progressive Neural Networks.
* PackNet.
* Hard Attention to the Task.
* Dynamically Expandable Networks.
* Local Module Composition.
* Learning to Prompt and DualPrompt.
* Compositional lifelong learning.
* Sparse mixture-of-experts continual learning.
* CoPE and related probe-guided expansion approaches.

Exact and analytic continual learning
* ACIL: Analytic Class-Incremental Learning with Absolute Memorization and Privacy Protection.
* RanPAC: Random Projections and Pre-trained Models for Continual Learning.
* Recursive least squares.
* Online ridge regression.
* Follow-The-Leader algorithms.
* Online convex optimization.
* Bayesian continual learning.
* Sufficient-statistic representations.
* Kernel recursive learning.
* Online nonparametric models.
* Exact null-space-constrained learning.

Persistent plasticity
* Loss of Plasticity in Deep Continual Learning, Nature 2024.
* Continual Backpropagation.
* The Dormant Neuron Phenomenon in Deep Reinforcement Learning.
* ReDo.
* The Primacy Bias in Deep Reinforcement Learning.
* Loss of Plasticity in Continual Deep Reinforcement Learning.

Continual reinforcement learning and world models
* Continual Reinforcement Learning by Planning with Online World Models, ICML 2025.
* The Effectiveness of World Models for Continual Reinforcement Learning.
* A Survey of Continual Reinforcement Learning.
* Continual World.
* Successor Features and Generalized Policy Improvement.
* Policy Consolidation for Continual Reinforcement Learning.
* Compositional dynamics models.
* Invariant causal mechanisms and causal representation learning.

New neural architectures
* Titans: Learning to Memorize at Test Time.
* Nested Learning: The Illusion of Deep Learning Architectures.
* Hope and Continuum Memory Systems.
* Self-Adapting Language Models (SEAL).
* Learned optimizers.
* Hypernetworks.
* Meta-learning for continual learning.
* Test-time training.
* Neural associative memory.
* Voyager and executable skill accumulation.
* When Does Continual Learning Require Learning?

Expand this list substantially based on citation traversal and recent literature through the date of execution.
For every important paper, record:

* Full citation and verified source.
* Exact problem formulation.
* Architectural mechanism.
* Mathematical guarantees and assumptions.
* Whether parameters are actually updated.
* Whether task identity is available.
* Whether historical data must be stored.
* Whether parameter count grows.
* What experiments support the claims.
* Which conditions cause the method to fail.
* Relevance to CAM.
* Available implementations and reproducibility status.

Distinguish peer-reviewed findings, preprints, theoretical results, empirical observations and our own hypotheses.
Do not describe a method as achieving zero forgetting unless this is established under explicit conditions.

4. Investigate existing repositories
Inspect and reproduce relevant implementations where practical:
https://github.com/sail-sg/ContinualBench
https://github.com/McDonnell-Research-Lab/RanPAC
https://github.com/shibhansh/loss-of-plasticity
https://github.com/Continual-Intelligence/SEAL
https://github.com/GMvandeVen/continual-learning
https://github.com/ContinualAI/continual-learning-baselines
https://github.com/google-research/l2p
https://github.com/yyy24601/awesome-continual-learning
Find official implementations of ACIL, OGD, GPM, CLEAR, PackNet, Local Module Composition, Titans, Nested Learning and other relevant methods.
Record exact repository revisions, dependencies, licenses and reproduction instructions.
Use these implementations to understand actual algorithms and establish strong baselines. Do not assume that the papers' results automatically transfer to CAM.

5. Develop a mathematical theory of forgetting
Develop a rigorous first-principles decomposition of catastrophic forgetting.
Investigate:

* Gradient interference.
* Parameter sharing.
* Higher-order curvature effects.
* Representation drift.
* Routing degradation.
* Loss of plasticity.
* Saturation of protected parameter subspaces.
* Optimizer-state dynamics.
* Distribution shifts.
* Bootstrapping error in reinforcement learning.
* Changing state visitation distributions.
* Insufficient representational capacity.
* Information-theoretic limitations of finite persistent state.

Derive the circumstances under which previously learned functions can be preserved exactly.
For a model f(x; theta), investigate preserving historical outputs through Jacobian null-space constraints.
Distinguish first-order preservation in nonlinear networks from exact functional preservation in linear or structurally isolated networks.
Investigate conditions under which the system has sufficient remaining capacity to learn new information without altering old functions.
Derive what information must be retained to reproduce a jointly trained model incrementally.
Develop explicit counterexamples demonstrating when fixed-size, perfect continual learning is impossible.
Do not confuse preserving old knowledge with preserving incorrect predictions that should be revised in light of new evidence.

6. Research architecture A: Exact analytic continual learning
Implement a modular analytic continual learner using recursive least squares, sufficient statistics and stable numerical linear algebra.
For a fixed feature representation z = phi(s, a), maintain:
A = lambda * I + sum(z z^T)
B = sum(z y^T)
W = solve(A, B)
Verify that incremental updates produce the same solution as joint ridge regression over all historical samples, within justified numerical tolerance.
Investigate stable Cholesky, square-root and recursive formulations.
Track numerical conditioning, memory use, computational complexity and long-horizon accumulation error.
Apply these learners to:

* State transition prediction.
* Action outcome prediction.
* Reward prediction.
* Causal effect estimation under identifiable interventions.
* Uncertainty estimation.
* Skill applicability prediction.

Reproduce the key ideas from Continual Reinforcement Learning by Planning with Online World Models before developing more elaborate modifications.
Evaluate whether a continually updated analytic world model paired with planning can outperform CAM's existing learning mechanisms on matched controlled benchmarks.
Investigate local analytic modules, random nonlinear feature maps and sparse representations.
Explicitly quantify the quadratic memory requirements of covariance matrices.

7. Research architecture B: Expandable, protected neural knowledge
Implement a modular neural architecture in which previously learned computational pathways can be made immutable and new knowledge can be acquired through additional trainable modules.
Investigate:

* Frozen feature banks.
* Sparse neural experts.
* Low-rank parameter modules.
* Hierarchical residual networks.
* Protected subnetworks.
* Functional routing.
* Dynamic expert allocation.
* Composition of multiple existing modules.
* Reusable causal mechanisms.

Do not allocate a separate expert for every individual task or experience unless the evidence shows that it is necessary.
Investigate whether tasks can be decomposed into shared underlying mechanisms.
Ensure that protected pathways include preprocessing, normalization statistics, encoder versions, routing dependencies, action semantics and relevant execution state.
A frozen module does not constitute exact behavioral retention if another component can change its inputs or prevent it from being selected.
Establish a formal retention invariant for immutable pathways.
Test both oracle routing and learned task-agnostic routing. Never report oracle-routing performance as ordinary end-to-end performance.

8. Research architecture C: Safe shared weight updates
Implement and compare constrained neural weight updates.
For each proposed update:

1. Estimate its effect on newly observed experiences.
2. Estimate its interference with historical capabilities.
3. Project updates into protected null spaces where appropriate.
4. Use functional preservation and replay constraints.
5. Apply trust-region or line-search mechanisms.
6. Evaluate the candidate update before committing it.
7. Reject, reduce or isolate destructive updates.

Implement several approaches, including GEM, A-GEM, OGD, GPM, EWC and direct functional-preservation constraints.
Inspect the actual parameter displacement produced by adaptive optimizers. Projecting the raw gradient alone may not constrain the final Adam or momentum update.
Measure saturation of protected subspaces over time.
If new knowledge cannot be incorporated without violating retention constraints, allocate new capacity rather than silently destroying old knowledge.
Separate mathematically guaranteed invariants from empirical regression checks.

9. Research architecture D: Expandable analytic representations
Investigate a hybrid architecture in which a neural feature representation grows over time and analytic weights continuously integrate new experiences.
This is a central research hypothesis.
If new features are introduced, historical sufficient statistics will generally not contain the corresponding historical feature activations or cross-covariances.
Do not assume that zero-padding old statistics preserves joint-training equivalence.
Research possible solutions:

* Backfilling newly discovered features over archived experiences.
* Immutable feature groups with independent analytic heads.
* Exact protected residual modules.
* Structured or sparse cross-covariance representations.
* Carefully bounded approximations.
* Compositional mechanism discovery.
* Versioned representation migration.

Derive which methods provide exact guarantees, which only provide approximation guarantees, and which depend entirely on empirical validation.
Test whether expandable analytic representations can substantially increase nonlinear expressivity while retaining the cumulative learning properties of exact analytic models.

10. Research architecture E: Persistent plasticity
Implement Continual Backpropagation and ReDo-style neuron recycling in experimental trainable modules.
Measure:

* Dormant neuron fraction.
* Effective representation rank.
* Gradient norms.
* Parameter magnitude.
* Feature diversity.
* Fresh-task adaptation speed.
* Learning-curve area under the curve.
* Utility of previously trained units.

Do not recycle protected knowledge pathways based only on their utility to current tasks.
Investigate allocating renewable exploratory capacity that remains trainable while other computational paths are protected.
Compare periodic reset, selective recycling, optimizer reset, capacity expansion and controlled feature replacement.
Ensure that an architecture cannot pass simply by freezing all its parameters.

11. Research architecture F: Multi-timescale learning and consolidation
Investigate complementary learning systems and nested learning.
Design learning loops with distinct update frequencies:

* Immediate updates to analytic and episodic memory.
* Intermediate updates to trainable neural mechanism modules.
* Slower consolidation of reusable representations.
* Protected reference pathways and versioned capabilities.

Store original experiential evidence separately from model-generated interpretations.
Where permitted, retain an append-only history of transitions, observations, verified outcomes, predictions and training provenance.
Research how recurring experiences can be distilled into reusable parametric causal knowledge.
Investigate merging redundant modules without degrading capabilities.
Never delete the only functioning representation of a previously learned capability merely because a candidate compressed model performs well on its training examples.
Require independent validation and retain a reversible path.
Distinguish retention of old snapshots from actual end-to-end access to old capabilities.

12. Research architecture G: Cumulative causal world modeling
Investigate whether catastrophic forgetting can be reduced by learning reusable world mechanisms rather than independently optimizing policies for individual tasks.
Represent transition mechanisms with modular functions:
s_next[j] = f_j(parents_j, action, noise)
Investigate:

* Causal structure learning.
* Invariant mechanism discovery.
* Intervention-based effect identification.
* Compositional planning.
* Uncertainty-aware action selection.
* Task-independent world modeling.
* Successor features.
* Generalized policy improvement.
* Novel objective generalization.

Use controlled environments with known causal structure and randomized interventions to distinguish genuine causal learning from predictive association.
The goal is to learn mechanisms that transfer to objectives CAM has never encountered.
Measure whether model growth correlates more strongly with the number of independent mechanisms than the number of experienced tasks.

13. Build rigorous benchmark environments
Construct a benchmark ladder progressing from simple mathematical problems to complex agentic environments.
Stage 1: Independent random facts and exact linear regression.
Stage 2: Multiple compatible and incompatible regression tasks.
Stage 3: Nonlinear functions with shared and distinct underlying mechanisms.
Stage 4: Continual supervised learning with task boundaries removed.
Stage 5: Controlled sequential decision processes with known transition dynamics.
Stage 6: Compositional causal worlds with unseen task combinations.
Stage 7: ContinualBench and established continual reinforcement learning environments.
Stage 8: Audited Crucible environments with independent outcome verification.
Stage 9: Long-horizon, partially observable simulated environments with changing mechanisms and repeated opportunities for transfer.
Do not begin by attempting uncontrolled internet deployment. Prove the learning architecture in reproducible, controlled environments.
Include task recurrence, delayed outcomes, distribution drift, contradictory observations, changing causal mechanisms and independent random information.
Test learning streams of at least 100 sequential task shifts, progressing toward 1,000 and 10,000 as computationally practical.

14. Establish strong baselines
At minimum, compare:

* Sequential fine-tuning.
* Frozen network.
* Frozen network with episodic retrieval.
* Joint training on all historical data.
* Naive experience replay.
* Prioritized and interference-aware replay.
* CLEAR.
* DER or DER++.
* EWC.
* GEM and A-GEM.
* Gradient projection methods.
* Analytic incremental learning.
* Progressive neural networks.
* Unconstrained expandable experts.
* Continual backpropagation.
* Existing CAM.
* Existing model-based CAM baselines.
* Proposed hybrid architectures.

Match environment interactions, training compute, data access and persistent memory budgets wherever possible.
Where resources cannot be matched simultaneously, report the actual Pareto frontier rather than making misleading comparisons.
Use multiple random seeds, held-out streams and confidence intervals.
Report negative results.

15. Define forgetting and cumulative intelligence rigorously
Record a complete performance matrix R[t, i], representing performance on task i after training through time t.
Measure:

* Average performance.
* Backward transfer.
* Forward transfer.
* Per-task forgetting.
* Worst-case forgetting.
* Retention relative to the best previously demonstrated performance.
* Retention relative to joint training.
* Adaptation sample efficiency.
* Long-horizon plasticity.
* Unseen-task generalization.
* Task-agnostic routing accuracy.
* Total parameter count.
* Active parameter count.
* Total persistent memory.
* Training FLOPs and wall-clock time.
* Inference cost.
* Storage and memory bandwidth.
* Growth as a function of experience and independent mechanism count.

Do not use only average retention, since it can conceal catastrophic loss of rare skills.
Evaluate each previously learned capability separately.
Implement independent evaluation where feasible.
Maintain sealed test tasks and distinct development and final evaluation sets.
Do not repeatedly tune the model against the final sealed tests.

16. Prove that the learning is parametric
Require the following experiments:

1. Train CAM on an experience stream.
2. Save the learned model.
3. Completely terminate the training and inference processes.
4. Reload the learned weights in a fresh process.
5. Evaluate previous capabilities.
6. Evaluate transfer to unseen tasks.
7. Repeat evaluation with external episodic retrieval disabled.
8. Compare against the original frozen checkpoint.
9. Independently verify which neural parameters changed.

Also evaluate the full memory-enabled system separately.
Do not count additional learning updates, accumulated trajectories, checkpoint size or stored memories as evidence that intelligence has improved.
The system must demonstrate measurable behavioral or predictive capability improvements.

17. Provisional acceptance criteria
For analytically tractable components, establish mathematical or numerical equivalence to the appropriate cumulative training objective.
For immutable neural pathways, demonstrate exact or deterministically equivalent behavior under unchanged inputs and dependencies.
For complex task-agnostic continual learning, initially target:

* Mean previously acquired task degradation below 0.5 percentage points.
* Worst-task degradation below 2 percentage points.
* Positive statistically supported forward transfer.
* Sustained adaptation performance at least 95% of a matched freshly initialized learner.
* Sublinear parameter growth on structured compositional task sequences.
* Reliable persistence after process restart.

Treat these as initial research thresholds, not proof of universal zero forgetting.
Investigate stricter criteria and explicitly report uncertainty.
If empirical or mathematical requirements are not met, describe the actual failure rather than declaring success.

18. Implementation priorities
Do not immediately build a massive hybrid system combining every method.
Proceed in order:
Phase 1: Audit existing CAM and establish reliable learning metrics.
Phase 2: Reproduce exact analytic continual learning and the online world model baseline.
Phase 3: Implement protected neural modules and formally test isolation.
Phase 4: Implement expandable analytic representations.
Phase 5: Investigate task-agnostic routing and compositional mechanism discovery.
Phase 6: Add constrained shared-weight learning and replay.
Phase 7: Add persistent plasticity and consolidation.
Phase 8: Scale the strongest experimentally supported architecture.
At each phase, compare against simple baselines before introducing additional complexity.
If the evidence favors a substantially different architecture from the one proposed here, pursue the stronger direction.

19. Research deliverables
Maintain a dedicated research directory containing:

* A comprehensive literature review.
* A machine-readable paper and repository index.
* A first-principles mathematical analysis.
* Explicit impossibility results and assumptions.
* Architectural design alternatives.
* Reproducible implementations.
* Independent evaluators.
* Experiment manifests.
* Complete result tables.
* Learning and forgetting curves.
* Parameter and storage scaling analysis.
* Failure-mode analysis.
* Ablation experiments.
* Exact checkpoint and code revision references.
* A final scientific report.

Every result must be tied to an actual executed experiment or clearly identified mathematical argument.
Distinguish planned experiments from completed experiments.
Make the implementation sufficiently modular that subsequent researchers can test competing learning rules without rewriting the entire environment.
Respect existing sandbox boundaries, safety controls, credentials and production deployment restrictions. Keep experimental self-modification limited to authorized research models and environments.

20. Ultimate research question
We are trying to discover whether a neural intelligence can learn in a fundamentally cumulative manner.
Can CAM preserve everything useful that it has already learned, continuously acquire additional parametric knowledge, discover reusable abstractions, compose previous mechanisms into new capabilities, and sustain this process over thousands or millions of experiences?
If this is impossible in full generality, identify the exact assumptions and limitations.
Then find the architecture that approaches the objective most closely in structured, complex, open-ended environments.
Prioritize genuine scientific progress over confirming the proposed architecture. Begin with research, mathematical analysis, auditing and decisive baseline experiments, and continue into implementation based on the evidence.

## Part 2 — Autonomous multi-agent research organization

Spin up as many parallel research agents and subagents as necessary to investigate this problem at extraordinary depth. Do not artificially constrain the investigation to a single agent, a single architectural hypothesis, or a predetermined number of research directions.
Treat this initiative as a coordinated machine learning research laboratory.
Allocate available computational resources intelligently. Spawn additional agents whenever an unresolved question warrants independent investigation. Agents should be empowered to identify promising new research directions and recursively delegate specialized investigations where useful.

1. Independent research teams
Establish specialized research teams covering, at minimum:

* Mathematical foundations: Information theory, optimization, functional preservation, learning theory, impossibility results and formal guarantees.
* Literature discovery: Extensive citation traversal across decades of continual-learning research, including recent and obscure papers.
* Analytic learning: Exact incremental optimization, sufficient statistics, recursive least squares, Bayesian learning and nonlinear feature expansion.
* Neural architecture discovery: Fundamentally new architectures that structurally eliminate or minimize destructive interference.
* Modular intelligence: Expandable networks, sparse experts, compositional computation, parameter isolation and task-agnostic routing.
* Biological intelligence: Synaptic consolidation, complementary learning systems, neurogenesis, hippocampal replay and biological mechanisms of lifelong learning.
* Persistent plasticity: Dormant neurons, representation collapse, continual backpropagation and renewable learning capacity.
* Continual reinforcement learning: World models, planning, causal mechanisms, experience accumulation and long-horizon behavioral retention.
* LLM continual learning: Parametric knowledge acquisition, continual pretraining, test-time learning, nested learning and self-modifying architectures.
* Repository investigation: Inspect and reproduce existing open-source implementations.
* CAM architecture audit: Understand the current system at the implementation level and identify its fundamental learning limitations.
* Experimental design: Construct decisive benchmarks, strong baselines and independent evaluators.
* Computational efficiency: Investigate parameter growth, memory complexity, sparsity, training costs and scalable consolidation.
* Adversarial scientific review: Independently challenge mathematical claims, experimental conclusions and architectural assumptions.

These are starting research teams, not a limit. Create additional teams as new questions emerge.

2. Independent architectural discovery
Before allowing agents to converge on a common architecture, assign multiple independent teams to design their own solutions from first principles.
Do not initially bias these teams toward the proposed hybrid analytic and modular architecture.
Encourage radically different hypotheses, including approaches that depart from conventional backpropagation, transformers, fixed neural networks and standard representations of knowledge.
Ask each team to independently answer:

* What fundamentally causes catastrophic forgetting?
* Can knowledge be represented in a way that makes learning inherently additive?
* Can nonlinear neural computations be updated with exact functional preservation?
* Can an intelligence accumulate knowledge without requiring proportional parameter growth?
* Can new capabilities emerge through composition rather than additional memorization?
* Can representations themselves evolve without invalidating previously learned knowledge?
* What would an architecture designed from scratch for indefinite learning look like?
* Are there mathematical structures from outside conventional machine learning that could fundamentally change the problem?

Require each team to develop its strongest architectural proposal, mathematical justification, failure analysis and experimental predictions.

3. Structured research deliberation
Organize multiple rounds of scientific deliberation.
Round 1: Independent discovery — agents investigate the literature and formulate hypotheses independently.
Round 2: Cross-examination — agents review competing proposals, identify weaknesses, challenge assumptions and propose mathematical counterexamples.
Round 3: Architectural synthesis — combine genuinely complementary mechanisms. Reject unnecessary complexity and unsupported claims.
Round 4: Adversarial review — assign independent agents to actively attempt to disprove the strongest proposed architectures.
Round 5: Experimental falsification — implement competing approaches and test them against decisive benchmarks designed to expose their limitations.
Round 6: Evidence-driven revision — use experimental results to revise architectural hypotheses, spawn new research investigations and design stronger experiments.
Repeat this process as warranted by the evidence and available resources.
Do not converge prematurely merely because several agents agree. Scientific consensus among agents is not a substitute for mathematical proof or independently reproducible experimental evidence.

4. Explore unconventional research directions
Explicitly investigate potentially relevant ideas outside the mainstream continual-learning literature, including: associative and content-addressable neural memory; modern Hopfield networks; kernel methods and reproducing kernel Hilbert spaces; Gaussian processes; sparse distributed representations; hyperdimensional computing and vector symbolic architectures; tensor-product representations; neural tangent kernels; constructive neural networks; neuroevolution and developmental architectures; program synthesis and neural-symbolic learning; minimum description length and algorithmic information theory; compression-based abstraction discovery; nonparametric Bayesian models; functional programming and persistent data structures; distributed systems and transactional consistency; error-correcting representations; information geometry; dynamical systems and attractor networks; predictive coding; equilibrium propagation; local learning rules; Hebbian and anti-Hebbian learning; self-organizing neural architectures; learned optimizers and meta-learning.
Investigate whether combining ideas from these fields reveals architectural possibilities that conventional continual-learning research has overlooked.

5. Maintain a shared research knowledge base
Create a persistent research knowledge base accessible to every research agent. Maintain structured records of: papers and verified citations; mathematical derivations; architectural proposals; supporting and contradictory evidence; open research questions; experimental predictions; implementations; completed experiments; failed experiments; disagreements between researchers; unresolved theoretical limitations.
Every research claim should be traceable to its source, proof or experimental evidence.
Deduplicate investigations where appropriate, while intentionally preserving independent replication of important findings.
Use separate branches or worktrees for parallel implementations to prevent agents from overwriting one another's work.

6. Independent verification
Separate the agents developing architectures from the agents evaluating them.
Evaluation agents should actively search for: hidden catastrophic forgetting; task-label leakage; benchmark overfitting; memorization masquerading as generalization; external retrieval masquerading as parametric learning; unreported parameter or storage growth; invalid mathematical assumptions; weak baselines; unfair computational comparisons; loss of plasticity; routing failures; cherry-picked results; incorrect or hallucinated citations.
Require independent reproduction of major experimental findings before accepting them.
Do not allow an implementation team to unilaterally declare its own architecture successful.

7. Research leadership and resource allocation
The coordinating agent should continuously assess which investigations have the highest expected scientific value.
Allocate additional agents and computational resources to promising research directions. Terminate or deprioritize approaches that have been convincingly falsified, and document why.
Avoid redundant activity that produces no additional scientific insight. Prioritize experiments that distinguish competing hypotheses.
Maintain explicit resource accounting and respect authorized computational budgets.
Do not measure progress by the number of agents spawned, papers collected, lines of code written, experiments launched or hours consumed.
Measure progress by: new mathematical insights; stronger retention guarantees; demonstrated parametric learning; reduced destructive interference; persistent plasticity; improved generalization; efficient knowledge growth; independently verified experimental results.
The coordinating agent is responsible for synthesizing the strongest findings into a coherent research direction while preserving meaningful dissent and uncertainty.

8. Overall research mandate
Do not treat this as an ordinary software engineering assignment.
We are attempting to address a fundamental unsolved problem in artificial intelligence: constructing a neural intelligence whose capabilities accumulate through experience without catastrophically destroying previously acquired knowledge.
Be ambitious enough to question the fundamental design of contemporary neural networks.
Do not assume that the correct solution already exists in the literature. Use existing research as the foundation for discovering potentially novel learning mechanisms and architectures.
If conventional neural architectures are fundamentally unsuitable, investigate alternatives.
If fixed-size architectures impose unavoidable limitations, investigate efficient expansion.
If gradient descent inherently creates destructive interference under certain conditions, investigate fundamentally different learning operators.
Continue through literature investigation, mathematical reasoning, independent deliberation, implementation, experimental falsification and architectural revision within the authorized research environment and computational budget.
The ultimate deliverable is not simply a working implementation. It is the strongest scientifically defensible architecture we can discover for cumulative, persistent, experiential intelligence.

## Part 3 — operator follow-up (2026-12-08, verbatim)

for reference, the newer ones weve been working on (CAM live) may be the better place to start unless you strongly believe in a different one

### Additional priority research direction: High-dimensional interference-free neural knowledge
Establish a substantial independent research initiative investigating whether extremely rich, sparse, hierarchical latent representations can fundamentally reduce or eliminate catastrophic forgetting without requiring continual proportional parameter growth.
Do not assume that the expandable modular architecture previously proposed is optimal.
Investigate whether knowledge can instead be stored in a shared, high-dimensional neural space using mathematically protected update operations, controlled superposition, sparse addressing, compositional representations and analytic continual learning.
Prioritize the following additional papers and research areas:

* The Ideal Continual Learner: An Agent That Never Forgets, ICML 2023.
* Meta FAIR: Memory Layers at Scale, ICML 2025.
* Product Key Memory.
* Anthropic: Toy Models of Superposition.
* Anthropic: Superposition, Memorization, and Double Descent.
* Superposition of Many Models into One, 2019.
* RanPAC.
* Orthogonal Weight Modification.
* Hyperdimensional Computing.
* Vector Symbolic Architectures.
* Tensor Product Representations.
* Sparse Distributed Memory.
* Modern Hopfield Networks.
* Sparse autoencoders and disentangled feature representations.
* Minimum Description Length.
* Compositional and hierarchical representation learning.
* Google Nested Learning, Titans and Hope.

Inspect Meta's official implementation:
https://github.com/facebookresearch/memory
Spawn independent research agents to investigate radically different combinations of these mechanisms.
Fundamental questions

1. Can we construct nonlinear neural representations where new knowledge occupies previously unused or functionally compatible subspaces?
2. Can exact null-space learning operations be applied to hierarchical neural memory architectures while retaining sufficient plasticity?
3. Can we use latent spaces of 4,096, 16,384, 65,536 or substantially more dimensions without proportional increases in trainable parameters?
4. Can sparse representations and structured feature expansions significantly increase representational capacity?
5. Can neural superposition be controlled mathematically so that learning a new concept does not destructively interfere with previously learned concepts?
6. Can high-dimensional associative memory be integrated directly into trainable neural weights rather than implemented as external text retrieval?
7. Can previously acquired neural computations be preserved exactly while shared representations continue to evolve?
8. Can repeated experiences be compressed into reusable causal mechanisms such that parameter growth tracks novel information rather than experience count?
9. Can multiple levels of latent abstraction enable knowledge acquired in one domain to transfer into entirely different domains?
10. Can we construct a learning operator with provable retention invariants for protected computations?

Experimental requirements
Implement and compare multiple independent architectural hypotheses, including:

* Fixed-size analytic memory with high-dimensional random nonlinear features.
* Sparse neural memory with protected parameter slots.
* Context-dependent superposition of learned weights.
* Exact null-space-constrained neural learning.
* Hierarchical compositional latent representations.
* Expandable latent feature spaces.
* Multi-timescale nested learning.
* Hybrid architectures combining these mechanisms.

Measure retention, interference, plasticity, forward transfer, representation capacity, routing accuracy, active computation and total persistent memory.
Investigate what happens as each representation approaches saturation.
Distinguish the number of possible latent representations from the amount of information that can be durably stored and accurately retrieved.
Develop mathematical bounds and experimentally test them.
Explicitly investigate the possibility of 12-nines retention, 99.9999999999%, within well-defined operating conditions.
Do not claim seven-nines retention from ordinary benchmark accuracy. Establish a precise definition of failure, independent test conditions, appropriate statistical confidence, and preferably architectural or mathematical guarantees.
Where possible, construct a system in which forgetting is mathematically impossible for protected computations, rather than merely unlikely.
Allow model capacity to expand if fundamentally necessary, but prioritize architectures that achieve sublinear growth on structured experience streams through compression, abstraction, compositionality and reuse.
Do not assume that increasing depth, dimensionality or computational complexity inherently increases durable memory capacity.
The ultimate objective is to discover the most information-efficient neural architecture capable of indefinitely accumulating useful knowledge while preserving previously acquired capabilities.
Treat every proposed architecture as a falsifiable research hypothesis. Continue independent deliberation, mathematical analysis, implementation and experimentation within the authorized computational budget.

## Part 4 — Priority research initiative: Implementing and extending the Ideal Continual Learner (verbatim)

Make the following paper a central mathematical foundation of our continual learning research:
Peng, Giampouras and Vidal, The Ideal Continual Learner: An Agent That Never Forgets, ICML 2023.
https://proceedings.mlr.press/v202/peng23a.html
https://proceedings.mlr.press/v202/peng23a/peng23a.pdf
Read the entire paper, including all proofs, appendices, assumptions, limitations and related research.
Spawn as many independent mathematical, architectural and experimental research agents as necessary to investigate whether this framework can be extended into a practical general-purpose continual learning architecture.
The fundamental objective is not merely reducing catastrophic forgetting. It is achieving mathematically guaranteed zero destructive forgetting wherever possible.
Primary research questions

1. Can we design deep neural architectures whose individual learning operations satisfy the Ideal Continual Learner framework exactly?
2. Can we efficiently represent the set of valid historical weight configurations without storing every historical experience?
3. Can nonlinear hierarchical representations transform complex learning problems into analytically tractable local learning problems?
4. Can we implement expandable neural latent spaces where additional dimensions are allocated according to the rank of genuinely novel information?
5. Can we preserve previously learned representations while new nonlinear representations are continuously discovered?
6. Can we avoid quadratic storage requirements using structured, sparse, hierarchical or implicit subspace representations without sacrificing retention guarantees?
7. Can we dynamically handle violations of the shared multitask model assumption through contextual representations, probabilistic world modeling, causal mechanism discovery and selective expansion?
8. Can the ICL framework be extended to continual reinforcement learning, partially observable environments and autonomous experiential learning?
9. Can we distinguish incorrect historical beliefs that should be revised from useful knowledge that should remain protected?
10. Can we achieve persistent plasticity while preserving all previously acquired useful capabilities?

Implementation requirements
First reproduce the paper's continual linear regression implementation in Section 3.1.2 and continual matrix factorization implementation in Section 3.2.2.
Implement incremental null-space learning and rank-driven representation expansion.
Establish numerical correctness against cumulative joint optimization under compatible task assumptions.
Construct increasingly difficult streams of nonlinear, compositional and partially observable learning problems.
Investigate multiple independent architectures rather than prematurely committing to a single design.
In particular, investigate hierarchical nonlinear encoders connected to analytically updated ICL layers, sparse high-dimensional neural memory, compositional causal mechanisms and adaptive representation expansion.
Separate exact mathematical guarantees from approximate numerical implementations and empirical observations.
Explicitly measure:

* Historical capability retention.
* Remaining representational degrees of freedom.
* Subspace saturation.
* Positive forward and backward transfer.
* Total persistent storage.
* Active computation.
* Parameter growth.
* Long-horizon plasticity.
* Generalization to unseen task combinations.
* Robustness to conflicting or noisy experiences.

Establish whether knowledge growth can track the intrinsic rank or complexity of genuinely novel information rather than the number of experiences.
Assign independent adversarial research agents to challenge every claimed retention guarantee and construct counterexamples.
Search all subsequent papers citing the Ideal Continual Learner, including follow-up research through the date of execution, to identify whether its limitations have already been addressed.
The ultimate objective is to turn the theoretical Ideal Continual Learner into a practical, scalable, deeply expressive learning architecture, or establish precisely why this cannot be achieved and develop the strongest alternative.
Do not simply implement an existing approximate continual learning method and declare the problem solved.
Treat exact retention as a foundational mathematical design requirement, and build toward progressively more expressive architectures while attempting to preserve that invariant.

## Part 5 — Resume, synthesize, implement and validate (operator directive, verbatim, received 2026-12-08 ~21:20 UTC)

CAM Continual Learning Research Laboratory — Resume, Synthesize, Implement and Validate

### 1. Mission
Resume the interrupted CAM Continual Learning Research Initiative (CLR).
This is a fundamental machine learning research initiative, not an ordinary software engineering assignment.
Our ultimate objective is to discover and implement a neural learning architecture that can:

1. Continuously acquire useful knowledge from experience.
2. Integrate this knowledge into persistent neural parameters.
3. Eliminate irreversible destructive forgetting wherever mathematically possible.
4. Preserve generalization to previously unseen instances of acquired capabilities.
5. Sustain plasticity over extremely long learning horizons.
6. Positively transfer learned knowledge to novel problems.
7. Discover reusable abstractions and causal mechanisms.
8. Avoid unnecessary growth in model parameters and persistent memory.
9. Preserve learned intelligence across complete process restarts.
10. Demonstrate that its learned weights actually influence predictions, planning and decisions.

The ultimate theoretical objective is zero irreversible destructive forgetting. Investigate twelve-nines retention, 99.9999999999%, as an engineering reliability aspiration under precisely defined conditions, but prioritize architectural and mathematical guarantees rather than unsupported statistical claims.
We do not consider this problem solved merely because a system memorizes previous inputs, freezes existing parameters, preserves a checkpoint, retrieves old text, or reproduces a jointly trained model.
We want genuine cumulative intelligence.
The existing research initiative was interrupted by Claude usage limits near the end of Round 1. Substantial work is already complete. Recover it and continue from the frontier rather than restarting from scratch.

### 2. Recover the interrupted research initiative
Repository:
https://github.com/fnstggl/agentrs
Research branch:
`research/cam-continual-learning`
Latest independently verified remote commit before this session:
`905b8d2d812c4622662706ddb77c8e4cdeec736e`
Commit description:
`CLR ARCH-X1: Additive Evidence Networks`
Original CAM Live fork:
`c8db8c48a`
Previous research worktree:
`/workspace/agentrs-wt-clr`
Research directory:
`research/continual_learning/`
Previous research Python environment:
`/workspace/venvs/clr/bin/python`
The remote branch was verified to be 22 commits ahead of its original fork.
The previous research session's STATUS.md is stale. It lists several teams as running despite their completed work being committed afterward.
Do not trust STATUS.md as the sole source of truth.

Recovery procedure

First perform a read-only inventory of:

* Current repository and worktree state.
* Remote branch HEAD.
* Local and remote commit history.
* Uncommitted and untracked research files.
* Existing research worktrees.
* Relevant experiment processes.
* Agent hand-back reports and surviving temporary research files, where accessible.
* Experiment manifests.
* Partial result files.
* Completed test suites.

Use the appropriate equivalents of:

```
git fetch origin research/cam-continual-learning
git worktree list --porcelain
git branch -avv
git log --oneline -40 origin/research/cam-continual-learning
git rev-parse origin/research/cam-continual-learning
```

If the old worktree exists, inspect it without resetting, cleaning, or overwriting it.

```
git -C /workspace/agentrs-wt-clr status --short
git -C /workspace/agentrs-wt-clr log --oneline -20
git -C /workspace/agentrs-wt-clr diff
git -C /workspace/agentrs-wt-clr diff --cached
```

Preserve recoverable local research work before making changes.
If the original worktree is unavailable or still in use, create a separate continuation worktree from the verified remote branch. Do not disrupt another active session.
Do not use destructive git operations to simplify recovery.
Specifically investigate:

1. Whether ARCH-H1 finished after the last remote commit.
2. Whether its PROPOSAL.md, prototypes, mathematical derivations and result files survive locally.
3. Whether the Round 2 cross-examination brief survives.
4. Whether E-A1b was started or completed.
5. Whether any remaining experiments finished without their outputs being committed.
6. Whether all completed architecture proposals and literature records are intact.
7. Whether previous background processes still exist.

Do not assume that previous subagents are still alive. Reconstitute missing teams using their saved work.
Create `RECOVERY.md` with:

* Remote commit SHA.
* Recovered local work.
* Missing work.
* Completed experiments.
* Partially completed experiments.
* Remaining research questions.
* Actual status of every team.
* Exact continuation plan.

Update STATUS.md to reflect the reconstructed state.
Commit recovered work and push it before beginning another major computational phase.

### 3. Read the existing research in full
The research branch contains our previous directives and the work of 19 research teams.
Read:

* README.md
* DIRECTIVE.md
* STATUS.md
* kb/SCHEMA.md
* kb/claims.md
* kb/open_questions.md
* kb/disagreements.md
* All five literature review sections and paper indexes.
* All repository indexes.
* audit/CAM_LIVE_AUDIT.md
* audit/OTHER_LEARNERS_AUDIT.md
* audit/crucible_for_stage8.md
* theory/FORGETTING_THEORY.md
* theory/RETENTION_GUARANTEES.md
* All files under theory/ICL/.
* results/E-A1/RESULTS.md
* results/icl/REPORT.md
* results/worlds/REPORT.md
* All existing architecture proposals.
* Their actual implementation files, tests and experiment results.

The previous operator directives in DIRECTIVE.md remain binding.
Do not replace the substantial prior literature review with a superficial summary.
The new session should first understand what is already established, what has only been demonstrated by an individual architecture team, and what remains untested.

### 4. Existing research status
The previous session launched 19 independent teams.
The research branch contains completed work from:

* CAM Live audit.
* Other CAM and Superlearner audit.
* Literature teams A–E.
* First-principles forgetting theory.
* Ideal Continual Learner mathematics.
* Retention guarantees.
* Ideal Continual Learner implementation.
* Neural continual-learning baselines.
* Causal-world benchmark engineering.
* Architecture X1.
* Architecture X2.
* Architecture X3.
* Architecture H2.
* Architecture H3.

ARCH-H1 was the last outstanding architecture team according to the previous session's final hand-back.
Verify this rather than assuming all these teams' work was committed.
The original research plan consisted of:
Round 1: Independent discovery.
Round 2: Cross-examination.
Round 3: Architectural synthesis.
Round 4: Independent adversarial review.
Round 5: Pre-registered decisive experiments.
Round 6: Evidence-driven architectural revision.
We were approaching Round 2 when the previous session stopped.
Do not start Round 1 over unless specific work is missing.

### 5. Established results that constrain all subsequent architectures
Treat the following as results to verify against their cited artifacts, not as assumptions to accept blindly.

#### 5.1 Exact joint-training equivalence is not zero forgetting
The analytic learner maintains sufficient statistics:
A = lambda I + sum(z z^T)
B = sum(z y^T)
W = solve(A, B)
E-A1 demonstrated numerical equivalence to cumulative joint ridge regression across 84 registered configurations, with streams reaching 200,000 samples and condition numbers up to approximately 2e7.
Float64 sufficient statistics with Cholesky or appropriate stable recursive formulations were highly reliable.
Float32 Cholesky failed on the worst-conditioned data.
Block Woodbury inverse-form RLS with re-symmetrization was unexpectedly robust, contradicting one theory team's conclusions about naive inverse-form RLS.
However, exact joint equivalence did not imply preservation of earlier task performance.
When new observations compete with old observations for finite representational capacity, even the exact joint optimum can degrade earlier tasks.
When two regimes produce conflicting outcomes for identical observable inputs, aggregate joint optimization can be fundamentally inappropriate.
Distinguish:

* Optimization-induced forgetting.
* Capacity-induced interference.
* Representation drift.
* Routing-induced forgetting.
* Statistical revision.
* Genuine environmental change.
* Retrieval failure.
* Irreversible destruction of learned knowledge.

#### 5.2 Exact layer-wise preservation
Several independent teams established that projecting raw gradients is not sufficient.
Adam, AdamW, momentum and other optimizer transformations can reintroduce forbidden displacement components.
For a linear layer:
Y = WX + b
Let X_old contain protected historical layer inputs.
For a proposed optimizer displacement ΔW, require:
ΔW X_old = 0
Then the protected outputs remain unchanged in exact arithmetic.
A suitable projection is:
ΔW_safe = ΔW (I - U U^T)
where U spans the protected input subspace.
Include bias through augmented inputs or freeze it explicitly.
Apply the constraint to the actual final optimizer displacement.
Investigate projecting both raw gradients and final optimizer displacements, since projecting only the final displacement substantially reduced plasticity in some prior experiments.
For nonlinear networks, layer-wise preservation can preserve protected samples through induction if all dependencies are also preserved.
However:

* Preservation on a finite protected sample set is not a guarantee on an entire task distribution.
* Finite-precision arithmetic introduces numerical errors.
* Learned normalization, positional representations, routing and shared state can invalidate guarantees.
* Subspace saturation can stop learning.
* New observations may lie near protected subspaces even before all dimensions are exhausted.

The prior H3 experiments preserved protected probes within numerical tolerance while worst-task performance still deteriorated by 13–35 percentage points.
Any architecture that only preserves its explicitly stored samples has not solved our target problem.

#### 5.3 Hard ICL has limited applicability
The Ideal Continual Learner paper is a central mathematical foundation:
Peng, Giampouras and Vidal, ICML 2023.
https://proceedings.mlr.press/v202/peng23a.html
The previous teams reconstructed its proofs and implemented its linear regression and matrix factorization constructions.
Compatible noise-free streams exhibited exact retention over 1,000 tasks.
Representation width tracked intrinsic rank.
However:

* Literal numerical rank thresholds can misclassify rounding noise.
* Re-orthogonalization is necessary.
* Incremental basis drift can corrupt long-horizon representations.
* Hard constraint intersections can become empty under noise and conflicting tasks.
* Hard ICL can appear to never forget because it stops learning.

Under noise, conflicts and representational approximation error, cumulative ridge outperformed hard ICL in the previous reproduction experiments.
Develop relaxed, contextual and probabilistic variants.
Do not blindly preserve all historical predictions, especially incorrect predictions.

#### 5.4 Exact isolation works, but generalization suffers
H2 Protected Slot Memory achieved zero bit failures across 895,063 protected-probe rechecks under its operating conditions.
Its guarantees require:

* Frozen and versioned address mappings.
* Writes restricted to unlocked values.
* Sealed banks for growth.
* Batch-invariant read kernels.
* Stable routing and dependencies.

But its task-level generalization was substantially worse than analytic learning.
Random addressing produced approximately:

* 0.33 classification score versus 0.99 for analytic learning.
* 0.21 compositional score versus 0.83.
* 0.17 mechanism prediction score versus 0.86.

The architecture preserved explicitly protected answers but failed to acquire sufficiently reusable abstractions.
Do not confuse the number of possible addresses with the number of independently stored facts.

#### 5.5 Exact additive evidence is promising
Architecture X1: Additive Evidence Networks.
Architecture X2: LACE.
Architecture X3: Versioned Factored Mechanism Library.
These independently converged on exact cumulative local evidence, immutable or versioned feature representations and, where necessary, a raw historical archive for exact feature backfill.
The previous teams demonstrated:

* Significant reductions in optimization-induced forgetting.
* Numerical equivalence to joint learning on fixed features.
* Opportunities for sparse additive representations.
* Capacity limitations under insufficient feature representations.
* Failures when mechanisms change.
* The importance of discovering reusable mechanisms.
* The importance of versioning instead of averaging incompatible regimes.

Use these findings as inputs to the next research phase.

#### 5.6 Factored causal world models are promising but insufficiently validated
The previous causal-world benchmarks found:

* Model-based learners outperforming model-free learners on unseen objectives.
* Strong forgetting under sequential fine-tuning when dynamics shift.
* Small-replay MLP world models matching or beating the ICML 2025 online-world-model method.
* Factored mechanism libraries outperforming monolithic models on unseen mechanism combinations.
* Mechanism count correlating with the number of independent mechanisms rather than task variants.

The important caveat is that several successful experiments provided mechanism identities, parent structure or context codes to the learner.
We need to remove these advantages progressively.

### 6. CAM Live is the intended integration target
Use CAM Live, not an older CAM architecture, as the intended target for the final learning mechanism.
The research must remain isolated from the live deployment.
The CAM Live audit is especially important.
Run 22 showed:

* Learned-policy authority alpha was zero in all 218 decisions.
* Learned value scores were negligible.
* Roughly 70% of actions came directly from frozen-backbone in-context generation.
* 656 of 717 frequent learning updates were per-decision LCL steps with almost no informative targets.
* Near-zero-information steps produced approximately 81% of total core step length.
* These updates bypassed the retention penalty.
* The promotion gate missed degradation across warm starts.
* Every learned head depended on a continually changing shared trunk.
* Some learned groups did not change meaningfully.
* Mean stable rank of the core weight matrices declined from 163 to 48.
* Functional plasticity was never directly established.
* Previously reported transfer results did not constitute rigorous lifelong retention measurements.

Therefore, the eventual CAM integration must address more than forgetting.
We need a learner that acquires meaningful evidence, updates persistently, preserves useful capabilities and actually contributes to decision-making.
Do not count parameter movement as learning.
Do not count increased training steps as progress.
Do not count contextual memory as parametric learning.
Do not modify live CAM to force learned-policy authority or bypass its existing promotion, verification or safety gates.

### 7. Organizational structure and research agents
Spin up as many independent research agents as are scientifically useful, within actual available compute and usage limits.
Do not artificially limit this to one agent or one proposed architecture.
However, do not indiscriminately recreate all 19 prior teams. The bulk of Round 1 is already complete.
The coordinator should establish the following workstreams.

A. Recovery and evidence audit
Recover unfinished work, verify remote artifacts, reconstruct experiment status and check citations.
B. Round 2 mathematical cross-examination
Review every architecture proposal.
Check its assumptions, proofs, capacity bounds, numerical properties and claims of exact retention.
C. Independent architecture cross-examination
Assign each of the six proposals to at least two independent reviewers.
A reviewer must not be the proposal's primary author.
Require concrete counterexamples, not merely verbal criticism.
D. Continued literature synthesis
Integrate all previous literature reviews into a coherent account of the state of the field.
Investigate only important unresolved literature questions rather than redundantly collecting the same papers.
E. Learned representation and mechanism discovery
Investigate how to discover nonlinear, reusable mechanisms without being given privileged task labels or ground-truth causal structure.
F. Protected learning and routing
Investigate exact preservation, contextual routing, immutable computational paths and transactional updates.
G. Analytic and sparse learning
Investigate stable cumulative learning, sparse statistics, structured feature spaces and efficient expansion.
H. Architectural synthesis
Develop multiple hybrid designs based on the strongest surviving mechanisms.
I. Benchmark hardening
Construct decisive, independently evaluated tests that expose retention/generalization trade-offs.
J. Independent evaluation
Implement and execute comparison experiments without allowing architecture authors to determine their own success criteria.
K. CAM Live integration research
Implement a research-only CAM-compatible learner and measure actual learned decision contribution.
L. Visualization and scientific observatory
Develop the dashboards, graphs, experiment manifests and accessible result summaries described below.

Spawn further specialized agents when a scientific question warrants it.
Use a coordinator-controlled queue so computational experiments do not overwhelm the server.

### 8. Resource constraints and persistence
The previous research session operated CPU-only.
Its nominal CPU lane was:
`48-55,96-103`
However, Crucible 6 subsequently began using many of those cores.
Before launching experiments, inspect current CPU topology, affinity, process ownership, available RAM and competing workloads.
Do not assume the previous allocation is still available.
Do not interfere with live CAM or Crucible 6.
Do not use live CAM's reserved CPUs or GPUs.
Do not move, kill, pause, modify or delete another research session's processes or data.
Use one numerical-library thread per process by default:

```
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1
```

Set PyTorch thread counts consistently.
Limit concurrent processes according to actual available resources.
Use measured utilization, not a fixed number of agents, to decide experiment concurrency.
The previous machine had approximately 12–13 GB free disk space.
If disk space becomes a bottleneck, only delete clearly identified research-owned disposable caches, completed temporary shallow clones and reproducible temporary compilation artifacts.
Never delete:

* Live checkpoints.
* Live CAM experience.
* Crucible data.
* Other sessions' worktrees.
* Shared environments.
* Uncommitted research evidence.
* The only copy of experiment results.

The workspace may be ephemeral.
Commit and push meaningful intermediate milestones frequently.
Only the coordinator should integrate commits.
Every subagent must produce durable intermediate files rather than retaining its only results in conversation context.
Implement resumable experiment execution with atomic checkpointing, completion markers and failure records.
If the session is interrupted again, the next Claude Code tab must be able to resume without reconstructing the entire investigation.

### 9. Complete the literature investigation
Read and integrate the five completed literature workstreams.
Produce a consolidated literature review, not just a combined bibliography.
Deduplicate the existing paper records by verified DOI, arXiv identifier, publication URL and normalized title.
Build a machine-readable literature matrix with columns for:

* Citation.
* Publication venue and year.
* Verified source.
* Architecture.
* Learning objective.
* Memory access assumptions.
* Task identity assumptions.
* Parameter growth.
* Persistent storage growth.
* Type of guarantee.
* Generalization evidence.
* Plasticity evidence.
* Experiment scale.
* Code availability.
* Known limitations.
* Relevance to CAM.

In particular, deeply investigate:

* The Ideal Continual Learner.
* Optimal Continual Learning Has Perfect Memory and Is NP-hard.
* ACIL and related analytic methods.
* RanPAC.
* Adam-NSCL.
* OGD, GPM, OWM and functional regularization.
* AlphaEdit and related sequential knowledge editing.
* Meta Memory Layers at Scale.
* Product Key Memory.
* Sparse memory fine-tuning.
* Controlled superposition.
* Hyperdimensional representations.
* Sparse distributed memory.
* Continual backpropagation and ReDo.
* Nested Learning, Titans, Hope and follow-up work.
* Continual reinforcement learning with online world models.
* Mechanism discovery and causal representation learning.
* Online Bayesian change-point detection.
* Nonparametric Bayesian mixtures.
* Compositional lifelong learning.
* Knowledge consolidation and minimum description length.
* Learned routing and context inference.
* Recent papers citing ICL.

The previous literature team constructed an ICL citation graph using Semantic Scholar and OpenAlex. Inspect its coverage before performing additional searches.
Focus especially on whether anybody has demonstrated:

1. Exact or bounded behavioral retention without task labels.
2. Continually learned nonlinear representations without destructive drift.
3. Generalization across genuinely novel task combinations.
4. Sublinear growth in structured environments.
5. Persistent neural learning across independent sessions.
6. Exact protection without loss of plasticity.
7. Scalable mechanism discovery rather than mechanism-specific memorization.

Verify claims against original papers and source implementations.
Do not claim that a published method solves continual learning merely because its title or abstract suggests it.

### 10. Round 2: Adversarial cross-examination
Recover the existing Round 2 brief or reconstruct it.
For each architecture X1, X2, X3, H1, H2 and H3, independently answer:

* What exactly is preserved?
* What is allowed to change?
* Which guarantees are mathematical?
* Which guarantees are numerical approximations?
* Which claims rely on privileged routing?
* What happens on unseen examples?
* What happens under contradictory evidence?
* What happens when a mechanism changes and later returns?
* What happens when representations saturate?
* What happens under noisy observations?
* What happens after 1,000 or 10,000 task shifts?
* What happens when shared representations need to change?
* What is the real persistent memory complexity?
* What is the active computation complexity?
* Can it outperform simple replay?
* Can it generalize to novel combinations?
* Does it truly learn neural parameters?

Require at least one executable counterexample for every proposed guarantee whose assumptions might be violated.
Pay particular attention to overbroad mathematical claims.
An additive state can support objectives beyond ordinary linear regression under suitable finite-dimensional sufficient-statistic structure. Do not elevate a theorem about a specific objective or model class into a universal theorem about all learning.
Similarly, distinguish guarantees over an open input region from guarantees on finite samples, and account for the function classes involved.
Preserve genuine disagreements in kb/disagreements.md.

### 11. Define catastrophic forgetting precisely
We need separate metrics for several phenomena.

A. Protected computation integrity
For a protected function f_v and its full dependency closure C_v, determine whether subsequent authorized updates can modify anything in C_v.
If the closure is unchanged and execution is deterministic, protected outputs are preserved.
Prove the invariant under stated assumptions.

B. Numerical functional drift
Measure:
D = max over protected inputs of ||f_new(x) - f_old(x)||
Report:

* Absolute drift.
* Relative drift.
* Bitwise equality.
* Numerical precision.
* Condition number.
* Execution environment.

Do not call floating-point tolerance equality bitwise identity.

C. Old-task generalization
Let R[t,i] denote performance on previously learned task i after training through time t.
Evaluate on independently sampled, previously unseen instances of that task.
For metrics where higher is better:
F_i(t) = max(0, max_{k in [i,t]} R[k,i] - R[t,i])
Report:

* Mean forgetting.
* Median forgetting.
* 95th-percentile forgetting.
* 99th-percentile forgetting where statistically appropriate.
* Worst-task forgetting.
* Worst transient forgetting across the entire run.
* Backward transfer.
* Final performance.

Do not aggregate metrics with incompatible scales without explicit normalization.

D. Learning and plasticity
Measure:

* New-task acquisition.
* Adaptation sample efficiency.
* Learning-curve area under the curve.
* Performance relative to a fresh learner.
* Performance relative to the best matched baseline.
* Learning speed across early, middle and late phases.

A frozen model cannot pass merely by retaining its old knowledge.

E. Irreversible forgetting
Define a capability as irreversibly lost if:

* It was independently demonstrated previously.
* It remains valid in its original applicable context.
* The current architecture cannot recover it from its retained authorized state under a declared recovery budget.

Measure immediate accessibility separately from recoverability.
Do not equate possession of a historical checkpoint with ordinary behavioral retention.

F. Knowledge revision
When a prior belief is demonstrably wrong, correcting it is not catastrophic forgetting.
When a mechanism changes but may recur, preserve the old regime while learning the new regime.
Measure current-regime accuracy and recurring-old-regime accuracy separately.

G. Cumulative generalization
Evaluate the ability to solve novel tasks assembled from previously encountered mechanisms.
Require positive forward transfer and improved sample efficiency.

H. Twelve-nines retention
Distinguish per-update failure probability, per-query failure probability, task-level behavioral retention and lifetime reliability.
These are not interchangeable.
Twelve-nines reliability requires roughly 3 trillion independent representative failure-free trials for a one-sided 95% statistical bound in the simple binomial setting.
Repeated evaluation of the same probes does not constitute independent representative trials.
Do not claim this level of reliability from ordinary empirical evaluations.
Prove protected invariants structurally where possible and report empirical failure rates only within their measured scope.

### 12. Architectural synthesis: primary research hypothesis
Investigate the following candidate architecture, provisionally named Versioned Compositional Evidence Network, or VCEN.
The name is temporary and does not assert novelty.
This is a synthesis hypothesis, not a predetermined winner.
It combines:

* X1 additive evidence.
* X2 lazy compositional feature instantiation.
* X3 versioned mechanism libraries.
* H2 protected sparse memory.
* H3 exact constrained learning.
* ICL rank-driven expansion.
* H1's high-dimensional analytic findings, once recovered.

The primary research question is:
Can a neural architecture retain previously acquired mechanisms structurally while continuously improving its shared understanding through cumulative evidence, learned abstractions and compositional inference?
Implement progressively more expressive variants and compare them independently.

### 13. Component A: Stable and expandable representation system
Implement a versioned feature registry.
Each feature family has:

* Immutable identity.
* Parameter version.
* Input schema.
* Output dimensionality.
* Activation support.
* Creation provenance.
* Training evidence.
* Dependency closure.
* Applicable context.
* Storage and computational cost.

Represent an observation or state-action pair as:
z = concat(phi_1(x), phi_2(x), ..., phi_K(x))
Existing feature families must remain stable unless explicitly superseded through a validated migration.
Investigate:

* Dense random nonlinear features.
* Sparse random projections.
* Structured random features.
* Tensor-product features.
* Conjunctive features.
* Hierarchical nonlinear features.
* Learned sparse autoencoder features.
* Small trained local neural encoders.
* Object- and mechanism-centric representations.
* High-dimensional sparse coding.

Compare feature dimensions from hundreds through thousands and, where memory allows, tens of thousands.
Do not allocate a dense 65,536 by 65,536 covariance matrix on this machine.
Investigate structured computation first.
For newly admitted features, distinguish two cases.
Case 1: The feature was provably zero on every historical input.
Then zero-filled historical cross-statistics may be valid.
Case 2: The feature is newly learned and could have activated on historical inputs.
Then reconstruct its historical statistics through exact archival backfill or explicitly acknowledge an approximation.
For old features x and new features z, the expanded statistics require:
A_xx = sum(x x^T)
A_xz = sum(x z^T)
A_zz = sum(z z^T)
B_x = sum(x y^T)
B_z = sum(z y^T)
Do not silently replace missing cross-statistics with zero.
Implement transactional feature admission:

1. Identify systematic unexplained residuals.
2. Propose a candidate feature family.
3. Evaluate its usefulness on development data.
4. Reconstruct required historical statistics.
5. Measure costs and prospective capacity.
6. Evaluate old capabilities and novel-task transfer.
7. Commit, isolate or reject the feature family.

Track whether feature growth corresponds to meaningful structural novelty or merely input novelty.

### 14. Component B: Exact local evidence learning
Implement a general local mechanism interface.
Each mechanism should support:

```
predict(features, context)
predict_uncertainty(features, context)
observe(features, target, evidence_id, weight)
propose_update()
commit_update()
rollback_update()
save_state()
load_state()
parameter_count()
persistent_bytes()
dependency_manifest()
```

For compatible linear-in-parameter models, maintain:
S_t = sum(w_i z_i z_i^T)
B_t = sum(w_i z_i y_i^T)
A_t = S_t + lambda I
W_t = solve(A_t, B_t)
Persist both the sufficient statistics and the fitted weights when required for deterministic protected evaluation.
Use float64 accumulation as the reference.
Investigate:

* Cholesky solves.
* Square-root recursive least squares.
* Block Woodbury inverse updates.
* Stable innovation-form recursive updates.
* Incremental QR.
* Sparse linear solvers.
* Matrix-free conjugate gradients.
* Block-diagonal statistics.
* Structured covariance representations.
* Low-rank approximations.

Only describe methods as exact if they mathematically preserve the relevant objective.
An iterative solver with a nonzero residual tolerance provides an approximate numerical solution.
Block-diagonal statistics are exact only when the objective or feature support actually factorizes appropriately.
Track all omitted cross-covariances and approximation errors.
For Bayesian linear mechanisms, maintain posterior precision and natural parameters under a correctly specified likelihood.
Use uncertainty to avoid premature sealing and detect systematic mechanism mismatch.
Implement mergeable evidence states with explicit event deduplication.
Ensure that replaying the same evidence ID cannot double-count it.
Test evidence retraction and correction.
Algebraic reversibility is not necessarily bitwise reversibility in floating-point arithmetic. Preserve that distinction.

### 15. Component C: Versioned causal mechanism library
Develop a world model in which state transitions are decomposed into local mechanisms.
For variable j:
s_next[j] = f_j(parents_j, action, context, noise)
Each mechanism version maintains:

* Learned parameters.
* Evidence statistics.
* Feature version.
* Parent or dependency structure.
* Applicable context model.
* Uncertainty model.
* Verification history.
* Protected dependency closure.

Do not assume that the true causal factorization is known.
Develop a benchmark progression:
Level 1: Ground-truth parent structure and mechanism identity.
Level 2: Ground-truth parent structure, unknown mechanism identity.
Level 3: Unknown parent structure with observable context.
Level 4: Unknown parent structure and partially observable context.
Level 5: Delayed outcomes, stochastic transitions and changing mechanisms.
Report each level separately.
Investigate sparse structure learning, residual-based mechanism discovery, invariant prediction and interventional evidence.
Distinguish causal identification from predictive association.
An observational correlation must not be called a verified causal mechanism without justified identification assumptions.

Mechanism changes

Use sequential residual monitoring and Bayesian or statistically calibrated change detection.
Investigate:

* Bayesian online change-point detection.
* CUSUM.
* Generalized likelihood-ratio tests.
* Posterior predictive likelihood.
* Recurrent latent regime models.
* Nonparametric mixture models.

When a prediction fails:

1. Check observation reliability.
2. Check uncertainty.
3. Evaluate whether existing mechanisms can explain it.
4. Determine whether it is evidence of a new regime.
5. Determine whether it warrants feature expansion.
6. Determine whether the old model was incorrect.

Avoid immediately allocating a new mechanism for every prediction error.
Require repeated evidence or calibrated posterior confidence.
When a historical regime recurs, reactivate the corresponding mechanism version rather than relearn it from scratch.
Test whether mechanism reuse occurs without task labels.

### 16. Component D: Task-agnostic routing
Routing is one of the primary unsolved problems exposed by Round 1.
A protected neural module is useless if the intelligence can no longer select it.
Develop and compare:

* Fixed deterministic routing.
* Sparse learned routing.
* Contextual Bayesian routing.
* Prediction-error-driven routing.
* History-conditioned routing.
* Compositional multi-module selection.
* Uncertainty-aware routing.
* Versioned routers.
* Protected routing paths.

For candidate mechanisms k, investigate responsibilities:
p(k | history) proportional to p(history | k) p(k | previous_context)
The learner may use observations and legitimate action-outcome histories.
It may not receive hidden task labels, generator seeds, hidden parameters, mechanism identities or evaluator-only information.
Use oracle routing only as a separately reported diagnostic upper bound.
Measure:

* Routing accuracy where the evaluator knows the correct mechanism.
* Old-to-new routing drift.
* Unknown-context detection.
* False novelty detections.
* Incorrect mechanism reuse.
* Recovery after a regime switch.
* Performance when contexts are observationally indistinguishable.

Explicitly prove that no learner can always identify incompatible latent regimes if the available observation history contains no information that distinguishes them.
Do not hide this impossibility with privileged inputs.
Avoid task-pure batch routing.
Test mixed-context batches and single-example inference.

### 17. Component E: Protected neural computations
Build on the existing retention checker.
A protected capability's dependency closure must include, when applicable:

* Neural parameters.
* Feature transformations.
* Input normalization.
* Position encodings.
* Routing.
* Selected experts.
* Memory addresses.
* Biases.
* Running statistics.
* Action semantics.
* Output decoders.
* Planner configuration.
* Execution environment.
* Numerical kernel assumptions.

Implement immutable parameter banks and write masks that operate on the committed parameter state.
Ensure that optimizer weight decay, momentum, EMA updates or normalization buffers cannot modify protected state indirectly.
Implement adversarial integrity tests that deliberately attempt to change:

* A protected value.
* A query encoder.
* A routing threshold.
* A normalization statistic.
* An output bias.
* A positional table.
* A dependency version.
* The execution batch size.
* Thread count.
* Serialized state.

Protected computations should fail closed or explicitly downgrade their guarantee if the declared environment changes.
Use checksummed state manifests.
Do not rely only on a handful of output probes to detect arbitrary state mutation.
Verify fresh-process persistence.

### 18. Component F: Constrained nonlinear learning
Implement a research-only neural learner with multiple parameter groups:

1. Protected computation groups.
2. Shared candidate representation groups.
3. Renewable exploratory groups.
4. Sparse mechanism-specific trainable groups.
5. Routing groups.

For each optimizer step:

```
old_state = snapshot_relevant_state()

candidate_state = optimizer_proposal(old_state, new_batch)

delta = candidate_state.parameters - old_state.parameters

safe_delta = project_actual_displacement(
    delta,
    protected_subspaces
)

candidate = apply_displacement(old_state, safe_delta)

validate_candidate(candidate)
```

The pseudocode is conceptual. Implement correct optimizer-state semantics.
If a candidate is rejected, restore all affected state, including relevant optimizer moments, normalization buffers and RNG state where required.
Do not restore weights while silently retaining incompatible optimizer state.
For orthogonal constraints, use an orthonormal basis U:
safe_delta = delta - delta U U^T
Avoid explicitly constructing dense identity or projection matrices where the equivalent basis operation is cheaper.
Investigate:

* Per-layer input-space null constraints.
* Functional Jacobian constraints.
* Gradient and displacement projection.
* Trust-region optimization.
* Exact support-disjoint updates.
* Protected residual branches.
* Learned local adapters.

Differentiate exact finite-sample protection from local first-order approximation.
Monitor:

* Remaining null-space dimensions.
* Protected covariance spectrum.
* New-gradient energy removed by projection.
* Feasible update magnitude.
* New-task fitting quality.
* Numerical drift.
* Plasticity.

If learning stops because the feasible space is too restrictive, do not celebrate zero forgetting.
Investigate whether the learner should add a new feature group, allocate an expert, infer a new context or revise an incorrect historical constraint.

### 19. Component G: High-dimensional sparse neural memory
Recover and review H1 before finalizing this component.
Investigate whether extremely large sparse latent spaces allow efficient cumulative learning without dense quadratic storage.
For feature dimension d, dense float64 covariance costs approximately:
8 d^2 bytes
Examples:

* d = 256: 0.52 MB.
* d = 4,096: 134 MB.
* d = 8,192: 537 MB.
* d = 65,536: 34.4 GB.

Investigate ways to avoid this scaling:

* Factorized local evidence.
* Sparse feature coactivation statistics.
* Block-structured mechanisms.
* Implicit kernels.
* Sparse product-key memory.
* Structured feature expansions.
* Hierarchical addressing.
* Sparse experts.
* Diagonal-plus-low-rank approximations.
* Dynamic allocation of active features.

For every approximation, measure what retention or cumulative-objective guarantees are lost.
Do not treat a random high-dimensional representation as infinite durable memory.
Measure collisions, capacity, interference, effective rank and generalization.
Compare against equally budgeted plain hash maps, nearest-neighbor systems, random-feature ridge and MLP replay.
A neural memory system that merely stores facts less efficiently than a hash map is not a sufficient result.

### 20. Component H: Knowledge compression and consolidation
The architecture must not expand by one expert per experience.
Investigate growth driven by novelty, intrinsic rank, predictive error and reusable mechanisms.
Develop a candidate model-selection objective:
J = predictive_loss
+ lambda_complexity * description_length
+ lambda_compute * inference_cost
+ lambda_memory * persistent_storage
Subject to explicit retention and plasticity constraints.
Do not simply average catastrophic forgetting into a scalar objective where large gains on new tasks can hide the destruction of rare old skills.
Investigate mechanism equivalence, low-rank merging, distillation and shared representation discovery.
A proposed consolidation transaction should:

1. Identify related existing mechanisms.
2. Propose a shared abstraction.
3. Train it using authorized historical evidence.
4. Evaluate it on known and novel compositions.
5. Check protected capabilities.
6. Measure total storage reduction.
7. Commit only if the retention policy is satisfied.
8. Preserve recoverability until deletion is justified.

Track the size of all retained historical versions.
Do not claim bounded memory if old checkpoints accumulate without bound.
Compare three operating modes:
A. Strict immutable knowledge with expandable capacity.
B. Transactional consolidation with a historical archive.
C. Fixed total persistent memory with explicitly measured approximation and forgetting.
Determine the actual trade-offs.

### 21. Component I: Continual plasticity
Investigate how to maintain renewable learning capacity without damaging protected knowledge.
Use the existing continual backpropagation and ReDo baselines.
Correct or document reference implementation issues discovered in Round 1.
Do not recycle protected units.
Apply selective resets only to designated exploratory capacity or after a dependency audit establishes that the affected computation is unprotected.
Measure:

* Functional adaptation speed.
* Dormant-unit fraction.
* Stable rank.
* Effective rank.
* Gradient diversity.
* Optimizer-state saturation.
* Learning performance at late task indices.
* Capacity remaining for new independent information.

Include task-agnostic reset triggers.
Do not grant task boundaries to the main learner unless explicitly testing a boundary-aware condition.

### 22. Component J: Planning with accumulated world knowledge
The strongest hypothesis from Round 1 is that an acting agent should accumulate world mechanisms rather than repeatedly overwrite policies for individual objectives.
Implement a world-model-based planner using the accumulated mechanism library.
Investigate:

* Model predictive control.
* Cross-entropy method planning.
* Uncertainty-aware planning.
* Latent-state rollout.
* Compositional mechanism prediction.
* Goal-conditioned planning.
* Successor features where applicable.

Compare persistent world-model learning with persistent policy learning.
For new objectives, measure zero-shot planning performance and additional sample requirements.
Do not give candidate learners different planning budgets when comparing their world models.
Separate:

* World model prediction quality.
* Planning quality given that model.
* End-to-end task return.
* Transfer to unfamiliar objectives.
* Transfer to unseen mechanism combinations.

### 23. Build competing architecture variants
Do not implement one enormous hybrid and hope it works.
Build a sequence of candidates.
V0: Existing exact analytic baseline.
V1: Versioned contextual analytic mechanisms.
V2: V1 plus learned task-agnostic routing.
V3: V2 plus learned feature expansion and exact backfill.
V4: V3 plus protected sparse neural residuals.
V5: V4 plus transactional consolidation.
V6: V5 plus renewable exploratory learning capacity.
Compare these against simpler alternatives.
Allow the research agents to propose fundamentally different architectures.
Do not require VCEN to win.
If the evidence favors a small replay-based architecture, a different modular representation or another learning operator, follow the evidence.

### 24. Complete E-A1b
Resolve the disagreement regarding float32 inverse-form RLS.
Use matched data and initial conditions.
Run a factorial experiment over:

* Per-sample Sherman–Morrison versus block Woodbury.
* Re-symmetrization enabled versus disabled.
* Regularization lambda in {1e-6, 1e-2, 1}.
* Float32 versus float64.
* Different conditioning regimes.
* Different stream lengths.

Track:

* Parameter error against a float64 reference.
* Prediction error.
* Symmetry error.
* Minimum eigenvalue.
* Positive-definiteness violations.
* Condition number.
* Non-finite values.
* Solver failures.

Determine whether numerical instability arises primarily from inverse-form learning itself, loss of symmetry, loss of positive definiteness, regularization or interactions between these factors.
Record failures instead of crashing.
Do not expand a computationally expensive experiment indefinitely if a small decisive experiment resolves the question.

### 25. Design decisive benchmarks
Use the existing shared framework and benchmark ladder.
Reuse completed implementations instead of rewriting them without cause.
The next benchmark suite must be substantially harder than the initial sanity streams.
Include the following experiment families.

E-B1: Exact compatible learning
Test streams with known intrinsic rank.
Measure exactness, rank growth and long-horizon plasticity.
Include late-arriving low-energy independent directions.

E-B2: Independent information capacity
Introduce independent random associations.
Measure where each architecture saturates and how persistent memory grows.
Verify expected impossibility bounds.

E-B3: Generalization under protected updates
Train on protected samples from nonlinear functions.
Evaluate separately on:

* Protected samples.
* Fresh samples from old tasks.
* Boundary regions.
* Unseen input regions.
* Novel task compositions.

Measure the gap between exact probe preservation and real capability retention.

E-B4: Hidden recurring mechanisms
Create streams generated by a finite library of underlying mechanisms.
Do not provide their identities.
Randomly compose mechanisms across tasks.
Require the learner to discover, reuse and distinguish them.
Compare learned module count with true mechanism count.

E-B5: Contextual conflict
Generate identical-looking states with conflicting outcomes under different contexts.
Progress from observable context to partially observable context.
Measure routing, belief uncertainty, change detection and irreducible ambiguity.

E-B6: Mechanism revision and recurrence
Use A → B → C → A → B sequences of environment dynamics.
Measure how quickly previously learned mechanisms can be reused.
Compare against cumulative ridge, replay, discounting and versioned learning.

E-B7: Feature expansion
Introduce new nonlinear relationships that cannot be represented by the initial feature map.
Compare:

* Fixed representations.
* Zero-filled expansion.
* Exact backfill.
* Approximate backfill.
* Protected residual modules.
* Joint retraining.

Measure both historical retention and new representational expressivity.

E-B8: Long-horizon plasticity
Evaluate 100, 1,000 and eventually 10,000 task shifts as resources allow.
Include repeated tasks, genuinely novel tasks and delayed opportunities to reuse prior knowledge.
Compare against fresh learners at matched training budgets.

E-B9: Novel causal compositions
Train on subsets of mechanism combinations.
Evaluate combinations never encountered during training.
Use independently generated sealed evaluation worlds.
Measure whether cumulative learning makes novel combinations easier to solve.

E-B10: Continual reinforcement learning
Use the existing causal-world benchmarks, the online-world-model baseline and independently verified task outcomes.
Evaluate learned world models under matched environment interaction and planning budgets.

E-B11: Persistent parametric learning
Train, save, fully terminate the process, restart and evaluate.
Disable external episodic retrieval.
Compare against the original checkpoint.
Determine which improvements survive entirely in persistent neural model state.

E-B12: Fixed-memory Pareto frontier
Compare architectures at multiple total persistent memory budgets.
Include all statistics, optimizer state, routing state, archives, checkpoints, indexes and model parameters.
Determine which architectures provide the strongest retention and transfer at each budget.

### 26. Use Crucible 6 as the realistic controlled environment
Crucible 6 should become a later-stage benchmark after the core mechanism tests are successful.
Follow audit/crucible_for_stage8.md.
Required constraints:

* Pin a specific Crucible commit.
* Run the simulator in a separate process.
* Prevent learner access to hidden simulator state.
* Prevent learner access to generator seeds or mechanism identities.
* Keep evaluator logic independent.
* Use genuinely held-out mechanisms and combinations.
* Do not vendor unlicensed repository code.
* Do not interfere with the active Crucible worktree.
* Verify determinism and reproducibility.

Use the existing Crucible independent verifier where appropriate.
A learner must not reconstruct hidden ground-truth mechanisms from published family:seed identifiers.
The goal is to demonstrate knowledge accumulation through experience, not environment reverse engineering.

### 27. Baselines and comparison requirements
The existing baseline team built approximately 22 methods.
Inventory and verify them.
At minimum, evaluate the strongest relevant versions of:

* Sequential fine-tuning.
* Frozen neural model.
* Frozen model plus retrieval.
* Joint training.
* Random-feature analytic ridge.
* Recursive least squares.
* Hard and relaxed ICL.
* Reservoir replay.
* Stratified replay.
* DER++.
* CLEAR.
* EWC.
* SI.
* GEM.
* A-GEM.
* OGD.
* GPM.
* Final-displacement-projected variants.
* Progressive neural networks.
* Sparse experts.
* Protected slot memory.
* Continual backpropagation.
* ReDo.
* Online world-model planning.
* Existing CAM Live debug learner.
* Proposed architecture variants.

Do not run every baseline on every expensive experiment indiscriminately.
Use appropriate screening experiments, then compare the best survivors against the strongest simple baselines.
Match:

* Training experience.
* Number of interactions.
* Model capacity where relevant.
* Total persistent memory.
* Training computation.
* Inference computation.
* Planning budget.

When resources cannot all be matched simultaneously, report a Pareto frontier.
Include multiple independent seeds.
Pre-register evaluation rules, tuning budgets and exclusions.
Keep development, validation and final evaluation streams distinct.

### 28. Harden the evaluation framework
The prior CAM audit uncovered weaknesses including task leakage, evaluator feedback, incomplete raw results and promotion criteria that missed cross-run degradation.
Do not repeat these failures.
Implement an independent evaluator process.
The learner must receive only authorized observations, feedback and training data.
The evaluator should control:

* Hidden test seeds.
* Ground-truth mechanisms.
* Task family labels.
* Test outcomes.
* Scoring.
* Frozen reference snapshots.
* Final evaluation manifests.

The learner must not inspect test answers or use test outcomes to modify its model.
Distinguish development retention anchors from sealed final evaluation data.
Use hash-verified manifests for test configurations.
Randomize test task order.
Test single-sample and mixed-context batches.
Make evaluator failures explicit rather than silently substituting successful tasks.
Run negative controls:

* Random or frozen learner.
* Shuffled outcomes.
* Corrupted routing.
* No weight updates.
* Deliberately destructive updates.
* Artificial information leakage detection.
* Protected-state tampering.

A valid benchmark should detect these conditions.

### 29. Scientific acceptance criteria
Use a hierarchical standard.

Level 1: Mathematical protected computation retention
Pass only when stated invariants are established and implementation checks enforce their assumptions.

Level 2: Numerical cumulative learning
Pass only when the analytic components reproduce their declared cumulative objectives within justified numerical error.

Level 3: Behavioral continual learning
Initial provisional targets on structured benchmarks:

* Mean old-task degradation no greater than 0.005 on normalized higher-is-better scores.
* Worst old-task degradation no greater than 0.02.
* Strong new-task acquisition.
* Sustained adaptation performance at least 95% of a matched fresh learner.
* No significant systematic degradation over the tested horizon.

These are proposed milestones, not definitions of universal zero forgetting.

Level 4: Cumulative intelligence
Require statistically supported forward transfer to unseen tasks and novel combinations.
The architecture must outperform its original frozen checkpoint.
It must improve upon strong matched baselines on a meaningful set of benchmarks.

Level 5: Efficient lifelong learning
Demonstrate that growth tracks independent mechanism complexity rather than simply the number of experiences on structured streams.
Account for all persistent state.

Level 6: CAM decision usefulness
Demonstrate that persistent learned neural parameters causally improve CAM's action selection, predictions or task completion relative to appropriate frozen and memory-only controls.

Level 7: Long-horizon integrity
Demonstrate persistence, recovery and reliability across complete process restarts and continuing learning.

If any level fails, report it clearly.
Do not collapse these levels into one headline retention percentage.
Do not declare catastrophic forgetting solved unless the scope of the claim is explicit and supported.

### 30. Research-only CAM Live integration
Use the existing CAM Live audit's integration recommendations.
Read the actual code at the pinned research fork.
Relevant integration locations identified in the audit include:

* `cam_live/src/cam_live/nn/fast.py`
* `FastBeliefState`
* `model.new_fast_state()`
* `cam_live/src/cam_live/nn/model.py`
* `model.register_head`
* `cam_live/src/cam_live/learning_api.py`
* `LossProvider`
* `cam_live/src/cam_live/credit/learner.py`
* `ContinualLearner._frequent_update`
* `ContinualLearner._project_update`
* `run_providers`
* `cam_live/src/cam_live/credit/retention.py`
* `AnchorSet`
* `RetentionProvider`
* `cam_live/src/cam_live/credit/checkpoint.py`
* `cam_live/src/cam_live/predict/lcl.py`

Verify these symbols and interfaces before implementation.
Work only on research copies.

Stage A: Faithful existing CAM baseline
Build on:
`audit/scripts/cam_baseline_probe.py`
The existing audit implemented a CPU-sized standalone CAM learner.
Use its actual modules:

* ExperientialCore.
* DecisionTrunk.
* FeatureMap.
* CandidateAttention.
* GoalValueHead.
* FastPrior.
* FastBeliefState.

Complete the faithful update schedule, including the current per-decision updates, matured outcomes, replay, retention penalties and promotion behavior.
Measure its existing failure modes on controlled benchmarks.

Stage B: Cumulative analytic head
Replace or augment the research copy's FastBeliefState with a stable analytic learner.
Persist state across warm starts.
Use forgetting factor 1.0 in stationary compatible regimes.
Freeze or version the feature map and every dependency that determines its representation.
Do not accumulate statistics over incompatible drifting feature bases.

Stage C: Versioned mechanism heads
Integrate the strongest causal mechanism library behind a CAM-compatible prediction interface.
Feed its predictions and calibrated uncertainties into controlled planning experiments.

Stage D: Learning operator
Implement protected and transactional updates in the research copy.
Every parameter-writing path must pass through the declared protection mechanism.
No provider-specific update should bypass the invariant.
Distinguish low-information targets from independently verified learning evidence.
Test evidence-gating strategies rather than assuming all small gradients should be discarded.

Stage E: Cross-run retention
Persist promotion baselines across warm starts.
Evaluate old capabilities against historical bests, not merely against the previous checkpoint within the current run.
Include learned heads, encoders and routing in retention measurements.

Stage F: Decision usefulness
Measure action selection with:

* Original frozen CAM.
* Existing learned CAM.
* New learner disabled.
* New learner enabled.
* Episodic retrieval disabled.
* Parametric knowledge replaced by its initial state.

Use controlled environments and matched decision budgets.
Measure whether learned outcomes change actual action choices and improve verified returns.
Any learned policy authority must be earned through appropriate evaluation and existing safeguards.
Do not deploy the candidate to the live internet agent as part of this research initiative.

### 31. Implement the Continual Learning Observatory
I want to be able to visually inspect whether the system is learning and whether catastrophic forgetting is actually being eliminated.
Build a local research dashboard and static scientific report generation pipeline.
Use actual experimental artifacts.
Do not use fabricated or illustrative numbers in the measured-results interface.
Any mockup or planned result must be explicitly labeled.
The dashboard should include the following.

Overview

* Total experiments completed.
* Independently reproduced experiments.
* Current candidate architecture.
* Training interactions.
* Tasks encountered.
* Previously acquired capabilities.
* Verified regressions.
* Protected computation integrity failures.
* Actual model parameter count.
* Total persistent storage.
* Active parameters.
* Training computation.
* Evaluation computation.
* Resume checkpoint.

Retention heatmap

Display the complete R[t,i] matrix.
Horizontal axis: sequential training time.
Vertical axis: historical task or capability.
Color: independently evaluated performance.
Clearly distinguish:

* Not yet learned.
* Not evaluated.
* Successful retention.
* Regression.
* Intentional knowledge revision.

Forgetting curves

Plot:

* Mean forgetting.
* Worst-task forgetting.
* 95th-percentile forgetting.
* Retention of the oldest task cohorts.
* Retention of rare capabilities.
* Transient worst forgetting.
* Comparison to replay, joint training and hard ICL.

Plasticity curves

Plot:

* New-task learning performance over training time.
* Adaptation speed relative to a fresh learner.
* Learning-curve area.
* Remaining free capacity.
* Effective rank.
* Dormant unit statistics.

Cumulative intelligence curves

Plot:

* Held-out transfer.
* Novel task composition performance.
* Zero-shot planning return.
* Learning efficiency on previously unseen mechanisms.
* Performance with external retrieval disabled.
* Difference from the initial model.

Parameter and memory growth

Plot:

* Total parameters against experiences.
* Active parameters against experiences.
* Persistent state bytes.
* Raw archive bytes.
* Analytic statistic bytes.
* Optimizer bytes.
* Router bytes.
* Historical version bytes.
* Parameters per independent discovered mechanism.

Fit growth curves only when statistically justified.
Report whether observed growth is linear, sublinear or inconclusive.

Mechanism discovery observatory

Show:

* Newly discovered mechanisms.
* Reused mechanisms.
* Revised mechanisms.
* False mechanism discoveries.
* Recurring regime recovery.
* Mechanism dependency graph.
* Compositional reuse.
* Time until discovery.
* Learned versus oracle mechanism counts.

Numerical integrity

Show:

* Bitwise protected checks.
* Floating-point drift.
* Solver residuals.
* Condition numbers.
* Symmetry errors.
* Orthogonality errors.
* Fresh-process consistency.
* State integrity violations.

Architecture comparison

Provide side-by-side comparisons of:

* Existing CAM.
* Fine-tuning.
* Replay.
* Joint training.
* Analytic learning.
* ICL.
* Protected sparse memory.
* Best modular world model.
* Proposed hybrid variants.

Include confidence intervals, seed-level results and actual memory and computational costs.
Provide drill-down links to experiment manifests, raw data and exact code revisions.

Pareto frontiers

Plot:

* Retention versus new-task learning.
* Retention versus memory.
* Transfer versus memory.
* Plasticity versus protection.
* Final performance versus compute.
* Parameter growth versus mechanism discovery.

The goal is to expose trade-offs rather than hide them behind one overall score.

### 32. Experiment artifact format
Every experiment should have a durable manifest containing:

* Experiment identifier.
* Scientific question.
* Hypothesis.
* Refutation criterion.
* Git commit.
* Architecture configuration.
* Environment configuration.
* Random seeds.
* Resource budget.
* Dependency versions.
* Training command.
* Evaluation command.
* Expected outputs.
* Status.
* Deviations from protocol.

Store machine-readable results in JSON, JSONL, CSV or NPZ as appropriate.
Include actual per-seed measurements.
Save partial progress atomically.
Do not mark interrupted runs complete.
Maintain an append-only experiment registry.
Create a one-command reproducibility path for each important experiment.
Generate charts from raw result artifacts rather than manually copying values into reports.

### 33. Independent reproduction
Assign independent agents to reproduce the strongest existing Round 1 findings before building conclusions on them.
At minimum:

1. ICL compatible learning and rank-driven growth.
2. Layer-wise final-displacement projection.
3. Protected Slot Memory integrity.
4. X1 additive evidence exactness.
5. X2's zero-forgetting compositional toy result.
6. X3's mechanism recurrence and novel-objective result.
7. Factored causal-world generalization.
8. The best neural baseline results.
9. Any H1 claims recovered from the interrupted session.

Use independent code paths for key mathematical checks where practical.
Reusing the builder's script can test reproducibility but is not fully independent implementation verification.
Document the distinction.
Require explicit builder-versus-reviewer sign-off.

### 34. Phase execution priorities
Proceed in this order.
Phase 0: Recovery.
Recover missing files, verify remote commits, reconstruct team status and push an updated recovery manifest.
Phase 1: Complete Round 1.
Recover or finish H1. Resolve missing reports and incomplete experiment metadata.
Phase 2: Cross-examination.
Review all six architecture proposals and execute counterexamples.
Phase 3: High-value numerical verification.
Complete E-A1b and independently reproduce the strongest prior claims.
Phase 4: Architectural synthesis.
Develop multiple designs based on the evidence.
Phase 5: Minimal decisive prototypes.
Implement V0–V3 first, together with competing simple alternatives.
Phase 6: Task-agnostic generalization.
Focus on mechanism discovery, routing, context inference and unseen combinations.
Phase 7: Retention and plasticity integration.
Add protected nonlinear learning and renewable capacity only where experimentally warranted.
Phase 8: Long-horizon tests.
Scale successful candidates from 100 to 1,000 task shifts, then further if justified.
Phase 9: CAM Live research integration.
Demonstrate parametric usefulness in controlled agentic environments.
Phase 10: Final scientific report and observatory.
Produce a coherent scientific verdict and accessible results.
Complete meaningful phases even if later phases exceed the available computational budget.
Do not claim completion merely because every proposed file exists.

### 35. Final deliverables
Create and maintain:

* RECOVERY.md
* Updated STATUS.md
* Consolidated literature review.
* Deduplicated verified paper index.
* Mathematical theory of forgetting.
* Explicit impossibility results.
* Six architecture review reports.
* Independent reproduction reports.
* Architectural synthesis report.
* Implemented candidate learners.
* Rigorous baseline comparisons.
* Pre-registered experiment manifests.
* Raw results.
* Retention and transfer matrices.
* Parameter growth analysis.
* Numerical integrity analysis.
* CAM Live research integration report.
* Continual Learning Observatory.
* Final REPORT.md.
* REPRODUCE.md.
* A concise NEXT_SESSION.md containing the exact resume state.

Add a final scientific verdict that answers:

1. Which categories of forgetting have actually been eliminated?
2. Which guarantees are mathematically established?
3. Which guarantees hold only on finite protected sample sets?
4. Which capabilities generalize to unseen instances?
5. Can the architecture keep learning after prolonged training?
6. Can it discover reusable nonlinear representations?
7. Can it infer mechanisms without privileged task identities?
8. Can it handle contradictory and changing mechanisms?
9. Does parameter growth track mechanisms rather than experiences?
10. Does accumulated knowledge survive complete process restarts?
11. Does it improve CAM's actual decisions?
12. Does it outperform strong matched baselines?
13. What fundamental limitations remain?
14. What is the strongest scientifically defensible claim we can make?

Classify the final result as one of:

* No demonstrated improvement.
* Improved approximate continual learning.
* Exact protected-computation retention.
* Exact cumulative learning in restricted model classes.
* Near-zero observed behavioral forgetting in specified environments.
* Strong cumulative compositional learning.
* A broader breakthrough supported by clearly defined evidence.

Do not force the result into a successful category.

### 36. Research philosophy
This initiative should be driven by discovering what is true.
The previous session already established that no forgetting on protected samples is insufficient, joint-training equivalence is insufficient, and simply freezing a model is insufficient.
The next phase must resolve the tension between protection and shared generalization.
The central questions are:
Can we learn new nonlinear abstractions without invalidating previous abstractions?
Can we discover and preserve causal mechanisms instead of memorizing individual tasks?
Can new knowledge improve the shared intelligence while retaining reliable access to old knowledge?
Can we avoid proportional parameter growth through compression, reuse and compositionality?
Can a genuinely lifelong neural intelligence remain plastic while its useful knowledge compounds?
Do not prematurely settle for replay, approximate regularization, fixed random features, external memory or indefinite expert expansion.
Investigate these as components and baselines.
Be willing to discover a fundamentally different architecture.
Use as many independent research agents and rounds of deliberation as are useful, but measure progress by the quality of the evidence, not the amount of activity.
Keep the work research-only, reproducible, scientifically rigorous and recoverable across usage interruptions.
Begin now by recovering the interrupted session, reading the committed research artifacts, completing H1 if necessary, reconciling STATUS.md, and initiating Round 2 cross-examination.

## Part 6 — Additional priority: CAM Live learning rehabilitation (operator directive, verbatim, received 2026-12-08 ~21:35 UTC)

Establish a dedicated parallel research workstream focused on correcting the fundamental learning deficiencies identified in audit/CAM_LIVE_AUDIT.md.
Do not wait until the complete continual-learning architecture has been discovered.
Maintain strict isolation from production CAM Live. Use research copies and independently evaluated controlled environments.
Investigate and implement the following:

1. Persistent analytic learning across warm starts, with stable or versioned feature representations.
2. Evidence-aware parameter updates that distinguish verified informative outcomes from bootstrapped or near-zero-information targets. Measure whether each update improves actual predictions.
3. A unified learning operator through which every parameter-writing pathway passes, including provider-specific updates, optimizer weight decay and normalization-state changes.
4. Persistent cross-run retention baselines that detect destructive changes across the entire learning lineage.
5. Direct functional plasticity measurements rather than relying solely on weight norms or representation rank.
6. Independent evaluation of learned decision usefulness. Compare frozen, context-only, retrieval-only, parametric and combined learning conditions under matched controlled tasks.
7. A complete audit of the relationship between prediction accuracy, learned value calibration and actual behavioral improvement.
8. Fresh-process evaluations demonstrating that experience-derived improvements persist in learned neural parameters.
9. Ablation experiments establishing which of the existing 86 million trainable parameters contribute to useful learning and whether the current shared experiential architecture is unnecessarily complex.
10. A simplified CAM research variant that learns reusable world mechanisms and plans using those mechanisms, compared directly against the existing CAM architecture.

Do not artificially increase learned-policy authority, bypass existing verification or safety gates, or deploy unvalidated changes to the live agent.
The objective is to establish genuine, independently verified parametric learning in CAM while the larger continual-learning initiative investigates mathematically protected cumulative intelligence.
Maintain separate experiment results for this workstream and integrate successful components into the eventual continual-learning candidate.

## Part 7 — Developmental Neural Intelligence and Open-Ended Continual Learning (operator directive, verbatim, received 2026-12-10 ~04:20 UTC)

CAM Research Initiative: Developmental Neural Intelligence and Open-Ended Continual Learning
1. Research leadership directive
Fundamentally reconsider our approach to solving catastrophic forgetting and building cumulative neural intelligence.
The previous continual-learning initiative has produced substantial mathematical analysis, literature research, experimental infrastructure and several promising restricted learning mechanisms. However, it has not produced a commercially compelling or scientifically transformative continual-learning architecture.
We have spent too much time performing increasingly rigorous comparisons of architectures that are fundamentally too similar, on benchmarks that are too narrow.
We have demonstrated exact cumulative learning in restricted model classes. We have demonstrated protected neural computations. We have demonstrated that versioned mechanisms are useful when the environment's structure is known.
We have not demonstrated an intelligence that continually develops increasingly powerful nonlinear representations, acquires generalized capabilities from experience and reliably retains those capabilities.
That is now the central research objective.
Do not approach this as another incremental improvement to VCEN, REX, CRISP or a particular existing architecture.
Approach this as a fundamental investigation into how neural intelligence should be designed if lifelong learning were a primary architectural requirement from the beginning.
2. Existing research context
Repository:
https://github.com/fnstggl/agentrs
Research branch:
research/cam-continual-learning
Latest independently inspected remote commit:
7910f96408dc04f7c38be9be730be34de61b3eec
Research directory:
research/continual_learning/
First inspect the actual current branch and recover any newer work.
Read and understand:

* REPORT.md
* STATUS.md
* NEXT_SESSION.md
* DIRECTIVE.md
* lit/CONSOLIDATED_REVIEW.md
* reviews/R2/
* reviews/R3/
* reviews/R4/
* reviews/R5/REPORT.md
* reviews/R6/REPORT.md
* reviews/R7/REPORT.md
* reviews/R8/PLAN.md
* cam_rehab/INTEGRATION_REPORT.md
* theory/
* proposals/
* kb/claims.md
* kb/disagreements.md
* kb/open_questions.md

Do not repeat completed research unnecessarily.
Recognize the following established limitations.

1. Exact analytic learning over frozen features does not solve continual nonlinear representation learning.
2. Exact joint-training equivalence does not guarantee retention of individual capabilities.
3. Protected computations can remain intact while generalization deteriorates.
4. Mechanism-based architectures performed substantially better when provided with the environment's structural layout, but often failed without it.
5. Most candidate advantages disappeared after stronger memory-matched and information-matched comparisons.
6. The remaining small advantages on E-B4 do not justify another extensive confirmation campaign.
7. CAM-type neural learners improved over their initial weights on informative tasks but did not outperform retrieval of the same verified experience in any of the 30 reported Level-6 comparisons.
8. The research rehabilitation fixed several integrity deficiencies but did not establish greater decision-making capability.
9. Previous experiments were overwhelmingly small-scale, CPU-only and synthetic.
10. The previous research initiative largely abandoned continually learned nonlinear representations.

Do not interpret these findings as evidence that a fundamental solution cannot exist.
Interpret them as evidence that the architectural search needs to become more ambitious.
3. Revised primary objective
Discover a neural architecture capable of continuously increasing its intelligence through experience while preserving useful previously acquired capabilities.
The objectives, in order of priority, are:

1. Cumulative intelligence and generalization.
2. Zero irreversible destructive forgetting.
3. Persistent plasticity.
4. Positive forward and backward transfer.
5. Learning increasingly expressive nonlinear representations.
6. Efficient active computation.
7. Efficient total parameter growth.

Parameter count is not a hard constraint.
We are comfortable allowing the model to grow substantially if this produces genuine additional intelligence.
Do not impose permanently fixed architecture, fixed layer count, fixed latent dimensionality or fixed total parameter count as a fundamental assumption.
Investigate developmental neural architectures whose computational structure can evolve as they learn.
We would rather construct a larger model whose intelligence genuinely compounds than a smaller model whose capabilities remain static.
Resource efficiency remains important, but it must not prematurely eliminate promising architectural directions.
4. Investigate and adopt appropriate autonomous research skills
Inspect the following research frameworks:
https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep
https://github.com/karpathy/autoresearch
https://github.com/chgagne/claude-skills-research
https://github.com/Aditya-Tandon/claude-research-skills
Investigate additional high-quality autonomous machine learning research systems where relevant.
For ARIS, prioritize:

* Idea discovery.
* Literature investigation.
* Novelty assessment.
* Research refinement.
* Experiment planning.
* Experiment bridge.
* Independent cross-model review.
* Research knowledge management.

Do not prioritize manuscript writing or publication-oriented review scores at this stage.
We are trying to discover an architecture, not optimize a paper's appearance.
Inspect the actual SKILL.md files and supporting scripts.
Pin repository revisions. Review licenses, external dependencies, network operations and instructions before installation or execution.
Install only relevant, reviewed skills into an isolated research workspace.
Do not allow third-party research workflows to access production credentials, live-agent state, unauthorized external services or unrelated server resources.
Where external reviewers or models are already authorized and available, use them for genuinely independent architectural criticism.
If external model access is unavailable, use isolated Claude subagents with independent contexts and research assignments.
Adapt the strongest aspects of Karpathy's autoresearch loop:

* Small, decisive experimental iterations.
* Clear hypotheses.
* Reproducible modifications.
* Bounded computational budgets.
* Durable experiment records.
* Rapid keep/discard decisions.
* Cumulative knowledge of failed ideas.

Do not adopt a single-metric greedy optimization loop that sacrifices retention, plasticity or transfer.
Develop a project-specific continual-intelligence research skill and persistent research leadership instructions so that future sessions maintain this mission.
5. Establish a new research organization
Spin up as many independent researchers as scientifically useful within authorized resource limits.
Do not assign every research agent a variation of the same architecture.
Establish independent teams with substantially different intellectual approaches.
Team A: Developmental neural networks
Investigate architectures that grow in depth, width, latent dimensionality and computational expressivity.
Study function-preserving transformations, network morphisms, progressive networks, dynamic expansion, constructive neural networks and neural architecture search.
Team B: Fundamental learning operators
Investigate alternatives to standard sequential gradient descent.
Study analytic learning, local learning, Bayesian learning, functional optimization, learned optimizers, energy-based learning and constrained optimization.
Team C: Hierarchical representation learning
Investigate how an intelligence can continually discover new abstractions while preserving the meanings of old abstractions.
Study sparse autoencoders, hierarchical latent variables, object-centric learning, predictive coding, disentanglement, latent program induction and representation versioning.
Team D: Compositional neural intelligence
Investigate how learned neural computations can become reusable functional primitives.
Study neural module networks, compositional lifelong learning, modular transformers, mixtures of experts, hypernetworks, neural program synthesis and learned interfaces.
Team E: Biological and complementary learning systems
Investigate rapid experiential acquisition, slow consolidation, neurogenesis, selective plasticity, replay, memory reconsolidation and systems-level learning.
Avoid superficial biological analogies. Identify precise computational mechanisms that can be implemented.
Team F: Continually learning language models
Investigate persistent weight learning in pretrained transformers.
Study continual pretraining, continual instruction tuning, self-distillation, knowledge editing, adapter expansion, sparse memory layers, nested learning and test-time adaptation.
Team G: Experiential intelligence
Investigate how verified experience can be transformed into reusable training signals, synthetic learning examples, predictive mechanisms, generalizable skills and improved reasoning.
This team should focus on learning from experience rather than static labeled datasets.
Team H: Mathematical retention and guarantees
Investigate formal conditions under which existing computations can remain protected while new computations are acquired.
Identify impossibility results and their exact assumptions.
Do not let theoretical limitations for arbitrary fixed-capacity learning prematurely rule out expandable, structured or context-dependent learning.
Team I: Radical independent architectures
Assign multiple agents to develop architectures without seeing our earlier proposals initially.
Ask them to reason from first principles and consider alternatives outside conventional neural networks.
Team J: Commercially relevant evaluation
Identify the smallest convincing experimental demonstration that a continual-learning architecture provides meaningful value over conventional frozen-model agents.
Design experiments around actual acquired capabilities, sample efficiency, reliability and cost.
Team K: Independent scientific critics
Challenge all major architectural hypotheses.
Identify known prior art, hidden assumptions, leakage, weak baselines, missing comparisons and potential counterexamples.
These teams are starting points, not limits.
Spawn specialized subagents whenever an important question requires deeper investigation.
The coordinator must allocate resources according to expected scientific value rather than merely keeping every agent busy.
6. Change how we conduct literature research
The previous initiative indexed approximately 499 papers. Do not measure progress by increasing that number.
A collection of abstracts is not deep scientific understanding.
Select the papers most relevant to our fundamental architectural questions.
Read their full methods, mathematical derivations, appendices, limitations and available implementations.
For important papers, reproduce their central mechanisms or independently implement simplified versions.
Prioritize primary sources and code over secondary summaries.
Identify:

* What problem the paper actually solves.
* What persistent information its learning rule retains.
* Which assumptions make the method work.
* What information is available during inference.
* Whether the representation itself learns.
* Whether the model can grow.
* Whether its previously acquired capabilities are protected.
* Whether it demonstrates positive forward transfer.
* Whether it survives process restarts.
* Whether the learning method has been tested at realistic scale.
* Why it cannot already solve our complete objective.

For each highly promising research direction, construct a detailed technical synthesis that connects multiple papers and identifies what happens if their mechanisms are combined.
Do not simply summarize papers one after another.
Investigate research that contradicts our current approach.
Search citation graphs, relevant research labs, conference proceedings and current open-source implementations.
Prioritize ICLR, ICML, NeurIPS, COLM, CoLLAs, ACL, EMNLP, AAAI, Nature Machine Intelligence, JMLR and relevant theoretical research.
Update prior literature findings when stronger evidence exists.
7. Research question A: Can neural networks develop without overwriting existing intelligence?
Investigate function-preserving neural expansion.
Starting references:

* Net2Net.
* Network Morphism.
* Progressive Neural Networks.
* Dynamically Expandable Networks.
* Learn to Grow.
* PackNet.
* Hard Attention to the Task.
* Local Module Composition.
* Self-expansion through mixtures of adapters.
* Continual neural architecture search.

Investigate transformations:
f_new(x) = f_old(x)
at the moment of architectural expansion.
Explore:

* Widening hidden layers.
* Inserting identity-preserving layers.
* Adding residual computational pathways.
* Adding attention heads.
* Growing feed-forward layers.
* Adding sparse experts.
* Expanding latent representations.
* Adding new memory layers.
* Developing new levels of abstraction.

A simple residual construction is:
f_new(x) = f_old(x) + g(x) h_new(x)
where the residual contribution initially equals zero.
The challenge is maintaining appropriate retention while subsequently training the new components.
Investigate whether the new computation can be trained while being provably inactive on protected regions or preserving protected functions through other constraints.
Do not claim that function-preserving initialization solves forgetting after additional training.
Investigate stronger invariants.
We want neural development, not merely the addition of frozen task-specific experts.
New computational pathways should be able to reuse old pathways and compose into previously impossible functions.
The architecture should become more expressive through learning.
8. Research question B: Can the model continually learn better features?
This is the central unresolved problem from the previous initiative.
For a neural model:
y = W phi_theta(x)
analytic learning can update W cumulatively, but changing theta invalidates the historical representation.
Investigate architectures that avoid this limitation.
Possible directions:
Immutable feature families
Preserve established feature functions while developing new feature functions.
phi_new(x) = concat(phi_old(x), psi_new(x))
Investigate efficient hierarchical feature construction and selective activation.
Representation transport
When a representation changes, learn a transformation that maps historical sufficient statistics or downstream parameters into the new feature coordinates.
Determine when such transformations are mathematically exact.
For an invertible linear transformation z_new = T z_old:
S_new = T S_old T^T
B_new = T B_old
Investigate extensions to nonlinear transformations.
Identify when information is irretrievably lost and when exact backfill is required.
New nonlinear basis functions
Discover features from systematic prediction residuals.
Do not rely solely on random feature expansion.
Investigate whether learned features correspond to genuinely reusable abstractions.
Protected feature subspaces
Study ways to preserve old representational functions while allowing changes in unused or newly allocated computational pathways.
Hierarchical semantic stability
Investigate representations with stable lower-level meanings and expandable higher-level abstractions.
Study whether additional abstraction layers can increase intelligence without invalidating previous computations.
Representation compatibility
Explore whether old and new representations can communicate through learned interfaces rather than requiring the entire model to share one continuously drifting latent coordinate system.
The output of this workstream should include genuinely new candidate architectures and executable implementations.
9. Research question C: Can intelligence compound through neural composition?
A conventional model often learns a complete mapping from input to output.
A compositional intelligence should learn reusable computational operations.
Represent a learned capability as a composition:
F(x) = C(f_1, f_2, ..., f_k; x)
where each f_i is a previously learned neural mechanism and C is a learned composition operation.
Investigate:

* Reusable neural functions.
* Object-centric representations.
* Mechanism discovery.
* Learned call graphs.
* Dynamic execution graphs.
* Sparse expert composition.
* Hierarchical planning.
* Recurrent computation.
* Learned interfaces.
* Shared intermediate representations.
* Neural program induction.

Do not provide the learner with the underlying true mechanism layout in the main evaluation.
We want the model to discover useful abstractions itself.
Use provided structure only as an explicitly labeled oracle condition.
Test whether the learner can:

1. Discover elementary mechanisms through experience.
2. Reuse them in unfamiliar contexts.
3. Combine them to solve novel tasks.
4. Learn higher-level mechanisms composed from lower-level ones.
5. Preserve lower-level mechanisms while developing new ones.
6. Recognize when a genuinely new mechanism is required.

Evaluate how capability growth relates to the number of learned mechanisms.
10. Research question D: Can experience become generalized neural knowledge?
We do not want the final system to rely exclusively on episodic retrieval.
Investigate how episodic experience can be used to teach the model persistent knowledge.
Study:

* Self-distillation.
* On-policy distillation.
* SEAL.
* Synthetic experience-derived training data.
* Generative replay.
* Latent replay.
* Active learning.
* Curriculum generation.
* Counterfactual prediction.
* Compression-based abstraction discovery.
* Learned teaching operators.

Develop an experimental pipeline:

1. The agent encounters an unfamiliar task.
2. It attempts to solve the task.
3. It observes independently verified feedback.
4. It extracts useful learning signals.
5. It generates or selects appropriate training examples.
6. It updates persistent neural parameters.
7. It later encounters a substantially different task that requires the acquired knowledge.
8. It demonstrates improved performance without receiving the previous solution.

Compare against the strongest retrieval and symbolic-memory systems.
Do not require episodic memory to be absent during training.
The important condition is that persistent neural knowledge contributes demonstrable additional intelligence.
Evaluate both retrieval-enabled and retrieval-disabled inference.
11. Research question E: Can catastrophic forgetting be prevented structurally?
Continue investigating mathematical guarantees, but expand the permitted architectural design space.
Compare:

* Parameter isolation.
* Function-preserving network expansion.
* Exact null-space updates.
* Protected residual pathways.
* Certified routing.
* Immutable feature functions.
* Cumulative evidence.
* Versioned neural computations.
* Reversible architectural transformations.
* Functional distillation with formal error bounds.
* Region-specific neural functions.

For each method, specify:

* The protected unit of knowledge.
* Its full dependency closure.
* What can change.
* What cannot change.
* Whether the guarantee covers individual samples, input regions or full functions.
* Whether the guarantee is exact or approximate.
* Whether the learner can still acquire genuinely new knowledge.
* What expansion is required.
* How the protected function remains accessible during ordinary inference.

Do not optimize retention independently of learning.
A model that preserves everything because it stops changing is not a successful continual learner.
12. Research question F: Can the architecture scale through sparse development?
Permit substantial total parameter growth.
Investigate keeping active inference costs relatively stable while the model develops greater knowledge capacity.
Potential mechanisms:

* Sparse mixtures of experts.
* Hierarchical routing.
* Product-key memory.
* Sparse neural modules.
* Conditional computation.
* Reusable shared attention layers.
* Dynamic execution depth.
* Localized training.
* Offloaded inactive parameter banks.
* Expandable low-rank modules.
* Shared computational primitives.

Track:

* Total neural parameters.
* Active parameters.
* Trainable parameters per update.
* Persistent state.
* Training FLOPs.
* Inference FLOPs.
* Memory bandwidth.
* Routing overhead.
* Learning efficiency.
* Newly acquired capabilities.

Investigate both modest growth and substantial growth.
Do not reject an architecture simply because it exceeds an arbitrary fixed-memory budget.
Instead, determine whether the additional capacity leads to genuine intelligence improvements.
Compare its performance with a conventional model given the same total parameters and compute.
13. Develop at least three genuinely different architecture families
Do not force all researchers to converge on one hybrid architecture.
The following are candidate research directions, not predetermined winners.
Family 1: Developmental residual intelligence
A stable neural core that continually develops new layers, branches and representations through function-preserving expansion.
New components can reuse established computations.
Protected functions remain available through immutable dependencies or certified activation paths.
Family 2: Hierarchical complementary neural intelligence
Fast experiential acquisition combined with continual nonlinear learning and slow consolidation.
Investigate whether the slow learner discovers abstractions that permit increasingly strong generalization rather than merely remembering previous examples.
Family 3: Compositional neural operating architecture
A system that represents knowledge as reusable neural computations connected through learned execution graphs.
The system develops additional computational primitives and progressively more sophisticated ways to compose them.
Family 4: Learned cumulative learning operators
An architecture in which the update rule itself is designed or meta-learned to preserve historical knowledge while acquiring new capabilities.
Train learned update operators across diverse experience streams and test transfer to streams not encountered during their training.
Family 5: Unconventional independent architectures
Allow independent teams to propose fundamentally different systems.
Do not require them to use transformers, gradient descent, fixed feature maps, conventional neural layers or our existing CAM architecture.
Every family should have a concrete mathematical formulation, implementation strategy, anticipated failure modes and decisive experimental tests.
14. Establish a commercially relevant benchmark hierarchy
Do not abandon mathematical sanity tests or standard continual-learning benchmarks.
However, do not make them the final objective.
Tier 0: Mathematical correctness
Use existing linear regression, rank expansion and protected-computation tests.
These verify mechanisms, not general intelligence.
Tier 1: Continual representation learning
Continue Round 8's Split CIFAR-100 and long-horizon MNIST work.
Include both fixed-budget and expandable-capacity conditions.
Measure whether representations genuinely evolve.
Tier 2: Nonlinear compositional learning
Construct environments requiring discovery of unknown nonlinear features and mechanisms.
Hold out combinations that cannot be solved through direct memorization.
Avoid benchmarks where fixed random features already solve the entire problem.
Tier 3: Continual language-model learning
Use small pretrained open-weight models appropriate to available resources.
Investigate progressively larger models when scientifically justified and computationally authorized.
Construct streams involving:

* New factual knowledge.
* New relationships.
* New reasoning rules.
* New skills.
* Conflicting contextual knowledge.
* Recurring regimes.
* Previously unseen compositions of learned skills.

Measure retention of both newly acquired capabilities and unrelated original capabilities.
Tier 4: Experiential agent learning
Investigate ServeLearnBench, Continual Learning Exam, CL-Bench, SkillLearnBench and other appropriate published benchmarks.
Read their papers and actual evaluation implementations.
Use existing symbolic world-model implementations as comparators where available and scientifically appropriate.
Distinguish contextual improvement from parametric improvement.
Tier 5: Realistic controlled agentic intelligence
Use independently verified Crucible environments, service environments, software tasks and other controlled professional workflows.
Require learning across genuinely different tasks and mechanisms.
Use sealed evaluation and prevent access to hidden environment state.
Do not make the system's live internet deployment part of the experimentation process.
15. Establish the core commercial demonstration
Our minimum meaningful product demonstration should be something like the following:
Two identical pretrained models begin with the same capabilities.
One remains frozen or uses the strongest conventional memory-based learning system.
The other uses our continual-learning architecture.
Both encounter an equivalent stream of experiences.
At multiple checkpoints, evaluate them on entirely new tasks requiring knowledge that could have been acquired through those experiences.
The continually learning model must demonstrate:

* Improved success on novel tasks.
* Better sample efficiency.
* Reliable preservation of previous capabilities.
* Persistent improvement after process restart.
* Demonstrable benefit from learned weights.
* Competitive or superior performance against retrieval.
* Reasonable computational cost.

The experiment must exclude the possibility that the apparent intelligence is explained entirely by retrieving stored solutions, privileged task information or a hand-coded planner.
Evaluate learning curves at multiple experience counts.
Suggested checkpoints: 0, 1, 5, 10, 20, 50, 100, 500 and 1,000 experiences, where practical.
Measure improvement on never-before-seen tasks, not merely repetition of training tasks.
16. Modify the Round 8 plan
Continue Round 8 as a useful diagnostic workstream.
However:

1. Add expandable architectures.
2. Include realistic parameter budgets in addition to tight-memory conditions.
3. Do not allow image-classification performance alone to determine whether a language-model architecture is worth investigating.
4. Treat the existing replay and frozen-feature methods as baselines rather than the limits of the architectural search.
5. Establish a parallel continual-language-model workstream.
6. Establish a parallel developmental-architecture workstream.

Retain CPU-only operation unless additional computational resources have been explicitly authorized.
A candidate should qualify for a request for additional resources based on the most relevant scientific evidence, not solely by beating replay on a small CNN.
Do not use GPUs reserved for other research or live systems.
17. Adopt a rapid discovery and falsification loop
The previous research process became excessively focused on confirmation.
We need two separate operating modes.
Discovery mode
Rapidly investigate architectural hypotheses using development environments.
Allow exploratory modifications.
Use simple implementations and bounded experiments to identify strong signals.
Keep records of failed ideas.
Do not require publication-quality verification for every exploratory experiment.
Confirmation mode
Only candidates showing substantial scientific promise advance to more expensive evaluation.
Freeze hypotheses, implementations and evaluation criteria.
Use independent evaluators, sealed tests, stronger baselines and sufficient seeds.
Distinguish exploratory findings from confirmed evidence.
Do not repeatedly tune against final held-out tests.
Do not spend multiple rounds confirming marginal advantages on a toy benchmark unless they establish a fundamentally important mechanism.
Prioritize experiments that change our understanding of what architectures are possible.
18. Implement a multi-objective research scorecard
Every candidate architecture should be evaluated across separate dimensions.
Retention:

* Average forgetting.
* Worst-capability forgetting.
* Transient forgetting.
* Protected computation integrity.
* Recovery from regressions.

Learning:

* New capability acquisition.
* Sample efficiency.
* Long-horizon plasticity.
* Learning speed relative to fresh learners.

Intelligence:

* Generalization to unseen tasks.
* Transfer across domains.
* Novel compositional capabilities.
* Improvement over the initial pretrained model.
* Improvement over retrieval-only systems.

Architecture:

* Total parameters.
* Active parameters.
* Representation growth.
* Computational expressivity.
* Persistent memory.
* Training cost.

Commercial relevance:

* Verified task completion.
* Cost per successful task.
* Experiences needed to reach a capability threshold.
* Human demonstrations needed.
* Reliability across repeated deployments.
* Improvement from accumulated experience.

Do not collapse everything into an arbitrary scalar reward.
Use Pareto comparisons and identify the mechanisms responsible for meaningful advantages.
19. CAM integration
CAM Live remains an important intended integration target, but do not constrain the architectural investigation to its current design.
The existing 85.6M trainable-parameter architecture has not demonstrated superiority over experience retrieval.
It is acceptable to replace substantial portions of CAM's experiential architecture if the evidence supports a fundamentally better approach.
Preserve the production system and all existing safeguards.
Use isolated research copies.
Investigate whether the strongest continual-learning architecture should:

* Replace CAM's existing experiential network.
* Become an additional developmental neural subsystem.
* Provide an evolving world model.
* Modify a pretrained transformer's internal computations.
* Grow neural modules integrated with the reasoning core.
* Use a combination of symbolic and parametric learning.

Do not assume that CAM's current interfaces or parameter allocation represent the ideal design.
The eventual architecture must demonstrate actual improvement in controlled agentic decisions.
20. Research coordinator requirements
The coordinator must continuously ask:

* Are we investigating a fundamental question or polishing a marginal result?
* Does this experiment distinguish competing architectural hypotheses?
* Are we using the right benchmark for the intended capability?
* Have we prematurely assumed a fixed-capacity architecture?
* Are we discovering new mechanisms or merely comparing known techniques?
* Are we learning new nonlinear representations?
* Is the intelligence improving beyond what memory alone provides?
* Does the current evidence justify further investigation?
* What would a leading independent machine learning researcher criticize about our approach?

Maintain a weekly or session-level strategic review within the research process.
Do not allow the project to drift into indefinite benchmark engineering, literature indexing or confirmation of insignificant improvements.
The objective is scientific discovery.
21. Deliverables
Create a new research workstream with:

* Updated research charter.
* Project-specific Claude research skill.
* Verified literature synthesis.
* Independent architectural proposals.
* A research question and hypothesis registry.
* Executable prototypes.
* Rapid experimental iteration framework.
* Standard continual-learning benchmarks.
* Continual language-model benchmarks.
* Experiential agent benchmarks.
* Independent evaluations.
* Negative results.
* Retention and learning curves.
* Parametric learning ablations.
* Architectural scaling analyses.
* Commercial usefulness assessments.
* Reproducible experimental artifacts.

Maintain a concise frontier document showing:

1. What is established.
2. What has failed.
3. What remains unknown.
4. Which architecture is currently strongest.
5. What its most important limitation is.
6. Which experiment should be run next and why.

Commit and push important intermediate milestones.
Preserve all research artifacts necessary to resume after usage interruptions.
22. Ultimate research mandate
We are not trying to publish another incremental paper about catastrophic forgetting.
We are trying to discover whether artificial intelligence can be designed to develop cumulatively throughout its lifetime.
Can a neural network discover increasingly powerful representations through experience?
Can it expand its computational architecture when necessary?
Can it preserve previous intelligence while developing new intelligence?
Can it compose acquired capabilities into entirely new capabilities?
Can it improve beyond the strongest frozen-model and memory-based alternatives?
Can its intelligence compound rather than merely accumulate information?
Do not assume the solution exists within conventional continual-learning methods.
Do not assume we need to retain a fixed parameter count.
Do not accept perfect memory without generalization.
Do not accept generalization that destroys previously acquired intelligence.
Use extensive literature research, independent scientific deliberation, first-principles mathematical reasoning, architectural invention, rapid experimentation and rigorous validation.
Begin by auditing the current research frontier, investigating and selectively adopting the research skills, organizing genuinely independent architecture teams and developing decisive initial prototypes.
Continue the existing Round 8 work where useful, but do not let it define the entire scientific mission.
Our goal is to discover the strongest architecture for cumulative, persistent, developmental neural intelligence that we can actually demonstrate.
