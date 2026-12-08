# Operator directive (verbatim, received 2026-12-08)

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
