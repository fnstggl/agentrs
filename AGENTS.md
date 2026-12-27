# Standing instructions for research in this repository

These apply to all work on the learning-research track (`swm/`, `crucible/` research code). They come from the project owner (2026-12-25) and survive context resets.

**Before anything else read, in this order:**
1. `swm/results/swm3/discovery/RESEARCH_DIRECTIVE.md` - the owner's directive, word for word. It wins wherever documents conflict.
2. `swm/results/swm3/discovery/RESEARCH_STATE.md` - strongest learner, current bottleneck, next experiment, exact resume commands.
3. `swm/results/swm3/discovery/RESEARCH_BRIEF.md` - the full research specification it supplements.

**The question to keep returning to:** what is preventing this system from becoming a substantially better learner, and what new learning mechanism could remove that limitation?

**The directive in short (the full text is binding, this list is only a reminder):**
- The contribution is the *learning algorithm*. Engines, evaluation and self-improvement machinery only support it. Do not optimise for checklists, number of experiments or positive results.
- Effort: about 60-70% learning architectures, objectives, training and diagnosis; 15-20% environments; the rest evaluation, transfer and recursive improvement.
- Climb the competence ladder (levels 0-10). Each level needs a behavioural test, positive control, negative control, strong fixed baseline, learning-from-experience measurement, adversarial test and failure diagnostics. A level is never "achieved" because its component exists.
- At least two primary architectures must learn substantially different internal computations for processing evidence (recurrent world model, learned fast weights, relational/structural). Regression on engineered features, tuned coefficients, retrieval and hand-coded Bayes are baselines.
- Stage the training against the cold-start problem: excellent evidence first, then learned probing against a competent updater, then own trajectories, then joint. Compare with end-to-end from scratch.
- Before interpreting a failure show training adequacy: gradients, overfitting a tiny set, a known relationship on fresh episodes, log-spaced budgets, several capacities and learning rates. Still improving = "training-limited", not evidence against the idea.
- Run the fake-learning diagnostics A-F (evidence dependence, spurious correlation, delayed experiment value SCAN/READ, structural novelty by type, contradictory histories, representation insufficiency).
- On failure: find the binding limitation by controlled replacement (privileged planner, privileged representation, more evidence, more training, more capacity) and write it in the failure ledger before moving on. Test at least two materially different explanations.
- Separate "solves worlds better", "learns worlds better" and "produces better learners". Never attribute Claude's engineering to the autonomous learner.
- `python -m swm2.discovery.audit` must rebuild the status from saved results and return SUPPORTED / UNSUPPORTED / INCONCLUSIVE / NOT TESTED per claim. It must catch deliberately broken learners. A missing experiment fails the audit, a negative one does not.
- Never weaken an acceptance test silently. A result-informed change of a test is recorded and needs fresh confirmation data.
- Update `RESEARCH_STATE.md` after every substantial iteration.

**Limits:** local CPU only, $0 additional spending, no GPU rental, no paid APIs, no pretrained model inside the learner, no pushing or public submission without the owner's word. Keep sealed sets, reserved seeds, guards, preregistrations and earlier results as they are. Large artifacts stay out of git.

## Cycle 2 (from 2026-12-26): additional always-loaded summary

The owner's second directive is `swm/results/swm3/discovery2/RESEARCH_DIRECTIVE.md` (word for word). For new research it wins over the first where they differ. **After every context reset read it and `swm/results/swm3/discovery2/RESEARCH_STATE.md`** (current state, exact resume commands) before doing anything.

- **Objective:** a learner that acquires the process of discovering unfamiliar mechanisms, gets cheaper at it with experience, carries it to other kinds of environments, and then improves its own learning procedures.
- **Six capabilities, measured separately:** A learning a world, B learning to investigate, C learning to learn, D inventing representations, E improving the learner, F improving the improver.
- **Required loops:** evidence -> belief -> experiment -> evidence; surprise -> provisional abstraction -> test in another world -> library; measured weakness -> edit of the learner -> independent test -> next improver.
- **Experiments:** E1 corrected old learner, E2 multistep experiment policy by counterfactual branching, E3 representation invention from one surprise, E4 recurrent predictive learner, E5 structural variety, E6 physics to ML transfer (2x2), E7 real training at lower total compute, E8 open graph improvement, E9 improvers I0-I3 on matched fresh targets, E10 cost of unfamiliar mechanisms against experience.
- **Known defects of cycle 1** (do not repeat): no credit at 1, 9, 10 runs and never above 10; stored but unused planner depth; growth that did not preserve the function; no-op edits accepted; seeds depending on call order; optimizer state lost between budget rungs. Details: `PREVIOUS_EXPERIMENT_AUDIT.md`.
- **Never:** rewrite earlier results, call engineered choices learned, show confirmation outcomes to the learner, count renamed or repeated records, turn a missing experiment into a verdict, invent human reference numbers.
- **Verification:** paired worlds, clusters = families, several training seeds, controls (random, wrong, shuffled, oracle), all compute charged including failures, freeze before confirmation. Execution status and scientific status are separate.
- **Limits:** local CPU, $0, no GPU, no paid API, no pretrained model in learner or improver, **no push and no pull request without the owner's word**, artifacts outside git, cycle 1 stays frozen.
- **Code:** `swm/src/swm2/discovery2/`, jobs `swm/experiments/swm3/discovery2/run.py`, records `swm/results/swm3/discovery2/`, tests `swm/tests/swm2/discovery2/`.
