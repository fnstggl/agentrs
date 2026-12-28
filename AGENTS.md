<!-- AgentRS v3.1 owner priority -->
# Current research instructions for CPU on claude/great-ptolemy-vzat1v

For new AgentRS work the owner's v3.1 research priorities supersede older conflicting research priorities, including old precedence language below. Preserve existing permissions, constraints, preregistrations, freezes and evidence. Follow current user instructions.
Reproduce the persistent 8-to-32 fork, isolate the missing computation, then challenge the GPU path independently.
Read v3/CONTRACT.md and coordination/V3_CPU.md on startup, resume and after compaction. If that sidecar is absent, begin the first paired experiment. Before new v3 campaigns and reports run from repo root
`python3 -I -B v3/guard.py check cpu b5bc32016ba450da13cde7dbeae70da40f490240ac2e1b4bf5b1c45f70181be7`
If the package is missing, recover the owner's verified copy. Keep existing registered work separate. Never infer progress from check success. Resume the last unresolved scientific decision. A failed experiment is valid evidence. A detached demo is insufficient.
<!-- End AgentRS v3.1 owner priority -->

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
