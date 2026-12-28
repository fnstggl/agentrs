# A scientist that gets better at learning

This is a proposed implementation ladder for AgentRS. Keep the existing contract,
registered experiments and spending limits intact. Engineering is a transfer
exam. The training objective is to acquire unfamiliar capabilities and revise
the process of discovery so that later investigations cost less.

## The first decision

Would changing a researcher's history of discoveries change its next question,
and would that question help it learn a new mechanism more cheaply? A system
that recognizes yesterday's law and applies it unconditionally fails this test.
R000045 still comes first. Preserve the pending replay, reset and restart
comparisons and add the memory test as a separate development contrast.

## What to build in the existing investigator

Keep one production caller for ordinary research, transfer and recursion.
The code beside this file is a reference experiment. It has a hand-built update
and no recursive editor. Do not count it as a new integrated investigator.

- A host owns the unknown system, intervention capability, data budget, clock
  and private judge. Only the host can execute a proposed artifact. An
  observation is a receipt with opaque experiment ID, charge, inputs and
  measured outcomes. Future outcomes and task labels stay on the host.
- A shared recurrent core repeatedly transforms a workspace containing beliefs
  about mechanisms, predictions under interventions, and unresolved residuals.
  Use the current full-scale workspace before starting a second one. Keep the
  competing hypotheses individually addressable. A distribution over answers
  alone cannot say what two mechanisms disagree about.
- A proposal is a typed, bounded graph of computation with bindings to observations,
  hypotheses, state and memory. Permit new edges, learned latent variables,
  recurrence and factorization. Keep edits of the researcher distinct from edits
  of its tools. Compare the unrestricted proposer with the same language under
  random and cost-aware search. Log all human-supplied primitives.
- A memory entry contains a small executable computation, the conditions under
  which it worked, forecasts on diagnostic interventions, and counterexamples.
  Implement applicability as predicted benefit over the best fallback on a
  separate problem. Counterexamples update applicability. Retain provenance,
  cost and confidence separately. Compare to replay with equal bytes and compute.
- A trainer buys branches on practice systems. Supervise predictive distributions
  and the value of decisions separately. Estimate action value by continuing
  from the same state under the same remaining budget, with an alternative
  action or an immediate stop. Include delayed effects on the next problem.
  Do not train a selector solely to agree with the predictive model.
- Keep a stable judge, budget, independent baseline, source splits and promotion
  rule outside all generated changes. Research tools cannot edit these.

## How to work one task at a time

At resume find the first unresolved scientific decision in the current worker
checkpoint and reviews. Pick one task below that resolves it. Record task ID,
source SHA, common snapshot, two competing predictions, cost cap, artifact,
falsifier, per-unit evidence and next decision. A code path is ready when a
deliberate break changes the relevant test. Mark capability only after a real
paired gain. If an effect fails, keep the negative result. Two substantive
rounds on a proxy without downstream improvement retire that proxy. No extra
tuning of exposed test cases. Respect the separation of the worker branches.

### Gate 1. Can the same investigator learn from later evidence?

1. **G01, GPU.** At swm/src/swm2/v3gpu/episode.py research_episode, trace the
   actual LAB.Plan route. It currently rejects supplied state. Add explicit
   continuation or use the stateful route with equivalent fresh deployment.
   Store only public note fields. Recover graph, optimizer state if any, slots,
   priors, supported hypotheses, memory view, key streams, spend and paid history.
   Two restores with identical observations must produce the same next action
   under deterministic replay.
2. **G02, CPU.** At swm/src/swm2/v3cpu/swap.py create a separate development
   host that exposes one body and a prefix at a time. Supply the first eight rows
   identically. Change every future label. Require identical early forecasts,
   choices and state. Retain the registered packet unchanged.
3. **G03, GPU.** Fork at eight into 24 new, replay, computation only, new rows
   with topology locked, and reset of research state while retaining the same
   available data, tools and remaining budget. Add a separate full-budget restart
   on 32 and the strongest conventional 8/32 learner. Key all choices by
   recipient, intervention and step. Account for rejected branches.
4. **G04, CPU.** Recompute paired held-out error and the edge over the conventional
   learner at 8, 16, 24 and 32. Subtract the eight-row edge. Report new vs
   replay, reset and restart individually. A positive new vs replay contrast
   alone credits additional information. If reset ties, inspect the first
   decision at which the state should have helped before changing capacity.
   Preserve F91's same-topology refits and inherited pool in parallel.

### Gate 2. Can it tell when its old theory fails?

5. **G05, CPU.** Generate disjoint practice and test streams. For each source A,
   pair fresh recipients B with identical first eight observations and the same
   choices and prices. Outside this observed region one relationship persists,
   one reverses or changes a hidden cause, and one is independent. Randomize
   coordinate names, site and magnitude. Do not include a regime ID. Check
   analytic indistinguishability on the prefix. Construct a cheap allowed
   intervention that separates the possibilities and a matched placebo.
   A fully uninformative twin should reward saving the budget. Keep irreducibly
   ambiguous cases in the denominator.
6. **G06, GPU.** Before the first purchase require at least two hypotheses to
   output probability distributions for each admissible action. Save the
   chosen action, competing predictions, estimated remaining value and price.
   Allow the policy to decline. At least one case must require a two- or
   three-step sequence with little immediate value. Hold the first diagnostic
   fixed, cross the outcome between twins and measure the next action.
7. **G07, GPU.** With the same eight-row snapshot compare always using A,
   forgetting A, raw replay, a cheap residual-based applicability test, a trained
   blind policy and learned memory revision. All arms see the same general
   language. Try a structural edit triggered by the measured discrepancy.
   Export its graph and refit all target weights in a fresh process. Replace
   the edited subgraph with its parent, then restore it. Match refit keys.
8. **G08, CPU.** Score identical splits by condition including untouched and
   no-slot cases. For a new development pilot predeclare a 10% reduction
   in later-task MSE against the strongest practice-selected baseline, paired
   lower bound above zero, no loss greater than 2% on stable systems and lower
   loss on reversals. Use independent source groups and independent training
   lineages. Test the same policy on a third unseen mechanism. If the oracle
   cannot distinguish the cases, redesign the intervention. If the oracle can
   but the policy cannot, separate prediction, decision and revision using
   the same records before buying a larger run.

### Gate 3. Can it invent and retain a useful explanation?

9. **G09.** Save residuals before revealing a surprising observation. Permit
   that observation to trigger a new latent or computation. Require a prediction
   for an unbought intervention and a counterexample that would retire the idea.
   Separate evidence for invention from evidence for validation.
10. **G10.** At the actual graph writer expose a compositional change to
    dependencies or state. Compare frozen topology, coefficient-only adaptation,
    equal-capacity dense learner, same-language search and best fixed discovery.
    Verify the proposed node reaches the output. Compare risks when removing
    and restoring it, including after weight reset.
11. **G11.** Transfer only the validated operation and predicted scope to a
    later problem. Remove task parameters and donor IDs. Cross learned versus
    blind retrieval and correct versus foreign bodies. Demand a later-task
    gain beyond identical data replay, with benefit lost on removal and
    recovered on restoration.
12. **G12.** Evaluate streams at 0, 8, 32, 128, 512 and 2048 previous problems
    if feasible. Use one moving learner and a hard memory cap. Cross frozen
    parameters with old, new, empty and equally sized rehearsal memories.
    Interleave unrelated contexts and revisit earlier ones. Record acquisition
    cost, interference, forgetting and transfer after misleading evidence.
    Compare with equally practised ordinary training and random histories.
    An early jump followed by a plateau does not establish compounding.

### Gate 4. Does the process transfer beyond its training environments?

13. **G13.** Freeze the research procedure. Reset domain heads and isolate prior
    experience. On genuinely unseen ML sources and target architectures let it
    diagnose a failure, buy forks, change structure or learning rules, export
    and train from random weights. Match strong tuned training and search. Use
    examples and all-in compute to a fixed private quality. Include failures.
14. **G14.** Introduce an independently authored non-ML system. Give each
    method the same interface documentation, public experiments, tools and
    costs. Transfer the policy alone, then add memory and finally the full
    prior. Keep a direct-training control that spends the preparation budget
    in the target domain. Learning the adapter is charged.
15. **G15.** Use engineering only as a held-out application. First replace
    investigate.py's proposal call with a frozen adapter to the same researcher.
    Then use unseen hardware, workloads or constraints. On kernels validate
    numerics, layouts and fresh randomized timings against tuned libraries.
    On RTL require a specification, functional equivalence under hidden tests,
    throughput, critical path, area and power under one frozen toolchain.
    No proxy for fabricated silicon and no autonomous external deployment.
    Other transfer tests should include unrelated mechanism families.
16. **G16.** Compare with people only through matched tasks with equivalent
    starting information and tools, recording prior expertise, observations,
    interventions, time and failures separately. Never map human time to
    machine FLOPs by fiat. No human or frontier equivalence without direct study.

### Gate 5. Can it improve the process that makes discoveries?

17. **G17.** Define target T, researcher R, parent improver P and upstream
    improver I as separately restorable objects. Freeze the external scoring
    and admission machinery. Permit edits to proposal, belief update, memory
    applicability, experimental design and the editing procedure itself.
    Reject equivalent edits by canonical structure and behavior on development
    traces. Train and score delayed changes for long enough to act.
18. **G18.** Freeze I0 through I3 across independent lineages. Preserve rejected
    generations unchanged. Cross every version with identical fresh P copies.
    Remove I. Give each resulting P the same budget to edit fresh R copies.
    Remove P. Score those R copies on untouched T. Test an unseen R architecture.
19. **G19.** With J defined before testing, compute the gain in J from P editing
    R relative to equally funded unchanged R. Compare those gains across I
    versions, holding R, initial P, history, memory and budget fixed. Include
    ordinary equally long practice, the best fixed edit, search, empty memory,
    and transplanting the older edit procedure back. Shuffle outcomes and
    execute null edits as negative controls. An upgrade that improves one
    solver, but leaves subsequent improvement ability unchanged, stops here.
20. **G20.** Replicate positive late-generation gains on fresh lineages and
    independent domains with all experiments charged. Require evidence for
    multiple successive improvements before claiming sustained recursion.
    Test a change in the rate separately before saying acceleration.

## What to measure every time

For a fixed quality target report the full success curve under a cap, failures
and censored costs. Show both observations and total compute, including
generation, analysis, selection, compilation, rejected work, retries, tests and
deployment. Give actual prior cost and the task count used for amortization.
Report matched quality at equal cost and matched cost at equal quality. A better
prior, improved use of observations, reuse of an abstraction, transfer of a
research procedure and recursive improvement are five separate conclusions.
No multiplication of isolated efficiencies.
