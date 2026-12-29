# AgentRS implementation tickets

[Operating guide, algorithms, gates and stop rules](INVENTION.md) · [Machine-readable queue](roadmap.json) · [Read-only dispatcher](roadmap.py)

Each ticket has one accountable role. C handles environments and measurement, L the learner, V independent verification. Use a development copy. File names under lab/ are proposed paths relative to evidence/. A01–A03 run existing code. Every later ticket specifies new work, even where it imports a previously tested component. The order is the default serial path. Read the gate rules before starting. Each ticket includes its own test and artifact. No positive scientific result is promised.

## A. Reproduce and lock the boundary

### A01 · V · control_check.py • exhaustive

Reconstruct all twin boards in the fixture, every button including stop and each of the 64 deployment inputs.

**Acceptance.** Existing exhaustive() returns true. Flipping only the hidden wire leaves all eight rows unchanged.

**If it fails.** Repair fixture before training.

### A02 · L · control_actor.py • train

Reproduce the mean-pooling actor and compare the final polarity split to control_polarity.json.

**Acceptance.** Seeds 10 through 17 reproduce six one-sided selectors. Replaying the same seed yields byte-equivalent metrics.

**If it fails.** Check NumPy version, thread count, random stream and array shapes.

### A03 · V · control_power.py • train

Reproduce the fresh comparison on seeds 24 through 39 using the recipe in the guide.

**Acceptance.** Both-goal mean .952393 versus .394897 within .000002. Preserve any platform mismatch.

**If it fails.** Do not refit to these seeds. Record discrepancy and isolate the first mismatched trace.

### A04 · C · lab/schema.py • Step, View, Goal, Bill

Define immutable typed public events, padded legal action tensors, a goal carried separately and a host-only truth record. Start with the guide interface.

**Acceptance.** Round-trip three unequal episodes. Policy payload has no seed, hidden state, source, task ID or outcome of unchosen actions.

**If it fails.** Fail closed on extra fields.

### A05 · C · lab/port.py • FixturePort

Wrap control_rig.build and intervene behind reset, observe, step and commit. Only host may hold Host. A submitted model is pure data.

**Acceptance.** Every A01 intervention matches this port. A policy cannot import a grader or obtain a host reference.

**If it fails.** Move the host into a separate process with a bounded message pipe.

### A06 · V · lab/privacy.py • audit

Run paired states with opposite truth and identical visible history. Alter filenames, IDs, ordering and the scoring set without altering inputs.

**Acceptance.** All logits and proposed actions match bit for bit before the first informative reply. A deliberately leaky fixture is rejected.

**If it fails.** Identify the leaking field and invalidate affected dev data.

### A07 · C · lab/cost.py • Meter

Charge training, simulated and real transitions, resets, compute, search attempts, rejected edits, storage, transport and fresh fits separately.

**Acceptance.** A scripted failed edit and a replay cost work even when they yield zero new observations. Reconcile totals with event rows.

**If it fails.** Disable any efficiency claim until totals reconcile.

### A08 · V · lab/split.py • Manifest

Separate generator implementation, mechanism, appearance and seed. Assign train, development and confirmation by entire source before training.

**Acceptance.** Collision tests catch renamed copies and shared truth tables. Only disposable development material in CI.

**If it fails.** Resplit before selection. Never promote exposed material back to holdout.

### A09 · L · lab/run.py • episode

Run an unchanged mean or power model through the port, persist pre-reply forecasts, action, bill, reply, state digest and export.

**Acceptance.** One command runs a complete world. Offline replay reproduces the choice, export and bill. No training import in judge.

**If it fails.** Compare first divergent event with the fixture.

## B. Make controlled experimentation possible but optional

### B01 · C · lab/worlds/bench.py • Console

Start from six toggles and three outputs. Expose single button press, sample, reset, act and finish. Press mutates a setting but gives no lamp reading. Sample costs one. No action named compare or isolate.

**Acceptance.** A human script can vary zero, one or several factors, waste a sample and stop. No hidden free read on reset.

**If it fails.** Fix the action interface.

### B02 · C · lab/worlds/pairs.py • twins

Construct twins where different wires drive the goal lamp. Eight free commissioning rows must match. Hide command bindings behind per-world permutations with visible settings.

**Acceptance.** A brute-force solver finds a separator within the cap. On the pairs designated impossible it finds none. Score those separately.

**If it fails.** Reject unidentifiable generator cells before any learner output.

### B03 · C · lab/worlds/nuisance.py • variants

Add independently shuffled distractors and a switch that changes many visible lamps while leaving the rewarded outcome unchanged. Include a costly optional reset.

**Acceptance.** A pure novelty rule wastes a test on at least one fixed witness. An optimal planner declines that test.

**If it fails.** Rebuild the witness, never curate on learner failures.

### B04 · C · lab/worlds/coupled.py • actuators

A press may move two settings. Construct cases needing two or three presses for a fair comparison. Only expose the resulting settings.

**Acceptance.** At least one frozen pair needs a compensating press. No single press suffices by exhaustive search.

**If it fails.** Make the affected pair diagnostic only if unreachable.

### B05 · C · lab/worlds/exceptions.py • alternatives

Mix cases where one-variable tests suffice, only a joint change reveals an interaction, the mechanism drifts, or the initial evidence is sufficient.

**Acceptance.** The best action differs across the four types. Supply neither type nor best action to the model.

**If it fails.** If the same policy solves all, the fixture cannot establish selectivity.

### B06 · V · lab/oracle.py • plan

On small instances enumerate hidden alternatives, legal actions and observed futures with finite-horizon dynamic programming. Include immediate commit and residual budget in the key.

**Acceptance.** Matches exhaustive sequence trees at horizons one through three. Hand cases include costly stop, delayed information and impossible identification.

**If it fails.** Keep this code on the grading side only.

### B07 · V · lab/twins.py • change_goal

Clone a snapshot and change only the objective so the best experiments are disjoint. Include neutral goal rewrites with the same optimum.

**Acceptance.** Identical histories, disjoint optimal actions for switched pairs and identical action sets for neutral pairs, verified by B06.

**If it fails.** Discard invalid constructed pairs before training.

### B08 · V · lab/probes.py • detect

Classify completed traces offline. Mark two readings with identical nuisance settings and differing decisive factors, adjusted for resets and drift. Include compensated changes.

**Acceptance.** Blinded hand traces distinguish a true comparison, two random changes, a lucky success, a compensated change and an irrelevant matched pair.

**If it fails.** Treat frequency as descriptive until severing confirms value.

### B09 · C · lab/deploy.py • Challenge

Freeze the learner before issuing fresh goals. Score final actions on inputs withheld from exploration, including counterfactuals where easy correlations break.

**Acceptance.** Returning a good forecast but an incorrect action gets zero success. An oracle solves the feasible cases. No grading feedback during investigation.

**If it fails.** Repair scoring before any adaptive model.

### B10 · V · lab/human_port.py • render

Build a local human interface from the same serialized events, icons, action costs, deadlines, reset affordances and tutorial. No automated hints.

**Acceptance.** A recorded action list on both interfaces produces identical observations, charges and outcomes. No participants at this step.

**If it fails.** Match information before attempting comparisons.

## C. Build one learner and isolate the source of its decisions

### C01 · L · lab/adapter.py • encode

Map each visible item to type, value, local identity, age and presence. Map actions to handles with arguments. Only format conversions per environment.

**Acceptance.** Renaming or permuting handles merely permutes scores after undoing the map. No features for correlation, switch pairs or best tests.

**If it fails.** Keep hand features in a separate baseline.

### C02 · L · lab/core.py • update

Add one recurrent state carrying the episode prefix. Begin with width 128 GRU, pooled item embeddings, action, reply, goal and remaining budget.

**Acceptance.** Changing the last reply changes state, padding does nothing, reset clears only local state. A two-episode recall fixture beats a stateless stub.

**If it fails.** Fix state lifetime before scaling.

### C03 · L · lab/heads.py • act

Score each allowed action from recurrent state, action embedding and goal, including sample and commit. Sample during training and use a declared evaluation rule.

**Acceptance.** Illegal moves have zero mass. Two goals can reverse action order at fixed history in a gradient test. Stop is reachable.

**If it fails.** Check goal path to every logit, including ranks among non-stop actions.

### C04 · L · lab/heads.py • predict

Use three independently initialized heads for next visible changes, reward and terminal success. Log rival predictions for at least two actions before the reply.

**Acceptance.** Predictions normalize and cannot change retroactively. A tiny deterministic rollout can be overfit. Held-out outcomes never enter state.

**If it fails.** Fix time indexing or target leakage.

### C05 · L · lab/train.py • recurrent

Train a conventional recurrent policy on realized return minus observation and action costs. Use a value baseline, clipped updates and fixed rollout cap. Include outright failures.

**Acceptance.** Outperforms random on the easy development tasks. Randomizing reward destroys improvement. Save weights at zero and every experience checkpoint.

**If it fails.** Reproduce the easiest fixture before enabling auxiliaries.

### C06 · L · lab/simulate.py • branch

Roll out learned heads on proposed action sequences. Sample hidden state once per trajectory and keep competing branches distinct. Never call true transitions during imagination.

**Acceptance.** Forcing a known toy model reproduces its branch probabilities and value. Every simulated step is metered.

**If it fails.** Check that real and simulated API calls are separate.

### C07 · L · lab/plan.py • ordinary

Implement the fixed world-model planner using beam search with stop and a terminal value. Start with beam eight and horizon three. Preserve the strongest simple marginal information policy.

**Acceptance.** Matches B06 when given exact dynamics and an exhaustive beam on tiny cells. Search fits the common cap.

**If it fails.** Reduce beam and charge all failed searches.

### C08 · L · lab/policy.py • investigate

Predict change in downstream return from taking each legal action versus stopping. Use on-policy trajectories, actual replies and fresh terminal decisions. No auxiliary target for controlled pairs.

**Acceptance.** For paired development forks the sign prediction beats a constant on held-out outcomes. No oracle, posterior IDs or B08 tags enter the loss.

**If it fails.** If ranking fails inspect advantage targets, not auxiliary accuracy.

### C09 · L · lab/credit.py • branch_loss

On training-only clones compare buying, stopping and replay from identical state. Couple exogenous randomness while allowing future actions to diverge. Restore state between rollouts.

**Acceptance.** Changing only a later payoff changes the earlier action gradient. Replaying stored choices cannot stand in for live returns.

**If it fails.** Correct stale trajectories or clone errors.

### C10 · V · lab/baselines.py • suite

Plug random, fixed sequence, fitted input-only script, nearest-memory, correlation, entropy and replanning controls into the exact port. A blind planner may use the full prefix but no later reply to select tests.

**Acceptance.** Each gets identical legal observations and real fitting labels. The blind action sequence is invariant to changed post-prefix replies. Report actual work.

**If it fails.** Disqualify any control with less information or unused budget that it could profitably spend.

### C11 · V · lab/panel.py • compare

Train recurrent, planner and learned investigation variants from matched histories. Reserve a fourth slot for the structural model. Save complete learning curves, not winners.

**Acceptance.** Checkpoint scores are paired by world and training history. All four slots use the same judge. Unbuilt slots explicitly untested.

**If it fails.** Do not claim generality from the first panel.

### C12 · V · lab/causal.py • fork

Clone after the same eight observations including memory, optimizer, proposals, budget and RNG. Run new replies, replay, crossed buyer only, crossed reader only, full restoration and best restart on identical final traces.

**Acceptance.** Swap leaves genuine fit labels untouched. Replay acquires no information. Original and restored graphs and forecasts match. Charge the restart.

**If it fails.** Invalidate the contrast on any mismatch.

### C13 · V · lab/causal.py • cut

Block only matched comparisons after choice by substituting equally priced non-diagnostic moves. Compare to blocking an equal number of other actions and to a planner that can compensate.

**Acceptance.** The registered goal gains must shrink specifically under the targeted cut and return on restoration. Report all attempted substitutions.

**If it fails.** Without an effect call it a behavioral pattern only.

### C14 · V · lab/decide.py • source

Apply gate G1 to untouched variants, including joint-action, goal-change and stop cases.

**Acceptance.** Record pass, fail or inconclusive with paired bounds. A failed scientific gate still completes the ticket.

**If it fails.** Use the failure tree and permit at most two revisions on this proxy.

## D. Learn to change the representation

### D01 · L · lab/graph.py • Program

Implement typed acyclic dataflow plus explicit delayed state. Use read, write, gather, compare, combine, select, affine transform and bounded repeat. No domain opcodes or host calls.

**Acceptance.** Serialize and execute a two-state latch and delayed comparison in a clean process. Reject cycles without delay and every forbidden effect.

**If it fails.** Keep an interpreter before adding compilation.

### D02 · L · lab/export.py • bridge

Convert a grow_agent export into transition and output data nodes. Use a clean refit on new labels. Mark any retained partition explicitly.

**Acceptance.** word_exact._compare and lift_audit.equal agree on an equivalent renaming and a deliberately broken edge. No solver memory leaks.

**If it fails.** Fix the bridge before calling graph changes discoveries.

### D03 · L · lab/propose.py • edit

Encode prediction residuals with node activations. Generate a typed edge insertion, deletion, new state or subgraph replacement and its bindings token by token.

**Acceptance.** A held-out legal composition can be generated without its graph ID. Invalid proposals consume search budget and are logged.

**If it fails.** If only an index or coefficient changes, label it selection.

### D04 · L · lab/posterior.py • revise

Maintain competing graphs with likelihood on future observations, description cost and a scratch alternative. Reserve search for candidates absent from the initial beam.

**Acceptance.** Duplicating one proposal 96 times leaves its class mass invariant. Test the missed-edit prior pathology and cases where keeping is correct.

**If it fails.** Separate support failure from ranking failure before more search.

### D05 · L · lab/dissent.py • challenge

Generate a challenger from an unexplained transition or a cheap probe of an assumption shared by every survivor. Keep a no-change and a noise hypothesis.

**Acceptance.** On a crafted witness every old candidate agrees incorrectly. A newly generated executable edge predicts a different outcome before the experiment.

**If it fails.** If the correct primitive was added by a person record engineered expansion.

### D06 · L · lab/refit.py • choose

Evaluate candidates by forecasted terminal utility after readout refit. Compare direct agreement, random choice and simulation on identical proposals. Use real grading data only after selection.

**Acceptance.** One graph fixed at 16 remains byte-identical at 32. Output weights are new. Cross selection and fitting blocks in both directions and charge both.

**If it fails.** A mixture-only win stays a forecast result.

### D07 · V · lab/structural_test.py • twins

Use twins with identical evidence prefix and opposite required edits. Include no-change, relabel, different input, new state, changed interaction and absent mechanism.

**Acceptance.** Count proposal coverage, selection given coverage, false replacements, graph refit quality and fresh goals. Reverse only the selected edge and restore.

**If it fails.** If label permutations explain success withhold structural credit.

### D08 · L · lab/agent.py • step

Connect C08 to D03–D06 inside one live policy. Its proposed graph forecasts must affect actual purchase logits and its export must be the object deployed.

**Acceptance.** Ablating the communication channel changes the selected experiment in a discriminating witness. Trace a real reply through to one executable export.

**If it fails.** Stop stitching separately successful demonstrations.

### D09 · V · lab/decide.py • structural

Fill the fourth arm of C11. Compare with same learner without graph growth, best restart, full enumeration when tractable, matched random generation and a fixed graph library.

**Acceptance.** Gate G2 on novel required computations with provenance and causal substitution tests.

**If it fails.** If the fixed library wins, retain it as incumbent and localize missing expressivity.

## E. Transfer the procedure outside its training domain

### E01 · C · lab/external/contract.py • PortTest

Give the environment implementer only the port, goals, resource budget and examples of valid messages. Freeze core before seeing the new implementation or task outcomes.

**Acceptance.** Distinct source identity and implementation history. Independent designer certifies no shared reward templates or cloned causal graph.

**If it fails.** If built by the learner developer, label it development only.

### E02 · C · lab/external/control.py • Dynamics

Add a continuous state system with actuator delay, saturation and hidden mass. Require reaching a target while preserving stability. Charge actions, observations and reset.

**Acceptance.** A safe scripted reference succeeds. Correlated inputs make passive tracking insufficient. Identical snapshots replay under a fixed disturbance stream.

**If it fails.** Use bounded offline simulation and reject unachievable goals.

### E03 · C · lab/external/software.py • Job

Use local deterministic workloads such as compression or query planning with configurable operations and a correctness test. Train no target-specific rules into adapters.

**Acceptance.** A solution must preserve bytes or results on new jobs and save measured work. Include a deliberately wrong but fast solution that fails.

**If it fails.** If timing noise can flip a comparison use operation counts and repeat blinded timings.

### E04 · C · lab/external/team.py • Partner

Use two partially informed agents and a restricted signaling channel with new partners and permuted symbols. One sees the cause and the other can act.

**Acceptance.** Perfect information beats silent behavior. No shared random state leaks a message. Intervene on transmitted symbols.

**If it fails.** If message deletion has no effect, withhold communication credit.

### E05 · C · lab/external/grid.py • ThirdParty

Adapt one independent interactive suite from the guide without copying its rules. Pin code, rights, observation format, reset semantics and task split before use.

**Acceptance.** Replaying an allowed demonstration yields the published observation sequence when available. No score or hidden state exposed.

**If it fails.** Keep inaccessible sources pending. Never silently replace with a clone.

### E06 · V · lab/port_audit.py • no_hints

Probe for leaked type and relevant actions using unlabelled surface features. Recode actions and objects with a fresh bijection. Swap skins while preserving dynamics.

**Acceptance.** Input-only controls and renaming results published. Failure after renaming blocks mechanism transfer.

**If it fails.** Remove adapter engineering and repeat on unused families.

### E07 · V · lab/transplant.py • isolate

Move only the learned experiment designer to fresh investigators with identical empty local state, matched encoders, readout and memory. Reverse transplant for content only.

**Acceptance.** Full, designer only, content only, random donor and unrelated practice arms have compatible shapes and equal budgets. No device labels in routing.

**If it fails.** If only content transfers, classify as prior reuse.

### E08 · V · lab/transfer.py • confirm

Evaluate the same frozen core on predeclared unseen sources. Pay for warmup. Compare prior exposure checkpoints from independent histories and reciprocal transfer directions.

**Acceptance.** G3 separately for two source implementations. Report pairwise harm and uncertainty, all censored failures and comparison cuts.

**If it fails.** No aggregate win can erase a domain failure. Do not retune on the confirmation set.

## F. Consolidate and expand capabilities on a continuing stream

### F01 · L · lab/memory.py • record

Store typed procedures, applicability predictions, provenance, uncertainty and access counts in a bounded library. Separate ephemeral hidden state from reusable code.

**Acceptance.** Cold restart restores only permitted state. Equal bytes and retrieval work across controls. Deleting an entry removes every reference to it.

**If it fails.** Remove all side caches and hidden summaries.

### F02 · L · lab/library.py • factor

Mine repeated successful subgraphs across independent histories. Generalize differing constants into arguments and compile reusable functions.

**Acceptance.** Replacing a repeated fragment preserves semantics on held-out unit inputs. Include failed calls and compilation work in cost.

**If it fails.** Reject mere duplicate storage.

### F03 · L · lab/memory.py • admit

Evaluate a proposed abstraction on a fresh training recipient with and without that entry. Admit only for improvement net of creation and future retrieval costs.

**Acceptance.** Removing a successful entry reverses its advantage. A large useless entry loses even if training loss falls.

**If it fails.** Use a fixed cache until delayed benefit is predictable.

### F04 · L · lab/router.py • select

Learn continue, revise, defer and restart from actual future losses. Train on partial matches, interleaved families, misleading analogues, abrupt changes and true novelties.

**Acceptance.** No index, partner ID, boundary flag or family name. Compare pooled, supplied identity ceiling, input-only, wrong and crossed retrieval.

**If it fails.** Retain pooled inference if uncertainty is poorly calibrated.

### F05 · V · lab/stream.py • retention

Run continuing unmarked streams. Revisit old mechanisms with new parameters after 0, 10, 100 and 1000 unrelated tasks, plus a shuffled order and matched rehearsal.

**Acceptance.** G4 includes retention, worst-source harm, backward transfer, bytes and acquisition speed. Revisit scores never enter training.

**If it fails.** If old performance falls, isolate interference with frozen memory and a full restart.

### F06 · C · lab/inventions/memory.py • persistence

Hide a useful object, add distractors and later require navigation to its changed location. Vary delay beyond training.

**Acceptance.** Success above reactive and fixed-window alternatives on longer delays. Swap only the remembered location and restore.

**If it fails.** Failure is a memory diagnostic, not grounds for a separate product.

### F07 · C · lab/inventions/quantity.py • count

Make allocation depend on quantities independent of color, order, texture and elapsed time. Include irrelevant items and unseen amounts.

**Acceptance.** Generalize to larger counts, changed tokens and equal-time sequences. Withholding quantity information removes the gain.

**If it fails.** If timing solves it, change schedules before another run.

### F08 · C · lab/inventions/tools.py • compose

Require an intermediate constructed object or reusable operation to reach a previously unreachable goal. Hold out materials and layout.

**Acceptance.** Prove direct actions cannot win. Delete the intermediate capability, restore it and reuse it on another goal.

**If it fails.** Credit search only unless the created procedure saves downstream work.

### F09 · C · lab/inventions/writing.py • persist

Give a sender a private observation, remove it and later let an independently initialized recipient read a limited external surface.

**Acceptance.** New partners decode new messages. Erase or permute the marks and recover on restoration. Count communication cost.

**If it fails.** If sender state can leak, rerun after isolating processes.

### F10 · V · lab/inventions/transfer.py • bridge

Evaluate whether acquiring each earlier capability improves an independently built unfamiliar task at equal extra experience. Compare the same stream without that capability.

**Acceptance.** Publish a directed matrix of gain, harm and nulls. Require an intervention identifying the transferred object or procedure.

**If it fails.** Do not expand the curriculum on the strength of success in its own world alone.

## G. Measure against people and engineering systems

### G01 · V · lab/humans/protocol.md • lock

Before participant data, specify tutorial, task exclusions, score, analysis, stopping, consent, safeguards and approvals. If using public replays check access and actual comparability.

**Acceptance.** An independent reviewer can recreate exactly what each participant saw and when. No human trace trains the agent.

**If it fails.** Keep human-status untested until authorized comparable data exist.

### G02 · V · lab/humans/match.py • align

Pair every participant and agent by initial observation, actions available, feedback timing and scenario. For adaptive divergence rerun the agent in the same environment.

**Acceptance.** Replay-only results explicitly limited to logged decisions. Separate wall time, prior experience, reasoning work and interactions.

**If it fails.** Do not compare active agency to passive replay.

### G03 · V · lab/humans/compare.py • score

Include non-solvers, random, simple heuristics, strongest affordable conventional agent and human learning curves. Group uncertainty by person and task.

**Acceptance.** G5 per source. Report exact interactions at fixed quality, first attempts and efficiency conditional on priors.

**If it fails.** Limit the human claim to the matched tasks. Frontier needs its own matched panel.

### G04 · C · lab/engineering/bench.py • work

Connect a local versioned numerical pipeline with unit and property tests, unseen workloads, latency and memory constraints. Keep a conventional tuner under the same cap.

**Acceptance.** Rebuild the exported solution from source in a clean sandbox. Paired time includes failed runs. No external jobs or devices.

**If it fails.** Incorrect or irreproducible speedups count as failures.

### G05 · V · lab/engineering/causes.py • test

Withhold a new toolchain or simulator. Present equal symptoms from different bottlenecks. Log predictions before profiling and a committed intervention before measurement.

**Acceptance.** Demonstrate different repairs on the twins, hold performance on regression tasks and beat conventional tuning net of profiling cost.

**If it fails.** Treat a reusable one-time fix as a discovery, not improvement of the discoverer.

## H. Improve the procedure that teaches the next learner

### H01 · L · lab/editor.py • Researcher

Expose typed operations for writing a proposal, selecting a test, assigning credit and deciding what to retain. Freeze the metric, interpreter, permissions and resource meter.

**Acceptance.** A proposed edit can change dataflow and control flow. It cannot change grading, budgets, its opponent or runtime privileges.

**If it fails.** Keep coefficient-only editors as controls.

### H02 · L · lab/editor.py • lesson

Train edits by giving the resulting procedure to a reset learner on fresh training recipients. Score live terminal success and future acquisition costs including failed edits.

**Acceptance.** Two edits identical on stored trajectories but different in live action get different returns. Evaluate the editor with no access to future tests.

**If it fails.** Reject offline improvement as a selection criterion.

### H03 · V · lab/lineage.py • fork

Fork identical initial editors into frozen, equally practised fixed editor, fixed best discovery, random matched search and evolving arms. Use identical data access, bytes, proposals, wall and operation ceilings.

**Acceptance.** Start and end ledgers reconcile within every lineage. Advancing a child cannot reset accumulated costs or bump memory.

**If it fails.** Invalidate unmatched comparisons.

### H04 · L · lab/lineage.py • descend

Each generation uses the current editor itself to propose how its successor will improve a third learner. Freeze generations 0, 1, 2, 4 and 8. Preserve rejected children.

**Acceptance.** Executable child receipt with parent digest, structural diff, selection evidence, touched code, spent work and rollback. No human edits between generations.

**If it fails.** If a human changes the algorithm start a new lineage.

### H05 · V · lab/recipient.py • transplant

Give each frozen editor identical fresh learners, including a new architecture. Hold memory constant, exchange only procedure, then exchange only memory. Evaluate the children on unseen worlds.

**Acceptance.** Distinguish solving, editing, and making a better editor. Verify every fresh recipient was excluded from selection.

**If it fails.** A direct solver gain alone does not support recursion.

### H06 · V · lab/decide.py • recursion

Analyze late-generation changes against every matched arm. Include failed lineages and a second independently frozen source panel.

**Acceptance.** G6 with late-over-early and late-over-practised comparisons, mechanism removal and independent replication.

**If it fails.** Keep ordinary practice or the fixed discovery if it explains the gain.

### H07 · V · lab/continual.py • extend

Run the unchanged bounded learner on successive independently provided streams, including unseen sensors and objectives. Version every frozen assessment and old regression set.

**Acceptance.** Publish coverage, time horizon, intervals, forgetting and cost trend. Repeat G3 through G6 as the claim expands.

**If it fails.** No finite suite certifies universal or perpetual learning.
