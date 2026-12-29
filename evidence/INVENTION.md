# AgentRS • Can a learner invent a fair test?

[All 72 tickets](TICKETS.md) · [Dispatch one task](roadmap.py) · [Structured queue](roadmap.json) · [First executed comparison](control_results.json) · [Evidence index](README.md)

**First invention.** Learn to make a controlled comparison when the observations so far cannot tell two explanations apart. Recognize which uncertainty matters for the current goal, create the missing comparison through ordinary actions, predict the alternative consequences, use the result to change an executable solution and reuse the investigative procedure in a different system. This is one component of scientific method. A general continually learning system is an open research objective. The tickets specify builds, tests and decisions. They cannot guarantee that every hypothesis succeeds.

## 1. Give the next agent this job

Use a development checkout of the evidence branch. Start from the repository root. For the first reproduction only Python 3.12 and NumPy 2.3.5 are needed. No training of a foundation model or purchase of compute is required for this step.

```sh
cd evidence
python roadmap.py check
python roadmap.py next
python roadmap.py A04
python -m unittest test_scan
```

> Work through A01–A03 as reproduction, then implement only A04. Read INVENTION.md and TICKETS.md. Start from control_rig.Public, the first wire-format example and the negative tests below. Add lab/schema.py and test_schema.py. Make tests fail for missing cost accounting, file-derived IDs, mutable arrays and any post-action target in a pre-action record. Make them pass. Return the diff, command, bill, test output and one sanitized serialized episode. Do not train anything or edit the fixture. On failure preserve the failing case. Hand the completed contract to the implementer of A05.

A coding agent can print any ticket by ID. The default order is deliberately serial. A local JSONL ledger outside the repository lets the dispatcher print the first outstanding task with `python roadmap.py next /path/to/receipts.jsonl`. One line per completed task, in order. For example, replace the placeholders in the following example with actual results.

```json
{"id":"A01","status":"pass","commit":"<tested SHA>","test":"<command and exit status>","evidence":"<observed output path>"}
```

A failed test gets status fail. For scientific decisions also include verdict pass, fail or inconclusive. A correctly executed negative result is a completed comparison with status pass and verdict fail. A negative or inconclusive gate holds promotion even if the software works. Preserve the original ledger and refer to it from the next experiment. The dispatcher checks ordering and presence, never truth. G01 should be drafted alongside B10 so that human matching is designed before the main transfer trial. Independent verification is mandatory for promotion. The operator may build downstream infrastructure on development data while evidence is pending. Claim only the portion that passed.

C owns environments, prices, public views and paired grading. L owns the single learner and its baselines. V independently verifies code and raw measurements. Give C and L one versioned port. Neither receives the other's hidden labels. For parallel development after A04, C can build B01–B05 on the agreed interface while L implements C01–C04 using fixture traces and V prepares leak tests and human matching. Keep the named worker branches and every frozen campaign unchanged. This guide grants no operational permissions.

## 2. The first invention in concrete terms

Imagine six unlabeled controls. There are three lamps. At commissioning the six controls moved in three unknown pairs. Here is a fragment for a particular goal.

| A | B | C | lamp |
|---|---|---|---|
| 0 | 0 | 0 | 1 |
| 1 | 1 | 0 | 0 |
| 0 | 0 | 1 | 1 |
| 1 | 1 | 1 | 0 |

Both “invert A” and “invert B” explain every row. Another thousand samples with A equal to B cannot distinguish them. Start at 000. The first explanation predicts 0 after setting A alone. The second predicts 1. A reading of 1 supports the second. On a new 010 configuration its forecast is 0. If the goal changes to another lamp governed by C or D, the valuable test should change. If the probe costs more than the achievable gain, it should stop.

Now make button 1 flip A and C together, and button 2 flip only C. A useful strategy might record a reference, press 1, press 2 to restore C, and then measure. A learner that just selects the input with highest correlation cannot guarantee a controlled comparison. Add mechanisms where a joint change is necessary, changing one variable wastes a measurement, and an equally plausible theory is absent from the initial hypothesis set.

In the discovery arm the primitives are ordinary moves, measurements, resets and commitment. There is no named comparison action, template pair, cause label, information reward or teacher script. The agent is paid for solving fresh goals minus incurred costs. Researchers can identify comparisons after the fact, use them in controls and deliberately interrupt them. A learner can also succeed by another strategy. Record that as such. Identifying a specific invention requires the causal intervention, not just high performance.

## 3. What is already executable

| Use | Working entry | Limitation to preserve |
|---|---|---|
| Check the original 113 missed edits | [FINDINGS.md](FINDINGS.md) | The 96-way penalty can defeat individually plausible edits. Keep an unchanged option and normalize by functional class. |
| Generate competing machines and seek disagreement | [grow_agent.py](grow_agent.py), infer, distinguish, generate, investigate, export | Shortest discriminating inputs and entropy are engineered. Use this as a strong baseline. |
| Find latent states and revise a representation | [lift_model.py](lift_model.py), acquire, induce, mix | The tree and command transformation language were supplied. |
| Verify fresh deployment | [word_exact.py](word_exact.py), _compare and [lift_audit.py](lift_audit.py), equal | Exact only for finite deterministic controllers. [grow_panel.py](grow_panel.py) relabel fixes the partition and refits only an output permutation. |
| Cross the investigator, fit a script and stop | [lift.py](lift.py), investigate, fit_script, resolved | A common error can survive agreement of every model. |
| Reuse learning under matched practice | [scan_panel.py](scan_panel.py), panel and exam | At 24 the live agent solved 83/96 versus 39 before practice and 81 with a fixed practice strategy. At 32 both practised strategies solved 89. Do not count this as learning to investigate better. |
| Audit whether more evidence could decide | [scan_audit.py](scan_audit.py), run | Give the judge extra information only as a bound. |
| Compare with humans and with fixed updates | [field.md](field.md) and [self.md](self.md) | Existing human replay is narrow. The recursive proxy failed against equal practice. Neither is the core to optimize further. |

Use the earlier work as code, controls and regression fixtures. Never give the discovery policy the exact hypothesis enumerator, privileged state IDs, experiment generator or transfer index. If a structured variant receives any of them name the assistance in its results.

### The first running example

[Code and protocol frozen here](https://github.com/fnstggl/agentrs/blob/f7d17db32508dd3406f6330568287e5ae259d83a/evidence/control_plan.md). [Public board and reader](control_rig.py) · [Mean model](control_actor.py) · [Squared model](control_power.py) · [Checks](control_check.py) · [Polarity replay](control_polarity.json)

The fixture presents all eight settings of the three hidden pairs, shuffled, with random output inversions and random wiring. A policy sees each candidate switch and the requested lamp in the same rows. For switch j and row t it forms a learned feature u = tanh(W[x_tj, y_t, 1]). Its next layer uses either mean(u) or elementwise mean(u) squared. A second tanh layer and scalar readout score the six switches. Stop has score zero. Training samples one command and applies a policy-gradient update with baseline .5, using success on inputs where the hypotheses disagree minus .03 per purchase. The deterministic reader retains the first consistent signed projection. It is supplied by us. A model never receives the true wire as a training target.

A replay of the eight development seeds found six models selecting correctly on every board of one polarity and on zero boards of the opposite polarity. Squaring pooled features can make opposite-signed deviations useful in the same direction, though it does not mathematically guarantee inversion invariance. This was a human architectural intervention. The fresh test used 16 independent training seeds and 512 new boards per seed. For the two-goal measure we clone the board and change the requested lamp before acting.

| After 32,000 practice boards | Mean | Squared |
|---|---:|---:|
| Useful choice for one goal | 59.97% | 97.01% |
| Useful choices for both goals | 39.49% | 95.24% |
| Correct on disagreement inputs | 80.29% | 98.65% |
| Correct after false twin feedback | 24.83% | 1.64% |

Paired improvement for both goals is 55.75 points, 95% bootstrap interval [37.46,69.90] across training seeds. The preregistered calibration passed. Every held-out table admits a perfect absolute-correlation rule, verified for its original goal. The two models used 16 × 32,000 practice boards each. Training seeds are the independent units. The squared model's both-goal success at 0, 320, 3,200, 16,000 and 32,000 practice boards was 13.90%, 26.31%, 34.40%, 57.86% and 95.24%. The experiment supplies the paired data, a one-switch intervention, the reader and the goal-relative input. It establishes neither spontaneous controlled experimentation nor human efficiency. Retire the fixture as a training target.

For a clean reproduction, from evidence use a new temporary directory. The published results stay intact.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python control_polarity.py
src="$PWD"
tmp=$(mktemp -d)
(
  cd "$tmp" || exit 1
  for i in 0 1 2 3
  do
    python "$src/control_check.py" "$((24+4*i))" "$((28+4*i))" > "control$i.jsonl" || exit 1
  done
  python "$src/control_check.py" > checked.json
  cmp checked.json "$src/control_results.json"
)
```

## 4. Implementation contract

One production caller for all arms and worlds. Host uses private truth and produces immutable messages. The learner sees events, goals, legal commands, charges and visible outcomes. Host-only context never crosses this boundary. The following is proposed interface code for A04–A09. All payloads must have validation and serialization. Frozen dataclasses alone do not make NumPy buffers immutable.

```python
@dataclass(frozen=True)
class View:
    items: tuple[tuple[int, tuple[float, ...]], ...]
    goal: tuple[float, ...]
    legal: tuple[tuple[int, tuple[int, ...]], ...]
    remaining: int

@dataclass(frozen=True)
class Step:
    pre: View
    forecasts: tuple[tuple[int, tuple[float, ...]], ...]
    command: tuple[int, tuple[int, ...]]
    post: View
    paid: int
    terminal: bool

# Only the host sees the full run record. Expose the next View after charging.
def episode(host, agent, budget, memory, rng):
    view = host.reset(budget)
    state = agent.begin(view, memory, rng)
    while host.can_continue():
        forecast, action = agent.choose(state, view)
        host.record_before_reply(forecast, action)
        if host.is_commit(action):
            break
        post, cost = host.perform(action)
        state = agent.update(state, view, action, post, cost)
        view = post
    artifact = agent.export(state)
    host.freeze(artifact)
    return host.grade_in_clean_process(artifact)
```

A04 sample public payload. Opaque handle IDs are per-episode. Numeric values carry only visible content. The complete wire implementation must version and validate the message, forbid unknown fields and test aliasing.

```json
{"items":[[37,[0]],[51,[0]],[94,[1]]],"goal":[94,0],"legal":[[0,[37]],[0,[51]],[1,[]],[2,[]]],"remaining":4}
```

Keep four distinct learned objects. Episode state is disposable. The hypothesis graph describes this world. Persistent memory carries reusable abstractions and uncertainty about applicability. The procedure determines how hypotheses are created, tested, revised and remembered. At transfer hold three fixed and exchange the fourth. Track who supplied each operation.

Begin with GRU width 128, 32-dimensional item and action embeddings, shared sum or attention over items and three prediction heads. Train on complete short episodes first. Start with 32 environments per update, Adam at .0003, gradient norm 1, four optimization epochs, advantage normalization and a .2 clipped policy ratio. Use a value loss weight .5, entropy bonus .01 and prediction loss .1 as development defaults. These are proposed settings. Change only on development traces. Charge tuning to discovery. Test pure recurrence before adding planning or graph edits. A transformer is an optional equal-cost comparison if memory tests localize a bottleneck.

For each legal probe compare predicted return after paying for it with committing now. Train the difference using fresh paired rollouts on development worlds. Model uncertainty can help propose a probe. Realized future performance determines its credit. Do not train the investigator to maximize gain alone. An intentionally poor starting answer would inflate that signal.

```text
net return = terminal success - measurement charge - action charge - reset charge
probe value = expected net return after probe and continuation - value of immediate commit
admission gain = future net return with entry - paired future net return without entry
```

Enforce compute, wall time, model and memory limits separately from reward. The initial discovery world can charge .03 per sample, .005 per press and .02 per reset, first reference free, at most 16 primitive actions, zero reward on invalid or unfinished commitments. A stop must produce the best current solution. Report raw goal success as well. High-price and zero-price cells are required. The curves at 8–32 for earlier tasks are separately metered diagnostic runs. Never equate a board action to a labeled example, human attempt or update.

## 5. Research decision sheet

These are proposed promotion gates, not historical results or universal constants. Before a new campaign run development-only variance and solvability pilots, choose one primary endpoint, fix comparators and corrections, register the manifest and commit it before any confirmation response. If available resources cannot resolve a margin, label the test inconclusive. A valid negative is useful. Do not relax a gate after seeing confirmation.

### How to count progress

- **Experience.** Save checkpoints at 0, 100, 1,000 and 10,000 prior investigations. Consider 100,000 only if earlier evidence and a separate resource decision justify it. For each checkpoint clone identical task starts and cap new interaction at 0, 1, 2, 4, 8 and 16 primitive moves. Score zero-shot separately. Hold the selected quality target fixed. Report attempts, time and resets alongside moves. Also track the first action where the agent could solve the task independently of the hidden score, by grading a fresh clone after each prefix.
- **Absolute quality.** Q(N,k) is mean fresh goal success after N prior investigations and k interactions. Use 80% as the initial development target on solvable binary goals where chance is at most 50%. Calibrate harder domains before locking. K(N) is the first tested cap at which Q reaches target. If a cap never succeeds, record greater than cap. Report success curves, number censored and capped time-to-success over every task. For paired percentages use percentage points. Do not drop failed tasks or interpolate a convenient crossing.
- **Separate start, use and value of evidence.** Report Q(N,0), Q(N,16) minus Q(N,0), gain over equal-work replay from one snapshot, and performance of the strongest full restart on identical observations. A better start can coexist with less gain. A true-versus-false advantage by itself can reflect damage from false information. Include neutral withholding and a strong trained blind planner.
- **Costs.** Use one common cap per comparison and a second unconstrained quality-cost frontier. Count real actions, model calls, simulated steps, updates, bytes retained, search expansions, rejects, grading, CPU/GPU seconds and peak memory. Separate design, meta-training, prior acquisition and deployment. For M real recipients report (design + practice)/M + marginal work. If savings per recipient are positive, report break-even volume and achieved volume. Equal tokens, optimizer steps or purchases alone cannot establish equal work.
- **Independence.** Pair all arms within each independently trained history. For a development start use 8 histories × 16 recipients. Use power estimates to size confirmation, with 32 independent histories as a starting design, not a guarantee. Resample whole histories and independent generator groups, preserve all paired observations and cluster human comparisons by participant and task. If batching couples decisions, use independent batches as units. Assert that permuting batch neighbors leaves focal outputs unchanged. Use the same compute schedule for true, masked and swapped updates. Report sensitivity to alternative grouping.
- **Inference.** Unless explicitly specified, a required positive effect means the paired two-sided 95% lower bound exceeds zero. For harm use the upper bound on control minus learner. For a family of exploratory wins use Holm correction or a simultaneous interval. Keep raw per-history traces, absolute scores, per-source and worst-group outcomes and negative runs. When requiring all conditions together, no averaging away a failure.

### Promotion gates

| Gate | Explicit pass rule | What to do on a miss |
|---|---|---|
| G1 · C14, learned investigation | In each of two unseen development variants, at least 80% raw goal success and at least 5 points higher net return on a 0–100 scale than the strongest blind strategy, with positive lower bound. Positive matched cut effect over sham, at least 75% of solvable disjoint-goal pairs choose an optimal first action for both goals, and no more than 5 points of avoidable regret on stop and joint-change controls. Report planning and oracle gaps. | If the fixed planner wins, carry it as incumbent. If the behavioral cut fails, withhold controlled-experiment credit. |
| G2 · D09, representation | On held-out structural edits beat the strongest frozen-library and equal-work restart baselines after single-graph refit, positive lower bounds at both 16 and 32. Verified edge removal destroys the advantage and restoration recovers it. Upper harm below 2 points on no-change and simple relabel cases. | Check proposal coverage, conditional ranking, export and fit in that order. Keep the simpler winner. |
| G3 · E08, transferable procedure | Two independently implemented sources with different causal mechanisms. Reach the 80% target using at most half the actions of the best equal-practice baseline at matched deployment compute, or at least 10 points higher goal success at a prespecified common cap if registered in advance for a censored baseline. Require paired support for the chosen margin and a positive procedure-only transplant effect versus unrelated practice on each source. | Distinguish a learned prior from better investigation. Test interface dependence before scaling. |
| G4 · F05, continuing acquisition | Later practice reduces capped interaction cost by at least 20% versus equal rehearsal, paired support for the reduction. Upper harm below 2 points on early and unrelated families after the longest registered delay. Strictly bounded memory and no new routing hints. | Freeze admission and restore pooled or scratch inference on damaging shifts. |
| G5 · G03, human comparison | Same goals, observations, action options, tutorial and timing rules. On each named source the lower bound on agent minus human success is above −5 points at the same cap and upper bound on capped interaction ratio is below 1.10. Include unsuccessful people and agents. | Name exact gaps. Never extend a result beyond measured tasks or conflate interaction efficiency with lifetime training cost. |
| G6 · H06, improving the improver | On two independently frozen panels the generation-8 editor produces better descendants than generation 4 and every equally practised, frozen, fixed-discovery and random-search control on fresh recipients. Require at least 10% lower capped cost than the strongest control, positive paired improvement, matched prior access, work and memory, no more than 2 points upper harm on old tasks, and loss of the advantage when only the learned editing procedure is removed. | If a fixed edit explains the result credit that discovery. If only memory transfers credit memory. No recursive claim. |

A demonstrably capable foundational learner comes before a large recursive research campaign. Small editor instrumentation may proceed on development data. Stronger human-level generality requires more domains and repeat comparisons. The general goal stays open even if all gates pass once.

### Break apparent progress into causes

| Observation | Next decisive comparison | Decision |
|---|---|---|
| Even a privileged observer cannot tell two worlds apart | Enumerate equivalent worlds and shortest separating traces under the same budget. | Increase observability or accept uncertainty. |
| A simple rule saturates the task | Compare with the rule once and add an independently implemented transfer task. | Retire the ceiling task as a diagnostic. |
| Better forecasts, same decisions | Change only the goal with disjoint optimal experiments. Inspect gradients to relative purchase logits. | Fix the objective or the decision channel. |
| All hypotheses agree incorrectly | Synthesize a challenger outside the current family. Compare against an identically priced random expansion. | Treat the source of new operations as the disputed mechanism. |
| Better strategy only with a supplied label | Permute family IDs, transfer only the policy and compare to pooled memory. | Withhold autonomous routing credit. |
| A later learner wins only on its own trajectories | Restart on matched evidence, cross buyer and reader, then freeze selection before independent refit. | Attribute the gain to evidence selection, interpretation or fit. |
| Practice helps, adaptive practice ties fixed practice | Hold procedure fixed and transplant discoveries into fresh learners. | Keep the fixed procedure. This is the current scan result. |
| More compute helps training but not fresh recipients | Cross 1×/4× work with 1×/4× distinct mechanism families at fixed interactions per task, then compare at equal total work. | Scale only the factor improving held-out acquisition. |

After two substantive revisions on a proxy with no change in the next decision, retain its negative evidence, stop tuning it and move the same hypothesis to another environment. Failures at one gate cannot be patched by presenting a separate demonstration as a pass.

## 6. From the research ideas to a single system

Use prior studies as design hypotheses, not dependencies on their reported scores. For example, [theory-based RL](https://github.com/tsividis/Theory-based-RL) motivates competing models and planning, [AdA](https://arxiv.org/abs/2301.07608) repeated adaptation, [DreamCoder](https://arxiv.org/abs/2006.08381) extracting useful code, and [DiscoRL](https://google-deepmind.github.io/disco_rl/) rewarding an update by a recipient's subsequent learning. The project must demonstrate these links through its own live trajectories.

For E05, candidates from the research brief include [XLand-MiniGrid](https://arxiv.org/abs/2312.12044) as development infrastructure and [AutumnBench](https://arxiv.org/abs/2510.19788) as a possible independent evaluation. Other candidates include [Alchemy](https://arxiv.org/abs/2102.02926), [Virtual Tools](https://arxiv.org/abs/1907.09620) and [interactive ARC](https://arcprize.org/arc-agi/3). Verify availability, license, version and reproducible human protocol before selecting one. These are prospective adapters. None was required for the fixture or counted as an executed result. Keep at least two independent sources untouched until the core is locked.

Select the next invention by a measured failure. Forgetting a hidden object suggests persistence. Failing to allocate unfamiliar quantities suggests counting. Correct diagnosis but infeasible actuation suggests tool construction. A missing fact known by another agent suggests communication. Information disappearing when the sender leaves suggests writing. Credit an invention only when the learner produces a reusable behavior without an answer-specific action, the behavior transfers, and removing its mechanism selectively destroys the gain.

The final object is a learner with one versioned recurrent core, one typed program interpreter, one bounded memory and one bill. The ability to author and evaluate modifications to this same research process is tested only through descendants. Keep a compact receipt for every claim naming the code revision, live caller, frozen manifest, independent scorer, all controls including rejected work, effect, uncertainty, failure counterexample and next decision.
