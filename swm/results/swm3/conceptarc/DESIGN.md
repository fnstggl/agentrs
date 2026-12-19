# Making the cost of a new task fall with experience: diagnosis, architecture, hypotheses (2026-12-18)

The question: why does accumulated experience not make acquiring a new task cheaper or faster in our system, and
what must change? Every number here is measured from our own logs and runs. The $0 tests were run for this
document; their scripts are in `experiments/swm3/conceptarc/`.

## 1. What the cost of acquiring a task IS (measured, 886 model calls of the memoryless agent)
| quantity | value |
|---|---|
| share of dollars spent on output tokens | **98%** (fitted prices: input $0.066/M, output $0.50/M) |
| share of output tokens that are hidden thinking | **90%** |
| share of output tokens that are code | ~6% |
| first-attempt call | 4,916 output tokens, $0.0025 |
| repair call (fix the model's own near-miss) | 3,716 output tokens, $0.0020 (−24%) |

**The cost of learning a task is the model's thinking.**

**Consequences:**
- A library that shortens the code can save at most ~6%.
- Context is cheap to READ. It becomes expensive only through the thinking it triggers: v3's worked examples raised
  output tokens from 13.6k to 15–18k per task.

## 2. The underlying problem, stated exactly
Let S be the agent's state. The cost to acquire task T is

    C(T | S) = Σ_r  P(the procedure reaches rung r | T, S) · c_r

with c_model ≈ thinking tokens per call. There are only two ways experience can lower C:
- **(a) Substitution:** answer without a model call (c = 0).
- **(b) Contraction:** make the calls that remain need less thinking (a narrower question, lower effort).

In the current implementation, every route by which experience reaches a new task is ADVICE to a full model call:
- worked examples;
- the library API;
- concepts and related programs (old SWM).

The model still performs the whole induction (perceive, hypothesise, implement, check) on every call. Advice can
raise success per call a little, but it cannot remove the call or the thinking, and it adds reading and
deliberation. Hence C(T | S) ≥ C(T | ∅) − small, which is what every experiment found.

The substitution channels that exist (episodes, composition search, rule search) fail for one reason: **they cannot
know when their answer is right.**
- With 2–4 demonstrations, many hypotheses fit. The test inputs probe cases the demonstrations never show.
- The intended rule is fixed by a prior that cheap sources lack.
- So a cheap source has to be gated. With nothing to calibrate the gate, it stays shut (v2: zero trusted pieces),
  or opened without calibration it costs accuracy (v1: −8 points).

**The binding constraint on falling cost is not the supply of cheap hypotheses. It is calibrated confidence in
them.**

## 3. Evidence for that diagnosis ($0 tests run for this document)
| test | result | reading |
|---|---|---|
| **Effort cascade** (low effort, escalate to medium only if nothing is demo-verified), simulated on paired DEV runs | low effort verifies 94% of tasks, so it almost never escalates; cost $0.0064 vs $0.0071, but accuracy 78.1% vs 82.3%; verified-but-wrong tasks 12 (low) vs 8 (medium). With experience (v3): 79.2% vs 85.4% | cheaper generation produces more chance-consistent wrong answers; demo verification cannot catch them |
| **Agreement as a precision signal** | when two independent low-effort programs are both verified and agree on every test output: accuracy **94–95%**; verified but not agreeing: 71–72%. Agreement occurs on 11/32 tasks fresh, **14/32 with experience** | a strong label-free precision signal; experience raises it a little; on its own it covers too few tasks to cut cost (gated cascade $0.0107) |
| **Templates** (T1: every stored program with its colour constants lifted into parameters, refitted on the new task by sandboxed search, no model call) | DEV+VAL tasks covered with no model call: **1 → 3 → 3 → 9 of 64** as experience grows 4 → 8 → 16 → 32 tasks per half (C-level: 0, 0, 0, 3). Precision 3/9 tasks fully right (67% of inputs) | **coverage grows with experience: the shape the north star needs.** Precision is the problem |
| **Leave-one-demo-out** as the gate for templates (T2) | filters none of the 9 | the templates are consistent ACROSS the demonstrations; they misgeneralise on the test inputs, so leave-one-out on the demonstrations cannot see it |
| **Execution novelty** (X: on a test input, does a verified program execute lines or branches no demonstration exercised?), 1,155 test inputs of 385 verified programs | no novelty: 86.9% right (1,082 inputs); novelty: 54.8% right (73 inputs); recall of wrong answers 19% | a real but partial signal; most wrong answers run the same code with a data-dependent choice resolving differently |
| **Repair vs fresh generation** | a repair call thinks 24% less | a near-miss starting point contracts thinking; experience can supply such starting points |

## 4. The architecture this implies: amortised induction with calibrated acceptance
Experience must do two jobs that the current system leaves to the model on every task:
1. **Propose** (amortised generation). Every solved task becomes reusable executable structure:
   - parameterised templates (T1), so a stored program covers its whole form, not one instance;
   - typed predicates and actions that recombine (v2);
   - episodes for repeats.

   Proposals are instantiated on the new task by search, without the model. Coverage grows with every task.
2. **Decide when no thinking is needed** (amortised verification). A calibrator estimates
   P(correct | candidate, task) from label-free signals:
   - agreement between independent sources (templates from different source tasks, library compositions, one cheap
     model call);
   - execution novelty;
   - leave-one-demo-out;
   - how often the candidate's source has been reliable;
   - how many fitted parameters had to change.

   **It is trained by replay, without labels.** On experienced tasks, hold out one demonstration, let each cheap
   source propose from the rest, and record whether its proposal predicts the held-out demonstration. Every
   experienced task yields training examples, so the calibrator improves with experience too.

Per task, the same rung ladder runs for every arm (the memoryless baseline has empty rungs 0–2):

| rung | what | cost |
|---|---|---|
| 0 | episode / template / library candidates, accepted when calibrated confidence ≥ τ (τ set on replay for a target precision, e.g. 95%) | 0 calls |
| 1 | candidate available but unconfident: ONE low-effort model call asked a narrow question ("does this program express the rule? if not, fix it"), accepted if the two agree | ~1 cheap call |
| 2 | near-miss candidate (fits some demonstrations): a repair call instead of generation | ~0.75 of a full call |
| 3 | full generation (today's agent) | 1+ full calls |

**Why cost then falls with experience:**
- P(rung 0) grows with template and library coverage (measured: 1.6% → 14% between 4 and 32 tasks per half).
- The calibrator's ability to say yes safely grows with replay data.
- Rungs 1–2 replace full induction with verification or repair, which think less.
- Accuracy is protected because nothing is accepted below τ.

**Why tasks are also learned faster:** "learning a new task faster" means fewer model calls and less feedback before
the task is solved. That is the same C(T | S), so the same two levers apply. Within a task, starting from the
nearest experienced program turns generation into repair.

## 5. Hypotheses, falsifiers, cheapest tests
| id | hypothesis | falsified if | cheapest test | status |
|---|---|---|---|---|
| H1 | cost is thinking; advice cannot lower it | experience-as-context lowers output tokens per call | log decomposition | **supported** (98% / 90%; v3 raised thinking) |
| H2 | cheap generation without calibrated acceptance trades accuracy for cost | an uncalibrated cheap-first cascade keeps accuracy | paired-run simulation | **supported** (−4.2 to −6.2 points) |
| H3 | independent agreement is a high-precision label-free signal | agreeing cheap programs are ≤ 85% right | paired runs | **supported** (94–95%) |
| T1 | parameterised past programs give zero-call coverage that grows with experience | coverage flat in n | template replay | **supported for coverage** (1 → 9/64); **precision unsolved** (3/9) |
| T2 | leave-one-demo-out gates template precision | it filters none of the wrong fits | template replay | **falsified** |
| X | execution novelty flags wrong verified outputs | no accuracy difference between flagged and unflagged | trace replay | **partially supported** (87% vs 55%; 19% recall) |
| C1 | a calibrator trained by held-out-demo replay on experienced tasks reaches ≥ 90% precision at ≥ 30% of its own coverage on NEW tasks | precision on new tasks < 85% at any useful coverage | $0: replay on EXP, evaluate on DEV/VAL template + library candidates (needs more coverage than 9 tasks to be conclusive) | to test |
| C2 | a narrow check call (verify or fix a given candidate) costs ≤ 40% of a generation call at equal precision | check calls think as much as generation | paid pilot (`check_pilot.json`, $0.035): 27 VAL candidates, low effort | **narrowly falsified as stated** (46% of a first-attempt call: 2,275 vs 4,916 tokens). But it is **~1/6 of a task's acquisition cost** ($0.0013 vs $0.0082), and discriminative: YES on 13/17 right and 2/10 wrong candidates, so precision of YES 87% (base rate 63%) |
| C3 | with a long concept-structured stream, P(rung 0) and the calibrator improve together, so C(new task) falls below the memoryless line at matched accuracy | after hundreds of tasks the cost curve is still flat at matched accuracy | needs a much longer stream than 64 tasks | to test, data needed |

## 6. What has to change in the implementation (concretely)
1. **Store solutions as templates** (`swm2.cl.templates`, built): lift constants on admission. The
   `ContinualAgent` gets a template rung before the model.
2. **Build the calibrator.** Features per candidate: source, number of independent agreeing sources, novelty,
   leave-one-out, refitted-parameter count, source reliability. Learn it from held-out-demo replay during
   consolidation (`calibrate` today replays only library search and only counts agreement).
3. **Replace the advice routes in the fast path with narrow questions.** When a candidate exists, the model is asked
   to verify or repair it (low effort), not to solve from scratch with examples attached. Worked examples stay only
   in the full-generation rung, and only if they pay for themselves (a per-task bandit on cost × success).
4. **Measure against the same ladder.** The memoryless arm runs the identical ladder with empty stores; the
   north-star plot is C(new task) at matched accuracy against experience n.
5. **Run a long enough stream.**
   - At 32 experienced tasks per half, template coverage of new tasks is 14% and only 9 tasks can be used to fit or
     test the calibrator.
   - Options:
     - ConceptARC-100 (1,600 generated tasks, 100 per concept): gated, needs a Hugging Face token;
     - RE-ARC generators (public);
     - the public ARC-AGI-1 training and evaluation sets (800 distinct tasks).
   - Each experienced task costs about $0.01 to solve once. The calibrator and template rungs cost no model calls.
