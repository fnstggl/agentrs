# What the system learns, why it does not yet generalise the way we want, and what fixes it (2026-12-18)

All claims are tied to measurements in this directory. The ConceptARC-100 work is pre-registered as amendments 7–10
in `PREREG.md`.

## 1. Where the continual learner is now: the mechanism, exactly
**Fixed parts.** The agent is a frozen inductive engine (Claude Haiku 5.5, weights θ never change) plus a growing
state S.

**State S** (`swm2.cl`):
- **Library:** code strings (stages, helpers, typed objects / predicates / actions), each verified when admitted.
- **Prior:** co-occurrence counts.
- **Episodes:** demo-hash → program.
- **Bank:** solved tasks (one example + program).
- **(New) recogniser:** a small logistic model.

**Per task.**
- Search over S without the model (episodes, stage chains, segmenter × predicate × action rules, templates).
- Otherwise f_θ(task, context(S)): the model sees a few library functions and worked examples, then writes a whole
  program.

**What is learned from each task, before this round:**
- the verified program (episode, bank);
- functions the model cut out of THAT program alone;
- counts.

Everything is **appended**. Nothing already stored is ever revised to explain the accumulated experience better.

## 2. What generalisation that makes the NEXT task easier requires
Let tasks be drawn from an environment with shared latent structure (here: layouts × selectors × actions,
parameters). The cost of a new task is the cost of inferring its latent description z_T from 3 examples. Learning
gets easier with experience exactly when:
1. **(Representation)** the state contains the environment's reusable parts, so z_T can be expressed in them;
2. **(Inference)** the learner can find z_T cheaply: recognise which parts apply and fill in parameters;
3. **(Acceptance)** it can tell, without labels, when the inferred z_T is right.

None of these holds for an append-only instance memory. Instance memory reuses only near-identical tasks.

How much this matters, measured on the generator of ConceptARC-100 (`ca100_factor_coverage.json`):

| tasks already learned | all parts (layout, selector, action) seen separately | whole rule seen |
|---|---|---|
| 64–128 | **48%** | 13% |
| 256–512 | **88%** | 39% |

The structure that makes the next task easier lives in the **parts**.

## 3. Non-parametric or parametric?
**Non-parametric (symbolic programs + episodes) is the right substrate for retention:**
- an admitted, verified program never stops working, so there is no forgetting by construction;
- programs generalise systematically when they are the right abstraction.

**What is flawed is how our symbolic state is produced and used:**
- no objective across tasks shapes it (append, never fit);
- nothing learns which part a new task needs.

**Parameters are the natural tool for the parts that must be fitted statistically:**
- recognising which parts a task uses, from noisy perceptual evidence;
- deciding when a cheap answer can be trusted;
- deciding how much to think.

These are small models over task features. They can be retrained **from scratch on the full replay set** at every
consolidation: every experienced task is stored, and dreamed tasks are free. Full replay with no sequential
fine-tuning means no catastrophic forgetting. And because they only ORDER, GATE or BUDGET a computation whose
correctness is still decided by verification, an error in them costs speed, not a stored ability.

This is the complementary-learning-systems split:
- a fast, exact episodic/symbolic store;
- slow parametric consolidation by interleaved replay.

Changing the frozen model's own weights (LoRA, test-time training) is the stronger lever used by top ARC systems.
It is not available through this API. If it were, the same principles would apply:
- per-task or per-concept adapters with a router (parameter isolation);
- replay from the episodic store;
- acceptance of an update only if a retention suite does not regress.

## 4. What we implemented this round, and what the debugging found
**Built** (`swm2.cl.fit`, `swm2.cl.templates`, `learn.compress`):
- joint fitting of all experienced solutions into a shared typed vocabulary;
- a retention constraint: every rewritten solution must reproduce its task exactly;
- retirement of unused parts;
- dreamed tasks from the fitted vocabulary;
- a logistic recogniser retrained on full replay;
- typed structural templates: fitted solutions with their slots (parameters, part references) re-filled on new
  tasks.

Debugging, step by step:

| step | observation | cause | fix |
|---|---|---|---|
| batch fitting | 16/35 programs lost; nothing shared | JSON escaping; RANDOM batches contained nothing to share | similarity-grouped fitting; code-block output format |
| one global call | no output | the 32k-token budget spent entirely on thinking | groups of 5 |
| rewriting | 79/133 rewrites crashed | (1) `used_names`/`deps_of` ignored functions passed as values, so predicates/actions in `apply_rule(...)` were never loaded, credited or counted; (2) typed functions violated the object interface | reference detection fixed (test added); interface contract checked at admission (test added) |
| zero-call | fitted 2/48 vs appended 7/48 | only 14/35 solutions rewrite into the fitted vocabulary, so concept-level parts were retired | see below |
| ceiling | generator programs: only 9/48 held-out tasks have a whole structure seen in experience; 78% of op-subtrees seen; programs average ~10 nested ops | at 48 tasks whole-structure reuse is near its ceiling; shared structure lies BELOW the task level | verify parts, not programs |
| **part-level probe** | an existing learned (segmenter, predicate) reproduces exactly which objects change: **37/48 EXP, 28/48 held-out (familiar), 9/16 held-out (unfamiliar)** | the vocabulary already holds much of the shared structure; all-or-nothing whole-program verification threw it away | part-level verification against observable data |
| contraction | fitted DSL in prompt −15% USD; verified selection given −16% USD; tokens per call −3 to −4% | thinking length is set by effort and question type, not by information given | change the question and the effort, not just the context (amendment 10) |

## 5. The architecture this implies
1. **Parts are fitted and verified against DATA, not against whole programs.**
   - In every example, which objects change (the selection) and how they change (the action) are observable.
   - A predicate is admitted, scored and reused by how exactly it reproduces selections across tasks: dense
     supervision, part by part.
   - Whole-program equivalence stays only as the retention check for episodes.
2. **Acquisition is decomposed.** For a new task:
   - match the selection factor from the library (search, verified on all examples);
   - then infer only the residual (the action) with a narrow question;
   - then compose and verify.
3. **The budget follows the residual.** Effort and question type are chosen by a small learned controller from the
   agent's own history (part-match strength, agreement, novelty). Verification remains the safety net, and
   calibration is learned by held-out-example replay.
4. **Consolidation fits; it does not append.**
   - Periodic joint refitting over all solutions.
   - Retirement of unused parts.
   - The recogniser retrained from scratch on replay + dreams.
   - Nothing that a past solution needs is ever deleted.

The result of amendment 10 (below) tests the first link of point 3.

## 6. Result of the effort test (amendment 10) and what it means
| arm (20 tasks) | accuracy | USD/task | tokens/call |
|---|---|---|---|
| memoryless, medium | 72.0% | 0.0140 | 5,684 |
| decomposed (verified selection), medium | 69.5% | 0.0119 | 5,497 |
| memoryless, low | 64.5% | 0.0093 | 3,074 |
| decomposed, low | 67.0% | 0.0076 | 3,011 |

- **The cost lever is confirmed and precise.** Effort sets the thinking per call; experience-derived information does
  not. Decomposed + low effort is **46% cheaper** than the memoryless agent at medium effort (CI excludes 0), with
  accuracy −5 points [−20.5, +9], unresolved at n = 20.
- **What experience contributes today.** Fewer calls (−15 to −19%: verified parts make attempts succeed sooner),
  and a small, not significant accuracy edge at low effort.
- **What is still missing for cost to fall WITH experience.**
  - **Actions as verified parts.** Selections are matched for 58% of familiar and 56% of unfamiliar held-out tasks,
    but whole rules (selection + action) only for 3/48, so the action stays the model's job.
  - **A learned controller.** It would lower effort only when the verified parts cover the task, and escalate
    otherwise. Then the share of tasks run cheaply, and so the cost per task, grows as part coverage grows with
    experience (§2: 48% → 88% between 100 and 500 tasks).
- **Next implementation step.**
  - Learn actions from the per-object changes in the examples (dense, part-level supervision, like selections).
  - Train the effort controller by replay on experienced tasks (label-free: the outcome is verification against
    held-out examples).
  - Then measure cost per new task against experience on a longer ConceptARC-100 stream.

## 7. Part-based acquisition (amendments 11–12): what changed and what it shows
**Engine** (`swm2.cl.decompose.PartEngine`). Experience now changes how the SYSTEM solves a task:
- decompose against the examples;
- reuse verified parts with no call;
- ask the model narrowly (low effort) only for the missing part;
- fall back to full generation.

**Debugging found three more implementation faults:**
- object positions ≥ 10 broke the sandbox's digit-only channel, so the engine silently never asked a question;
- JSON literals were embedded as Python source;
- and, decisively, **chance-fitting parts**: with 3 examples, reused predicates often fit by accident (cheap-path
  accuracy 36–79%).

**The fix is a learned, label-free prior on parts.** Every part is re-checked on the experienced tasks' 7
alternative example sets (demonstrations only). 15 of 22 parts proved reliable, and the engine reuses only those.
Together with an agreement gate on narrow answers:
- cheap-path accuracy is **94%** at about a quarter of the full cost;
- experience now ADDS accuracy (+6.3 points over the empty engine on familiar concepts).

**Where it stands.**
- Reuse is now safe and its accuracy benefit is real.
- Cost per held-out task is not yet below the memoryless agent's, because after 48 experienced tasks only 8–21% of
  new tasks are covered by reliable parts, and failed attempts cost extra.
- In the online experience stream, the cheap share rose from 21% (first 24 tasks) to 44% (next 18). The generator
  analysis predicts part coverage rising to 48% at ~100 tasks and 88% at ~500.

**The decisive remaining test** is a longer online stream with periodic re-calibration, measuring cost per new task
against experience.

## 8. The 150-task online stream (amendment 13): the north star is not reached, and why
**Result.** Cost per new task did not fall below the memoryless agent's, and the cheap share did not grow
(22% → 14%).

**Debugging.** The engine's cheap path is sound: 89% accurate at one eighth of the cost. It is simply too rarely
applicable. The reason is precise: **the parts the model writes are reliable but not reusable.**
- 47 predicates and 20 actions were learned.
- Only 3 predicates and 4 actions were ever used on a second task.
- Each new task mostly needs a NEW action, and actions written for one task's exact situation do not recur.

Below ~28% coverage, the overhead of failed cheap attempts outweighs the savings.

**What this says about the architecture.** Verification, part-level calibration and safe reuse now work. What is
still missing is **generality by construction**: turning many single-use parts into a few parameterised ones, e.g.
anti-unifying similar actions into one action with an inferred parameter. Only then does one new part cover many
future tasks. That is the compression step DreamCoder-style learners rely on, and it is the next bottleneck.

A learned gate that skips cheap attempts when they are unlikely to succeed would remove the overhead (break-even at
worst). But it cannot create the compounding by itself.
