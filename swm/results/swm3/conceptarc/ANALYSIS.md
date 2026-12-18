# Why accumulated experience does not make SWM learn new tasks faster: a mechanistic analysis (2026-12-18)

This analysis is grounded in the code. File:line references are to the code inventory
(`swm/src/swm2/carc/ensemble.py` = E, `stores.py` = S). It also draws on all earlier results
(`results/swm3/transfer/{THEORY,GENERALISATION,COMPOUNDING}.md`) and the first ConceptARC measurement.

## 0. The quantities that matter

A task T has demonstration pairs D_T and test inputs x*. The learner with persistent state S runs a search over
programs h. Write V_T(h) = 1 when h reproduces every demonstration. Two quantities fix both cost and accuracy:

- **r_S(T), the per-call hit rate:** the probability that one model call yields an h with V_T(h) = 1.
  Model-free channels (episodic reuse, composition search) add **e_S(T)**, the probability of finding such an h with
  no model call. The acquisition cost is then C_S(T) ≈ (1 − e_S(T)) / r_S(T) calls.
- **s_S(T), the selection accuracy:** the probability that the submitted h is right on x*, given it is consistent.
  The demonstrations under-determine the rule, so this is decided by a PRIOR over hypotheses.

The north star (cost of acquiring a new task falls with experience) means experience must raise e_S or r_S for
tasks never seen. Accuracy additionally needs s_S to rise. Experience can affect these only through what S changes
in the computation.

## 1. What is acquired from each experience
Everything is written in one place, `_learn_from` (E:664-718), at the end of an instance and only in learning runs:
- the task's demonstrations and confirmed pair, capped at 12 (S:32);
- wrong answers, but only when the instance ends unsolved (E:675-676);
- the task's verified whole programs (E:707-709), each with a 300-character rule description;
- once per task, on its first verified solve only (E:713), one model call that:
  - writes up to 24 "concepts": natural-language text, stored without any verification;
  - extracts up to 24 "helpers": code kept only if the rewritten program still passes that one task's suite
    (E:749-759).
- Retrieval keys: 9 coarse grid features of the demos (S:46-67).

## 2. What is discarded that could have improved future learning
Discarded at E:652:
- every failed and near-miss program, with its per-pair results and cell diffs;
- all conversations and reasoning (thinking blocks are dropped by the client);
- which context (helper, related program, concept) was present when a program succeeded;
- which slot, example order or repair produced the winner.

Never used for learning:
- consistent-but-wrong programs;
- partial credit;
- the agreement structure among candidates.

Use counters are written (E:669-673) and never read.

There is **no credit assignment** anywhere: the system cannot know which stored item helped. And no learning
crosses tasks from a failure.

## 3. How experience concretely changes the computation on a genuinely new task
For a task never seen, experience reaches the computation through four routes:

| route | what happens | effect measured on new tasks |
|---|---|---|
| (i) prompt text: concepts | all concepts, not chosen for the task, cut at about 1,500 tokens (S:237-250) | — |
| (i) prompt text: related programs | the 2 nearest stored programs by those 9 features (S:188-193) | — |
| (ii) helpers in the namespace (R1) | every program runs with them defined | **never announced** after about instance 49: the renderer prints concepts first and stops at the budget (S:246-250). 0 of 252 held-out first prompts listed a helper; 0 of 929 replies called one |
| (iii) exact transfer (R4) | stored programs are run on the new demos | 0 hits in 200 stream and 96 held-out instances |
| (iv) search, verification, selection | settings fixed by constants (E:171-172, 347-401) | unchanged |

So for a new task, r_S(T) changes only through text conditioning, e_S(T) = 0, and s_S(T) is unchanged. The measured
effect of text conditioning (ARC-AGI-2, Haiku only) was negative: per-call correctness 1.76% with memory against
2.83% fresh. This is κ, the cost of the context channel. **The flat line is not an accident of one benchmark. Given
this architecture, it is the expected result for any task whose solution is not already stored.**

## 4. Why the system does not find deeper structural similarity between superficially different problems
To discover that two problems share structure, you need a representation in which the shared part is a common
term. SWM has none:

1. **Monolithic, idiosyncratic programs.** Each task's solution is one `transform`, written in whatever style that
   call produced. Two tasks that both "extend a ray until it hits something" contain different code, so their
   overlap is invisible syntactically and lost behaviourally unless conventions match exactly.
2. **Abstraction from one program at a time, once.** Helpers are cut from a single task's program on its first
   solve. Nothing refactors programs toward a SHARED vocabulary (no compression across tasks), so nothing pushes
   toward parts that recur.
3. **Surface retrieval.** Similarity is computed on 9 features of the demonstration grids, never in solution space.
4. **No credit assignment.** Reuse is never measured, so generality cannot be estimated or selected for.
5. **Insensitive measurement.** The ARC-AGI-2 result "0 of 1,106 family pairs share content" was measured at the
   level of independently written programs and sub-trees. It shows that the CURRENT representation exposes no
   overlap; it does not show that the tasks share no reusable structure. Absence of evidence was over-read in the
   earlier documents. This section corrects that.

## 5. Which limits belong to the frozen model and which to the architecture
**Inherent to the frozen model:**
- reading 2-D structure from rows of digits;
- coding slips;
- its own prior over which consistent rule is intended;
- what one call can do;
- nothing changes its weights, so its proposal distribution can be reshaped only through context and namespace.

**Consequences of the architecture:**
- memory that is text, not computation;
- whole-program granularity;
- no cross-task refactoring or compression;
- no credit assignment;
- retrieval on surface features;
- search policy, budget allocation and selection rule never learned;
- discarded near-misses and failures;
- bugs that hid the one executable channel: helpers unannounced after about instance 49 (above); and composition
  search that ran under the sandbox's 4-second load timer, despite a 110-second wall setting.

The frozen-model limit bounds r_S. It does not bound e_S (search outside the model) or s_S (selection outside the
model). Those can be learned entirely in the architecture.

## 6. First ConceptARC measurement (memoryless agent, 32 DEV tasks, Haiku 5.5, 2-sample rounds, ≤10 calls)
- **Accuracy:** 82.3% of test inputs with 3 attempts, 72.9% first attempt.
- **Cost:** 2.94 calls ($0.007) per task; 26 of 32 tasks took exactly one round (2 calls, the minimum); 55% of calls
  yield a demo-verified program.
- **Failures:** of 11 tasks not fully solved, **8 had a demo-verified program that was wrong on the test**.

Implications:
- **Cost:** the lever is e_S (solving with no model call) and tokens (13.8k output tokens per task, mostly
  thinking), not more samples.
- **Accuracy:** the lever is s_S, i.e. **selection under under-determination**: which consistent hypothesis is the
  intended one. That is a prior over rules. A prior is exactly what an environment's other tasks can teach
  (Baxter-style bias learning), and it can transfer across concept groups: human-designed rules share preferences
  for objects, symmetry and consistent colour roles.

## 7. What must change for experience to improve the learning process itself
Experience must change the computation, not only the context. Specifically:
1. **Hypothesis space, executable.** A library of verified, parameterised functions, admitted by recomposition and
   refactored toward a SHARED vocabulary. It shortens programs for tasks in its span (raising r_S) and enables
   model-free composition search (raising e_S).
2. **Search policy.** A recognition prior over which entries (and later which strategies) to try, given a task's
   structural features, learned from credit assignment. It orders the search and chooses the API shown.
3. **Selection.** Prefer consistent hypotheses that are short in the learned library (description length under the
   library is a learned Occam prior). This targets s_S directly.
4. **Closed loop with credit, revision and retention.**
   - Every acquisition updates entry statistics (used on which tasks; transfer to tasks other than the origin is
     the generality estimate).
   - Admission is verified.
   - Entries are immutable once admitted, and episodes keep each task's program, so retention holds by
     construction.
   - Revision demotes entries whose use precedes wrong predictions.
5. **The learner improves its own learning.** The abstraction step refactors in terms of the EXISTING library, so new
   entries are built from old ones (hierarchy). The abstraction learner itself becomes more capable as the library
   grows, and the prior learns which strategies pay.

**Prediction (falsifiable):** cost falls with experience in proportion to the share of new tasks inside the span of
the learned library, times the per-task gain, minus the cost of showing it.
- Level B (same concept group) should show it first.
- Level C (unfamiliar groups) shows it only if the library's entries are general, i.e. used by tasks other than
  their origin.
- If, at every experience level, e_S stays near 0 and r_S does not rise on new tasks, the executable-library
  hypothesis is falsified for this domain.

`swm2.cl` (ARCHITECTURE.md) is the smallest implementation of points 1, 2 and 4; point 3 is tested next.
