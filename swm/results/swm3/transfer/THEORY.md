# Generalisation from first principles: what SWM learns, why it does not transfer, what could

Companion to `RESULTS.md`. The formal frame is stated first, then what the code actually does in its terms, then the
syllogism that explains the null result and dictates which architectures can work. Each claim that can be checked on
data is tagged **[test]** and checked in section 6 (offline, no model calls) before any paid run.

## 1. Formal setup (Continual-ARC, as implemented)

* A task family is a function `f: G -> G` on grids, drawn from a family distribution: the stream draws from `T_train`
  (25 ARC-GEN families of seed 0), the held-out test from `T_test` (ARC-AGI-2 evaluation families); disjoint supports.
* An instance shows the learner `D = {(x_i, y_i)}, i <= n` (bought; n = 2-3 on held-out: the demo cap is the task's own
  training pairs) and a test input `x*`. Success: `f(x*)` submitted within 8 attempts.
* The learner (`swm2.carc.ensemble`) is a generate-verify-select loop:
  generator `q_theta(h | D, C)` (the frozen LLM; `C` the prompt context), verifier `V(h, D) = 1[h(x_i) = y_i for all i]`
  (sandbox), selection (agreement of `min_agree` consistent members, else after 2 "lone" waves a single one),
  budget `B` = 20 calls. Memory `M` changes ONLY three things: the context `C` (concepts, helper signatures, related
  programs), the namespace (helpers defined at run time), the initial members (stored ensemble of the same task, or
  an exact transfer).
* Per-call rates (fresh arm, 24 families): `p_c = P(V = 1)` = 7.7%, `p_* = P(V = 1 and h(x*) = f(x*))` = 2.8%;
  `P(correct | consistent)` ~ 0.37. Solve rate 31% ~ any-correct 33%: when a right program exists the loop submits it.

## 2. What generalisation is, in these terms

Forward transfer of a memory `M` built from experience `E`:

    Delta(M) = E_{f ~ T_test} [ P_succ(f; M) - P_succ(f; empty) ]      (same theta, same B, same feedback)

`P_succ` rises only if `M` raises the probability that the B proposals contain a correct program, or makes selection
submit it sooner. Because `M` acts only through `C`, the namespace and initial members, a necessary condition is

    I( h*_f ; M  |  D_f, theta ) > 0        (the memory carries information about the solution that neither the
                                              examples nor the model's weights already carry)

OR `M` carries information about the SEARCH PROCESS itself (how this generator, verifier and selector behave), which
can raise P_succ without carrying anything about `h*_f`.

So there are exactly four sources of transferable information, and they differ in how much they can overlap between
`T_train` and `T_test`:

| level | what M holds | shared between families when | already in theta? |
|---|---|---|---|
| (a) solution / mechanism | programs, re-fittable schemas | the new family IS an old one up to parameters | no |
| (b) primitive / idiom | sub-programs (objects, symmetry, tiling, flood fill) | new programs reuse old sub-programs | largely yes |
| (c) process (self-model) | statistics of THIS generator + verifier + selector: which calls succeed, when consistency means correctness, which program properties overfit, which errors recur and how they are fixed | always: the generator, verifier and protocol are the same on every family | **no** (the model does not know its own error statistics on this benchmark) |
| (d) distribution prior | which kinds of rule occur how often | T_test resembles T_train in kind | largely yes |

## 3. What the current system stores, in these terms

`CarcStores`: per task (a)-level programs, examples, negative constraints; across tasks helpers (functions cut out of
ONE program at its first verification), concepts (text naming the kind of rule), and grid-statistic signatures used
for retrieval. GML added (a)-level schemas with re-fitted parameters; readings added (d). **Nothing at level (c) is
stored**: failed proposals are discarded, no statistic of the search (success by call type, repair vs restart,
consistency vs correctness, error modes) is ever kept, and the selection rule and call allocation are constants.

## 4. Why the null result was predictable (the syllogism)

1. Transfer requires I(h*; M | D, theta) > 0, or process information that changes search or selection. (section 2)
2. Level (a) information about a new family is non-zero only if the family is an instance of a stored one.
3. Measured: 0 of 24 held-out families are explained by any stored program or schema; 0 of 22 x 24 cross-explanations
   among the stream families themselves. -> level (a) information about T_test is ~0. (`coverage_D24.json`)
4. Levels (b) and (d) are largely already in theta (the model writes object extraction and names rule kinds unaided):
   helpers were called by 0 of 926 replies; experience readings did no better than zero-shot readings.
5. Level (c) was never stored.
6. Therefore Delta(M) ~ 0 for the current architecture, whatever the amount of the SAME kind of experience. (observed)

Corollaries that dictate the next architecture:

* C1. More experience of the same kind helps only through (a)/(b) overlap, which grows slowly with the number and
  diversity of families: measurable as the conditional information a library of k families carries about a new
  family's correct program **[test T3]**.
* C2. Level (c) is the only source whose overlap between train and test is guaranteed, because the process is the
  same on every family. A learner that models its OWN generator and verifier and adapts search and selection to that
  model can transfer with zero content overlap. This is "learning to learn" in the narrow, testable sense.
* C3. Process knowledge has a ceiling set by what the generator can produce: it can at most raise P_succ to
  P(at least one correct program among the B proposals the generator can be steered to). With p_* ~ 3%, the leverage
  is in (i) spending the B calls where p_* is highest (restart vs repair, diversity) **[test T1]**, and (ii) submitting
  correct programs first / not submitting consistent-but-wrong ones (charge) **[test T2]**.
* C4. To keep recurring-task performance, every change must act only when no stored program of the task is live (the
  baseline's first branch is untouched).

## 5. Hypotheses (each a mechanism that turns experience into better behaviour on NEW families)

* **H1 search self-model (level c).** The per-call success of a first reply differs from that of a repair; the right
  mix of restarts and repairs, and of diversity, can be estimated from the stream's own derivation traces and used on
  new families. Prediction: an allocation learned on experience raises any-correct at the same 20 calls.
* **H2 learned Occam prior for selection (level c/d).** Properties of a consistent program (literals, case splits,
  length, output-shape behaviour on the test input, agreement) predict whether it generalises; a selector fitted on
  FEEDBACK-VISIBLE labels of earlier families ranks consistent programs on new ones. Prediction: fewer wrong
  submissions, earlier correct submissions, AUC > 0.5 leave-family-out.
* **H3 primitive-level library (level b, DreamCoder).** If correct programs of different families share sub-programs,
  a library learned from k families compresses a new family's correct program; the conditional information grows with
  k. Prediction measurable by conditional compression and by cross-explanation within T_test.
* **H4 failure-mode self-model (level c).** Failures cluster into few mechanical kinds (wrong output shape, runtime
  error on the test input, near-miss implementation, hard-coded example values) whose frequencies are stable across
  families; checks and targeted repair prompts learned from experience convert some failures.
* **H5 the alternative: nothing transfers at this budget.** If H1-H4 all fail offline, the honest conclusion is that
  with p_* ~ 3% and n = 2-3 examples, the binding constraint is the generator, and experience of 25 families cannot
  move it without changing the model.

## 6. Offline tests (free; on ~7,000 logged proposals re-run in the sandbox, `experiments/swm3/transfer/calltable.py`)

Results are recorded in `GENERALISATION.md` with the numbers, the agents' independent analyses and their critiques.

## 7. Corrections forced by the swarm (2026-12-17; see `GENERALISATION.md`)

* **Premise 4 / step 6 were wrong as stated.** Memory in the prompt is not inert: it is HARMFUL. The experienced
  context raises explicit abstention by +9.2 points [+3.5, +15.5] (+10.7 on the families Haiku can solve), and context
  with no experience in it also lowers per-call correctness. Transfer through the prompt needs gain > kappa, kappa > 0.
* **C2 was too strong.** The process is the same on every family, but its STATISTICS are not: values learned on the
  easy stream (P(right | submission) 0.89) are wrong for the held-out families (0.39). Only ORDINAL process facts
  (policy X beats policy Y) can be expected to transfer, and their measured leverage is <= +4 points (L8).
* **Corollary C1 is now measured, and it is stronger than stated:** even a library from the SAME distribution (other
  ARC-AGI-2 evaluation families' correct programs) carries no information about a new family's solution beyond what the
  generator's own wrong programs carry (+0.1 [-1.3, +1.3] points), and 0 of 1,106 family pairs cross-explain.
* **New premise (L3):** on the families Haiku never solves, the obstacle is the LENGTH of program that must be right
  in one reply (Opus's correct programs are 3.65x longer than Haiku's attempts, with the same operations).
