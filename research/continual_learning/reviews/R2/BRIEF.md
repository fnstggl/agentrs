# Round 2 — cross-examination brief (DIRECTIVE Part 2 §3, Round 2)

Proposals: X1 AEN (proposals/X1), X2 LACE (proposals/X2), X3 VFML (proposals/X3), H1 (proposals/H1),
H2 PSM (proposals/H2), H3 exact projection + keyed superposition (proposals/H3).
The independence rule of Round 1 is lifted: read anything (lit/, theory/, audit/, results/, kb/).

Assignments (each proposal is examined twice): X1→{X2,H2}; X2→{X3,H1}; X3→{X1,H3}; H1→{X1,H2}; H2→{X3,H3};
H3→{X2,H1}; THEORY→ mathematical claims of all six.

For each target write reviews/R2/<you>_on_<target>.md with:
1. The target's central claim(s) and guarantees restated precisely (with the exact assumptions).
2. The strongest objections: invalid or hidden assumptions, task/routing information leaks, unfair baselines or
   budgets, results on self-designed toys that may not transfer, unreported storage/compute growth.
3. Counterexamples: mathematical where possible; when cheap (< 10 CPU-min, 1 thread, taskset -c 54-55), an executable
   check in reviews/R2/checks/<you>_on_<target>_*.py with its output — report it honestly even if it supports the target.
4. The single most decisive experiment that would discriminate the target from your own proposal and from the strongest
   simple baseline (analytic random-feature ridge, MLP + replay), with a pre-registrable success criterion.
5. What is genuinely complementary to your own proposal (what you would adopt).
Do not edit other teams' files. Put proposed kb entries (format kb/SCHEMA.md, ids D-R2-<you>-n / Q-R2-<you>-n) at the end
of your review; the coordinator merges them. Final message ≤ 300 words per target: verdict + top 3 objections.
Compute: 1 thread per process (the lane is oversubscribed; multi-threaded BLAS is 5-60x slower here).

---

## Session-2 revision (2026-12-08 ~21:45 UTC, coordinator)

The Round-1 authors are no longer running, so "team X reviews team Y" is replaced by fresh reviewers with a declared
lens; none of them authored any proposal. Each proposal still gets two independent reviews; THEORY-R2 checks the
mathematics of all six.

| reviewer | lens | targets (in this order) |
|---|---|---|
| R2-NUM | numerical exactness, sufficient statistics, solvers, floating point | X1, H1 |
| R2-CAP | capacity, persistent-memory and compute complexity, storage walls | X2, H1 |
| R2-GEN | generalisation to unseen instances/combinations, baseline fairness and budgets | X1, H2 |
| R2-ROUTE | task-agnostic routing, privileged information leaks, contradiction, recurrence | X3, H3 |
| R2-PROT | protected computation, dependency closure, integrity, optimiser/normalisation leaks | H2, H3 |
| R2-CAUSAL | mechanism discovery, change detection, causal identification vs association | X2, X3 |
| THEORY-R2 | every theorem/guarantee of all six: scope, assumptions, function class, finite-sample vs region | all |

Every review answers, per target, the 17 questions of DIRECTIVE Part 5 §10 (preserved / may change / mathematical vs
numerical guarantees / privileged routing / unseen examples / contradiction / change-and-return / saturation / noise /
1,000-10,000 shifts / shared representation must change / persistent memory complexity / active compute / beats simple
replay? / novel combinations? / truly learns neural parameters?) in addition to items 1-5 above, and gives **at least
one executable counterexample for every guarantee whose assumptions might be violated** (scripts in
`reviews/R2/checks/<reviewer>_on_<target>_*.py`, output saved next to them as `.out`/`.json`). Item 4 becomes: the most
decisive experiment that discriminates the target from the strongest simple baselines (analytic random-feature ridge,
MLP + reservoir replay) and from the other five proposals, with a pre-registrable success criterion.
Compute: 1 thread per process, pinned to the reviewer's CPU (STATUS.md); ≤ 15 CPU-min per check.
