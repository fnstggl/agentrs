# I1 — failed or discarded ideas, and what each one taught

1. **Syntactic MDL refactoring alone (`libra_syn`).**
   - **What happened:** the learner admitted level-1 concepts only slowly, and some never. Reuse was hidden because
     the frozen search found commuting or rewritten variants of the same concept in different tasks (for example
     `sh_r sh_d sh_d` vs `sh_d sh_d sh_r`).
   - **Measured:** one concept occurring in 3 tasks saved only 0.7 bits, short of the log2(#candidates) margin.
   - **Lesson:** library learning has to work modulo equivalence. Behavioural fingerprints on the learner's own
     probe inputs fixed most of this; see RESULTS.

2. **Episodic cache with a mass-proportional mixture prior (first `libra_c`).**
   - **The rule:** cache weight λ = K/(K+θ), where K is the number of cached programs.
   - **What happened:** level-1 online solve rate fell from 0.96 to 0.62 on seed 0. The cache took prior mass in
     proportion to how many programs were *stored*, not how many were *reused*, so base primitives became 1.8
     bits dearer each and 4-primitive tasks fell out of budget.
   - **Fix:** λ is now estimated from observed token-level reuse (Beta(1,1) posterior).
   - **Lesson:** prior mass must track evidence of reuse, never storage volume.

3. **Naive OOPS-style macro caching (`macro`) kept as a baseline, not as a design.** It is strong when tasks repeat
   exactly (p_noise = 0.5), but on the always-nuisance stream it fell *below the frozen model* on level 1
   (seed 0: 0.42 vs 0.96). Every stored macro carries nuisance and dilutes the base grammar.
   - **Lesson:** immutability prevents destructive forgetting but not **accessibility forgetting** (an ability
     still stored but too expensive to find within budget).

4. **Expecting fingerprints to recover concepts under algebraic absorption (p_noise = 1.0).**
   - **What happened:** when every instance of a concept is wrapped in a nuisance op that cancels or absorbs part of
     it (`sym_h ∘ outline ∘ flip_h ∘ sh_u` is minimally `sym_h outline sh_u`), the concept is not a sub-span of
     *any* minimal program. Semantic refactoring then admits nothing more than syntactic refactoring does.
   - **Lesson:** the abstraction step needs anti-unification over equivalence classes (e-graphs plus an equational
     theory) or abstractions with holes, not span-matching.

5. **No-curriculum stream.** With no shallow tasks, nothing is solved, nothing is compressed, and nothing
   compounds. This is expected and confirmed (RESULTS).
   - **Lesson:** LIBRA needs some tasks within base search reach. The plausible remedy is partial-credit learning
     (residual leaves, 1.3.6 of the proposal), which is untested.

6. **Accessibility guard as a fixed half-budget split (`libra_cg`, `macro_g`).**
   - **What it did:** it restores base-level competence (L1 0.96 vs 0.92 for libra_c; macro on the flat stream
     goes from 0.33 to 0.89).
   - **What it cost:** reach at fixed compute (L3 0.62 vs 0.78; always-nuisance L2 0.35 vs 0.51), because tasks
     near the budget edge lose half their budget.
   - **Lesson:** a program-level mixture bounds the loss to 1 bit per program, but at fixed compute that one bit is
     paid by the deepest tasks. The allocation must be conditioned on context (a recognition model), not fixed.
