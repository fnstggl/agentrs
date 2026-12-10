# I1: proposed registry edits (for the coordinator to merge)

## Proposed hypotheses

- **H-I1-1 (compounding = amortized compression).** At fixed per-decision compute, a learner that stores
  MDL-admitted abstractions (refactored modulo behavioural equivalence), together with reuse-weighted episodic
  programs, reaches compositional depths that a frozen learner cannot reach. Its gain over "frozen + perfect raw
  memory" is a *compute* gain, and that gain grows with depth.
  - **Status:** supported (discovery) on the LIBRA grid toy, depth ≤ 3. See RESULTS.md.
  - **Kill criterion:** a non-oracle frozen + raw-memory system matches it at equal compute for depth ≥ 3 on a
    stream whose generator differs from the learner's DSL.
- **H-I1-2 (accessibility forgetting).** Immutable units prevent destructive forgetting but not loss of
  accessibility through prior dilution. The prior mass given to stored units must track their *observed reuse*.
  - **Status:** supported (discovery). Naive macro caching fell below the frozen model on level-1 tasks in the
    always-nuisance stream (0.51 vs 0.90) and on the flat stream (0.33 vs 0.92). Reuse-weighted caching
    degraded only mildly (0.82 at p_noise = 1.0).
  - A fixed half-budget program-level guard restores level-1 competence but costs depth-3 reach (0.62 vs 0.78).
- **H-I1-3 (absorption limit).** Span-based library learning, syntactic or semantic, cannot extract a concept when
  every instance is composed with context that algebraically absorbs part of it. This needs anti-unification over
  equivalence classes (e-graphs) or abstractions with holes.
  - **Status:** observed (p_noise = 1.0 stream). Untested remedy.

## Proposed FAILED_IDEAS lines

- Syntactic-only refactoring for library learning: it misses reuse hidden by commuting or rewritten variants (I1).
- Cache prior mass proportional to the number of stored items: it dilutes the base grammar and solve rate drops
  (I1).
- OOPS-style "freeze every solution as a macro": strong under exact repetition, but below the frozen model under
  nuisance (I1).
