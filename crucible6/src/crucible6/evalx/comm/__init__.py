"""Communication evaluation layer (INTERFACE_CONTRACTS_v3 section 8; rulings M9, M10) for L3, L8 and E7.

* ``metrics``: EGG metric ports (entropy, I(M; Z) with permutation nulls, topsim, posdis, bosdis), golden-tested.
* ``meanings``: evaluator-side meaning functions registered and sealed per experiment BEFORE it runs; a check that a
  meaning is not decodable from the listener's own observation.
* ``causal``: causal influence of received messages on listener actions (policy-level CIC / flip rate, world-fork
  message swaps).
* ``controls``: C0 intact, C1 ablated, C2 shuffled, C3 random from the pooled channel, C4 delayed, and the C5
  matched-compute no-channel training check.
* ``transmission``: T1 newcomer, T2 adoption, T3 chains, cross-play.
* ``decision``: L3 / L8 decision-rule templates with meaning-free PRIMARY statistics.

Evaluator-side only: nothing here is importable by learners by contract (learn sits upstream of evalx), and meaning
values are stored outside learner-readable paths.
"""
