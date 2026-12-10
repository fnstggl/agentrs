# Team RD — proposed edits to shared registries (coordinator merges)

## dni/HYPOTHESES.md — new rows (proposed)

| id | RQ | hypothesis | decisive measurement | status | owner |
|---|---|---|---|---|---|
| H-B4 | B | Inside the exact archive-free class (fixed dictionary + cumulative statistics), the only possible "representation learning" is learning the prior / metric (THEORY RD-2); a metric computed from the statistics alone improves FEW-SHOT accuracy on held-out classes and keeps improving as more classes are seen | held-out-class few-shot NCM / ridge vs number of seen classes; full-data probe unchanged | proposed (E3 run, see LOG) | Team RD |
| H-B5 | B | A transported analytic head (affine shift fitted on current data + residual-noise charge, PROPOSAL_RD3) over a fine-tuned encoder recovers most of the stale→oracle old-task gap, and feature distillation keeps it near-exact while the held-out probe still rises | (linN − stale)/(oracle − stale) per task; held-out probe | proposed (E2 run) | Team RD |

## kb/claims.md — proposed new claims (THM-ours, THEORY.md)

- [C-RD-1] Exact transport of cumulative ridge statistics (S, B) through a change of representation exists for all
  histories with arbitrary real targets iff the new features are LINEAR in the tracked features on the data support;
  invertibility of a nonlinear map is irrelevant (z^3 counterexample), and non-invertible linear maps are fine. —
  [THM-ours] dni/teams/RD/THEORY.md RD-1; [EMP-ours] test_rdlib.py
- [C-RD-2] Inside a tracked dictionary, every exact archive-free representation z = M psi has the same hypothesis class;
  learning M = learning the prior precision lambda (M^T M)^-1; only sample efficiency can improve. — [THM-ours] RD-2
- [C-RD-3] With a frozen lower level h, the multiset {h(x_i), y_i} is sufficient (and, for indicator-rich future
  features, necessary) for exact backfill of any upper feature; quantised latents give an O(n L eps) statistic error. —
  [THM-ours] RD-3
- [C-RD-4] Under approximate (linear) transport of a new feature block, the term sum_old e y^T (new-feature residual x
  old labels) is not identifiable from any statistic of the old features: archive-free exact heads cannot obtain
  backward transfer from new features. — [THM-ours] RD-4b
- [C-RD-5] Transporting the prior Lambda' = T Lambda T^T with (S, B) makes re-parametrisation prediction-exact for every
  lambda (repairs Q5.4). — [THM-ours] RD-5
