# Compositional grid worlds (CGW): does experience transfer where families DO share structure? (pre-registered 2026-12-17)

Motivation: `results/swm3/transfer/GENERALISATION.md` concluded that on Continual-ARC's held-out families experience
cannot transfer because the families share no structure (measured q ~ 0), and predicted transfer exactly where
structure is shared. CGW makes the shared structure the experimental variable.

## Domain
`experiments/swm3/cgw/worlds.py` (the experimenter's generator; the learner sees only grids). 12 parameterised grid
primitives in two disjoint sets: S1 geometric (gravity, mirror, upscale, rotate, crop_largest, extend_rays), S2 colour /
object (recolor_by_size, hollow, fill_enclosed, swap_colors, remove_color, keep_largest). A family is a composition of
2 primitives of ONE set with family parameters. Design seed 0, per set: 10 training families, 8 "comp" test families
(new pairs of the same set's primitives), 4 "param" test families (a training composition with new parameters).
All families pass a well-posedness check (valid, non-identity, varied outputs).

## Arms (crossover; the unchanged EnsembleCarcLearner, f200_ours settings, Haiku 5.5 only, no escalation)
* Streams: L1 learns on S1's 10 training families, L2 on S2's (3 instances each, seeded random order, learning on,
  knowledge consolidation on). Authentic snapshots before each new family.
* Test (frozen, state restored before every instance): every test family of BOTH sets (24 families) under
  **A** fresh (empty state), **E1** L1's final state, **E2** L2's final state; R = 2 replicates (instance seeds 1000,
  1001). For an S1 test family E1 is MATCHED (shares primitives) and E2 UNMATCHED; vice versa for S2.
* GML extension (run only after the main contrast, same rules): E1+GML1, E2+GML2 with schemas extracted from each
  stream (`swm2.gml`), to test whether re-fitted mechanisms catch "param" families that exact transfer cannot.

## Predictions (from the theory) and decision rules
* P1 (relevance): matched - unmatched > 0 (the same amount of memory, differing only in relevance), on per-call
  P(correct) and solve rate, family-paired over the 24 test families. Supported if the bootstrap interval of
  matched - unmatched per-call P(correct) excludes 0.
* P2 (kind): the effect is larger on "param" families than on "comp" families; exact transfer cannot fire on either
  (new parameters / new compositions), so any "param" gain must come from the prompt routes, and the GML extension
  should add on "param".
* P3 (cost of irrelevant memory): unmatched - fresh <= 0 (kappa).
* If P1 fails with q > 0 by construction, the bottleneck is the MECHANISM (SWM cannot exploit shared structure), not
  the domain; if it holds, the ARC null is explained by the domain (q ~ 0), and SWM does compound where structure
  is shared.

## Difficulty gate (the only thing the pilot may change)
Pilot: fresh A on 8 test families (2 per set x kind), 1 replicate. If fresh solve >= 85%, the families are too easy
and the design switches to 3-primitive compositions (same sets, same construction), recorded here before the main
runs; if <= 10%, to 1-primitive "param"/"comp" analogues. No other setting is changed after the pilot.

## Budget
Group cap `p3x_cgw` 30 USD inside the session cap (96 USD). Estimated: streams ~1.5, main test 24 x 3 arms x 2 = 144
instances at <= 0.045 = 6.5, GML extension ~4.5.

## Difficulty gate outcome (2026-12-17, before any main run)
Pilot (fresh A, design seed 0, 2-primitive, 8 families x 1): 7 of 8 solved (87.5%), 6 of them in the first wave of 5
calls; 0.14 USD. >= 85%: per the rule above the design switches to **3-primitive compositions** (same two sets, same
construction: 10 training triples, 8 new triples, 4 training triples with new parameters per set; design seed 0).
Nothing else changes. The pilot's families are not reused as evidence.

## Amendment 1 (2026-12-17, after the adversarial design review, before any stream on the revised design)
The review (`review/REVIEW.md`, verified by the coordinator: S1-c10, S1-c17 reproduced by S1-t2 and S1-p18 by S1-t7 on
20 of 20 instances) found that 4 S1 test families of the 3-primitive design were training functions under another
name (exact transfer would have favoured the matched arm with no compositional transfer), 14 degenerate compositions
and a generator quirk. The two streams started on that design were STOPPED (aborted, kept in aborted_v1/, 0.56 USD with
the pilot) and are not evidence.
Revised design: `review/design_v2.design_checked` (same construction + admissibility filters F0-F4: every step visible
on >= 65% of instances; no test family agrees with any training family on > 5% of instances nor is reproduced on its
driver 2-demo suite; no duplicates; param != parent; cross-set check). Audited for design worlds 0 and 1: zero exact
transfers. Changes to the plan, following the review's power advice: TWO design worlds (seeds 0 and 1), each with its
own L1/L2 streams; R = 1 per world (instance seed 1000); arms A, E1, E2 on all 22-24 test families of each world.
Analysis: P1 pooled over both worlds (families keyed world:fid), AND per set (same sign required in both), with the
state x set interaction; the number of related programs shown per first message is reported (the arms hold the same
STORED memory, not the same SHOWN memory). Gate after the streams (free): every stored program of E1/E2 run on every
test family's driver suites; any exact reproduction is reported and the family flagged.

## Amendment 2 (2026-12-17, after the first offline composition result on world 0, before any control run)
Candidate (`swm2.gml.compose`): primitives decomposed by the model from each stream's verified programs (verified by
recomposition, deduplicated by behaviour) + model-free beam search over compositions of <= 3 learned operations on
the new family's first 2 examples. Offline result, world 0 (exploratory, not pre-registered before seeing it):
matched library 16/24 test families right on the test input, unmatched 0/24, no library 0/24.
Pre-registered now, before running them:
* CONTROL G (the decisive one): a GENERIC library written zero-shot by the same model (no task, no experience; same
  format, same parameter-domain rules, ~20 operations, 1 call + repairs for failing ops), searched identically. If G
  solves as many families as the matched learned library, the gain is search + generic primitives, not experience.
  Primary contrast: matched learned - generic, per family (McNemar / sign over families), both worlds.
* Experience scaling: libraries built from the authentic stream snapshots after 2, 5 and 10 families (same
  extraction), searched identically; prediction: coverage of matched test families grows with families met.
* World 1 offline evaluation with both learned libraries, identical settings (beam 40, depth 3, 2 examples).

## Amendment 3 (2026-12-17, after the main crossover in both worlds, before these runs): experience scaling
Existing SWM: arm E loaded from the AUTHENTIC stream snapshots after 2 and 5 families met (`snapshots/f02_*`,
`f05_*`), evaluated on its MATCHED S1 test families (where the main effect is), both worlds, R = 1; the final states
(10 families) and fresh A are the end points. Composition: world-1 libraries from the same snapshots, offline
(replicating world 0: 1 / 2 / 16 of 24). Prediction: matched solve rate and per-call correctness increase with the
number of families met.
