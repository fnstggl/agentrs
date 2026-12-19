# Compositional grid worlds: experience DOES transfer where families share structure (2026-12-17)

Pre-registration with three amendments: `PREREG.md` (each written before the runs it governs). Design review:
`review/REVIEW.md` (an adversarial agent found 4 test families identical to training functions in the first design;
the design was fixed and the first streams discarded before any contrast was run). Count-only results: the JSON files
beside this report. Generator: `experiments/swm3/cgw/worlds.py` + `review/design_v2.py`; the learner only ever sees
grids.

## Why this domain
On Continual-ARC's held-out families experience did not transfer, and the analysis (`../transfer/GENERALISATION.md`)
traced this to the DOMAIN: ARC-AGI-2 evaluation families share no structure (0 of 1,106 family pairs cross-explain;
a library of other families' solutions carries no information beyond the generator's own outputs). It predicted that
the same learner should transfer where families DO share structure. Compositional grid worlds make shared structure
the experimental variable: 12 parameterised grid primitives in two disjoint sets (S1 geometric, S2 colour/object);
a family is a 3-primitive composition within one set; two learning streams (10 families of S1, 10 of S2, 3 instances
each); 24 test families per world (per set: 8 NEW compositions of the set's primitives, 4 training compositions with
NEW parameters). Crossover: each test family shares primitives with one stream (matched) and none with the other
(unmatched), so the two experienced arms hold memory of the same origin and kind and differ in relevance. Two
independent design worlds (seeds 0, 1). Learner: the unchanged `EnsembleCarcLearner` (f200_ours settings), Haiku 5.5
only. Gates: no stored program reproduces any test family's examples (0 flags in both worlds), so exact transfer
cannot fire.

## 1. The existing SWM transfers when structure is shared (pre-registered P1)

48 test families (2 worlds x 24), one instance each per arm, paired by family:

| | A fresh | E unmatched | E matched |
|---|---|---|---|
| solved | 62.5% | (by family, see below) | |
| per-call P(correct) | 30.2% | | |

| contrast (paired over families) | solved | per-call P(correct) | model calls / instance |
|---|---|---|---|
| **matched - unmatched (P1)** | **+20.8 points [+6.3, +35.4]**, 12 up / 2 down | **+28.4 points [+18.9, +38.3]** | -5.3 |
| matched - fresh | +27.1 [+12.5, +41.7], 15 / 2 | +26.4 [+16.1, +37.6] | -4.7 |
| unmatched - fresh (P3: cost of irrelevant memory) | +6.3 [-4.2, +16.7] | -2.0 [-8.1, +4.5] | +0.7 |
| per world: matched - unmatched | world 0: +33.3 [+16.7, +50.0]; world 1: +8.3 [-12.5, +29.2] | world 0: +23.9 [+11.9, +37.9]; world 1: +32.8 [+18.9, +48.5] | |
| by set: matched - unmatched | S1 +45.8 [+25.0, +66.7] (11/0); S2 -4.2 [-16.7, +8.3] (fresh already ~90%) | S1 +49.6 [+35.5, +62.9]; S2 +7.2 [+1.0, +14.9] | S1 -10.0; S2 -0.7 |
| by kind (P2): matched - unmatched | comp +18.8; param +25.0 | comp +26.2 [+15.2, +37.7]; param +32.8 [+14.7, +52.6] | |

P1 is supported by its pre-registered criterion (per-call interval excludes 0, pooled and in EACH world; same sign in
both sets). P2 holds in direction (larger on new parameters), with overlapping intervals. P3: irrelevant memory costs
nothing measurable here. Route attribution (world 0, free): with matched memory, 78% of Haiku's replies CALL a learned
helper (right 34% of the time); with unmatched memory 39% call one (right 7%). On ARC the same learner called helpers
in 0 of 926 replies: the prompt route is used exactly when its content is relevant.

## 2. A better candidate: learned primitives + composition search (`swm2.gml.compose`)

The stream's verified programs are decomposed by the model into reusable operations with finite parameter domains
(admitted only if recomposition reproduces the task's examples; deduplicated by behaviour), and a new family is
solved by a model-free beam search over compositions of up to 3 learned operations on its first 2 examples.

| offline, first 2 examples, 0 model calls | world 0 | world 1 | pooled |
|---|---|---|---|
| matched learned library | 16 / 24 | 14 / 24 | **30 / 48** |
| unmatched learned library | 0 / 24 | 0 / 24 | 0 / 48 |
| no library | 0 / 24 | 0 / 24 | 0 / 48 |
| **control G: generic library written zero-shot by the same model, same search** | 3 / 24 | 1 / 24 | **4 / 48** |

Learned vs generic, world 0: 13 families only the learned library solves, 0 only the generic one (sign test p ~ 0.0002).
The generic library NAMES the same kinds of operation (rotate, gravity, crop, fill, rays, swap colours ...); what
experience adds is the domain's exact conventions (how gravity treats objects, where rays stop, what is "largest"),
which the model's prior leaves ambiguous: concrete conditional information I(h*; M | D, theta) > 0.

Live arm (`ComposeCarcLearner`: the unchanged learner with the search run before derivation; a found program is
submitted like an escalated one; derivation as usual otherwise), matched libraries, both worlds:

| | solved | charge (of 16) | model calls / instance | USD / instance |
|---|---|---|---|---|
| A fresh | 62.5% | 8.08 | 14.1 | 0.030 |
| E matched (existing SWM) | (see section 1) | | | |
| **C compose** | **89.6%** | **3.90** | **4.8** | **0.010** |

## 3. Experience scaling (authentic snapshots)

Composition library from the stream snapshot after k families (matched test families solved, offline):
world 0: k = 2: 1 / 24; k = 5: 2 / 24; k = 10: 16 / 24. World 1: 0 / 24, 1 / 24, 14 / 24. Unmatched libraries 0 at
every k. Coverage jumps once every operation a 3-step composition needs has been learned (a threshold, not a slope).

Existing SWM, arm E loaded from the same authentic snapshots, on its matched S1 test families (12 per world, R = 1):

| families met | solved (w0 / w1) | per-call P(correct) (w0 / w1) | model calls / instance |
|---|---|---|---|
| 0 (fresh) | 5 / 4 of 12 | 8.5% / 12.5% | 17.3 / 17.5 |
| 2 | 9 / 7 | 34.6% / 9.0% | 12.8 / 17.3 |
| 5 | 6 / 7 | 23.9% / 17.2% | 15.0 / 16.3 |
| 10 (final) | **12 / 10** | **55.1% / 59.0%** | 8.3 / 9.1 |

End points robust (37.5% -> 91.7% solved; 10.5% -> 57% per call; half the calls); the middle is noisy and not
monotone at n = 12 per point (world 0 dips from 2 to 5 families). Count-only: `scaling_swm_S1.json`, `compose_w*_k*.json`.

## 4. What this establishes, and what it does not

* Established (two worlds, 48 families, pre-registered criterion): the SAME SWM that showed no transfer on ARC-AGI-2
  transfers strongly when test families share primitives with its experience, and not at all from irrelevant
  experience; a learned-primitive composition mechanism transfers further at a third of the inference.
* The domain is synthetic and built from a fixed primitive set; its generator and the method were written by the same
  team (counterweights: an adversarial design review, two worlds, crossover, a zero-shot generic library control, and
  gates against exact transfer). Real domains will have partial and noisier overlap; the measured q and I(L) predict
  how much of this carries over.
* Not shown here: transfer to primitives never seen (by construction impossible in this design), robustness to
  distractor primitives, or scale beyond 10 training families per set.
