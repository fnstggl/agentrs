# Hypotheses of the brief and where each one stands

*Final* = measured on worlds drawn after the freeze (`CONFIRMED.md`). *Development* = not a claim. Numbers are differences in log error, positive = better, with 95% intervals over laws. Causes are in `FAILURE_LEDGER.md`.

| | Hypothesis | Tested by | Where it stands, 2026-12-26 |
|---|---|---|---|
| H1 | Sparse symbolic dynamics needs fewer observations | engineered term library with trained strengths against learned activations | **Refuted for practised laws** (final: the learned form is ahead by 1.04 at the same evidence). For unfamiliar laws the terms are as good for whole courses (F19) and better in Crucible worlds (F17) |
| H2 | Learned relational representations generalise better | `F.combos`, `F.laws`, `F.simulators`, `F.crucible` | **Mixed**, final: next step on new laws and combinations +0.59, whole courses there no difference, Crucible -0.56 |
| H3 | Disagreement per cost is an efficient choice of experiments | `F.episodes.known` | **Not shown**, final: +0.016 of J over random (-0.004 to 0.043). A privileged planner gains 0.072 |
| H4 | Learned multistep choice beats one-step where information is delayed | `C.*` (small designed tasks) | **Partly**: solves one of three designed tasks, a second one with backward practice, the third not. In physical worlds learned choice is no better than a fixed rule (F0) |
| H5 | Recurrent, error-conditioned updates adapt faster | `rwm`, `fast` against a closed-form belief | **Not shown**, final: 0.32 (recurrent) and 0.49 (fast weights) behind at equal steps. The recurrent one still improves with training (0.25 from 1,200 to 2,500 steps), so for it this is about the budget; fast weights had stopped improving (0.03) |
| H6 | Learned plasticity extracts more from identical evidence | `refine` against `solve` on the same frozen activations | Development only, one seed: +0.087 (0.057 to 0.116). Dropped when the learned form of laws gave more |
| H7 | Handling of changed laws improves adaptation | learned revision of old evidence | **Only where laws change**, final: long predictions +0.27 in `regime`, +0.011 (-0.027 to 0.069) over all laws |
| H8 | Inventing latent variables finds mechanisms outside the initial class | growth inside a world, asking for an unmeasured entity, members for new kinds | **Depends on the evidence**, final: new functions from one world -0.04; from 32 worlds of a kind +0.42; a hidden *entity* from one world +0.36 (0.22 to 0.62) |
| H9 | Reusable abstractions make learning increasingly efficient | new members kept in a library | **Partly**, final: members add without forgetting, also from unlabelled worlds. That each member makes the *next* one cheaper was not tested |
| H10 | Compressed predictive state and selective retrieval beat raw episodic memory | `recall`, `revise` | Development only: comparing whole hypotheses beats learned trust in single runs |
| H11 | Choosing training worlds by expected progress beats even practice | `N.train.K.solve.*` | **Not supported**, development, one seed: 0.186 worse |
| H12 | Adversarial worlds plus diversity improve transfer | `variety.py` | Development: 4 instead of 2 practised laws +0.53, 16 instead of 4 only +0.05 (-0.03 to 0.12). Adversarially made worlds not tested |
| H13 | Structural program edits find what tuning cannot | `X.self_improvement.apprentice` | **Supported in a small space**, final: +0.18 (0.12 to 0.24) at equal compute, the edit is structural (`solve` to `law`). It is one of 24 changes written by Claude |
| H14 | An editing policy becomes better at proposing with experience | `X.improver.small.apprentice.*` | **Supported**, final: the improver after practice makes better children than before it, +0.093, in four of four parents |
| H15 | New proposal operators from failed attempts | | Not tested: the operators are fixed |
| H16 | Learning to allocate trials improves later improvement | the improver edits itself, `X.improver.small.learner.0` | **Not shown**: the improver that edited itself is no better than its ancestor (-0.004 and -0.010 on two parents) |
