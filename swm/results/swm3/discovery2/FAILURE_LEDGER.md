# Failure ledger, cycle 2

| What failed | Explanations tested | What the measurements say | Consequence |
|---|---|---|---|
| Nonlinear terms made the closed-form practice learner worse, and more so with more data (product terms -0.13, -0.18, -0.26 at 3, 6, 12 runs) | (a) overfitting by many extra columns; (b) predicted paths that run away | (b): 22-24% of worlds left three times the observed range; without them the loss was +0.02 / -0.03. (a) predicts less harm with more data, the opposite was seen | Rollouts of all practice learners stay within twice the observed half-range (`targets.GUARD`). A change of the environment, made before any improver result was recorded |
| After that repair the `ridge` learner still offers almost no gain (best hand-made edit +0.03) | saturated target | it already scores 2.26, near the others' best | kept as a near-saturated control: a good improver should change little there |
| `switchyard`: no idea found in about 1,300 candidates | search too small; idea too weakly rewarded | the oracle program itself helps only modestly | open, repeated runs pending |
| Weighing half runs by held-out data at one run made predictions worse | too little evidence for held-out weights | worse in the exam | in-sample weights at one run |
| Life of 60 worlds gave no gain on ordinary dev families | the network already covers them; ideas lost in tidying | the network alone scores the same there | measure inventions on worlds outside pair functions |
