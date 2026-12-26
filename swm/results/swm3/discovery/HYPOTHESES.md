# Hypotheses of the brief and where each one stands

Status words: *supported on development data* is not a claim (claims need the confirmation sets, see the audit). Numbers and records are in `FAILURE_LEDGER.md` and `runs/`.

| | Hypothesis | Tested by | Status, 2026-12-26 |
|---|---|---|---|
| H1 | Sparse symbolic dynamics needs fewer observations | engineered term library (`updaters.py`, `N.ref.*`) against learned activations | Mixed: worse at one-step prediction from the same evidence (-1.68 against -1.98), better at long predictions in the distance laws its library contains |
| H2 | Learned relational representations generalise better | `X.novelty.*` | Development data: better in new combinations and graphs, no better in other units |
| H3 | Disagreement per cost is an efficient choice of experiments | `P.*` | Barely: +0.008 of J over random choice, a privileged one-step planner gets +0.054 |
| H4 | Learned multistep choice beats one-step where information is delayed | `C.*` (small designed tasks) | Works in `scan_read` (3 of 3 seeds), fails in `finder` and `chain` with the plain recipe; practising the last decision first repairs `finder`. Not tested in the physical worlds |
| H5 | Recurrent, error-conditioned updates adapt faster | `rwm`, `fast` against `solve` | Not so far: behind at equal steps; adequacy grid pending |
| H6 | Learned plasticity extracts more from identical evidence | `refine` against `solve` on the same frozen activations | Development data: yes, -0.087 (-0.116 to -0.057), one seed |
| H7 | Handling of changed laws improves adaptation | `revise`, `recall` against `solve` | Development data: yes. `revise` (competing histories judged on held-out runs) cuts the long error in `regime` from 1.14 to 0.60 without cost elsewhere; `recall` with the same practice reaches 0.87 |
| H8 | Inventing latent variables from residuals finds mechanisms outside the initial class | `F2.grow.*`, `X.representation.dev` | Works for one law without hidden state (`gyro`), not for `trail` |
| H9 | Reusable abstractions make learning increasingly efficient | not built beyond learned activations | Not tested |
| H10 | Compressed predictive state and selective retrieval beat raw episodic memory | `recall` keeps statistics per run | Partly tested, see H7 |
| H11 | Choosing training worlds by expected progress beats even practice | `N.train.K.solve.*`: same 1,200 updates, same worlds, only order and shares differ | Not supported (one seed, development data): shares by expected progress are worse than even practice (+0.186, 0.087 to 0.297), shares by present error +0.039 (-0.035 to 0.113), simple laws first +0.001 (-0.042 to 0.046) |
| H12 | Adversarial worlds plus diversity improve transfer | | Not tested yet |
| H13 | Structural program edits find what tuning cannot | `X.self_improvement.*` | Pending |
| H14 | An editing policy becomes better at proposing with experience | `X.self_improvement.learner` against `.uniform` | Pending |
| H15 | New proposal operators from failed attempts | operators are fixed, written by Claude | Not tested; not possible in the present improver |
| H16 | Learning to allocate trials improves later improvement | self-edits of the improver, `X.improver.*` | Pending |
