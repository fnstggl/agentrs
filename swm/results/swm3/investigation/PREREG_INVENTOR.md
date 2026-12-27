# Preregistration: do proposals conditioned on the current failure beat unconditional ones?

Written 2026-12-27 while the development run (`inventor.full.0`, seed 0) was training and before its result was seen. Known at that time: random proposals and exhaustive search on judging problems of salt 9 (headroom), and the practice gain of the first 100 steps, which was not above that of an untrained network. Confirmatory: seeds 1-4, each judged on problems of its own (salt 100 + seed) that no other run uses.

**Object.** `invent.Inventor` reads the learning rows of a problem together with the current program's nodes, prediction and residual, and proposes new nodes. A node is an operation on two existing nodes, so compositions of any depth arise by repetition. It learns only from the validated gain of its own proposals.

**Arms (same network, practice problems, steps, evaluations):** `full`; `nofailure` (inputs and program only); `targetonly` (sees the task, not where the program fails); `shuffled` (failure of another problem). Untrained: random programs over the same operations with the same number of evaluations.

**Measure.** Log of the final loss relative to the start, on rows that neither the reader, the validation nor the inventor used; 6 turns of at most 8 evaluated proposals; mean of the two unseen structure types `newpairs` (nestings never practised) and `deeper` (one level deeper than practised).

**Test.** Unit = training seed (4). Difference (other arm minus full), 95% t interval. SUPPORTED if above 0 and at least 0.05; UNSUPPORTED if the upper end is below 0.05; else INCONCLUSIVE. Separate claims against random programs, `nofailure`, `targetonly` and `shuffled`. Code: `evidence.claim_invention`.

**Falsifiers.** An arm that evaluated more proposals than `full` or fewer than 95% of it makes the comparison invalid. Copies of existing nodes and duplicates are never evaluated and never credited (`test_provenance.py`).

**Human-supplied, not claimed as discovered:** the eight operations, the linear reader refitted after each change, the pairwise read-out, the practice distribution, the accept-if-validated loop. A positive result would mean learned, failure-dependent construction within this space (class F for the programs), not invention of new primitives.

## Amendment 1 (2026-12-27, before any confirmatory seed)

Training of all four arms now labels every possible next node with its validated gain (closed form, tested equal to single evaluations) while the programs still grow by the arm's own proposals. Reason: in the development run with labels for own proposals only, 200 steps gave no practice gain over an untrained network, whereas 70 steps with full labels gave -1.41 against -0.89 (random) on practice structures and -0.47 against -0.33 on `newpairs` (48 development problems, salt 0). The representation is therefore sufficient. The run on own proposals started to improve after about 300 steps (0.60 at 300, 0.86 at 400), so full labels are a saving of computation, not a necessity. Consequences: (1) the inventor's *practice* uses about 129 evaluations per turn instead of 8; the judged comparison is unchanged, 8 per turn for everybody; (2) a positive result says that such an inventor can be learned from complete outcomes, not that it learns from its own few proposals; the latter is a separate question (`labels="own"`). 800 steps per arm. The test, the margin and the seeds stay as they were.

## Amendment 2 (2026-12-27, before any confirmatory seed): amendment 1 is withdrawn

The development run on own proposals only (seed 0, 1200 steps, 591 s) finished and did learn. All arms therefore train as first registered: labels from the arm's own evaluated proposals only (`labels="own"`), 1200 steps. Development numbers, final log loss relative to the start on `newpairs` / `deeper` / `longer`: inventor -1.17 / -0.88 / -1.48; random programs at the same budget -0.31 / -0.24 / -0.38; random with four times the evaluations -0.94 / -0.66 / -0.97; exhaustive -2.09 / -1.57 / -2.74; the same inventor with the failure information removed -0.28 / -0.23 / -0.37 (an intervention, out of its training distribution; the trained control arms decide). Expectation: all four claims hold except possibly the one against `targetonly`, which can compute the residual by itself. The test, the margin and the seeds are unchanged.

## Amendment 3 (2026-12-27 07:12 UTC, before any confirmatory result was read)

A fifth opponent, `inventor.screen.{1-4}`: every candidate is fitted on the learning rows, the best eight are validated (`inventor.screened`). Development result on seed 0: it is far better than the inventor (-2.18 against -1.17 on new pairs). A fifth claim is registered with the same measure, units, margin and test: "beats greedy screening at equal validations". **Expectation: UNSUPPORTED.** The claim against random programs keeps its test, but is reported together with this one; alone it does not show useful invention.
