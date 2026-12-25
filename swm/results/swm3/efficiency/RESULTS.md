# Results: does experience teach SWM to choose better experiments? (pilot, in progress)

Protocol: `PROTOCOL.md` (frozen 2026-12-25 before any held-out case; selections recorded as amendments before evaluation). CPU only, $0.
**Status:** E4 and E0 are complete. E2a training-family results (used for selection) and the durable-learning test are complete; the exploratory and
confirmation evaluations of E2a are running and will be added here.

## E2a so far (training families; these chose the reference learner and the strongest fixed chooser, so they are not held-out evidence)

980 outputs in 26 families, family-averaged area under the balanced-error curve (`e2_training.json`, `e2_selection.json`).

| area | random | diverse | disagreement | disagreement+ | probe |
|---|---|---|---|---|---|
| fringe (reference learner) | 0.214 | 0.210 | **0.203** | 0.208 | 0.207 |
| tree | **0.221** | 0.320 | 0.314 | 0.309 | 0.304 |
| DNF | **0.265** | 0.379 | 0.413 | 0.413 | 0.372 |
| junta | **0.240** | 0.320 | 0.314 | 0.335 | 0.273 |

- **Chosen queries help only a learner that builds its own features.** With fringe every active chooser beats random (disagreement −0.011 [−0.018, −0.005]).
  With a plain tree, DNF or junta, every active chooser is clearly worse than random: actively chosen vectors are a biased sample, and only the learner that
  constructs features turns them into a good hypothesis. Better experiments and better use of evidence are not separable here; they interact.
- **Durable learning** (3,330 pairs on training families): keeping the learned rule of an output as a feature for the circuit's next outputs changes their
  area by −0.001 [−0.003, +0.001]; keeping its raw observations at matched memory by +0.001 [0.000, +0.002]; rule minus observations −0.002 [−0.004, 0.000].
  As a **starting point** before any label, a kept rule predicts the next output with balanced error 0.448 [0.417, 0.468] against 0.5 for a constant;
  kept observations give 0.497. Experience improves the starting point a little and the learning from new labels not at all (`e2_durable.json`).
- **Cost of training the learned chooser** (all 26 families): 848 states, 106,868 branches, 296,292 labels, 914 CPU seconds; the scorer's in-sample
  correlation with the measured gain of a query is only 0.09 (`e2_learned_components.json`).

## E4 (part): research decisions on recorded training runs (LCBench)

15 held-out datasets, 5 repetitions, test-regret area in accuracy points (mean over budgets of 0.25 to 16 median full runs; lower is better). Selection on the
20 training datasets chose portfolio with successive halving as the strongest fixed method.

| test-regret area | datasets held out | datasets and configurations held out |
|---|---|---|
| successive halving (no history) | 4.95 | 4.94 |
| portfolio, k = 20 prior datasets | 4.38 | **2.27** |
| portfolio with successive halving, k = 20 (strongest fixed, chosen on training data) | 3.75 | 3.51 |
| learned policy, curves only, k = 20 | **3.57** | 3.39 |
| learned policy, untrained default (k = 0) | 13.39 | 12.75 |

| id | contrast (points, 95% interval over datasets) | datasets held out | configurations held out too |
|---|---|---|---|
| L1 | portfolio with halving − halving | **−1.19 [−2.02, −0.42]** | **−1.43 [−2.57, −0.52]** |
| L2 | learned policy (curves) − strongest fixed | −0.18 [−1.19, +0.78], no claim | −0.12 [−1.20, +0.83], no claim |
| L3 | + gradient summaries − curves | +0.14 [−0.02, +0.34] | −0.05 [−0.11, +0.00] |
| L3 | shuffled summaries − curves (control) | +0.04 [−0.03, +0.15] | +0.01 [−0.03, +0.06] |
| L3 | masked summaries − curves (control) | 0.00 | 0.00 |
| L4 | policy k = 20 − k = 1 (mean of 3 orders) | **−5.96 [−9.62, −2.75]** | **−3.20 [−4.75, −1.86]** |
| L4 | policy k = 20 − k = 16 | −0.02 [−0.37, +0.30] | −0.04 [−0.19, +0.12] |

**What carried the gain: existing knowledge, not the policy.** The policy improves strongly with experience, but so does the fixed method that reads the same
prior datasets. At matched knowledge (same k), the learned policy minus portfolio with halving is −0.45 [−1.88, +1.08] at k = 1, **+1.88 [+1.05, +2.75]** at k = 4,
**+0.92 [+0.23, +1.65]** at k = 8, −0.17 [−0.92, +0.62] at k = 16 and −0.18 [−1.19, +0.78] at k = 20 (datasets held out; `e4_matched_knowledge.json`). The
policy is better than the fixed methods at the smallest budgets (5.1 against 5.9 points at 0.25 of a full run) and worse at the largest (1.9 against 1.3).
With configurations held out, a hyperparameter model fitted on the training half orders unseen configurations well enough that plain portfolio training is
best (2.27), better than the method selected on training data (+1.24 [+0.52, +2.04] for portfolio with halving). Gradient summaries add nothing that the
curves do not already carry. The selector's own CPU is 0.1 to 0.3 s per episode, negligible beside the runs it schedules (median full run 46 to 1,922 s).
No fresh training runs were possible here, so none of this is a validated compute saving.

## E0 (diagnostic): a fixed proof searcher on Metamath propositional calculus

200 target theorems in 10 sections, axioms and definitions always available, every unification attempt counted as a node.

| solved | neither | R (4 neighbours) | E (32 earlier lemmas) | both | positive control (the lemmas its proof cites) |
|---|---|---|---|---|---|
| 10^3 nodes | 0% | 4.5% | 0% | 4.5% | 82% |
| 10^4 nodes | 0% | 6.5% | 0% | 7.0% | 88% |
| 10^5 nodes | 0% | 10% | 0% | 8.0% | 91% |

- **Interaction** [solved(both) − solved(E)] − [solved(R) − solved(neither)]: 0.00 [−0.03, +0.01], +0.005 [−0.05, +0.02] and −0.02 [−0.13, +0.01] at the three
  budgets. Targets solved only with both: 1, 4 and 4.
- **The searcher can use relevant lemmas** (positive control 82 to 91%), but neither recency nor random earlier lemmas supply them, and 32 extra lemmas slow the search
  (both solves fewer than R alone at 10^5). The bottleneck in this setup is retrieving the right lemmas, not combining them. This setup is shelved, as the
  brief provides; the gap between 10% (neighbours) and 91% (the right lemmas) is the value of choosing what to retrieve, which is the same question as E2.
