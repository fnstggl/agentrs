# Protocol: does experience teach SWM to choose better experiments?

Frozen on 2026-12-25 (UTC), after the brief arrived and before any held-out case was evaluated. It supersedes `PREREG.md` where they differ;
`PREREG.md` stays as the record of the first plan. Only design runs on cycle-12 design circuits had been started (and were stopped, under the old rules);
no exploratory or confirmation result exists. CPU only, $0, public data, no pretrained teacher, no rented machine, no leaderboard.
Selections that this protocol leaves to the training data are made by the rules written here and recorded under "Amendments" before evaluation.

**Not available locally, recorded as such:** fresh training runs of LCBench configurations (no deep-learning framework is installed and no machine may be
rented), so E4 is replay only and cannot establish a real compute saving; interactive games and the large compute comparison (E3) are deferred.

## Three ways to improve, measured separately

1. **A better starting point:** prediction quality before any new label (zero-label score).
2. **Better experiments:** same initial predictor, same update code; does an experienced chooser collect more useful evidence?
3. **Better use of evidence:** exactly the same ordered observations; does an experienced update rule learn more from them?

Learned components are fitted on nested prefixes of the training families (k = 1, 4, 8, 16 and all), in three random orders of the families, plus
an untrained default (k = 0). Early and late versions are evaluated on identical fresh tasks; state is reset between evaluation tasks; nothing from
evaluation is ever fed back into training. All experience is counted, including the cost of training the chooser (branches, labels, CPU).

## E2a: logic circuits (primary)

**Sets** (`e2_data.py`, names and counts in `e2_sets.json`). A family is the leading alphabetic stem of a circuit name ("new" and version suffixes removed;
e.g. max128/max512/max1024, all C-series ISCAS circuits with c8, apla/newapla/newapla1). Whole families go to one set.

| set | circuits | families | outputs | use |
|---|---|---|---|---|
| training | 59 | 26 | 980 | every family that had a cycle-12 design circuit; choosers, update rules and all selections are fitted here |
| exploratory | 36 | 31 | 505 | families that had only cycle-12 test circuits; they informed earlier design, so results are exploratory |
| confirmation | 76 | 65 | 1,001 | families cycle 12 never used: MCNC, LGSynth91 two-level, IWLS93, LGSynth89 and EPFL archives (CTU benchmark mirror) |

**Task and access.** One output of one circuit. A query names an input vector and reveals that output's bit (1, 0, or "don't care" for two-level
tables; a "don't care" answer still costs one query). Each circuit has fixed **scoring vectors**, never queryable by any of its outputs: a random 25%
of all vectors (at least 16) for circuits of at most 16 inputs with full tables, 4,096 random vectors otherwise. The pool is every other vector.
Every method on a task starts from the **same 8 random observations** and draws candidates from the same pool with the same task seed. An output enters a
set only if its scoring vectors contain both classes; outputs with fewer than 8 scoring vectors in a class are **sparse** and reported separately.

**Budgets:** 8, 16, 32, 64, 128, 256, 512, 1,024, 2,048 queries. Every run goes to the last budget or until the pool is empty; no score on scoring
vectors ever affects a run. With one class (or none) observed, the prediction is the majority observed label, ties 0 (deterministic fallback).

**Primary measure:** area under the held-out balanced-error curve = mean over the nine budgets of balanced error on the scoring vectors (mean of
false-positive and false-negative rates); lower is better. Averaged over outputs within a family, then over families; 95% intervals from 10,000
bootstrap resamples of whole families; paired differences only. **Secondary:** queries until balanced error <= 0.05 and <= 0.01 (censored at 4,096)
and the share reaching each by every budget; raw accuracy, exact agreement on all scoring vectors, worst-class recall; sparse outputs separately.

**Components.**
- *Reference learner* (predictor and update code shared by every chooser): the inference method with the lowest primary area under random queries on
  the training families, among tree, DNF, junta, vote and fringe (definitions in `swm2/al/boolean.py`).
- *Choosers:* random; *diverse* (answer-independent: the candidate farthest in Hamming distance from all asked vectors, among c random candidates, c in
  {32, 512} chosen on the training families); *disagreement* (vote entropy of eight randomised trees over 512 random candidates); *disagreement+*
  (the same plus 512 one-input changes of asked vectors); *probe* (hand-designed junta search); *learned* (below).
- *Strongest fixed chooser with the same historical access:* the fixed chooser with the lowest primary area on the training families, with the reference learner.
- *Learned chooser:* on training families, states are reached by random, disagreement and probe; at each state 64 random and 64 one-input candidates are
  branched (the state is cloned, one answer revealed, the reference learner refitted) and the change in balanced error is measured on that circuit's
  scoring vectors, which on training circuits serve only as a training probe set. A ridge regressor on observable features (disagreement, committee
  mean, distances to asked vectors and to each class, one-input change, change of a known relevant input, budget, share positive, known relevant inputs)
  ranks candidates. Branches, labels and CPU are counted. Untrained default (k = 0): disagreement over the same candidates. One-step horizon only.
- *Update rules (use of identical evidence):* the combination of the five inference methods with weights fitted on k training families (k = 0:
  equal weights), replayed on identical sequences with the chooser disabled.
- *Neural baseline:* a one-hidden-layer network trained from scratch on the same labels, on the sequences of random and of the strongest fixed chooser.
- *Durable learning (training families only):* after each output, fork: keep the learned rule as a feature for the circuit's next outputs, keep the raw
  observations at matched memory (bits), or discard; score on the next four outputs.
- *Representation follow-up (exploratory set):* fixed features or features the learner invents (fringe) x strongest fixed chooser or learned chooser.

**Registered contrasts** (primary area, negative = better; exploratory and confirmation sets reported separately):

| id | contrast | prediction |
|---|---|---|
| S1 | disagreement − random, reference learner | better (−0.02 or more) |
| S2 | probe − random | better on circuits with few relevant inputs; overall about −0.02 |
| S3 | diverse − random | about 0 |
| **S4** | **learned chooser (all training families, mean of orders) − strongest fixed chooser** | **no claim** |
| **S5** | **learned chooser: area at k = all minus k = 1 and minus k = 0; order spread** | **no claim; flat** |
| X1 | learned update rule (k = all) − equal weights, identical sequences | small gain (about −0.01) |
| X2 | best fixed inference − tree, identical random sequences | gain |
| X3 | junta − tree on probe sequences minus the same on random sequences | below 0 |
| R1 | fringe − tree, identical sequences | about 0 |
| N1 | network − reference learner on identical sequences; network with active vs random queries | network worse; active helps it less |
| Z | zero-label balanced error of every variant | 0.5 for all (no input-dependent prior transfers across circuits) |
| D | durable learning: keep rule − discard; keep observations − discard; rule − observations | rule ≥ observations ≥ discard, small |

**Decision rule.** The learned chooser advances only if, on the confirmation families, it beats the strongest fixed chooser (interval below 0) **and**
improves with experience under the common predictor (k = all better than k = 1, interval below 0). If a win disappears under replay through the
reference learner, the analysis names what carried it. Wide intervals are reported as uncertainty, not as effects.

**Costs.** Queries per task; chooser CPU per decision; training cost (branches, labels, CPU); cold-start and cumulative cost over increasing numbers of
new tasks; break-even workload if any; the measured ratio of queries to reach balanced error <= 0.05 against the strongest fixed chooser and against
random, with interval, beside the 3x milestone.

## E4 (part): LCBench recorded runs

**Data.** LCBench full logs (35 datasets x the same 2,000 configurations, epochs 0 to 51 logged; fields and cumulative timing verified before design:
`time` is cumulative per configuration, the final values equal the epoch-51 entries). **Split** (seed 2026122501): 20 training datasets, 15 evaluation
datasets, whole datasets held out. **Second split:** configurations also split 1,000 / 1,000 (seed 2026122502); training uses only the first half,
evaluation episodes may start only the second.

**Access.** Actions: start a configuration (trains it to epoch 1), continue a started one to the next rung (1, 3, 9, 27, 51), stop. Observed: training
and validation accuracy, cross-entropy, loss, learning rate and gradient summaries up to the epoch reached. Test values and future epochs are hidden.
**Cost:** incremental recorded runtime. Budgets per dataset in units U = median full-run time of its 2,000 configurations: 0.25, 0.5, 1, 2, 4, 8, 16 U.
The selector's own CPU is measured and reported separately.

**Measure.** Selected model = the (configuration, epoch) with the best observed validation accuracy. **Primary:** mean over budgets of its hidden test
regret (best final test accuracy among the configurations available in that split, minus the selected model's test accuracy at its epoch), per dataset;
intervals by resampling datasets. Secondary: validation regret; reaching the top 1% by final validation accuracy.

**Methods.** Portfolio (configurations ordered by mean rank on the k training datasets, each trained fully); successive halving (random order, 81 per
bracket, keep a third per rung); portfolio with successive halving; **learned policy**: from the started configurations and the next portfolio
configuration, take the block with the highest predicted benefit per second, where benefit = rise of the best observed validation accuracy from that block;
the regressor is fitted on training datasets by branching every candidate block from states reached by the fixed methods. Feature sets: curves only;
curves + gradient summaries; curves + gradient summaries shuffled across configurations (control); masked (control). For held-out configurations the
portfolio order comes from a ridge model of hyperparameters fitted on the training half.

| id | contrast | prediction |
|---|---|---|
| L1 | portfolio − successive halving; portfolio with halving − halving | both better |
| **L2** | **learned policy (curves, k = all) − strongest fixed method selected on training datasets** | **better, small** |
| L3 | gradients − curves; shuffled − curves; masked − curves | about 0; controls about 0 |
| L4 | learned policy at k = all minus k = 1 and k = 0; order spread | improves to k = 4, then flat |
| L5 | L2 and L4 on held-out configurations | gain shrinks |

Replay only supports decisions inside the logs. A win here is not a validated compute saving; it would need fresh training runs, which are unavailable here.

## E0: Metamath, one-day feasibility diagnostic

Propositional-calculus theorems of set.mm (only wff variables), file order. Targets: up to 200 theorems after the first 300 (seeded). Axioms and definitions
are available to every arm; the fixed searcher (depth-limited backward chaining with unification) also gets **neither**, **R** (the 4 earlier theorems
just before the target), **E** (32 random earlier theorems from before the target's section, excluding R) or **both**. The target's proof and dependency list
are never used, except in a labelled **positive control** that gives exactly the theorems its proof cites. Node budgets 10^3, 10^4, 10^5. Recorded: solved
fraction, nodes, failures, and the interaction [solved(E+R) − solved(E)] − [solved(R) − solved(none)] with intervals over sections. A negative result
shelves this proof-search setup only; the active-learning experiment continues.

## Reporting

Paired per-family (per-dataset) results with 95% intervals; seed and order sensitivity; acquisition curves; cost breakdown; reproducible commands;
a recommendation on which mechanism merits another run. Every registered contrast is reported whichever way it comes out; anything else is labelled exploratory.

## Amendments

Selections from the training data, recorded before any evaluation run:

- **E4, 2026-12-25:** strongest fixed method on the 20 training datasets (leave-one-dataset-out portfolios, 5 repetitions): **portfolio with successive
  halving**, test-regret area 3.89 points [2.38, 5.63], against portfolio 4.20 [2.05, 7.06] and successive halving 5.74 [3.26, 8.85] (`e4_selection.json`).
  Learned policies fitted for both splits, four feature sets, k = 1, 4, 8, 16 (three orders) and 20 (`e4_policies.json`).
- **E2a, 2026-12-25:** on the 26 training families (all 980 outputs, family-averaged primary area). Reference learner: **fringe**, 0.214 [0.177, 0.253],
  against tree 0.221 [0.182, 0.260], junta 0.240 [0.201, 0.279], vote 0.261 [0.224, 0.299], DNF 0.265 [0.227, 0.302] (random queries). Diverse chooser: **c = 32**.
  Strongest fixed chooser: **disagreement**, 0.203 [0.166, 0.242], against probe 0.207 [0.171, 0.244], disagreement+ 0.208 [0.173, 0.246],
  diverse 0.210 [0.174, 0.248] and random 0.214 [0.177, 0.253] (`e2_selection.json`). The learned chooser is trained from one state per training output
  (the protocol fixes 128 branches per state, not the number of states; fringe refits are slow).
- **Implementation notes, no change of design:** E4 reveals every epoch as it completes (the selected model may be at any epoch reached); before
  any epoch has completed, the selected model is the first configuration started, untrained. The policy's candidate features are computed in batch
  (identical values, checked). E2 caches each multi-level circuit's labels on its scoring vectors (identical values, checked).
- **Crash fix during evaluation, 2026-12-26, no change of design:** the replay that scores learned update rules stacked every replayed learner,
  including the neural baseline, against weights fitted over the five inference methods, and stopped with a shape error before writing any of those
  rows. The combination now uses exactly the five inference methods it was fitted on (regression test added); every other replay row and every
  chooser sequence is unaffected. The exploratory replays of these rows were rerun after the fix; confirmation reached them only after it.
- **Second crash fix during evaluation, 2026-12-26, no change of design:** the confirmation set has three 4-input circuits (dekoder, newcwp, wim;
  18 outputs, 7 non-sparse), each the only circuit of its family. By the registered rule (25% of all vectors, at least 16) all 16 of their vectors
  are scoring vectors, so the pool is empty and every run stops at once, as registered ("until the pool is empty"). Saving an empty sequence
  crashed and stopped the confirmation queue before any confirmation result was read; the partial report it wrote is overwritten (only its last few lines appeared in a log tail; none of it was used). Fixed
  (regression tests added); these outputs count as registered: every chooser asks nothing and every learner gives the fallback at every budget,
  so they add exactly zero to every paired contrast and pull family averages toward zero. The report therefore also gives every contrast without
  them, labeled as a sensitivity check that was not registered; the decision rule uses the registered contrasts. The exploratory and training
  sets have no such circuit (their reports are byte-identical after the change).
