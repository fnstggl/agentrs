# Preregistration: where does learning efficiency come from?

Written on 2026-12-25 before any code for these experiments existed and before any result on a test split.
CPU only, no additional spending (no API calls). The attached brief did not arrive; this follows the written instructions:
E2 (choosing experiments) is the primary direction, plus a limited E0 and part of E4 on LCBench's recorded training runs.

## The question and the four sources

The central objective is a fundamentally more efficient learning algorithm. Every gain is attributed to exactly one of four sources,
each measured with the other three held fixed:

| source | what changes | what is held fixed |
|---|---|---|
| **K, existing knowledge** | what the learner brings from earlier tasks (stored functions, rankings, priors) | how it chooses experiments and how it infers |
| **S, experiment selection** | which observations it asks for | knowledge and inference |
| **X, extraction from identical evidence** | what it infers from exactly the same observations | the observations themselves (replayed) |
| **R, autonomous representation discovery** | new features or descriptors the learner builds itself | observations, knowledge, selection |

Each of K, S, X and R has fixed versions (no experience) and learned versions (fitted on earlier tasks). A source counts as *learned* only if its learned
version beats the strongest fixed version of the same source on unfamiliar tasks.

**Primary metric everywhere: the cost of acquiring a genuinely unfamiliar capability, as a function of previous experience.** Cost is counted in the
domain's own currency: queries (E2a), training epochs (E4), prover steps (E0). Unfamiliar means a circuit, dataset or theorem that no
learned component was fitted on. The compounding contrast of cycles 9 to 12 is kept as a diagnostic only. A negative perfect-memory result in E0
does not end the direction.

Statistics: paired bootstrap over the unit of independence (circuit, dataset, section), 10,000 resamples, 95% percentile intervals. A contrast is
claimed only if its interval excludes zero. Censored costs (criterion not reached) are set one doubling above the largest budget.

## E2a (primary): choosing experiments on logic circuits

**Tasks.** Outputs of the Espresso (two-level) and LGSynth91 (multi-level) circuits of cycle 12, same design and test splits: design 14 + 18 circuits,
test 28 + 37 circuits (at most 24 neighbouring outputs per multi-level circuit, as before). The test circuits were used in cycle 12 for passive
learning; their active-query results are new, but they are not untouched circuits. That is a limit of this test.

**Environment.** The learner may ask for the output at any input vector it chooses (a membership query). Espresso circuits answer from their table and
say "don't care" where the table has no value (the query still counts). Multi-level circuits are simulated from their netlist. The learner never sees the
table, the netlist or which inputs an output depends on.

**Measured.** After 8, 16, 32, ..., 2,048 queries, the learner's current hypothesis is scored by balanced accuracy on all cared-for vectors (circuits with
at most 14 inputs) or on 4,096 fixed random vectors (more inputs). **Primary cost Q99: the number of queries at which balanced accuracy first reaches
0.99**; censored at 4,096. Secondary: exact identification; balanced accuracy at each budget.

**Components.**
- Selection S: *random*; *committee* (query where randomised consistent hypotheses disagree most); *probe* (find the inputs an output depends on by
  binary search between two vectors with different outputs, then query all combinations of those inputs: the classic junta algorithm, hand-designed);
  *learned* (a scorer of candidate queries fitted on k design circuits to predict how much a query reduces error; candidates include random vectors
  and one-bit changes of vectors already asked, so it can discover probing by itself).
- Inference X: *tree* (consistent decision tree); *DNF* (greedy sum of products, Occam); *junta* (inputs shown relevant by one-bit pairs, then lookup);
  *vote* (majority of a committee); *learned combination* fitted on k design circuits.
- Knowledge K: earlier outputs of the same circuit, as the learner's own hypotheses, offered as features (related knowledge); control: hypotheses
  of another circuit's outputs moved to these inputs.
- Representation R: features the learner constructs from its own trees (conjunctions and exclusive-ors of the last two tests on each path, iterated,
  after FRINGE) against none, on identical evidence.

**Registered comparisons and predictions** (log2 Q99, negative = cheaper; Espresso and multi-level reported separately and pooled):

| id | contrast | prediction |
|---|---|---|
| S1 | committee − random, same inference | −0.8 doublings Espresso, −0.4 multi-level |
| S2 | probe − random, same inference | −1.5 Espresso, −1.0 multi-level |
| X1 | best fixed inference − tree, on identical random evidence | −0.5 Espresso (DNF), about 0 multi-level |
| X2 | junta − tree on probe evidence, minus the same on random evidence | at least −0.5 (inference and selection interact) |
| R1 | constructed features − none, identical evidence | −0.3 multi-level, about 0 Espresso |
| K1 | related outputs as features − none; and − the other-circuit control | −0.3 Espresso, control about 0 |
| S3 | learned selection (all design circuits) − best fixed selection | no claim (within ±0.3) |
| S4 | does learned selection discover probing? share of chosen queries that are one-bit changes, k = 2, 8, all | rises with k |
| **P1** | **Q99 on test circuits against k = 0, 2, 8, 32 design circuits for the learner whose S and X are fitted on experience; against the strongest fixed S × X** | **no claim: flat in k, not better than the strongest fixed learner** |
| D1 | diagnostic compounding: [Q(E, R) − Q(E)] − [Q(R) − Q(0)], E = learned components, R = related outputs | about 0 |

## E4 (part): learning to train networks from LCBench's recorded runs

**Data.** LCBench (Zimmer et al. 2021): 35 OpenML datasets, 2,000 MLP configurations each, trained for 50 epochs with every epoch logged: accuracy,
losses, learning rate, and global and per-layer gradient statistics. Running an experiment = reading a recorded run, so the experiments cost no compute,
and the cost charged to the learner is the epochs it would have trained. Raw data stays outside the repository.

**Split.** 35 datasets permuted with seed 20261225: 12 design (all development), 23 test. For a test dataset, experience = recorded runs of k other datasets
(k = 0, 1, 4, 16, 34), drawn from all other datasets; nothing is ever fitted on the test dataset itself.

**Task.** Find a configuration whose final (epoch-50) validation accuracy ranks in the top 1% of the 2,000 for that dataset. **Primary cost: epochs trained
until the learner's named choice first meets this**, checked at 25, 50, 100, ..., 3,200 epochs, censored at 6,400. Secondary: regret in accuracy points; the
choice's test accuracy. 10 random repetitions per dataset and method.

**Components.**
- Selection S: random search with full training; successive halving (rungs 1, 3, 9, 27, 50 epochs); a surrogate model over the seven hyperparameters (full training);
  surrogate plus successive halving.
- Knowledge K: configurations ordered by their mean rank on the k prior datasets (portfolio); control: the same with configuration identities shuffled in
  the prior data.
- Extraction X, identical evidence: the same configurations observed to the same epoch; predict final accuracy by last value, by curve extrapolation, by
  a model fitted on prior datasets from the curves, the same plus gradient statistics, the same plus hyperparameters.
- Representation R: which prior datasets to trust: all equally; by similarity of OpenML meta-features (given by people); by similarity of the dataset's
  responses to 8 probe configurations trained 3 epochs (a descriptor the learner builds itself; its 24 epochs are charged).

**Registered comparisons and predictions** (log2 epochs to criterion):

| id | contrast | prediction |
|---|---|---|
| K1 | portfolio (k = 34) − random search; shuffled-identity control − random search | at least −2 doublings; control about 0 |
| K2 | portfolio cost against k = 1, 4, 16, 34 | falls to k = 4, then flat |
| S1 | successive halving − random search; surrogate − random search; both | −1, −0.5, −1.2 |
| X1 | Spearman with final accuracy at epochs 1, 3, 9 on identical observed configurations: fitted curve model − last value | +0.05 at epoch 1 |
| X2 | adding gradient statistics to the fitted curve model | no claim (at most +0.02) |
| R1 | response descriptor − uniform weighting; meta-features − uniform | −0.2 and about 0 |
| **P1** | **cost against k for the learner with K, X and R fitted on experience, against the strongest fixed method (no experience)** | **beats it by at least 1 doubling at k = 34; the gain grows from k = 1 to 4 and is flat from 16 to 34** |

## E0 (limited diagnostic): a perfect memory on formal mathematics

**Data.** The propositional-calculus part of Metamath's set.mm (public domain). The first 300 theorems in file order are design; the screen uses later
theorems of the same part.

**Fixed prover.** Depth-limited backward search with unification over the axioms, definitions, the theorem's own hypotheses and whatever is in memory;
fixed node budget, set on design theorems.

**Screen.** For each query theorem: R = 4 earlier theorems of its own section, E = 32 earlier theorems of other sections. Perfect memory (a): every
met theorem's statement is usable; (b), on a subset: only met theorems the prover can itself prove from the others met (as in cycle 12).

| id | contrast | prediction |
|---|---|---|
| M1 | perfect-memory T(E) − T(0) on proved share | above zero (about +10 points); at least 10% of queries need both R and E |
| M2 | prover steps to prove a theorem against the number of earlier theorems in memory (0, 8, 32, 128) | falls steeply |

## Rules

- All implementation choices (committee size, budgets, regularisation, prover depth) are fixed on design data and recorded below as amendments before any test run.
- Every registered contrast is reported, whichever way it comes out. Exploratory analyses are labelled as such.
- Generated code runs only in this sandbox. No raw benchmark data, tables, netlists, proofs or learning curves are committed; only aggregates.

## Amendments

(none yet)
