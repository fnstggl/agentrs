# A matched human comparison exposes a weak test of algorithm discovery

[Protocol and winners frozen before grading](https://github.com/fnstggl/agentrs/blob/acd97ec38fbbe9df2a0a3d3c8b0db67a5dcb179e/evidence/field_plan.md) · [Input correction before the first human score](https://github.com/fnstggl/agentrs/blob/cffd2274247452ca4e07434a19aea1dc508f05f8/evidence/field_amend.md) · [Results and paired intervals](field_summary.json) · [Second calculation](field_check.json) · [Decision analysis](field_limits.json)

**The programs trained on compression beat the average participant on this particular decision. They failed the stronger transfer test.** A cheap rule that takes the better observed average scored higher. Keep this task as a calibration check. Do not spend further rounds trying to optimize it.

## What ran

Five training runs each made 4,096 jobs. Two compression procedures were drawn for a job, with both applied to each of ten generated blocks. The choices included zlib with different input transformations, run length coding and bzip2. Payoff is percentage of bytes saved, floored at zero. The five programs evolved on compression were frozen. They were tested on held-out compression jobs, hit rates of cache algorithms on generated requests, and a human decision task. The treatment is one program at a time, averaged over all five training runs. No ensemble vote, target selection or human demonstrations. The tests use the same abstract decision structure and score scale. This is a limited form of transfer.

The [belief model](field_belief.py) uses earlier forced readings to refit a discrete joint distribution of payoff means for the two options. Grid cells link a payoff for one action to a payoff for the other. The prior is symmetric under action exchange. Starting from uniform, fit the mass of each edge by repeated posterior averaging, prune and mix in 2% uniform probability. A fresh refit uses no previous fitted weights. The fast update after each observation is equivalent to weighting each edge by the Gaussian likelihood of the observed action. No human free choices or latent means enter these updates. This model family, the symmetry and the observations to retain are supplied.

[Search](field_train.py) generates and compiles arithmetic graphs over eleven features of those beliefs, observations and remaining horizon. Every candidate acts on histories induced by its own earlier choices in a cached binary tree. Selection rewards realized savings over six steps, including the cost of experimenting. There is no reward for predicting a hidden label or matching a teacher. Changing the graph changes what the agent executes. Some discovered graphs entirely ignore the horizon. This is bounded program search by a fixed outer algorithm. It does not show an agent improving its own search procedure. This experiment changes the representation and action interface from the previous circuit experiments. It does not run the R53 circuit code in a slot-machine environment.

## Matched historical human decisions

[Wilson et al., 2014](https://doi.org/10.1037/a0038199) · [Public records used for evaluation](https://github.com/snamazova/centaur_evaluation/tree/d788dace10db5ab2005339a6b488b884af9443c0/horizon/data/in) · [Corrected loader](field_match.py)

A person saw four rewards from instructed plays, then could choose one of two machines. Each agent saw exactly those four actions, outcomes and the one-choice horizon. The score is how often the chosen machine had the higher underlying mean. Regret is the difference between that mean and the chosen mean in reward points. The labels are known to the evaluator. There were 31 participants × 160 one-choice games. The paper excluded one participant. We included all 31 as specified before scoring. Participants had different experience, incentives and computational resources from these programs. In particular, the agent had prior software practice and discarded previous games' free outcomes. The study matches the current evidence, not lifetime learning cost.

| Decision procedure | Correct | Regret |
|---|---:|---:|
| People | 78.17% | 2.262 |
| Compression-trained program, averaged across runs | 87.25% | .894 |
| Same program, uniform prior with fitted noise | 87.77% | .820 |
| Higher sample mean | 88.29% | .760 |
| Learned joint prior, numerical planner | 88.43% | .756 |
| Privileged planner given the design distribution | 88.53% | .739 |

With one decision left the numerical planner reduces to choosing the higher posterior mean. The privileged comparison knows the mean pairs, using a continuous Gaussian approximation to rounded observations. It is not a bound on realized performance. In this task a more informative prior barely changes the choice.

The trained program's gain over people was 9.08 percentage points [5.81, 12.67] with participants and training seeds resampled independently, or 8.52 [5.51, 11.75] weighting 28 distinct schedules equally. Dropping any one participant gave 8.07 to 9.45 points. The program minus sample mean difference was −1.04 points [−2.70, +.01]. The program incurred .134 [.007, .344] extra regret. Adding the joint prior to the numerical planner improved accuracy by .14 points [−.14, .42] vs sample mean. These are paired 95% bootstrap intervals, with no multiple-test adjustment. Human comparisons use participant averages, never 4,960 independent people.

The first version of the loader failed an assertion before scoring. The simulation table repeats one forced schedule across 31 slots. The original choice records have 28 distinct schedules. I verified all 74,400 chosen outcomes, actions, means and game lengths against the original pilot file instead. A [separate implementation](field_verify.py) recomputed the short-game prior, features, programs, human and baseline scores from the original data, matching every participant's accuracy and regret within 1e-12. This is an internal verification, not replication by a different laboratory.

The corresponding first decision when six choices remained gave 87.56% live and 68.95% human. A lower initial success rate may reflect willingness to explore, so this is not evidence of better six-step performance. No matched human returns are claimed after the first choice. With new simulated feedback for both options, six-step average regret was .673 live, .576 sample mean, .558 joint planner, .544 factorized planner, 1.707 trained blind and 2.045 when subsequent replies came from another game. The live program clearly uses replies. It failed to beat ordinary inference.

## Why this result was possible

[Exploratory analysis](field_limits.py) used the published symmetric mean pairs and noise. With two readings apiece and common Gaussian variance, compare a higher mean h and a lower mean l assigned either way. The log likelihood ratio in favor of the first assignment is

    2 (h − l) (average_1 − average_2) / variance

Every pair votes in the direction of the higher sample mean. Mixing over pairs cannot reverse that decision under this model. All 2,480 equal-count cases satisfied the ordering up to ties. The unbalanced cases allow the prior to change some decisions. Averaged over the observed prefixes the estimated reward advantage still available over the sample mean was .0145 points per choice. This approximation ignores rounding, clipping and cross-game counterbalancing. It is conditional on the stated prior.

The live program departs from the sample mean on 3.47% of decisions. It corrects 1.21% and spoils 2.25% of all decisions. Even where the means differed by only 4 or 8, accuracy was 73.88% live, 74.70% by averaging and 66.33% human. The sample rule also explains the result with less current evidence.

| Outcomes retained from this game | Live | Sample mean |
|---|---:|---:|
| First observation of each action | 82.80% | 84.40% |
| Those two and earliest remaining observation | 85.10% | 86.61% |
| All four | 87.25% | 88.29% |

Masking is post hoc. It retains the full history of earlier games and selects readings by instructed action. People were not evaluated with two or three readings. It cannot establish a twofold sample-efficiency advantage.

## Software transfer and costs

Each row covers 16 streams of 320 fresh jobs, four forced observations and six linked free choices per job. The agent sees only the outcome of its selection. Payoff units differ between rows. Higher is better.

| Workload | Live | Trained blind | Crossed | Sample mean | Joint planner | Flat planner |
|---|---:|---:|---:|---:|---:|---:|
| Compression, percent saved | 10.548 | 10.449 | 10.268 | 10.536 | 10.536 | 10.486 |
| Cache, hit percent | 72.802 | 72.765 | 72.709 | 72.858 | 72.866 | 72.880 |

The live gain against trained blind was .100 [.060, .140] for compression but .037 [−.012, .092] on caching. Against crossed it was .281 [.228, .336] and .093 [.050, .135]. Against averaging it was .012 [−.010, .037] and −.056 [−.121, −.0003]. Losing real replies hurts, but that also happens to an ordinary estimator. Removing the remaining-time input changed average performance by less than .004 in each domain. A strong learned exploration advantage failed.

The source corpus took 409,600 compression calls, including unchosen alternatives. Five runs evaluated 2,956 live graphs on 8,370,176 trajectories, including rejected candidates and development selection. The blind and short controls used another 8,418,048 and 420,608 trajectory evaluations. They reused the same outcomes. This is simulated policy evaluation using real program measurements. The count of candidate evaluations varies after duplicate elimination. The exact branching cache grants search more information than an online learner gets in one life. Training used six free decisions exclusively. At a one-choice horizon the frozen graph therefore operates at the end of its training horizon with fewer observations than usual. No equal all-in compute or transferable invention claim is supported.

## Reproduction

Use Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0. Training depends on local compression implementations (zlib runtime 1.4). The frozen graph files suffice for evaluation. Use the four unmodified input CSV files from the linked repository at the pinned revision in a separate directory. Keep raw data and field_human.jsonl local. No private or sealed worker inputs.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
# Optional retraining in a scratch copy, preserving the frozen winners
for i in 5111 5112 5113 5114 5115; do
  python field_world.py compress 4096 "$i"
  python field_train.py "$i" > "candidate_$i.json"
done
python field_test.py compress 16 > repeated_compress.jsonl
python field_test.py cache 16 > repeated_cache.jsonl
python field_match.py "$CSV_DIR" > field_human.jsonl
python field_grade.py > repeated_summary.json
python field_verify.py "$CSV_DIR" > repeated_check.json
python field_limits.py "$CSV_DIR" > repeated_limits.json
```

The aggregate reader uses the committed software streams. Compare reruns directly with field_compress.jsonl and field_cache.jsonl. In field_summary.json, contrasts are gains for the named procedure followed by lower and upper paired bounds and minimum and maximum across the training seeds. The human section keeps schedule and participant estimates separate. In that section all columns after the first free choice are simulations without a human comparator.
