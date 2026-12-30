# Better forecasts did not make a complete graph

**D09 remains held.** The recurrent editor learned a useful ranking
relative to scrambled practice returns. Its top joint choice did
not outperform the initial program in exact goal accuracy. There
was no consistent improvement from 100 to 1,000 practice episodes.
We cannot credit the observed forecast error reduction to recognition
of cases that require two edits together. Keep the conventional
incumbents from the [retired pilot](decision.md).

[Practice](practice.md) · [Evaluation](evaluate.md) · [All contrasts](progress.json)
· [Upper bound](frontier.json) · [Independent reader](review/pair_review.py)

## One proposal, then eight offers

Practice devices changed two to five incoming bindings and used at
most one delayed link. Each of four histories contained 1,000
independent practice devices. Each held episode changed eight zones
and either zero or three delayed links. All 192 were included, 105
immediate and 87 delayed, 83 clean meters and 109 noisy.

After eight calibration tapes, each method ranks the same 448 pairs
of edits. The first column gives improvement in mean squared meter
error on 16 **later** tapes, normalized within episode by the starting
error with a floor of one, as a percent. Negative values are worse.
The second column allows the best paid fit of the first eight offers
or retaining the graph used to open that decision. Ties keep this
graph, which may already contain one or two steepest edits. The
exhaustive route can try all 448 in both columns. Last two columns
measure exact final readings on 32 independent clean 16-frame commands
per device. D01 graph selection precedes release of the later readings.

| Method | First gain % | Search gain % | First exact % | Search exact % |
|---|---:|---:|---:|---:|
| No practice |−15.86|−3.01|4.41|4.31|
| Rotated feedback, 1,000 |−26.26|1.13|3.89|4.49|
| Trained, 100 |6.02|5.57|4.82|4.49|
| Trained, 1,000 |5.35|6.96|4.54|4.48|
| Interaction muted, 1,000 |0.44|4.54|4.75|4.22|
| Linear superposition |1.98|2.12|4.02|3.94|
| Random |−23.43|−1.94|4.23|4.65|
| Exhaustive current fit |2.00|2.22|3.97|3.99|

The 1,000-episode policy improves first-choice gain over its rotated
control in each of four histories. It improves over additive and
superposition controls in three of four. The 100-episode first choice
and prediction MSE are better on average. The 1,000-episode top-eight
search recovers more normalized utility. The best available future
gain among those eight offers with retention allowed averages 24.33%,
versus 24.88% for superposition. The question of interaction discovery
has a concrete diagnostic. In 136 cases a joint change helps when
neither edit does alone. The trained first choice captures five, linear
superposition five, rotated feedback eight. There is no evidence of
a reliable selective advantage on this subset. The four histories
support descriptive checks, with no precise population inference.

## The decisive gap

The initial graph predicted 285 of 6,144 terminal values correctly.
The trained first choice got 279 and the tempered fit got 5,749.
The clean join got all 2,656 on its 83 eligible cases. The physical
solvers received the same eight tapes but did substantially different
work and used knowledge of the legal graph class. Tempering exhausted
its search with no compatible fit on 12 of the 192 devices.

An after-the-fact evaluator tried **all 86,016** pair applications
against the fresh goals. Even selecting by the true number of hits
could get only 1,036 correct (16.86%), with no perfect full trajectory.
Perfect selection on the later measured error alone gives only 312.
In 186 of 192 cases the opening graph differs from the generator in
all eight rows, and in six it differs in seven. No candidate can
restore the actual topology by changing two. The empirical frontier
also excludes good substitute graphs within these slates. Expanding
one list or tuning a value penalty does not solve this. Pursue
successive construction with observable partial progress on a separate
unsaturated ordinal problem. Preserve all three conventional solvers.

## Costs, failures and replication

Practice used 96,000 paid tapes, 590,675,968 simulated frames and
57.87 CPU seconds. Each 100-episode sample is the prefix of the longer
sample. True and rotated training used 4,400 total updates and 412.81
CPU seconds. A clean-score integer array could not accept an infinite
mask on the first practice launch. It failed before the first shard.
The corrected path casts to float before masking and has a regression
test. A separate stop at 100 and restart to 1,000 preserved all five
prefix hashes. Held data used 4,608 paid tapes, 375.12 CPU seconds
including the analyst controls, 173.00 s in statistical fitting and
3.01 s across the ranking calls. Evaluation charged 1,291,776 D01
steps for 2,523 distinct executions within episodes. The retrospective
frontier used 44,138,496 more simulated frames. No efficiency claim.

The independent reader recomputed four-branch targets, utility, all
deployment scores and all 36 paired contrasts. Using local checkpoints
it also verified practice hashes and score arrays. It shares authorship
of the statistical comparator. That optimizer was not independently
rerun. Exact arithmetic changes three marginal-only ties and no
superposition choices. No external approval or advancement.

From evidence, with one numerical thread and PyTorch 2.15.0 CPU run

```sh
set -e -o pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c thermal/progress.sha256
python -m unittest thermal.test_pair
python -m thermal.frontier | cmp - thermal/frontier.json
python -m thermal.progress | cmp - thermal/progress.json
python thermal/review/pair_review.py | cmp - thermal/review/pair_review.json
```

To regenerate the models and local checks, use the same environment
in a separate copy without saved checkpoints. The following does not
write the frozen archives. Fresh timings and memory readings vary.

```sh
for h in 0 1 2 3
do
    python -m thermal.practice "$h"
    python -m thermal.fit "$h"
    python -m thermal.evaluate "$h"
done
python thermal/review/pair_review.py --cache thermal/.cache
```

Call `python -m thermal.evaluate archive` only in a copy without the
original progress archives to pack new runs. Local model and optimizer
files are excluded from publication.
