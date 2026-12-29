# Learning how to update a belief about a program

**The learned rule gave a better first estimate. It failed the locked test for replacing the original investigator.** It passed against the fixed long-tailed alternative. Once the learner started choosing and observing new evidence, its mean error was almost identical to the original. Extra experience helped on shorter tasks. That positive result is more limited than the ability to keep learning faster.

| 80 fresh problems, lower MSE is better | 8 | 9 | 10 | 11 | 12 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Original | .18382 | .11854 | .09388 | .08725 | .05634 | .10796 |
| Fixed long tail | .19691 | .12266 | .09629 | .08553 | .05781 | .11184 |
| Learned | .15105 | .13233 | .09580 | .08272 | .04653 | .10169 |
| Learned on original purchases | .15105 | .11716 | .08989 | .08558 | .05453 | .09964 |

The primary learned gain was .00628 [−.00597, .01662] versus original and .01015 [.00135, .01906] versus the fixed alternative. Both were required. At eight observations the gain over original was .03277 [.01288, .05628], about 17.8%. The gain at twelve was .00980 [−.00233, .02335]. The corresponding change in the advantage was −.02296 [−.05001, .00145]. Averaging only the four prefixes after purchases, a [secondary calculation](credit_post.py) gives an advantage of −.00035 [−.01270, .00953]. [Post-purchase results](post_results.json).

The learned rule changed the purchase sequence in 44 of 80 cases. Switching the updater while keeping the old purchases gave .00832 [.00347, .01353] across all five sizes. Changing the purchases as well gave −.00205 [−.01111, .00510]. This ordered comparison assigns any interaction to the second change. It measures the effect of the realized purchase paths, not an intrinsic ranking of questions independent of the downstream solver. Even the same-purchase advantage falls to .00221 [−.00052, .00518] when the first estimate is excluded.

The learned solver improved from eight to twelve by .10452 [.08185, .12746]. Keeping the eight-label programs and refitting their output heads on all twelve gave .15006. Allowing revision on the same data improved by .10353 [.08552, .12130]. The original solver improved by .12248 over its own frozen collection. The revisions change wiring, orientation, internal gates and mixture composition together. There is evidence that revision matters and no clean attribution to architecture alone. At the descriptive .1 threshold, learned versus original reached it immediately on 44 versus 35 problems. Seven versus nine never reached it, and 11 versus 13 ended above it. The learned rule had one increase greater than .1 from nine to twelve. Original had none.

## What changed in the learner

The [search](../swm/src/swm2/v3gpu/refine.py) fits an affine scale and offset on each proposed executable program. Write its penalized squared error as L, the best candidate's error as m and the supplied temperature as T = max(.005, 1.6m/(n−2)). Each program has a log prior from the learned history of connections and the supplied distribution of gate edits. The old method subtracts L/T from this log prior. One contradiction can almost eliminate a candidate. A cheap alternative instead subtracts 2 log(1 + (L−m)/T). It is less decisive when the difference is large.

I replaced that subtraction with a [learned score](../swm/src/swm2/v3gpu/credit.py). The learner uses 15 quantities, including the pattern of residuals, errors predicted on removing each observation, leverage, the slope and offset needed to explain the data, and the range of predictions on inputs the learner could investigate. A linear combination adjusts each log prior. A softmax turns the result into weights over the surviving programs. This is a restricted learned update within a supplied search algorithm.

The [training objective](credit_train.py) is mean squared prediction error of the weighted mixture on future observations plus .00007 times the squared norm of the coefficients. For each training case, differentiating this objective teaches the rule to favor programs whose prediction errors correct the mixture's errors. No true wiring is an input. The starting coefficients implement the fixed long-tailed rule. The fitted coefficients are frozen after 100 steps. This is one training, so the intervals do not describe uncertainty across trainings.

Each of 128 past four-input problems supplies 8, 10 and 12 observation contexts, the same 18 unlabeled candidate inputs and the same 18 future outcomes. Those contexts are correlated. The rule never trains on the five-input recipient scores. Earlier experiments on this generator informed the design. All the synthetic cases share a supplied family of smooth and switching operations and noisy affine readouts. The test asks about transfer to longer programs within that family.

## The live test

[Locked comparison](https://github.com/fnstggl/agentrs/blob/ed9a93c53fc399e2ffcc202f7a96cd0ac6444aac/evidence/credit_plan.md) · [Runner](credit_trial.py) · [Reader](audit_credit.py) · [Results](credit_results.json) · [Raw 0](credit_panel_0.jsonl) · [1](credit_panel_1.jsonl) · [2](credit_panel_2.jsonl) · [3](credit_panel_3.jsonl) · [4](credit_panel_4.jsonl)

Each new history has two related five-input tasks, one twin with a changed internal operation or argument order, and a branched computation. A separate practice stream of eight four-input problems teaches the motif prior for that history. Both baseline policies have the same access to this prior, the same operation bank and gate direction, and the same programming language. The learned evidence rule additionally embodies earlier training.

At eight rows the solver considers 107,520 signed trees, allocates 48 additional gate proposals to each of 512 trees, and keeps 32 signed structures. It tries 125 gate adjustments on each survivor. At each purchase it uses the new weights to compute the variance of each offer's predicted outcome, multiplies by a supplied input leverage score and buys the maximizer. Before the reply it records a representative program's forecast and the mixture mean. After the reply it refits and reweights. At twelve observations a second search can retain the previous representative if the new shortlist omits it. Only this retention and the evidence change the search here. The coarse screen itself is held fixed.

At every prefix the solver exports eight executable programs by probability quantiles, including possible repeats. The [shared deployment path](../swm/src/swm2/v3gpu/episode.py) receives these programs, a fresh host with the paid rows, and 96 new inputs. It fits all eight readouts anew and averages their predictions. Grading starts only after the final decision of every arm on that recipient. A separate arm forces the learned rule to follow the original purchase order. It isolates the effect of changing the update with data held fixed, including its effect on retention.

All gains are comparison error minus tested error. Intervals resample 20 histories with their four recipients together, 10,000 times with seed 6571. Secondary comparisons are descriptive. All values are MSE, lower is better.

## What went wrong after the first purchase?

[Crossed replay](credit_fork.py) · [Measurements](fork_credit.json) · [Other controls](credit_controls.py) · [Control rows](credit_controls.jsonl) · [Estimates](control_results.json)

The rules chose different first measurements in 20 problems. I selected the four largest gains and four largest harms from changing the question under the learned updater, then crossed the first question and updater. I replayed the true answer, froze the earlier programs and refitted only their readouts, let the original shortlist compete again, or discarded it and rebuilt the shortlist from nine observations. The last intervention uses extra search. Selection on the outcome makes these case studies.

On history 7, recipient 3, the learned rule's offer 30 produced 1.422 against a mixture forecast of .174. Even the frozen programs got worse after an affine refit (.350 to .541). Reweighting candidates made error 1.040. Rebuilding gave .793. With original offer 27, the same updater got .208, and rebuilding gave .312. The original updater also failed on offer 30 (1.310 versus .105 on 27). More search on that bad prefix recovered only part of the loss. By twelve answers the live learned run reached .042 versus .093 with original purchases. A test of the value of asking has to declare its horizon.

On history 16, recipient 1, the chosen offer 24 was predicted closely (.645 versus .655). It yielded .451 error. Offer 40 disproved a prediction of −.351 with an answer of .939 and yielded .118 error. Both large surprise and almost no surprise can be followed by poor outcomes. The acquisition score uses disagreement and leverage, and the training loss rewards inference given randomly ordered observations. Neither optimizes the consequences of choosing an observation on this search and export process. A useful falsifier is to train on measured downstream effects of candidate questions and test against the existing product rule with this updater fixed.

A 465-configuration conventional kernel mixture had .32142 error at twelve on the learned purchases, .32166 on original purchases, .31279 on passive rows, and .21995 on 32 passive rows. These kernels lack the operation banks, grammar and structural experience. The trials match current labels at twelve, with no all-in comparison. They give little evidence that the learned inquiries help a different solver.

The learned collection contained the host's literal target tree at twelve on 74 of 80 problems, versus 75 for original. A tree match ignores signs and fitted gates. On identical purchases the learned updater changed the ordered list of exported trees in 12 cases, including possible changes of multiplicity or order. For the live learned arm, searching again over all four sign configurations and 125 gate edits of every exported wiring and picking the single best **by its test error** gave .01963. The same diagnostic for original gave .02212. These privileged numbers measure available approximations, not deployable performance. They indicate scope for improving parameter selection even when wiring is correct.

## What extra experience bought on shorter problems

[Four-input comparison](credit_short.py) · [Rows](credit_short.jsonl) · [Results](short_results.json) · [Practice variation](credit_dose.py) · [Per-history data](credit_doses.json) · [Estimates](dose_results.json)

This was an exploratory test of the scoring rule on the 160 four-input tasks from the 20 fresh histories. Their answers contribute to the motif priors of the five-input test. They were unseen by the evidence rule during training. They are not a second independent set of 20 histories. The four-input solver did a fresh search at each of three fixed prefixes (8, 10 and 12), with passive data and no motif prior. It used the same fitted program predictions for each alternative. Its eight-program score is reconstructed by subsampling the same predictions, without a separate deployment call.

| Evidence update | All 4,000 candidates | Eight selected | At 8, eight selected | At 12, eight selected |
|---|---:|---:|---:|---:|
| Original | .06366 | .06707 | .09398 | .04529 |
| Fixed long tail | .06748 | .07040 | .09819 | .04906 |
| Learned | .05917 | .06132 | .08636 | .04237 |

The gain over original was .00450 [.00087, .00886] before compression and .00574 [.00122, .01073] after it. On these problems the learned change survives compression. Removing the diagnostic inputs that describe the unlabeled offers gave .06018 after compression. The ablations share one training and do not measure the performance of separately optimized alternatives.

I then split the 16 training histories in one random order into disjoint groups at each size. I trained one rule from scratch per group, tested them on the same fresh problems and averaged their **losses**, never their predictions. Every rule gets the same initial point and 100 full-batch steps. A full-batch mean with each observation duplicated equally gives the same gradient in exact arithmetic. Smaller groups use fewer computations per step. This is an experience curve for refitting the procedure, not a single continually updating agent.

| Distinct earlier investigations | Training groups | Average MSE after selecting eight |
|---:|---:|---:|
| 8 | 16 | .06838 |
| 16 | 8 | .06412 |
| 32 | 4 | .06321 |
| 64 | 2 | .06299 |
| 128 | 1 | .06132 |

The difference between 8 and 128 was .00705 [.00509, .00912], a 10.3% relative reduction. The difference between 64 and 128 was .00167 [−.00050, .00414]. The first comparison benefits from avoiding two poor one-history trainings (.08582 and .09463). Intervals are conditional on the training sets. The curve does not establish reliable gains at every doubling. Shuffling which program earned which future errors within each training context increased MSE to .29256. That deliberately wrong association is an intervention to test the learning path, not a competitive baseline. The shorter and longer tests also differ in search frequency, question selection, context and structure. Their difference alone cannot identify a depth effect.

## Costs and checks

[Bank costs](credit_banks.jsonl) · [Fit record](credit_weights.json) · [Second arithmetic check](verify_credit.py) · [Check results](credit_checks.json) · [Tests](test_credit.py)

The new histories used 20 typed banks (117.92 CPU seconds, 2,144 prior labels each), plus 384 distinct motif practice labels per history (50.98 seconds, 4,300,800 fits across histories). Fitting the update used 11,857,920 candidate fits and 31.75 CPU seconds on reused experience. Charge the earlier [allocation banks](allocate.md) as well when starting from scratch. Their completed training took 94.82 seconds plus a failed preparation of unknown duration.

The 320 runs include the counterfactual arm and cost 90,941,440 candidate fits, 1,280 purchases with repeats across arms and 15,360 fresh readouts including frozen controls. Execution and grading used about 102, 98, 95 and 97 CPU seconds for original, long tail, learned and forced respectively. These concurrent measurements are not a speed benchmark. The short diagnostic used 26,680,320 candidate fits and 56.47 seconds. The experience curve reused the data but recomputed 26,680,320 fits and ran 3,200 optimizer steps in 81.58 seconds. The question replay used 32 additional purchases, 1,720,320 practice fits, 8,838,144 target fits, 768 refits and 51.76 seconds. The extra references used 232,500 privileged candidate fits and 223,200 kernel configurations in 9.29 seconds. Tests, readers and development overhead are additional.

The second reader recovered all 1,280 answers from forecasts and signed errors, checked the means and counts separately and rejected eight mutations. The full suite passed 63 tests, with existing resource warnings in learn_stop.py. A test alters all unpurchased and grading outcomes while holding purchased answers fixed. It leaves the path and trees unchanged and changes the grade. These are author checks. This work supplies no direct human comparison, autonomous invention of an operation vocabulary or replicated improvement in descendants.

## Reproduction

Run from the repository root with Python 3.12, NumPy 2.3.5 and PyTorch 2.8 CPU. Scripts read immutable reference rows from this directory. For independent regeneration use a separate checkout and compare numerical fields, excluding CPU times. The training and short-program diagnostics require the [earlier allocation banks](allocate_plan.md). The main test requires only the stored evidence coefficients and the new banks.

```sh
export PYTHONPATH="$PWD/evidence:$PWD/swm/src:$PWD/swm/experiments/swm3/v3"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python evidence/allocate_banks.py operation_cache {0..15}
python evidence/credit_train.py
python evidence/credit_trial.py banks {0..19}
python evidence/credit_trial.py test {0..19} > /tmp/credit.jsonl
python evidence/audit_credit.py
python evidence/verify_credit.py
python evidence/credit_controls.py run > /tmp/controls.jsonl
python evidence/credit_controls.py read
python evidence/credit_short.py compare > /tmp/short.jsonl
python evidence/credit_short.py read
python evidence/credit_dose.py train > /tmp/doses.json
python evidence/credit_dose.py read
python -m unittest discover -s evidence -p 'test_*.py'
```
