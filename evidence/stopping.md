# Is another experiment worth buying?

The practice study found three severely wrong mixed graphs among 36
eight-row fits. The worst few results dominated the early loss. This
follow-up tests learning to stop inside the graph induction loop from
earlier real outcomes on simulated tasks. See the [locked plan](stopping_plan.md).
Both learning and evaluation reuse the batch disagreement practice arm,
whose purchases can be decided before that task's eight replies.

## Learning rule

A complete investigation starts with eight measurements. The earlier
graph search uses competing predictions to choose one of 48 offers,
receives the actual response and refits. Conditional on continuing, the
buyer is identical at every policy setting. The controller only chooses
whether to continue. Therefore a full eight-purchase trace contains the
entire support path for every possible stop. After that path is complete,
a judge fits the exported graph again at each prefix and measures its MSE
on 96 separate examples. These losses are training signals only on the
six development histories. Test queries are isolated from decisions.

At step j let b_j be the predicted probability of continuing.
The probability of stopping at j is (1-b_j) times the product of earlier
continuation probabilities, with b_8=0. Minimize the sum across stopping
times of that probability times (query MSE + .003 j), averaged over
training recipients, with a small squared weight penalty. The .003 label
price was chosen, not measured. It cannot account for processor time.
This objective has no unobserved counterfactual actions conditional on
continuing and does not require a learned critic.

The signal contains the step, maximum and mean forecast variance,
penalized fit, mass of the leading graph, concentration, score gap,
disagreement with the model average, readout magnitude, label spread,
maximum and mean residual, most recent surprise and forecast range.
The controller sees no mechanism ID, future responses, query scores or
privileged simulator information. Learn a linear rule and three shallow
nonlinear rules. The live nonlinear controller buys if mean logit exceeds
zero. Every live execution must exactly reproduce the corresponding
prefix of the unabridged investigation. Comparators reuse the same traces.
The trained constant chose two purchases. A simple threshold chosen on
the same data stops when maximum forecast variance falls below .003.

Training uses six bank histories with ten recipients of each of two
types. Evaluation uses twelve independent bank histories with five of
each of three types. The third wiring f(g(a,b),g(c,d)) and its reversed
operation assignment were absent from controller practice but available
in the solver grammar. Coefficients vary but the simulator families are
shared. Each task hides four ordered inputs out of five. Only an affine
readout is refitted in deployment. Never interpret these as human tests.

## Decision

**Reject the nonlinear policy for promotion.** The live policy used 66
additional measurements across 180 recipients. Assigning exactly those
budgets to different recipients within each history raised MSE from
.011308 to .039105. Even spending those same 66 as evenly as possible
gave .03137. Selectivity mattered. But the policy bought too few
measurements in some high-risk states and failed its primary criterion.

| Method | Additional labels per task | Query MSE | MSE above .1 |
| --- | ---: | ---: | ---: |
| No purchases | 0 | .05727 | 25 |
| Nonlinear live | .367 | .01131 | 6 |
| Learned constant | 2 | .00819 | 3 |
| Linear | .956 | .00539 | 2 |
| Disagreement threshold | .956 | .00554 | 2 |
| Buy all eight by disagreement | 8 | .00641 | 3 |
| Buy eight in input order | 8 | .00795 | 4 |

At .003 per extra label, the constant-minus-live difference was .001785
[-.002697,.005638], crossed-minus-live .027797 [.009573,.047824].
The first interval includes zero. The linear and threshold rules had
better point estimates on priced loss, with intervals also including zero
for their differences from live. These controls are scored by prefix
replay. The nonlinear policy ran live as well as on the saved trajectories.
All policies use the same acquisition mechanism while still buying.

On the 60 new wirings the live policy scored .01037 with .2 additional
measurements per recipient. The constant scored .00277, linear and
threshold each .00282. Mean priced loss also favored the constant here.
On mixed problems the live policy used .167 extra labels and scored
.00620. On conditional chains it used .733 and scored .01735.

The nonlinear policy stopped immediately on 139/180. Of 25 tasks starting
above .1 MSE it fixed 19, missed five by not purchasing anything and
left one high after purchases. It created no additional above-.1 errors.
The five misses all had initial maximum variance above .059. Examples
1542700, 1554704 and 1564652 dropped from .125, .330 and .347 to
.00159, .00100 and .00128 with a single further answer. On 1552604,
which had variance 1.061, two answers reduced .238 to .00345.
On the development traces the live policy had no above-.1 final errors.
A flexible stopping score can fit rare training failures too closely.
The scoring result does not identify the particular causal feature.
The next replication should run the simpler decision rule live.

## Accounting

The six teaching banks cost 8,256 practice labels including selection and
experimentation. The 120 policy-training traces have another 1,920
support and 11,520 judge observations. They are synthetic, and reuse
some of the practice-study problems. Their cost remains part of this
isolated procedure. The 12 fresh evaluation banks used 16,512 practice
labels. The live agent used 1,506 recipient labels including the eight
initial ones, 2,164,800 fits including discarded graphs and 48 unlabeled
offers per task. The evaluation also ran two capped eight-purchase
trajectories per recipient, or another 28,512,000 graph fits, to measure
controls and prefix parity. These are comparison costs. All held-out
answers are reused across methods.

Teaching trace collection took 44.46 process CPU seconds. The policy fit
took 2.04 seconds. The new panel took 116.53 seconds including 66.92 for
the reusable banks and 12.93 for the live episodes including scoring
all visited prefixes. Timing excludes imports, analysis, tests, the
earlier fit during development and a failed import before any trajectory.
The price proxy neither measures compute nor establishes a speedup.

## Reproduction

Use the environment from [reuse.md](reuse.md) and run from repository root.

```sh
python evidence/test_stop.py -v
python evidence/stop_traces.py 1376000 10 0 1 2 3 4 5 > stop_train.jsonl
python evidence/learn_stop.py run stop_train.jsonl 0 1 2 3 4 5 6 7 8 9 10 11 > stop_eval.jsonl
python evidence/learn_stop.py read stop_train.jsonl stop_eval.jsonl
python evidence/check_stop.py stop_eval.jsonl
```

The archives stop_train_0 through stop_train_5 and stop_eval_0 through
stop_eval_5 are JSONL in order. Join each series before using the reader.
The independent audit accepts the evaluation files in order. Its
over_budget key counts recipients exceeding the two-purchase reference,
not violations of the eight-purchase cap. Its sign permutation is a
secondary symmetric-null diagnostic. The planned intervals resample
whole histories with replacement.
